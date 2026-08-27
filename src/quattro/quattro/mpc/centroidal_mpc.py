#!/usr/bin/env python3
"""Linearized centroidal Convex MPC for a floating-base quadruped.

State x = [p(3), rpy(3), v(3), omega(3)]
Input u = [F_FL(3), F_FR(3), F_BL(3), F_BR(3)] per horizon step.
The force is the desired ground-reaction force acting ON the robot.
"""
from __future__ import annotations
import numpy as np
from scipy import sparse
from scipy.optimize import LinearConstraint, minimize

try:
    import osqp
except Exception:
    osqp = None

LEG_KEYS = ("FL", "FR", "BL", "BR")


def skew(r):
    x, y, z = r
    return np.array([[0., -z, y], [z, 0., -x], [-y, x, 0.]])


class CentroidalMPC:
    def __init__(self, dt=0.02, horizon=8, mu=0.6, fz_max=120.0, solver="auto"):
        self.dt = float(dt)
        self.N = int(horizon)
        self.mu = float(mu)
        self.fz_max = float(fz_max)
        self.solver = solver
        self.nx, self.nu = 12, 12
        self.Q = np.diag([2, 2, 180, 120, 120, 25, 8, 8, 18, 5, 5, 3]).astype(float)
        self.R = np.eye(self.nu) * 2.0e-4
        self.last_solution = np.zeros(self.N * self.nu)
        self.last_status = "not solved"

    def _dynamics(self, mass, inertia_world, foot_positions_world, com_world):
        dt = self.dt
        A = np.eye(self.nx)
        A[0:3, 6:9] = dt * np.eye(3)
        A[3:6, 9:12] = dt * np.eye(3)

        B = np.zeros((self.nx, self.nu))
        Iinv = np.linalg.inv(inertia_world + 1e-8*np.eye(3))
        for i, k in enumerate(LEG_KEYS):
            r = np.asarray(foot_positions_world[k]) - np.asarray(com_world)
            G = Iinv @ skew(r)
            sl = slice(3*i, 3*i+3)
            B[0:3, sl] = 0.5 * dt**2 / mass * np.eye(3)
            B[3:6, sl] = 0.5 * dt**2 * G
            B[6:9, sl] = dt / mass * np.eye(3)
            B[9:12, sl] = dt * G

        c = np.zeros(self.nx)
        c[2] = -0.5 * 9.81 * dt**2
        c[8] = -9.81 * dt
        return A, B, c

    def _prediction(self, A, B, c, x0):
        # X = M x0 + S U + d, stacked x1...xN
        M = np.zeros((self.N*self.nx, self.nx))
        S = np.zeros((self.N*self.nx, self.N*self.nu))
        d = np.zeros(self.N*self.nx)
        A_power = np.eye(self.nx)
        d_k = np.zeros(self.nx)
        for k in range(self.N):
            A_power = A @ A_power
            d_k = A @ d_k + c
            rows = slice(k*self.nx, (k+1)*self.nx)
            M[rows] = A_power
            d[rows] = d_k
            for j in range(k+1):
                Ap = np.linalg.matrix_power(A, k-j)
                cols = slice(j*self.nu, (j+1)*self.nu)
                S[rows, cols] = Ap @ B
        return M, S, d

    def _constraints(self, contact_schedule):
        # 7 rows / foot / horizon step: 4 friction + fx + fy + fz.
        rows, cols, vals, lower, upper = [], [], [], [], []
        r = 0
        INF = np.inf
        for k in range(self.N):
            contacts = contact_schedule[k]
            for foot_i in range(4):
                base = k*self.nu + 3*foot_i
                fx, fy, fz = base, base+1, base+2
                for entries in (
                    ((fx, 1.0), (fz, -self.mu)),
                    ((fx, -1.0), (fz, -self.mu)),
                    ((fy, 1.0), (fz, -self.mu)),
                    ((fy, -1.0), (fz, -self.mu)),
                ):
                    for c, v in entries:
                        rows.append(r); cols.append(c); vals.append(v)
                    lower.append(-INF); upper.append(0.0); r += 1

                # Explicit fx, fy rows become equality zero for a swing foot.
                rows.append(r); cols.append(fx); vals.append(1.0)
                if contacts[foot_i]: lower.append(-1.0e6); upper.append(1.0e6)
                else: lower.append(0.0); upper.append(0.0)
                r += 1
                rows.append(r); cols.append(fy); vals.append(1.0)
                if contacts[foot_i]: lower.append(-1.0e6); upper.append(1.0e6)
                else: lower.append(0.0); upper.append(0.0)
                r += 1
                rows.append(r); cols.append(fz); vals.append(1.0)
                if contacts[foot_i]: lower.append(0.0); upper.append(self.fz_max)
                else: lower.append(0.0); upper.append(0.0)
                r += 1
        C = sparse.csc_matrix((vals, (rows, cols)), shape=(r, self.N*self.nu))
        return C, np.asarray(lower), np.asarray(upper)

    def solve(self, x0, x_ref, mass, inertia_world, foot_positions_world, com_world,
              contact_schedule):
        x0 = np.asarray(x0, float).reshape(self.nx)
        x_ref = np.asarray(x_ref, float).reshape(self.N, self.nx)
        contact_schedule = np.asarray(contact_schedule, dtype=bool).reshape(self.N, 4)
        A, B, c = self._dynamics(mass, inertia_world, foot_positions_world, com_world)
        M, S, d = self._prediction(A, B, c, x0)

        Qbar = sparse.block_diag([self.Q] * self.N, format="csc")
        Rbar = sparse.block_diag([self.R] * self.N, format="csc")
        e = M @ x0 + d - x_ref.reshape(-1)
        H = S.T @ (Qbar @ S) + Rbar
        H = np.asarray(H) if not sparse.issparse(H) else H.toarray()
        H = 0.5*(H+H.T) + 1e-8*np.eye(H.shape[0])
        g = np.asarray(2.0 * S.T @ (Qbar @ e)).reshape(-1)
        P = 2.0 * H
        C, l, u = self._constraints(contact_schedule)

        use_osqp = self.solver == "osqp" or (self.solver == "auto" and osqp is not None)
        if use_osqp:
            prob = osqp.OSQP()
            settings = dict(P=sparse.csc_matrix(P), q=g, A=C, l=l, u=u,
                            verbose=False, eps_abs=1e-4, eps_rel=1e-4, max_iter=4000)
            try:
                prob.setup(**settings, warm_starting=True, polishing=False)
            except TypeError:  # older OSQP names
                prob.setup(**settings, warm_start=True, polish=False)
            if self.last_solution.size == self.N*self.nu:
                prob.warm_start(x=self.last_solution)
            res = prob.solve()
            self.last_status = str(res.info.status)
            if res.x is None or "solved" not in self.last_status.lower():
                return self._fallback(contact_schedule[0], mass)
            sol = np.asarray(res.x)
        else:
            C_dense = C.toarray()
            lc = LinearConstraint(C_dense, l, u)
            fun = lambda z: 0.5*z@P@z + g@z
            jac = lambda z: P@z + g
            res = minimize(fun, self.last_solution, jac=jac, constraints=[lc],
                           method="SLSQP", options={"maxiter":120, "ftol":1e-6, "disp":False})
            self.last_status = res.message
            if not res.success:
                return self._fallback(contact_schedule[0], mass)
            sol = np.asarray(res.x)

        self.last_solution = np.r_[sol[self.nu:], np.zeros(self.nu)]
        return sol[:self.nu].reshape(4, 3)

    @staticmethod
    def _fallback(contacts, mass):
        F = np.zeros((4, 3))
        ids = np.flatnonzero(contacts)
        if len(ids):
            F[ids, 2] = mass * 9.81 / len(ids)
        return F
