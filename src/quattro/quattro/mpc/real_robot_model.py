#!/usr/bin/env python3
"""URDF-backed kinematics and frozen-configuration rigid-body quantities.

This module intentionally avoids MuJoCo and Pinocchio so that the first real-
robot port can run on a Raspberry Pi with only NumPy.  It parses the existing
Quattro URDF and computes:

- foot/hip forward kinematics,
- 3x3 geometric foot Jacobians,
- whole-robot COM,
- whole-robot composite inertia about the current COM,
- an approximate gravity bias torque by finite-differencing potential energy.

The composite model is the real-robot counterpart of the MuJoCo
`composite_inertia_world()` path used in quattro_pympc_port_v1.
"""
from __future__ import annotations

from dataclasses import dataclass
import math
import xml.etree.ElementTree as ET
from pathlib import Path
from typing import Dict, Iterable, List, Tuple

import numpy as np

LEG_KEYS = ("FL", "FR", "BL", "BR")
MOTOR_NAMES = [
    "motor_front_left_hip", "motor_front_left_upper_leg", "motor_front_left_lower_leg",
    "motor_front_right_hip", "motor_front_right_upper_leg", "motor_front_right_lower_leg",
    "motor_back_left_hip", "motor_back_left_upper_leg", "motor_back_left_lower_leg",
    "motor_back_right_hip", "motor_back_right_upper_leg", "motor_back_right_lower_leg",
]
FOOT_LINKS = {
    "FL": "front_left_foot", "FR": "front_right_foot",
    "BL": "back_left_foot", "BR": "back_right_foot",
}
HIP_LINKS = {
    "FL": "front_left_hip", "FR": "front_right_hip",
    "BL": "back_left_hip", "BR": "back_right_hip",
}
LEG_JOINTS = {
    "FL": MOTOR_NAMES[0:3], "FR": MOTOR_NAMES[3:6],
    "BL": MOTOR_NAMES[6:9], "BR": MOTOR_NAMES[9:12],
}


def _vec(text: str | None, n: int = 3, default: float = 0.0) -> np.ndarray:
    if not text:
        return np.full(n, default, dtype=float)
    vals = [float(v) for v in text.split()]
    if len(vals) != n:
        raise ValueError(f"Expected {n} values, got {text!r}")
    return np.asarray(vals, dtype=float)


def rpy_matrix(rpy: Iterable[float]) -> np.ndarray:
    r, p, y = [float(v) for v in rpy]
    cr, sr = math.cos(r), math.sin(r)
    cp, sp = math.cos(p), math.sin(p)
    cy, sy = math.cos(y), math.sin(y)
    Rx = np.array([[1, 0, 0], [0, cr, -sr], [0, sr, cr]], dtype=float)
    Ry = np.array([[cp, 0, sp], [0, 1, 0], [-sp, 0, cp]], dtype=float)
    Rz = np.array([[cy, -sy, 0], [sy, cy, 0], [0, 0, 1]], dtype=float)
    return Rz @ Ry @ Rx


def axis_angle(axis: Iterable[float], angle: float) -> np.ndarray:
    axis = np.asarray(axis, dtype=float)
    n = np.linalg.norm(axis)
    if n < 1e-12:
        return np.eye(3)
    x, y, z = axis / n
    c, s = math.cos(float(angle)), math.sin(float(angle))
    C = 1.0 - c
    return np.array([
        [x*x*C+c,   x*y*C-z*s, x*z*C+y*s],
        [y*x*C+z*s, y*y*C+c,   y*z*C-x*s],
        [z*x*C-y*s, z*y*C+x*s, z*z*C+c],
    ], dtype=float)


def make_transform(xyz=None, rpy=None) -> np.ndarray:
    T = np.eye(4)
    if rpy is not None:
        T[:3, :3] = rpy_matrix(rpy)
    if xyz is not None:
        T[:3, 3] = np.asarray(xyz, dtype=float)
    return T


@dataclass
class Inertial:
    mass: float
    xyz: np.ndarray
    rpy: np.ndarray
    inertia: np.ndarray


@dataclass
class Joint:
    name: str
    joint_type: str
    parent: str
    child: str
    xyz: np.ndarray
    rpy: np.ndarray
    axis: np.ndarray


class RealRobotModel:
    def __init__(self, urdf_path: str | Path):
        self.urdf_path = str(Path(urdf_path).expanduser().resolve())
        self.links: Dict[str, Inertial] = {}
        self.joints: Dict[str, Joint] = {}
        self.child_joint: Dict[str, Joint] = {}
        self.children_by_parent: Dict[str, List[Joint]] = {}
        self._parse_urdf()

        missing = [j for j in MOTOR_NAMES if j not in self.joints]
        if missing:
            raise KeyError(f"URDF missing Quattro motor joints: {missing}")
        missing_links = [v for v in FOOT_LINKS.values() if v not in self.links]
        if missing_links:
            raise KeyError(f"URDF missing foot links: {missing_links}")

        self.joint_index = {name: i for i, name in enumerate(MOTOR_NAMES)}
        self.leg_slice = {leg: slice(3*i, 3*i+3) for i, leg in enumerate(LEG_KEYS)}
        self.root_link = self._find_root_link()
        self.total_mass_value = float(sum(x.mass for x in self.links.values()))

    def _parse_urdf(self):
        root = ET.parse(self.urdf_path).getroot()
        for le in root.findall('link'):
            name = le.attrib['name']
            ie = le.find('inertial')
            if ie is None:
                self.links[name] = Inertial(0.0, np.zeros(3), np.zeros(3), np.zeros((3, 3)))
                continue
            origin = ie.find('origin')
            xyz = _vec(origin.attrib.get('xyz') if origin is not None else None)
            rpy = _vec(origin.attrib.get('rpy') if origin is not None else None)
            mass_e = ie.find('mass')
            mass = float(mass_e.attrib.get('value', 0.0)) if mass_e is not None else 0.0
            ine = ie.find('inertia')
            if ine is None:
                I = np.zeros((3, 3))
            else:
                a = ine.attrib
                I = np.array([
                    [float(a.get('ixx', 0)), float(a.get('ixy', 0)), float(a.get('ixz', 0))],
                    [float(a.get('ixy', 0)), float(a.get('iyy', 0)), float(a.get('iyz', 0))],
                    [float(a.get('ixz', 0)), float(a.get('iyz', 0)), float(a.get('izz', 0))],
                ], dtype=float)
            self.links[name] = Inertial(mass, xyz, rpy, I)

        for je in root.findall('joint'):
            name = je.attrib['name']
            typ = je.attrib.get('type', 'fixed')
            parent = je.find('parent').attrib['link']
            child = je.find('child').attrib['link']
            oe = je.find('origin')
            xyz = _vec(oe.attrib.get('xyz') if oe is not None else None)
            rpy = _vec(oe.attrib.get('rpy') if oe is not None else None)
            ae = je.find('axis')
            axis = _vec(ae.attrib.get('xyz') if ae is not None else '1 0 0')
            j = Joint(name, typ, parent, child, xyz, rpy, axis)
            self.joints[name] = j
            self.child_joint[child] = j
            self.children_by_parent.setdefault(parent, []).append(j)

    def _find_root_link(self) -> str:
        children = {j.child for j in self.joints.values()}
        roots = [name for name in self.links if name not in children]
        if not roots:
            raise RuntimeError('Could not determine URDF root link')
        return roots[0]

    def _joint_q(self, joint: Joint, q: np.ndarray) -> float:
        idx = self.joint_index.get(joint.name)
        return 0.0 if idx is None else float(q[idx])

    def forward_kinematics(self, q: Iterable[float]):
        q = np.asarray(q, dtype=float).reshape(12)
        link_T: Dict[str, np.ndarray] = {self.root_link: np.eye(4)}
        joint_frames: Dict[str, Tuple[np.ndarray, np.ndarray]] = {}
        stack = [self.root_link]
        while stack:
            parent = stack.pop()
            T_parent = link_T[parent]
            for j in self.children_by_parent.get(parent, []):
                T_origin = make_transform(j.xyz, j.rpy)
                T_joint = T_parent @ T_origin
                axis_body = T_joint[:3, :3] @ (j.axis / max(np.linalg.norm(j.axis), 1e-12))
                joint_frames[j.name] = (T_joint[:3, 3].copy(), axis_body)

                T_motion = np.eye(4)
                if j.joint_type in ('revolute', 'continuous'):
                    T_motion[:3, :3] = axis_angle(j.axis, self._joint_q(j, q))
                elif j.joint_type == 'prismatic':
                    T_motion[:3, 3] = j.axis * self._joint_q(j, q)
                link_T[j.child] = T_joint @ T_motion
                stack.append(j.child)
        return link_T, joint_frames

    def foot_positions_body(self, q: Iterable[float]) -> Dict[str, np.ndarray]:
        link_T, _ = self.forward_kinematics(q)
        return {leg: link_T[link][:3, 3].copy() for leg, link in FOOT_LINKS.items()}

    def hip_positions_body(self, q: Iterable[float]) -> Dict[str, np.ndarray]:
        link_T, _ = self.forward_kinematics(q)
        return {leg: link_T[link][:3, 3].copy() for leg, link in HIP_LINKS.items()}

    def foot_jacobian_body(self, leg: str, q: Iterable[float]) -> np.ndarray:
        q = np.asarray(q, dtype=float).reshape(12)
        link_T, joint_frames = self.forward_kinematics(q)
        p = link_T[FOOT_LINKS[leg]][:3, 3]
        J = np.zeros((3, 3))
        for c, jn in enumerate(LEG_JOINTS[leg]):
            j = self.joints[jn]
            p_joint, axis = joint_frames[jn]
            if j.joint_type in ('revolute', 'continuous'):
                J[:, c] = np.cross(axis, p - p_joint)
            elif j.joint_type == 'prismatic':
                J[:, c] = axis
        return J

    def com_body(self, q: Iterable[float]) -> np.ndarray:
        q = np.asarray(q, dtype=float).reshape(12)
        link_T, _ = self.forward_kinematics(q)
        msum = 0.0
        weighted = np.zeros(3)
        for name, inertial in self.links.items():
            if inertial.mass <= 0.0 or name not in link_T:
                continue
            T = link_T[name]
            p = T[:3, 3] + T[:3, :3] @ inertial.xyz
            weighted += inertial.mass * p
            msum += inertial.mass
        if msum <= 0.0:
            raise RuntimeError('URDF has zero total mass')
        return weighted / msum

    def composite_inertia_body(self, q: Iterable[float]) -> np.ndarray:
        q = np.asarray(q, dtype=float).reshape(12)
        link_T, _ = self.forward_kinematics(q)
        com = self.com_body(q)
        I = np.zeros((3, 3))
        for name, inertial in self.links.items():
            if inertial.mass <= 0.0 or name not in link_T:
                continue
            T = link_T[name]
            R_i = T[:3, :3] @ rpy_matrix(inertial.rpy)
            p_i = T[:3, 3] + T[:3, :3] @ inertial.xyz
            I_rot = R_i @ inertial.inertia @ R_i.T
            r = p_i - com
            I += I_rot + inertial.mass * ((r @ r) * np.eye(3) - np.outer(r, r))
        return 0.5 * (I + I.T)

    def total_mass(self) -> float:
        return self.total_mass_value

    def potential_energy(self, q: Iterable[float], R_world_body: np.ndarray, g: float = 9.81) -> float:
        com_b = self.com_body(q)
        z = float((np.asarray(R_world_body, dtype=float).reshape(3, 3) @ com_b)[2])
        return self.total_mass_value * g * z

    def gravity_bias_torques(
        self,
        q: Iterable[float],
        R_world_body: np.ndarray,
        eps: float = 1.0e-5,
    ) -> np.ndarray:
        """Approximate dV/dq.  Coriolis/centrifugal terms are not included."""
        q = np.asarray(q, dtype=float).reshape(12)
        tau = np.zeros(12)
        for i in range(12):
            qp = q.copy(); qm = q.copy()
            qp[i] += eps; qm[i] -= eps
            tau[i] = (
                self.potential_energy(qp, R_world_body)
                - self.potential_energy(qm, R_world_body)
            ) / (2.0 * eps)
        return tau

    def validate_foot_jacobian(self, leg: str, q: Iterable[float], eps: float = 1e-6) -> float:
        q = np.asarray(q, dtype=float).reshape(12)
        J = self.foot_jacobian_body(leg, q)
        Jfd = np.zeros((3, 3))
        sl = slice(3 * LEG_KEYS.index(leg), 3 * LEG_KEYS.index(leg) + 3)
        for local in range(3):
            idx = sl.start + local
            qp = q.copy(); qm = q.copy()
            qp[idx] += eps; qm[idx] -= eps
            pp = self.foot_positions_body(qp)[leg]
            pm = self.foot_positions_body(qm)[leg]
            Jfd[:, local] = (pp - pm) / (2.0 * eps)
        return float(np.max(np.abs(J - Jfd)))
