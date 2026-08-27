#!/usr/bin/env python3
"""Small periodic gait generator modeled after the structure used in Quadruped-PyMPC.

The key design choice is duty_factor > 0.5 for trot.  That creates a short
four-foot overlap between diagonal support phases instead of switching support
instantaneously.
"""
from __future__ import annotations
import numpy as np


class PeriodicTrot:
    def __init__(self, step_freq: float = 1.4, duty_factor: float = 0.65):
        if not (0.5 <= duty_factor < 1.0):
            raise ValueError("For this first trot controller use 0.5 <= duty_factor < 1")
        self.step_freq = float(step_freq)
        self.duty_factor = float(duty_factor)
        # FL, FR, BL, BR.  Equivalent diagonal pairs are phase shifted by 0.5.
        self.phase_offsets = np.array([0.5, 0.0, 0.0, 0.5], dtype=float)
        self.reset()

    @property
    def stride_period(self) -> float:
        return 1.0 / self.step_freq

    @property
    def stance_period(self) -> float:
        return self.duty_factor / self.step_freq

    @property
    def swing_period(self) -> float:
        return (1.0 - self.duty_factor) / self.step_freq

    def reset(self):
        self.global_phase = 0.0
        self.previous_contact = np.ones(4, dtype=bool)
        self.current_contact = np.ones(4, dtype=bool)

    def _leg_phase_at(self, global_phase: float) -> np.ndarray:
        return (global_phase + self.phase_offsets) % 1.0

    def contact_at(self, global_phase: float) -> np.ndarray:
        return self._leg_phase_at(global_phase) < self.duty_factor

    def leg_phase(self) -> np.ndarray:
        return self._leg_phase_at(self.global_phase)

    def swing_progress(self) -> np.ndarray:
        phase = self.leg_phase()
        out = np.zeros(4)
        denom = max(1.0 - self.duty_factor, 1e-9)
        swing = phase >= self.duty_factor
        out[swing] = (phase[swing] - self.duty_factor) / denom
        return np.clip(out, 0.0, 1.0)

    def advance(self, dt: float):
        self.previous_contact = self.current_contact.copy()
        self.global_phase = (self.global_phase + dt * self.step_freq) % 1.0
        self.current_contact = self.contact_at(self.global_phase)
        return self.current_contact.copy()

    def contact_schedule(self, horizon: int, sample_dt: float) -> np.ndarray:
        schedule = np.zeros((horizon, 4), dtype=bool)
        for k in range(horizon):
            future_phase = (self.global_phase + k * sample_dt * self.step_freq) % 1.0
            schedule[k] = self.contact_at(future_phase)
        return schedule
