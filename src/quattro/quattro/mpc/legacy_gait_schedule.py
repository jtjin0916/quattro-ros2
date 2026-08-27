#!/usr/bin/env python3
"""Predict future contacts from the existing Bezier GaitState message."""
from __future__ import annotations
import numpy as np


def _state_after(dt, is_stance, phase, t_stance, t_swing):
    if t_stance <= 1e-8 or t_swing <= 1e-8:
        return bool(is_stance)
    state = bool(is_stance)
    duration = t_stance if state else t_swing
    remaining = max(0.0, (1.0 - float(np.clip(phase, 0.0, 1.0))) * duration)
    t = float(dt)
    # At most a few transitions are possible over the short MPC horizon.
    for _ in range(16):
        if t <= remaining + 1e-12:
            return state
        t -= remaining
        state = not state
        duration = t_stance if state else t_swing
        remaining = duration
    return state


def predict_contact_schedule(stance, phase, t_stance, t_swing, horizon, sample_dt):
    stance = np.asarray(stance, dtype=bool).reshape(4)
    phase = np.asarray(phase, dtype=float).reshape(4)
    if t_stance <= 1e-8 or t_swing <= 1e-8:
        return np.tile(stance[None, :], (int(horizon), 1))
    out = np.zeros((int(horizon), 4), dtype=bool)
    for k in range(int(horizon)):
        t = k * float(sample_dt)
        for i in range(4):
            out[k, i] = _state_after(t, stance[i], phase[i], float(t_stance), float(t_swing))
    return out
