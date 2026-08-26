# Copyright (c) 2026 Alexandru Mina Amariei Cojocaru. All rights reserved.
# No license is granted for use, copying, modification, or distribution without prior written permission.

from __future__ import annotations

import math
from typing import Callable

import numpy as np


# Riporta un angolo nell'intervallo principale, evitando discontinuità dovute a multipli di 2pi.
def wrap_angle(angle: float) -> float:
    """Wrap an angle to [-pi, pi)."""
    return (float(angle) + math.pi) % (2.0 * math.pi) - math.pi


# Calcola la funzione sinc normalizzata usata nelle leggi di controllo non lineari, gestendo il caso vicino a zero.
def sinc(angle: float) -> float:
    """Return sin(angle) / angle with its continuous value at zero."""
    if abs(angle) < 1.0e-8:
        return 1.0 - angle * angle / 6.0
    return math.sin(angle) / angle


# Limita un valore all'intervallo imposto dal limite massimo e indica se è avvenuta una saturazione.
def saturate(value: float, limit: float) -> tuple[float, bool]:
    """Symmetrically saturate a scalar and report whether clipping occurred."""
    clipped = min(max(float(value), -float(limit)), float(limit))
    return clipped, abs(clipped - float(value)) > 1.0e-12


# Definisce la funzione `rk4_step` utilizzata dalle operazioni matematiche di supporto del pacchetto.
def rk4_step(state: np.ndarray, dt: float, derivative: Callable[[np.ndarray], np.ndarray]) -> np.ndarray:
    """One fourth-order Runge-Kutta integration step."""
    k1 = derivative(state)
    k2 = derivative(state + 0.5 * dt * k1)
    k3 = derivative(state + 0.5 * dt * k2)
    k4 = derivative(state + dt * k3)
    return state + dt * (k1 + 2.0 * k2 + 2.0 * k3 + k4) / 6.0
