# Copyright (c) 2026 Alexandru Mina Amariei Cojocaru. All rights reserved.
# No license is granted for use, copying, modification, or distribution without prior written permission.

from __future__ import annotations

import numpy as np


# Riporta un angolo nell'intervallo principale [-π, π], evitando salti di 2π nei confronti tra orientamenti.
def normalize_angle(angle: float) -> float:
    return float(np.arctan2(np.sin(angle), np.cos(angle)))


__all__ = ["normalize_angle"]
