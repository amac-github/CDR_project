# Copyright (c) 2026 Alexandru Mina Amariei Cojocaru. All rights reserved.
# No license is granted for use, copying, modification, or distribution without prior written permission.

"""Small command containers exchanged by Caracciolo controllers and plants."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

import numpy as np


@dataclass(frozen=True)
# Rappresenta l'uscita del controllore di feedback linearization sul modello dinamicamente esteso. Al posto delle
# coppie contiene il vettore di ingresso virtuale della dinamica estesa, mantenendo comunque i riferimenti ruota e le
# diagnostiche necessarie al simulatore e ai grafici.
class CaraccioloExtendedFLControlStep:
    """Virtual input and wheel-speed reference for the extended FL plant."""

    virtual_input: np.ndarray
    wheel_omega_ref: np.ndarray
    diagnostics: dict[str, Any] = field(default_factory=dict)


@dataclass(frozen=True)
# Rappresenta l'uscita standard dei controllori Caracciolo che comandano direttamente il modello ridotto in coppia.
# Contiene le due coppie equivalenti da applicare, i riferimenti di velocità delle quattro ruote e un dizionario di
# diagnostica usato per salvare errori, segnali interni e informazioni del controllore.
class CaraccioloTorqueControlStep:
    """Wheel torques and wheel-speed reference for the reduced plant."""

    torque_cmd: np.ndarray
    wheel_omega_ref: np.ndarray
    diagnostics: dict[str, Any] = field(default_factory=dict)
