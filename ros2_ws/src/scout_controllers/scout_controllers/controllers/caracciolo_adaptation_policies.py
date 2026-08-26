# Copyright (c) 2026 Alexandru Mina Amariei Cojocaru. All rights reserved.
# No license is granted for use, copying, modification, or distribution without prior written permission.

"""Pure-gradient parameter update used by adaptive Caracciolo control."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Callable

import numpy as np

from scout_controllers.gains import require_gain


ProjectParameterHatFn = Callable[[np.ndarray], tuple[np.ndarray, np.ndarray]]


# Raccoglie il risultato di un aggiornamento adattativo: nuove stime, derivata parametrica, regressore, superficie
# di errore e indicatori di attivazione.
@dataclass(frozen=True)
class CaraccioloAdaptationStep:
    """Values produced by one discrete parameter update."""

    parameter_hat_next: np.ndarray
    parameter_dot: np.ndarray
    drive: np.ndarray
    gradient_drive: np.ndarray
    composite_parameter_dot: np.ndarray
    normalizer: np.ndarray
    projection_active: np.ndarray
    gate_scale: np.ndarray
    leakage: np.ndarray


# Definisce l'interfaccia comune delle politiche di adattamento Caracciolo e centralizza stima iniziale, reset,
# maschere e limiti dei parametri.
class BaseCaraccioloAdaptationPolicy:
    """Common interface for the adaptive update used by the controller."""

    _EPS = 1.0e-6

    # Inizializza `BaseCaraccioloAdaptationPolicy` memorizzando i parametri di costruzione (gains) e preparando
    # cache, guadagni o stato interno necessari ai passi successivi.
    def __init__(
        self,
        gains: dict[str, object],
        *,
        parameter_hat0: np.ndarray,
        controller_name: str,
    ) -> None:
        self._parameter_hat0 = np.asarray(parameter_hat0, dtype=float).reshape(4).copy()
        diagonal_gain = np.array(
            [
                require_gain(gains, "gamma_mass", controller_name),
                require_gain(gains, "gamma_jc", controller_name),
                require_gain(gains, "gamma_k_mu", controller_name),
                require_gain(gains, "gamma_k_fr", controller_name),
            ],
            dtype=float,
        )
        matrix_raw = gains.get("adaptation_gain_matrix")
        if matrix_raw is None:
            self._adaptation_gain = np.diag(diagonal_gain)
        else:
            matrix = np.asarray(matrix_raw, dtype=float)
            if matrix.shape != (4, 4):
                raise ValueError(f"{controller_name}.adaptation_gain_matrix must be 4x4")
            matrix = 0.5 * (matrix + matrix.T)
            if float(np.min(np.linalg.eigvalsh(matrix))) <= 0.0:
                raise ValueError(f"{controller_name}.adaptation_gain_matrix must be positive definite")
            self._adaptation_gain = matrix

    # Restituisce il vettore iniziale delle stime parametrizzate usato all'avvio di ogni esperimento adattativo.
    @property
    def parameter_hat0(self) -> np.ndarray:
        return self._parameter_hat0.copy()

    # Reimposta le stime ai valori iniziali definiti dalla politica, eliminando la memoria di adattamento
    # dell'esperimento precedente.
    def reset_parameter_hat(self) -> np.ndarray:
        return self.parameter_hat0

    # Costruisce la maschera che abilita solo i parametri identificabili nel canale corrente, impedendo
    # aggiornamenti privi di informazione.
    @staticmethod
    def _channel_mask(channel_mask: np.ndarray | None) -> np.ndarray:
        if channel_mask is None:
            return np.ones(4, dtype=float)
        return np.clip(np.asarray(channel_mask, dtype=float).reshape(4), 0.0, 1.0)

    # Definisce il contratto dell'aggiornamento adattativo: riceve regressore ed errore e deve restituire nuove
    # stime e diagnostiche coerenti.
    def update(
        self,
        *,
        parameter_hat: np.ndarray,
        adaptation_regressor: np.ndarray,
        adaptation_surface: np.ndarray,
        dt: float,
        channel_mask: np.ndarray | None,
        composite_parameter_dot: np.ndarray | None,
        project_parameter_hat: ProjectParameterHatFn,
    ) -> CaraccioloAdaptationStep:
        raise NotImplementedError


# Implementa una legge adattativa a gradiente puro, in cui la variazione dei parametri è proporzionale a regressore,
# superficie di errore e guadagni di adattamento.
class PureGradientCaraccioloAdaptationPolicy(BaseCaraccioloAdaptationPolicy):
    """Discrete form of the Lyapunov cancellation law ``Gamma Y^T s``."""

    # Calcola il passo di adattamento a gradiente, applica maschera e proiezione ai parametri e restituisce tutte le
    # grandezze diagnostiche dell'aggiornamento.
    def update(
        self,
        *,
        parameter_hat: np.ndarray,
        adaptation_regressor: np.ndarray,
        adaptation_surface: np.ndarray,
        dt: float,
        channel_mask: np.ndarray | None,
        composite_parameter_dot: np.ndarray | None,
        project_parameter_hat: ProjectParameterHatFn,
    ) -> CaraccioloAdaptationStep:
        step = max(float(dt), self._EPS)
        estimate = np.asarray(parameter_hat, dtype=float).reshape(4)
        regressor = np.asarray(adaptation_regressor, dtype=float)
        surface = np.asarray(adaptation_surface, dtype=float).reshape(2)
        mask = self._channel_mask(channel_mask)

        gradient_drive = mask * (regressor.T @ surface)
        concurrent_parameter_dot = (
            np.zeros(4, dtype=float)
            if composite_parameter_dot is None
            else np.asarray(composite_parameter_dot, dtype=float).reshape(4)
        )
        drive = gradient_drive
        parameter_dot = mask * (self._adaptation_gain @ drive) + concurrent_parameter_dot
        candidate = estimate + step * parameter_dot
        estimate_next, projection_active = project_parameter_hat(candidate)
        parameter_dot = (estimate_next - estimate) / step

        return CaraccioloAdaptationStep(
            parameter_hat_next=estimate_next.copy(),
            parameter_dot=parameter_dot.copy(),
            drive=drive.copy(),
            gradient_drive=gradient_drive.copy(),
            composite_parameter_dot=concurrent_parameter_dot.copy(),
            normalizer=np.ones(4, dtype=float),
            projection_active=projection_active.copy(),
            gate_scale=np.ones(4, dtype=float),
            leakage=np.zeros(4, dtype=float),
        )
