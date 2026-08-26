# Copyright (c) 2026 Alexandru Mina Amariei Cojocaru. All rights reserved.
# No license is granted for use, copying, modification, or distribution without prior written permission.

"""Minimal closed-loop simulator used by the Caracciolo presentation figures."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from scout_controllers.control_types import ReferenceSample


# Raccoglie tempo, stati, riferimenti, segnali e diagnostiche prodotti da una simulazione Caracciolo per consentire
# analisi e grafici senza rieseguire il plant.
@dataclass
class SimulationResult:
    """Histories required by the plotting code."""

    time: np.ndarray
    state: np.ndarray
    reference: dict[str, np.ndarray]
    signals: dict[str, np.ndarray]
    diagnostics: dict[str, np.ndarray]


# Motore generico del closed loop Caracciolo: genera il riferimento, chiama il controllore, integra il modello e
# registra i segnali a ogni passo.
class ClosedLoopSimulator:
    """Connect one Caracciolo model, controller and trajectory generator."""

    # Inizializza `ClosedLoopSimulator` memorizzando i parametri di costruzione (model, controller, trajectory) e
    # preparando cache, guadagni o stato interno necessari ai passi successivi.
    def __init__(self, model, controller, trajectory) -> None:
        self.model = model
        self.controller = controller
        self.trajectory = trajectory

    # Integra una dinamica continua con Runge-Kutta del quarto ordine mantenendo costante il comando durante i
    # quattro sottopassi.
    def _rk4_step(self, state: np.ndarray, voltage: np.ndarray, dt: float) -> np.ndarray:
        k1 = self.model.state_derivative(state, voltage)
        k2 = self.model.state_derivative(state + 0.5 * dt * k1, voltage)
        k3 = self.model.state_derivative(state + 0.5 * dt * k2, voltage)
        k4 = self.model.state_derivative(state + dt * k3, voltage)
        return state + dt * (k1 + 2.0 * k2 + 2.0 * k3 + k4) / 6.0

    # Avanza il plant di un passo usando, se disponibile, il metodo di integrazione specifico del bridge; altrimenti
    # applica l'integratore generico.
    def _advance_state(self, state: np.ndarray, step, dt: float) -> np.ndarray:
        integrate = getattr(self.model, "integrate_control_step", None)
        if callable(integrate):
            return np.asarray(integrate(state, step, dt), dtype=float)
        return self._rk4_step(state, step.voltage, dt)

    # Estrae la posa dal modello tramite il bridge quando disponibile, mantenendo il simulatore indipendente dalla
    # struttura interna dello stato.
    def _pose_from_state(self, state: np.ndarray) -> np.ndarray:
        converter = getattr(self.model, "pose_from_state", None)
        if callable(converter):
            return np.asarray(converter(state), dtype=float)
        return np.asarray(state[:3], dtype=float)

    # Richiede al generatore il campione di riferimento del tempo corrente, passando anche stato e riferimento ruota
    # quando il task ne dipende.
    @staticmethod
    def _scenario_reference(reference: ReferenceSample) -> dict[str, np.ndarray] | None:
        required = ("x", "y", "yaw", "z")
        if not all(hasattr(reference, name) for name in required):
            return None
        return {
            "pose": np.array([reference.x, reference.y, reference.yaw], dtype=float),
            "lookahead_output": np.asarray(reference.z, dtype=float).reshape(2),
        }

    # Esegue l'intero ciclo temporale closed-loop: inizializza lo stato, genera riferimenti, calcola il controllo,
    # registra segnali e integra fino alla durata dello scenario.
    def run(
        self,
        *,
        duration: float | None = None,
        dt: float = 0.005,
        initial_state: np.ndarray | None = None,
    ) -> SimulationResult:
        """Run one simulation and retain only data used in the slides."""
        duration = float(self.trajectory.config.duration if duration is None else duration)
        state = self.model.default_state() if initial_state is None else np.asarray(initial_state, dtype=float).copy()
        wheel_theta_ref = np.zeros(4, dtype=float)

        if initial_state is None:
            initial_reference = self.trajectory.sample(0.0, wheel_theta_ref.copy(), state=state.copy())
            initializer = getattr(self.model, "initial_state_from_reference", None)
            if callable(initializer):
                state = np.asarray(initializer(initial_reference), dtype=float)

        reset_model = getattr(self.model, "reset_runtime_state", None)
        if callable(reset_model):
            reset_model(state.copy())
        self.controller.reset()

        time_log: list[float] = []
        state_log: list[np.ndarray] = []
        reference_log: dict[str, list[np.ndarray]] = {"pose": [], "lookahead_output": []}
        signal_log: dict[str, list[np.ndarray]] = {
            "state_pose": [],
            "lookahead_output": [],
            "tracking_reference_pose": [],
        }
        diagnostic_log: dict[str, list[np.ndarray]] = {}
        diagnostic_keys = {
            "path_cross_track_error",
            "path_heading_error",
            "path_projected_point",
            "adaptation_regressor",
            "adaptation_surface",
            "adaptation_drive",
            "adaptation_gradient_drive",
            "composite_parameter_dot",
            "composite_parameter_target",
            "composite_information_eigenvalues",
            "parameter_dot",
            "adaptation_gate",
            "mass_hat",
            "jc_hat",
            "terrain_mu_hat",
            "terrain_f_r_hat",
            "mass_true",
            "jc_true",
            "terrain_mu_true",
            "terrain_f_r_true",
        }

        number_of_steps = int(np.ceil(duration / dt))
        for step_index in range(number_of_steps + 1):
            time = step_index * dt
            reference = self.trajectory.sample(time, wheel_theta_ref.copy(), state=state.copy())

            observe = getattr(self.model, "observe_state", None)
            if callable(observe):
                controller_state = np.asarray(
                    observe(state.copy(), dt=dt, time=time, reference=reference),
                    dtype=float,
                )
            else:
                controller_state = state.copy()

            controller_step = self.controller.update(controller_state, reference, dt, time)
            prepare_step = getattr(self.model, "prepare_control_step", None)
            runtime_diagnostics: dict[str, np.ndarray] = {}
            if callable(prepare_step):
                step, runtime_diagnostics = prepare_step(
                    state=state.copy(),
                    observed_state=controller_state.copy(),
                    controller_step=controller_step,
                    dt=dt,
                    time=time,
                    reference=reference,
                )
            else:
                step = controller_step

            tracking_pose = np.asarray(step.diagnostics["tracking_reference_pose"], dtype=float)
            tracking_lookahead = np.asarray(step.diagnostics["tracking_reference_z"], dtype=float)
            scenario = self._scenario_reference(reference)
            if scenario is None:
                scenario_pose = tracking_pose
                scenario_lookahead = tracking_lookahead
            else:
                scenario_pose = scenario["pose"]
                scenario_lookahead = scenario["lookahead_output"]

            model_signals = self.model.compute_signals(state, reference)
            time_log.append(time)
            state_log.append(state.copy())
            reference_log["pose"].append(scenario_pose.copy())
            reference_log["lookahead_output"].append(scenario_lookahead.copy())
            signal_log["state_pose"].append(self._pose_from_state(state))
            signal_log["lookahead_output"].append(np.asarray(model_signals["lookahead_output"], dtype=float))
            signal_log["tracking_reference_pose"].append(tracking_pose.copy())

            for source in (step.diagnostics, runtime_diagnostics):
                for key, value in source.items():
                    if key not in diagnostic_keys:
                        continue
                    try:
                        diagnostic_log.setdefault(key, []).append(np.asarray(value, dtype=float))
                    except (TypeError, ValueError):
                        pass

            if step_index < number_of_steps:
                state = self._advance_state(state, step, dt)
                wheel_theta_ref = wheel_theta_ref + dt * step.wheel_omega_ref

        return SimulationResult(
            time=np.asarray(time_log, dtype=float),
            state=np.asarray(state_log, dtype=float),
            reference={key: np.asarray(values, dtype=float) for key, values in reference_log.items()},
            signals={key: np.asarray(values, dtype=float) for key, values in signal_log.items()},
            diagnostics={key: np.asarray(values, dtype=float) for key, values in diagnostic_log.items()},
        )
