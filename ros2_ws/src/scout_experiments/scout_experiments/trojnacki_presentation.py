# Copyright (c) 2026 Alexandru Mina Amariei Cojocaru. All rights reserved.
# No license is granted for use, copying, modification, or distribution without prior written permission.

"""Generate Trojnacki figures from the nominal control-oriented model.

Nominal runs are checked against the tolerances in
:func:`validate_nominal`. Wheel-ground simulations are generated separately
by ``trojnacki_physical_audit.py``.
"""

# This module integrates ControlOrientedTrojnackiPlant. The wheel-ground
# Trojnacki model is evaluated by trojnacki_physical_audit.py.
from __future__ import annotations

import argparse
from dataclasses import dataclass
import math
from pathlib import Path

import matplotlib
matplotlib.use("Agg", force=True)
import matplotlib.pyplot as plt
import numpy as np

from scout_controllers.trojnacki import create_controller
from scout_model_trojnacki import (
    ControlModelParameters,
    ControlOrientedTrojnackiPlant,
)
from .trojnacki_tasks import TASKS, Task

Array = np.ndarray
CONTROLLERS = ("computed_torque", "backstepping", "adaptive_backstepping")


# Raccoglie in una struttura tipizzata le grandezze `task, time, state, reference_pose, pose_error…` usate nella
# campagna di simulazione e grafici Trojnacki, mantenendo coerenti dati e diagnostiche tra le diverse funzioni.
@dataclass
class SimulationLog:
    task: Task
    time: Array
    state: Array
    reference_pose: Array
    pose_error: Array
    scalar_error: Array
    wheel_error: Array
    current_error: Array
    voltage: Array
    parameter_estimate: Array


# Esegue la simulazione prevista dalla campagna di simulazione e grafici Trojnacki, iterando nel tempo tra
# riferimento, controllore e plant e registrando i segnali necessari all'analisi.
def simulate(
    controller_name: str,
    task_name: str,
    *,
    dt: float = 0.005,
    nominal_parameters: ControlModelParameters | None = None,
    true_parameters: ControlModelParameters | None = None,
) -> SimulationLog:
    model = ControlOrientedTrojnackiPlant(nominal_parameters)
    plant = ControlOrientedTrojnackiPlant(true_parameters or model.p)
    task = TASKS[task_name]
    task.reset()
    controller = create_controller(controller_name, model)
    if controller_name == "adaptive_backstepping" and true_parameters is not None:
        controller.enable_parameter_identification()

    state = plant.pack(task.initial_pose(), np.zeros(3), np.zeros(4), np.zeros(4))
    size = int(task.duration / dt) + 1
    time = np.arange(size) * dt
    states = np.zeros((size, 14))
    references = np.zeros((size, 3))
    pose_errors = np.zeros((size, 3))
    scalar_errors = np.zeros(size)
    wheel_errors = np.zeros((size, 4))
    current_errors = np.zeros((size, 4))
    voltages = np.zeros((size, 4))
    estimates = np.zeros((size, 2))

    for index, instant in enumerate(time):
        sample = task.sample(float(instant), state, plant)
        voltage = controller.command(state, sample, dt)
        pose, _nu, wheel_speed, current = plant.unpack(state)
        pose_error = controller.pose_error_body(pose, sample.q_ref)
        wheel_reference = np.asarray(controller.last["w_ref"])
        current_reference = np.asarray(controller.last["i_ref"])

        states[index] = state
        references[index] = sample.q_ref
        pose_errors[index] = pose_error
        scalar_errors[index] = (
            abs(sample.path_error) if sample.mode == "path" else np.linalg.norm(pose_error[:2])
        )
        wheel_errors[index] = wheel_reference - wheel_speed
        current_errors[index] = current_reference - current
        voltages[index] = voltage
        estimates[index] = np.asarray(controller.last["theta_hat"])

        if index + 1 < size:
            next_state = plant.rk4(state, voltage, dt)
            if hasattr(controller, "adapt_after_step"):
                controller.adapt_after_step(state, voltage, next_state, dt)
            state = next_state
            if not np.all(np.isfinite(state)):
                raise RuntimeError(f"Trojnacki state became non-finite in {controller_name}/{task_name}")

    return SimulationLog(
        task,
        time,
        states,
        references,
        pose_errors,
        scalar_errors,
        wheel_errors,
        current_errors,
        voltages,
        estimates,
    )


# Calcola le metriche finali dai log della simulazione, sintetizzando errori di tracking e altre grandezze usate per
# confrontare i controllori.
def final_metrics(log: SimulationLog) -> dict[str, float]:
    wheel_norm = np.linalg.norm(log.wheel_error, axis=1)
    current_norm = np.linalg.norm(log.current_error, axis=1)
    if log.task.name == "trajectory8":
        moving_end = float(getattr(log.task, "motion_duration", log.task.duration))
    elif log.task.name == "path8":
        moving_end = float(getattr(log.task, "stop_start", log.task.duration))
    else:
        moving_end = float(log.task.duration)
    moving = (log.time >= min(5.0, 0.25 * moving_end)) & (log.time <= moving_end)
    if not np.any(moving):
        moving = np.ones_like(log.time, dtype=bool)
    return {
        "position_or_path": float(log.scalar_error[-1]),
        "yaw": float(abs(log.pose_error[-1, 2])),
        "wheel": float(wheel_norm[-1]),
        "current": float(current_norm[-1]),
        "max_voltage": float(np.max(np.abs(log.voltage))),
        "moving_position_rms": float(np.sqrt(np.mean(log.scalar_error[moving] ** 2))),
        "moving_yaw_rms": float(np.sqrt(np.mean(log.pose_error[moving, 2] ** 2))),
        "moving_wheel_rms": float(np.sqrt(np.mean(wheel_norm[moving] ** 2))),
    }


# Verifica automaticamente che il caso nominale soddisfi le soglie di prestazione attese e segnala risultati
# incompatibili con la campagna.
def validate_nominal(controller_name: str, logs: dict[str, SimulationLog]) -> None:
    """Validate convergence and tracking over the whole informative interval.

    Final samples alone are insufficient because a stopped reference can hide
    poor tracking.  The checks below therefore combine asymptotic residuals
    with RMS errors while the reference is moving.
    """
    final_limits = {
        "posture": (1.0e-7, 1.0e-7),
        "trajectory8": (2.0e-6, 2.0e-7),
        "path8": (1.0e-7, 1.0e-7),
    }
    moving_limits = {
        "posture": (0.12, 0.12, 4.0),
        "trajectory8": (3.0e-3, 2.0e-2, 1.5e-1),
        "path8": (1.2e-3, 2.0e-2, 1.5e-1),
    }
    for task_name, log in logs.items():
        metrics = final_metrics(log)
        position_limit, yaw_limit = final_limits[task_name]
        if metrics["position_or_path"] > position_limit or metrics["yaw"] > yaw_limit:
            raise RuntimeError(
                f"Nominal convergence failed for {controller_name}/{task_name}: {metrics}"
            )
        if metrics["wheel"] > 1.0e-4 or metrics["current"] > 1.0e-4:
            raise RuntimeError(
                f"Internal-loop convergence failed for {controller_name}/{task_name}: {metrics}"
            )
        position_rms, yaw_rms, wheel_rms = moving_limits[task_name]
        if (
            metrics["moving_position_rms"] > position_rms
            or metrics["moving_yaw_rms"] > yaw_rms
            or metrics["moving_wheel_rms"] > wheel_rms
        ):
            raise RuntimeError(
                f"Moving-interval validation failed for {controller_name}/{task_name}: {metrics}"
            )
        if metrics["max_voltage"] > 32.0 + 1.0e-9:
            raise RuntimeError(
                f"Voltage limit exceeded for {controller_name}/{task_name}: {metrics}"
            )


# Salva la figura relativa a figure applicando layout e impostazioni grafiche della campagna e chiudendo la figura
# dopo la scrittura.
def save_figure(figure: plt.Figure, path: Path) -> None:
    figure.tight_layout()
    figure.savefig(path, dpi=200, bbox_inches="tight")
    plt.close(figure)


# Genera il grafico relativo a nominal, selezionando dai risultati le serie necessarie e mantenendo stile, assi e
# confronti coerenti con la campagna.
def plot_nominal(controller_name: str, logs: dict[str, SimulationLog], output: Path) -> None:
    labels = {"posture": "postura", "trajectory8": "traiettoria a otto", "path8": "path a otto"}
    figure, axes = plt.subplots(1, 3, figsize=(13.8, 4.1))
    for axis, task_name in zip(axes, ("posture", "trajectory8", "path8")):
        log = logs[task_name]
        if task_name == "path8" and hasattr(log.task, "path"):
            path = np.asarray(getattr(log.task, "path"), dtype=float)
            closed_path = np.vstack((path, path[0]))
            axis.plot(closed_path[:, 0], closed_path[:, 1], "--", label="path")
        else:
            axis.plot(log.reference_pose[:, 0], log.reference_pose[:, 1], "--", label="riferimento")
        axis.plot(log.state[:, 0], log.state[:, 1], label="robot")
        axis.scatter(
            log.state[0, 0], log.state[0, 1], marker="*", s=85, label="inizio robot"
        )
        axis.scatter(
            log.reference_pose[0, 0],
            log.reference_pose[0, 1],
            s=35,
            label="inizio riferimento",
        )
        axis.scatter(
            log.state[-1, 0], log.state[-1, 1], marker="o", s=35, label="fine robot"
        )
        axis.set_title(labels[task_name])
        axis.set_aspect("equal", adjustable="box")
        axis.set_xlabel("x [m]")
        axis.set_ylabel("y [m]")
        axis.grid(True, alpha=0.3)
    axes[0].legend(fontsize=7)
    figure.suptitle(f"Trojnacki nominale - {controller_name.replace('_', ' ')}")
    save_figure(figure, output / f"troj_v8_{controller_name}_geom.png")

    figure, axes = plt.subplots(3, 1, figsize=(10.8, 8.4))
    for axis, task_name in zip(axes, ("posture", "trajectory8", "path8")):
        log = logs[task_name]
        wheel_error = np.linalg.norm(log.wheel_error, axis=1)
        current_error = np.linalg.norm(log.current_error, axis=1)
        if task_name == "path8":
            increments = np.linalg.norm(np.diff(log.state[:, :2], axis=0), axis=1)
            abscissa = np.concatenate(([0.0], np.cumsum(increments)))
            axis.semilogy(abscissa, np.maximum(log.scalar_error, 1.0e-12), label="distanza dal path")
            axis.semilogy(abscissa, np.maximum(abs(log.pose_error[:, 2]), 1.0e-12), label="errore tangente")
            axis.set_xlabel("spazio percorso [m]")
        else:
            axis.semilogy(log.time, np.maximum(log.scalar_error, 1.0e-12), label="errore posizione")
            axis.semilogy(log.time, np.maximum(abs(log.pose_error[:, 2]), 1.0e-12), label="errore orientazione")
            axis.semilogy(log.time, np.maximum(wheel_error, 1.0e-12), label="errore ruote")
            axis.semilogy(log.time, np.maximum(current_error, 1.0e-12), label="errore correnti")
            axis.set_xlabel("tempo [s]")
        axis.set_title(labels[task_name])
        axis.grid(True, which="both", alpha=0.3)
        axis.legend(fontsize=8, ncol=2)
    figure.suptitle(f"Trojnacki nominale - {controller_name.replace('_', ' ')}: errori")
    save_figure(figure, output / f"troj_v8_{controller_name}_err.png")

    model = ControlOrientedTrojnackiPlant()
    figure, axes = plt.subplots(2, 1, figsize=(10.2, 5.8), sharex=True)
    for task_name in ("posture", "trajectory8", "path8"):
        log = logs[task_name]
        axes[0].plot(log.time, np.max(abs(log.voltage), axis=1), label=labels[task_name])
        residual = (model.H @ log.state[:, 6:10].T).T - log.state[:, 3:6]
        axes[1].plot(log.time, np.linalg.norm(residual, axis=1), label=labels[task_name])
    axes[0].set_ylabel("max |U_i| [V]")
    axes[1].set_ylabel("||H omega_w - nu||")
    axes[1].set_xlabel("tempo [s]")
    for axis in axes:
        axis.grid(True, alpha=0.3)
        axis.legend(fontsize=8)
    figure.suptitle(
        f"Trojnacki nominale - {controller_name.replace('_', ' ')}: "
        "tensione e residuo del modello orientato al controllo"
    )
    save_figure(figure, output / f"troj_v8_{controller_name}_voltage_slip.png")

    # if controller_name == "adaptive_backstepping":
    #     parameters = ControlModelParameters()
    #     figure, axes = plt.subplots(2, 1, figsize=(9.5, 6.0), sharex=True)
    #     for task_name in ("posture", "trajectory8", "path8"):
    #         log = logs[task_name]
    #         axes[0].plot(log.time, log.parameter_estimate[:, 0], label=labels[task_name])
    #         axes[1].plot(log.time, log.parameter_estimate[:, 1], label=labels[task_name])
    #     axes[0].axhline(parameters.resistance, linestyle="--", label="valore nominale")
    #     axes[1].axhline(parameters.back_emf_gear, linestyle="--", label="valore nominale")
    #     axes[0].set_ylabel("R [ohm]")
    #     axes[1].set_ylabel("k_e n_d")
    #     axes[1].set_xlabel("tempo [s]")
    #     for axis in axes:
    #         axis.grid(True, alpha=0.3)
    #         axis.legend(fontsize=8)
    #     figure.suptitle("Adaptive backstepping: stime nel caso nominale")
    #     save_figure(figure, output / "troj_v8_adaptive_backstepping_estimates.png")


# Genera il grafico relativo a controller mismatch, selezionando dai risultati le serie necessarie e mantenendo
# stile, assi e confronti coerenti con la campagna.
def plot_controller_mismatch(controller_name: str, output: Path) -> None:
    nominal = ControlModelParameters()
    perturbed = nominal.with_electrical_parameters(
        resistance=1.32 * nominal.resistance,
        back_emf_gear=0.82 * nominal.back_emf_gear,
    )
    nominal_log = simulate(controller_name, "trajectory8", nominal_parameters=nominal)
    mismatch_log = simulate(
        controller_name,
        "trajectory8",
        nominal_parameters=nominal,
        true_parameters=perturbed,
    )
    prefix = f"troj_v11_{controller_name}_mismatch_compare"
    figure, axis = plt.subplots(figsize=(6.5, 4.7))
    axis.plot(nominal_log.reference_pose[:, 0], nominal_log.reference_pose[:, 1], "--", label="riferimento")
    axis.plot(nominal_log.state[:, 0], nominal_log.state[:, 1], label="nominale")
    axis.plot(mismatch_log.state[:, 0], mismatch_log.state[:, 1], label="mismatch elettrico")
    axis.scatter(
        nominal_log.state[0, 0],
        nominal_log.state[0, 1],
        marker="*",
        s=75,
        label="inizio robot",
    )
    axis.scatter(
        nominal_log.reference_pose[0, 0],
        nominal_log.reference_pose[0, 1],
        s=30,
        label="inizio riferimento",
    )
    axis.set_aspect("equal", adjustable="box")
    axis.set_xlabel("x [m]")
    axis.set_ylabel("y [m]")
    axis.grid(True, alpha=0.3)
    axis.legend(fontsize=8)
    save_figure(figure, output / f"{prefix}_geom.png")

    figure, axes = plt.subplots(3, 1, figsize=(9.8, 7.2), sharex=True)
    for label, log in (("nominale", nominal_log), ("mismatch elettrico", mismatch_log)):
        axes[0].semilogy(log.time, np.maximum(log.scalar_error, 1.0e-12), label=label)
        axes[1].semilogy(log.time, np.maximum(np.linalg.norm(log.wheel_error, axis=1), 1.0e-12), label=label)
        axes[2].semilogy(log.time, np.maximum(np.linalg.norm(log.current_error, axis=1), 1.0e-12), label=label)
    axes[0].set_ylabel("errore posizione")
    axes[1].set_ylabel("errore ruote")
    axes[2].set_ylabel("errore correnti")
    axes[2].set_xlabel("tempo [s]")
    for axis in axes:
        axis.grid(True, which="both", alpha=0.3)
        axis.legend(fontsize=8)
    figure.suptitle(f"{controller_name.replace('_', ' ')}: effetto del mismatch elettrico")
    save_figure(figure, output / f"{prefix}_err.png")


# Genera il grafico relativo a adaptive mismatch, selezionando dai risultati le serie necessarie e mantenendo stile,
# assi e confronti coerenti con la campagna.
def plot_adaptive_mismatch(output: Path) -> None:
    nominal = ControlModelParameters()
    perturbed = nominal.with_electrical_parameters(
        resistance=1.32 * nominal.resistance,
        back_emf_gear=0.82 * nominal.back_emf_gear,
    )
    log = simulate(
        "adaptive_backstepping",
        "trajectory8",
        # The electrical integral regression uses endpoint quadrature.  A
        # 2-ms validation step keeps that discretization error below the
        # plotting resolution and makes the parameter-convergence claim a
        # property of the continuous design rather than of a coarse solver.
        dt=0.002,
        nominal_parameters=nominal,
        true_parameters=perturbed,
    )
    figure, axes = plt.subplots(2, 1, figsize=(9.2, 5.7), sharex=True)
    axes[0].plot(log.time, log.parameter_estimate[:, 0], label="stima")
    axes[0].axhline(perturbed.resistance, linestyle="--", label="valore vero perturbato")
    axes[0].axhline(nominal.resistance, linestyle=":", label="valore nominale")
    axes[1].plot(log.time, log.parameter_estimate[:, 1], label="stima")
    axes[1].axhline(perturbed.back_emf_gear, linestyle="--", label="valore vero perturbato")
    axes[1].axhline(nominal.back_emf_gear, linestyle=":", label="valore nominale")
    axes[0].set_ylabel("R [ohm]")
    axes[1].set_ylabel("k_e n_d")
    axes[1].set_xlabel("tempo [s]")
    for axis in axes:
        axis.grid(True, alpha=0.3)
        axis.legend(fontsize=8)
    figure.suptitle("Adaptive backstepping: convergenza con mismatch elettrico")
    save_figure(figure, output / "troj_v11_adaptive_mismatch_estimates.png")
    # Compatibility with the names already used by older TeX versions.
    figure, axes = plt.subplots(2, 1, figsize=(9.2, 5.7), sharex=True)
    axes[0].plot(log.time, log.parameter_estimate[:, 0])
    axes[0].axhline(perturbed.resistance, linestyle="--")
    axes[1].plot(log.time, log.parameter_estimate[:, 1])
    axes[1].axhline(perturbed.back_emf_gear, linestyle="--")
    axes[1].set_xlabel("tempo [s]")
    axes[0].set_ylabel("R [ohm]")
    axes[1].set_ylabel("k_e n_d")
    for axis in axes:
        axis.grid(True, alpha=0.3)
    save_figure(figure, output / "troj_v8_adaptive_mismatch_estimates.png")


# Genera il grafico relativo a persistent excitation identification, selezionando dai risultati le serie necessarie
# e mantenendo stile, assi e confronti coerenti con la campagna.
def plot_persistent_excitation_identification(output: Path) -> None:
    nominal = ControlModelParameters()
    true_parameters = nominal.with_electrical_parameters(
        resistance=1.32 * nominal.resistance,
        back_emf_gear=0.82 * nominal.back_emf_gear,
    )
    dt = 0.002
    duration = 36.0
    time = np.arange(int(duration / dt) + 1) * dt
    prior = 10.0
    information = prior * np.eye(2)
    information_vector = prior * np.array([nominal.resistance, nominal.back_emf_gear])
    current = np.zeros(4)
    estimates = np.zeros((len(time), 2))
    for index, instant in enumerate(time):
        wheel_speed = np.array(
            [
                2.2 * math.sin(0.55 * instant) + 0.8 * math.sin(1.7 * instant),
                -1.9 * math.sin(0.72 * instant + 0.4) + 0.7 * math.cos(1.3 * instant),
                1.5 * math.cos(0.48 * instant) - 0.6 * math.sin(1.9 * instant),
                -2.1 * math.cos(0.63 * instant + 0.2) + 0.5 * math.sin(2.2 * instant),
            ]
        )
        voltage = np.array(
            [
                5.0 * math.sin(0.9 * instant) + 1.6 * math.sin(2.4 * instant),
                -4.6 * math.cos(0.7 * instant) + 1.4 * math.sin(2.1 * instant),
                4.2 * math.sin(1.1 * instant + 0.5) - 1.2 * math.cos(2.5 * instant),
                -4.8 * math.sin(0.85 * instant + 0.2) + 1.0 * math.cos(2.7 * instant),
            ]
        )
        current_dot = (
            voltage
            - true_parameters.resistance * current
            - true_parameters.back_emf_gear * wheel_speed
        ) / true_parameters.inductance
        regression_output = voltage - nominal.inductance * current_dot
        for wheel in range(4):
            regressor = np.array([current[wheel], wheel_speed[wheel]])
            information += dt * np.outer(regressor, regressor)
            information_vector += dt * regressor * regression_output[wheel]
        estimates[index] = np.linalg.solve(information, information_vector)
        current += dt * current_dot

    figure, axes = plt.subplots(2, 1, figsize=(9.2, 5.7), sharex=True)
    axes[0].plot(time, estimates[:, 0], label="stima")
    axes[0].axhline(true_parameters.resistance, linestyle="--", label="valore vero")
    axes[1].plot(time, estimates[:, 1], label="stima")
    axes[1].axhline(true_parameters.back_emf_gear, linestyle="--", label="valore vero")
    axes[0].set_ylabel("R [ohm]")
    axes[1].set_ylabel("k_e n_d")
    axes[1].set_xlabel("tempo [s]")
    for axis in axes:
        axis.grid(True, alpha=0.3)
        axis.legend(fontsize=8)
    figure.suptitle("Identificazione elettrica con eccitazione persistente")
    save_figure(figure, output / "troj_v11_adaptive_electrical_id_estimates.png")
    # Compatibility name.
    figure, axes = plt.subplots(2, 1, figsize=(9.2, 5.7), sharex=True)
    axes[0].plot(time, estimates[:, 0])
    axes[0].axhline(true_parameters.resistance, linestyle="--")
    axes[1].plot(time, estimates[:, 1])
    axes[1].axhline(true_parameters.back_emf_gear, linestyle="--")
    axes[1].set_xlabel("tempo [s]")
    axes[0].set_ylabel("R [ohm]")
    axes[1].set_ylabel("k_e n_d")
    for axis in axes:
        axis.grid(True, alpha=0.3)
    save_figure(figure, output / "troj_v8_adaptive_electrical_id_estimates.png")


# Orchestra l'intera campagna di simulazione e grafici Trojnacki: esegue gli esperimenti previsti, valida i
# risultati e produce le figure o i file finali.
def generate_trojnacki(output_dir: str | Path, dt: float = 0.005) -> None:
    output = Path(output_dir)
    output.mkdir(parents=True, exist_ok=True)
    for controller_name in CONTROLLERS:
        logs = {
            task_name: simulate(controller_name, task_name, dt=dt)
            for task_name in ("posture", "trajectory8", "path8")
        }
        validate_nominal(controller_name, logs)
        plot_nominal(controller_name, logs, output)
        print(f"[Trojnacki] {controller_name}")
        for task_name, log in logs.items():
            print(f"  {task_name}: {final_metrics(log)}")

    plot_controller_mismatch("computed_torque", output)
    plot_controller_mismatch("backstepping", output)
    plot_adaptive_mismatch(output)
    plot_persistent_excitation_identification(output)


# Punto di ingresso dell'eseguibile: interpreta gli argomenti da riga di comando e avvia la campagna di simulazione
# e grafici Trojnacki producendo i file di risultato previsti.
def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--output-dir", default="results/figs")
    parser.add_argument("--dt", type=float, default=0.005)
    arguments = parser.parse_args()
    generate_trojnacki(arguments.output_dir, arguments.dt)


if __name__ == "__main__":
    main()
