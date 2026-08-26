# Copyright (c) 2026 Alexandru Mina Amariei Cojocaru. All rights reserved.
# No license is granted for use, copying, modification, or distribution without prior written permission.

from __future__ import annotations

import argparse
import math
from pathlib import Path

import matplotlib
matplotlib.use("Agg", force=True)
import matplotlib.pyplot as plt
from matplotlib.patches import Polygon
import numpy as np

from .controllers import ControllerLimits, DynamicGains, KinematicGains
from .experiments import build_experiment_specs
from .model import Geometry, PlantParameters
from .model_selection import save_model_limit_figures
from .simulation import ExperimentResult, simulate_dynamic, simulate_kinematic


KINEMATIC_METHODS = (
    "approximate_linearization",
    "clf",
    "exact_feedback_linearization",
)
DYNAMIC_CONTROLLERS = (
    "independent_channel_pd",
    "computed_torque",
    "backstepping",
)

LABELS = {
    "approximate_linearization": "Linearizzazione approssimata",
    "clf": "CLF",
    "exact_feedback_linearization": "Feedback linearization",
    "independent_channel_pd": "PD",
    "computed_torque": "Computed torque",
    "backstepping": "Backstepping",
}

COLORS = {
    "approximate_linearization": "C0",
    "clf": "C2",
    "exact_feedback_linearization": "C4",
    "independent_channel_pd": "C0",
    "computed_torque": "C1",
    "backstepping": "C2",
}

TASK_TITLES = {
    "posture_control": "Controllo di postura",
    "trajectory_tracking": "Trajectory tracking - figura a otto",
    "path_following": "Path following - circonferenza",
}


# Applica lo stile grafico comune usato nelle figure della presentazione, impostando griglia, etichette e aspetto
# degli assi in modo uniforme tra tutti i plot generati dalla campagna.
def _style() -> None:
    plt.rcParams.update(
        {
            "figure.figsize": (13.33, 7.5),
            "figure.dpi": 110,
            "savefig.dpi": 190,
            "font.size": 11,
            "axes.titlesize": 13,
            "axes.labelsize": 11,
            "legend.fontsize": 9,
            "axes.grid": True,
            "grid.alpha": 0.24,
            "lines.linewidth": 2.0,
        }
    )


# Normalizza una sequenza di angoli nell'intervallo principale, così gli errori di orientamento nei grafici non
# mostrano salti artificiali di 2pi.
def _wrap(angle: np.ndarray | float) -> np.ndarray | float:
    return np.arctan2(np.sin(angle), np.cos(angle))


# Calcola l'ascissa curvilinea cumulativa di una traiettoria a partire dai punti XY; viene usata come coordinata
# orizzontale nei grafici in cui interessa confrontare l'errore rispetto alla distanza percorsa invece che rispetto al
# tempo.
def _arc_length(result: ExperimentResult) -> np.ndarray:
    points = np.asarray(result.reference_pose[:, :2], dtype=float)
    if len(points) < 2:
        return np.zeros(len(points), dtype=float)
    increments = np.linalg.norm(np.diff(points, axis=0), axis=1)
    increments = np.where(np.isfinite(increments), increments, 0.0)
    increments = np.where(increments > 0.5, 0.0, increments)
    return np.concatenate(([0.0], np.cumsum(increments)))


# Ricava dal risultato di simulazione gli errori di posizione, orientamento e tracking necessari ai grafici,
# scegliendo la formulazione coerente con il task eseguito (postura, traiettoria o path following).
def _errors(result: ExperimentResult) -> tuple[np.ndarray, np.ndarray]:
    if result.spec.task == "path_following":
        return (
            np.asarray(result.task_error[:, 0], dtype=float),
            np.asarray(result.task_error[:, 1], dtype=float),
        )
    if result.spec.task == "posture_control":
        goal = np.asarray(result.spec.goal, dtype=float)
        position = np.linalg.norm(result.state[:, :2] - goal[:2], axis=1)
        heading = np.abs(_wrap(result.state[:, 2] - goal[2]))
        return position, np.asarray(heading, dtype=float)
    position = np.linalg.norm(result.state[:, :2] - result.reference_pose[:, :2], axis=1)
    heading = _wrap(result.state[:, 2] - result.reference_pose[:, 2])
    return position, np.asarray(heading, dtype=float)


# Costruisce i vertici di una sagoma orientata del robot a partire da posizione e heading, così la posa può essere
# disegnata nel piano senza dipendere da un modello grafico esterno.
def _pose_vertices(pose: np.ndarray, length: float) -> np.ndarray:
    x, y, theta = (float(value) for value in pose[:3])
    body = np.array(
        [[0.58 * length, 0.0], [-0.42 * length, 0.36 * length], [-0.42 * length, -0.36 * length]]
    )
    rotation = np.array(
        [[math.cos(theta), -math.sin(theta)], [math.sin(theta), math.cos(theta)]]
    )
    return body @ rotation.T + np.array([x, y])


# Disegna su un asse una singola posa del robot usando i vertici calcolati da `_pose_vertices`, permettendo di
# evidenziare configurazioni iniziali, intermedie o finali nelle figure di tracking.
def _draw_pose(ax: plt.Axes, pose: np.ndarray, label: str, color: str, *, fill: str, style: str = "-") -> None:
    length = 0.35
    patch = Polygon(
        _pose_vertices(pose, length),
        closed=True,
        edgecolor=color,
        facecolor=fill,
        linewidth=2.0,
        linestyle=style,
        label=label,
        zorder=5,
    )
    ax.add_patch(patch)
    x, y, theta = (float(value) for value in pose[:3])
    ax.plot(
        [x, x + 0.78 * length * math.cos(theta)],
        [y, y + 0.78 * length * math.sin(theta)],
        color=color,
        linewidth=1.4,
        linestyle=style,
        zorder=6,
    )


# Genera la figura dedicata alla regolazione di postura, mostrando evoluzione della posa e degli errori fino al
# raggiungimento della configurazione obiettivo.
def _plot_posture(ax: plt.Axes, result: ExperimentResult) -> None:
    goal = np.asarray(result.spec.goal, dtype=float)
    start = np.asarray(result.state[0, :3], dtype=float)
    final = np.asarray(result.state[-1, :3], dtype=float)
    _draw_pose(ax, start, "posa iniziale", "0.25", fill="white")
    _draw_pose(ax, goal, "posa desiderata", "C2", fill="white", style="--")
    _draw_pose(ax, final, "posa finale", "C3", fill="C3")
    points = np.vstack((start[:2], goal[:2], final[:2]))
    span = max(float(np.ptp(points[:, 0])), float(np.ptp(points[:, 1])), 1.0)
    margin = 0.35 * span + 0.4
    ax.set_xlim(float(points[:, 0].min()) - margin, float(points[:, 0].max()) + margin)
    ax.set_ylim(float(points[:, 1].min()) - margin, float(points[:, 1].max()) + margin)
    ax.set_aspect("equal", adjustable="box")
    ax.set_xlabel("x [m]")
    ax.set_ylabel("y [m]")


# Genera il confronto geometrico tra riferimento e traiettoria simulata per trajectory tracking o path following,
# includendo le grandezze di errore più utili a valutare visivamente la qualità dell'inseguimento.
def _plot_geometry(ax: plt.Axes, result: ExperimentResult) -> None:
    ax.plot(result.reference_pose[:, 0], result.reference_pose[:, 1], "--", color="black", label="riferimento")
    ax.plot(result.state[:, 0], result.state[:, 1], color=COLORS[result.spec.controller], label="robot")
    ax.scatter(result.state[0, 0], result.state[0, 1], marker="o", color="0.35", s=50, label="inizio")
    ax.scatter(result.state[-1, 0], result.state[-1, 1], marker="s", color="C3", s=50, label="fine")
    ax.set_aspect("equal", adjustable="box")
    ax.set_xlabel("x [m]")
    ax.set_ylabel("y [m]")


# Centralizza il salvataggio delle figure: applica il layout finale, scrive il file nella cartella richiesta con il
# DPI scelto e chiude la figura per evitare accumulo di risorse durante la generazione dell'intera campagna.
def _save(fig: plt.Figure, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, bbox_inches="tight")
    plt.close(fig)


# Seleziona dall'elenco degli esperimenti quelli richiesti per una specifica figura o confronto, li esegue con il
# passo di simulazione indicato e restituisce i risultati indicizzati in modo da poterli riutilizzare nei plot
# successivi.
def _run_selected(dt: float) -> dict[str, ExperimentResult]:
    model = PlantParameters()
    nominal_plant = model
    mismatch_plant = PlantParameters(
        mass=1.50 * model.mass,
        inertia=1.50 * model.inertia,
        linear_drag=1.50 * model.linear_drag,
        yaw_drag=1.50 * model.yaw_drag,
    )
    limits = ControllerLimits(max_v=2.0, max_omega=3.0, max_force=120.0, max_yaw_torque=35.0)
    kinematic_gains = KinematicGains()
    dynamic_gains = DynamicGains()
    results: dict[str, ExperimentResult] = {}
    specs = build_experiment_specs(model, nominal_plant, mismatch_plant)
    for index, spec in enumerate(specs, start=1):
        print(f"[uniciclo {index}/{len(specs)}] {spec.experiment_id}", flush=True)
        if spec.category == "kinematic":
            result = simulate_kinematic(spec, dt, limits, kinematic_gains)
        else:
            result = simulate_dynamic(spec, dt, limits, dynamic_gains, kinematic_gains)
        if not np.isfinite(result.state).all():
            raise RuntimeError(f"Stato non finito in {spec.experiment_id}")
        results[spec.experiment_id] = result
    return results


# Esegue e salva i confronti relativi ai controllori cinematici dell'uniciclo, organizzando le figure di postura,
# trajectory tracking e path following necessarie alla parte cinematica della presentazione.
def _kinematic_figures(results: dict[str, ExperimentResult], out: Path) -> None:
    names = {
        "approximate_linearization": "approx",
        "clf": "clf",
        "exact_feedback_linearization": "fl",
    }
    for method in KINEMATIC_METHODS:
        path_result = results[f"KIN_PATH_CIRCLE_{method.upper()}_FAR"]
        traj_result = results[f"KIN_TRAJECTORY_FIGURE_EIGHT_{method.upper()}_FAR"]

        fig, axes = plt.subplots(1, 2, figsize=(13.33, 7.5))
        _plot_geometry(axes[0], path_result)
        _plot_geometry(axes[1], traj_result)
        axes[0].set_title("Path following - circonferenza")
        axes[1].set_title("Trajectory tracking - figura a otto")
        handles, labels = axes[0].get_legend_handles_labels()
        fig.legend(handles, labels, loc="lower center", ncol=4, frameon=False)
        fig.suptitle(f"Uniciclo cinematico - {LABELS[method]}")
        fig.tight_layout(rect=(0, 0.08, 1, 0.94))
        _save(fig, out / f"uni_pf_{names[method]}_geom.png")

        path_primary, path_heading = _errors(path_result)
        traj_primary, traj_heading = _errors(traj_result)
        s = _arc_length(path_result)
        fig, axes = plt.subplots(2, 2, figsize=(13.33, 7.5))
        axes[0, 0].plot(s, path_primary, color=COLORS[method])
        axes[1, 0].plot(s, path_heading, color=COLORS[method])
        axes[0, 1].plot(traj_result.time, traj_primary, color=COLORS[method])
        axes[1, 1].plot(traj_result.time, traj_heading, color=COLORS[method])
        axes[0, 0].set_title("Path: errore cross-track")
        axes[1, 0].set_title("Path: errore rispetto alla tangente")
        axes[0, 1].set_title("Traiettoria: errore di posizione")
        axes[1, 1].set_title("Traiettoria: errore angolare")
        axes[0, 0].set_ylabel("e_n [m]")
        axes[1, 0].set_ylabel("e_psi [rad]")
        axes[0, 1].set_ylabel("||e_p|| [m]")
        axes[1, 1].set_ylabel("e_theta [rad]")
        axes[0, 0].set_xlabel("ascissa curvilinea s [m]")
        axes[1, 0].set_xlabel("ascissa curvilinea s [m]")
        axes[0, 1].set_xlabel("tempo [s]")
        axes[1, 1].set_xlabel("tempo [s]")
        fig.suptitle(f"Uniciclo cinematico - {LABELS[method]}: errori")
        fig.tight_layout(rect=(0, 0, 1, 0.94))
        _save(fig, out / f"uni_pf_{names[method]}_errors.png")


# Esegue gli esperimenti con i controllori dinamici e genera le figure che confrontano PD, computed torque e
# backstepping, includendo i casi nominali e quelli con mismatch previsti dalla campagna.
def _dynamic_figures(results: dict[str, ExperimentResult], out: Path) -> None:
    task_tokens = {
        "posture_control": "POSTURE",
        "trajectory_tracking": "TRAJECTORY_FIGURE_EIGHT",
        "path_following": "PATH_CIRCLE",
    }
    names = {
        "independent_channel_pd": "01_pd",
        "computed_torque": "02_ct",
        "backstepping": "03_bs",
    }
    for controller in DYNAMIC_CONTROLLERS:
        for condition, suffix in (("NOMINAL", "nominale"), ("SEVERE_MISMATCH", "mismatch")):
            fig, axes = plt.subplots(1, 3, figsize=(13.33, 7.5))
            for ax, (task, token) in zip(axes, task_tokens.items()):
                result = results[f"DYN_{token}_{controller.upper()}_{condition}"]
                if task == "posture_control":
                    _plot_posture(ax, result)
                else:
                    _plot_geometry(ax, result)
                ax.set_title(TASK_TITLES[task])
            handles, labels = axes[-1].get_legend_handles_labels()
            fig.legend(handles, labels, loc="lower center", ncol=4, frameon=False)
            fig.suptitle(f"Uniciclo dinamico - {LABELS[controller]}: {suffix}")
            fig.tight_layout(rect=(0, 0.08, 1, 0.94))
            geom_index = "01" if condition == "NOMINAL" else "03"
            _save(fig, out / f"uni_dyn_{names[controller]}_{geom_index}_{suffix}_geometrie.png")

            fig, axes = plt.subplots(2, 3, figsize=(13.33, 7.5))
            for col, (task, token) in enumerate(task_tokens.items()):
                result = results[f"DYN_{token}_{controller.upper()}_{condition}"]
                primary, heading = _errors(result)
                x_axis = _arc_length(result) if task == "path_following" else result.time
                axes[0, col].plot(x_axis, primary, color=COLORS[controller])
                axes[1, col].plot(x_axis, heading, color=COLORS[controller])
                axes[0, col].set_title(TASK_TITLES[task])
                axes[0, col].set_ylabel("errore metrico [m]")
                axes[1, col].set_ylabel("errore angolare [rad]")
                axes[1, col].set_xlabel("ascissa curvilinea s [m]" if task == "path_following" else "tempo [s]")
            fig.suptitle(f"Uniciclo dinamico - {LABELS[controller]}: errori, {suffix}")
            fig.tight_layout(rect=(0, 0, 1, 0.94))
            error_index = "02" if condition == "NOMINAL" else "04"
            _save(fig, out / f"uni_dyn_{names[controller]}_{error_index}_{suffix}_errori.png")


# Esegue gli esperimenti di adaptive backstepping e produce i grafici dedicati sia alle prestazioni di tracking sia
# alla convergenza delle stime dei parametri dinamici durante l'identificazione.
def _adaptive_figures(result: ExperimentResult, out: Path) -> None:
    true_values = np.array(
        [result.spec.plant.mass, result.spec.plant.inertia, result.spec.plant.linear_drag, result.spec.plant.yaw_drag],
        dtype=float,
    )
    ratio = result.parameter_estimates[:, :4] / true_values

    fig, ax = plt.subplots(figsize=(13.33, 7.5))
    ax.plot(result.reference_pose[:, 0], result.reference_pose[:, 1], "--", color="black", label="riferimento")
    ax.plot(result.state[:, 0], result.state[:, 1], color="C3", label="robot")
    ax.scatter(result.state[0, 0], result.state[0, 1], color="0.35", marker="o", label="inizio")
    ax.scatter(result.state[-1, 0], result.state[-1, 1], color="C3", marker="s", label="fine")
    ax.set_aspect("equal", adjustable="box")
    ax.set_xlabel("x [m]")
    ax.set_ylabel("y [m]")
    ax.set_title("Adaptive backstepping - traiettoria eccitante")
    ax.legend(loc="lower center", ncol=4, frameon=False)
    fig.tight_layout()
    _save(fig, out / "41_04_abs_05_mismatch_traiettoria.png")

    pos_error = np.linalg.norm(result.state[:, :2] - result.reference_pose[:, :2], axis=1)
    heading_error = np.abs(_wrap(result.state[:, 2] - result.reference_pose[:, 2]))
    fig, axes = plt.subplots(2, 2, figsize=(13.33, 7.5))
    axes[0, 0].plot(result.time, pos_error)
    axes[0, 1].plot(result.time, heading_error)
    axes[1, 0].plot(result.time, np.abs(result.task_error[:, 0]), label="|v_r-v|")
    axes[1, 0].plot(result.time, np.abs(result.task_error[:, 1]), "--", label="|omega_r-omega|")
    axes[1, 1].plot(result.time, result.gramian_eigenvalues[:, 0], label="lambda_min")
    axes[0, 0].set_title("errore di posizione")
    axes[0, 1].set_title("errore angolare")
    axes[1, 0].set_title("errore sulle velocità")
    axes[1, 1].set_title("eccitazione parametrica")
    for ax in axes.flat:
        ax.set_xlabel("tempo [s]")
    axes[1, 0].legend(frameon=False)
    axes[1, 1].legend(frameon=False)
    fig.tight_layout()
    _save(fig, out / "42_04_abs_06_mismatch_errori_eccitazione.png")

    fig, ax = plt.subplots(figsize=(13.33, 3.2))
    labels = ("m", "I_z", "b_v", "b_omega")
    for column, label in enumerate(labels):
        ax.plot(result.time, ratio[:, column], label=label)
    ax.axhline(1.0, color="black", linestyle="--", label="valore vero")
    ax.set_xlabel("tempo [s]")
    ax.set_ylabel("stima / valore vero")
    ax.set_title("Convergenza delle stime parametriche")
    ax.legend(ncol=5, frameon=False)
    fig.tight_layout()
    _save(fig, out / "43_04_abs_07_mismatch_stime.png")


# Invoca la generazione delle figure sui limiti del modello uniciclo applicato allo Scout Mini, cioè incompatibilità
# dei vincoli laterali, rotazione sul posto e differenze tra modello ideale e plant con skid.
def _limit_figures(out: Path, dt: float) -> None:
    geometry = Geometry(wheelbase=0.452, track_width=0.450, wheel_radius=0.0875)
    save_model_limit_figures(out, 190, geometry, dt)


# Orchestra l'intera produzione delle figure della presentazione: crea la cartella di output e richiama in sequenza le
# sezioni cinematiche, dinamiche, adattative e di analisi dei limiti del modello.
def generate(output_dir: str | Path, dt: float = 0.02) -> None:
    _style()
    out = Path(output_dir)
    out.mkdir(parents=True, exist_ok=True)
    results = _run_selected(dt)
    _kinematic_figures(results, out)
    _dynamic_figures(results, out)
    _adaptive_figures(results["ADAPTIVE_IDENTIFICATION_FULL_EXCITATION"], out)
    _limit_figures(out, dt)
    print("Uniciclo: generate 24 figure usate nella presentazione.")


# Punto di ingresso dell'eseguibile `genera_risultati_presentazione`: legge gli argomenti da riga di comando,
# determina cartella di output, passo di integrazione e DPI, quindi avvia `generate` per produrre tutte le figure.
def main() -> None:
    parser = argparse.ArgumentParser(description="Genera soltanto le figure dell'uniciclo usate nella presentazione.")
    parser.add_argument("--output-dir", default="results/figs")
    parser.add_argument("--dt", type=float, default=0.02)
    args = parser.parse_args()
    generate(args.output_dir, args.dt)


if __name__ == "__main__":
    main()
