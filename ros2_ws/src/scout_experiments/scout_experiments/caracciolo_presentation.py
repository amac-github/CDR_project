# Copyright (c) 2026 Alexandru Mina Amariei Cojocaru. All rights reserved.
# No license is granted for use, copying, modification, or distribution without prior written permission.

"""Generate only the Caracciolo figures used in the final presentation.

The physical model and controller laws stay in their dedicated ROS 2 packages.
This module only runs the required cases and produces the slide figures.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Sequence

import matplotlib
matplotlib.use("Agg", force=True)
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.patches import Patch, Polygon
import numpy as np

from scout_controllers.common_math import normalize_angle
from scout_controllers.gains import default_caracciolo_gains_file
from scout_experiments.caracciolo_parameters import (
    ParameterProfile,
    model_kwargs_from_parameter_profile,
    scenario_config_dir,
)
from scout_experiments.closed_loop_simulation_caracciolo import run_closed_loop
from scout_model_caracciolo.config import load_config

CONTROLLER_LABELS = {
    "joint_pd_caracciolo": "PD",
    "computed_torque_caracciolo": "CT",
    "backstepping_caracciolo": "BS",
    "adaptive_backstepping_caracciolo": "ABS",
    "feedback_linearization_caracciolo": "FL",
}

CONTROLLER_LONG_LABELS = {
    "joint_pd_caracciolo": "PD a canali ridotti indipendenti",
    "computed_torque_caracciolo": "Computed torque",
    "backstepping_caracciolo": "Backstepping",
    "adaptive_backstepping_caracciolo": "Backstepping adattivo",
    "feedback_linearization_caracciolo": "Feedback linearization dinamica",
}

CONTROLLER_COLORS = {
    "PD": "C0",
    "CT": "C1",
    "BS": "C2",
    "ABS": "C3",
    "FL": "C4",
}

# Raccoglie in una struttura tipizzata le grandezze `key, kind, scenario_name, panel_title_it, primary_tolerance…`
# usate nella campagna di simulazione, metriche e grafici Caracciolo, mantenendo coerenti dati e diagnostiche tra le
# diverse funzioni.
@dataclass(frozen=True)
class CampaignTask:
    key: str
    kind: str
    scenario_name: str
    panel_title_it: str
    primary_tolerance: float
    heading_tolerance: float
    evaluation_cycles: float = 0.0
    omega_rad_s: float = 0.0
    acquisition_end_s: float = 0.0
    terminal_dwell_s: float = 2.0


# Raccoglie in una struttura tipizzata le grandezze `key` usate nella campagna di simulazione, metriche e grafici
# Caracciolo, mantenendo coerenti dati e diagnostiche tra le diverse funzioni.
@dataclass(frozen=True)
class CampaignProfile:
    key: str


TASKS = (
    CampaignTask(
        key="posture",
        kind="posture",
        scenario_name="presentation_posture.yaml",
        panel_title_it="Postura",
        primary_tolerance=0.05,
        heading_tolerance=0.10,
        terminal_dwell_s=2.0,
    ),
    CampaignTask(
        key="trajectory_circle",
        kind="trajectory",
        scenario_name="presentation_circle.yaml",
        panel_title_it="Traiettoria · cerchio",
        primary_tolerance=0.15,
        heading_tolerance=0.25,
        evaluation_cycles=1.0,
        omega_rad_s=0.35,
        acquisition_end_s=6.0,
    ),
    CampaignTask(
        key="trajectory_figure8",
        kind="trajectory",
        scenario_name="presentation_figure8.yaml",
        panel_title_it="Traiettoria · otto",
        primary_tolerance=0.15,
        heading_tolerance=0.25,
        evaluation_cycles=1.0,
        omega_rad_s=0.45,
        acquisition_end_s=6.0,
    ),
    CampaignTask(
        key="path_circle",
        kind="path",
        scenario_name="presentation_track_circle.yaml",
        panel_title_it="Path · cerchio",
        primary_tolerance=0.15,
        heading_tolerance=0.25,
        evaluation_cycles=1.0,
        omega_rad_s=0.35 / 1.5,
        acquisition_end_s=6.0,
    ),
    CampaignTask(
        key="path_figure8",
        kind="path",
        scenario_name="presentation_track_figure8.yaml",
        panel_title_it="Path · otto",
        primary_tolerance=0.15,
        heading_tolerance=0.25,
        evaluation_cycles=1.0,
        omega_rad_s=0.45,
        acquisition_end_s=6.0,
    ),
)


ADAPTIVE_PE_TASK = CampaignTask(
    key="adaptive_pe_figure8",
    kind="trajectory",
    scenario_name="presentation_figure8_pe.yaml",
    panel_title_it="Traiettoria eccitante · otto",
    primary_tolerance=0.15,
    heading_tolerance=0.25,
    evaluation_cycles=3.0,
    omega_rad_s=0.45,
    acquisition_end_s=12.0,
)

PROFILES = (
    CampaignProfile(key="nominal"),
    CampaignProfile(key="combined_mismatch"),
)

CARACCIOLO_MISMATCH = ParameterProfile(mass_scale=1.3, inertia_scale=1.6, terrain_mu=0.15, terrain_f_r=0.03)

# Raccoglie in una struttura tipizzata le grandezze `task, profile, controller, result, primary_error…` usate nella
# campagna di simulazione, metriche e grafici Caracciolo, mantenendo coerenti dati e diagnostiche tra le diverse
# funzioni.
@dataclass
class RunRecord:
    task: CampaignTask
    profile: CampaignProfile
    controller: str
    result: Any
    primary_error: np.ndarray
    heading_error: np.ndarray
    controlled_xy: np.ndarray
    reference_xy: np.ndarray
    evaluation_mask: np.ndarray

# Imposta lo stile Matplotlib comune della campagna per rendere coerenti font, griglie e dimensioni tra tutte le
# figure.
def _set_style() -> None:
    plt.rcParams.update({'font.size': 12, 'axes.titlesize': 15, 'axes.labelsize': 13, 'legend.fontsize': 10, 'xtick.labelsize': 11, 'ytick.labelsize': 11, 'lines.linewidth': 2.1, 'figure.titlesize': 18, 'figure.facecolor': 'white', 'axes.facecolor': 'white'})

# Converte l'identificatore del controllore nell'informazione richiesta dal grafico o dalla campagna, mantenendo una
# rappresentazione coerente tra tutti i confronti.
def _controller_label(name: str) -> str:
    return CONTROLLER_LABELS.get(name, name)

# Converte l'identificatore del controllore nell'informazione richiesta dal grafico o dalla campagna, mantenendo una
# rappresentazione coerente tra tutti i confronti.
def _controller_long_label(name: str) -> str:
    return CONTROLLER_LONG_LABELS.get(name, name)

# Converte l'identificatore del controllore nell'informazione richiesta dal grafico o dalla campagna, mantenendo una
# rappresentazione coerente tra tutti i confronti.
def _controller_color(name: str) -> str:
    return CONTROLLER_COLORS.get(_controller_label(name), 'C7')

# Risolva i dati dello scenario richiesti dalla campagna e restituisce la configurazione o il percorso necessario ad
# avviare la simulazione.
def _scenario_path(task: CampaignTask) -> Path:
    path = scenario_config_dir() / task.scenario_name
    if not path.exists():
        raise FileNotFoundError(path)
    return path

# Calcola o trasforma una grandezza legata alla posa per la campagna di simulazione, metriche e grafici Caracciolo,
# usando le convenzioni di posizione e heading adottate dal progetto.
def _pose_reference(result: Any) -> np.ndarray:
    tracking = result.signals.get('tracking_reference_pose')
    if tracking is not None:
        arr = np.asarray(tracking, dtype=float)
        if arr.shape == np.asarray(result.signals['state_pose']).shape:
            return arr
    return np.asarray(result.reference['pose'], dtype=float)

# Calcola l'errore angolare con segno e lo normalizza nell'intervallo principale per evitare salti di 2π nei
# grafici.
def _signed_heading_error(actual: np.ndarray, reference: np.ndarray) -> np.ndarray:
    n = min(len(actual), len(reference))
    return np.asarray([normalize_angle(float(actual[idx] - reference[idx])) for idx in range(n)], dtype=float)

# Estrae dai risultati di simulazione la serie numerica richiesta, gestendo assenze e formati in modo uniforme prima
# della visualizzazione o del confronto.
def _extract_series(task: CampaignTask, result: Any) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    pose = np.asarray(result.signals['state_pose'], dtype=float)
    pose_ref = _pose_reference(result)
    n = min(len(result.time), len(pose), len(pose_ref))
    pose = pose[:n]
    pose_ref = pose_ref[:n]
    if task.kind == 'path':
        primary = np.asarray(result.diagnostics['path_cross_track_error'], dtype=float).reshape(-1)[:n]
        heading = np.asarray(result.diagnostics['path_heading_error'], dtype=float).reshape(-1)[:n]
        if 'lookahead_output' in result.signals:
            controlled_xy = np.asarray(result.signals['lookahead_output'], dtype=float)[:n]
            reference_xy = np.asarray(result.reference['lookahead_output'], dtype=float)[:n]
        else:
            controlled_xy = pose[:, 0:2]
            reference_xy = pose_ref[:, 0:2]
    else:
        delta = pose[:, 0:2] - pose_ref[:, 0:2]
        primary = np.linalg.norm(delta, axis=1)
        heading = _signed_heading_error(pose[:, 2], pose_ref[:, 2])
        controlled_xy = pose[:, 0:2]
        reference_xy = pose_ref[:, 0:2]
    return primary, heading, controlled_xy, reference_xy

# Determina l'intervallo temporale su cui calcolare le metriche, escludendo quando previsto transitori o fasi non
# significative del task.
def _evaluation_window(task: CampaignTask, time: np.ndarray) -> tuple[np.ndarray, float, float]:
    t = np.asarray(time, dtype=float).reshape(-1)
    if t.size == 0:
        return (np.zeros(0, dtype=bool), float('nan'), float('nan'))
    end = float(t[-1])
    if task.kind == 'posture':
        start = max(float(t[0]), end - float(task.terminal_dwell_s))
    else:
        period = 2.0 * math.pi / max(abs(float(task.omega_rad_s)), 1e-09)
        requested = max(float(task.evaluation_cycles), 1.0) * period
        start = max(float(task.acquisition_end_s), end - requested)
        if start >= end:
            start = float(t[0]) + 0.5 * max(end - float(t[0]), 0.0)
    mask = (t >= start - 1e-12) & (t <= end + 1e-12)
    if not np.any(mask):
        mask[-1] = True
    return (mask, start, end)

# Esegue il sottoinsieme di simulazioni richiesto dalla campagna di simulazione, metriche e grafici Caracciolo,
# costruendo i componenti necessari e restituendo risultati pronti per metriche e grafici.
def _run_caracciolo(task: CampaignTask, profile: CampaignProfile, controller: str, *, dt: float, duration: float | None, gains_file: str) -> Any:
    nominal = load_config()
    parameter_profile = ParameterProfile() if profile.key == 'nominal' else CARACCIOLO_MISMATCH
    kwargs = model_kwargs_from_parameter_profile(parameter_profile, nominal)
    return run_closed_loop(controller_name=controller, scenario_file=str(_scenario_path(task)), duration=duration, dt=dt, gains_file=gains_file, model_kwargs=kwargs)

# Disegna reference arrows sull'asse Matplotlib corrente usando i dati geometrici già calcolati, senza modificare i
# risultati di simulazione.
def _draw_reference_arrows(ax: plt.Axes, reference: np.ndarray) -> None:
    ref = np.asarray(reference, dtype=float)
    if ref.ndim != 2 or ref.shape[0] < 8:
        return
    indices = np.linspace(0, ref.shape[0] - 2, 6, dtype=int)
    delta = ref[indices + 1] - ref[indices]
    norm = np.linalg.norm(delta, axis=1)
    valid = norm > 1e-10
    if np.any(valid):
        unit = delta[valid] / norm[valid, None]
        ax.quiver(ref[indices[valid], 0], ref[indices[valid], 1], unit[:, 0], unit[:, 1], angles='xy', scale_units='xy', scale=5.0, width=0.004, color='black', alpha=0.65)

# Calcola limiti degli assi coerenti con gli errori presenti nei record, evitando scale fuorvianti tra pannelli
# confrontati.
def _error_limits(records: list[RunRecord], task: CampaignTask) -> tuple[tuple[float, float], tuple[float, float]]:
    p_values = np.concatenate([np.asarray(r.primary_error, dtype=float).reshape(-1) for r in records])
    h_values = np.concatenate([np.asarray(r.heading_error, dtype=float).reshape(-1) for r in records])
    p_q = float(np.nanpercentile(np.abs(p_values), 99.5)) if p_values.size else task.primary_tolerance
    h_q = float(np.nanpercentile(np.abs(h_values), 99.5)) if h_values.size else task.heading_tolerance
    if task.kind == 'path':
        p_lim = max(1.15 * p_q, 1.4 * task.primary_tolerance)
        primary_limits = (-p_lim, p_lim)
    else:
        p_lim = max(1.15 * p_q, 1.4 * task.primary_tolerance)
        primary_limits = (0.0, p_lim)
    h_lim = max(1.15 * h_q, 1.4 * task.heading_tolerance)
    return (primary_limits, (-h_lim, h_lim))

# Converte l'identificatore del controllore nell'informazione richiesta dal grafico o dalla campagna, mantenendo una
# rappresentazione coerente tra tutti i confronti.
def _controller_records(records: Sequence[RunRecord], controller: str, task: CampaignTask) -> dict[str, RunRecord]:
    return {
        record.profile.key: record
        for record in records
        if record.controller == controller and record.task.key == task.key
    }

# Calcola o trasforma una grandezza legata alla posa per la campagna di simulazione, metriche e grafici Caracciolo,
# usando le convenzioni di posizione e heading adottate dal progetto.
def _pose_series(record: RunRecord) -> tuple[np.ndarray, np.ndarray]:
    """Return aligned actual/reference pose series ``[x, y, yaw]``."""
    pose = np.asarray(record.result.signals['state_pose'], dtype=float)
    reference = _pose_reference(record.result)
    n = min(len(pose), len(reference), len(record.result.time))
    return (pose[:n], reference[:n])

# Calcola o trasforma una grandezza legata alla posa per la campagna di simulazione, metriche e grafici Caracciolo,
# usando le convenzioni di posizione e heading adottate dal progetto.
def _pose_triangle_vertices(pose: np.ndarray, *, length: float, width: float) -> np.ndarray:
    """Return a small oriented triangular footprint centred at ``pose``."""
    x, y, yaw = (float(value) for value in pose[:3])
    body = np.array([[0.58 * length, 0.0], [-0.42 * length, 0.5 * width], [-0.42 * length, -0.5 * width]], dtype=float)
    rotation = np.array([[math.cos(yaw), -math.sin(yaw)], [math.sin(yaw), math.cos(yaw)]], dtype=float)
    return body @ rotation.T + np.array([x, y], dtype=float)

# Disegna pose glyph sull'asse Matplotlib corrente usando i dati geometrici già calcolati, senza modificare i
# risultati di simulazione.
def _draw_pose_glyph(ax: plt.Axes, pose: np.ndarray, *, length: float, color: str, label: str, facecolor: str | None=None, linestyle: str='-', linewidth: float=2.0, zorder: int=6) -> None:
    """Draw a triangular robot footprint and its heading direction."""
    vertices = _pose_triangle_vertices(pose, length=length, width=0.72 * length)
    patch = Polygon(vertices, closed=True, facecolor=facecolor if facecolor is not None else color, edgecolor=color, linewidth=linewidth, linestyle=linestyle, zorder=zorder, label=label)
    ax.add_patch(patch)
    x, y, yaw = (float(value) for value in pose[:3])
    ax.plot([x, x + 0.78 * length * math.cos(yaw)], [y, y + 0.78 * length * math.sin(yaw)], color=color, linewidth=max(1.2, 0.75 * linewidth), linestyle=linestyle, zorder=zorder + 1)

# Genera il grafico relativo a posture pose panel, selezionando dai risultati le serie necessarie e mantenendo
# stile, assi e confronti coerenti con la campagna.
def _plot_posture_pose_panel(ax: plt.Axes, record: RunRecord, *, accent: str, profile_label: str) -> None:
    """Show the regulation result using three unambiguous oriented poses.

    No connecting trajectory is drawn because posture regulation specifies a
    final pose, not a time-parametrised geometric path.
    """
    pose, reference = _pose_series(record)
    if pose.size == 0 or reference.size == 0:
        ax.axis('off')
        ax.text(0.5, 0.5, 'dati postura non disponibili', ha='center', va='center')
        return
    initial = pose[0]
    final = pose[-1]
    goal = reference[-1]
    points = np.vstack((initial[:2], final[:2], goal[:2]))
    xmin, ymin = np.nanmin(points, axis=0)
    xmax, ymax = np.nanmax(points, axis=0)
    span = max(xmax - xmin, ymax - ymin, 0.8)
    margin = 0.26 * span
    glyph_length = float(np.clip(0.16 * span, 0.18, 0.48))
    tolerance = float(record.task.primary_tolerance)
    goal_circle = plt.Circle((float(goal[0]), float(goal[1])), tolerance, facecolor='#2ca02c', edgecolor='#2ca02c', alpha=0.1, linewidth=1.4, zorder=1, label=f'tolleranza posizione ±{tolerance:.2f} m')
    ax.add_patch(goal_circle)
    _draw_pose_glyph(ax, initial, length=glyph_length, color='#4d4d4d', facecolor='white', linewidth=2.0, label='posa iniziale')
    _draw_pose_glyph(ax, goal, length=glyph_length, color='#2ca02c', facecolor='white', linestyle='--', linewidth=2.2, label='posa desiderata')
    _draw_pose_glyph(ax, final, length=glyph_length, color=accent, facecolor=accent, linewidth=2.0, label=f'posa finale - {profile_label}')
    ax.annotate('iniziale', initial[:2], xytext=(5, 8), textcoords='offset points', fontsize=9.5, color='#333333')
    ax.annotate('obiettivo', goal[:2], xytext=(5, 8), textcoords='offset points', fontsize=9.5, color='#207520')
    ax.annotate('finale', final[:2], xytext=(5, -15), textcoords='offset points', fontsize=9.5, color=accent)
    ax.set_xlim(xmin - margin, xmax + margin)
    ax.set_ylim(ymin - margin, ymax + margin)
    ax.set_aspect('equal', adjustable='box')
    ax.set_xlabel('x [m]', fontsize=10)
    ax.set_ylabel('y [m]', fontsize=10)
    ax.tick_params(labelsize=9)
    ax.grid(True, alpha=0.2)

# Calcola l'ascissa curvilinea lungo il path a partire dalla traiettoria proiettata, usata per rappresentare
# l'errore rispetto alla distanza percorsa.
def _path_spatial_abscissa(record: RunRecord) -> np.ndarray:
    """Return cumulative path arc length from the closest-point projection."""
    projected = record.result.diagnostics["path_projected_point"]
    xy = np.asarray(projected, dtype=float)
    if xy.ndim != 2 or xy.shape[1] < 2 or xy.shape[0] == 0:
        return np.zeros(0, dtype=float)
    n = min(xy.shape[0], record.primary_error.size, record.heading_error.size)
    xy = xy[:n, :2]
    if n == 1:
        return np.zeros(1, dtype=float)
    increments = np.linalg.norm(np.diff(xy, axis=0), axis=1)
    increments = np.where(np.isfinite(increments), increments, 0.0)
    return np.concatenate(([0.0], np.cumsum(increments)))

# Genera il grafico relativo a controller geometry story, selezionando dai risultati le serie necessarie e
# mantenendo stile, assi e confronti coerenti con la campagna.
def _plot_controller_geometry_story(
    records: Sequence[RunRecord], controller: str, profile: CampaignProfile, output_path: Path
) -> None:
    """One controller and one plant condition per figure.

    Posture is represented by poses only.  Trajectory/path tasks remain in the
    Cartesian plane; the unused sixth cell is physically removed.
    """
    fig, axes = plt.subplots(2, 3, figsize=(13.33, 7.5), squeeze=False)
    flat = axes.ravel()
    accent = _controller_color(controller)
    profile_label = 'nominale' if profile.key == 'nominal' else 'mismatch severo'
    for ax, task in zip(flat[:5], TASKS):
        pair = _controller_records(records, controller, task)
        record = pair.get(profile.key)
        if record is None:
            ax.axis('off')
            if 'feedback_linearization' in controller and task.kind == 'posture':
                ax.text(0.5, 0.64, 'NON È UN TASK DELLA FL', ha='center', va='center', fontsize=13.5, weight='bold')
                ax.text(0.5, 0.4, 'La postura è regolata dal controllore polare.\nAttribuirla alla feedback linearization sarebbe improprio:\nη₁ → 0 rende singolare la matrice di disaccoppiamento.', ha='center', va='center', fontsize=10.5)
            else:
                ax.text(0.5, 0.5, 'caso non disponibile', ha='center', va='center', fontsize=12)
            ax.set_title(task.panel_title_it, fontsize=12, weight='bold')
            continue
        if task.kind == 'posture':
            _plot_posture_pose_panel(ax, record, accent=accent, profile_label=profile_label)
        else:
            ref = np.asarray(record.reference_xy, dtype=float)
            xy = np.asarray(record.controlled_xy, dtype=float)
            n = min(ref.shape[0], xy.shape[0])
            ref = ref[:n]
            xy = xy[:n]
            ax.plot(ref[:, 0], ref[:, 1], color='black', linestyle=':', linewidth=1.7, label='riferimento')
            _draw_reference_arrows(ax, ref)
            ax.plot(xy[:, 0], xy[:, 1], color=accent, linewidth=2.4, label=profile_label)
            ax.scatter([xy[0, 0]], [xy[0, 1]], marker='*', s=100, color='black', zorder=5, label='inizio')
            ax.scatter([xy[-1, 0]], [xy[-1, 1]], marker='o', s=40, color=accent, zorder=5, label='fine')
            stacked = np.concatenate((ref, xy), axis=0)
            xmin, ymin = np.nanmin(stacked, axis=0)
            xmax, ymax = np.nanmax(stacked, axis=0)
            span = max(xmax - xmin, ymax - ymin, 0.8)
            margin = 0.08 * span
            ax.set_xlim(xmin - margin, xmax + margin)
            ax.set_ylim(ymin - margin, ymax + margin)
            ax.set_aspect('equal', adjustable='box')
            ax.set_xlabel('x [m]', fontsize=10)
            ax.set_ylabel('y [m]', fontsize=10)
            ax.tick_params(labelsize=9)
            ax.grid(True, alpha=0.2)
        ax.set_title(task.panel_title_it, fontsize=12, weight='bold')
    fig.delaxes(flat[5])
    legend_handles = [Line2D([0], [0], color='black', linestyle=':', linewidth=1.7, label='riferimento'), Line2D([0], [0], color=accent, linestyle='-', linewidth=2.4, label=profile_label), Line2D([0], [0], color='black', marker='*', linestyle='None', markersize=10, label='inizio / posa iniziale'), Line2D([0], [0], color='black', marker='s', markerfacecolor='white', linestyle='None', markersize=7, label='posa desiderata'), Line2D([0], [0], color=accent, marker='o', linestyle='None', markersize=7, label='fine / posa finale')]
    fig.legend(legend_handles, [item.get_label() for item in legend_handles], loc='lower center', ncol=5, frameon=False, fontsize=9.2)
    condition_title = 'plant nominale' if profile.key == 'nominal' else 'mismatch severo lato plant'
    fig.suptitle(f'Caracciolo — {_controller_long_label(controller)}: {condition_title}', fontsize=18, y=0.985)
    fig.tight_layout(rect=(0.02, 0.095, 0.98, 0.94), h_pad=1.4, w_pad=1.1)
    fig.savefig(output_path, dpi=200, bbox_inches='tight')
    plt.close(fig)

# Genera il grafico relativo a controller error story, selezionando dai risultati le serie necessarie e mantenendo
# stile, assi e confronti coerenti con la campagna.
def _plot_controller_error_story(
    records: Sequence[RunRecord], controller: str, profile: CampaignProfile, output_path: Path
) -> None:
    """Errors for one plant condition only.

    Nominal and mismatch are intentionally generated as different figures.
    This removes the visual ambiguity of coincident solid/dashed curves while
    preserving identical axes so the two consecutive slides remain directly
    comparable. Path-following errors use arc length, never time.
    """
    fig, axes = plt.subplots(2, 5, figsize=(13.33, 7.5), squeeze=False)
    accent = _controller_color(controller)
    profile_label = 'nominale' if profile.key == 'nominal' else 'mismatch severo'
    for col, task in enumerate(TASKS):
        pair = _controller_records(records, controller, task)
        top = axes[0, col]
        bottom = axes[1, col]
        record = pair.get(profile.key)
        if record is None:
            for ax in (top, bottom):
                ax.axis('off')
            if 'feedback_linearization' in controller and task.kind == 'posture':
                top.text(0.5, 0.55, 'FL non applicabile', ha='center', va='center', fontsize=12, weight='bold')
                bottom.text(0.5, 0.5, 'postura → coordinate polari', ha='center', va='center', fontsize=10.5)
            else:
                top.text(0.5, 0.48, 'N/A', ha='center', va='center', fontsize=14, weight='bold')
            top.set_title(task.panel_title_it, fontsize=11, weight='bold')
            continue
        if task.kind == 'path':
            abscissa = _path_spatial_abscissa(record)
            xlabel = 'ascissa curvilinea s [m]'
        else:
            abscissa = np.asarray(record.result.time, dtype=float)
            xlabel = 't [s]'
        n = min(abscissa.size, record.primary_error.size, record.heading_error.size, record.evaluation_mask.size)
        top.plot(abscissa[:n], record.primary_error[:n], color=accent, linewidth=2.2, label=profile_label)
        bottom.plot(abscissa[:n], record.heading_error[:n], color=accent, linewidth=2.2, label=profile_label)
        eval_mask = np.asarray(record.evaluation_mask[:n], dtype=bool)
        if np.any(eval_mask):
            selected = abscissa[:n][eval_mask]
            top.axvspan(float(selected[0]), float(selected[-1]), color='0.2', alpha=0.045)
            bottom.axvspan(float(selected[0]), float(selected[-1]), color='0.2', alpha=0.045)
        if task.kind == 'path':
            top.axhspan(-task.primary_tolerance, task.primary_tolerance, color='#2ca02c', alpha=0.1)
        else:
            top.axhspan(0.0, task.primary_tolerance, color='#2ca02c', alpha=0.1)
        bottom.axhspan(-task.heading_tolerance, task.heading_tolerance, color='#2ca02c', alpha=0.1)
        top.axhline(0.0, color='black', linewidth=0.7, alpha=0.5)
        bottom.axhline(0.0, color='black', linewidth=0.7, alpha=0.5)
        limits = _error_limits(list(pair.values()), task)
        top.set_ylim(*limits[0])
        bottom.set_ylim(*limits[1])
        top.set_title(task.panel_title_it, fontsize=11, weight='bold')
        bottom.set_xlabel(xlabel, fontsize=8.7)
        for ax in (top, bottom):
            ax.tick_params(labelsize=8)
            ax.grid(True, alpha=0.18)
        if col == 0:
            top.set_ylabel('errore metrico [m]', fontsize=10)
            bottom.set_ylabel('errore angolare [rad]', fontsize=10)
        else:
            top.set_ylabel('')
            bottom.set_ylabel('')
    legend_handles = [Line2D([0], [0], color=accent, linewidth=2.2, label=profile_label), Patch(facecolor='#2ca02c', alpha=0.1, edgecolor='#2ca02c', label='banda di tolleranza'), Patch(facecolor='0.2', alpha=0.045, edgecolor='0.2', label='finestra di valutazione')]
    fig.legend(legend_handles, [item.get_label() for item in legend_handles], loc='lower center', ncol=3, frameon=False, fontsize=9.5)
    fig.suptitle(f'Caracciolo — {_controller_long_label(controller)}: errori, {profile_label}', fontsize=18, y=0.985)
    fig.text(0.5, 0.035, 'Postura e trajectory tracking: errori nel tempo · Path following: errori geometrici lungo l’ascissa curvilinea s', ha='center', fontsize=10.2)
    fig.tight_layout(rect=(0.02, 0.085, 0.98, 0.94), h_pad=1.0, w_pad=0.75)
    fig.savefig(output_path, dpi=200, bbox_inches='tight')
    plt.close(fig)


# Converte il risultato grezzo della simulazione in un record di campagna che associa task, profilo, controllore,
# metriche e serie da visualizzare.
def _make_record(task: CampaignTask, profile: CampaignProfile, controller: str, result: Any) -> RunRecord:
    primary, heading, controlled_xy, reference_xy = _extract_series(task, result)
    mask, _, _ = _evaluation_window(task, np.asarray(result.time, dtype=float))
    n = min(mask.size, primary.size, heading.size)
    return RunRecord(
        task=task,
        profile=profile,
        controller=controller,
        result=result,
        primary_error=primary[:n],
        heading_error=heading[:n],
        controlled_xy=controlled_xy[:n],
        reference_xy=reference_xy[:n],
        evaluation_mask=mask[:n],
    )


# Genera il grafico relativo a polar posture, selezionando dai risultati le serie necessarie e mantenendo stile,
# assi e confronti coerenti con la campagna.
def _plot_polar_posture(record: RunRecord, path: Path) -> None:
    time = np.asarray(record.result.time, dtype=float)
    pose = np.asarray(record.result.signals["state_pose"], dtype=float)
    pose_ref = _pose_reference(record.result)
    n = min(len(time), len(pose), len(pose_ref), len(record.controlled_xy), len(record.reference_xy))
    time = time[:n]
    pose = pose[:n]
    pose_ref = pose_ref[:n]
    point_d = record.controlled_xy[:n]
    point_d_ref = record.reference_xy[:n]

    error_g = np.linalg.norm(pose[:, :2] - pose_ref[:, :2], axis=1)
    error_d = np.linalg.norm(point_d - point_d_ref, axis=1)
    error_yaw = np.abs(_signed_heading_error(pose[:, 2], pose_ref[:, 2]))

    fig, axes = plt.subplots(1, 2, figsize=(13.33, 6.0))
    axes[0].plot(pose[:, 0], pose[:, 1], label="centro G")
    axes[0].plot(point_d[:, 0], point_d[:, 1], label="punto D")
    axes[0].scatter(pose[0, 0], pose[0, 1], marker="*", s=110, label="inizio G")
    axes[0].scatter(pose_ref[-1, 0], pose_ref[-1, 1], marker="s", s=75, label="posa desiderata G")
    axes[0].scatter(point_d_ref[-1, 0], point_d_ref[-1, 1], marker="o", s=75, label="punto D desiderato")
    axes[0].set_aspect("equal", adjustable="box")
    axes[0].set_xlabel("x [m]")
    axes[0].set_ylabel("y [m]")
    axes[0].set_title("Postura con coordinate polari")
    axes[0].legend(fontsize=8)

    axes[1].semilogy(time, np.maximum(error_g, 1.0e-8), label="errore centro G [m]")
    axes[1].semilogy(time, np.maximum(error_d, 1.0e-8), label="errore punto D [m]")
    axes[1].semilogy(time, np.maximum(error_yaw, 1.0e-8), label="errore orientazione [rad]")
    axes[1].axhline(0.025, linestyle="--", linewidth=1.1, label="soglia terminale")
    axes[1].set_xlabel("tempo [s]")
    axes[1].set_ylabel("errore")
    axes[1].set_title("Convergenza della postura")
    axes[1].legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(path, dpi=200, bbox_inches="tight")
    plt.close(fig)


# Calcola una media mobile della serie per evidenziare l'andamento lento nelle diagnostiche senza modificare i dati
# originali.
def _moving_average(values: np.ndarray, samples: int) -> np.ndarray:
    samples = max(int(samples), 1)
    if samples == 1:
        return np.asarray(values, dtype=float)
    kernel = np.ones(samples, dtype=float) / samples
    return np.convolve(np.asarray(values, dtype=float), kernel, mode="same")


# Estrae dai risultati di simulazione la serie numerica richiesta, gestendo assenze e formati in modo uniforme prima
# della visualizzazione o del confronto.
def _diagnostic_series(diagnostics: dict[str, Any], name: str, n: int) -> np.ndarray:
    values = np.asarray(diagnostics[name], dtype=float).reshape(-1)
    if values.size < n:
        values = np.pad(values, (0, n - values.size), mode="edge")
    return values[:n]


# Genera il grafico relativo a adaptive pe, selezionando dai risultati le serie necessarie e mantenendo stile, assi
# e confronti coerenti con la campagna.
def _plot_adaptive_pe(result: Any, out: Path) -> None:
    task = ADAPTIVE_PE_TASK
    profile = next(item for item in PROFILES if item.key == "combined_mismatch")
    record = _make_record(task, profile, "adaptive_backstepping_caracciolo", result)
    time = np.asarray(result.time, dtype=float)
    pose = np.asarray(result.signals["state_pose"], dtype=float)
    reference = _pose_reference(result)
    n = min(len(time), len(pose), len(reference), len(record.primary_error))
    time = time[:n]
    pose = pose[:n]
    reference = reference[:n]
    diagnostics = result.diagnostics

    fig, ax = plt.subplots(figsize=(13.33, 7.5))
    ax.plot(reference[:, 0], reference[:, 1], "--", color="black", label="riferimento")
    ax.plot(pose[:, 0], pose[:, 1], label="robot")
    ax.scatter(pose[0, 0], pose[0, 1], marker="*", s=110, label="inizio robot")
    ax.scatter(reference[0, 0], reference[0, 1], marker="o", s=65, label="inizio riferimento")
    ax.scatter(pose[-1, 0], pose[-1, 1], marker="o", s=65, label="fine robot")
    ax.set_aspect("equal", adjustable="box")
    ax.set_xlabel("x [m]")
    ax.set_ylabel("y [m]")
    ax.set_title("Traiettoria eccitante con partenza lontana")
    ax.legend(loc="lower center", ncol=3, frameon=False)
    fig.tight_layout()
    fig.savefig(out / "car_adaptive_pe_traj.png", dpi=200, bbox_inches="tight")
    plt.close(fig)

    dt = float(np.median(np.diff(time))) if n > 1 else 0.01
    smooth = max(1, int(round(3.0 / max(dt, 1.0e-9))))
    error_g = _moving_average(np.linalg.norm(pose[:, :2] - reference[:, :2], axis=1), smooth) * 1000.0
    error_d = _moving_average(record.primary_error[:n], smooth) * 1000.0
    start = min(n - 1, int(round(0.2 * n)))
    fig, ax = plt.subplots(figsize=(13.33, 6.0))
    ax.plot(time[start:], error_g[start:], label="e_G: centro del telaio, media mobile 3 s [mm]")
    ax.plot(time[start:], error_d[start:], label="e_D: punto di anticipo D, media mobile 3 s [mm]")
    ax.axhline(1.0, color="black", linestyle="--", label="soglia grafica: 1 mm")
    ax.set_xlabel("tempo [s]")
    ax.set_ylabel("errore [mm]")
    ax.set_title("Errore geometrico dopo l'aggancio")
    ax.legend()
    fig.tight_layout()
    fig.savefig(out / "car_adaptive_pe_errors.png", dpi=200, bbox_inches="tight")
    plt.close(fig)

    parameter_names = ("mass_hat", "jc_hat", "terrain_mu_hat", "terrain_f_r_hat")
    true_names = ("mass_true", "jc_true", "terrain_mu_true", "terrain_f_r_true")
    titles = (r"$m$", r"$J_c$", r"$\mu$", r"$f_r$")
    estimates = []
    true_values = []
    for estimate_name, true_name in zip(parameter_names, true_names):
        estimates.append(_diagnostic_series(diagnostics, estimate_name, n))
        true_series = _diagnostic_series(diagnostics, true_name, n)
        true_values.append(true_series)

    fig, axes = plt.subplots(2, 2, figsize=(13.33, 7.5), sharex=True)
    for ax, estimate, true_series, title in zip(axes.flat, estimates, true_values, titles):
        ratio = estimate / np.maximum(np.abs(true_series), 1.0e-12)
        ax.plot(time, ratio, label="stima / vero")
        ax.axhline(1.0, color="black", linestyle="--", label="valore vero")
        ax.set_title(title)
        ax.set_ylabel("rapporto")
        ax.set_ylim(0.70, 1.28)
    axes[1, 0].set_xlabel("tempo [s]")
    axes[1, 1].set_xlabel("tempo [s]")
    fig.suptitle("Convergenza dei parametri stimati")
    handles, labels = axes[0, 0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="lower center", ncol=2, frameon=False)
    fig.tight_layout(rect=(0, 0.08, 1, 0.94))
    fig.savefig(out / "car_adaptive_pe_params.png", dpi=200, bbox_inches="tight")
    plt.close(fig)

    regressor = np.asarray(diagnostics["adaptation_regressor"], dtype=float)[:n]
    if regressor.ndim == 2:
        regressor = regressor[:, None, :]
    true_scale = np.array([float(np.median(np.abs(series))) for series in true_values])
    true_scale = np.maximum(true_scale, 1.0e-12)
    regressor = regressor[..., :4] * true_scale.reshape(1, 1, 4)
    cumulative = np.zeros((4, 4), dtype=float)
    eigen_history = np.zeros((n, 4), dtype=float)
    for index in range(1, n):
        local_dt = float(time[index] - time[index - 1])
        phi0 = regressor[index - 1]
        phi1 = regressor[index]
        cumulative += 0.5 * local_dt * (phi0.T @ phi0 + phi1.T @ phi1)
        eigen_history[index] = np.maximum(np.linalg.eigvalsh(0.5 * (cumulative + cumulative.T)), 1.0e-12)
    fig, ax = plt.subplots(figsize=(13.33, 6.0))
    labels = ("lambda_min", "lambda_2", "lambda_3", "lambda_max")
    for column, label in enumerate(labels):
        ax.semilogy(time, np.maximum(eigen_history[:, column], 1.0e-12), label=label)
    ax.set_xlabel("tempo [s]")
    ax.set_ylabel("autovalori del gramiano")
    ax.set_title("Informazione cumulativa del regressore scalato")
    ax.legend(ncol=2)
    fig.tight_layout()
    fig.savefig(out / "car_adaptive_pe_gramian.png", dpi=200, bbox_inches="tight")
    plt.close(fig)


# Orchestra l'intera campagna di simulazione, metriche e grafici Caracciolo: esegue gli esperimenti previsti, valida
# i risultati e produce le figure o i file finali.
def generate_caracciolo(output_dir: str | Path, dt: float = 0.005) -> None:
    _set_style()
    out = Path(output_dir)
    out.mkdir(parents=True, exist_ok=True)
    gains_file = default_caracciolo_gains_file()
    controllers = (
        "joint_pd_caracciolo",
        "computed_torque_caracciolo",
        "backstepping_caracciolo",
        "feedback_linearization_caracciolo",
    )
    labels = {
        "joint_pd_caracciolo": "pd",
        "computed_torque_caracciolo": "ct",
        "backstepping_caracciolo": "bs",
        "feedback_linearization_caracciolo": "fl",
    }

    # Process one controller at a time. The previous implementation retained
    # all 38 long SimulationResult histories until the end of the campaign;
    # that produced unnecessary memory pressure at dt=5 ms. Keeping only the
    # ten runs needed by the current controller is numerically equivalent and
    # makes the complete campaign reproducible in a reasonable time.
    total = sum(
        1
        for controller in controllers
        for task in TASKS
        for profile in PROFILES
        if not (controller == "feedback_linearization_caracciolo" and task.kind == "posture")
    )
    counter = 0
    for controller in controllers:
        records: list[RunRecord] = []
        for task in TASKS:
            if controller == "feedback_linearization_caracciolo" and task.kind == "posture":
                continue
            for profile in PROFILES:
                counter += 1
                print(
                    f"[Caracciolo {counter}/{total}] {controller} - {task.key} - {profile.key}",
                    flush=True,
                )
                result = _run_caracciolo(
                    task, profile, controller, dt=dt, duration=None, gains_file=gains_file
                )
                records.append(_make_record(task, profile, controller, result))

        label = labels[controller]
        _plot_controller_geometry_story(records, controller, PROFILES[0], out / f"car_{label}_nom_geom.png")
        _plot_controller_error_story(records, controller, PROFILES[0], out / f"car_{label}_nom_err.png")
        _plot_controller_geometry_story(records, controller, PROFILES[1], out / f"car_{label}_mis_geom.png")
        _plot_controller_error_story(records, controller, PROFILES[1], out / f"car_{label}_mis_err.png")

        if controller == "computed_torque_caracciolo":
            posture_task = next(item for item in TASKS if item.key == "posture")
            posture_record = next(
                item
                for item in records
                if item.task == posture_task and item.profile.key == "nominal"
            )
            _plot_polar_posture(posture_record, out / "car_fl_posture_polar.png")

    adaptive_task = ADAPTIVE_PE_TASK
    adaptive_profile = next(item for item in PROFILES if item.key == "combined_mismatch")
    print("[Caracciolo adaptive] adaptive_pe_figure8 - combined_mismatch", flush=True)
    adaptive_result = _run_caracciolo(
        adaptive_task,
        adaptive_profile,
        "adaptive_backstepping_caracciolo",
        dt=dt,
        duration=None,
        gains_file=gains_file,
    )
    _plot_adaptive_pe(adaptive_result, out)

    print("Caracciolo: generate 21 figure usate nella presentazione.")


# Punto di ingresso dell'eseguibile: interpreta gli argomenti da riga di comando e avvia la campagna di simulazione,
# metriche e grafici Caracciolo producendo i file di risultato previsti.
def main() -> None:
    import argparse

    parser = argparse.ArgumentParser(description="Genera soltanto le figure Caracciolo usate nella presentazione.")
    parser.add_argument("--output-dir", default="results/figs")
    parser.add_argument("--dt", type=float, default=0.005)
    args = parser.parse_args()
    generate_caracciolo(args.output_dir, args.dt)


if __name__ == "__main__":
    main()
