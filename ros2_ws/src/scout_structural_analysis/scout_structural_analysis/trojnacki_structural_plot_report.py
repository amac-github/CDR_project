# Copyright (c) 2026 Alexandru Mina Amariei Cojocaru. All rights reserved.
# No license is granted for use, copying, modification, or distribution without prior written permission.

from __future__ import annotations

"""Figure/report generator for the Trojnacki wheel-drive structural milestone.

This script is a pure post-processing layer: it reads the official JSON reports
for the reduced Trojnacki wheel-drive studies and turns them into a compact set
of summary figures. No structural analysis is recomputed here.
"""

import argparse
import json
import os
from pathlib import Path
from typing import Any

os.environ.setdefault("MPLCONFIGDIR", "/tmp/matplotlib-trojnacki-structural")

import matplotlib
import numpy as np

matplotlib.use("Agg", force=True)

import matplotlib.pyplot as plt


# Canonical operating windows / points used throughout the reduced wheel-drive
# structural studies.
WINDOWS = ["rest", "current_rich", "speed_rich", "mixed_excitation"]
POINTS = ["rest", "current_rich", "speed_rich", "mixed_excitation"]
OUTPUTS = ["I", "W", "Z"]


def _load_json(path: Path) -> dict[str, Any]:
    """Load one JSON report file produced by the structural-analysis pipeline."""
    return json.loads(path.read_text(encoding="utf-8"))


def _ensure_dir(path: Path) -> Path:
    """Create the output directory if needed and return it."""
    path.mkdir(parents=True, exist_ok=True)
    return path


def _save_figure(fig: plt.Figure, out_path: Path) -> None:
    """Save a Matplotlib figure and close it immediately afterwards."""
    fig.savefig(out_path, dpi=160, bbox_inches="tight")
    plt.close(fig)


def _safe_positive(values: list[float] | np.ndarray, floor: float = 1.0e-16) -> np.ndarray:
    """Clamp values to a positive floor so they can be shown on log axes."""
    arr = np.asarray(values, dtype=float)
    arr = np.nan_to_num(arr, nan=floor, posinf=floor, neginf=floor)
    return np.maximum(arr, floor)


def _condition_plot_values(
    values: list[float] | np.ndarray,
    *,
    cap: float | None = None,
    floor: float = 1.0e-16,
) -> tuple[np.ndarray, np.ndarray, float]:
    """Prepare condition-number values for plotting, including infinities.

    Infinite values are capped for visualization and accompanied by a Boolean
    mask so the corresponding bars can be visually marked as truly infinite.
    """
    raw = np.asarray(values, dtype=float)
    inf_mask = np.isposinf(raw)
    finite_positive = raw[np.isfinite(raw) & (raw > 0.0)]
    if cap is None:
        if finite_positive.size:
            cap = float(max(np.max(finite_positive) * 10.0, 10.0))
        else:
            cap = 1.0e6
    capped = raw.copy()
    capped[np.isnan(capped)] = floor
    capped[np.isneginf(capped)] = floor
    capped[inf_mask] = cap
    return np.maximum(capped, floor), inf_mask, float(cap)


def _annotate_infinite_bars(ax: plt.Axes, bars, inf_mask: np.ndarray, *, color: str = "crimson") -> None:
    """Visually mark bars whose underlying value was positive infinity."""
    for bar, is_inf in zip(bars, np.asarray(inf_mask, dtype=bool), strict=True):
        if not is_inf:
            continue
        bar.set_hatch("//")
        bar.set_edgecolor(color)
        height = float(bar.get_height())
        x_center = float(bar.get_x() + 0.5 * bar.get_width())
        ax.text(
            x_center,
            height * 1.05,
            "inf",
            color=color,
            ha="center",
            va="bottom",
            fontsize=8,
            rotation=90,
        )


def _multiline_labels(names: list[str]) -> list[str]:
    """Turn identifiers into compact multi-line tick labels."""
    return [name.replace("_", "\n") for name in names]


def _output_display_labels() -> dict[str, str]:
    """Return human-friendly labels for the Trojnacki output hypotheses."""
    return {
        "I": "I\ncurrent",
        "W": "W\nomega",
        "Z": "Z\nfull-state",
    }


def _load_observability_bundle(*datasets: dict[str, Any]) -> dict[str, dict[str, Any]]:
    """Collect the single-output-set observability JSONs into one bundle."""
    bundle: dict[str, dict[str, Any]] = {}
    for data in datasets:
        output_sets = data.get("__meta__", {}).get("output_sets", [])
        if len(output_sets) != 1:
            raise ValueError("Each Trojnacki observability JSON must contain exactly one output set")
        output_key = str(output_sets[0])
        bundle[output_key] = data
    return bundle


def _load_augmented_bundle(*datasets: dict[str, Any]) -> dict[str, dict[str, Any]]:
    """Collect the single-output-set augmented-identifiability JSONs into one bundle."""
    bundle: dict[str, dict[str, Any]] = {}
    for data in datasets:
        output_sets = data.get("__meta__", {}).get("output_sets", [])
        if len(output_sets) != 1:
            raise ValueError("Each augmented identifiability JSON must contain exactly one output set")
        output_key = str(output_sets[0])
        bundle[output_key] = data
    return bundle


def _plot_identifiability_rank_conditioning(identifiability: dict[str, Any], out_dir: Path, prefix: str) -> str:
    """Plot the baseline local identifiability metrics over the canonical windows."""
    windows = identifiability["windows"]
    ranks = [float(windows[name]["rank"]) for name in WINDOWS]
    lambda_min = [float(windows[name]["metrics"]["lambda_min"]) for name in WINDOWS]
    cond_raw = [float(windows[name]["metrics"]["condition_number"]) for name in WINDOWS]
    cond_plot, cond_inf, _ = _condition_plot_values(cond_raw)
    x = np.arange(len(WINDOWS), dtype=float)

    fig, axes = plt.subplots(1, 3, figsize=(16, 4.8))
    axes[0].bar(x, ranks, color="#355C7D")
    axes[0].set_title("Electrical regressor rank")
    axes[0].set_ylabel("Rank")
    axes[0].set_ylim(0.0, 2.2)
    axes[0].grid(True, axis="y", alpha=0.3)

    axes[1].bar(x, lambda_min, color="#6C9A8B")
    axes[1].set_title(r"Gramian $\lambda_{\min}$")
    axes[1].set_ylabel("lambda_min")
    axes[1].grid(True, axis="y", alpha=0.3)

    bars = axes[2].bar(x, cond_plot, color="#C06C84")
    _annotate_infinite_bars(axes[2], bars, cond_inf)
    axes[2].set_title("Condition number")
    axes[2].set_yscale("log")
    axes[2].grid(True, axis="y", alpha=0.3)

    for ax in axes:
        ax.set_xticks(x)
        ax.set_xticklabels(_multiline_labels(WINDOWS))

    fig.suptitle("Trojnacki Wheel-Drive Identifiability Summary")
    fig.tight_layout()

    out_path = out_dir / f"{prefix}_00_identifiability_rank_conditioning.png"
    _save_figure(fig, out_path)
    return out_path.name


def _plot_identifiability_regressor_geometry(identifiability: dict[str, Any], out_dir: Path, prefix: str) -> str:
    """Plot regressor geometry and least-squares estimates across windows."""
    windows = identifiability["windows"]
    x = np.arange(len(WINDOWS), dtype=float)
    width = 0.35
    column_norms = np.array([windows[name]["metrics"]["column_norms"] for name in WINDOWS], dtype=float)
    theta_hat = np.array([windows[name]["estimate"]["theta_hat"] for name in WINDOWS], dtype=float)
    theta_true = np.asarray(identifiability["true_theta"], dtype=float)

    fig, axes = plt.subplots(1, 2, figsize=(14, 4.8))
    axes[0].bar(x - width / 2.0, column_norms[:, 0], width=width, label="R_d column ||i||", color="#355C7D")
    axes[0].bar(x + width / 2.0, column_norms[:, 1], width=width, label="k_e*n_d column ||omega||", color="#F67280")
    axes[0].set_title("Regressor column norms")
    axes[0].set_ylabel("Column norm")
    axes[0].grid(True, axis="y", alpha=0.3)
    axes[0].legend(loc="upper left")

    axes[1].plot(x, theta_hat[:, 0], marker="o", linewidth=2.0, label=r"$\hat{R}_d$", color="#355C7D")
    axes[1].plot(x, theta_hat[:, 1], marker="o", linewidth=2.0, label=r"$\widehat{k_e n_d}$", color="#F67280")
    axes[1].axhline(theta_true[0], linestyle="--", linewidth=1.2, color="#355C7D", alpha=0.8, label=r"$R_d^\star$")
    axes[1].axhline(theta_true[1], linestyle="--", linewidth=1.2, color="#F67280", alpha=0.8, label=r"$(k_e n_d)^\star$")
    axes[1].set_title("Least-squares estimate by window")
    axes[1].set_ylabel("Estimate")
    axes[1].grid(True, axis="y", alpha=0.3)
    axes[1].legend(loc="best")

    for ax in axes:
        ax.set_xticks(x)
        ax.set_xticklabels(_multiline_labels(WINDOWS))

    fig.suptitle("Trojnacki Wheel-Drive Parameter Excitation Geometry")
    fig.tight_layout()

    out_path = out_dir / f"{prefix}_01_identifiability_regressor_geometry.png"
    _save_figure(fig, out_path)
    return out_path.name


def _plot_observability_rank_summary(observability_i: dict[str, Any], observability_w: dict[str, Any], observability_z: dict[str, Any], out_dir: Path, prefix: str) -> str:
    """Plot nonlinear and linearized observability ranks across output sets."""
    bundle = _load_observability_bundle(observability_i, observability_w, observability_z)
    labels = _output_display_labels()
    x = np.arange(len(POINTS), dtype=float)
    width = 0.25

    fig, axes = plt.subplots(1, 2, figsize=(15, 4.8), sharey=True)
    for idx, output in enumerate(OUTPUTS):
        nonlinear = [float(bundle[output][point][output]["nonlinear_rank"]) for point in POINTS]
        linearized = [float(bundle[output][point][output]["linearized_rank"]) for point in POINTS]
        axes[0].bar(x + (idx - 1.0) * width, nonlinear, width=width, label=labels[output])
        axes[1].bar(x + (idx - 1.0) * width, linearized, width=width, label=labels[output])

    axes[0].set_title("Nonlinear observability rank")
    axes[1].set_title("Linearized observability rank")
    for ax in axes:
        ax.set_xticks(x)
        ax.set_xticklabels(_multiline_labels(POINTS))
        ax.set_ylim(0.0, 2.2)
        ax.grid(True, axis="y", alpha=0.3)
    axes[0].set_ylabel("Rank")
    axes[0].legend(loc="upper left")
    fig.suptitle("Trojnacki Wheel-Drive Observability Rank Summary")
    fig.tight_layout()

    out_path = out_dir / f"{prefix}_10_observability_rank_summary.png"
    _save_figure(fig, out_path)
    return out_path.name


def _plot_observability_conditioning_summary(observability_i: dict[str, Any], observability_w: dict[str, Any], observability_z: dict[str, Any], out_dir: Path, prefix: str) -> str:
    """Plot conditioning summaries for nonlinear and linearized observability."""
    bundle = _load_observability_bundle(observability_i, observability_w, observability_z)
    labels = _output_display_labels()
    x = np.arange(len(POINTS), dtype=float)
    width = 0.25

    nonlinear_all = [
        float(bundle[output][point][output]["nonlinear_metrics"]["condition_number"])
        for output in OUTPUTS
        for point in POINTS
    ]
    linearized_all = [
        float(bundle[output][point][output]["linearized_metrics"]["condition_number"])
        for output in OUTPUTS
        for point in POINTS
    ]
    _, _, nonlinear_cap = _condition_plot_values(nonlinear_all)
    _, _, linearized_cap = _condition_plot_values(linearized_all)

    fig, axes = plt.subplots(1, 2, figsize=(15, 4.8))
    for idx, output in enumerate(OUTPUTS):
        nonlinear = [float(bundle[output][point][output]["nonlinear_metrics"]["condition_number"]) for point in POINTS]
        linearized = [float(bundle[output][point][output]["linearized_metrics"]["condition_number"]) for point in POINTS]
        nonlinear_plot, nonlinear_inf, _ = _condition_plot_values(nonlinear, cap=nonlinear_cap)
        linearized_plot, linearized_inf, _ = _condition_plot_values(linearized, cap=linearized_cap)
        nonlinear_bars = axes[0].bar(x + (idx - 1.0) * width, nonlinear_plot, width=width, label=labels[output])
        linearized_bars = axes[1].bar(x + (idx - 1.0) * width, linearized_plot, width=width, label=labels[output])
        _annotate_infinite_bars(axes[0], nonlinear_bars, nonlinear_inf)
        _annotate_infinite_bars(axes[1], linearized_bars, linearized_inf)

    axes[0].set_title("Nonlinear condition number")
    axes[1].set_title("Linearized condition number")
    for ax in axes:
        ax.set_xticks(x)
        ax.set_xticklabels(_multiline_labels(POINTS))
        ax.set_yscale("log")
        ax.grid(True, axis="y", alpha=0.3)
    axes[0].legend(loc="upper left")
    fig.suptitle("Trojnacki Wheel-Drive Observability Conditioning Summary (hatched bars = infinite)")
    fig.tight_layout()

    out_path = out_dir / f"{prefix}_11_observability_conditioning_summary.png"
    _save_figure(fig, out_path)
    return out_path.name


def _plot_observability_outputset_summary(observability_i: dict[str, Any], observability_w: dict[str, Any], observability_z: dict[str, Any], out_dir: Path, prefix: str) -> str:
    """Compare output sets by worst-case rank and conditioning across points."""
    bundle = _load_observability_bundle(observability_i, observability_w, observability_z)
    labels = _output_display_labels()
    x = np.arange(len(OUTPUTS), dtype=float)

    min_rank = [min(float(bundle[output][point][output]["nonlinear_rank"]) for point in POINTS) for output in OUTPUTS]
    worst_cond = [max(float(bundle[output][point][output]["nonlinear_metrics"]["condition_number"]) for point in POINTS) for output in OUTPUTS]
    worst_cond_plot, worst_cond_inf, _ = _condition_plot_values(worst_cond)

    fig, axes = plt.subplots(1, 2, figsize=(12, 4.5))
    axes[0].bar(x, min_rank, color="#355C7D")
    axes[0].set_title("Minimum nonlinear rank across points")
    axes[0].set_ylim(0.0, 2.2)
    axes[0].grid(True, axis="y", alpha=0.3)

    cond_bars = axes[1].bar(x, worst_cond_plot, color="#F67280")
    _annotate_infinite_bars(axes[1], cond_bars, worst_cond_inf)
    axes[1].set_title("Worst nonlinear condition number")
    axes[1].set_yscale("log")
    axes[1].grid(True, axis="y", alpha=0.3)

    for ax in axes:
        ax.set_xticks(x)
        ax.set_xticklabels([labels[output] for output in OUTPUTS])

    fig.suptitle("Trojnacki Observability Output-Set Summary")
    fig.tight_layout()

    out_path = out_dir / f"{prefix}_12_observability_outputset_summary.png"
    _save_figure(fig, out_path)
    return out_path.name


def _plot_accessibility_rank_summary(accessibility: dict[str, Any], out_dir: Path, prefix: str) -> str:
    """Plot accessibility ranks for the canonical operating points."""
    x = np.arange(len(POINTS), dtype=float)
    width = 0.25
    strong_rank = [float(accessibility[name]["strong_rank"]) for name in POINTS]
    accessibility_rank = [float(accessibility[name]["accessibility_rank"]) for name in POINTS]
    linearized_rank = [float(accessibility[name]["linearized_rank"]) for name in POINTS]

    fig, ax = plt.subplots(figsize=(12, 4.8))
    ax.bar(x - width, strong_rank, width=width, label="Strong rank", color="#355C7D")
    ax.bar(x, accessibility_rank, width=width, label="Accessibility rank", color="#6C9A8B")
    ax.bar(x + width, linearized_rank, width=width, label="Linearized rank", color="#C06C84")
    ax.set_xticks(x)
    ax.set_xticklabels(_multiline_labels(POINTS))
    ax.set_ylabel("Rank")
    ax.set_ylim(0.0, 2.2)
    ax.set_title("Trojnacki Wheel-Drive Accessibility Summary")
    ax.grid(True, axis="y", alpha=0.3)
    ax.legend(loc="upper left")

    out_path = out_dir / f"{prefix}_20_accessibility_rank_summary.png"
    _save_figure(fig, out_path)
    return out_path.name


def _plot_accessibility_conditioning_summary(accessibility: dict[str, Any], out_dir: Path, prefix: str) -> str:
    """Plot normalized and raw accessibility conditioning summaries."""
    x = np.arange(len(POINTS), dtype=float)
    width = 0.25

    strong_cond = [float(accessibility[name]["strong_metrics"]["condition_number"]) for name in POINTS]
    accessibility_cond = [float(accessibility[name]["accessibility_metrics"]["condition_number"]) for name in POINTS]
    linearized_cond = [float(accessibility[name]["linearized_metrics"]["condition_number"]) for name in POINTS]

    strong_raw_cond = [float(accessibility[name]["strong_raw_metrics"]["condition_number"]) for name in POINTS]
    accessibility_raw_cond = [float(accessibility[name]["accessibility_raw_metrics"]["condition_number"]) for name in POINTS]
    linearized_raw_cond = [float(accessibility[name]["linearized_raw_metrics"]["condition_number"]) for name in POINTS]

    fig, axes = plt.subplots(1, 2, figsize=(15, 4.8))
    axes[0].bar(x - width, strong_cond, width=width, label="Strong", color="#355C7D")
    axes[0].bar(x, accessibility_cond, width=width, label="Accessibility", color="#6C9A8B")
    axes[0].bar(x + width, linearized_cond, width=width, label="Linearized", color="#C06C84")
    axes[0].set_title("Normalized condition number")
    axes[0].grid(True, axis="y", alpha=0.3)

    axes[1].bar(x - width, strong_raw_cond, width=width, label="Strong", color="#355C7D")
    axes[1].bar(x, accessibility_raw_cond, width=width, label="Accessibility", color="#6C9A8B")
    axes[1].bar(x + width, linearized_raw_cond, width=width, label="Linearized", color="#C06C84")
    axes[1].set_title("Raw condition number")
    axes[1].set_yscale("log")
    axes[1].grid(True, axis="y", alpha=0.3)

    for ax in axes:
        ax.set_xticks(x)
        ax.set_xticklabels(_multiline_labels(POINTS))
    axes[0].legend(loc="upper left")
    fig.suptitle("Trojnacki Accessibility Conditioning Summary")
    fig.tight_layout()

    out_path = out_dir / f"{prefix}_21_accessibility_conditioning_summary.png"
    _save_figure(fig, out_path)
    return out_path.name


def _plot_accessibility_depth_progression(accessibility_depth_sweep: dict[str, Any], out_dir: Path, prefix: str) -> str:
    """Plot accessibility rank and closure depth versus Lie-word depth."""
    depths = [int(depth) for depth in accessibility_depth_sweep["__meta__"]["depths"]]
    x = np.arange(len(POINTS), dtype=float)
    closure_depths = [
        float(accessibility_depth_sweep[point][f"depth_{depths[-1]}"]["first_accessibility_full_rank_depth"] or 0.0)
        for point in POINTS
    ]

    fig, axes = plt.subplots(1, 2, figsize=(15, 4.8))
    for point in POINTS:
        ranks = [
            float(accessibility_depth_sweep[point][f"depth_{depth}"]["accessibility_rank"])
            for depth in depths
        ]
        axes[0].plot(depths, ranks, marker="o", linewidth=2.0, label=point.replace("_", " "))
    axes[0].set_title("Accessibility rank vs Lie depth")
    axes[0].set_xlabel("Lie depth")
    axes[0].set_ylabel("Rank")
    axes[0].set_ylim(0.0, 2.2)
    axes[0].set_xticks(depths)
    axes[0].grid(True, axis="both", alpha=0.3)
    axes[0].legend(loc="lower right")

    axes[1].bar(x, closure_depths, color="#6C9A8B")
    axes[1].set_title("First full-rank depth")
    axes[1].set_ylabel("Depth")
    axes[1].set_ylim(0.0, max(1.5, max(closure_depths) + 0.5))
    axes[1].set_xticks(x)
    axes[1].set_xticklabels(_multiline_labels(POINTS))
    axes[1].grid(True, axis="y", alpha=0.3)

    fig.suptitle("Trojnacki Accessibility Depth-Sweep Summary")
    fig.tight_layout()

    out_path = out_dir / f"{prefix}_22_accessibility_depth_progression.png"
    _save_figure(fig, out_path)
    return out_path.name


def _plot_augmented_parameter_rank_summary(
    augmented_i: dict[str, Any],
    augmented_w: dict[str, Any],
    augmented_z: dict[str, Any],
    out_dir: Path,
    prefix: str,
) -> str:
    """Plot augmented-state parameter ranks across outputs and operating points."""
    bundle = _load_augmented_bundle(augmented_i, augmented_w, augmented_z)
    labels = _output_display_labels()
    x = np.arange(len(POINTS), dtype=float)
    width = 0.25

    fig, axes = plt.subplots(1, 2, figsize=(15, 4.8), sharey=True)
    for idx, output in enumerate(OUTPUTS):
        nonlinear = [float(bundle[output][point][output]["nonlinear_parameter_rank"]) for point in POINTS]
        linearized = [float(bundle[output][point][output]["linearized_parameter_rank"]) for point in POINTS]
        axes[0].bar(x + (idx - 1.0) * width, nonlinear, width=width, label=labels[output])
        axes[1].bar(x + (idx - 1.0) * width, linearized, width=width, label=labels[output])

    axes[0].set_title("Nonlinear parameter rank")
    axes[1].set_title("Linearized parameter rank")
    for ax in axes:
        ax.set_xticks(x)
        ax.set_xticklabels(_multiline_labels(POINTS))
        ax.set_ylim(0.0, 2.2)
        ax.grid(True, axis="y", alpha=0.3)
    axes[0].set_ylabel("Parameter rank")
    axes[0].legend(loc="upper left")
    fig.suptitle("Trojnacki Augmented Identifiability Parameter-Rank Summary")
    fig.tight_layout()

    out_path = out_dir / f"{prefix}_30_augmented_parameter_rank_summary.png"
    _save_figure(fig, out_path)
    return out_path.name


def _plot_augmented_outputset_summary(
    augmented_i: dict[str, Any],
    augmented_w: dict[str, Any],
    augmented_z: dict[str, Any],
    out_dir: Path,
    prefix: str,
) -> str:
    """Compare output sets by worst-case augmented parameter rank."""
    bundle = _load_augmented_bundle(augmented_i, augmented_w, augmented_z)
    labels = _output_display_labels()
    x = np.arange(len(OUTPUTS), dtype=float)

    min_nonlinear_param_rank = [
        min(float(bundle[output][point][output]["nonlinear_parameter_rank"]) for point in POINTS)
        for output in OUTPUTS
    ]
    min_linearized_param_rank = [
        min(float(bundle[output][point][output]["linearized_parameter_rank"]) for point in POINTS)
        for output in OUTPUTS
    ]

    fig, axes = plt.subplots(1, 2, figsize=(12.5, 4.5), sharey=True)
    axes[0].bar(x, min_nonlinear_param_rank, color="#355C7D")
    axes[0].set_title("Minimum nonlinear parameter rank")
    axes[1].bar(x, min_linearized_param_rank, color="#C06C84")
    axes[1].set_title("Minimum linearized parameter rank")

    for ax in axes:
        ax.set_xticks(x)
        ax.set_xticklabels([labels[output] for output in OUTPUTS])
        ax.set_ylim(0.0, 2.2)
        ax.grid(True, axis="y", alpha=0.3)
    axes[0].set_ylabel("Parameter rank")
    fig.suptitle("Trojnacki Augmented Identifiability Output-Set Summary")
    fig.tight_layout()

    out_path = out_dir / f"{prefix}_31_augmented_outputset_summary.png"
    _save_figure(fig, out_path)
    return out_path.name


def generate_trojnacki_structural_plots(
    *,
    identifiability_path: Path,
    accessibility_path: Path,
    observability_i_path: Path,
    observability_w_path: Path,
    observability_z_path: Path,
    accessibility_depth_sweep_path: Path | None = None,
    identifiability_augmented_i_path: Path | None = None,
    identifiability_augmented_w_path: Path | None = None,
    identifiability_augmented_z_path: Path | None = None,
    out_root: Path,
    prefix: str = "trojnacki_structural",
) -> dict[str, Any]:
    """Generate the full Trojnacki structural figure set and a manifest."""
    out_dir = _ensure_dir(out_root)
    identifiability = _load_json(identifiability_path)
    accessibility = _load_json(accessibility_path)
    observability_i = _load_json(observability_i_path)
    observability_w = _load_json(observability_w_path)
    observability_z = _load_json(observability_z_path)

    # The generated figures follow the narrative of the Trojnacki milestone:
    # local identifiability -> observability -> accessibility -> optional
    # depth-sweep and augmented-state identifiability.
    generated_files = [
        _plot_identifiability_rank_conditioning(identifiability, out_dir, prefix),
        _plot_identifiability_regressor_geometry(identifiability, out_dir, prefix),
        _plot_observability_rank_summary(observability_i, observability_w, observability_z, out_dir, prefix),
        _plot_observability_conditioning_summary(observability_i, observability_w, observability_z, out_dir, prefix),
        _plot_observability_outputset_summary(observability_i, observability_w, observability_z, out_dir, prefix),
        _plot_accessibility_rank_summary(accessibility, out_dir, prefix),
        _plot_accessibility_conditioning_summary(accessibility, out_dir, prefix),
    ]

    if accessibility_depth_sweep_path is not None:
        accessibility_depth_sweep = _load_json(accessibility_depth_sweep_path)
        generated_files.append(
            _plot_accessibility_depth_progression(accessibility_depth_sweep, out_dir, prefix)
        )

    if (
        identifiability_augmented_i_path is not None
        and identifiability_augmented_w_path is not None
        and identifiability_augmented_z_path is not None
    ):
        augmented_i = _load_json(identifiability_augmented_i_path)
        augmented_w = _load_json(identifiability_augmented_w_path)
        augmented_z = _load_json(identifiability_augmented_z_path)
        generated_files.extend(
            [
                _plot_augmented_parameter_rank_summary(augmented_i, augmented_w, augmented_z, out_dir, prefix),
                _plot_augmented_outputset_summary(augmented_i, augmented_w, augmented_z, out_dir, prefix),
            ]
        )

    manifest = {
        "analysis_scope": "Trojnacki wheel-drive structural figure report",
        "prefix": prefix,
        "out_root": str(out_dir),
        "generated_files": generated_files,
    }
    manifest_path = out_dir / f"{prefix}_manifest.json"
    manifest_path.write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    return manifest


def _default_structural_dir() -> Path:
    """Return the default structural-analysis output directory for the CLI."""
    return Path(__file__).resolve().parents[2] / "analysis_out" / "structural" / "trojnacki"


def build_arg_parser() -> argparse.ArgumentParser:
    """Build the CLI parser for the standalone Trojnacki plot-report script."""
    default_root = _default_structural_dir()
    parser = argparse.ArgumentParser(description="Generate Trojnacki wheel-drive structural figures")
    parser.add_argument("--identifiability", type=Path, default=default_root / "trojnacki_identifiability_local_precheck.json")
    parser.add_argument("--accessibility", type=Path, default=default_root / "trojnacki_accessibility.json")
    parser.add_argument("--accessibility-depth-sweep", type=Path, default=default_root / "trojnacki_accessibility_depth_sweep.json")
    parser.add_argument("--observability-i", type=Path, default=default_root / "trojnacki_observability_I.json")
    parser.add_argument("--observability-w", type=Path, default=default_root / "trojnacki_observability_W.json")
    parser.add_argument("--observability-z", type=Path, default=default_root / "trojnacki_observability_Z.json")
    parser.add_argument("--identifiability-augmented-i", type=Path, default=default_root / "trojnacki_identifiability_augmented_I.json")
    parser.add_argument("--identifiability-augmented-w", type=Path, default=default_root / "trojnacki_identifiability_augmented_W.json")
    parser.add_argument("--identifiability-augmented-z", type=Path, default=default_root / "trojnacki_identifiability_augmented_Z.json")
    parser.add_argument("--out-root", type=Path, default=default_root / "figures")
    parser.add_argument("--prefix", type=str, default="trojnacki_structural")
    return parser


def main() -> None:
    """CLI entry point for generating the Trojnacki structural plot bundle."""
    args = build_arg_parser().parse_args()
    manifest = generate_trojnacki_structural_plots(
        identifiability_path=args.identifiability,
        accessibility_path=args.accessibility,
        accessibility_depth_sweep_path=args.accessibility_depth_sweep,
        observability_i_path=args.observability_i,
        observability_w_path=args.observability_w,
        observability_z_path=args.observability_z,
        identifiability_augmented_i_path=args.identifiability_augmented_i,
        identifiability_augmented_w_path=args.identifiability_augmented_w,
        identifiability_augmented_z_path=args.identifiability_augmented_z,
        out_root=args.out_root,
        prefix=args.prefix,
    )
    print(json.dumps(manifest, indent=2))


if __name__ == "__main__":
    main()
