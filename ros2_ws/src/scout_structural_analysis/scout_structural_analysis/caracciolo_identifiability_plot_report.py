# Copyright (c) 2026 Alexandru Mina Amariei Cojocaru. All rights reserved.
# No license is granted for use, copying, modification, or distribution without prior written permission.

from __future__ import annotations

"""Figure/report generator for the Caracciolo PC1 identifiability milestone.

This script is a pure post-processing layer: it reads the official JSON reports
produced by the PC1 pipeline and turns them into a reproducible set of summary
figures. No identifiability analysis is recomputed here.
"""

import argparse
import json
from pathlib import Path
from typing import Any

import matplotlib
import numpy as np

matplotlib.use("Agg", force=True)

import matplotlib.pyplot as plt


# Canonical local-precheck cases shared across the PC1 milestone reports.
CASE_NAMES = [
    "rest_passive",
    "straight_passive",
    "straight_active",
    "turn_passive",
    "turn_active",
]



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



def _scenario_colors(names: list[str]) -> dict[str, Any]:
    """Assign stable colors to scenario names within one plotting session."""
    cmap = plt.get_cmap("tab10")
    return {name: cmap(idx % 10) for idx, name in enumerate(names)}



def _safe_positive(values: list[float] | np.ndarray, floor: float = 1.0e-16) -> np.ndarray:
    """Clamp values to a positive floor so they can be shown on log axes."""
    arr = np.asarray(values, dtype=float)
    arr = np.nan_to_num(arr, nan=floor, posinf=floor, neginf=floor)
    return np.maximum(arr, floor)



def _multiline_labels(names: list[str]) -> list[str]:
    """Turn scenario identifiers into compact multi-line tick labels."""
    return [name.replace("_", "\n") for name in names]



def _plot_local_precheck(local_data: dict[str, Any], out_dir: Path, prefix: str) -> str:
    """Plot the local PC1 precheck ranks over the canonical operating-point cases."""
    structural = [float(local_data[name]["structural_nonlinear_parameter_rank"]) for name in CASE_NAMES]
    regressor = [float(local_data[name]["regressor_rank"]) for name in CASE_NAMES]
    active_rank = float(local_data["active_window"]["rank"])

    x = np.arange(len(CASE_NAMES), dtype=float)
    width = 0.35
    fig, ax = plt.subplots(figsize=(11, 5))
    ax.bar(x - width / 2.0, structural, width=width, label="Structural parameter rank")
    ax.bar(x + width / 2.0, regressor, width=width, label="Local regressor rank")
    ax.axhline(active_rank, color="black", linestyle="--", linewidth=1.2, label=f"Active window rank = {active_rank:.0f}")
    ax.set_xticks(x)
    ax.set_xticklabels(_multiline_labels(CASE_NAMES))
    ax.set_ylim(0.0, 2.2)
    ax.set_ylabel("Rank")
    ax.set_title("Caracciolo PC1 Local Precheck")
    ax.grid(True, axis="y", alpha=0.3)
    ax.legend(loc="upper left")

    out_path = out_dir / f"{prefix}_00_local_precheck_summary.png"
    _save_figure(fig, out_path)
    return out_path.name



def _plot_progressions(excitation_data: dict[str, Any], out_dir: Path, prefix: str, quantity_key: str, quantity_label: str, filename_suffix: str, use_log_scale: bool = False) -> str:
    """Plot one excitation metric over time for cumulative and sliding windows."""
    scenarios = excitation_data["scenarios"]
    scenario_names = list(scenarios.keys())
    colors = _scenario_colors(scenario_names)

    # Each metric is shown twice: cumulative windows summarize how information
    # accumulates from the start, while sliding windows show local excitation quality.
    fig, axes = plt.subplots(2, 1, figsize=(11, 8), sharex=True)
    for mode, ax in [("cumulative", axes[0]), ("sliding", axes[1])]:
        for name in scenario_names:
            block = scenarios[name].get(mode)
            if block is None:
                continue
            times = np.asarray(block["times"], dtype=float)
            values = np.asarray(block[quantity_key], dtype=float)
            if use_log_scale:
                ax.semilogy(times, _safe_positive(values), label=name, color=colors[name], linewidth=2.0)
            else:
                ax.step(times, values, where="post", label=name, color=colors[name], linewidth=2.0)
        ax.set_title(f"{quantity_label} - {mode}")
        ax.set_ylabel(quantity_label)
        ax.grid(True, alpha=0.3)
    axes[-1].set_xlabel("Time [s]")
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="upper center", ncol=3, frameon=False)
    fig.suptitle("Caracciolo PC1 Nominal Exact-Model Estimator Progressions")
    fig.tight_layout(rect=(0.0, 0.0, 1.0, 0.94))

    out_path = out_dir / f"{prefix}_{filename_suffix}.png"
    _save_figure(fig, out_path)
    return out_path.name



def _plot_excitation_summary(excitation_data: dict[str, Any], out_dir: Path, prefix: str) -> str:
    """Plot final cumulative excitation scores scenario by scenario."""
    scenarios = excitation_data["scenarios"]
    scenario_names = list(scenarios.keys())
    x = np.arange(len(scenario_names), dtype=float)

    final_rank = [float(scenarios[name]["cumulative"]["final_rank"]) for name in scenario_names]
    sigma_min = [float(scenarios[name]["cumulative"]["final_metrics"]["sigma_min"]) for name in scenario_names]
    lambda_min = [float(scenarios[name]["cumulative"]["final_metrics"]["lambda_min"]) for name in scenario_names]

    fig, axes = plt.subplots(1, 3, figsize=(15, 4.5))
    axes[0].bar(x, final_rank)
    axes[0].set_title("Final cumulative rank")
    axes[0].set_ylabel("Rank")
    axes[0].set_ylim(0.0, 2.2)
    axes[0].grid(True, axis="y", alpha=0.3)

    axes[1].bar(x, _safe_positive(sigma_min))
    axes[1].set_title("Final cumulative sigma_min")
    axes[1].set_yscale("log")
    axes[1].grid(True, axis="y", alpha=0.3)

    axes[2].bar(x, _safe_positive(lambda_min))
    axes[2].set_title("Final cumulative lambda_min")
    axes[2].set_yscale("log")
    axes[2].grid(True, axis="y", alpha=0.3)

    for ax in axes:
        ax.set_xticks(x)
        ax.set_xticklabels(_multiline_labels(scenario_names))

    fig.suptitle("Caracciolo PC1 Excitation Summary")
    fig.tight_layout()

    out_path = out_dir / f"{prefix}_13_excitation_final_summary.png"
    _save_figure(fig, out_path)
    return out_path.name



def _plot_boundedness_summary(excitation_data: dict[str, Any], out_dir: Path, prefix: str) -> str:
    """Plot simple boundedness indicators for each excitation scenario."""
    scenarios = excitation_data["scenarios"]
    scenario_names = list(scenarios.keys())
    x = np.arange(len(scenario_names), dtype=float)

    eta1_abs_max = [float(scenarios[name]["boundedness"]["eta1_abs_max"]) for name in scenario_names]
    eta2_abs_max = [float(scenarios[name]["boundedness"]["eta2_abs_max"]) for name in scenario_names]
    torque_abs_max = [float(scenarios[name]["boundedness"]["torque_abs_max"]) for name in scenario_names]

    fig, axes = plt.subplots(1, 3, figsize=(15, 4.5))
    for ax, values, title in zip(
        axes,
        [eta1_abs_max, eta2_abs_max, torque_abs_max],
        ["eta1 abs max", "eta2 abs max", "Torque abs max"],
        strict=True,
    ):
        ax.bar(x, _safe_positive(values))
        ax.set_title(title)
        ax.set_yscale("log")
        ax.grid(True, axis="y", alpha=0.3)
        ax.set_xticks(x)
        ax.set_xticklabels(_multiline_labels(scenario_names))

    fig.suptitle("Caracciolo PC1 Rollout Boundedness Summary")
    fig.tight_layout()

    out_path = out_dir / f"{prefix}_14_boundedness_summary.png"
    _save_figure(fig, out_path)
    return out_path.name



def _plot_theta_progressions(validation_data: dict[str, Any], out_dir: Path, prefix: str) -> str:
    """Plot the estimator-parameter progression for the two PC1 parameters."""
    scenarios = validation_data["scenarios"]
    scenario_names = list(scenarios.keys())
    colors = _scenario_colors(scenario_names)
    theta_true = np.asarray(validation_data["theta_true"], dtype=float)

    fig, axes = plt.subplots(2, 1, figsize=(11, 8), sharex=True)
    labels = [r"$\hat{m}$", r"$\hat{I}_z$"]
    for idx, ax in enumerate(axes):
        for name in scenario_names:
            case = scenarios[name]
            times = np.asarray(case["cumulative"]["times"], dtype=float)
            theta = np.asarray(case["theta_progression"], dtype=float)
            ax.plot(times, theta[:, idx], label=name, color=colors[name], linewidth=2.0)
        ax.axhline(theta_true[idx], color="black", linestyle="--", linewidth=1.2, label=f"true {labels[idx]}")
        ax.set_title(f"Estimator progression - {labels[idx]}")
        ax.set_ylabel(labels[idx])
        ax.grid(True, alpha=0.3)

    axes[-1].set_xlabel("Time [s]")
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="upper center", ncol=3, frameon=False)
    fig.tight_layout(rect=(0.0, 0.0, 1.0, 0.94))

    out_path = out_dir / f"{prefix}_20_estimator_theta_progressions.png"
    _save_figure(fig, out_path)
    return out_path.name



def _plot_error_progression(validation_data: dict[str, Any], out_dir: Path, prefix: str) -> str:
    """Plot the norm of the parameter-estimation error over time."""
    scenarios = validation_data["scenarios"]
    scenario_names = list(scenarios.keys())
    colors = _scenario_colors(scenario_names)

    fig, ax = plt.subplots(figsize=(11, 5.5))
    for name in scenario_names:
        case = scenarios[name]
        times = np.asarray(case["cumulative"]["times"], dtype=float)
        errors = np.asarray(case["error_progression"], dtype=float)
        error_norm = np.linalg.norm(errors, axis=1)
        ax.semilogy(times, _safe_positive(error_norm), label=name, color=colors[name], linewidth=2.0)
    ax.set_title("Nominal exact-model estimator error norm progression")
    ax.set_xlabel("Time [s]")
    ax.set_ylabel(r"$||\hat{\theta} - \theta^\star||$")
    ax.grid(True, alpha=0.3)
    ax.legend(loc="upper right")

    out_path = out_dir / f"{prefix}_21_estimator_error_norm.png"
    _save_figure(fig, out_path)
    return out_path.name



def _plot_validation_summary(validation_data: dict[str, Any], out_dir: Path, prefix: str) -> str:
    """Plot final validation success indicators for the PC1 estimator study."""
    scenarios = validation_data["scenarios"]
    scenario_names = list(scenarios.keys())
    x = np.arange(len(scenario_names), dtype=float)

    final_error_norm = [float(scenarios[name]["final_error_norm"]) for name in scenario_names]
    converged = [1.0 if bool(scenarios[name]["converged_10pct"]) else 0.0 for name in scenario_names]

    fig, axes = plt.subplots(1, 2, figsize=(12, 4.5))
    axes[0].bar(x, _safe_positive(final_error_norm))
    axes[0].set_title("Final parameter error norm")
    axes[0].set_yscale("log")
    axes[0].grid(True, axis="y", alpha=0.3)

    axes[1].bar(x, converged)
    axes[1].set_title("Converged within 10%")
    axes[1].set_ylim(0.0, 1.2)
    axes[1].set_yticks([0.0, 1.0])
    axes[1].grid(True, axis="y", alpha=0.3)

    for ax in axes:
        ax.set_xticks(x)
        ax.set_xticklabels(_multiline_labels(scenario_names))

    fig.suptitle("Caracciolo PC1 Estimator Validation Summary (nominal exact-model)")
    fig.tight_layout()

    out_path = out_dir / f"{prefix}_22_estimator_final_summary.png"
    _save_figure(fig, out_path)
    return out_path.name



def generate_caracciolo_pc1_plots(
    *,
    local_precheck_path: Path,
    excitation_path: Path,
    estimator_validation_path: Path,
    out_root: Path,
    prefix: str = "caracciolo_identifiability_PC1",
) -> dict[str, Any]:
    """Generate the full PC1 figure set and return a manifest dictionary."""
    out_dir = _ensure_dir(out_root)
    local_data = _load_json(local_precheck_path)
    excitation_data = _load_json(excitation_path)
    validation_data = _load_json(estimator_validation_path)

    # The generated files are ordered to mirror the narrative of the milestone:
    # local precheck -> excitation study -> estimator validation.
    generated_files = [
        _plot_local_precheck(local_data, out_dir, prefix),
        _plot_progressions(excitation_data, out_dir, prefix, quantity_key="rank_progression", quantity_label="Rank", filename_suffix="10_excitation_rank_progressions", use_log_scale=False),
        _plot_progressions(excitation_data, out_dir, prefix, quantity_key="sigma_min_progression", quantity_label="sigma_min", filename_suffix="11_excitation_sigma_progressions", use_log_scale=True),
        _plot_progressions(excitation_data, out_dir, prefix, quantity_key="lambda_min_progression", quantity_label="lambda_min", filename_suffix="12_excitation_lambda_progressions", use_log_scale=True),
        _plot_excitation_summary(excitation_data, out_dir, prefix),
        _plot_boundedness_summary(excitation_data, out_dir, prefix),
        _plot_theta_progressions(validation_data, out_dir, prefix),
        _plot_error_progression(validation_data, out_dir, prefix),
        _plot_validation_summary(validation_data, out_dir, prefix),
    ]

    manifest = {
        "analysis_scope": "Caracciolo PC1 figure report",
        "local_precheck_path": str(local_precheck_path),
        "excitation_path": str(excitation_path),
        "estimator_validation_path": str(estimator_validation_path),
        "out_root": str(out_dir),
        "generated_files": generated_files,
    }
    manifest_path = out_dir / f"{prefix}_manifest.json"
    manifest_path.write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    return manifest



def _default_structural_dir() -> Path:
    """Return the default directory used by the standalone CLI entry point."""
    return Path.cwd() / "ros2_ws" / "analysis_out" / "structural" / "Caracciolo"



def build_arg_parser() -> argparse.ArgumentParser:
    """Build the CLI parser for the standalone PC1 plot-report script."""
    parser = argparse.ArgumentParser(description="Generate Caracciolo PC1 identifiability milestone figures from the official JSON reports.")
    default_dir = _default_structural_dir()
    parser.add_argument("--local-precheck", default=default_dir / "caracciolo_identifiability_PC1_local_precheck.json")
    parser.add_argument("--excitation", default=default_dir / "caracciolo_identifiability_PC1_excitation.json")
    parser.add_argument("--estimator-validation", default=default_dir / "caracciolo_identifiability_PC1_estimator_validation.json")
    parser.add_argument("--out-root", default=default_dir / "caracciolo_identifiability_PC1_figures")
    parser.add_argument("--prefix", default="caracciolo_identifiability_PC1")
    return parser



def main() -> None:
    """CLI entry point for generating the PC1 plot/report bundle."""
    args = build_arg_parser().parse_args()
    manifest = generate_caracciolo_pc1_plots(
        local_precheck_path=Path(args.local_precheck).expanduser().resolve(),
        excitation_path=Path(args.excitation).expanduser().resolve(),
        estimator_validation_path=Path(args.estimator_validation).expanduser().resolve(),
        out_root=Path(args.out_root).expanduser().resolve(),
        prefix=str(args.prefix),
    )
    print(json.dumps(manifest, indent=2))


if __name__ == "__main__":
    main()
