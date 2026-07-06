# Copyright (c) 2026 Alexandru Mina Amariei Cojocaru. All rights reserved.
# No license is granted for use, copying, modification, or distribution without prior written permission.

from __future__ import annotations

"""Figure/report generator for the main Caracciolo structural milestone.

This script is a pure post-processing layer: it reads the official JSON reports
for accessibility and observability and converts them into a compact set of
summary figures. No structural analysis is recomputed here.
"""

import argparse
import json
from pathlib import Path
from typing import Any

import matplotlib
import numpy as np

matplotlib.use("Agg", force=True)

import matplotlib.pyplot as plt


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
    mask so the bars can later be annotated/hatch-marked as truly infinite.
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


def _caracciolo_points() -> list[str]:
    """Return the canonical operating points used by the Caracciolo reports."""
    return ["rest", "straight_cruise", "turn_cruise", "near_singularity"]


def _output_display_labels() -> dict[str, str]:
    """Return human-friendly labels for the Caracciolo output hypotheses."""
    return {
        "Y1": "Y1\nfull-state",
        "Y2": "Y2\npose+eta",
        "Y3": "Y3\npose",
        "Z": "Z\nlook-ahead",
    }


def _plot_accessibility_baseline_summary(accessibility_data: dict[str, Any], out_dir: Path, prefix: str) -> str:
    """Plot the baseline accessibility ranks at the canonical operating points."""
    points = _caracciolo_points()
    x = np.arange(len(points), dtype=float)
    width = 0.25
    strong_rank = [float(accessibility_data[name]["strong_rank"]) for name in points]
    accessibility_rank = [float(accessibility_data[name]["accessibility_rank"]) for name in points]
    linearized_rank = [float(accessibility_data[name]["linearized_rank"]) for name in points]

    fig, ax = plt.subplots(figsize=(12, 5.5))
    ax.bar(x - width, strong_rank, width=width, label="Strong rank")
    ax.bar(x, accessibility_rank, width=width, label="Accessibility rank")
    ax.bar(x + width, linearized_rank, width=width, label="Linearized rank")
    ax.set_xticks(x)
    ax.set_xticklabels(_multiline_labels(points))
    ax.set_ylabel("Rank")
    ax.set_ylim(0.0, 6.5)
    ax.set_title("Caracciolo Accessibility Baseline (lower-bound snapshot)")
    ax.grid(True, axis="y", alpha=0.3)
    ax.legend(loc="upper left")

    out_path = out_dir / f"{prefix}_00_accessibility_baseline_summary.png"
    _save_figure(fig, out_path)
    return out_path.name


def _collect_accessibility_depths(depth_sweep: dict[str, Any]) -> dict[str, dict[int, dict[str, Any]]]:
    """Extract the per-depth accessibility entries from the depth-sweep JSON."""
    collected: dict[str, dict[int, dict[str, Any]]] = {name: {} for name in _caracciolo_points()}
    for point in _caracciolo_points():
        entry = depth_sweep.get(point, {})
        for key, value in entry.items():
            if key.startswith("depth_"):
                depth = int(key.split("_")[-1])
                collected[point][depth] = value
    return collected


def _plot_accessibility_depth_progressions(depth_sweep: dict[str, Any], out_dir: Path, prefix: str) -> str:
    """Plot how accessibility rank evolves with Lie-word depth."""
    depth_map = _collect_accessibility_depths(depth_sweep)
    fig, ax = plt.subplots(figsize=(12, 5.5))
    for point, values in depth_map.items():
        depths = sorted(values.keys())
        ranks = [float(values[d]["accessibility_rank"]) for d in depths]
        ax.plot(depths, ranks, marker="o", linewidth=2.0, label=point)
    ax.set_xticks(sorted({depth for values in depth_map.values() for depth in values}))
    ax.set_xlabel("Depth / Lie-word order")
    ax.set_ylabel("Accessibility rank")
    ax.set_ylim(0.0, 6.5)
    ax.set_title("Caracciolo Accessibility Depth Progression")
    ax.grid(True, alpha=0.3)
    ax.legend(loc="lower right")

    out_path = out_dir / f"{prefix}_01_accessibility_depth_progressions.png"
    _save_figure(fig, out_path)
    return out_path.name


def _plot_accessibility_final_summary(depth_sweep: dict[str, Any], out_dir: Path, prefix: str) -> str:
    """Plot final highest-depth accessibility ranks and closure indicators."""
    depth_map = _collect_accessibility_depths(depth_sweep)
    points = _caracciolo_points()
    x = np.arange(len(points), dtype=float)

    final_rank = []
    closure = []
    for point in points:
        final_depth = max(depth_map[point])
        entry = depth_map[point][final_depth]
        final_rank.append(float(entry["accessibility_rank"]))
        closure.append(1.0 if (entry["terminated_by"] == "state_dimension" and not bool(entry["rank_is_lower_bound"])) else 0.0)

    fig, axes = plt.subplots(1, 2, figsize=(12, 4.5))
    axes[0].bar(x, final_rank)
    axes[0].set_title("Highest-depth accessibility rank")
    axes[0].set_ylabel("Rank")
    axes[0].set_ylim(0.0, 6.5)
    axes[0].grid(True, axis="y", alpha=0.3)

    axes[1].bar(x, closure)
    axes[1].set_title("Closed at highest depth")
    axes[1].set_ylim(0.0, 1.2)
    axes[1].set_yticks([0.0, 1.0])
    axes[1].grid(True, axis="y", alpha=0.3)

    for ax in axes:
        ax.set_xticks(x)
        ax.set_xticklabels(_multiline_labels(points))

    fig.suptitle("Caracciolo Accessibility Final Summary")
    fig.tight_layout()

    out_path = out_dir / f"{prefix}_02_accessibility_final_summary.png"
    _save_figure(fig, out_path)
    return out_path.name


def _load_observability_bundle(*datasets: dict[str, Any]) -> dict[str, dict[str, Any]]:
    """Collect the four single-output-set observability JSONs into one bundle."""
    bundle: dict[str, dict[str, Any]] = {}
    for data in datasets:
        output_sets = data.get("__meta__", {}).get("output_sets", [])
        if len(output_sets) != 1:
            raise ValueError("Each official observability JSON must contain exactly one output set")
        output_key = str(output_sets[0])
        bundle[output_key] = data
    return bundle


def _plot_observability_rank_summary(y1: dict[str, Any], y2: dict[str, Any], y3: dict[str, Any], z: dict[str, Any], out_dir: Path, prefix: str) -> str:
    """Plot nonlinear and linearized observability ranks across output sets."""
    bundle = _load_observability_bundle(y1, y2, y3, z)
    points = _caracciolo_points()
    outputs = ["Y1", "Y2", "Y3", "Z"]
    labels = _output_display_labels()
    x = np.arange(len(points), dtype=float)
    width = 0.18

    fig, axes = plt.subplots(1, 2, figsize=(15, 4.8), sharey=True)
    for idx, output in enumerate(outputs):
        nonlinear = [float(bundle[output][point][output]["nonlinear_rank"]) for point in points]
        linearized = [float(bundle[output][point][output]["linearized_rank"]) for point in points]
        axes[0].bar(x + (idx - 1.5) * width, nonlinear, width=width, label=labels[output])
        axes[1].bar(x + (idx - 1.5) * width, linearized, width=width, label=labels[output])

    axes[0].set_title("Nonlinear observability rank")
    axes[1].set_title("Linearized observability rank")
    for ax in axes:
        ax.set_xticks(x)
        ax.set_xticklabels(_multiline_labels(points))
        ax.set_ylim(0.0, 6.5)
        ax.grid(True, axis="y", alpha=0.3)
    axes[0].set_ylabel("Rank")
    axes[0].legend(loc="lower right")
    fig.suptitle("Caracciolo Observability Rank Summary")
    fig.tight_layout()

    out_path = out_dir / f"{prefix}_10_observability_rank_summary.png"
    _save_figure(fig, out_path)
    return out_path.name


def _plot_observability_conditioning_summary(y1: dict[str, Any], y2: dict[str, Any], y3: dict[str, Any], z: dict[str, Any], out_dir: Path, prefix: str) -> str:
    """Plot conditioning summaries for nonlinear and linearized observability."""
    bundle = _load_observability_bundle(y1, y2, y3, z)
    points = _caracciolo_points()
    outputs = ["Y1", "Y2", "Y3", "Z"]
    labels = _output_display_labels()
    x = np.arange(len(points), dtype=float)
    width = 0.18

    nonlinear_all = [
        float(bundle[output][point][output]["nonlinear_metrics"]["condition_number"])
        for output in outputs
        for point in points
    ]
    linearized_all = [
        float(bundle[output][point][output]["linearized_metrics"]["condition_number"])
        for output in outputs
        for point in points
    ]
    _, _, nonlinear_cap = _condition_plot_values(nonlinear_all)
    _, _, linearized_cap = _condition_plot_values(linearized_all)

    fig, axes = plt.subplots(1, 2, figsize=(15, 4.8))
    for idx, output in enumerate(outputs):
        nonlinear = [float(bundle[output][point][output]["nonlinear_metrics"]["condition_number"]) for point in points]
        linearized = [float(bundle[output][point][output]["linearized_metrics"]["condition_number"]) for point in points]
        nonlinear_plot, nonlinear_inf, _ = _condition_plot_values(nonlinear, cap=nonlinear_cap)
        linearized_plot, linearized_inf, _ = _condition_plot_values(linearized, cap=linearized_cap)
        nonlinear_bars = axes[0].bar(x + (idx - 1.5) * width, nonlinear_plot, width=width, label=labels[output])
        linearized_bars = axes[1].bar(x + (idx - 1.5) * width, linearized_plot, width=width, label=labels[output])
        _annotate_infinite_bars(axes[0], nonlinear_bars, nonlinear_inf)
        _annotate_infinite_bars(axes[1], linearized_bars, linearized_inf)

    axes[0].set_title("Nonlinear condition number")
    axes[1].set_title("Linearized condition number")
    for ax in axes:
        ax.set_xticks(x)
        ax.set_xticklabels(_multiline_labels(points))
        ax.set_yscale("log")
        ax.grid(True, axis="y", alpha=0.3)
    axes[0].legend(loc="upper left")
    fig.suptitle("Caracciolo Observability Conditioning Summary (hatched bars = infinite)")
    fig.tight_layout()

    out_path = out_dir / f"{prefix}_11_observability_conditioning_summary.png"
    _save_figure(fig, out_path)
    return out_path.name


def _plot_observability_outputset_summary(y1: dict[str, Any], y2: dict[str, Any], y3: dict[str, Any], z: dict[str, Any], out_dir: Path, prefix: str) -> str:
    """Compare output sets by worst-case rank and conditioning across points."""
    bundle = _load_observability_bundle(y1, y2, y3, z)
    outputs = ["Y1", "Y2", "Y3", "Z"]
    labels = _output_display_labels()
    points = _caracciolo_points()
    x = np.arange(len(outputs), dtype=float)

    min_rank = [min(float(bundle[output][point][output]["nonlinear_rank"]) for point in points) for output in outputs]
    worst_cond = [max(float(bundle[output][point][output]["nonlinear_metrics"]["condition_number"]) for point in points) for output in outputs]
    worst_cond_plot, worst_cond_inf, _ = _condition_plot_values(worst_cond)

    fig, axes = plt.subplots(1, 2, figsize=(12, 4.5))
    axes[0].bar(x, min_rank)
    axes[0].set_title("Minimum nonlinear rank across points")
    axes[0].set_ylim(0.0, 6.5)
    axes[0].grid(True, axis="y", alpha=0.3)

    cond_bars = axes[1].bar(x, worst_cond_plot)
    _annotate_infinite_bars(axes[1], cond_bars, worst_cond_inf)
    axes[1].set_title("Worst nonlinear condition number")
    axes[1].set_yscale("log")
    axes[1].grid(True, axis="y", alpha=0.3)

    for ax in axes:
        ax.set_xticks(x)
        ax.set_xticklabels([labels[output] for output in outputs])

    fig.suptitle("Caracciolo Observability Output-Set Summary (Y1/Y2 are direct-state baselines)")
    fig.tight_layout()

    out_path = out_dir / f"{prefix}_12_observability_outputset_summary.png"
    _save_figure(fig, out_path)
    return out_path.name


def generate_caracciolo_structural_plots(
    *,
    accessibility_path: Path,
    accessibility_depth_sweep_path: Path,
    observability_y1_path: Path,
    observability_y2_path: Path,
    observability_y3_path: Path,
    observability_z_path: Path,
    out_root: Path,
    prefix: str = "caracciolo_structural",
) -> dict[str, Any]:
    """Generate the full Caracciolo structural figure set and a manifest."""
    out_dir = _ensure_dir(out_root)
    accessibility = _load_json(accessibility_path)
    accessibility_depth_sweep = _load_json(accessibility_depth_sweep_path)
    observability_y1 = _load_json(observability_y1_path)
    observability_y2 = _load_json(observability_y2_path)
    observability_y3 = _load_json(observability_y3_path)
    observability_z = _load_json(observability_z_path)

    # The generated files follow the narrative of the structural milestone:
    # baseline accessibility -> depth sweep -> observability summaries.
    generated_files = [
        _plot_accessibility_baseline_summary(accessibility, out_dir, prefix),
        _plot_accessibility_depth_progressions(accessibility_depth_sweep, out_dir, prefix),
        _plot_accessibility_final_summary(accessibility_depth_sweep, out_dir, prefix),
        _plot_observability_rank_summary(observability_y1, observability_y2, observability_y3, observability_z, out_dir, prefix),
        _plot_observability_conditioning_summary(observability_y1, observability_y2, observability_y3, observability_z, out_dir, prefix),
        _plot_observability_outputset_summary(observability_y1, observability_y2, observability_y3, observability_z, out_dir, prefix),
    ]

    manifest = {
        "analysis_scope": "Caracciolo structural milestone figure report",
        "prefix": prefix,
        "out_root": str(out_dir),
        "generated_files": generated_files,
    }
    manifest_path = out_dir / f"{prefix}_manifest.json"
    manifest_path.write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    return manifest


def _default_structural_dir() -> Path:
    """Return the default structural-analysis output directory for the CLI."""
    return Path(__file__).resolve().parents[2] / "analysis_out" / "structural"


def build_arg_parser() -> argparse.ArgumentParser:
    """Build the CLI parser for the standalone structural plot-report script."""
    default_root = _default_structural_dir()
    parser = argparse.ArgumentParser(description="Generate the official Caracciolo structural milestone figures")
    parser.add_argument("--accessibility", type=Path, default=default_root / "caracciolo_accessibility.json")
    parser.add_argument("--accessibility-depth-sweep", type=Path, default=default_root / "caracciolo_accessibility_depth_sweep.json")
    parser.add_argument("--observability-y1", type=Path, default=default_root / "caracciolo_observability_Y1.json")
    parser.add_argument("--observability-y2", type=Path, default=default_root / "caracciolo_observability_Y2.json")
    parser.add_argument("--observability-y3", type=Path, default=default_root / "caracciolo_observability_Y3.json")
    parser.add_argument("--observability-z", type=Path, default=default_root / "caracciolo_observability_Z.json")
    parser.add_argument("--out-root", type=Path, default=default_root / "caracciolo_structural_figures")
    parser.add_argument("--prefix", type=str, default="caracciolo_structural")
    return parser


def main() -> None:
    """CLI entry point for generating the Caracciolo structural plot bundle."""
    args = build_arg_parser().parse_args()
    manifest = generate_caracciolo_structural_plots(
        accessibility_path=args.accessibility,
        accessibility_depth_sweep_path=args.accessibility_depth_sweep,
        observability_y1_path=args.observability_y1,
        observability_y2_path=args.observability_y2,
        observability_y3_path=args.observability_y3,
        observability_z_path=args.observability_z,
        out_root=args.out_root,
        prefix=args.prefix,
    )
    print(json.dumps(manifest, indent=2))


if __name__ == "__main__":
    main()
