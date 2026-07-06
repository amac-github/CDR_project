# Copyright (c) 2026 Alexandru Mina Amariei Cojocaru. All rights reserved.
# No license is granted for use, copying, modification, or distribution without prior written permission.

from __future__ import annotations

"""Standalone report for Caracciolo controllability-related structural facts.

The script reads the structural-analysis controllability report, converts it to
compact figures, and emits a short Markdown narrative focused on the
difference between nonlinear accessibility, linearized reachability, and the
more restrictive local weak controllability interpretation.
"""

import argparse
import json
from pathlib import Path
from typing import Any

import matplotlib
import numpy as np

matplotlib.use("Agg", force=True)

import matplotlib.pyplot as plt

from scout_experiments.caracciolo_report_common import json_ready
from scout_structural_analysis.controllability_caracciolo import (
    caracciolo_operating_point_controllability_report,
)


POINT_ORDER = ("rest", "straight_cruise", "turn_cruise", "near_singularity")


def _save_figure(fig: plt.Figure, out_path: Path) -> str:
    """Persist one summary figure and return its path relative to the report root."""
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=160, bbox_inches="tight")
    plt.close(fig)
    return str(out_path.relative_to(out_path.parents[1]))


def _plot_rank_summary(report: dict[str, Any], *, out_path: Path) -> str:
    """Plot strong accessibility, accessibility, and linearized reachability ranks."""
    names = [name for name in POINT_ORDER if name in report]
    x = np.arange(len(names), dtype=float)
    strong_rank = [float(report[name]["strong_accessibility_rank"]) for name in names]
    accessibility_rank = [float(report[name]["accessibility_rank"]) for name in names]
    reachability_rank = [float(report[name]["linearized_reachability_rank"]) for name in names]

    fig, ax = plt.subplots(figsize=(12, 4.8))
    ax.bar(x - 0.25, strong_rank, width=0.25, label="strong accessibility")
    ax.bar(x, accessibility_rank, width=0.25, label="accessibility")
    ax.bar(x + 0.25, reachability_rank, width=0.25, label="linearized reachability")
    ax.set_xticks(x)
    ax.set_xticklabels([name.replace("_", "\n") for name in names])
    ax.set_ylim(0.0, 6.5)
    ax.set_ylabel("rank")
    ax.set_title("Caracciolo controllability-related ranks")
    ax.grid(True, axis="y", alpha=0.3)
    ax.legend()
    fig.tight_layout()
    return _save_figure(fig, out_path)


def _plot_equilibrium_summary(report: dict[str, Any], *, out_path: Path) -> str:
    """Plot zero-input drift and equilibrium flags for the canonical points."""
    names = [name for name in POINT_ORDER if name in report]
    x = np.arange(len(names), dtype=float)
    drift_norm = [float(report[name]["zero_input_drift_norm"]) for name in names]
    equilibrium = [1.0 if bool(report[name]["is_zero_input_equilibrium"]) else 0.0 for name in names]

    fig, axes = plt.subplots(1, 2, figsize=(12, 4.5))
    axes[0].bar(x, np.maximum(drift_norm, 1.0e-12), color="#4e79a7")
    axes[0].set_yscale("log")
    axes[0].set_title("Zero-input drift norm")
    axes[0].set_xticks(x)
    axes[0].set_xticklabels([name.replace("_", "\n") for name in names])
    axes[0].grid(True, axis="y", alpha=0.3)

    axes[1].bar(x, equilibrium, color="#59a14f")
    axes[1].set_title("Zero-input equilibrium")
    axes[1].set_ylim(0.0, 1.2)
    axes[1].set_yticks([0.0, 1.0])
    axes[1].set_xticks(x)
    axes[1].set_xticklabels([name.replace("_", "\n") for name in names])
    axes[1].grid(True, axis="y", alpha=0.3)
    fig.tight_layout()
    return _save_figure(fig, out_path)


def _markdown(report: dict[str, Any], figures: list[str]) -> str:
    """Render the short human-readable summary of the controllability report."""
    lines = [
        "# Caracciolo Controllability Report",
        "",
        "This report distinguishes nonlinear accessibility from linearized reachability and only makes an automatic local weak controllability claim at zero-input equilibria.",
        "",
    ]
    if figures:
        lines.extend(["## Figures", ""])
        for figure in figures:
            lines.append(f"- [{figure}]({figure})")
        lines.append("")

    lines.extend(["## Operating Points", ""])
    for name in POINT_ORDER:
        if name not in report:
            continue
        payload = report[name]
        lines.extend(
            [
                f"### {name}",
                "",
                f"- Strong accessibility rank: `{payload['strong_accessibility_rank']}`",
                f"- Accessibility rank: `{payload['accessibility_rank']}`",
                f"- Linearized reachability rank: `{payload['linearized_reachability_rank']}`",
                f"- Zero-input equilibrium: `{payload['is_zero_input_equilibrium']}`",
                f"- Local weak controllability verdict: `{payload['local_weak_controllability_verdict']}`",
                f"- Note: {payload['interpretation_note']}",
                "",
            ]
        )
    return "\n".join(lines).strip() + "\n"


def build_report(*, out_root: str) -> dict[str, Any]:
    """Generate JSON, Markdown, and summary figures for controllability results."""
    out_path = Path(out_root)
    summary_dir = out_path / "summary"
    out_path.mkdir(parents=True, exist_ok=True)
    summary_dir.mkdir(parents=True, exist_ok=True)

    report = json_ready(caracciolo_operating_point_controllability_report())
    figures = [
        _plot_rank_summary(report, out_path=summary_dir / "00_rank_summary.png"),
        _plot_equilibrium_summary(report, out_path=summary_dir / "01_equilibrium_summary.png"),
    ]
    manifest = {
        "analysis_scope": "Caracciolo controllability report",
        "out_root": str(out_path),
        "report": report,
        "summary_figures": figures,
    }
    report_json = out_path / "caracciolo_controllability_report.json"
    report_md = out_path / "caracciolo_controllability_report.md"
    report_json.write_text(json.dumps(manifest, indent=2, allow_nan=False), encoding="utf-8")
    report_md.write_text(_markdown(report, figures), encoding="utf-8")
    return manifest


def main() -> None:
    """CLI entry point for the Caracciolo controllability report generator."""
    parser = argparse.ArgumentParser(description="Generate the Caracciolo controllability report.")
    parser.add_argument(
        "--out-root",
        default="analysis_out/structural/caracciolo/controllability_report",
        help="Output directory for the report.",
    )
    args = parser.parse_args()
    manifest = build_report(out_root=args.out_root)
    print(json.dumps({"report": str(Path(manifest["out_root"]) / "caracciolo_controllability_report.json")}, indent=2))


if __name__ == "__main__":
    main()
