# Copyright (c) 2026 Alexandru Mina Amariei Cojocaru. All rights reserved.
# No license is granted for use, copying, modification, or distribution without prior written permission.

from __future__ import annotations

"""Standalone zero-dynamics report for the Caracciolo look-ahead output.

The script packages the relative-degree and formal zero-manifold diagnostics
already available in ``scout_model_caracciolo`` into figures and a compact
Markdown explanation that can be referenced by the larger experiment reports.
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
from scout_model_caracciolo.zero_dynamics import lookahead_zero_dynamics_summary
from scout_structural_analysis.caracciolo_operating_points import caracciolo_operating_points


POINT_ORDER = ("rest", "straight_cruise", "turn_cruise", "near_singularity")


def _save_figure(fig: plt.Figure, out_path: Path) -> str:
    """Persist one summary figure and return its path relative to the report root."""
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=160, bbox_inches="tight")
    plt.close(fig)
    return str(out_path.relative_to(out_path.parents[1]))


def _plot_relative_degree_summary(report: dict[str, Any], *, out_path: Path) -> str:
    """Plot relative-degree totals, chain rank, and zero-dynamics dimension."""
    names = [name for name in POINT_ORDER if name in report]
    x = np.arange(len(names), dtype=float)
    rd_sum = [
        float(report[name]["relative_degree"]["total_relative_degree"])
        if report[name]["relative_degree"]["relative_degree_defined"]
        else 0.0
        for name in names
    ]
    chain_rank = [float(report[name]["relative_degree"]["chain_coordinate_rank"]) for name in names]
    zero_dim = [
        (
            float(report[name]["zero_dynamics_dimension"])
            if report[name]["zero_dynamics_dimension"] is not None
            else np.nan
        )
        for name in names
    ]

    fig, axes = plt.subplots(1, 2, figsize=(12, 4.5))
    axes[0].bar(x - 0.15, rd_sum, width=0.3, label="sum r_i")
    axes[0].bar(x + 0.15, chain_rank, width=0.3, label="chain rank")
    axes[0].set_title("Look-ahead relative degree summary")
    axes[0].set_ylabel("dimension")
    axes[0].set_ylim(0.0, 6.5)
    axes[0].set_xticks(x)
    axes[0].set_xticklabels([name.replace("_", "\n") for name in names])
    axes[0].grid(True, axis="y", alpha=0.3)
    axes[0].legend()

    axes[1].bar(x, zero_dim, color="#e15759")
    axes[1].set_title("Zero-dynamics dimension")
    axes[1].set_ylabel("dimension")
    axes[1].set_ylim(0.0, 1.2)
    axes[1].set_xticks(x)
    axes[1].set_xticklabels([name.replace("_", "\n") for name in names])
    axes[1].grid(True, axis="y", alpha=0.3)
    for idx, value in enumerate(zero_dim):
        if np.isnan(value):
            axes[1].text(x[idx], 0.06, "N/A", ha="center", va="bottom", fontsize=9, color="#444444")

    fig.suptitle("Caracciolo zero-dynamics structural reading")
    fig.tight_layout()
    return _save_figure(fig, out_path)


def _plot_zero_manifold_geometry(report: dict[str, Any], *, out_path: Path) -> str:
    """Plot the structural geometry linking ``eta1`` and manifold validity."""
    names = [name for name in POINT_ORDER if name in report]
    x = np.arange(len(names), dtype=float)
    eta1_abs = [float(report[name]["relative_degree"]["eta1_abs"]) for name in names]
    det_abs = [abs(float(report[name]["relative_degree"]["decoupling_determinant"])) for name in names]
    manifold_valid = [1.0 if bool(report[name]["formal_zero_manifold_validity"]["valid"]) else 0.0 for name in names]

    fig, axes = plt.subplots(1, 3, figsize=(15, 4.5))
    axes[0].bar(x, eta1_abs, color="#4e79a7")
    axes[0].set_title(r"$|\eta_1|$ at operating point")
    axes[0].set_xticks(x)
    axes[0].set_xticklabels([name.replace("_", "\n") for name in names])
    axes[0].grid(True, axis="y", alpha=0.3)

    axes[1].bar(x, np.maximum(det_abs, 1.0e-12), color="#59a14f")
    axes[1].set_yscale("log")
    axes[1].set_title("|det(decoupling)|")
    axes[1].set_xticks(x)
    axes[1].set_xticklabels([name.replace("_", "\n") for name in names])
    axes[1].grid(True, axis="y", alpha=0.3)

    axes[2].bar(x, manifold_valid, color="#f28e2b")
    axes[2].set_title("Formal zero manifold valid")
    axes[2].set_ylim(0.0, 1.2)
    axes[2].set_yticks([0.0, 1.0])
    axes[2].set_xticks(x)
    axes[2].set_xticklabels([name.replace("_", "\n") for name in names])
    axes[2].grid(True, axis="y", alpha=0.3)

    fig.suptitle("Caracciolo zero manifold geometry")
    fig.tight_layout()
    return _save_figure(fig, out_path)


def _markdown(report: dict[str, Any], figures: list[str]) -> str:
    """Render the human-readable explanation of the zero-dynamics verdicts."""
    lines = [
        "# Caracciolo Zero Dynamics Report",
        "",
        "This report studies the native Caracciolo feedback-linearization output `Z` through relative degree, normal-form coordinates, and formal zero-manifold geometry.",
        "",
        "## Main Reading",
        "",
        "- Away from `eta1 = 0`, the look-ahead output has relative degree `[3, 3]` and no internal coordinates remain in the exact FL chart.",
        "- The formal zero-output manifold forces `eta1 = 0`, so it lies on the decoupling singularity and is not an admissible exact-FL operating set.",
        "- This explains why posture-like regulation around low forward speed needs supervision rather than a naive pure-FL terminal closure.",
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
        rel = payload["relative_degree"]
        manifold = payload["formal_zero_manifold_validity"]
        zero_dim = (
            str(payload["zero_dynamics_dimension"])
            if payload["zero_dynamics_dimension"] is not None
            else "N/A (relative degree not defined)"
        )
        lines.extend(
            [
                f"### {name}",
                "",
                f"- Relative degree defined: `{rel['relative_degree_defined']}`",
                f"- Relative degree vector: `{rel['relative_degree_vector']}`",
                f"- Chain rank: `{rel['chain_coordinate_rank']}`",
                f"- Zero-dynamics dimension: `{zero_dim}`",
                f"- Formal zero manifold valid: `{manifold['valid']}`",
                f"- Verdict: `{payload['verdict']}`",
                f"- Note: {payload['note']}",
                "",
            ]
        )
    return "\n".join(lines).strip() + "\n"


def build_report(
    *,
    out_root: str,
) -> dict[str, Any]:
    """Generate JSON, Markdown, and figures for the zero-dynamics study."""
    out_path = Path(out_root)
    summary_dir = out_path / "summary"
    out_path.mkdir(parents=True, exist_ok=True)
    summary_dir.mkdir(parents=True, exist_ok=True)

    report: dict[str, Any] = {
        "__meta__": {
            "analysis_scope": "Caracciolo zero-dynamics and normal-form report",
            "output_set": "Z",
            "operating_points": list(POINT_ORDER),
        }
    }
    for point_name, state in caracciolo_operating_points().items():
        report[point_name] = json_ready(lookahead_zero_dynamics_summary(state))

    summary_figures = [
        _plot_relative_degree_summary(report, out_path=summary_dir / "00_relative_degree_summary.png"),
        _plot_zero_manifold_geometry(report, out_path=summary_dir / "01_zero_manifold_geometry.png"),
    ]

    manifest = {
        "analysis_scope": "Caracciolo zero-dynamics report",
        "out_root": str(out_path),
        "report": report,
        "summary_figures": summary_figures,
    }
    report_json = out_path / "caracciolo_zero_dynamics_report.json"
    report_md = out_path / "caracciolo_zero_dynamics_report.md"
    report_json.write_text(json.dumps(json_ready(manifest), indent=2, allow_nan=False), encoding="utf-8")
    report_md.write_text(_markdown(report, summary_figures), encoding="utf-8")
    return manifest


def main() -> None:
    """CLI entry point for the Caracciolo zero-dynamics report generator."""
    parser = argparse.ArgumentParser(description="Generate the Caracciolo zero-dynamics report.")
    parser.add_argument(
        "--out-root",
        default="analysis_out/structural/caracciolo/zero_dynamics_report",
        help="Output directory for JSON, Markdown, and figures.",
    )
    args = parser.parse_args()
    manifest = build_report(out_root=args.out_root)
    print(json.dumps({"report": str(Path(manifest["out_root"]) / "caracciolo_zero_dynamics_report.json")}, indent=2))


if __name__ == "__main__":
    main()
