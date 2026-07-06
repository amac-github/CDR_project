# Copyright (c) 2026 Alexandru Mina Amariei Cojocaru. All rights reserved.
# No license is granted for use, copying, modification, or distribution without prior written permission.

from __future__ import annotations

"""PC2 gain sweep for Trojnacki adaptive-identification tracking tradeoffs."""

import argparse
import json
from dataclasses import asdict, dataclass
from itertools import product
from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg", force=True)

import matplotlib.pyplot as plt
import numpy as np

from scout_controllers.gains_trojnacki import (
    default_trojnacki_gains_file,
    load_trojnacki_gains_profile,
)
from scout_experiments.closed_loop_report_trojnacki import (
    _drive_resistance_nominal_from_result,
    _final_drive_resistance_hat_from_result,
)
from scout_experiments.closed_loop_simulation_trojnacki import run_closed_loop_trojnacki
from scout_experiments.report_common_trojnacki import scenario_config_dir_trojnacki
from scout_experiments.wheel_drive_identifiability_trojnacki import (
    electrical_regressor_identifiability_metrics_trojnacki,
)


@dataclass(frozen=True)
class Pc2GainCandidateTrojnacki:
    """One combination of PC2 adaptive gains evaluated in the sweep."""

    identification_current_gain_pc2_scale: float
    identification_wheel_surface_pc2_scale: float
    identification_wheel_integral_pc2_scale: float

    @property
    def key(self) -> str:
        return (
            f"cg{_format_gain_token(self.identification_current_gain_pc2_scale)}_"
            f"ws{_format_gain_token(self.identification_wheel_surface_pc2_scale)}_"
            f"wi{_format_gain_token(self.identification_wheel_integral_pc2_scale)}"
        )

    def gains_override(self) -> dict[str, float]:
        return {
            "identification_current_gain_pc2_scale": float(self.identification_current_gain_pc2_scale),
            "identification_wheel_surface_pc2_scale": float(self.identification_wheel_surface_pc2_scale),
            "identification_wheel_integral_pc2_scale": float(self.identification_wheel_integral_pc2_scale),
        }


def _format_gain_token(value: float) -> str:
    return f"{float(value):.2f}".replace(".", "p")


def _rms(values: np.ndarray) -> float:
    arr = np.asarray(values, dtype=float)
    return float(np.sqrt(np.mean(arr**2)))


def _peak_abs(values: np.ndarray) -> float:
    arr = np.asarray(values, dtype=float)
    return float(np.max(np.abs(arr)))


def _parse_csv_floats(raw: str) -> tuple[float, ...]:
    if str(raw).strip() == "":
        return tuple()
    return tuple(float(item.strip()) for item in str(raw).split(",") if item.strip())


def _scenario_map_trojnacki() -> dict[str, Path]:
    config_dir = scenario_config_dir_trojnacki()
    return {
        "10_pc1_common_reversal": config_dir / "id_troj_wd_pc1_common_reversal.yaml",
        "20_pc1_differential_reversal": config_dir / "id_troj_wd_pc1_differential_reversal.yaml",
        "30_pc2_highspeed_multisine": config_dir / "id_troj_wd_pc2_highspeed_multisine.yaml",
        "40_pc2_highspeed_broadband": config_dir / "id_troj_wd_pc2_highspeed_broadband.yaml",
    }


def _candidate_grid(
    controller_gains: dict[str, Any],
    *,
    current_gain_values: tuple[float, ...],
    wheel_surface_values: tuple[float, ...],
    wheel_integral_values: tuple[float, ...],
) -> list[Pc2GainCandidateTrojnacki]:
    baseline = Pc2GainCandidateTrojnacki(
        identification_current_gain_pc2_scale=float(controller_gains["identification_current_gain_pc2_scale"]),
        identification_wheel_surface_pc2_scale=float(controller_gains["identification_wheel_surface_pc2_scale"]),
        identification_wheel_integral_pc2_scale=float(controller_gains["identification_wheel_integral_pc2_scale"]),
    )
    tuples = {
        (
            float(cg),
            float(ws),
            float(wi),
        )
        for cg, ws, wi in product(current_gain_values, wheel_surface_values, wheel_integral_values)
    }
    tuples.add(
        (
            baseline.identification_current_gain_pc2_scale,
            baseline.identification_wheel_surface_pc2_scale,
            baseline.identification_wheel_integral_pc2_scale,
        )
    )
    candidates = [
        Pc2GainCandidateTrojnacki(
            identification_current_gain_pc2_scale=cg,
            identification_wheel_surface_pc2_scale=ws,
            identification_wheel_integral_pc2_scale=wi,
        )
        for cg, ws, wi in sorted(tuples)
    ]
    candidates.sort(key=lambda item: item.key)
    if baseline.key in {candidate.key for candidate in candidates}:
        candidates.sort(key=lambda item: (item.key != baseline.key, item.key))
    return candidates


def _compute_stage2_seed_drive_resistance(
    candidate: Pc2GainCandidateTrojnacki,
    *,
    dt: float,
    gains_file: str,
    duration_override: float | None,
    controller_gains: dict[str, Any],
) -> dict[str, Any]:
    scenario_map = _scenario_map_trojnacki()
    stage1_keys = ("10_pc1_common_reversal", "20_pc1_differential_reversal")
    stage1_estimates: list[float] = []
    nominals: list[float] = []
    for case_key in stage1_keys:
        result = run_closed_loop_trojnacki(
            controller_name="adaptive_backstepping_trojnacki",
            scenario_file=str(scenario_map[case_key]),
            duration=duration_override,
            dt=dt,
            gains_file=gains_file,
            gains_override=candidate.gains_override(),
        )
        estimate = _final_drive_resistance_hat_from_result(result)
        nominal = _drive_resistance_nominal_from_result(result)
        if estimate is not None and np.isfinite(estimate):
            stage1_estimates.append(float(estimate))
        if nominal is not None and np.isfinite(nominal):
            nominals.append(float(nominal))

    if not stage1_estimates:
        return {
            "staged_seed_drive_resistance_absolute": None,
            "staged_seed_drive_resistance_raw_absolute": None,
            "staged_seed_source_keys": list(stage1_keys),
        }

    raw_seed = float(np.median(np.asarray(stage1_estimates, dtype=float)))
    clamped_seed = raw_seed
    if nominals:
        nominal_drive_resistance = float(np.median(np.asarray(nominals, dtype=float)))
        lower = max(
            float(controller_gains.get("identification_stage2_drive_seed_min_scale", 0.75)) * nominal_drive_resistance,
            1.0e-9,
        )
        upper = max(
            float(controller_gains.get("identification_stage2_drive_seed_max_scale", 0.95)) * nominal_drive_resistance,
            lower,
        )
        clamped_seed = float(np.clip(raw_seed, lower, upper))

    return {
        "staged_seed_drive_resistance_absolute": clamped_seed,
        "staged_seed_drive_resistance_raw_absolute": raw_seed,
        "staged_seed_source_keys": list(stage1_keys),
    }


def _evaluate_pc2_case(
    candidate: Pc2GainCandidateTrojnacki,
    case_key: str,
    *,
    dt: float,
    gains_file: str,
    duration_override: float | None,
    staged_seed_drive_resistance: float | None,
) -> dict[str, Any]:
    scenario_path = _scenario_map_trojnacki()[case_key]
    gains_override = candidate.gains_override()
    if staged_seed_drive_resistance is not None:
        gains_override["staged_seed_drive_resistance_absolute"] = float(staged_seed_drive_resistance)

    result = run_closed_loop_trojnacki(
        controller_name="adaptive_backstepping_trojnacki",
        scenario_file=str(scenario_path),
        duration=duration_override,
        dt=dt,
        gains_file=gains_file,
        gains_override=gains_override,
    )
    summary = dict(result.summary)
    diagnostics = result.diagnostics
    signals = result.signals
    reference = result.reference

    current_error = np.asarray(diagnostics["current_error"], dtype=float)
    current_cmd = np.asarray(result.control["current"], dtype=float)
    wheel = np.asarray(signals["state_wheel_omega"], dtype=float)
    wheel_ref = np.asarray(reference["wheel_omega"], dtype=float)
    parameter_hat = np.asarray(diagnostics["parameter_hat_internal"], dtype=float)
    parameter_true = np.asarray(diagnostics["parameter_true_internal"], dtype=float)
    if parameter_hat.ndim == 1:
        parameter_hat = parameter_hat[:, None]
    if parameter_true.ndim == 1:
        parameter_true = np.broadcast_to(parameter_true.reshape(1, -1), parameter_hat.shape)

    wheel_error = wheel - wheel_ref
    current_error_rms = _rms(current_error)
    current_cmd_rms = _rms(current_cmd)
    wheel_error_rms = float(summary.get("wheel_speed_error_rms", _rms(wheel_error)))
    wheel_ref_rms = _rms(wheel_ref)
    metrics = electrical_regressor_identifiability_metrics_trojnacki(result, time_from=1.0)

    return {
        "case_key": case_key,
        "scenario_file": str(scenario_path),
        "current_error_rms": current_error_rms,
        "current_error_peak": _peak_abs(current_error),
        "current_cmd_rms": current_cmd_rms,
        "current_cmd_peak": _peak_abs(current_cmd),
        "current_error_to_current_cmd_rms": current_error_rms / max(current_cmd_rms, 1.0e-12),
        "wheel_speed_error_rms": wheel_error_rms,
        "wheel_speed_error_peak": _peak_abs(wheel_error),
        "wheel_ref_rms": wheel_ref_rms,
        "wheel_ref_peak": _peak_abs(wheel_ref),
        "wheel_error_to_reference_rms": wheel_error_rms / max(wheel_ref_rms, 1.0e-12),
        "wheel_error_to_reference_peak": _peak_abs(wheel_error) / max(_peak_abs(wheel_ref), 1.0e-12),
        "k_e_n_d_hat_true_rel_error_final": float(
            abs(parameter_hat[-1, 1] - parameter_true[-1, 1]) / max(abs(parameter_true[-1, 1]), 1.0e-12)
        ),
        "identified_parameter_true_relative_error_rms_final": float(
            summary.get("identified_parameter_true_relative_error_rms_final", np.nan)
        ),
        "identified_parameter_true_relative_error_rms_ratio": float(
            summary.get("identified_parameter_true_relative_error_rms_ratio", np.nan)
        ),
        "voltage_peak": float(summary.get("voltage_peak", np.nan)),
        "parameter_dot_norm_peak": float(summary.get("parameter_dot_norm_peak", np.nan)),
        "adaptation_gate_nonzero_fraction": float(summary.get("adaptation_gate_nonzero_fraction", np.nan)),
        "solver_converged_fraction": float(summary.get("solver_converged_fraction", np.nan)),
        **metrics,
    }


def _aggregate_candidate_result(
    candidate: Pc2GainCandidateTrojnacki,
    *,
    case_results: list[dict[str, Any]],
    stage_seed: dict[str, Any],
) -> dict[str, Any]:
    aggregate_keys = (
        "current_error_rms",
        "current_error_to_current_cmd_rms",
        "wheel_speed_error_rms",
        "wheel_error_to_reference_rms",
        "k_e_n_d_hat_true_rel_error_final",
        "identified_parameter_true_relative_error_rms_final",
        "identified_parameter_true_relative_error_rms_ratio",
        "electrical_regressor_current_to_omega_norm_ratio",
        "electrical_regressor_gram_condition_number",
        "voltage_peak",
    )
    aggregate = {
        f"{key}_mean": float(np.mean([float(case[key]) for case in case_results]))
        for key in aggregate_keys
    }
    aggregate["wheel_speed_error_rms_max"] = float(max(float(case["wheel_speed_error_rms"]) for case in case_results))
    aggregate["current_error_rms_max"] = float(max(float(case["current_error_rms"]) for case in case_results))
    aggregate["k_e_n_d_hat_true_rel_error_final_max"] = float(
        max(float(case["k_e_n_d_hat_true_rel_error_final"]) for case in case_results)
    )
    return {
        **asdict(candidate),
        "key": candidate.key,
        "case_results": case_results,
        "aggregate": aggregate,
        **stage_seed,
    }


def _dominates(
    left: dict[str, Any],
    right: dict[str, Any],
    metric_keys: tuple[str, ...],
) -> bool:
    left_agg = left["aggregate"]
    right_agg = right["aggregate"]
    return all(float(left_agg[key]) <= float(right_agg[key]) + 1.0e-12 for key in metric_keys) and any(
        float(left_agg[key]) < float(right_agg[key]) - 1.0e-12 for key in metric_keys
        for key in metric_keys
    )


def _pareto_front(
    records: list[dict[str, Any]],
    *,
    metric_keys: tuple[str, ...],
) -> list[str]:
    front: list[str] = []
    for record in records:
        dominated = any(
            _dominates(other, record, metric_keys) for other in records if other["key"] != record["key"]
        )
        if not dominated:
            front.append(str(record["key"]))
    return sorted(front)


def _best_by_metric(records: list[dict[str, Any]], metric_key: str) -> str:
    best = min(records, key=lambda item: float(item["aggregate"][metric_key]))
    return str(best["key"])


def _markdown_summary(
    *,
    records: list[dict[str, Any]],
    baseline_record: dict[str, Any],
    pareto_front_keys: list[str],
    strict_baseline_dominators: list[str],
    best_tracking_key: str,
    best_current_key: str,
    best_balanced_key: str | None,
) -> str:
    baseline = baseline_record["aggregate"]
    lines = [
        "# Trojnacki PC2 Tracking Gain Sweep",
        "",
        "This sweep varies the PC2 identification gains of the unified adaptive backstepping controller while preserving the staged PC1 -> PC2 `R_d` seed logic used by the main Trojnacki report.",
        "",
        "## Baseline",
        "",
        f"- Candidate key: `{baseline_record['key']}`",
        f"- Mean wheel-speed error RMS: `{float(baseline['wheel_speed_error_rms_mean']):.6f}`",
        f"- Mean current error RMS: `{float(baseline['current_error_rms_mean']):.6f}`",
        f"- Mean `k_e*n_d` final relative error: `{float(baseline['k_e_n_d_hat_true_rel_error_final_mean']):.6f}`",
        "",
        "## Selection Summary",
        "",
        f"- Best wheel-tracking candidate: `{best_tracking_key}`",
        f"- Best current-tracking candidate: `{best_current_key}`",
        f"- Best balanced candidate under `k_e*n_d` error <= 1.25 x baseline: `{best_balanced_key or 'none'}`",
        f"- Pareto-front candidates on wheel RMS / current RMS / `k_e*n_d` error: {', '.join(f'`{key}`' for key in pareto_front_keys)}",
        f"- Candidates that strictly dominate the baseline on those three metrics: {', '.join(f'`{key}`' for key in strict_baseline_dominators) or 'none'}",
        "",
        "## Top Candidates",
        "",
        "| Candidate | wheel RMS mean | current RMS mean | current/cmd RMS mean | `k_e*n_d` rel. err mean |",
        "| --- | --- | --- | --- | --- |",
    ]
    top_records = sorted(records, key=lambda item: float(item["aggregate"]["wheel_speed_error_rms_mean"]))[:8]
    for record in top_records:
        agg = record["aggregate"]
        lines.append(
            f"| `{record['key']}` | {float(agg['wheel_speed_error_rms_mean']):.6f} | {float(agg['current_error_rms_mean']):.6f} | {float(agg['current_error_to_current_cmd_rms_mean']):.6f} | {float(agg['k_e_n_d_hat_true_rel_error_final_mean']):.6f} |"
        )
    lines.append("")
    return "\n".join(lines)


def _plot_tradeoff_scatter(
    records: list[dict[str, Any]],
    *,
    baseline_key: str,
    pareto_front_keys: list[str],
    out_path: Path,
) -> str:
    fig, ax = plt.subplots(figsize=(8.4, 5.6))
    x = np.asarray([float(record["aggregate"]["wheel_speed_error_rms_mean"]) for record in records], dtype=float)
    y = np.asarray(
        [float(record["aggregate"]["k_e_n_d_hat_true_rel_error_final_mean"]) for record in records],
        dtype=float,
    )
    c = np.asarray([float(record["aggregate"]["current_error_rms_mean"]) for record in records], dtype=float)
    scatter = ax.scatter(x, y, c=c, cmap="viridis", s=70, alpha=0.9, edgecolors="none")
    for record, x_value, y_value in zip(records, x, y, strict=False):
        if record["key"] == baseline_key:
            ax.scatter([x_value], [y_value], marker="*", s=220, color="#e15759", edgecolors="black", linewidths=0.8)
            ax.text(x_value, y_value, " baseline", fontsize=9, va="bottom", ha="left")
        elif record["key"] in pareto_front_keys:
            ax.scatter([x_value], [y_value], facecolors="none", edgecolors="#222222", s=130, linewidths=1.1)
            ax.text(x_value, y_value, f" {record['key']}", fontsize=8, va="bottom", ha="left")
    ax.set_xlabel("mean wheel-speed error RMS [rad/s]")
    ax.set_ylabel("mean `k_e*n_d` final relative error")
    ax.set_title("Trojnacki PC2 gain sweep: tracking vs identification")
    ax.grid(True, alpha=0.25)
    colorbar = fig.colorbar(scatter, ax=ax)
    colorbar.set_label("mean current error RMS [A]")
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.tight_layout()
    fig.savefig(out_path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    return str(out_path.name)


def run_pc2_tracking_gain_sweep_trojnacki(
    *,
    out_root: str,
    dt: float = 0.005,
    gains_file: str = "",
    current_gain_values: tuple[float, ...] = (0.70, 1.00, 1.30),
    wheel_surface_values: tuple[float, ...] = (0.35, 0.55, 0.75),
    wheel_integral_values: tuple[float, ...] = (0.20, 0.35, 0.50),
    case_keys: tuple[str, ...] = ("30_pc2_highspeed_multisine", "40_pc2_highspeed_broadband"),
    duration_override: float | None = None,
) -> dict[str, Any]:
    gains_path = gains_file or default_trojnacki_gains_file()
    controller_gains = load_trojnacki_gains_profile(gains_path, "adaptive_backstepping_trojnacki", strict=True)
    candidates = _candidate_grid(
        controller_gains,
        current_gain_values=current_gain_values,
        wheel_surface_values=wheel_surface_values,
        wheel_integral_values=wheel_integral_values,
    )
    out_path = Path(out_root)
    out_path.mkdir(parents=True, exist_ok=True)

    records: list[dict[str, Any]] = []
    for candidate in candidates:
        stage_seed = _compute_stage2_seed_drive_resistance(
            candidate,
            dt=dt,
            gains_file=gains_path,
            duration_override=duration_override,
            controller_gains=controller_gains,
        )
        case_results = [
            _evaluate_pc2_case(
                candidate,
                case_key,
                dt=dt,
                gains_file=gains_path,
                duration_override=duration_override,
                staged_seed_drive_resistance=stage_seed["staged_seed_drive_resistance_absolute"],
            )
            for case_key in case_keys
        ]
        records.append(
            _aggregate_candidate_result(
                candidate,
                case_results=case_results,
                stage_seed=stage_seed,
            )
        )

    baseline_candidate = Pc2GainCandidateTrojnacki(
        identification_current_gain_pc2_scale=float(controller_gains["identification_current_gain_pc2_scale"]),
        identification_wheel_surface_pc2_scale=float(controller_gains["identification_wheel_surface_pc2_scale"]),
        identification_wheel_integral_pc2_scale=float(controller_gains["identification_wheel_integral_pc2_scale"]),
    )
    baseline_record = next(record for record in records if record["key"] == baseline_candidate.key)
    metric_keys = (
        "wheel_speed_error_rms_mean",
        "current_error_rms_mean",
        "k_e_n_d_hat_true_rel_error_final_mean",
    )
    pareto_front_keys = _pareto_front(records, metric_keys=metric_keys)
    strict_baseline_dominators = [
        record["key"]
        for record in records
        if record["key"] != baseline_record["key"] and _dominates(record, baseline_record, metric_keys)
    ]
    best_tracking_key = _best_by_metric(records, "wheel_speed_error_rms_mean")
    best_current_key = _best_by_metric(records, "current_error_rms_mean")

    balanced_limit = 1.25 * float(baseline_record["aggregate"]["k_e_n_d_hat_true_rel_error_final_mean"])
    balanced_candidates = [
        record
        for record in records
        if float(record["aggregate"]["k_e_n_d_hat_true_rel_error_final_mean"]) <= balanced_limit + 1.0e-12
    ]
    best_balanced_key = None
    if balanced_candidates:
        best_balanced_key = min(
            balanced_candidates,
            key=lambda item: (
                float(item["aggregate"]["wheel_speed_error_rms_mean"]),
                float(item["aggregate"]["current_error_rms_mean"]),
                float(item["aggregate"]["k_e_n_d_hat_true_rel_error_final_mean"]),
            ),
        )["key"]

    summary_figure = _plot_tradeoff_scatter(
        records,
        baseline_key=baseline_record["key"],
        pareto_front_keys=pareto_front_keys,
        out_path=out_path / "pc2_tracking_gain_sweep_tradeoff.png",
    )
    report_md = _markdown_summary(
        records=records,
        baseline_record=baseline_record,
        pareto_front_keys=pareto_front_keys,
        strict_baseline_dominators=strict_baseline_dominators,
        best_tracking_key=best_tracking_key,
        best_current_key=best_current_key,
        best_balanced_key=best_balanced_key,
    )
    manifest = {
        "dt": float(dt),
        "gains_file": gains_path,
        "case_keys": list(case_keys),
        "duration_override": duration_override,
        "records": records,
        "baseline_key": baseline_record["key"],
        "pareto_front_keys": pareto_front_keys,
        "strict_baseline_dominators": strict_baseline_dominators,
        "best_tracking_key": best_tracking_key,
        "best_current_key": best_current_key,
        "best_balanced_key": best_balanced_key,
        "summary_figure": summary_figure,
    }
    (out_path / "pc2_tracking_gain_sweep_trojnacki.json").write_text(
        json.dumps(manifest, indent=2, sort_keys=True),
        encoding="utf-8",
    )
    (out_path / "pc2_tracking_gain_sweep_trojnacki.md").write_text(report_md, encoding="utf-8")
    return manifest


def main() -> None:
    parser = argparse.ArgumentParser(description="Sweep PC2 adaptive identification gains for Trojnacki tracking/identification tradeoffs.")
    parser.add_argument(
        "--out-root",
        default="analysis_out/identification/trojnacki/pc2_tracking_gain_sweep",
        help="Directory where the sweep JSON/Markdown summary will be written.",
    )
    parser.add_argument("--dt", type=float, default=0.005)
    parser.add_argument("--gains-file", default="")
    parser.add_argument("--current-gain-values", default="0.70,1.00,1.30")
    parser.add_argument("--wheel-surface-values", default="0.35,0.55,0.75")
    parser.add_argument("--wheel-integral-values", default="0.20,0.35,0.50")
    parser.add_argument("--case-keys", default="30_pc2_highspeed_multisine,40_pc2_highspeed_broadband")
    parser.add_argument("--duration-override", type=float, default=None)
    args = parser.parse_args()

    manifest = run_pc2_tracking_gain_sweep_trojnacki(
        out_root=args.out_root,
        dt=float(args.dt),
        gains_file=str(args.gains_file),
        current_gain_values=_parse_csv_floats(args.current_gain_values),
        wheel_surface_values=_parse_csv_floats(args.wheel_surface_values),
        wheel_integral_values=_parse_csv_floats(args.wheel_integral_values),
        case_keys=tuple(str(item).strip() for item in str(args.case_keys).split(",") if str(item).strip()),
        duration_override=args.duration_override,
    )
    print(
        json.dumps(
            {
                "report": str(Path(args.out_root) / "pc2_tracking_gain_sweep_trojnacki.json"),
                "baseline_key": manifest["baseline_key"],
                "best_tracking_key": manifest["best_tracking_key"],
                "best_balanced_key": manifest["best_balanced_key"],
            },
            indent=2,
            sort_keys=True,
        )
    )


if __name__ == "__main__":
    main()
