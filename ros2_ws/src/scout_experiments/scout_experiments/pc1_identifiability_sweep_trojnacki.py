# Copyright (c) 2026 Alexandru Mina Amariei Cojocaru. All rights reserved.
# No license is granted for use, copying, modification, or distribution without prior written permission.

from __future__ import annotations

"""PC1 excitation sweep for Trojnacki wheel-drive identification scenarios."""

import argparse
import json
import tempfile
from dataclasses import asdict, dataclass
from pathlib import Path

import numpy as np
import yaml

from scout_controllers.gains_trojnacki import default_trojnacki_gains_file
from scout_experiments.closed_loop_simulation_trojnacki import run_closed_loop_trojnacki
from scout_experiments.wheel_drive_identifiability_trojnacki import (
    electrical_regressor_identifiability_metrics_trojnacki,
)
from scout_scenarios.trajectory_generator_trojnacki import TrajectoryGeneratorTrojnacki


@dataclass(frozen=True)
class Pc1CandidateTrojnacki:
    """One candidate wheel-bench excitation profile evaluated in the PC1 sweep."""

    key: str
    mode: str
    excitation_profile: str
    profile_omega: float
    wheel_amplitude: float
    harmonic_amplitude: float
    harmonic_multiplier: float
    reversal_sharpness: float
    wheel_bias: float = 0.0
    ramp_duration: float = 0.45
    duration: float = 10.0

    def params(self) -> dict[str, object]:
        common_phase = [0.0, 0.0, 0.0, 0.0]
        differential_phase = [0.0, float(np.pi), 0.0, float(np.pi)]
        if self.mode == "common":
            wheel_phase = common_phase
            harmonic_phase = [0.35, 0.35, 0.35, 0.35]
        elif self.mode == "differential":
            wheel_phase = differential_phase
            harmonic_phase = [0.45, -0.45, 0.45, -0.45]
        else:
            raise ValueError(f"Unsupported candidate mode: {self.mode!r}")

        return {
            "task_kind": "identification_excitation",
            "scenario_group": "pc1",
            "bench_command_mode": "wheel",
            "excitation_profile": self.excitation_profile,
            "profile_omega": float(self.profile_omega),
            "harmonic_multiplier": float(self.harmonic_multiplier),
            "ramp_duration": float(self.ramp_duration),
            "reversal_sharpness": float(self.reversal_sharpness),
            "wheel_bias": [float(self.wheel_bias)] * 4,
            "wheel_amplitude": [float(self.wheel_amplitude)] * 4,
            "harmonic_amplitude": [float(self.harmonic_amplitude)] * 4,
            "wheel_phase": wheel_phase,
            "harmonic_phase": harmonic_phase,
        }


def _pc1_candidates_trojnacki() -> list[Pc1CandidateTrojnacki]:
    return [
        Pc1CandidateTrojnacki(
            key="common_reversal_baseline",
            mode="common",
            excitation_profile="wheel_speed_common_reversal",
            profile_omega=2.7,
            wheel_amplitude=5.0,
            harmonic_amplitude=0.7,
            harmonic_multiplier=2.0,
            reversal_sharpness=3.8,
        ),
        Pc1CandidateTrojnacki(
            key="common_reversal_compromise",
            mode="common",
            excitation_profile="wheel_speed_common_reversal",
            profile_omega=3.2,
            wheel_amplitude=4.4,
            harmonic_amplitude=0.8,
            harmonic_multiplier=2.0,
            reversal_sharpness=4.3,
        ),
        Pc1CandidateTrojnacki(
            key="common_reversal_fast",
            mode="common",
            excitation_profile="wheel_speed_common_reversal",
            profile_omega=3.0,
            wheel_amplitude=4.8,
            harmonic_amplitude=0.8,
            harmonic_multiplier=2.0,
            reversal_sharpness=4.3,
        ),
        Pc1CandidateTrojnacki(
            key="common_reversal_dense",
            mode="common",
            excitation_profile="wheel_speed_common_reversal",
            profile_omega=3.2,
            wheel_amplitude=4.3,
            harmonic_amplitude=0.9,
            harmonic_multiplier=2.0,
            reversal_sharpness=4.8,
        ),
        Pc1CandidateTrojnacki(
            key="common_low_multisine",
            mode="common",
            excitation_profile="wheel_speed_common_low_multisine",
            profile_omega=2.9,
            wheel_amplitude=4.1,
            harmonic_amplitude=1.0,
            harmonic_multiplier=3.0,
            reversal_sharpness=3.5,
        ),
        Pc1CandidateTrojnacki(
            key="common_biased_multisine",
            mode="common",
            excitation_profile="wheel_speed_common_biased_multisine",
            profile_omega=3.1,
            wheel_amplitude=3.8,
            harmonic_amplitude=1.1,
            harmonic_multiplier=3.0,
            reversal_sharpness=3.5,
            wheel_bias=0.6,
        ),
        Pc1CandidateTrojnacki(
            key="differential_reversal_baseline",
            mode="differential",
            excitation_profile="wheel_speed_differential_reversal",
            profile_omega=2.7,
            wheel_amplitude=5.0,
            harmonic_amplitude=0.6,
            harmonic_multiplier=2.0,
            reversal_sharpness=3.8,
        ),
        Pc1CandidateTrojnacki(
            key="differential_reversal_compromise",
            mode="differential",
            excitation_profile="wheel_speed_differential_reversal",
            profile_omega=2.9,
            wheel_amplitude=4.4,
            harmonic_amplitude=0.75,
            harmonic_multiplier=2.0,
            reversal_sharpness=4.3,
        ),
        Pc1CandidateTrojnacki(
            key="differential_reversal_fast",
            mode="differential",
            excitation_profile="wheel_speed_differential_reversal",
            profile_omega=3.0,
            wheel_amplitude=4.8,
            harmonic_amplitude=0.75,
            harmonic_multiplier=2.0,
            reversal_sharpness=4.3,
        ),
        Pc1CandidateTrojnacki(
            key="differential_reversal_dense",
            mode="differential",
            excitation_profile="wheel_speed_differential_reversal",
            profile_omega=3.2,
            wheel_amplitude=4.4,
            harmonic_amplitude=0.85,
            harmonic_multiplier=2.0,
            reversal_sharpness=4.8,
        ),
        Pc1CandidateTrojnacki(
            key="differential_low_multisine",
            mode="differential",
            excitation_profile="wheel_speed_differential_low_multisine",
            profile_omega=2.9,
            wheel_amplitude=4.0,
            harmonic_amplitude=0.95,
            harmonic_multiplier=3.0,
            reversal_sharpness=3.5,
        ),
        Pc1CandidateTrojnacki(
            key="differential_biased_multisine",
            mode="differential",
            excitation_profile="wheel_speed_differential_biased_multisine",
            profile_omega=3.1,
            wheel_amplitude=3.7,
            harmonic_amplitude=1.0,
            harmonic_multiplier=3.0,
            reversal_sharpness=3.5,
            wheel_bias=0.5,
        ),
    ]


def _write_candidate_yaml(candidate: Pc1CandidateTrojnacki, root: Path) -> Path:
    scenario_path = root / f"{candidate.key}.yaml"
    payload = {
        "name": candidate.key,
        "type": "wheel_bench",
        "duration": float(candidate.duration),
        "params": candidate.params(),
    }
    scenario_path.write_text(yaml.safe_dump(payload, sort_keys=False), encoding="utf-8")
    return scenario_path


def _evaluate_candidate(
    candidate: Pc1CandidateTrojnacki,
    scenario_path: Path,
    *,
    dt: float,
    gains_file: str,
) -> dict[str, object]:
    result = run_closed_loop_trojnacki(
        controller_name="adaptive_backstepping_trojnacki",
        scenario_file=str(scenario_path),
        dt=dt,
        gains_file=gains_file,
        duration=float(candidate.duration),
    )
    metrics = electrical_regressor_identifiability_metrics_trojnacki(result, time_from=1.0)
    summary = dict(result.summary)
    diagnostics = result.diagnostics
    parameter_hat = np.asarray(diagnostics["parameter_hat_internal"], dtype=float)
    parameter_true = np.asarray(diagnostics["parameter_true_internal"], dtype=float)
    if parameter_hat.ndim == 1:
        parameter_hat = parameter_hat[:, None]
    if parameter_true.ndim == 1:
        parameter_true = np.broadcast_to(parameter_true.reshape(1, -1), parameter_hat.shape)

    r_d_rel_error_final = float(
        abs(parameter_hat[-1, 0] - parameter_true[-1, 0]) / max(abs(parameter_true[-1, 0]), 1.0e-12)
    )
    wheel_speed_error_rms = float(summary.get("wheel_speed_error_rms", summary.get("wheel_speed_rms", np.nan)))
    voltage_peak = float(summary.get("voltage_peak", np.nan))

    record = {
        **asdict(candidate),
        **metrics,
        "wheel_speed_error_rms": wheel_speed_error_rms,
        "voltage_peak": voltage_peak,
        "r_d_hat_true_rel_error_final": r_d_rel_error_final,
        "r_d_hat_final": float(parameter_hat[-1, 0]),
        "r_d_true": float(parameter_true[-1, 0]),
    }
    return record


def _selection_rank_key(record: dict[str, object]) -> tuple[float, float, float, float]:
    r_d_rel_error = float(record["r_d_hat_true_rel_error_final"])
    corr_abs = abs(float(record["electrical_regressor_current_omega_correlation"]))
    gram_condition = float(record["electrical_regressor_gram_condition_number"])
    wheel_speed_error = float(record["wheel_speed_error_rms"])
    return (
        r_d_rel_error,
        corr_abs,
        gram_condition,
        wheel_speed_error,
    )


def _select_best_candidates(records: list[dict[str, object]]) -> dict[str, dict[str, object]]:
    selected: dict[str, dict[str, object]] = {}
    for mode in ("common", "differential"):
        mode_records = [record for record in records if str(record["mode"]) == mode]
        if not mode_records:
            continue
        max_current_norm = max(float(record["electrical_regressor_current_column_norm"]) for record in mode_records)
        feasible = [
            record
            for record in mode_records
            if float(record["electrical_regressor_current_column_norm"]) >= 0.85 * max_current_norm
            and float(record["wheel_speed_error_rms"]) <= 3.5
        ]
        if not feasible:
            feasible = mode_records
        selected[mode] = min(feasible, key=_selection_rank_key)
    return selected


def run_pc1_identifiability_sweep_trojnacki(
    *,
    out_root: str,
    dt: float = 0.005,
    gains_file: str = "",
) -> dict[str, object]:
    gains_path = gains_file or default_trojnacki_gains_file()
    out_path = Path(out_root)
    out_path.mkdir(parents=True, exist_ok=True)

    records: list[dict[str, object]] = []
    with tempfile.TemporaryDirectory(prefix="troj_pc1_candidates_") as tmp_dir:
        tmp_root = Path(tmp_dir)
        for candidate in _pc1_candidates_trojnacki():
            scenario_path = _write_candidate_yaml(candidate, tmp_root)
            records.append(
                _evaluate_candidate(
                    candidate,
                    scenario_path,
                    dt=dt,
                    gains_file=gains_path,
                )
            )

    selected = _select_best_candidates(records)
    manifest = {
        "dt": float(dt),
        "gains_file": gains_path,
        "records": records,
        "selected": selected,
    }
    (out_path / "pc1_identifiability_sweep_trojnacki.json").write_text(
        json.dumps(manifest, indent=2, sort_keys=True),
        encoding="utf-8",
    )
    return manifest


def main() -> None:
    parser = argparse.ArgumentParser(description="Sweep PC1 wheel-bench candidates for Trojnacki R_d identifiability.")
    parser.add_argument(
        "--out-root",
        default="analysis_out/identification/trojnacki/pc1_identifiability_sweep",
        help="Directory where the sweep JSON summary will be written.",
    )
    parser.add_argument("--dt", type=float, default=0.005)
    parser.add_argument("--gains-file", default="")
    args = parser.parse_args()

    manifest = run_pc1_identifiability_sweep_trojnacki(
        out_root=args.out_root,
        dt=float(args.dt),
        gains_file=str(args.gains_file),
    )
    print(json.dumps(manifest["selected"], indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
