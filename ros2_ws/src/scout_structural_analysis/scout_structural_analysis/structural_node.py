# Copyright (c) 2026 Alexandru Mina Amariei Cojocaru. All rights reserved.
# No license is granted for use, copying, modification, or distribution without prior written permission.

from __future__ import annotations

"""ROS 2 entry point for launching structural-analysis reports.

This node is intentionally thin: it does not implement accessibility,
observability or identifiability algorithms itself. Instead, it:

1. reads ROS parameters describing *which* structural analysis to run;
2. normalizes a few legacy aliases and package-wide defaults;
3. dispatches to the corresponding report builder;
4. optionally writes the resulting report to JSON on disk.

In practice, this file is the glue between the ROS command-line / launch layer
and the pure-Python analysis modules in ``scout_structural_analysis``.
"""

import json
from pathlib import Path

import numpy as np
import rclpy
from rclpy.node import Node

# Caracciolo accessibility / reachability-oriented reports.
from scout_structural_analysis.accessibility_caracciolo import (
    caracciolo_accessibility_depth_sweep_report,
    caracciolo_operating_point_accessibility_report,
)
# Trojnacki accessibility / reachability-oriented reports.
from scout_structural_analysis.accessibility_trojnacki import (
    trojnacki_accessibility_depth_sweep_report,
    trojnacki_operating_point_accessibility_report,
)
# Trojnacki augmented-state structural identifiability.
from scout_structural_analysis.augmented_identifiability_trojnacki import (
    trojnacki_augmented_identifiability_report,
)
# Caracciolo local and windowed identifiability studies for parameter class PC1.
from scout_structural_analysis.caracciolo_identifiability import (
    pc1_estimator_validation_report,
    pc1_excitation_report,
    pc1_local_precheck_report,
)
# Caracciolo local and windowed identifiability studies for parameter class PC2.
from scout_structural_analysis.caracciolo_pc2_identifiability import (
    pc2_estimator_validation_report,
    pc2_excitation_report,
    pc2_local_precheck_report,
)
# Shared numerical tolerance/configuration containers.
from scout_structural_analysis.numerical_tools import FiniteDifferenceConfig, RankToleranceConfig
# Caracciolo observability and observability-Gramian analyses.
from scout_structural_analysis.observability_caracciolo import caracciolo_operating_point_observability_report
from scout_structural_analysis.observability_gramian_caracciolo import (
    caracciolo_operating_point_observability_gramian_report,
)
# Caracciolo controllability-oriented summary.
from scout_structural_analysis.controllability_caracciolo import (
    caracciolo_operating_point_controllability_report,
)
# Trojnacki observability and local precheck identifiability analyses.
from scout_structural_analysis.observability_trojnacki import (
    trojnacki_operating_point_observability_report,
)
from scout_structural_analysis.trojnacki_wheel_drive_identifiability import (
    trojnacki_wheel_drive_local_precheck_report,
)


SUPPORTED_MODEL_NAMES = {"caracciolo", "trojnacki"}


def _to_jsonable(value):
    """Recursively convert NumPy-heavy report objects into JSON-safe values."""
    if isinstance(value, dict):
        return {str(key): _to_jsonable(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [_to_jsonable(item) for item in value]
    if isinstance(value, np.ndarray):
        return value.tolist()
    if isinstance(value, (np.floating,)):
        return float(value)
    if isinstance(value, (np.integer,)):
        return int(value)
    if isinstance(value, (np.bool_,)):
        return bool(value)
    return value


class StructuralNode(Node):
    """Small one-shot ROS 2 node that computes one structural-analysis report."""

    def __init__(self) -> None:
        super().__init__("scout_structural_node")
        # Generic report output and routing parameters.
        self.declare_parameter("out_file", "")
        self.declare_parameter("model_name", "caracciolo")
        self.declare_parameter("analysis_kind", "accessibility")
        # Depth means either Lie-word order or Lie-derivative depth depending on
        # the selected analysis family.
        self.declare_parameter("max_depth", 2)
        self.declare_parameter("include_input_brackets", True)
        # Optional filters / hypotheses shared across several reports.
        self.declare_parameter("operating_points", "")
        self.declare_parameter("output_set", "Y2")
        self.declare_parameter("parameter_group", "PC1")
        self.declare_parameter("scenario_set", "")
        self.declare_parameter("window_kind", "both")
        self.declare_parameter("window_duration", 2.0)
        self.declare_parameter("dt", 0.05)
        self.declare_parameter("sim_duration", 0.0)
        # Finite-difference and numerical-rank tolerances passed through to the
        # lower-level structural-analysis helpers.
        self.declare_parameter("fd_abs_eps", 1.0e-6)
        self.declare_parameter("fd_rel_eps", 1.0e-5)
        self.declare_parameter("rank_abs_tol", 1.0e-9)
        self.declare_parameter("rank_rel_tol", 1.0e-8)
        self._done = False
        # A timer is used instead of doing heavy work directly in __init__ so the
        # node starts cleanly inside the ROS 2 executor.
        self.create_timer(0.5, self._compute)

    def _compute(self) -> None:
        """Read parameters, dispatch one analysis, and optionally persist it."""
        if self._done:
            return

        model_name = str(self.get_parameter("model_name").value).strip().lower()
        if model_name not in SUPPORTED_MODEL_NAMES:
            raise ValueError(f"Unsupported model_name: {model_name}")

        analysis_kind_raw = str(self.get_parameter("analysis_kind").value).strip().lower()
        analysis_kind = analysis_kind_raw
        # Preserve backward compatibility with earlier launch/config names while
        # steering users toward one canonical vocabulary in the logs.
        if analysis_kind == "identifiability":
            self.get_logger().warning(
                "analysis_kind='identifiability' is deprecated; using the canonical 'identifiability_local_precheck'."
            )
            analysis_kind = "identifiability_local_precheck"
        elif analysis_kind in {"identifiability_structural_augmented", "augmented_identifiability"}:
            self.get_logger().warning(
                f"analysis_kind='{analysis_kind_raw}' is deprecated; using the canonical 'identifiability_augmented'."
            )
            analysis_kind = "identifiability_augmented"

        max_depth = int(self.get_parameter("max_depth").value)
        # The same integer parameter feeds different mathematical notions of
        # depth depending on the analysis family, so the report metadata records
        # how it should be interpreted.
        if analysis_kind.startswith("accessibility"):
            max_depth_semantics = "lie_word_order"
        elif analysis_kind in {"observability", "observability_gramian"}:
            max_depth_semantics = "lie_derivative_depth"
        else:
            max_depth_semantics = "analysis_specific"

        include_input_brackets = bool(self.get_parameter("include_input_brackets").value)
        operating_points_raw = str(self.get_parameter("operating_points").value).strip()
        operating_points = tuple(point.strip() for point in operating_points_raw.split(",") if point.strip())
        output_set = str(self.get_parameter("output_set").value).strip().upper()
        parameter_group = str(self.get_parameter("parameter_group").value).strip().upper()
        if (
            model_name == "caracciolo"
            and analysis_kind.startswith("identifiability")
            and output_set == "Y2"
        ):
            # Caracciolo identifiability helpers are parameterized around their
            # dedicated reduced-output labels; remap the package-wide default so
            # users can launch the node without memorizing that special case.
            self.get_logger().warning(
                f"Caracciolo {parameter_group} is frozen on output_set='R1'; remapping the global default Y2 to R1."
            )
            output_set = "R1"
        scenario_set_raw = str(self.get_parameter("scenario_set").value).strip()
        scenario_set = tuple(item.strip() for item in scenario_set_raw.split(",") if item.strip())
        window_kind = str(self.get_parameter("window_kind").value).strip().lower()
        window_duration = float(self.get_parameter("window_duration").value)
        dt = float(self.get_parameter("dt").value)
        sim_duration_value = float(self.get_parameter("sim_duration").value)
        sim_duration = None if sim_duration_value <= 0.0 else sim_duration_value
        step_cfg = FiniteDifferenceConfig(
            abs_eps=float(self.get_parameter("fd_abs_eps").value),
            rel_eps=float(self.get_parameter("fd_rel_eps").value),
        )
        rank_cfg = RankToleranceConfig(
            abs_tol=float(self.get_parameter("rank_abs_tol").value),
            rel_tol=float(self.get_parameter("rank_rel_tol").value),
        )

        if model_name == "trojnacki":
            # Trojnacki dispatch: reduced wheel-drive accessibility,
            # observability, and local/augmented identifiability studies.
            if analysis_kind == "accessibility":
                report = trojnacki_operating_point_accessibility_report(
                    max_depth=max_depth,
                    include_input_brackets=include_input_brackets,
                    step_cfg=step_cfg,
                    rank_cfg=rank_cfg,
                )
            elif analysis_kind == "accessibility_depth_sweep":
                depths = tuple(range(1, max_depth + 1))
                report = trojnacki_accessibility_depth_sweep_report(
                    depths=depths,
                    include_input_brackets=include_input_brackets,
                    step_cfg=step_cfg,
                    rank_cfg=rank_cfg,
                )
            elif analysis_kind == "observability":
                if output_set == "Y2":
                    self.get_logger().warning(
                        "Trojnacki wheel-drive observability uses output sets {I, W, Z}; remapping the global default Y2 to Z."
                    )
                    output_set = "Z"
                report = trojnacki_operating_point_observability_report(
                    output_sets=(output_set,),
                    max_depth=max_depth,
                    include_input_lie=include_input_brackets,
                    step_cfg=step_cfg,
                    rank_cfg=rank_cfg,
                )
            elif analysis_kind == "identifiability_augmented":
                if output_set == "Y2":
                    self.get_logger().warning(
                        "Trojnacki augmented identifiability uses output sets {I, W, Z}; remapping the global default Y2 to Z."
                    )
                    output_set = "Z"
                report = trojnacki_augmented_identifiability_report(
                    output_sets=(output_set,),
                    max_depth=max_depth,
                    include_input_lie=include_input_brackets,
                    step_cfg=step_cfg,
                    rank_cfg=rank_cfg,
                )
            elif analysis_kind == "identifiability_local_precheck":
                report = trojnacki_wheel_drive_local_precheck_report(rank_cfg=rank_cfg)
            else:
                raise ValueError(
                    "Trojnacki structural analysis currently supports accessibility, accessibility_depth_sweep, observability, identifiability_local_precheck, and identifiability_augmented."
                )
        # Caracciolo dispatch: accessibility/observability/controllability plus
        # the PC1/PC2 identifiability families.
        elif analysis_kind == "accessibility":
            report = caracciolo_operating_point_accessibility_report(
                max_depth=max_depth,
                include_input_brackets=include_input_brackets,
                step_cfg=step_cfg,
                rank_cfg=rank_cfg,
            )
        elif analysis_kind == "accessibility_depth_sweep":
            depths = tuple(range(1, max_depth + 1))
            report = caracciolo_accessibility_depth_sweep_report(
                depths=depths,
                include_input_brackets=include_input_brackets,
                step_cfg=step_cfg,
                rank_cfg=rank_cfg,
            )
        elif analysis_kind == "observability":
            report = caracciolo_operating_point_observability_report(
                output_sets=(output_set,),
                max_depth=max_depth,
                include_input_lie=include_input_brackets,
                step_cfg=step_cfg,
                rank_cfg=rank_cfg,
            )
        elif analysis_kind == "observability_gramian":
            report = caracciolo_operating_point_observability_gramian_report(
                output_sets=(output_set,),
                horizon=window_duration,
                dt=dt,
                step_cfg=step_cfg,
                rank_cfg=rank_cfg,
            )
        elif analysis_kind == "controllability":
            report = caracciolo_operating_point_controllability_report(
                max_depth=max_depth,
                include_input_brackets=include_input_brackets,
                step_cfg=step_cfg,
                rank_cfg=rank_cfg,
            )
        elif analysis_kind == "identifiability_local_precheck":
            if parameter_group == "PC1":
                report = pc1_local_precheck_report(
                    output_set=output_set,
                    max_depth=max_depth,
                    step_cfg=step_cfg,
                    rank_cfg=rank_cfg,
                )
            else:
                report = pc2_local_precheck_report(
                    group=parameter_group,
                    output_set=output_set,
                    max_depth=max_depth,
                    step_cfg=step_cfg,
                    rank_cfg=rank_cfg,
                )
        elif analysis_kind == "identifiability_excitation":
            if parameter_group == "PC1":
                report = pc1_excitation_report(
                    scenario_set=scenario_set or None,
                    output_set=output_set,
                    dt=dt,
                    sim_duration=sim_duration,
                    window_kind=window_kind,
                    window_duration=window_duration,
                    max_depth=max_depth,
                    step_cfg=step_cfg,
                    rank_cfg=rank_cfg,
                )
            else:
                report = pc2_excitation_report(
                    group=parameter_group,
                    scenario_set=scenario_set or None,
                    output_set=output_set,
                    dt=dt,
                    sim_duration=sim_duration,
                    window_kind=window_kind,
                    window_duration=window_duration,
                    max_depth=max_depth,
                    step_cfg=step_cfg,
                    rank_cfg=rank_cfg,
                )
        elif analysis_kind == "identifiability_estimator_validation":
            if parameter_group == "PC1":
                report = pc1_estimator_validation_report(
                    scenario_set=scenario_set or None,
                    output_set=output_set,
                    dt=dt,
                    sim_duration=sim_duration,
                    window_duration=window_duration,
                    rank_cfg=rank_cfg,
                )
            else:
                report = pc2_estimator_validation_report(
                    group=parameter_group,
                    scenario_set=scenario_set or None,
                    output_set=output_set,
                    dt=dt,
                    sim_duration=sim_duration,
                    window_duration=window_duration,
                    rank_cfg=rank_cfg,
                )
        else:
            raise ValueError(f"Unsupported analysis_kind: {analysis_kind_raw}")

        # Log the fully normalized request so downstream reports can always be
        # traced back to the exact canonical analysis settings that produced them.
        self.get_logger().info(
            json.dumps(
                {
                    "model_name": model_name,
                    "analysis_raw": f"{model_name}_{analysis_kind_raw}",
                    "analysis_canonical": f"{model_name}_{analysis_kind}",
                    "max_depth": max_depth,
                    "include_input_brackets": include_input_brackets,
                    "operating_points": list(operating_points),
                    "output_set": output_set,
                    "parameter_group": parameter_group,
                    "scenario_set": list(scenario_set),
                    "window_kind": window_kind,
                    "window_duration": window_duration,
                    "dt": dt,
                    "sim_duration": sim_duration,
                    "fd_abs_eps": step_cfg.abs_eps,
                    "fd_rel_eps": step_cfg.rel_eps,
                    "rank_abs_tol": rank_cfg.abs_tol,
                    "rank_rel_tol": rank_cfg.rel_tol,
                    "max_depth_semantics": max_depth_semantics,
                }
            )
        )
        out_file = str(self.get_parameter("out_file").value)
        if out_file:
            out_path = Path(out_file)
            out_path.parent.mkdir(parents=True, exist_ok=True)
            # Persist the analysis in plain JSON so it can be consumed by batch
            # scripts, plotting helpers, or manual inspection.
            out_path.write_text(json.dumps(_to_jsonable(report), indent=2), encoding="utf-8")
        self._done = True


def main(args=None) -> None:
    """Run the node once, then shut ROS down immediately afterwards."""
    rclpy.init(args=args)
    node = StructuralNode()
    try:
        # A single spin cycle is enough because the timer triggers the one-shot
        # computation and then the node marks itself as done.
        rclpy.spin_once(node, timeout_sec=1.0)
    finally:
        node.destroy_node()
        rclpy.shutdown()
