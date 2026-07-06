#!/usr/bin/env bash
set -euo pipefail

# ============================================================================
# Master launcher for the full Scout project experiment pipeline
# ============================================================================
#
# This script orchestrates the major reproducible pipelines of the repository in
# a single logical order and keeps all generated artifacts under:
#
#   ros2_ws/analysis_out/
#
# Stages:
#
# 1. Caracciolo full pipeline
# 2. Trojnacki model diagnostics
#    - open-loop scenario study
#    - plant well-posedness diagnostics
# 3. Trojnacki structural-analysis pipeline
# 4. Trojnacki controller / identification / robustness pipeline
#
# Each stage can be disabled with environment flags:
#
#   RUN_CARACCIOLO=0
#   RUN_TROJNACKI_MODEL_DIAGNOSTICS=0
#   RUN_TROJNACKI_STRUCTURAL=0
#   RUN_TROJNACKI_CONTROLLERS=0
#
# Example:
#
#   RUN_CARACCIOLO=0 ./run_all_experiments.sh

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
WS="$ROOT/ros2_ws"
ANALYSIS_ROOT="$WS/analysis_out"
TROJ_MODEL_DIAG_ROOT="$ANALYSIS_ROOT/model_diagnostics/trojnacki"

TROJ_OPEN_LOOP_OUT="$TROJ_MODEL_DIAG_ROOT/open_loop"
TROJ_WELL_POSEDNESS_OUT="$TROJ_MODEL_DIAG_ROOT/plant_well_posedness"

RUN_CARACCIOLO="${RUN_CARACCIOLO:-1}"
RUN_TROJNACKI_MODEL_DIAGNOSTICS="${RUN_TROJNACKI_MODEL_DIAGNOSTICS:-1}"
RUN_TROJNACKI_STRUCTURAL="${RUN_TROJNACKI_STRUCTURAL:-1}"
RUN_TROJNACKI_CONTROLLERS="${RUN_TROJNACKI_CONTROLLERS:-1}"

banner() {
  echo
  echo "################################################################"
  echo "$1"
  echo "################################################################"
}

if [[ "$RUN_CARACCIOLO" == "1" ]]; then
  banner "Stage 1/4 - Caracciolo full pipeline"
  bash "$ROOT/caracciolo.sh"
fi

if [[ "$RUN_TROJNACKI_MODEL_DIAGNOSTICS" == "1" ]]; then
  banner "Stage 2/4 - Trojnacki model diagnostics"

  # These two scripts live in scout_model_trojnacki/scripts rather than in ROS
  # console entry points, but they are still part of the complete Trojnacki
  # analysis story.
  #
  # Keep them under a dedicated model_diagnostics/ subtree so the final
  # professor-facing artifact tree is organized by analysis family instead of
  # mixing these outputs at the top level of analysis_out/.
  mkdir -p "$TROJ_OPEN_LOOP_OUT" "$TROJ_WELL_POSEDNESS_OUT"

  python3 "$WS/src/scout_model_trojnacki/scripts/trojnacki_open_loop.py" \
    --out-dir "$TROJ_OPEN_LOOP_OUT"

  python3 "$WS/src/scout_model_trojnacki/scripts/trojnacki_plant_well_posedness.py" \
    --out-dir "$TROJ_WELL_POSEDNESS_OUT"
fi

if [[ "$RUN_TROJNACKI_STRUCTURAL" == "1" ]]; then
  banner "Stage 3/4 - Trojnacki structural pipeline"
  bash "$ROOT/trojnacki_structural.sh"
fi

if [[ "$RUN_TROJNACKI_CONTROLLERS" == "1" ]]; then
  banner "Stage 4/4 - Trojnacki controller / identification pipeline"
  bash "$ROOT/trojnacki_controllori.sh"
fi

banner "Master pipeline completed"
echo "Main output root:               $ANALYSIS_ROOT"
echo "Trojnacki model diagnostics:    $TROJ_MODEL_DIAG_ROOT"
