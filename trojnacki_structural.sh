#!/usr/bin/env bash
set -euo pipefail

# ============================================================================
# Trojnacki structural-analysis pipeline launcher
# ============================================================================
#
# This script regenerates the structural-analysis artifacts of the Trojnacki
# branch:
#
# 1. local identifiability precheck;
# 2. nonlinear accessibility and depth sweep;
# 3. observability for outputs I, W, Z;
# 4. augmented identifiability/observability views;
# 5. summary figures from the structural plot report.
#
# All artifacts are written below:
#
#   ros2_ws/analysis_out/structural/trojnacki

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
WS="$ROOT/ros2_ws"

OUT_ROOT="${OUT_ROOT:-$WS/analysis_out/structural/trojnacki}"
FIG_OUT="${FIG_OUT:-$OUT_ROOT/figures}"

banner() {
  echo
  echo "================================================================"
  echo "$1"
  echo "================================================================"
}

require_file() {
  local path="$1"
  if [[ ! -f "$path" ]]; then
    echo "Missing required file: $path" >&2
    exit 1
  fi
}

mkdir -p "$OUT_ROOT" "$FIG_OUT"

require_file /opt/ros/humble/setup.bash
require_file "$WS/install/setup.bash"

export ROS_LOG_DIR=/tmp/ros_logs_trojnacki_structural
mkdir -p "$ROS_LOG_DIR"

set +u
source /opt/ros/humble/setup.bash
source "$WS/install/setup.bash"
set -u

banner "Trojnacki structural reports"
echo "Output root: $OUT_ROOT"

# Reduced wheel-drive identifiability precheck.
ros2 run scout_structural_analysis structural_node --ros-args \
  -p model_name:=trojnacki \
  -p analysis_kind:=identifiability_local_precheck \
  -p out_file:="$OUT_ROOT/trojnacki_identifiability_local_precheck.json"

# Accessibility at a fixed depth and as a depth sweep.
ros2 run scout_structural_analysis structural_node --ros-args \
  -p model_name:=trojnacki \
  -p analysis_kind:=accessibility \
  -p max_depth:=1 \
  -p out_file:="$OUT_ROOT/trojnacki_accessibility.json"

ros2 run scout_structural_analysis structural_node --ros-args \
  -p model_name:=trojnacki \
  -p analysis_kind:=accessibility_depth_sweep \
  -p max_depth:=4 \
  -p out_file:="$OUT_ROOT/trojnacki_accessibility_depth_sweep.json"

# Observability for the three canonical output sets.
for OUTPUT_SET in I W Z; do
  ros2 run scout_structural_analysis structural_node --ros-args \
    -p model_name:=trojnacki \
    -p analysis_kind:=observability \
    -p output_set:="$OUTPUT_SET" \
    -p max_depth:=1 \
    -p out_file:="$OUT_ROOT/trojnacki_observability_${OUTPUT_SET}.json"
done

# Augmented identifiability through the state-augmentation view.
for OUTPUT_SET in I W Z; do
  ros2 run scout_structural_analysis structural_node --ros-args \
    -p model_name:=trojnacki \
    -p analysis_kind:=identifiability_augmented \
    -p output_set:="$OUTPUT_SET" \
    -p max_depth:=2 \
    -p out_file:="$OUT_ROOT/trojnacki_identifiability_augmented_${OUTPUT_SET}.json"
done

banner "Trojnacki structural figures"

ros2 run scout_structural_analysis trojnacki_structural_plot_report \
  --identifiability "$OUT_ROOT/trojnacki_identifiability_local_precheck.json" \
  --accessibility "$OUT_ROOT/trojnacki_accessibility.json" \
  --accessibility-depth-sweep "$OUT_ROOT/trojnacki_accessibility_depth_sweep.json" \
  --observability-i "$OUT_ROOT/trojnacki_observability_I.json" \
  --observability-w "$OUT_ROOT/trojnacki_observability_W.json" \
  --observability-z "$OUT_ROOT/trojnacki_observability_Z.json" \
  --identifiability-augmented-i "$OUT_ROOT/trojnacki_identifiability_augmented_I.json" \
  --identifiability-augmented-w "$OUT_ROOT/trojnacki_identifiability_augmented_W.json" \
  --identifiability-augmented-z "$OUT_ROOT/trojnacki_identifiability_augmented_Z.json" \
  --out-root "$FIG_OUT" \
  --prefix trojnacki_structural

banner "Trojnacki structural pipeline completed"
echo "Generated root: $OUT_ROOT"
echo "Figures root:   $FIG_OUT"
