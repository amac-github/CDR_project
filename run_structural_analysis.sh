#!/usr/bin/env bash
# Copyright (c) 2026 Alexandru Mina Amariei Cojocaru. All rights reserved.
# No license is granted for use, copying, modification, or distribution without prior written permission.

set -euo pipefail

ROOT="$(cd "$(dirname "$0")" && pwd)"
OUT_DIR="$ROOT/results/structural"
REPORT="$ROOT/results/analisi_strutturale.md"

rm -rf "$OUT_DIR"
mkdir -p "$OUT_DIR"
rm -f "$REPORT"

ros2 run scout_structural_analysis analisi_uniciclo \
  --output-file "$OUT_DIR/uniciclo.json"

ros2 run scout_structural_analysis analisi_caracciolo \
  --output-file "$OUT_DIR/caracciolo.json"

ros2 run scout_structural_analysis analisi_trojnacki \
  --output-file "$OUT_DIR/trojnacki.json"

ros2 run scout_structural_analysis genera_report_strutturale \
  --uniciclo "$OUT_DIR/uniciclo.json" \
  --caracciolo "$OUT_DIR/caracciolo.json" \
  --trojnacki "$OUT_DIR/trojnacki.json" \
  --output-file "$REPORT"

echo
echo "Risultati numerici: $OUT_DIR"
echo "Report riassuntivo: $REPORT"
