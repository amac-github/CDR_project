#!/usr/bin/env bash
# Copyright (c) 2026 Alexandru Mina Amariei Cojocaru. All rights reserved.
# No license is granted for use, copying, modification, or distribution without prior written permission.

set -euo pipefail

ROOT="$(cd "$(dirname "$0")" && pwd)"
OUT_DIR="$ROOT/results/figs"

rm -rf "$ROOT/results"
mkdir -p "$OUT_DIR"

bash "$ROOT/run_uniciclo.sh" "$OUT_DIR"
bash "$ROOT/run_caracciolo.sh" "$OUT_DIR"
bash "$ROOT/run_trojnacki.sh" "$OUT_DIR"
bash "$ROOT/run_structural_analysis.sh"

echo
echo "Figure generate in: $OUT_DIR"
echo "Analisi strutturale: $ROOT/results/analisi_strutturale.md"
