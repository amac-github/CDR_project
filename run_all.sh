#!/usr/bin/env bash
# Copyright (c) 2026 Alexandru Mina Amariei Cojocaru. All rights reserved.
# No license is granted for use, copying, modification, or distribution without prior written permission.

set -euo pipefail

ROOT="$(cd "$(dirname "$0")" && pwd)"
RESULTS="$ROOT/results"
FIGS="$RESULTS/figs"

rm -rf "$RESULTS"
mkdir -p "$FIGS"

bash "$ROOT/run_uniciclo.sh" "$FIGS"
bash "$ROOT/run_caracciolo.sh" "$FIGS"
bash "$ROOT/run_trojnacki.sh" "$FIGS"
bash "$ROOT/run_structural_analysis.sh"
bash "$ROOT/final_comparison.sh" "$FIGS"

echo
echo "Figure generate in: $FIGS"
echo "Analisi strutturale: $RESULTS/analisi_strutturale.md"
