#!/usr/bin/env bash
# Copyright (c) 2026 Alexandru Mina Amariei Cojocaru. All rights reserved.
# No license is granted for use, copying, modification, or distribution without prior written permission.

set -euo pipefail

ROOT="$(cd "$(dirname "$0")" && pwd)"
OUT_DIR="${1:-$ROOT/results/figs}"

mkdir -p "$OUT_DIR"
ros2 run scout_experiments genera_risultati_caracciolo --output-dir "$OUT_DIR"
