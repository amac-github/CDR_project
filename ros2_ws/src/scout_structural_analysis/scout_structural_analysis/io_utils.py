# Copyright (c) 2026 Alexandru Mina Amariei Cojocaru. All rights reserved.
# No license is granted for use, copying, modification, or distribution without prior written permission.

"""Read and write structural-analysis results.

Each analysis node writes one JSON file. The Markdown report is generated
from those files and does not contain hard-coded ranks.
"""

from __future__ import annotations

from datetime import datetime, timezone
import json
from pathlib import Path
from typing import Any

import numpy as np


def _json_ready(value: Any) -> Any:
    """Convert NumPy objects to JSON-compatible values."""

    if isinstance(value, np.ndarray):
        return value.tolist()
    if isinstance(value, (np.integer, np.floating)):
        return value.item()
    if isinstance(value, dict):
        return {str(key): _json_ready(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [_json_ready(item) for item in value]
    return value


def save_analysis_result(
    result: dict[str, Any],
    output_file: str | Path,
    *,
    node_name: str,
) -> Path:
    """Save one node result to a JSON file."""

    destination = Path(output_file).expanduser().resolve()
    destination.parent.mkdir(parents=True, exist_ok=True)

    payload = dict(result)
    payload["generated_by"] = node_name
    payload["generated_at_utc"] = datetime.now(timezone.utc).isoformat()
    destination.write_text(
        json.dumps(_json_ready(payload), indent=2, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )
    return destination


def load_analysis_result(input_file: str | Path) -> dict[str, Any]:
    """Load and minimally validate a structural-analysis result."""

    source = Path(input_file).expanduser().resolve()
    if not source.is_file():
        raise FileNotFoundError(f"Risultato strutturale non trovato: {source}")

    result = json.loads(source.read_text(encoding="utf-8"))
    required = {"modello", "n_stati", "uscita", "punti", "generated_by"}
    missing = required.difference(result)
    if missing:
        raise ValueError(
            f"Il file {source} non e' un risultato valido. Campi mancanti: "
            + ", ".join(sorted(missing))
        )
    if not isinstance(result["punti"], list) or not result["punti"]:
        raise ValueError(f"Il file {source} non contiene punti operativi")
    return result
