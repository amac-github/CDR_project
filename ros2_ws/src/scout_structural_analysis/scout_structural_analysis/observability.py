# Copyright (c) 2026 Alexandru Mina Amariei Cojocaru. All rights reserved.
# No license is granted for use, copying, modification, or distribution without prior written permission.

"""Compatibility for package-level observability helpers.

Historically, higher-level code may import generic names such as
`linearized_observability` or `local_observability_codistribution` from this
module instead of importing directly from a model-specific file.

At the moment this facade forwards those generic names to the Caracciolo
implementations, while still re-exporting the explicit Caracciolo symbols.
"""

# Re-export the currently selected package-level observability implementation.
# The actual logic lives in the Caracciolo-specific module.
from scout_structural_analysis.observability_caracciolo import (
    caracciolo_operating_point_observability_report,
    linearized_observability_caracciolo,
    local_observability_codistribution_caracciolo,
)

# Backward-compatible generic aliases used by callers that do not want to bind
# themselves to a model-specific module name.
linearized_observability = linearized_observability_caracciolo
local_observability_codistribution = local_observability_codistribution_caracciolo

# Keep the public surface explicit: both the generic aliases and the explicit
# Caracciolo-targeted names are intended to be imported from here.
__all__ = [
    "caracciolo_operating_point_observability_report",
    "linearized_observability",
    "linearized_observability_caracciolo",
    "local_observability_codistribution",
    "local_observability_codistribution_caracciolo",
]
