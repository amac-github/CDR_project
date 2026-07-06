# Copyright (c) 2026 Alexandru Mina Amariei Cojocaru. All rights reserved.
# No license is granted for use, copying, modification, or distribution without prior written permission.

"""Compatibility for package-level reachability/accessibility helpers.

This module exposes generic reachability-oriented names for callers that want
to import from a package-level location instead of binding directly to a
model-specific implementation module.

At the moment the generic exports are forwarded to the Caracciolo
accessibility/reachability implementation, while the explicit Caracciolo names
are re-exported alongside them.
"""

# Re-export the currently selected package-level reachability implementation.
# The underlying logic lives in the Caracciolo-specific accessibility module.
from scout_structural_analysis.accessibility_caracciolo import (
    caracciolo_operating_point_accessibility_report,
    linearized_reachability_caracciolo,
    local_accessibility_distribution_caracciolo,
)

# Backward-compatible generic aliases used by callers that prefer model-agnostic
# import names.
linearized_reachability = linearized_reachability_caracciolo
local_accessibility_distribution = local_accessibility_distribution_caracciolo

# Keep the public surface explicit: both the generic aliases and the explicit
# Caracciolo-targeted names are intentionally available from this.
__all__ = [
    "caracciolo_operating_point_accessibility_report",
    "linearized_reachability",
    "linearized_reachability_caracciolo",
    "local_accessibility_distribution",
    "local_accessibility_distribution_caracciolo",
]
