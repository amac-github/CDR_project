# Copyright (c) 2026 Alexandru Mina Amariei Cojocaru. All rights reserved.
# No license is granted for use, copying, modification, or distribution without prior written permission.

"""State containers for the Caracciolo model family.

The package uses two closely related state descriptions:

- `CaraccioloReducedState`: reduced-order state used by the torque-reduced
  branch;
- `CaraccioloState`: extended state that adds `xi`, needed by the FL branch.


"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True)
class CaraccioloReducedState:
    """Reduced Caracciolo state.

    Canonical vector ordering:

    `[X, Y, theta, eta1, eta2]`

    where:

    - `X, Y, theta` are the planar chassis pose;
    - `eta1, eta2` are the pseudo-velocity coordinates used by the reduced
      Caracciolo formulation.
    """

    X: float = 0.0
    Y: float = 0.0
    theta: float = 0.0
    eta1: float = 0.0
    eta2: float = 0.0

    def as_vector(self) -> np.ndarray:
        """Pack the reduced state into its canonical 5-element vector."""
        return np.array([self.X, self.Y, self.theta, self.eta1, self.eta2], dtype=float)

    @classmethod
    def from_vector(cls, vector: np.ndarray) -> "CaraccioloReducedState":
        """Unpack a canonical 5-element vector into a structured state."""
        arr = np.asarray(vector, dtype=float).reshape(-1)
        if arr.shape[0] != 5:
            raise ValueError("CaraccioloReducedState expects a 5-element vector")
        return cls(
            X=float(arr[0]),
            Y=float(arr[1]),
            theta=float(arr[2]),
            eta1=float(arr[3]),
            eta2=float(arr[4]),
        )

    @property
    def pose(self) -> np.ndarray:
        """Return only the planar pose block `[X, Y, theta]`."""
        return np.array([self.X, self.Y, self.theta], dtype=float)

    @property
    def pseudovelocity(self) -> np.ndarray:
        """Return the pseudo-velocity block `[eta1, eta2]`."""
        return np.array([self.eta1, self.eta2], dtype=float)


@dataclass(frozen=True)
class CaraccioloState:
    """Extended Caracciolo state used by the FL-oriented branch.

    Canonical vector ordering:

    `[X, Y, theta, eta1, eta2, xi]`

    Compared with `CaraccioloReducedState`, this version adds `xi`, which is
    the extra state required by the dynamic extension / feedback linearization
    formulation used elsewhere in the package.
    """

    X: float = 0.0
    Y: float = 0.0
    theta: float = 0.0
    eta1: float = 0.0
    eta2: float = 0.0
    xi: float = 0.0

    def as_vector(self) -> np.ndarray:
        """Pack the extended state into its canonical 6-element vector."""
        return np.array([self.X, self.Y, self.theta, self.eta1, self.eta2, self.xi], dtype=float)

    @classmethod
    def from_vector(cls, vector: np.ndarray) -> "CaraccioloState":
        """Unpack a canonical 6-element vector into a structured state."""
        arr = np.asarray(vector, dtype=float).reshape(-1)
        if arr.shape[0] != 6:
            raise ValueError("CaraccioloState expects a 6-element vector")
        return cls(
            X=float(arr[0]),
            Y=float(arr[1]),
            theta=float(arr[2]),
            eta1=float(arr[3]),
            eta2=float(arr[4]),
            xi=float(arr[5]),
        )

    @property
    def pose(self) -> np.ndarray:
        """Return only the planar pose block `[X, Y, theta]`."""
        return np.array([self.X, self.Y, self.theta], dtype=float)

    @property
    def pseudovelocity(self) -> np.ndarray:
        """Return the pseudo-velocity block `[eta1, eta2]`."""
        return np.array([self.eta1, self.eta2], dtype=float)

    @property
    def reduced(self) -> CaraccioloReducedState:
        """Drop the dynamic-extension state and expose the reduced view.

        This is useful when code written for the reduced-order branch only
        needs pose plus pseudo-velocities and should ignore `xi`.
        """
        return CaraccioloReducedState(
            X=self.X,
            Y=self.Y,
            theta=self.theta,
            eta1=self.eta1,
            eta2=self.eta2,
        )
