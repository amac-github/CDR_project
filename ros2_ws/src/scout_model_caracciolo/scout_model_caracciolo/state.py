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
# Rappresenta lo stato ridotto del modello Caracciolo con posa [X, Y, theta] e pseudovelocità [eta1, eta2]. Fornisce
# una struttura leggibile ma compatibile con il vettore numerico usato da equazioni e simulatore.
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

    # Converte l'oggetto di stato nel vettore NumPy con l'ordinamento esatto previsto dal modello, così può essere
    # passato direttamente a integratore, funzioni dinamiche e controllori.
    def as_vector(self) -> np.ndarray:
        """Pack the reduced state into its canonical 5-element vector."""
        return np.array([self.X, self.Y, self.theta, self.eta1, self.eta2], dtype=float)

    @classmethod
    # Ricostruisce l'oggetto di stato a partire da un vettore NumPy, associando ogni componente alla variabile fisica
    # corretta e rendendo più leggibile il resto del codice.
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
    # Restituisce le tre componenti di posa [X, Y, theta] senza esporre il resto dello stato, utile per tracking,
    # logging e geometria.
    def pose(self) -> np.ndarray:
        """Return only the planar pose block `[X, Y, theta]`."""
        return np.array([self.X, self.Y, self.theta], dtype=float)

    @property
    # Restituisce il vettore [eta1, eta2] delle pseudovelocità su cui è formulata la dinamica ridotta Caracciolo.
    def pseudovelocity(self) -> np.ndarray:
        """Return the pseudo-velocity block `[eta1, eta2]`."""
        return np.array([self.eta1, self.eta2], dtype=float)


@dataclass(frozen=True)
# Rappresenta lo stato completo usato dal modello dinamicamente esteso: contiene lo stato ridotto e la variabile
# aggiuntiva necessaria al feedback linearization, mantenendo comunque accesso diretto a posa e pseudovelocità.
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

    # Converte l'oggetto di stato nel vettore NumPy con l'ordinamento esatto previsto dal modello, così può essere
    # passato direttamente a integratore, funzioni dinamiche e controllori.
    def as_vector(self) -> np.ndarray:
        """Pack the extended state into its canonical 6-element vector."""
        return np.array([self.X, self.Y, self.theta, self.eta1, self.eta2, self.xi], dtype=float)

    @classmethod
    # Ricostruisce l'oggetto di stato a partire da un vettore NumPy, associando ogni componente alla variabile fisica
    # corretta e rendendo più leggibile il resto del codice.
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
    # Restituisce le tre componenti di posa [X, Y, theta] senza esporre il resto dello stato, utile per tracking,
    # logging e geometria.
    def pose(self) -> np.ndarray:
        """Return only the planar pose block `[X, Y, theta]`."""
        return np.array([self.X, self.Y, self.theta], dtype=float)

    @property
    # Restituisce il vettore [eta1, eta2] delle pseudovelocità su cui è formulata la dinamica ridotta Caracciolo.
    def pseudovelocity(self) -> np.ndarray:
        """Return the pseudo-velocity block `[eta1, eta2]`."""
        return np.array([self.eta1, self.eta2], dtype=float)

    @property
    # Estrae dallo stato esteso un `CaraccioloReducedState`, così le funzioni scritte per il modello ridotto possono
    # essere riutilizzate anche nel ramo di feedback linearization.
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
