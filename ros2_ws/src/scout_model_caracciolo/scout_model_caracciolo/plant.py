# Copyright (c) 2026 Alexandru Mina Amariei Cojocaru. All rights reserved.
# No license is granted for use, copying, modification, or distribution without prior written permission.

"""Extended Caracciolo plant used by the feedback-linearization branch.

This module is where the six-state Caracciolo model is actually propagated in
time. It combines two layers:

- the ideal dynamic-extension structure used by the FL derivation;
- the reduced planar dynamics used to recover the *actual* acceleration when
  plant parameters or terrain conditions differ from the controller-side
  nominal assumptions.
"""

from __future__ import annotations

import numpy as np

from scout_model_caracciolo.config import CaraccioloConfig, load_config
from scout_model_caracciolo.reduction import (
    TerrainDisturbance,
    reduced_dynamics,
    static_feedback_torques_explicit,
    terrain_disturbance_from_state,
)
from scout_model_caracciolo.state import CaraccioloState


# Incapsula il plant dinamico ridotto Caracciolo. Usa la configurazione fisica e del terreno per calcolare
# accelerazioni, derivata dello stato e integrazione numerica del sistema soggetto alle coppie equivalenti applicate.
class CaraccioloPlant:
    """Caracciolo plant with dynamic extension.

    In the nominal case this coincides with the ideal dynamic-extension plant
    used by the original feedback-linearization derivation:

        eta1_dot = xi,   eta2_dot = v2,   xi_dot = v1 .

    When `plant_config` or terrain parameters differ from the controller-side
    `config`, the plant propagates the *actual* reduced acceleration obtained by
    applying the nominal static-feedback torques to the perturbed reduced model.
    This lets the feedback-linearization branch participate in PC1/PC2 mismatch
    studies without changing the controller interface.
    """

    # Memorizza la configurazione del plant e i parametri di disturbo del terreno usati dalla dinamica, mantenendo
    # separato il modello effettivamente simulato dai parametri eventualmente assunti dal controllore.
    def __init__(
        self,
        config: CaraccioloConfig | None = None,
        *,
        plant_config: CaraccioloConfig | None = None,
        terrain_mu: float = 0.0,
        terrain_f_r: float = 0.0,
    ) -> None:
        """Create the extended plant with optional plant/controller mismatch.

        `config` represents the nominal controller-side model.
        `plant_config` represents the actual plant model used for propagation.
        `terrain_mu` and `terrain_f_r` inject optional reduced disturbance
        effects into the propagated dynamics.
        """
        self.config = load_config() if config is None else config
        self.plant_config = self.config if plant_config is None else plant_config
        self.terrain_mu = float(terrain_mu)
        self.terrain_f_r = float(terrain_f_r)
        if self.terrain_mu < 0.0:
            raise ValueError("terrain_mu must be nonnegative for CaraccioloPlant")
        if self.terrain_f_r < 0.0:
            raise ValueError("terrain_f_r must be nonnegative for CaraccioloPlant")
        self.config.validate()
        self.plant_config.validate()

    # Restituisce lo stato ridotto iniziale nullo nel formato [X, Y, theta, eta1, eta2], usato quando non viene
    # fornita una condizione iniziale costruita dallo scenario.
    def default_state(self) -> CaraccioloState:
        """Return a numerically safe default initial state.

        The state starts with a strictly positive `eta1` so the FL branch does
        not initialize exactly on the `eta1 = 0` singularity.
        """
        return CaraccioloState(eta1=max(self.config.fl.eta1_min, 0.1))

    # Calcola il vettore di disturbo equivalente dovuto al terreno per lo stato corrente, usando coefficienti di
    # attrito e resistenza al rotolamento. Questo contributo viene sommato ai termini dinamici del modello ridotto.
    def terrain_disturbance(self, state: CaraccioloState | np.ndarray) -> TerrainDisturbance:
        """Return the reduced disturbance acting on the current state.

        When both terrain coefficients are zero, the plant behaves as the
        nominal no-disturbance Caracciolo model.
        """
        if self.terrain_mu <= 0.0 and self.terrain_f_r <= 0.0:
            return TerrainDisturbance()
        return terrain_disturbance_from_state(
            state,
            mu=self.terrain_mu,
            f_r=self.terrain_f_r,
            config=self.plant_config,
        )

    # Calcola eta_dot risolvendo l'equazione dinamica ridotta M_c eta_dot = B_c tau - h_c - d_terrain. È il passaggio
    # che trasforma le due coppie equivalenti applicate nelle accelerazioni delle pseudovelocità.
    def reduced_acceleration(self, state: CaraccioloState | np.ndarray, control: np.ndarray) -> np.ndarray:
        """Compute the actual reduced acceleration `[eta1_dot, eta2_dot]`.

        The pipeline is intentionally two-stage:

        1. interpret the FL control as the nominal reduced command
           `u = [xi, v2]`;
        2. convert that nominal command into wheel torques using the controller
           model;
        3. apply those torques to the actual perturbed reduced plant.

        This is the key mechanism that lets the FL controller be simulated under
        plant mismatch without changing its external interface.
        """
        state = state if isinstance(state, CaraccioloState) else CaraccioloState.from_vector(state)
        v = np.asarray(control, dtype=float).reshape(-1)
        if v.shape[0] != 2:
            raise ValueError("control must contain exactly two inputs [v1, v2]")

        # In the ideal dynamic-extension model the reduced command is
        # `[eta1_dot, eta2_dot] = [xi, v2]`.
        commanded_u = np.array([state.xi, float(v[1])], dtype=float)
        # Compute the nominal torques that the controller would apply if the
        # nominal reduced model were exact and disturbance-free.
        tau_nominal = static_feedback_torques_explicit(
            state.reduced,
            commanded_u,
            disturbance=TerrainDisturbance(),
            config=self.config,
        )
        # Propagate those torques through the *actual* plant model, which may
        # include parameter mismatch and terrain disturbance.
        disturbance = self.terrain_disturbance(state)
        return reduced_dynamics(
            state.reduced,
            tau_nominal,
            disturbance=disturbance,
            config=self.plant_config,
        )

    # Costruisce la derivata completa dello stato ridotto: usa le pseudovelocità per propagare [X, Y, theta] e chiama
    # `reduced_acceleration` per ottenere [eta1_dot, eta2_dot].
    def derivative(self, state: CaraccioloState | np.ndarray, control: np.ndarray) -> np.ndarray:
        """Return the time derivative of the full six-state plant.

        State ordering is:

        `[X, Y, theta, eta1, eta2, xi]`

        and control ordering is:

        `[v1, v2]`

        where `v1 = xi_dot` and `v2` drives the second reduced channel through
        the dynamic extension.
        """
        state = state if isinstance(state, CaraccioloState) else CaraccioloState.from_vector(state)
        v = np.asarray(control, dtype=float).reshape(-1)
        if v.shape[0] != 2:
            raise ValueError("control must contain exactly two inputs [v1, v2]")

        theta = state.theta
        eta1 = state.eta1
        eta2 = state.eta2
        d0 = self.plant_config.physical.d0
        nu_dot = self.reduced_acceleration(state, v)

        # The first three equations reconstruct chassis pose evolution from the
        # Caracciolo pseudo-velocity coordinates. The last three are the
        # reduced/dynamic-extension channels.
        return np.array(
            [
                np.cos(theta) * eta1 - np.sin(theta) * eta2,
                np.sin(theta) * eta1 + np.cos(theta) * eta2,
                -eta2 / d0,
                nu_dot[0],
                nu_dot[1],
                v[0],
            ],
            dtype=float,
        )


    # Integra il plant per un intervallo `dt` con Runge-Kutta del quarto ordine mantenendo costante il comando di
    # coppia durante i quattro sottopassi, e restituisce il nuovo stato con l'angolo normalizzato.
    def step_rk4(self, state: CaraccioloState | np.ndarray, control: np.ndarray, dt: float) -> CaraccioloState:
        """Advance the plant with one classical fourth-order Runge-Kutta step."""
        x0 = state.as_vector() if isinstance(state, CaraccioloState) else np.asarray(state, dtype=float).reshape(-1)
        k1 = self.derivative(x0, control)
        k2 = self.derivative(x0 + 0.5 * dt * k1, control)
        k3 = self.derivative(x0 + 0.5 * dt * k2, control)
        k4 = self.derivative(x0 + dt * k3, control)
        next_state = x0 + (dt / 6.0) * (k1 + 2.0 * k2 + 2.0 * k3 + k4)
        return CaraccioloState.from_vector(next_state)
