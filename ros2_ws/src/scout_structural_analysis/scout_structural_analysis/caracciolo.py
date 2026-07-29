# Copyright (c) 2026 Alexandru Mina Amariei Cojocaru. All rights reserved.
# No license is granted for use, copying, modification, or distribution without prior written permission.

"""Structural analysis of the six-state dynamically extended Caracciolo model."""
from __future__ import annotations

from collections.abc import Callable

import numpy as np

from scout_model_caracciolo.config import load_config

from .numerical import finite_jacobian, lie_bracket, rank_progression, reachability_blocks

Array = np.ndarray
VectorField = Callable[[Array], Array]


def analyse_caracciolo() -> dict[str, object]:
    """Compute nonlinear accessibility and local trajectory controllability."""
    d0 = float(load_config().physical.d0)

    # x=[X,Y,theta,eta1,eta2,xi], u=[u1,u2], with xi_dot=u1 and eta2_dot=u2.
    def drift(x: Array) -> Array:
        theta, eta1, eta2, xi = x[2], x[3], x[4], x[5]
        return np.array(
            [
                np.cos(theta) * eta1 - np.sin(theta) * eta2,
                np.sin(theta) * eta1 + np.cos(theta) * eta2,
                -eta2 / d0,
                xi,
                0.0,
                0.0,
            ]
        )

    g1_value = np.array([0.0, 0.0, 0.0, 0.0, 0.0, 1.0])
    g2_value = np.array([0.0, 0.0, 0.0, 0.0, 1.0, 0.0])
    g1: VectorField = lambda _x: g1_value
    g2: VectorField = lambda _x: g2_value
    B = np.column_stack((g1_value, g2_value))

    ad1 = [lie_bracket(drift, g1), lie_bracket(drift, g2)]
    ad2 = [lie_bracket(drift, field) for field in ad1]
    ad3_g2 = lie_bracket(drift, ad2[1])
    # This is the first direction missing from the linearization at rest.  It
    # contains three drift occurrences and two control fields, hence it is a
    # "bad bracket" in the sufficient STLC criterion of rob2, Sec. 7.4.
    bad_mixed = lie_bracket(g1, ad3_g2)

    def accessibility(state: Array) -> tuple[int, list[int]]:
        blocks = [
            np.column_stack((g1(state), g2(state))),
            np.column_stack(tuple(field(state) for field in ad1)),
            np.column_stack(tuple(field(state) for field in ad2)),
            bad_mixed(state)[:, None],
        ]
        progression = rank_progression(blocks)
        return progression[-1], progression

    def variational_reachability(state: Array) -> tuple[int, list[int]]:
        A = finite_jacobian(drift, state)
        progression = rank_progression(reachability_blocks(A, B, 5))
        return progression[-1], progression

    def output(x: Array) -> Array:
        return x[:3]

    def first_lie(x: Array) -> Array:
        return finite_jacobian(output, x) @ drift(x)

    def second_lie(x: Array) -> Array:
        return finite_jacobian(first_lie, x) @ drift(x)

    def observability(state: Array) -> int:
        codistribution = np.vstack(
            (
                finite_jacobian(output, state),
                finite_jacobian(first_lie, state),
                finite_jacobian(second_lie, state),
            )
        )
        return rank_progression([codistribution.T])[-1]

    regular = np.array([0.0, 0.0, 0.0, 1.0, 0.0, 0.0])
    rest = np.zeros(6)
    points: list[dict[str, object]] = []
    for label, state, trajectory_test in (
        ("trim rettilineo eta1=1", regular, True),
        ("quiete eta1=0", rest, False),
    ):
        access_rank, access_progression = accessibility(state)
        control_rank, control_progression = variational_reachability(state)
        demonstrated = trajectory_test and control_rank == 6
        points.append(
            {
                "punto": label,
                "stato": state.tolist(),
                "accessibilita_rank": access_rank,
                "accessibilita_progressione": access_progression,
                "controllabilita_rank": control_rank,
                "controllabilita_progressione": control_progression,
                "controllabilita_dimostrata": demonstrated,
                "osservabilita_rank": observability(state),
                "nota": (
                    "Il sistema variazionale lungo il trim rettilineo ha rango pieno: la correzione locale degli errori lungo il moto e' dimostrata."
                    if demonstrated
                    else "Al riposo l'algebra di accessibilita' e' piena, ma la direzione aggiuntiva nasce da una parentesi cattiva; i criteri sufficienti implementati non dimostrano STLC."
                ),
            }
        )

    return {
        "modello": "Caracciolo esteso",
        "n_stati": 6,
        "uscita": "h(x)=[X,Y,theta]",
        "metodi": {
            "accessibilita": "parentesi di Lie numeriche dei campi del modello esteso, inclusa [g1,ad_f^3 g2]",
            "controllabilita": "rango del sistema variazionale lungo il trim; a riposo verifica dei criteri sufficienti di rob2",
            "osservabilita": "codistribuzione {dh,dL_f h,dL_f^2 h}",
        },
        "punti": points,
    }
