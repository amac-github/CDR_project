# Copyright (c) 2026 Alexandru Mina Amariei Cojocaru. All rights reserved.
# No license is granted for use, copying, modification, or distribution without prior written permission.

"""Structural analysis of the driftless kinematic unicycle."""
from __future__ import annotations

import numpy as np

from .numerical import numerical_rank


# Esegue l'analisi strutturale dell'uniciclo combinando test di accessibilità non lineare, controllabilità della
# linearizzazione e osservabilità locale per l'output scelto. Raccoglie ranghi, matrici e conclusioni in una struttura
# serializzabile.
def analyse_uniciclo() -> dict[str, object]:
    """Compute the Lie-rank and observability codistributions explicitly."""
    theta = 0.4

    # qdot=g_v(q)v+g_omega(q)omega.
    g_v = np.array([np.cos(theta), np.sin(theta), 0.0])
    g_omega = np.array([0.0, 0.0, 1.0])
    bracket = np.array([np.sin(theta), -np.cos(theta), 0.0])
    lie_matrix = np.column_stack((g_v, g_omega, bracket))
    accessibility_rank = numerical_rank(lie_matrix)

    # h=[x,y].  The system codistribution includes dL_{g_v}h and is full.
    dh = np.array([[1.0, 0.0, 0.0], [0.0, 1.0, 0.0]])
    d_lie_gv_h = np.array(
        [[0.0, 0.0, -np.sin(theta)], [0.0, 0.0, np.cos(theta)]]
    )
    weak_observability_rank = numerical_rank(
        np.vstack((dh, d_lie_gv_h)), normalize_columns=False
    )

    points = []
    for label, speed in (("moto con v != 0", 0.8), ("esperimento fermo con v = 0", 0.0)):
        d_output_dot = speed * d_lie_gv_h
        experiment_rank = numerical_rank(
            np.vstack((dh, d_output_dot)), normalize_columns=False
        )
        points.append(
            {
                "punto": label,
                "stato": [0.0, 0.0, theta],
                "accessibilita_rank": accessibility_rank,
                "controllabilita_rank": accessibility_rank,
                "controllabilita_dimostrata": accessibility_rank == 3,
                "osservabilita_strutturale_rank": weak_observability_rank,
                "osservabilita_rank": experiment_rank,
                "nota": (
                    "Con v diverso da zero la derivata della posizione rende theta osservabile."
                    if speed
                    else "Con ingresso identicamente nullo theta non si ricostruisce; il sistema resta debolmente osservabile se si applica un moto traslatorio."
                ),
            }
        )

    return {
        "modello": "Uniciclo cinematico",
        "n_stati": 3,
        "uscita": "h(q)=[x,y]",
        "metodi": {
            "accessibilita": "rango esatto di {g_v,g_omega,[g_v,g_omega]}",
            "controllabilita": "teorema di Chow: sistema driftless e algebra di Lie di rango pieno",
            "osservabilita": "codistribuzione {dh,dL_gv h}; e rango lungo l'ingresso sperimentale scelto",
        },
        "punti": points,
    }
