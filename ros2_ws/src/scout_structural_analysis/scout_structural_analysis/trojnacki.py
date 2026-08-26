# Copyright (c) 2026 Alexandru Mina Amariei Cojocaru. All rights reserved.
# No license is granted for use, copying, modification, or distribution without prior written permission.

"""Structural analysis of the implemented 14-state Trojnacki model."""
from __future__ import annotations

from collections.abc import Callable

import numpy as np
from scipy.linalg import expm
from scipy.optimize import least_squares

from scout_model_trojnacki import TrojnackiPlant

from .numerical import finite_jacobian, lie_bracket, rank_and_singular_values, rank_progression, reachability_blocks

Array = np.ndarray
VectorField = Callable[[Array], Array]
STATE_SCALE = np.array([1.0, 1.0, 1.0, 0.3, 0.3, 0.5, *([5.0] * 4), *([10.0] * 4)])


# Costruisce un campo vettoriale costante a partire da un vettore fissato. Viene usato per rappresentare i campi di
# ingresso del sistema quando la matrice che moltiplica le tensioni non dipende dallo stato.
def _constant_field(value: Array) -> VectorField:
    vector = np.asarray(value, dtype=float)
    return lambda _state: vector


# Determina numericamente uno stato di trim coerente con una velocità del corpo assegnata. Cerca velocità ruota e
# correnti tali da rendere nullo il residuo delle dinamiche interne, così l'analisi locale viene eseguita attorno a un
# moto fisicamente consistente e non a uno stato arbitrario.
def _relative_trim(plant: TrojnackiPlant, forward_speed: float = 0.25, yaw_rate: float = 0.35) -> tuple[Array, Array, float]:
    """Solve the eleven internal equilibrium equations of a curved relative trim."""
    p = plant.params
    pose = np.zeros(3)
    body = np.array([forward_speed, 0.0, yaw_rate])
    left = forward_speed - 0.5 * p.geometry.track_width * yaw_rate
    right = forward_speed + 0.5 * p.geometry.track_width * yaw_rate
    wheel0 = np.array([left, right, left, right]) / p.geometry.wheel_radius
    provisional = plant.pack(pose, body, wheel0, np.zeros(4))
    current0 = plant.wheel_load(provisional) / p.drive.torque_gain
    voltage0 = p.drive.resistance * current0 + p.drive.back_emf * p.drive.gear_ratio * wheel0
    initial = np.concatenate((wheel0, current0, voltage0))

    # Calcola il residuo delle equazioni di equilibrio usato dal solver di `_relative_trim`: misura quanto le
    # accelerazioni di corpo, ruote e correnti si discostano dalle condizioni richieste dal trim per il candidato
    # corrente.
    def residual(unknown: Array) -> Array:
        state = plant.pack(pose, body, unknown[:4], unknown[4:8])
        return plant.dynamics(state, unknown[8:12])[3:14]

    solution = least_squares(residual, initial, xtol=1.0e-11, ftol=1.0e-11, gtol=1.0e-11, max_nfev=300)
    state = plant.pack(pose, body, solution.x[:4], solution.x[4:8])
    return state, solution.x[8:12], float(np.linalg.norm(residual(solution.x)))


# Costruisce la distribuzione di accessibilità non lineare a partire dai quattro campi di ingresso e dalle parentesi
# di Lie successive con il drift. Restituisce la progressione del rango, mostrando a quale ordine gli ingressi
# elettrici raggiungono correnti, ruote e infine dinamica meccanica.
def _lie_accessibility(plant: TrojnackiPlant, state: Array, input_value: Array) -> dict[str, object]:
    """Generate actual Lie brackets; full stable rank is a sufficient certificate."""
    controls = [_constant_field(plant.input_matrix()[:, index]) for index in range(4)]
    drift = lambda x: plant.dynamics(x, input_value)
    steps = (8.0e-4, 4.0e-4, 2.0e-4)
    ranks: list[int] = []
    final_progression: list[int] = []
    final_singular = np.empty(0)

    for step in steps:
        ad1 = [lie_bracket(drift, field, step=step) for field in controls]
        ad2 = [lie_bracket(drift, field, step=step) for field in ad1]
        ad3 = [lie_bracket(drift, field, step=step) for field in ad2]
        mixed = [lie_bracket(first, second, step=step) for first in ad1 for second in ad2]
        ad_mixed = [lie_bracket(drift, field, step=step) for field in mixed]
        groups = (controls, ad1, ad2, ad3, mixed, ad_mixed)
        blocks = [np.column_stack([field(state) for field in group]) for group in groups]
        final_progression = rank_progression(blocks, row_scale=STATE_SCALE, relative_tolerance=1.0e-7)
        rank, final_singular = rank_and_singular_values(
            np.column_stack(blocks), row_scale=STATE_SCALE, relative_tolerance=1.0e-7
        )
        ranks.append(rank)

    return {
        "rank": ranks[-1],
        "progression": final_progression,
        "rank_per_passo": ranks,
        "passi_differenze_finite": list(steps),
        "rapporto_singolare_min_max": float(final_singular[-1] / final_singular[0]) if final_singular.size else 0.0,
        "certificata": len(set(ranks)) == 1 and ranks[-1] == 14,
    }


# Calcola il rango di osservabilità locale per una scelta di output generando i Jacobiani dell'output e delle sue
# derivate di Lie lungo il drift. Serve a verificare se gli stati interni del modello possono essere ricostruiti
# localmente dalle grandezze considerate misurabili.
def _observability_rank(plant: TrojnackiPlant, state: Array, input_value: Array) -> int:
    """Rank of the codistribution generated by h=[q,omega_w,i_w]."""
    dh = np.zeros((11, 14))
    dh[:3, :3] = np.eye(3)
    dh[3:7, 6:10] = np.eye(4)
    dh[7:11, 10:14] = np.eye(4)
    dynamics = lambda x: plant.dynamics(x, input_value)
    first = lambda x: dh @ dynamics(x)
    second = lambda x: finite_jacobian(first, x) @ dynamics(x)
    codistribution = np.vstack((dh, finite_jacobian(first, state), finite_jacobian(second, state)))
    # Covectors are rows.  Transposing lets the common SVD helper scale state
    # coordinates and normalize each covector without allowing high-order Lie
    # derivatives to hide the directly measured rows.
    return rank_and_singular_values(
        codistribution.T, row_scale=STATE_SCALE, relative_tolerance=1.0e-7
    )[0]


# Linearizza il modello attorno a un equilibrio e costruisce la matrice di controllabilità della coppia (A,B). Il test
# mostra la raggiungibilità locale della linearizzazione in condizioni stazionarie e permette di confrontarla con il
# risultato non lineare.
def _equilibrium_controllability(plant: TrojnackiPlant, state: Array) -> tuple[int, list[int]]:
    """Sufficient local test: reachability of the equilibrium linearization."""
    blocks = reachability_blocks(finite_jacobian(plant.drift, state), plant.input_matrix(), 13)
    progression = rank_progression(blocks, row_scale=STATE_SCALE, relative_tolerance=1.0e-7)
    return progression[-1], progression


# Valuta la controllabilità lungo un moto di trim non necessariamente statico, usando la linearizzazione variazionale
# lungo la traiettoria nominale. Questo evita di limitare l'analisi al solo equilibrio e mostra come l'attuazione si
# propaghi durante un moto rappresentativo.
def _trajectory_controllability(
    plant: TrojnackiPlant,
    initial_state: Array,
    input_value: Array,
    *,
    horizon: float = 3.0,
    dt: float = 0.05,
) -> tuple[int, float, int]:
    """Reachability of the LTV variational system along the simulated trim."""
    states = [np.asarray(initial_state, dtype=float)]
    for _ in range(int(round(horizon / dt))):
        states.append(plant.rk4(states[-1], input_value, dt))

    B = plant.input_matrix()
    discrete: list[tuple[Array, Array]] = []
    for state in states[:-1]:
        A = finite_jacobian(lambda x: plant.dynamics(x, input_value), state)
        augmented = np.zeros((18, 18))
        augmented[:14, :14] = A
        augmented[:14, 14:] = B
        transition = expm(augmented * dt)
        discrete.append((transition[:14, :14], transition[:14, 14:]))

    propagation = np.eye(14)
    columns: list[Array] = []
    for A_d, B_d in reversed(discrete):
        columns.append(propagation @ B_d)
        propagation = propagation @ A_d
    rank, singular = rank_and_singular_values(
        np.column_stack(columns), row_scale=STATE_SCALE, relative_tolerance=1.0e-7
    )
    return rank, float(singular[-1] / singular[0]) if singular.size else 0.0, len(discrete)


# Coordina l'intera analisi strutturale Trojnacki: costruisce plant e trim nominali, valuta accessibilità non lineare,
# controllabilità all'equilibrio e lungo traiettoria, osservabilità per gli output scelti e infine raccoglie ranghi,
# valori singolari e conclusioni in un risultato serializzabile.
def analyse_trojnacki() -> dict[str, object]:
    plant = TrojnackiPlant()
    rest = np.zeros(14)
    zero_input = np.zeros(4)
    rest_access = _lie_accessibility(plant, rest, zero_input)
    rest_control_rank, rest_progression = _equilibrium_controllability(plant, rest)

    trim_state, trim_input, trim_residual = _relative_trim(plant)
    trim_access = _lie_accessibility(plant, trim_state, trim_input)
    trim_control_rank, trim_ratio, samples = _trajectory_controllability(plant, trim_state, trim_input)

    return {
        "modello": "Trojnacki completo a 14 stati",
        "n_stati": 14,
        "uscita": "h(x)=[q,omega_w,i_w]",
        "metodi": {
            "accessibilita": "parentesi di Lie calcolate sul campo implementato: g, ad_F^k g e parentesi miste",
            "controllabilita_quiete": "rango della linearizzazione: criterio sufficiente, non necessario",
            "controllabilita_moto": "raggiungibilita del sistema variazionale LTV lungo il trim simulato",
            "osservabilita": "codistribuzione dh, dL_F h, dL_F^2 h",
        },
        "punti": [
            {
                "punto": "quiete",
                "stato": rest.tolist(),
                "u0": zero_input.tolist(),
                "accessibilita_rank": rest_access["rank"],
                "accessibilita_progressione": rest_access["progression"],
                "accessibilita_rank_per_passo": rest_access["rank_per_passo"],
                "accessibilita_certificata": rest_access["certificata"],
                "controllabilita_rank": rest_control_rank,
                "controllabilita_progressione": rest_progression,
                "controllabilita_dimostrata": rest_control_rank == 14,
                "osservabilita_rank": _observability_rank(plant, rest, zero_input),
                "nota": "Un rango ridotto dei criteri sufficienti calcolati non dimostra la non controllabilita.",
            },
            {
                "punto": "trim curvilineo relativo",
                "stato": trim_state.tolist(),
                "u0": trim_input.tolist(),
                "trim_residual": trim_residual,
                "accessibilita_rank": trim_access["rank"],
                "accessibilita_progressione": trim_access["progression"],
                "accessibilita_rank_per_passo": trim_access["rank_per_passo"],
                "accessibilita_certificata": trim_access["certificata"],
                "controllabilita_rank": trim_control_rank,
                "controllabilita_dimostrata": trim_control_rank == 14,
                "controllabilita_singolare_min_max": trim_ratio,
                "campioni_ltv": samples,
                "osservabilita_rank": _observability_rank(plant, trim_state, trim_input),
                "nota": "Il test LTV riguarda la correzione locale delle perturbazioni lungo il moto nominale.",
            },
        ],
    }
