# Copyright (c) 2026 Alexandru Mina Amariei Cojocaru. All rights reserved.
# No license is granted for use, copying, modification, or distribution without prior written permission.

from __future__ import annotations

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

from .controllers import ControllerLimits, KinematicGains, path_command
from .math_utils import rk4_step
from .model import (
    Geometry,
    kinematic_derivative,
    normalize_state_angles,
    wheel_lateral_residuals,
    wheel_longitudinal_speeds,
)
from .references import circle_path


WHEEL_NAMES = ("FL", "FR", "RL", "RR")


# Simula lo stesso controllore di path following su due plant: un uniciclo ideale e un modello semplificato con skid.
# Il confronto serve a mostrare come scorrimento laterale e riduzione della velocità angolare producano una
# traiettoria diversa anche a parità di comando.
def _simulate_ideal_and_skid(dt: float, geometry: Geometry, duration: float = 34.0) -> dict[str, np.ndarray]:
    """Run the same path controller on an ideal unicycle and on a simple skid surrogate."""
    time = np.arange(0.0, duration + 0.5 * dt, dt)
    ideal = np.zeros((time.size, 3), dtype=float)
    skid = np.zeros((time.size, 3), dtype=float)
    ideal[0] = [3.25, -0.65, 1.20]
    skid[0] = ideal[0]

    path_function = circle_path(radius=2.0)
    limits = ControllerLimits()
    gains = KinematicGains()

    for index in range(time.size - 1):
        frame = path_function(ideal[index])
        command = path_command("clf", ideal[index], frame, path_function, 0.62, limits, gains)

        ideal[index + 1] = normalize_state_angles(
            rk4_step(ideal[index], dt, lambda state: kinematic_derivative(state, command))
        )

        # Definisce la dinamica del plant semplificato con skid usato nel confronto: aggiunge una velocità laterale
        # dipendente dal comando angolare e riduce la velocità di imbardata effettiva rispetto a quella richiesta dal
        # controllore.
        def skid_derivative(state: np.ndarray) -> np.ndarray:
            theta = state[2]
            lateral_speed = 0.20 * command.second + 0.04 * np.sin(0.55 * time[index])
            effective_yaw = 0.70 * command.second
            return np.array(
                [
                    command.first * np.cos(theta) - lateral_speed * np.sin(theta),
                    command.first * np.sin(theta) + lateral_speed * np.cos(theta),
                    effective_yaw,
                ],
                dtype=float,
            )

        skid[index + 1] = normalize_state_angles(rk4_step(skid[index], dt, skid_derivative))

    return {"ideal": ideal, "skid": skid}


# Disegna una vista dall'alto semplificata dello Scout Mini usando passo e carreggiata della geometria, posiziona le
# quattro ruote e restituisce le coordinate dei loro centri per permettere alle figure successive di aggiungere frecce
# e annotazioni sui contatti.
def _draw_scout_top_view(ax: plt.Axes, geometry: Geometry) -> dict[str, np.ndarray]:
    """Draw a compact top view of the Scout Mini and return the wheel centres."""
    half_length = 0.5 * geometry.wheelbase
    half_width = 0.5 * geometry.track_width
    body = np.array(
        [
            [half_length, half_width],
            [half_length, -half_width],
            [-half_length, -half_width],
            [-half_length, half_width],
        ]
    )
    ax.fill(body[:, 0], body[:, 1], facecolor="#d9e6f2", edgecolor="#244a68", linewidth=2.0)

    wheels = {
        "FL": np.array([half_length, half_width]),
        "FR": np.array([half_length, -half_width]),
        "RL": np.array([-half_length, half_width]),
        "RR": np.array([-half_length, -half_width]),
    }
    wheel_shape = np.array([[0.065, 0.0175], [0.065, -0.0175], [-0.065, -0.0175], [-0.065, 0.0175]])
    for name, centre in wheels.items():
        rectangle = wheel_shape + centre
        ax.fill(rectangle[:, 0], rectangle[:, 1], color="#333333", zorder=3)
        offset = 0.055 if centre[1] >= 0.0 else -0.07
        ax.text(centre[0], centre[1] + offset, name, ha="center", va="center", fontsize=9)

    ax.arrow(0.0, 0.0, 0.26, 0.0, width=0.007, head_width=0.05, color="#244a68", length_includes_head=True)
    ax.set_aspect("equal", adjustable="box")
    return wheels


# Genera la figura che evidenzia l'incompatibilità del puro rotolamento laterale delle quattro ruote durante una
# curva. Calcola i residui laterali ai quattro contatti per una rotazione unitaria e mostra che anteriori e posteriori
# richiedono skid di segno opposto.
def _save_constraint_conflict(path: Path, geometry: Geometry, dpi: int) -> None:
    residuals = wheel_lateral_residuals(0.0, 1.0, geometry)
    figure, axes = plt.subplots(1, 2, figsize=(13.33, 7.5), gridspec_kw={"width_ratios": [1.1, 0.9]})
    wheels = _draw_scout_top_view(axes[0], geometry)

    for name, residual in zip(WHEEL_NAMES, residuals):
        centre = wheels[name]
        color = "#d62728" if residual > 0.0 else "#1f77b4"
        axes[0].arrow(
            centre[0],
            centre[1],
            0.0,
            0.33 * np.sign(residual),
            width=0.008,
            head_width=0.055,
            color=color,
            length_includes_head=True,
            zorder=5,
        )
        axes[0].text(
            centre[0] + 0.04,
            centre[1] + 0.38 * np.sign(residual),
            f"{residual:+.3f} m/s",
            fontsize=9.5,
            color=color,
        )

    axes[0].set_xlim(-0.6, 0.6)
    axes[0].set_ylim(-0.75, 0.75)
    axes[0].set_title("In curva: anteriori e posteriori richiedono skid opposto")
    axes[0].set_xlabel("x corpo [m]")
    axes[0].set_ylabel("y corpo [m]")

    colors = ["#d62728", "#d62728", "#1f77b4", "#1f77b4"]
    bars = axes[1].bar(WHEEL_NAMES, residuals, color=colors)
    axes[1].axhline(0.0, color="black", linewidth=1.0)
    axes[1].set_ylabel("velocità laterale richiesta al contatto [m/s]")
    axes[1].set_title(r"Con $\omega=1$ rad/s: nessun unico $v_y$ annulla tutti i residui")
    axes[1].grid(True, axis="y", alpha=0.25)
    for bar, value in zip(bars, residuals):
        offset = 0.018 if value >= 0.0 else -0.035
        axes[1].text(bar.get_x() + bar.get_width() / 2.0, value + offset, f"{value:+.3f}", ha="center", fontsize=11)

    figure.suptitle("Perché l’uniciclo non descrive la rotazione di quattro ruote fisse", fontsize=18, y=0.98)
    figure.text(
        0.5,
        0.03,
        "Il puro rotolamento laterale di tutte le ruote è incompatibile: lo skid fa parte della cinematica.",
        ha="center",
        fontsize=11.5,
        weight="bold",
    )
    figure.tight_layout(rect=(0.0, 0.07, 1.0, 0.94))
    figure.savefig(path, dpi=dpi, bbox_inches="tight")
    plt.close(figure)


# Genera la figura relativa alla rotazione sul posto. Calcola per ciascuna ruota la velocità longitudinale richiesta e
# il residuo laterale, mostrando che una rotazione a raggio nullo con quattro ruote fisse richiede necessariamente
# scorrimento laterale.
def _save_zero_radius_turn(path: Path, geometry: Geometry, dpi: int) -> None:
    wheel_speeds = wheel_longitudinal_speeds(0.0, 1.0, geometry) / geometry.wheel_radius
    lateral_residuals = wheel_lateral_residuals(0.0, 1.0, geometry)
    figure, axes = plt.subplots(1, 2, figsize=(13.33, 7.5), gridspec_kw={"width_ratios": [1.05, 0.95]})
    wheels = _draw_scout_top_view(axes[0], geometry)

    for name, speed, residual in zip(WHEEL_NAMES, wheel_speeds, lateral_residuals):
        centre = wheels[name]
        axes[0].arrow(
            centre[0], centre[1], 0.25 * np.sign(speed), 0.0,
            width=0.007, head_width=0.05, color="#2ca02c", length_includes_head=True, zorder=5,
        )
        axes[0].arrow(
            centre[0], centre[1], 0.0, 0.25 * np.sign(residual),
            width=0.006, head_width=0.045, color="#d62728", length_includes_head=True, zorder=5,
        )

    axes[0].set_xlim(-0.6, 0.6)
    axes[0].set_ylim(-0.65, 0.65)
    axes[0].set_title("Rotazione sul posto: ruote opposte e skid laterale")
    axes[0].set_xlabel("x corpo [m]")
    axes[0].set_ylabel("y corpo [m]")

    x_values = np.arange(4)
    width = 0.36
    axes[1].bar(x_values - width / 2.0, wheel_speeds, width, label="velocità ruota [rad/s]", color="#2ca02c")
    axes[1].bar(x_values + width / 2.0, lateral_residuals, width, label="residuo laterale [m/s]", color="#d62728")
    axes[1].axhline(0.0, color="black", linewidth=1.0)
    axes[1].set_xticks(x_values, WHEEL_NAMES)
    axes[1].set_title("Segni richiesti ai quattro contatti")
    axes[1].legend()
    axes[1].grid(True, axis="y", alpha=0.25)

    figure.suptitle("La rotazione a raggio nullo è impossibile senza skid", fontsize=18, y=0.98)
    figure.tight_layout(rect=(0.0, 0.0, 1.0, 0.94))
    figure.savefig(path, dpi=dpi, bbox_inches="tight")
    plt.close(figure)


# Confronta graficamente il path following dell'uniciclo ideale con quello del plant semplificato con skid. Mostra sia
# le traiettorie nel piano sia l'errore cross-track lungo l'ascissa curvilinea, evidenziando l'errore persistente
# introdotto dallo skid.
def _save_ideal_vs_skid(path: Path, geometry: Geometry, dt: float, dpi: int) -> None:
    comparison = _simulate_ideal_and_skid(dt, geometry)
    path_function = circle_path(radius=2.0)
    ideal_error = np.array([path_function(state).cross_track for state in comparison["ideal"]])
    skid_error = np.array([path_function(state).cross_track for state in comparison["skid"]])

    angle = np.linspace(0.0, 2.0 * np.pi, 400)
    path_angle = np.unwrap(np.arctan2(comparison["ideal"][:, 1], comparison["ideal"][:, 0]))
    arc_length = 2.0 * (path_angle - path_angle[0])

    figure, axes = plt.subplots(1, 2, figsize=(13.33, 7.5))
    axes[0].plot(2.0 * np.cos(angle), 2.0 * np.sin(angle), ":", color="black", label="path desiderato")
    axes[0].plot(comparison["ideal"][:, 0], comparison["ideal"][:, 1], color="#1f77b4", label="uniciclo ideale")
    axes[0].plot(comparison["skid"][:, 0], comparison["skid"][:, 1], color="#d62728", label="plant con skid")
    axes[0].scatter(comparison["ideal"][0, 0], comparison["ideal"][0, 1], color="black", s=45, label="inizio")
    axes[0].set_aspect("equal", adjustable="box")
    axes[0].set_xlabel("x [m]")
    axes[0].set_ylabel("y [m]")
    axes[0].set_title("Stessa legge di controllo, plant diverso")
    axes[0].legend(fontsize=9)

    axes[1].plot(arc_length, ideal_error, color="#1f77b4", label="uniciclo ideale")
    axes[1].plot(arc_length, skid_error, color="#d62728", label="con skid")
    axes[1].axhspan(-0.05, 0.05, color="#2ca02c", alpha=0.10, label="target ±5 cm")
    axes[1].set_xlabel("ascissa curvilinea s [m]")
    axes[1].set_ylabel("errore cross-track $e_n$ [m]")
    axes[1].set_title("Il path following si valuta geometricamente")
    axes[1].legend(fontsize=9)

    for axis in axes:
        axis.grid(True, alpha=0.25)
    figure.suptitle("Il modello ideale nasconde l’errore persistente dovuto allo skid", fontsize=18, y=0.98)
    figure.tight_layout(rect=(0.0, 0.0, 1.0, 0.94))
    figure.savefig(path, dpi=dpi, bbox_inches="tight")
    plt.close(figure)


# Funzione di ingresso del modulo: crea la cartella di output e genera in sequenza le tre figure usate per documentare
# i limiti dell'approssimazione a uniciclo dello Scout Mini: vincoli laterali incompatibili, rotazione sul posto e
# confronto ideale-versus-skid.
def save_model_limit_figures(output_dir: Path, dpi: int, geometry: Geometry, dt: float) -> None:
    """Generate the three model-limit figures used in the presentation."""
    output_dir.mkdir(parents=True, exist_ok=True)
    _save_constraint_conflict(output_dir / "uni_limit_lateral.png", geometry, dpi)
    _save_zero_radius_turn(output_dir / "uni_limit_rotation.png", geometry, dpi)
    _save_ideal_vs_skid(output_dir / "uni_limit_controller.png", geometry, dt, dpi)
