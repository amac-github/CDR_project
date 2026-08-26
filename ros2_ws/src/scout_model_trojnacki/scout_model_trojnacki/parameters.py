# Copyright (c) 2026 Alexandru Mina Amariei Cojocaru. All rights reserved.
# No license is granted for use, copying, modification, or distribution without prior written permission.

"""Parameters of the 14-state Trojnacki plant."""
from __future__ import annotations

from dataclasses import dataclass, replace
from pathlib import Path

import numpy as np
import yaml


@dataclass(frozen=True)
# Raccoglie la geometria fisica dello Scout Mini usata dal modello Trojnacki: passo, carreggiata, raggio e larghezza
# ruota. Questi valori determinano posizione dei contatti e relazioni cinematiche tra corpo e ruote.
class Geometry:
    wheelbase: float
    track_width: float
    wheel_radius: np.ndarray
    wheel_width: float
    wheel_positions: np.ndarray


@dataclass(frozen=True)
# Contiene i parametri del corpo rigido, in particolare massa, inerzia d'imbardata, altezza del centro di massa e
# gravità, usati nelle equazioni Newton-Euler e nella distribuzione dei carichi verticali.
class Body:
    mass: float
    yaw_inertia: float
    center_of_mass_height: float
    gravity: float


@dataclass(frozen=True)
# Descrive le proprietà meccaniche della singola ruota, come inerzia di rotazione, resistenza al rotolamento,
# rigidezza radiale e attrito di imbardata al contatto, che influenzano dinamica di spin e interazione col terreno.
class Wheel:
    spin_inertia: float
    rolling_resistance: float
    radial_stiffness: float
    contact_yaw_friction: float


@dataclass(frozen=True)
# Raccoglie i parametri del pneumatico per il modello di contatto, tra cui rigidezze longitudinale e laterale e
# coefficiente di attrito, che determinano la relazione tra slip e forze sviluppate a terra.
class Tire:
    longitudinal_stiffness: float
    lateral_stiffness: float
    friction: float
    friction_speed_slope: float


@dataclass(frozen=True)
# Contiene i parametri della catena elettromeccanica di ciascun motore: resistenza, induttanza, costante di
# contro-EMF, costante di coppia, rapporto di riduzione ed efficienza. Da questi valori viene ricavato il guadagno
# effettivo corrente-coppia.
class Drive:
    resistance: float
    inductance: float
    back_emf: float
    torque_constant: float
    gear_ratio: float
    efficiency: float

    @property
    # Restituisce il guadagno complessivo che converte la corrente motore nella coppia disponibile alla ruota,
    # combinando costante di coppia, rapporto di trasmissione ed efficienza della catena di azionamento.
    def torque_gain(self) -> float:
        return self.efficiency * self.gear_ratio * self.torque_constant


@dataclass(frozen=True)
# Raccoglie i parametri puramente numerici usati per rendere robusto il calcolo del contatto e dello slip, come numero
# di iterazioni, tolleranza, rilassamento e regolarizzazioni alle basse velocità.
class Numerics:
    contact_iterations: int
    contact_tolerance: float
    contact_relaxation: float
    speed_floor: float
    slip_force_fade: float
    smooth_sign_gain: float


@dataclass(frozen=True)
# Raggruppa in un unico oggetto geometria, corpo, ruote, pneumatici, drive e parametri numerici del modello fisico
# Trojnacki, fornendo al plant una configurazione completa e coerente.
class TrojnackiParameters:
    geometry: Geometry
    body: Body
    wheel: Wheel
    tire: Tire
    drive: Drive
    numerics: Numerics

    # Restituisce una copia dei parametri Trojnacki sostituendo solo le grandezze elettriche richieste del drive.
    # Serve a creare casi di mismatch elettrico senza cambiare geometria, pneumatici o dinamica meccanica.
    def with_electrical_parameters(self, *, resistance: float, back_emf: float) -> "TrojnackiParameters":
        return replace(self, drive=replace(self.drive, resistance=float(resistance), back_emf=float(back_emf)))


# Restituisce il percorso del file YAML dei parametri Trojnacki installato nella directory `share` del package ROS 2,
# così il caricamento non dipende dalla posizione sorgente del workspace.
def _default_path() -> Path:
    try:
        from ament_index_python.packages import get_package_share_directory

        return Path(get_package_share_directory("scout_model_trojnacki")) / "config" / "trojnacki_parameters.yaml"
    except Exception:
        return Path(__file__).resolve().parents[1] / "config" / "trojnacki_parameters.yaml"


# Legge il YAML dei parametri Trojnacki, costruisce le sei sezioni tipizzate `Geometry`, `Body`, `Wheel`, `Tire`,
# `Drive` e `Numerics` e restituisce la configurazione completa usata dal plant fisico.
def load_parameters(path: str | Path | None = None) -> TrojnackiParameters:
    """Load the compact YAML file installed with the ROS 2 package."""
    raw = yaml.safe_load(Path(path or _default_path()).read_text(encoding="utf-8"))
    geometry = raw["geometry"]
    radius = float(geometry["wheel_radius"])
    return TrojnackiParameters(
        geometry=Geometry(
            wheelbase=float(geometry["wheelbase"]),
            track_width=float(geometry["track_width"]),
            wheel_radius=np.full(4, radius),
            wheel_width=float(geometry["wheel_width"]),
            wheel_positions=np.asarray(geometry["wheel_positions"], dtype=float),
        ),
        body=Body(**{key: float(value) for key, value in raw["body"].items()}),
        wheel=Wheel(**{key: float(value) for key, value in raw["wheel"].items()}),
        tire=Tire(**{key: float(value) for key, value in raw["tire"].items()}),
        drive=Drive(**{key: float(value) for key, value in raw["drive"].items()}),
        numerics=Numerics(
            contact_iterations=int(raw["numerics"]["contact_iterations"]),
            contact_tolerance=float(raw["numerics"]["contact_tolerance"]),
            contact_relaxation=float(raw["numerics"]["contact_relaxation"]),
            speed_floor=float(raw["numerics"]["speed_floor"]),
            slip_force_fade=float(raw["numerics"]["slip_force_fade"]),
            smooth_sign_gain=float(raw["numerics"]["smooth_sign_gain"]),
        ),
    )
