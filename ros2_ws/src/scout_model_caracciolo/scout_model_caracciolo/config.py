# Copyright (c) 2026 Alexandru Mina Amariei Cojocaru. All rights reserved.
# No license is granted for use, copying, modification, or distribution without prior written permission.

"""Loading and validation for the Caracciolo model configuration.

This module keeps three ideas separate:

1. raw sections exactly as they appear in the YAML file;
2. a derived "physical" view used by the mathematical model;
3. validation rules that reject geometrically or numerically inconsistent
   configurations early.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any

import yaml


@dataclass(frozen=True)
# Raccoglie in forma compatta i parametri fisici effettivamente usati nelle equazioni del modello Caracciolo: massa,
# inerzia, semicarreggiata, raggio ruota e dimensioni geometriche necessarie alle trasformazioni cinematiche e
# dinamiche.
class CaraccioloPhysicalConfig:
    """Derived physical parameters used directly by the model equations.

    This is not loaded as a standalone YAML section. It is reconstructed from
    `vehicle` and `modeling` so that the rest of the code can work with the
    compact notation used in the Caracciolo equations:

    - `a`, `b`: front/rear half-wheelbase
    - `t`: half track width
    - `r`: wheel radius
    - `d0`: look-ahead/output distance
    """

    mass: float
    inertia_z: float
    a: float
    b: float
    track_half_width: float
    wheel_radius: float
    d0: float

    @property
    # Espone la massa del veicolo con il simbolo `m` usato nelle equazioni, mantenendo separato il nome fisico
    # leggibile dal nome compatto impiegato nel modello.
    def m(self) -> float:
        """total mass."""
        return self.mass

    @property
    # Espone l'inerzia d'imbardata con il simbolo `I` usato nelle formule del modello ridotto, evitando di duplicare o
    # rinominare il dato memorizzato nella configurazione.
    def I(self) -> float:
        """planar yaw inertia."""
        return self.inertia_z

    @property
    # Restituisce la semicarreggiata, cioè metà della distanza tra ruote sinistre e destre; questa quantità entra
    # direttamente nelle matrici di allocazione e riduzione.
    def t(self) -> float:
        """half track width."""
        return self.track_half_width

    @property
    # Espone il raggio ruota con il simbolo `r` usato nelle relazioni tra velocità del corpo, velocità delle ruote e
    # coppie equivalenti.
    def r(self) -> float:
        """ wheel radius."""
        return self.wheel_radius

    @property
    # Restituisce il passo completo del veicolo a partire dalla configurazione fisica, rendendo disponibile la
    # distanza longitudinale tra assi quando serve nei calcoli geometrici.
    def wheelbase(self) -> float:
        """Reconstruct total wheelbase from the two half-wheelbase lengths."""
        return self.a + self.b

    @property
    # Restituisce la carreggiata completa, ricostruita dalla semicarreggiata `t`, così il codice può usare sia la
    # forma compatta del modello sia la misura geometrica completa.
    def track_width(self) -> float:
        """Reconstruct full track width from the stored half-width."""
        return 2.0 * self.track_half_width

    # Controlla che i parametri fisici già trasformati siano numericamente ammissibili, ad esempio positività di
    # massa, inerzia, dimensioni geometriche e raggio ruota, prima che vengano usati nelle matrici del modello.
    def validate(self) -> None:
        """Check that the derived physical geometry is meaningful.

        The most important structural constraint is `0 < d0 < a`: the
        look-ahead point must stay in front of the chassis center but still
        inside the axle half-wheelbase assumed by the reduced model.
        """
        if self.mass <= 0.0:
            raise ValueError("physical.mass must be positive")
        if self.inertia_z <= 0.0:
            raise ValueError("physical.inertia_z must be positive")
        if self.a <= 0.0 or self.b <= 0.0:
            raise ValueError("physical.a and physical.b must be positive")
        if self.track_half_width <= 0.0:
            raise ValueError("physical.track_half_width must be positive")
        if self.wheel_radius <= 0.0:
            raise ValueError("physical.wheel_radius must be positive")
        if not (0.0 < self.d0 < self.a):
            raise ValueError("physical.d0 must satisfy 0 < d0 < a")


@dataclass(frozen=True)
# Rappresenta i dati grezzi del veicolo letti dal YAML: massa, inerzia, passo, carreggiata e raggio ruota. Da questa
# struttura viene poi costruita la configurazione fisica nelle grandezze effettivamente usate dalle equazioni.
class CaraccioloVehicleConfig:
    """Raw vehicle section as declared in the YAML file."""

    mass: float
    inertia_z: float
    wheelbase: float
    track_width: float
    wheel_radius: float

    # Verifica la coerenza dei dati veicolo letti dal YAML, imponendo valori fisicamente validi per massa, inerzia,
    # passo, carreggiata e raggio ruota.
    def validate(self) -> None:
        """Validate the directly declared rover dimensions and inertia."""
        if self.mass <= 0.0:
            raise ValueError("vehicle.mass must be positive")
        if self.inertia_z <= 0.0:
            raise ValueError("vehicle.inertia_z must be positive")
        if self.wheelbase <= 0.0:
            raise ValueError("vehicle.wheelbase must be positive")
        if self.track_width <= 0.0:
            raise ValueError("vehicle.track_width must be positive")
        if self.wheel_radius <= 0.0:
            raise ValueError("vehicle.wheel_radius must be positive")


@dataclass(frozen=True)
# Contiene i parametri nominali del terreno utilizzati dal modello per i termini resistivi: coefficiente equivalente
# di attrito, resistenza al rotolamento e gravità.
class CaraccioloTerrainNominalConfig:
    """Nominal terrain parameters used by the extended plant variants."""

    terrain_mu: float
    terrain_f_r: float
    gravity: float

    # Verifica che i parametri nominali del terreno siano ammissibili, evitando coefficienti o valori di gravità
    # incompatibili con il modello resistivo.
    def validate(self) -> None:
        """Nominal friction coefficients must be nonnegative."""
        if self.terrain_mu < 0.0:
            raise ValueError("terrain_nominal.terrain_mu must be nonnegative")
        if self.terrain_f_r < 0.0:
            raise ValueError("terrain_nominal.terrain_f_r must be nonnegative")
        if self.gravity <= 0.0:
            raise ValueError("terrain_nominal.gravity must be positive")


@dataclass(frozen=True)
# Raccoglie i parametri scelti per la formulazione del modello, in particolare `d0`, la distanza del punto di
# look-ahead che determina output controllato e pseudovelocità.
class CaraccioloModelingConfig:
    """Modeling choices that do not belong to the rover datasheet itself."""

    d0: float

    # Verifica che i parametri di modellazione, in particolare la distanza `d0`, rispettino i vincoli necessari
    # affinché trasformazioni e output del modello siano ben definiti.
    def validate(self, vehicle: CaraccioloVehicleConfig) -> None:
        """Validate the output-point placement against the rover geometry."""
        if self.d0 <= 0.0:
            raise ValueError("modeling.d0 must be positive")
        if self.d0 >= 0.5 * vehicle.wheelbase:
            raise ValueError("modeling.d0 must stay below the axle half-wheelbase")


@dataclass(frozen=True)
# Contiene guadagni e soglie di validità del feedback linearization: pesi di tracking, limite minimo su eta1, massimo
# ingresso virtuale, soglia sul condizionamento e tolleranza usata quando la velocità di riferimento è prossima a
# zero.
class CaraccioloFLConfig:
    """Parameters for the feedback-linearization tracking branch."""

    ka: tuple[float, float]
    kv: tuple[float, float]
    kp: tuple[float, float]
    eta1_min: float
    max_virtual_input: tuple[float, float]
    max_condition_number: float
    reference_speed_epsilon: float

    # Controlla dimensioni, positività e soglie numeriche dei parametri del feedback linearization, così guadagni,
    # limiti e criteri di validità siano coerenti prima dell'uso.
    def validate(self) -> None:
        """Validate gains and numerical safety thresholds for FL."""
        if self.eta1_min <= 0.0:
            raise ValueError("fl.eta1_min must be positive")
        if any(g <= 0.0 for g in self.ka + self.kv + self.kp):
            raise ValueError("all fl gains must be positive")
        if any(limit <= 0.0 for limit in self.max_virtual_input):
            raise ValueError("fl.max_virtual_input limits must be positive")
        if self.max_condition_number <= 1.0:
            raise ValueError("fl.max_condition_number must be greater than one")
        if self.reference_speed_epsilon <= 0.0:
            raise ValueError("fl.reference_speed_epsilon must be positive")


@dataclass(frozen=True)
# Raggruppa in un unico oggetto la configurazione fisica, quella del terreno, i parametri di modellazione e quelli del
# feedback linearization, fornendo al resto del package una sorgente coerente di parametri.
class CaraccioloConfig:
    """Top-level immutable configuration consumed by the package.

    The object intentionally stores both:

    - the raw user-facing sections (`vehicle`, `terrain_nominal`, `modeling`,
      `fl`);
    - the derived `physical` section used by the equations.
    """

    physical: CaraccioloPhysicalConfig
    vehicle: CaraccioloVehicleConfig
    terrain_nominal: CaraccioloTerrainNominalConfig
    modeling: CaraccioloModelingConfig
    fl: CaraccioloFLConfig

    # Esegue la validazione complessiva delegando i controlli alle singole sottoconfigurazioni, garantendo che
    # l'oggetto finale sia coerente in tutte le sue sezioni.
    def validate(self) -> None:
        """Validate every sub-configuration and their cross-consistency."""
        self.vehicle.validate()
        self.terrain_nominal.validate()
        self.modeling.validate(self.vehicle)
        self.fl.validate()
        self.physical.validate()
        # Guard against silent divergence between the YAML inputs and the
        # physical shorthand used by the mathematical model.
        expected_physical = _build_physical(self.vehicle, self.modeling)
        if expected_physical != self.physical:
            raise ValueError("physical parameters must match the derived vehicle/modeling parameters")


# Restituisce il percorso del file `caracciolo_params.yaml` installato nella directory `share` del package ROS 2,
# usando `ament_index_python` invece di percorsi assoluti.
def default_config_path() -> Path:
    """Return the deterministic path of `caracciolo_params.yaml`.

    The search order mirrors the usual ROS 2 pattern:

    1. installed package share directory;
    2. source-tree fallback for local development.
    """

    filename = "caracciolo_params.yaml"
    try:
        from ament_index_python.packages import get_package_share_directory

        share_path = Path(get_package_share_directory("scout_model_caracciolo")) / "config" / filename
        if share_path.exists():
            return share_path
    except Exception:
        pass

    source_path = Path(__file__).resolve().parents[1] / "config" / filename
    if source_path.exists():
        return source_path
    raise FileNotFoundError(f"unable to locate deterministic config path for {filename!r}")


# Converte i parametri geometrici e inerziali letti dalla sezione `vehicle` nella `CaraccioloPhysicalConfig` usata
# direttamente dalle equazioni, ricavando anche le quantità compatte necessarie al modello.
def _build_physical(
    vehicle: CaraccioloVehicleConfig,
    modeling: CaraccioloModelingConfig,
) -> CaraccioloPhysicalConfig:
    """Derive the compact physical parameterization used by the equations.

    The current Caracciolo model assumes a symmetric wheelbase, so the raw
    total wheelbase is split as:

    - `a = L / 2`
    - `b = L / 2`
    """

    half_wheelbase = 0.5 * float(vehicle.wheelbase)
    return CaraccioloPhysicalConfig(
        mass=float(vehicle.mass),
        inertia_z=float(vehicle.inertia_z),
        a=half_wheelbase,
        b=half_wheelbase,
        track_half_width=0.5 * float(vehicle.track_width),
        wheel_radius=float(vehicle.wheel_radius),
        d0=float(modeling.d0),
    )


# Verifica che una voce del YAML sia effettivamente una mappa/dizionario e solleva un errore esplicito se la struttura
# della configurazione non corrisponde a quella attesa.
def _require_mapping(raw: dict[str, Any], key: str) -> dict[str, Any]:
    """Fetch a required YAML subsection and ensure it is a mapping."""
    if key not in raw:
        raise KeyError(f"missing required mapping section '{key}' in Caracciolo config")
    value = raw[key]
    if not isinstance(value, dict):
        raise KeyError(f"missing required mapping section '{key}' in Caracciolo config")
    return value


# Estrae un singolo parametro numerico da una sezione del YAML, controllando presenza e tipo prima di convertirlo in
# `float`; evita che valori mancanti o non numerici raggiungano il modello.
def _require_number(raw: dict[str, Any], key: str, *, section: str) -> float:
    """Read a required scalar and coerce it to float with a clear error."""
    if key not in raw:
        raise KeyError(f"missing required key '{section}.{key}' in Caracciolo config")
    try:
        return float(raw[key])
    except (TypeError, ValueError) as exc:
        raise ValueError(f"invalid numeric value for '{section}.{key}'") from exc


# Legge dal YAML una sequenza di esattamente due valori numerici e la restituisce come tupla di float; viene usata per
# parametri bidimensionali come guadagni o limiti associati ai due canali del feedback linearization.
def _require_tuple2(raw: dict[str, Any], key: str, *, section: str) -> tuple[float, float]:
    """Read a required 2-entry numeric vector used by the FL branch."""
    if key not in raw:
        raise KeyError(f"missing required key '{section}.{key}' in Caracciolo config")
    values = raw[key]
    if not isinstance(values, (list, tuple)) or len(values) != 2:
        raise ValueError(f"'{section}.{key}' must contain exactly two numeric values")
    return (float(values[0]), float(values[1]))


# Carica il YAML Caracciolo, valida la presenza e il tipo delle sezioni richieste, costruisce le dataclass `vehicle`,
# `terrain`, `modeling` e `feedback_linearization`, deriva la configurazione fisica e restituisce infine una
# `CaraccioloConfig` già validata.
def load_config(path: str | Path | None = None) -> CaraccioloConfig:
    """Load, normalize and validate the Caracciolo YAML configuration."""
    config_path = default_config_path() if path is None else Path(path)
    raw = yaml.safe_load(config_path.read_text(encoding="utf-8"))
    if not isinstance(raw, dict):
        raise ValueError("Caracciolo config must be a YAML mapping")

    # Each top-level section is parsed independently first, then assembled into
    # a single immutable configuration object.
    vehicle_raw = _require_mapping(raw, "vehicle")
    terrain_raw = _require_mapping(raw, "terrain_nominal")
    modeling_raw = _require_mapping(raw, "modeling")
    fl_raw = _require_mapping(raw, "fl")

    vehicle = CaraccioloVehicleConfig(
        mass=_require_number(vehicle_raw, "mass", section="vehicle"),
        inertia_z=_require_number(vehicle_raw, "inertia_z", section="vehicle"),
        wheelbase=_require_number(vehicle_raw, "wheelbase", section="vehicle"),
        track_width=_require_number(vehicle_raw, "track_width", section="vehicle"),
        wheel_radius=_require_number(vehicle_raw, "wheel_radius", section="vehicle"),
    )
    terrain_nominal = CaraccioloTerrainNominalConfig(
        terrain_mu=_require_number(terrain_raw, "terrain_mu", section="terrain_nominal"),
        terrain_f_r=_require_number(terrain_raw, "terrain_f_r", section="terrain_nominal"),
        gravity=_require_number(terrain_raw, "gravity", section="terrain_nominal"),
    )
    modeling = CaraccioloModelingConfig(
        d0=_require_number(modeling_raw, "d0", section="modeling"),
    )
    fl = CaraccioloFLConfig(
        ka=_require_tuple2(fl_raw, "ka", section="fl"),
        kv=_require_tuple2(fl_raw, "kv", section="fl"),
        kp=_require_tuple2(fl_raw, "kp", section="fl"),
        eta1_min=_require_number(fl_raw, "eta1_min", section="fl"),
        max_virtual_input=_require_tuple2(fl_raw, "max_virtual_input", section="fl"),
        max_condition_number=_require_number(fl_raw, "max_condition_number", section="fl"),
        reference_speed_epsilon=_require_number(fl_raw, "reference_speed_epsilon", section="fl"),
    )
    config = CaraccioloConfig(
        physical=_build_physical(vehicle, modeling),
        vehicle=vehicle,
        terrain_nominal=terrain_nominal,
        modeling=modeling,
        fl=fl,
    )
    # Validate only after the full object is assembled so that cross-checks
    # between raw and derived sections can run in one place.
    config.validate()
    return config
