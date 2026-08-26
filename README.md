<div align="center">

# Scout Mini: Nonlinear Modeling, Control, and Structural Analysis

**A reproducible ROS 2 workspace for modeling and controlling a four-wheel skid-steered mobile robot.**

[![ROS 2](https://img.shields.io/badge/ROS%202-Humble-22314E?logo=ros&logoColor=white)](https://docs.ros.org/en/humble/)
[![Ubuntu](https://img.shields.io/badge/Ubuntu-22.04-E95420?logo=ubuntu&logoColor=white)](https://releases.ubuntu.com/22.04/)
[![Python](https://img.shields.io/badge/Python-3.10%2B-3776AB?logo=python&logoColor=white)](https://www.python.org/)
[![Status](https://img.shields.io/badge/status-academic%20research-orange)](#scope-and-modeling-notes)

Posture regulation · trajectory tracking · path following · nonlinear control · adaptive control · structural analysis

</div>

---

## Overview

This repository contains the final simulation code used to study the **Scout Mini** mobile robot through three complementary models:

| Model | Main role | Implemented topics |
|---|---|---|
| **Unicycle** | Baseline nonlinear mobile-robot model | Kinematic control, dynamic control, path following, trajectory tracking, posture regulation, adaptive control |
| **Caracciolo** | Reduced dynamic model for a four-wheel differentially driven robot | Operational nonholonomic constraint, dynamic feedback linearization, computed torque, backstepping, adaptive backstepping |
| **Trojnacki** | Wheel-by-wheel skid-steer model with electrical drives | Longitudinal/lateral slip, Dugoff tire forces, Newton–Euler dynamics, drive dynamics, computed torque, backstepping, adaptive backstepping |

The workspace also performs **nonlinear structural analysis**—accessibility, controllability and observability—and automatically regenerates the figures and numerical data used in the project presentation.

### Representative results

| Unicycle | Caracciolo | Trojnacki |
|---|---|---|
| <img src="docs/images/unicycle_path_following.png" alt="Unicycle path following and trajectory tracking" width="100%"> | <img src="docs/images/caracciolo_adaptive_tracking.png" alt="Caracciolo adaptive trajectory tracking from a distant initial condition" width="100%"> | <img src="docs/images/trojnacki_backstepping.png" alt="Trojnacki backstepping for posture, trajectory tracking and path following" width="100%"> |
| Kinematic CLF and exact/approximate linearization comparisons | Adaptive backstepping with finite excitation and parameter convergence | Nominal backstepping with autonomous trajectory/path attachment |

---

## Main features

- **Three modeling levels** for the same mobile-robot control problem.
- **Posture control, trajectory tracking and path following**, including distant initial conditions and autonomous attachment to a moving reference or geometric path.
- **Computed torque, backstepping and adaptive backstepping** derived from nonlinear control and Lyapunov arguments.
- **Dynamic feedback linearization** for the Caracciolo model.
- **Electrical mismatch experiments** for the Trojnacki drive model.
- **Finite-excitation composite adaptation** for parameter convergence in the Caracciolo and Trojnacki adaptive experiments.
- **Automatically computed structural properties**; ranks and conclusions are not hard-coded in the report.
- **Reproducible figure generation**, including the final cross-plant comparison.

---

## Software architecture

```mermaid
flowchart LR
    S[Scenarios and references] --> C[Controllers]
    C --> U[Unicycle model]
    C --> CA[Caracciolo model]
    C --> TC[Trojnacki control model]

    U --> E[Simulation campaigns]
    CA --> E
    TC --> E
    E --> F[Figures and metrics]

    U --> A[Structural analysis]
    CA --> A
    TP[Trojnacki physical plant] --> A
    A --> J[JSON results]
    J --> R[Markdown report]
```

A deliberate distinction is maintained in the Trojnacki branch:

- `plant.py` is the **physics-oriented model** used for wheel–ground interaction and structural analysis. It includes wheel slip, Dugoff tire forces, Newton–Euler body dynamics and electrical drives.
- `control_model.py` is the **smooth nominal model** used for rigorous controller synthesis and nominal closed-loop simulations. It preserves the cascade

  ```text
  voltage -> current -> motor torque -> wheel motion -> body velocity -> pose
  ```

This separation avoids claiming a global exact inversion of the full nonsmooth tire-contact model.

---

## Repository layout

```text
.
├── run_all.sh
├── run_uniciclo.sh
├── run_caracciolo.sh
├── run_trojnacki.sh
├── run_structural_analysis.sh
├── final_comparison.sh
├── docs/
│   └── images/
└── ros2_ws/
    ├── src/
    │   ├── uniciclo/
    │   ├── scout_model_caracciolo/
    │   ├── scout_model_trojnacki/
    │   ├── scout_controllers/
    │   ├── scout_scenarios/
    │   ├── scout_structural_analysis/
    │   └── scout_experiments/
```

### ROS 2 packages

| Package | Purpose |
|---|---|
| `uniciclo` | Unicycle models, controllers, simulations and presentation figures |
| `scout_model_caracciolo` | Reduced constrained Caracciolo dynamics and model bridges |
| `scout_model_trojnacki` | Physical and control-oriented Trojnacki models |
| `scout_controllers` | Caracciolo and Trojnacki control laws |
| `scout_scenarios` | Posture, trajectory and path references |
| `scout_structural_analysis` | ROS 2 nodes for accessibility, controllability and observability analyses |
| `scout_experiments` | Simulation campaigns, plots, metrics and final cross-plant comparison |

---

## Requirements

The project was developed for:

- Ubuntu 22.04
- ROS 2 Humble
- Python 3.10 or newer
- `colcon`
- NumPy, SciPy, Matplotlib and PyYAML

Install the ROS package dependencies with `rosdep`:

```bash
source /opt/ros/humble/setup.bash
cd ros2_ws
rosdep install --from-paths src --ignore-src -r -y
```

---

## Quick start

From the repository root:

```bash
source /opt/ros/humble/setup.bash

cd ros2_ws
colcon build --symlink-install
source install/setup.bash
cd ..

./run_all.sh
```

The scripts intentionally do **not** source ROS automatically. This keeps the active ROS environment explicit and avoids silently mixing workspaces.

### Run one branch only

```bash
./run_uniciclo.sh
./run_caracciolo.sh
./run_trojnacki.sh
./run_structural_analysis.sh
./final_comparison.sh
```

An optional output directory can be passed to the three figure-generation scripts:

```bash
./run_trojnacki.sh /path/to/output/figs
```

---

## Generated outputs

`run_all.sh` removes the previous `results/` directory and recreates the complete campaign:

```text
results/
├── figs/
│   ├── ...                     # Figures from the three model campaigns
│   ├── final_comparison.png
│   └── final_comparison_metrics.json
├── structural/
│   ├── uniciclo.json
│   ├── caracciolo.json
│   └── trojnacki.json
└── analisi_strutturale.md
```

The figure campaigns include nominal and mismatched cases, tracking errors, control inputs, adaptive estimates, information-gramian diagnostics and model-limit illustrations.

---

## Controllers and experiments

### Unicycle

The unicycle branch provides a compact baseline for the full project.

**Kinematic control**

- approximate linearization;
- control-Lyapunov-function path/trajectory control;
- exact feedback linearization through a look-ahead point;
- polar posture regulation.

**Dynamic control**

- independent-channel PD;
- computed torque;
- backstepping;
- adaptive backstepping.

The campaign also includes model-mismatch experiments and illustrations of the limitations of applying an ideal unicycle abstraction to a skid-steered vehicle.

### Caracciolo model

The constrained dynamics are reduced through the operational nonholonomic constraint introduced in the reference paper. The implemented controllers are:

- joint-space PD;
- computed torque;
- backstepping;
- adaptive backstepping;
- dynamic feedback linearization of the look-ahead output.

The adaptive experiment estimates the reduced parameter vector

```text
[mass, yaw inertia, lateral-friction coefficient, rolling-resistance coefficient]
```

using a Lyapunov-gradient term completed by a finite-excitation composite term. Parameter convergence is enabled only after the accumulated information matrix becomes sufficiently informative.

### Trojnacki model

The physical plant includes:

- four individual wheels;
- longitudinal slip ratios and lateral slip angles;
- combined-slip Dugoff tire forces;
- Newton–Euler planar dynamics;
- wheel rotational dynamics;
- DC-motor electrical dynamics.

The control-oriented branch implements:

1. **Computed torque** with analytical feedforward terms and an exact nominal wheel-error equation.
2. **Backstepping** through pose, body velocity, generalized current and the wheel null-space mode.
3. **Adaptive backstepping** for uncertain electrical resistance and back-EMF/gear parameters, with an optional composite finite-excitation term for parameter convergence.

The electrical-mismatch campaign is explicit and reproducible:

```text
R:       0.3170 -> 0.41844 ohm   (+32%)
k_e n_d: 1.5953 -> 1.308146      (-18%)
```

The timed figure-eight reference supplies analytical pose, velocity, acceleration and jerk. Path following uses a continuous local projection so that the projector does not jump between branches at the self-intersection.

---


## Final cross-plant comparison

The last experiment compares the **Unicycle computed-torque controller** and the **Caracciolo computed-torque controller** on the same physical Trojnacki plant. The purpose is to evaluate how the model used inside computed torque affects tracking when both controllers act on the same skid-steer vehicle dynamics.

The shared Scout Mini physical values are already stored in the model configuration/source files:

```text
m   = 20.0 kg
Iz  = 1.29101944 kg m^2
L   = 0.452 m
W   = 0.450 m
r   = 0.0875 m
```

Caracciolo reads these values from `caracciolo_params.yaml`, Trojnacki from `trojnacki_parameters.yaml`, while the Unicycle branch stores the same values in `uniciclo/model.py`. Model-specific parameters remain unchanged.

For the comparison, both computed-torque controllers use the same reference, the same Trojnacki physical plant and the same DC-drive model. The experiment includes **trajectory tracking** and **circular path following**.

Run only the final comparison with:

```bash
./final_comparison.sh
```

`run_all.sh` executes the three model campaigns, the structural analysis and this final comparison in sequence.

---

## Structural analysis

Each model has a dedicated ROS 2 analysis node. The nodes write numerical results to JSON; an aggregator then produces the final Markdown report.

| Model | Analysis performed |
|---|---|
| Unicycle | Input vector fields, Lie brackets, Chow accessibility test and observability codistribution |
| Caracciolo | Lie brackets of the extended model, reachability of the variational system and Lie derivatives of the outputs |
| Trojnacki | Numerical Lie brackets of the 14-state physical plant, trim computation from the plant equations, LTV variational analysis and observability codistribution |

The generated report carefully distinguishes between properties that are proved and conclusions that are only supported by sufficient local tests.

---

## Configuration

Physical parameters, controller gains and reference definitions are stored in the model source/configuration files:

```text
ros2_ws/src/uniciclo/uniciclo/model.py
ros2_ws/src/scout_model_caracciolo/config/caracciolo_params.yaml
ros2_ws/src/scout_model_trojnacki/config/trojnacki_parameters.yaml
ros2_ws/src/scout_controllers/config/controller_gains_caracciolo.yaml
ros2_ws/src/scout_scenarios/config/
```

The scenario directory contains the posture, circle, figure-eight, path-following and persistently exciting references used by the simulations.

---

## Scope and modeling notes

This is an **academic simulation and analysis workspace**, not a production robot driver.

- Shared Scout Mini physical parameters are aligned before the final comparison. Model-specific parameters remain distinct; direct quantitative comparisons are made only in the explicitly defined common-plant experiment.
- Numerical regularizations are used near zero velocities, sign changes and tire-model singularities. They are engineering safeguards and are kept separate from the theoretical controller derivations.
- Parameter-estimate convergence requires sufficient excitation. Tracking convergence alone does not imply convergence to the true physical parameters.
- The complete Trojnacki tire-contact plant is used for physics and structural analysis; the smooth control model is used for nominal inversion-based synthesis.

---

## References

1. A. Bicchi, *Controllo dei Robot (Fondamenti di Automatica — Parte IV)*, 10 November 2025.
2. L. Caracciolo, A. De Luca and S. Iannitti, “Trajectory Tracking Control of a Four-Wheel Differentially Driven Mobile Robot,” *Proceedings of the 1999 IEEE International Conference on Robotics and Automation*, 1999.
3. M. Trojnacki, “Tracking Control of a Four-Wheeled Skid-Steered Robot with Slip Compensation and Application of the Drive Unit Model,” *Electronics*, vol. 14, no. 3, art. 444, 2025. DOI: `10.3390/electronics14030444`.

---

## Acknowledgment

This repository was developed as part of a nonlinear modeling and control study of the Scout Mini skid-steered mobile robot, with an emphasis on transparent mathematical derivations, reproducible numerical experiments and consistency between theory, implementation and presentation results.

## License

Copyright (c) 2026 Alexandru Mina Amariei Cojocaru. All rights reserved.  
No license is granted for use, copying, modification, or distribution without prior written permission.
