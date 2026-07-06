# Scout Rover Control and Analysis Workspace

This repository contains a ROS 2 workspace for simulation, structural analysis,
controller evaluation, and experiment reporting for a skid-steer Scout rover.
It includes two main modeling branches:

- `Caracciolo`: a control-oriented skid-steer model used for structural studies,
  controller evaluation, identification reports, and integrated analysis.
- `Trojnacki`: a model family used for controller benchmarking, structural
  analysis, identifiability studies, and robustness evaluation.

The repository is organized around reproducible experiment pipelines. The main
entry points are the shell scripts in the repository root, which regenerate the
analysis artifacts under `ros2_ws/analysis_out/`.

## Repository Structure

- `ros2_ws/src/scout_model_caracciolo/`
  Control-oriented Caracciolo rover model and related utilities.
- `ros2_ws/src/scout_model_trojnacki/`
  Trojnacki model implementation, open-loop diagnostics, and plant checks.
- `ros2_ws/src/scout_controllers/`
  Controller implementations and gain configurations for both branches.
- `ros2_ws/src/scout_structural_analysis/`
  Structural-analysis tools such as accessibility, observability, and
  identifiability studies.
- `ros2_ws/src/scout_experiments/`
  Report generators, closed-loop simulation pipelines, and experiment runners.
- `ros2_ws/src/scout_scenarios/`
  Scenario and trajectory definitions used by the simulations.
- `ros2_ws/src/scout_interfaces/`
  Custom ROS 2 messages shared across the workspace.
- `Datasheets_and_papers/`
  Reference papers and hardware documentation used during the project.
- `reports_presentation/`
  Presentation and report PDFs.
- `caracciolo.sh`, `trojnacki_structural.sh`, `trojnacki_controllori.sh`,
  `run_all_experiments.sh`
  Top-level launch scripts for the main reproducible pipelines.

## Prerequisites

- Ubuntu with ROS 2 Humble available at `/opt/ros/humble`
- A built workspace with `ros2_ws/install/setup.bash` present
- Standard Python/ROS dependencies required by the packages in `ros2_ws/src`

Build the workspace once before running the pipelines:

```bash
cd ros2_ws
colcon build
cd ..
```

All launch commands below are intended to be run from the repository root.

## Running the Simulations and Pipelines

### 1. Full Caracciolo pipeline

Runs the complete Caracciolo branch, including structural reports, figures,
nominal controller reports, structural experiment reports, integrated reports,
identification reports, and real-rover report generation.

```bash
./caracciolo.sh
```

Main outputs are written under:

```text
ros2_ws/analysis_out/structural/Caracciolo
ros2_ws/analysis_out/controllers/caracciolo
ros2_ws/analysis_out/identification/caracciolo
ros2_ws/analysis_out/real_rover/caracciolo
ros2_ws/analysis_out/real_rover_identification/caracciolo
```

### 2. Trojnacki structural-analysis pipeline

Generates Trojnacki structural-analysis artifacts such as local
identifiability prechecks, accessibility studies, observability results, and
summary figures.

```bash
./trojnacki_structural.sh
```

Outputs are written under:

```text
ros2_ws/analysis_out/structural/trojnacki
```

### 3. Trojnacki controller / identification / robustness pipeline

Runs the Trojnacki closed-loop controller reports, adaptive identification
report, PC1 and PC2 sweeps, robustness study, and optionally the integrated
structural-control bridge report if the structural artifacts already exist.

```bash
./trojnacki_controllori.sh
```

This script expects the Trojnacki gain file at:

```text
ros2_ws/src/scout_controllers/config/controller_gains_trojnacki.yaml
```

Main outputs are written under:

```text
ros2_ws/analysis_out/controllers/trojnacki
ros2_ws/analysis_out/identification/trojnacki
```

### 4. Full project pipeline

Runs the master orchestration script for the repository. By default it launches:

1. `caracciolo.sh`
2. Trojnacki model diagnostics
3. `trojnacki_structural.sh`
4. `trojnacki_controllori.sh`

```bash
./run_all_experiments.sh
```

You can disable stages with environment flags:

```bash
RUN_CARACCIOLO=0 ./run_all_experiments.sh
RUN_TROJNACKI_MODEL_DIAGNOSTICS=0 ./run_all_experiments.sh
RUN_TROJNACKI_STRUCTURAL=0 ./run_all_experiments.sh
RUN_TROJNACKI_CONTROLLERS=0 ./run_all_experiments.sh
```

The master script also runs the Trojnacki model-diagnostic scripts and stores
their outputs under:

```text
ros2_ws/analysis_out/model_diagnostics/trojnacki
```

## Output Layout

Generated artifacts are collected under:

```text
ros2_ws/analysis_out/
```

The directory tree is grouped by analysis family, for example:

- `structural/`
- `controllers/`
- `identification/`
- `real_rover/`
- `real_rover_identification/`
- `model_diagnostics/`

## Notes

- The top-level shell scripts source both `/opt/ros/humble/setup.bash` and
  `ros2_ws/install/setup.bash` automatically.
- `trojnacki_controllori.sh` can run on its own, but its final
  structural-control bridge report is only generated when the structural files
  from `trojnacki_structural.sh` are already available.
- `run_all_experiments.sh` is the easiest way to regenerate the full artifact
  tree in the intended order.
