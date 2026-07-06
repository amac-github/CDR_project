# Copyright (c) 2026 Alexandru Mina Amariei Cojocaru. All rights reserved.
# No license is granted for use, copying, modification, or distribution without prior written permission.

from __future__ import annotations

"""Figure/report generator for the Caracciolo PC2 identifiability milestone.

This script is a pure post-processing layer: it reads the official JSON reports
produced by the PC2 pipeline and turns them into a small, reproducible set of
summary figures. No structural analysis is recomputed here.
"""

import argparse
import json
from pathlib import Path
from typing import Any

import matplotlib
import numpy as np

matplotlib.use('Agg', force=True)

import matplotlib.pyplot as plt
from matplotlib.ticker import ScalarFormatter


# Canonical local-precheck cases used across the PC2 milestone reports.
CASE_NAMES = [
    'rest_passive',
    'straight_passive',
    'straight_active',
    'turn_passive',
    'turn_active',
]



def _load_json(path: Path) -> dict[str, Any]:
    """Load one JSON report file produced by the structural-analysis pipeline."""
    return json.loads(path.read_text(encoding='utf-8'))



def _ensure_dir(path: Path) -> Path:
    """Create the output directory if needed and return it."""
    path.mkdir(parents=True, exist_ok=True)
    return path



def _save_figure(fig: plt.Figure, out_path: Path) -> None:
    """Save a Matplotlib figure and close it immediately afterwards."""
    fig.savefig(out_path, dpi=160, bbox_inches='tight')
    plt.close(fig)



def _scenario_colors(names: list[str]) -> dict[str, Any]:
    """Assign stable colors to scenario names within one plotting session."""
    cmap = plt.get_cmap('tab10')
    return {name: cmap(idx % 10) for idx, name in enumerate(names)}



def _safe_positive(values: list[float] | np.ndarray, floor: float = 1.0e-16) -> np.ndarray:
    """Clamp values to a positive floor so they can be shown on log axes."""
    arr = np.asarray(values, dtype=float)
    arr = np.nan_to_num(arr, nan=floor, posinf=floor, neginf=floor)
    return np.maximum(arr, floor)



def _multiline_labels(names: list[str]) -> list[str]:
    """Turn scenario identifiers into compact multi-line tick labels."""
    return [name.replace('_', '\n') for name in names]



def _parameter_labels(report: dict[str, Any]) -> list[str]:
    """Extract parameter labels from a report block."""
    return [str(name) for name in report.get('parameter_group', [])]


def _prepend_initial_sample(
    times: np.ndarray,
    values: np.ndarray,
    initial_value: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    """Prepend an initial sample at ``t = 0`` when a progression starts later."""
    if times.size == 0:
        return np.asarray([0.0], dtype=float), np.asarray([initial_value], dtype=float)
    if times[0] <= 0.0:
        return times, values
    return (
        np.concatenate([np.asarray([0.0], dtype=float), times], axis=0),
        np.concatenate([np.asarray([initial_value], dtype=float), values], axis=0),
    )



def _plot_local_precheck(local_data: dict[str, Any], out_dir: Path, prefix: str) -> str:
    """Plot the local PC2 precheck ranks over the canonical operating-point cases."""
    structural = [float(local_data[name]['structural_nonlinear_parameter_rank']) for name in CASE_NAMES]
    regressor = [float(local_data[name]['regressor_rank']) for name in CASE_NAMES]
    active_rank = float(local_data['active_window']['rank'])
    param_dim = max(1, len(local_data.get('parameter_group', [])))

    x = np.arange(len(CASE_NAMES), dtype=float)
    width = 0.35
    fig, ax = plt.subplots(figsize=(11, 5))
    ax.bar(x - width / 2.0, structural, width=width, label='Structural parameter rank')
    ax.bar(x + width / 2.0, regressor, width=width, label='Local regressor rank')
    ax.axhline(active_rank, color='black', linestyle='--', linewidth=1.2, label=f'Active window rank = {active_rank:.0f}')
    ax.set_xticks(x)
    ax.set_xticklabels(_multiline_labels(CASE_NAMES))
    ax.set_ylim(0.0, float(param_dim) + 0.2)
    ax.set_ylabel('Rank')
    ax.set_title(f"Caracciolo {local_data['parameter_group_name']} Local Precheck")
    ax.grid(True, axis='y', alpha=0.3)
    ax.legend(loc='upper left')

    out_path = out_dir / f'{prefix}_00_local_precheck_summary.png'
    _save_figure(fig, out_path)
    return out_path.name



def _plot_progressions(
    excitation_data: dict[str, Any],
    out_dir: Path,
    prefix: str,
    *,
    quantity_key: str,
    quantity_label: str,
    filename_suffix: str,
    use_log_scale: bool = False,
) -> str:
    """Plot one excitation metric over time for cumulative and sliding windows."""
    scenarios = excitation_data['scenarios']
    scenario_names = list(scenarios.keys())
    colors = _scenario_colors(scenario_names)
    all_times: list[float] = []

    # Each metric is shown twice: cumulative windows summarize how information
    # accumulates from the start, while sliding windows show local excitation quality.
    fig, axes = plt.subplots(2, 1, figsize=(11, 8), sharex=True)
    for mode, ax in [('cumulative', axes[0]), ('sliding', axes[1])]:
        for name in scenario_names:
            block = scenarios[name].get(mode)
            if block is None:
                continue
            times = np.asarray(block['times'], dtype=float)
            values = np.asarray(block[quantity_key], dtype=float)
            if times.size:
                all_times.extend(times.tolist())
            if use_log_scale:
                ax.step(times, _safe_positive(values), where='post', label=name, color=colors[name], linewidth=2.0)
                ax.set_yscale('log')
            else:
                ax.step(times, values, where='post', label=name, color=colors[name], linewidth=2.0)
        ax.set_title(f'{quantity_label} - {mode}')
        ax.set_ylabel(quantity_label)
        ax.grid(True, alpha=0.3)
    if all_times:
        xmin = min(0.0, float(np.min(all_times)))
        xmax = float(np.max(all_times))
        axes[-1].set_xlim(xmin, xmax)
    axes[-1].set_xlabel('Time [s]')
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc='upper center', ncol=3, frameon=False)
    fig.tight_layout(rect=(0.0, 0.0, 1.0, 0.94))

    out_path = out_dir / f'{prefix}_{filename_suffix}.png'
    _save_figure(fig, out_path)
    return out_path.name



def _plot_excitation_summary(excitation_data: dict[str, Any], out_dir: Path, prefix: str) -> str:
    """Plot final cumulative excitation scores scenario by scenario."""
    scenarios = excitation_data['scenarios']
    scenario_names = list(scenarios.keys())
    x = np.arange(len(scenario_names), dtype=float)
    param_dim = max(1, len(excitation_data.get('parameter_group', [])))

    final_rank = [float(scenarios[name]['cumulative']['final_rank']) for name in scenario_names]
    sigma_min = [float(scenarios[name]['cumulative']['final_metrics']['sigma_min']) for name in scenario_names]
    lambda_min = [float(scenarios[name]['cumulative']['final_metrics']['lambda_min']) for name in scenario_names]

    fig, axes = plt.subplots(1, 3, figsize=(15, 4.5))
    axes[0].bar(x, final_rank)
    axes[0].set_title('Final cumulative rank')
    axes[0].set_ylabel('Rank')
    axes[0].set_ylim(0.0, float(param_dim) + 0.2)
    axes[0].grid(True, axis='y', alpha=0.3)

    axes[1].bar(x, _safe_positive(sigma_min))
    axes[1].set_title('Final cumulative sigma_min')
    axes[1].set_yscale('log')
    axes[1].grid(True, axis='y', alpha=0.3)

    axes[2].bar(x, _safe_positive(lambda_min))
    axes[2].set_title('Final cumulative lambda_min')
    axes[2].set_yscale('log')
    axes[2].grid(True, axis='y', alpha=0.3)

    for ax in axes:
        ax.set_xticks(x)
        ax.set_xticklabels(_multiline_labels(scenario_names))

    fig.suptitle(f"Caracciolo {excitation_data['parameter_group_name']} Excitation Summary")
    fig.tight_layout()

    out_path = out_dir / f'{prefix}_13_excitation_final_summary.png'
    _save_figure(fig, out_path)
    return out_path.name



def _plot_boundedness_summary(excitation_data: dict[str, Any], out_dir: Path, prefix: str) -> str:
    """Plot simple boundedness indicators for each excitation scenario."""
    scenarios = excitation_data['scenarios']
    scenario_names = list(scenarios.keys())
    x = np.arange(len(scenario_names), dtype=float)

    eta1_abs_max = [float(scenarios[name]['boundedness']['eta1_abs_max']) for name in scenario_names]
    eta2_abs_max = [float(scenarios[name]['boundedness']['eta2_abs_max']) for name in scenario_names]
    torque_abs_max = [float(scenarios[name]['boundedness']['torque_abs_max']) for name in scenario_names]

    fig, axes = plt.subplots(1, 3, figsize=(15, 4.5))
    for ax, values, title in zip(
        axes,
        [eta1_abs_max, eta2_abs_max, torque_abs_max],
        ['eta1 abs max', 'eta2 abs max', 'Torque abs max'],
        strict=True,
    ):
        ax.bar(x, _safe_positive(values))
        ax.set_title(title)
        ax.set_yscale('log')
        ax.grid(True, axis='y', alpha=0.3)
        ax.set_xticks(x)
        ax.set_xticklabels(_multiline_labels(scenario_names))

    fig.suptitle(f"Caracciolo {excitation_data['parameter_group_name']} Rollout Boundedness Summary")
    fig.tight_layout()

    out_path = out_dir / f'{prefix}_14_boundedness_summary.png'
    _save_figure(fig, out_path)
    return out_path.name



def _plot_valid_window_fraction(excitation_data: dict[str, Any], out_dir: Path, prefix: str) -> str:
    """Plot the fraction of PC2 intervals that pass the mode-validity filter."""
    scenarios = excitation_data['scenarios']
    scenario_names = list(scenarios.keys())
    x = np.arange(len(scenario_names), dtype=float)
    fractions = [float(scenarios[name]['row_validity_summary']['accepted_fraction']) for name in scenario_names]

    fig, ax = plt.subplots(figsize=(10, 4.8))
    ax.bar(x, fractions)
    ax.set_xticks(x)
    ax.set_xticklabels(_multiline_labels(scenario_names))
    ax.set_ylim(0.0, 1.05)
    ax.set_ylabel('Accepted interval fraction')
    ax.set_title(f"Caracciolo {excitation_data['parameter_group_name']} Valid Window Fraction")
    ax.grid(True, axis='y', alpha=0.3)

    out_path = out_dir / f'{prefix}_15_valid_window_fraction.png'
    _save_figure(fig, out_path)
    return out_path.name



def _plot_theta_progressions(validation_data: dict[str, Any], out_dir: Path, prefix: str) -> str:
    """Plot the estimator-parameter progression for each terrain parameter."""
    scenarios = validation_data['scenarios']
    scenario_names = list(scenarios.keys())
    colors = _scenario_colors(scenario_names)
    theta_true = np.asarray(validation_data['theta_true'], dtype=float)
    param_labels = _parameter_labels(validation_data)
    param_dim = max(1, len(param_labels))

    fig, axes = plt.subplots(param_dim, 1, figsize=(11, 4.2 * param_dim), sharex=True)
    if param_dim == 1:
        axes = [axes]
    for idx, ax in enumerate(axes):
        ax.axhline(
            theta_true[idx],
            color='black',
            linestyle='--',
            linewidth=1.2,
            alpha=0.75,
            zorder=1,
            label=f"true {param_labels[idx]}",
        )
        for name in scenario_names:
            case = scenarios[name]
            times = np.asarray(case['cumulative']['times'], dtype=float)
            theta = np.asarray(case['theta_progression'], dtype=float)
            if theta.size == 0:
                continue
            theta_init = np.asarray(case.get('theta_init', validation_data.get('theta_init', theta[0])), dtype=float)
            times, theta = _prepend_initial_sample(times, theta, theta_init)
            ax.step(
                times,
                theta[:, idx],
                where='post',
                label=name,
                color=colors[name],
                linewidth=2.2,
                zorder=3,
            )
        ax.set_title(f'Estimator progression - {param_labels[idx]}')
        ax.set_ylabel(param_labels[idx])
        ax.grid(True, alpha=0.3)
        formatter = ScalarFormatter(useOffset=False)
        formatter.set_scientific(False)
        ax.yaxis.set_major_formatter(formatter)
        if scenario_names:
            time_blocks = [
                np.asarray(scenarios[name]['cumulative']['times'], dtype=float)
                for name in scenario_names
                if scenarios[name].get('cumulative')
            ]
            if time_blocks:
                all_times = np.concatenate([block for block in time_blocks if block.size > 0], axis=0)
                if all_times.size > 0:
                    ax.set_xlim(min(0.0, float(np.min(all_times))), float(np.max(all_times)))
        # If a parameter barely moves, expand the y-limits manually so the
        # progression is still readable instead of collapsing into a flat line.
        value_blocks = []
        for name in scenario_names:
            theta = np.asarray(scenarios[name].get('theta_progression', []), dtype=float)
            if theta.size == 0:
                continue
            theta_init = np.asarray(scenarios[name].get('theta_init', validation_data.get('theta_init', theta[0])), dtype=float)
            theta = np.concatenate([theta_init[None, :], theta], axis=0)
            value_blocks.append(theta[:, idx])
        if value_blocks:
            values = np.concatenate(value_blocks, axis=0)
            ymin = float(np.min(values))
            ymax = float(np.max(values))
            span = ymax - ymin
            if span < 1.0e-8:
                center = float(theta_true[idx])
                pad = max(1.0e-3, 0.05 * max(abs(center), 1.0))
                ax.set_ylim(center - pad, center + pad)

    axes[-1].set_xlabel('Time [s]')
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc='upper center', ncol=3, frameon=False)
    fig.suptitle(
        f"Caracciolo {validation_data['parameter_group_name']} Nominal Exact-Model Estimator Progressions"
    )
    fig.tight_layout(rect=(0.0, 0.0, 1.0, 0.94))

    out_path = out_dir / f'{prefix}_20_estimator_theta_progressions.png'
    _save_figure(fig, out_path)
    return out_path.name



def _plot_error_progression(validation_data: dict[str, Any], out_dir: Path, prefix: str) -> str:
    """Plot the norm of the parameter-estimation error over time."""
    scenarios = validation_data['scenarios']
    scenario_names = list(scenarios.keys())
    colors = _scenario_colors(scenario_names)

    fig, ax = plt.subplots(figsize=(11, 5.5))
    all_times: list[float] = []
    for name in scenario_names:
        case = scenarios[name]
        times = np.asarray(case['cumulative']['times'], dtype=float)
        errors = np.asarray(case['error_progression'], dtype=float)
        if errors.size == 0:
            continue
        theta_init = np.asarray(case.get('theta_init', validation_data.get('theta_init')), dtype=float)
        theta_true = np.asarray(case.get('theta_true', validation_data.get('theta_true')), dtype=float)
        initial_error = theta_init - theta_true
        times, errors = _prepend_initial_sample(times, errors, initial_error)
        if times.size:
            all_times.extend(times.tolist())
        error_norm = np.linalg.norm(errors, axis=1)
        ax.step(times, _safe_positive(error_norm), where='post', label=name, color=colors[name], linewidth=2.0)
    ax.set_yscale('log')
    ax.set_title('Nominal exact-model estimator error norm progression')
    ax.set_xlabel('Time [s]')
    ax.set_ylabel(r'$||\hat{\theta} - \theta^\star||$')
    ax.grid(True, alpha=0.3)
    ax.legend(loc='upper right')
    if all_times:
        ax.set_xlim(min(0.0, float(np.min(all_times))), float(np.max(all_times)))

    out_path = out_dir / f'{prefix}_21_estimator_error_norm.png'
    _save_figure(fig, out_path)
    return out_path.name



def _plot_validation_summary(validation_data: dict[str, Any], out_dir: Path, prefix: str) -> str:
    """Plot final validation success indicators for the PC2 estimator study."""
    scenarios = validation_data['scenarios']
    scenario_names = list(scenarios.keys())
    x = np.arange(len(scenario_names), dtype=float)

    final_error_norm = [float(scenarios[name]['final_error_norm']) for name in scenario_names]
    converged = [1.0 if bool(scenarios[name]['converged_10pct']) else 0.0 for name in scenario_names]

    fig, axes = plt.subplots(1, 2, figsize=(12, 4.5))
    axes[0].bar(x, _safe_positive(final_error_norm))
    axes[0].set_title('Final parameter error norm')
    axes[0].set_yscale('log')
    axes[0].grid(True, axis='y', alpha=0.3)

    axes[1].bar(x, converged)
    axes[1].set_title('Converged within 10%')
    axes[1].set_ylim(0.0, 1.2)
    axes[1].set_yticks([0.0, 1.0])
    axes[1].grid(True, axis='y', alpha=0.3)

    for ax in axes:
        ax.set_xticks(x)
        ax.set_xticklabels(_multiline_labels(scenario_names))

    fig.suptitle(
        f"Caracciolo {validation_data['parameter_group_name']} Estimator Validation Summary (nominal exact-model)"
    )
    fig.tight_layout()

    out_path = out_dir / f'{prefix}_22_estimator_final_summary.png'
    _save_figure(fig, out_path)
    return out_path.name



def generate_caracciolo_pc2_plots(
    *,
    local_precheck_path: Path,
    excitation_path: Path,
    estimator_validation_path: Path,
    out_root: Path,
    prefix: str = 'caracciolo_identifiability_PC2',
) -> dict[str, Any]:
    """Generate the full PC2 figure set and return a manifest dictionary."""
    out_dir = _ensure_dir(out_root)
    local_data = _load_json(local_precheck_path)
    excitation_data = _load_json(excitation_path)
    validation_data = _load_json(estimator_validation_path)

    # The generated files are ordered to mirror the narrative of the milestone:
    # local precheck -> excitation study -> estimator validation.
    generated_files = [
        _plot_local_precheck(local_data, out_dir, prefix),
        _plot_progressions(excitation_data, out_dir, prefix, quantity_key='rank_progression', quantity_label='Rank', filename_suffix='10_excitation_rank_progressions', use_log_scale=False),
        _plot_progressions(excitation_data, out_dir, prefix, quantity_key='sigma_min_progression', quantity_label='sigma_min', filename_suffix='11_excitation_sigma_progressions', use_log_scale=True),
        _plot_progressions(excitation_data, out_dir, prefix, quantity_key='lambda_min_progression', quantity_label='lambda_min', filename_suffix='12_excitation_lambda_progressions', use_log_scale=True),
        _plot_excitation_summary(excitation_data, out_dir, prefix),
        _plot_boundedness_summary(excitation_data, out_dir, prefix),
        _plot_valid_window_fraction(excitation_data, out_dir, prefix),
        _plot_theta_progressions(validation_data, out_dir, prefix),
        _plot_error_progression(validation_data, out_dir, prefix),
        _plot_validation_summary(validation_data, out_dir, prefix),
    ]

    manifest = {
        'analysis_scope': 'Caracciolo PC2 figure report',
        'local_precheck_path': str(local_precheck_path),
        'excitation_path': str(excitation_path),
        'estimator_validation_path': str(estimator_validation_path),
        'out_root': str(out_dir),
        'generated_files': generated_files,
    }
    manifest_path = out_dir / f'{prefix}_manifest.json'
    manifest_path.write_text(json.dumps(manifest, indent=2), encoding='utf-8')
    return manifest



def build_arg_parser() -> argparse.ArgumentParser:
    """Build the CLI parser for the standalone PC2 plot-report script."""
    parser = argparse.ArgumentParser(description='Generate Caracciolo PC2 identifiability milestone figures from the official JSON reports.')
    parser.add_argument('--local-precheck', required=True)
    parser.add_argument('--excitation', required=True)
    parser.add_argument('--estimator-validation', required=True)
    parser.add_argument('--out-root', required=True)
    parser.add_argument('--prefix', default='caracciolo_identifiability_PC2')
    return parser



def main() -> None:
    """CLI entry point for generating the PC2 plot/report bundle."""
    args = build_arg_parser().parse_args()
    manifest = generate_caracciolo_pc2_plots(
        local_precheck_path=Path(args.local_precheck).expanduser().resolve(),
        excitation_path=Path(args.excitation).expanduser().resolve(),
        estimator_validation_path=Path(args.estimator_validation).expanduser().resolve(),
        out_root=Path(args.out_root).expanduser().resolve(),
        prefix=str(args.prefix),
    )
    print(json.dumps(manifest, indent=2))


if __name__ == '__main__':
    main()
