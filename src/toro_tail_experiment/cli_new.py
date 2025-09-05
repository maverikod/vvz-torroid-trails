"""
Command Line Interface for toroidal tail experiment.

This module provides the main entry point for running the toroidal tail experiment
with configuration file support and parameter sweeps.

Author: Vasiliy Zdanovskiy
email: vasilyvz@gmail.com
"""

import argparse
import sys
from pathlib import Path
from typing import Dict, Any

from . import geometry, operators, balance, profiles, io_utils


def setup_argument_parser() -> argparse.ArgumentParser:
    """
    Set up command line argument parser.

    Returns:
        Configured argument parser
    """
    parser = argparse.ArgumentParser(
        description="Toroidal Tail Experiment - 3D PDE solver for toroidal sources"
    )
    parser.add_argument(
        "--config", "-c",
        type=str,
        required=True,
        help="Path to YAML configuration file"
    )
    return parser


def validate_configuration(cfg: Dict[str, Any]) -> None:
    """
    Validate configuration parameters.

    Args:
        cfg: Configuration dictionary

    Raises:
        ValueError: If configuration is invalid
    """
    required_keys = ["variant", "R", "a", "Lbox", "h"]
    for key in required_keys:
        if key not in cfg:
            raise ValueError(f"Missing required configuration key: {key}")

    if cfg["variant"] not in ["V1", "V2"]:
        raise ValueError("Variant must be 'V1' or 'V2'")

    if cfg["Lbox"] < 8 * cfg["R"]:
        print(f"⚠️  Warning: Lbox ({cfg['Lbox']}) < 8*R ({8*cfg['R']}). Domain may be too small for convergence.")


def run_single_experiment(cfg: Dict[str, Any], out_dir: str) -> Dict[str, Any]:
    """
    Run a single experiment with given configuration.

    Args:
        cfg: Configuration dictionary
        out_dir: Output directory path

    Returns:
        Dictionary with experiment results
    """
    print("🔧 Setting up computational grid...")
    grid = geometry.make_grid(cfg)

    print("🌀 Generating toroidal source...")
    J = geometry.make_torus_source(cfg, grid)

    print("⚡ Setting up PDE operator...")
    operator = operators.make_operator(cfg, grid)

    print("🔢 Solving PDE system...")
    solver_config = {"use_gpu": cfg.get("use_gpu", False)}
    phi, solver_info = operators.solve_system(operator, J.flatten(), solver_config)

    # Reshape solution back to 3D
    phi_3d = phi.reshape(J.shape)

    # Convert to NumPy if it's CuPy
    if hasattr(phi_3d, 'get'):
        phi_3d = phi_3d.get()

    # Convert J to NumPy if it's CuPy
    if hasattr(J, 'get'):
        J = J.get()

    print("⚖️  Computing balance integral...")
    print("🎮 CUDA GPU: Converting arrays to CPU for balance computation...")
    I_bal, zone_parts = balance.compute_balance_integral(cfg, grid, phi_3d, J)

    # Apply balance correction if requested
    balance_method = cfg.get("balance", "none")
    if balance_method == "C1":
        print("🔧 Applying balance correction C1...")
        J_corrected = balance.apply_balance_method_C1(cfg, grid, J, operator)
        phi_corrected, _ = operators.solve_system(operator, J_corrected.flatten(), solver_config)
        phi_3d = phi_corrected.reshape(J.shape)

        # Convert to NumPy if it's CuPy
        if hasattr(phi_3d, 'get'):
            phi_3d = phi_3d.get()

        I_bal, zone_parts = balance.compute_balance_integral(cfg, grid, phi_3d, J_corrected)
    elif balance_method == "C2":
        print("🔧 Applying balance correction C2...")
        phi_3d = balance.apply_balance_method_C2(cfg, grid, phi_3d, J, operator)

    print("📈 Extracting profiles T1, T2, T3...")
    profiles_data = profiles.extract_profiles(cfg, grid, phi_3d)

    print("📊 Fitting hypotheses H1, H2, H3...")
    fits = {}
    for profile_name, profile_data in profiles_data.items():
        if profile_name == "T1":
            fits["T1"] = profiles.fit_hypothesis_T1(profile_data, cfg)
        elif profile_name == "T2":
            fits["T2"] = profiles.fit_hypothesis_T2(profile_data, cfg)
        elif profile_name == "T3":
            fits["T3"] = profiles.fit_hypothesis_T3(profile_data, cfg)

    print("💾 Saving results...")
    io_utils.save_profiles(out_dir, profiles_data)
    io_utils.save_fit_results(out_dir, fits)
    io_utils.save_balance_info(out_dir, I_bal, zone_parts)
    io_utils.generate_report(out_dir, cfg, fits, I_bal, zone_parts)
    io_utils.plot_profiles(out_dir, profiles_data, fits)

    return {
        "config": cfg,
        "solver_info": solver_info,
        "balance": {"I_bal": I_bal, "zones": zone_parts},
        "fits": fits,
        "profiles": profiles_data
    }


def run_parameter_sweep(cfg: Dict[str, Any], out_dir: str) -> list:
    """
    Run parameter sweep experiments.

    Args:
        cfg: Base configuration
        out_dir: Base output directory

    Returns:
        List of experiment results
    """
    import itertools

    scans = cfg.get("scans", {})
    if not scans:
        return []

    # Extract parameter ranges
    param_ranges = {}
    for param_name, values in scans.items():
        if isinstance(values, list):
            param_ranges[param_name] = values

    if not param_ranges:
        return []

    # Generate all parameter combinations
    param_names = list(param_ranges.keys())
    param_values = list(param_ranges.values())
    combinations = list(itertools.product(*param_values))

    results = []
    total_experiments = len(combinations)

    print(f"🔬 Starting parameter sweep: {total_experiments} experiments")
    print(f"📊 Parameters: {param_ranges}")
    print("-" * 60)

    for i, combo in enumerate(combinations):
        # Create experiment configuration
        exp_cfg = cfg.copy()
        exp_cfg.update(dict(zip(param_names, combo)))

        # Create experiment-specific output directory
        exp_name = "_".join(f"{k}_{v}" for k, v in zip(param_names, combo))
        exp_out_dir = f"{out_dir}/{exp_name}"

        print(f"Progress: [{'█' * (i * 50 // total_experiments)}{'░' * (50 - i * 50 // total_experiments)}] {i+1}/{total_experiments}")
        print(f"   └─ Running: {exp_name}")

        try:
            result = run_single_experiment(exp_cfg, exp_out_dir)
            results.append(result)
        except Exception as e:
            print(f"❌ Experiment {exp_name} failed: {e}")
            continue

    return results


def generate_final_report(all_results: list, base_cfg: Dict[str, Any], out_dir: str) -> None:
    """
    Generate summary report for parameter sweep.

    Args:
        all_results: List of experiment results
        base_cfg: Base configuration
        out_dir: Output directory
    """
    # Implementation for summary report generation
    pass


def main() -> None:
    """
    Main entry point for the toroidal tail experiment.

    Parses command line arguments, loads configuration, and orchestrates
    the complete numerical experiment including parameter sweeps.
    """
    parser = setup_argument_parser()
    args = parser.parse_args()

    try:
        # Load configuration
        cfg = io_utils.load_config(args.config)

        # Validate configuration
        validate_configuration(cfg)

        # Setup output directory
        out_dir = cfg.get("out_dir", "./results/exp01")
        io_utils.validate_output_directory(out_dir)

        print("🌀 Toroidal Tail Experiment")
        print(f"📁 Config: {args.config}")
        print(f"📂 Output: {out_dir}")
        print()

        # Check if this is a parameter sweep
        if "scans" in cfg and cfg["scans"]:
            results = run_parameter_sweep(cfg, out_dir)
            generate_final_report(results, cfg, out_dir)
        else:
            results = run_single_experiment(cfg, out_dir)

        print("✅ Experiment completed successfully!")
        print(f"📊 Results saved to: {out_dir}")

    except Exception as e:
        print(f"❌ Error: {e}")
        import traceback
        traceback.print_exc()
        sys.exit(1)


if __name__ == "__main__":
    main()
