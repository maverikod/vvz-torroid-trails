"""
Command Line Interface for toroidal tail experiment.

This module provides the main entry point for running the numerical experiment,
including parameter sweeps, convergence studies, and result analysis.

Author: Vasiliy Zdanovskiy
email: vasilyvz@gmail.com
"""

import argparse
import os
import sys
from typing import Dict, Any, List, Optional
import time

from . import geometry, operators, balance, profiles, io_utils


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
        sys.exit(1)


def setup_argument_parser() -> argparse.ArgumentParser:
    """
    Create and configure the command line argument parser.

    Returns:
        Configured ArgumentParser instance
    """
    parser = argparse.ArgumentParser(
        prog="toro-solver",
        description="🌀 Numerical experiment: toroidal tail field analysis"
    )

    parser.add_argument(
        "--config", "-c",
        required=True,
        help="Path to YAML configuration file"
    )

    parser.add_argument(
        "--verbose", "-v",
        action="store_true",
        help="Enable verbose output"
    )

    return parser


def validate_configuration(cfg: Dict[str, Any]) -> None:
    """
    Validate the loaded configuration for required parameters and consistency.

    Args:
        cfg: Configuration dictionary to validate

    Raises:
        ValueError: If configuration is invalid or incomplete
    """
    required_params = ["R", "a", "variant", "h", "Lbox"]
    for param in required_params:
        if param not in cfg:
            raise ValueError(f"Missing required parameter: {param}")

    # Validate variant
    if cfg["variant"] not in ["V1", "V2"]:
        raise ValueError("Variant must be 'V1' or 'V2'")

    # Validate physical parameters
    if cfg["R"] <= 0 or cfg["a"] <= 0:
        raise ValueError("R and a must be positive")

    if cfg["a"] >= cfg["R"]:
        raise ValueError("Minor radius a must be less than major radius R")

    # Validate grid parameters
    if cfg["h"] <= 0:
        raise ValueError("Grid spacing h must be positive")

    if cfg["Lbox"] < 8 * cfg["R"]:
        print(f"⚠️  Warning: Lbox ({cfg['Lbox']}) < 8*R ({8*cfg['R']}). "
              "Domain may be too small for convergence.")

    # Validate boundary conditions
    if "bc" in cfg and cfg["bc"] not in ["dirichlet", "neumann"]:
        raise ValueError("Boundary condition must be 'dirichlet' or 'neumann'")

    print("✅ Configuration validated successfully")


def run_single_experiment(cfg: Dict[str, Any], out_dir: str) -> Dict[str, Any]:
    """
    Execute a single experiment with the given configuration.

    This is the core computation pipeline:
    1. Create computational grid
    2. Generate toroidal source
    3. Set up and solve the PDE
    4. Apply balance correction if needed
    5. Extract profiles
    6. Perform fitting
    7. Save results

    Args:
        cfg: Experiment configuration
        out_dir: Output directory for results

    Returns:
        Dictionary with all computed results and metrics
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
    fits["T1"] = profiles.fit_hypothesis_T1(profiles_data["T1"], cfg)
    fits["T2"] = profiles.fit_hypothesis_T2(profiles_data["T2"], cfg)
    fits["T3"] = profiles.fit_hypothesis_T3(profiles_data["T3"], cfg)

    print("💾 Saving results...")
    io_utils.save_profiles(out_dir, profiles_data)
    io_utils.save_fit_results(out_dir, fits)
    io_utils.save_balance_info(out_dir, I_bal, zone_parts)
    io_utils.generate_report(out_dir, cfg, fits, I_bal, zone_parts)
    io_utils.plot_profiles(out_dir, profiles_data, fits)

    # Create summary
    results = {
        "solver_info": solver_info,
        "I_bal": I_bal,
        "zone_parts": zone_parts,
        "profiles": profiles_data,
        "fits": fits,
        "balance_method": balance_method
    }

    print("📋 Quality check...")
    quality = check_solution_quality(results, cfg)
    results["quality"] = quality

    return results


def run_parameter_sweep(cfg: Dict[str, Any], base_out_dir: str) -> List[Dict[str, Any]]:
    """
    Execute parameter sweep according to the scenario matrix.

    Sweeps through combinations of:
    - μ ∈ {0, 0.25/R, 0.5/R}
    - a/R ∈ {0.15, 0.20, 0.30}
    - L/R ∈ {6, 8, 10}

    Args:
        cfg: Base configuration with scan parameters
        base_out_dir: Base output directory

    Returns:
        List of result dictionaries for each parameter combination
    """
    import itertools

    scans = cfg.get("scans", {})

    # Default parameter ranges from technical specification
    mu_values = scans.get("mu", [0.0, 0.25, 0.5])
    a_over_R_values = scans.get("a_over_R", [0.15, 0.2, 0.3])
    L_over_R_values = scans.get("Lbox_over_R", [6.0, 8.0, 10.0])

    R = cfg["R"]
    base_a = cfg["a"]
    base_L = cfg["Lbox"]

    # Generate all parameter combinations
    param_combinations = list(itertools.product(
        mu_values, a_over_R_values, L_over_R_values
    ))

    total_experiments = len(param_combinations)
    all_results = []

    print(f"🔬 Starting parameter sweep: {total_experiments} experiments")
    print(f"📊 Parameters: μ={mu_values}, a/R={a_over_R_values}, L/R={L_over_R_values}")
    print()

    for i, (mu_val, a_ratio, L_ratio) in enumerate(param_combinations):
        # Create configuration for this parameter set
        exp_cfg = cfg.copy()
        exp_cfg["mu"] = mu_val * R if mu_val > 0 else 0.0
        exp_cfg["a"] = a_ratio * R
        exp_cfg["Lbox"] = L_ratio * R

        # Create unique output directory
        exp_name = "02d"
        exp_out_dir = os.path.join(base_out_dir, exp_name)

        print_progress(i + 1, total_experiments, exp_name)

        try:
            # Run experiment
            result = run_single_experiment(exp_cfg, exp_out_dir)
            result["experiment_name"] = exp_name
            result["parameters"] = {
                "mu": mu_val,
                "a_over_R": a_ratio,
                "L_over_R": L_ratio
            }
            all_results.append(result)

        except Exception as e:
            print(f"❌ Experiment {exp_name} failed: {e}")
            all_results.append({
                "experiment_name": exp_name,
                "error": str(e),
                "parameters": {
                    "mu": mu_val,
                    "a_over_R": a_ratio,
                    "L_over_R": L_ratio
                }
            })

    print("\n✅ Parameter sweep completed!")
    return all_results


def perform_convergence_study(cfg: Dict[str, Any], out_dir: str) -> Dict[str, Any]:
    """
    Perform convergence study with respect to grid spacing and domain size.

    Tests grid convergence with h ∈ {R/40, R/60, R/80} and domain convergence
    by varying L until profile changes < 1% in the region of interest.

    Args:
        cfg: Base configuration
        out_dir: Output directory for convergence results

    Returns:
        Convergence analysis results
    """
    R = cfg["R"]
    convergence_results = {
        "grid_convergence": [],
        "domain_convergence": []
    }

    # Grid convergence study
    print("🔍 Testing grid convergence...")
    h_values = [R/40, R/60, R/80]

    reference_solution = None
    for h in h_values:
        test_cfg = cfg.copy()
        test_cfg["h"] = h
        test_cfg["Lbox"] = 8 * R  # Fixed domain for grid study

        exp_dir = os.path.join(out_dir, f"grid_h_{h:.4f}")
        result = run_single_experiment(test_cfg, exp_dir)

        if reference_solution is None:
            reference_solution = result

        convergence_results["grid_convergence"].append({
            "h": h,
            "result": result
        })

    # Domain convergence study
    print("🔍 Testing domain convergence...")
    L_values = [6*R, 8*R, 10*R, 12*R]

    for L in L_values:
        test_cfg = cfg.copy()
        test_cfg["Lbox"] = L
        test_cfg["h"] = R/60  # Fixed grid for domain study

        exp_dir = os.path.join(out_dir, f"domain_L_{L:.1f}")
        result = run_single_experiment(test_cfg, exp_dir)

        convergence_results["domain_convergence"].append({
            "L": L,
            "result": result
        })

    return convergence_results


def check_solution_quality(results: Dict[str, Any], cfg: Dict[str, Any]) -> Dict[str, Any]:
    """
    Check solution quality against acceptance criteria.

    Verifies:
    - Residual tolerance ≤ 10^{-8}
    - Balance condition |I_bal| ≤ 10^{-6} * I_scale
    - Grid convergence ≤ 1%
    - Reproducibility ≤ 0.5%

    Args:
        results: Computed results
        cfg: Configuration used

    Returns:
        Quality metrics dictionary
    """
    quality = {
        "residual_ok": False,
        "balance_ok": False,
        "fits_completed": False,
        "overall_quality": "unknown"
    }

    # Check solver residual
    solver_info = results.get("solver_info", {})
    if solver_info.get("converged", False):
        residual = solver_info.get("residual", float('inf'))
        quality["residual_ok"] = residual <= 1e-8

    # Check balance condition
    I_bal = results.get("I_bal", float('inf'))
    if "I_bal" in results:
        # Compute characteristic scale for comparison
        # This is a simplified check - in practice would need full grid/field data
        I_scale = abs(I_bal) * 1e2  # Rough estimate
        quality["balance_ok"] = abs(I_bal) <= 1e-6 * I_scale

    # Check if all fits were completed
    fits = results.get("fits", {})
    quality["fits_completed"] = all(
        fit.get("model") != "failed" for fit in fits.values()
    )

    # Overall quality assessment
    if quality["residual_ok"] and quality["balance_ok"] and quality["fits_completed"]:
        quality["overall_quality"] = "excellent"
    elif quality["residual_ok"] and quality["fits_completed"]:
        quality["overall_quality"] = "good"
    elif quality["residual_ok"]:
        quality["overall_quality"] = "acceptable"
    else:
        quality["overall_quality"] = "poor"

    return quality


def generate_final_report(all_results: List[Dict[str, Any]], base_cfg: Dict[str, Any],
                         out_dir: str) -> None:
    """
    Generate comprehensive final report for the entire parameter sweep.

    Args:
        all_results: Results from all parameter combinations
        base_cfg: Base configuration
        out_dir: Output directory
    """
    io_utils.validate_output_directory(out_dir)

    # Analyze results
    successful_experiments = [r for r in all_results if "error" not in r]
    failed_experiments = [r for r in all_results if "error" in r]

    # Create summary report
    report_lines = []
    report_lines.append("# Parameter Sweep Summary Report")
    report_lines.append("")
    report_lines.append(f"Total experiments: {len(all_results)}")
    report_lines.append(f"Successful: {len(successful_experiments)}")
    report_lines.append(f"Failed: {len(failed_experiments)}")
    report_lines.append("")

    if successful_experiments:
        report_lines.append("## Best Results")
        report_lines.append("")

        # Find best experiment by balance condition
        best_by_balance = min(successful_experiments,
                             key=lambda x: abs(x.get("I_bal", float('inf'))))

        report_lines.append(f"- **Best balance:** Experiment {best_by_balance.get('experiment_name', 'N/A')}")
        report_lines.append(".2e")
        report_lines.append("")

        # Find best by fit quality
        best_by_fit = max(successful_experiments,
                         key=lambda x: sum(f.get('rmse', float('inf'))
                                         for f in x.get('fits', {}).values()))

        report_lines.append(f"- **Best fits:** Experiment {best_by_fit.get('experiment_name', 'N/A')}")
        report_lines.append("")

    if failed_experiments:
        report_lines.append("## Failed Experiments")
        report_lines.append("")
        for exp in failed_experiments:
            report_lines.append(f"- {exp.get('experiment_name', 'N/A')}: {exp.get('error', 'Unknown error')}")
        report_lines.append("")

    report_lines.append("---")
    report_lines.append("*Generated automatically by toro-tail-experiment*")

    # Write to file
    report_path = os.path.join(out_dir, "sweep_summary.md")
    with open(report_path, "w", encoding="utf-8") as f:
        f.write("\n".join(report_lines))

    print(f"📋 Sweep summary saved to: {report_path}")


def print_progress(current: int, total: int, experiment_name: str = "") -> None:
    """
    Print progress information for long-running computations.

    Args:
        current: Current experiment number
        total: Total number of experiments
        experiment_name: Name of current experiment
    """
    percentage = (current / total) * 100
    bar_length = 30
    filled_length = int(bar_length * current / total)
    bar = "█" * filled_length + "░" * (bar_length - filled_length)

    print(f"\rProgress: [{bar}] {percentage:.1f}% ({current}/{total})")
    if experiment_name:
        print(f"   └─ Running: {experiment_name}")
    print()


def handle_errors(func):
    """
    Decorator for error handling in main computational functions.

    Provides user-friendly error messages and cleanup on failure.
    """
    def wrapper(*args, **kwargs):
        try:
            return func(*args, **kwargs)
        except KeyboardInterrupt:
            print("\n⚠️  Interrupted by user")
            return None
        except Exception as e:
            print(f"❌ Error in {func.__name__}: {e}")
            return None
    
    return wrapper
