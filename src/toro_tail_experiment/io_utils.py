"""
Input/Output utilities for toroidal tail experiment.

This module handles data export, configuration loading, and report generation
according to the technical specification requirements.

Author: Vasiliy Zdanovskiy
email: vasilyvz@gmail.com
"""

import csv
import json
import yaml
import os
from typing import Dict, Any, List, Optional
import numpy as np
import matplotlib.pyplot as plt


def write_csv(path: str, data: np.ndarray, headers: Optional[List[str]] = None) -> None:
    """
    Write profile data to CSV file.

    Args:
        path: Output file path
        data: 2D array of shape (N_points, N_columns)
        headers: Optional column headers

    Note:
        CSV files should contain 200-400 points per profile for accurate analysis.
    """
    with open(path, "w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        if headers:
            writer.writerow(headers)
        for row in data:
            writer.writerow(row)


def write_json(path: str, data: Dict[str, Any], indent: int = 2) -> None:
    """
    Write configuration or results data to JSON file.

    Args:
        path: Output file path
        data: Dictionary to serialize
        indent: JSON indentation level
    """
    with open(path, "w", encoding="utf-8") as f:
        json.dump(data, f, ensure_ascii=False, indent=indent)


def load_config(path: str) -> Dict[str, Any]:
    """
    Load configuration from YAML file.

    Args:
        path: Path to YAML configuration file

    Returns:
        Configuration dictionary

    Raises:
        FileNotFoundError: If config file doesn't exist
        yaml.YAMLError: If YAML parsing fails
    """
    with open(path, "r", encoding="utf-8") as f:
        return yaml.safe_load(f)


def save_profiles(out_dir: str, profiles: Dict[str, np.ndarray]) -> None:
    """
    Save all profile data (T1, T2, T3) to CSV files.

    Args:
        out_dir: Output directory path
        profiles: Dictionary with profile data
    """
    validate_output_directory(out_dir)

    for name, data in profiles.items():
        path = os.path.join(out_dir, f"{name}.csv")
        headers = ["coordinate", "phi", "dphi"]
        write_csv(path, data, headers)


def save_fit_results(out_dir: str, fits: Dict[str, Dict[str, Any]]) -> None:
    """
    Save fitting results for all hypotheses to JSON file.

    Args:
        out_dir: Output directory path
        fits: Dictionary with fit results for T1, T2, T3
    """
    validate_output_directory(out_dir)
    path = os.path.join(out_dir, "fits.json")
    write_json(path, fits)


def save_balance_info(out_dir: str, I_bal: float, parts: Dict[str, float]) -> None:
    """
    Save balance integral results and zone decomposition.

    Args:
        out_dir: Output directory path
        I_bal: Balance integral value
        parts: Zone contributions dictionary
    """
    validate_output_directory(out_dir)
    data = {
        "I_bal": I_bal,
        "zone_contributions": parts
    }
    path = os.path.join(out_dir, "balance.json")
    write_json(path, data)


def generate_report(out_dir: str, cfg: Dict[str, Any],
                   fits: Dict[str, Dict[str, Any]], I_bal: float,
                   parts: Dict[str, float]) -> None:
    """
    Generate comprehensive Markdown/PDF report with analysis results.

    Includes:
    - Configuration summary
    - Fit results for H1-H3 hypotheses
    - Balance condition verification
    - Convergence analysis
    - Conclusion on hypothesis confirmation/rejection

    Args:
        out_dir: Output directory path
        cfg: Configuration dictionary
        fits: Fitting results
        I_bal: Balance integral value
        parts: Zone contributions
    """
    validate_output_directory(out_dir)

    # Create report content
    report_lines = []

    # Header
    report_lines.append("# Toroidal Tail Experiment Report")
    report_lines.append("")
    report_lines.append("## Configuration Summary")
    report_lines.append("")
    report_lines.append(f"- **Variant:** {cfg.get('variant', 'N/A')}")
    report_lines.append(f"- **Major radius R:** {cfg.get('R', 'N/A')}")
    report_lines.append(f"- **Minor radius a:** {cfg.get('a', 'N/A')}")
    report_lines.append(f"- **Domain size:** [-{cfg.get('Lbox', 'N/A')}, {cfg.get('Lbox', 'N/A')}]³")
    report_lines.append(f"- **Grid spacing h:** {cfg.get('h', 'N/A')}")
    report_lines.append(f"- **μ parameter:** {cfg.get('mu', 'N/A')}")
    report_lines.append("")

    # Balance condition
    report_lines.append("## Balance Condition Analysis")
    report_lines.append("")
    report_lines.append(".2e")
    report_lines.append("")
    report_lines.append("### Zone Contributions:")
    report_lines.append("")
    for zone, value in parts.items():
        report_lines.append(".2e")
    report_lines.append("")

    # Hypothesis testing
    report_lines.append("## Hypothesis Testing Results")
    report_lines.append("")

    hypotheses = {
        "T1": "H1: Exponential decay near tube wall",
        "T2": "H2: Compensatory rise around major radius",
        "T3": "H3: Stretched exponential/power-law far field"
    }

    for profile, hypothesis in hypotheses.items():
        if profile in fits:
            fit = fits[profile]
            report_lines.append(f"### {hypothesis}")
            report_lines.append("")
            report_lines.append(f"- **Model:** {fit.get('model', 'N/A')}")
            report_lines.append(".2e")
            report_lines.append(".2e")
            report_lines.append("")

    # Conclusion
    report_lines.append("## Conclusion")
    report_lines.append("")
    report_lines.append("### Hypothesis Status:")
    report_lines.append("")

    # Simple conclusion based on RMSE values
    for profile in ['T1', 'T2', 'T3']:
        if profile in fits:
            rmse = fits[profile].get('rmse', float('inf'))
            if rmse < 0.1:  # Arbitrary threshold
                status = "✅ **Confirmed**"
            elif rmse < 0.5:
                status = "⚠️ **Partially supported**"
            else:
                status = "❌ **Not confirmed**"
            report_lines.append(f"- **H{profile[1]} ({profile}):** {status}")
        else:
            report_lines.append(f"- **H{profile[1]} ({profile}):** ❌ **No fit data**")

    report_lines.append("")
    report_lines.append("---")
    report_lines.append("*Report generated automatically by toro-tail-experiment*")

    # Write to file
    report_path = os.path.join(out_dir, "experiment_report.md")
    with open(report_path, "w", encoding="utf-8") as f:
        f.write("\n".join(report_lines))


def plot_profiles(out_dir: str, profiles: Dict[str, np.ndarray],
                 fits: Optional[Dict[str, Dict[str, Any]]] = None) -> None:
    """
    Generate PNG plots of the profile data with optional fitted curves.

    Args:
        out_dir: Output directory path
        profiles: Profile data dictionary
        fits: Optional fitting results for overlay
    """
    validate_output_directory(out_dir)

    fig, axes = plt.subplots(1, 3, figsize=(15, 5))

    profile_names = ['T1', 'T2', 'T3']
    titles = ['T1: Tube wall normal', 'T2: Major radius radial', 'T3: Far field axial']

    for i, (name, title) in enumerate(zip(profile_names, titles)):
        if name in profiles:
            data = profiles[name]
            coord, phi, dphi = data[:, 0], data[:, 1], data[:, 2]

            # Plot data
            axes[i].plot(coord, phi, 'b-', linewidth=2, label='Φ(x)')
            axes[i].set_xlabel('Coordinate')
            axes[i].set_ylabel('Φ')
            axes[i].set_title(title)
            axes[i].grid(True, alpha=0.3)

            # Add fitted curves if available
            if fits and name in fits:
                fit = fits[name]
                # TODO: Add fitted curve plotting based on fit results

            axes[i].legend()

    plt.tight_layout()
    plot_path = os.path.join(out_dir, "profiles.png")
    plt.savefig(plot_path, dpi=150, bbox_inches='tight')
    plt.close()


def create_experiment_summary(cfg: Dict[str, Any], results: Dict[str, Any]) -> Dict[str, Any]:
    """
    Create a summary dictionary of the entire experiment.

    Args:
        cfg: Configuration used
        results: All computed results

    Returns:
        Summary dictionary suitable for JSON export
    """
    summary = {
        "experiment_id": f"{cfg.get('variant', 'unknown')}_R{cfg.get('R', 1.0)}_a{cfg.get('a', 0.2)}",
        "timestamp": str(np.datetime64('now')),
        "configuration": cfg,
        "results": {
            "solver_converged": results.get("solver_info", {}).get("converged", False),
            "final_residual": results.get("solver_info", {}).get("residual", None),
            "I_bal": results.get("I_bal", None),
            "zone_contributions": results.get("zone_parts", {}),
            "hypothesis_fits": results.get("fits", {}),
        },
        "quality_metrics": {
            "balance_satisfied": abs(results.get("I_bal", 1.0)) < 1e-6,
            "profiles_extracted": len(results.get("profiles", {})) == 3,
            "fits_completed": len(results.get("fits", {})) == 3,
        }
    }

    return summary


def validate_output_directory(out_dir: str) -> None:
    """
    Ensure output directory exists and is writable.

    Args:
        out_dir: Directory path to validate

    Raises:
        OSError: If directory cannot be created or is not writable
    """
    try:
        os.makedirs(out_dir, exist_ok=True)
        # Test writability
        test_file = os.path.join(out_dir, ".test_write")
        with open(test_file, "w") as f:
            f.write("test")
        os.remove(test_file)
    except (OSError, PermissionError) as e:
        raise OSError(f"Cannot create or write to directory '{out_dir}': {e}")
