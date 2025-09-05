"""
Profiles module for toroidal tail experiment.

This module extracts profile lines T1/T2/T3 and performs fitting to test
the hypotheses H1-H3 about the tail structure.

Author: Vasiliy Zdanovskiy
email: vasilyvz@gmail.com
"""

import numpy as np
from typing import Dict, Any, Tuple, Optional
from scipy.optimize import curve_fit
from scipy.special import k0


def extract_profiles(cfg: Dict[str, Any], grid: Dict[str, Any],
                    phi: np.ndarray) -> Dict[str, np.ndarray]:
    """
    Extract the three profile lines T1, T2, T3 from the solution field.

    T1: Normal to the tube wall (along the minor radius direction)
    T2: Radial line in the major torus plane (along the major radius)
    T3: Far-field profile (along the symmetry axis)

    Args:
        cfg: Configuration dictionary
        grid: Computational grid
        phi: Solution field Φ

    Returns:
        Dictionary with profiles: {'T1': array, 'T2': array, 'T3': array}
        Each array has shape (N_points, 3) with columns [coordinate, phi, dphi]

    Note:
        Profiles should contain 200-400 points each for accurate fitting.
        Coordinate systems are chosen to align with the expected physics.
    """
    R = float(cfg.get("R", 1.0))
    a = float(cfg.get("a", 0.2))
    x, y, z = grid["x"], grid["y"], grid["z"]
    h = grid["h"]

    # Convert grid arrays to NumPy if they're CuPy
    if hasattr(x, 'get'):
        x = x.get()
    if hasattr(y, 'get'):
        y = y.get()
    if hasattr(z, 'get'):
        z = z.get()
    if hasattr(phi, 'get'):
        phi = phi.get()

    profiles = {}

    # T1: Normal to tube wall - along x-axis at y=R, z=0
    # Find closest y-coordinate to R
    y_idx = np.abs(y[0, :, 0] - R).argmin()
    z_idx = np.abs(z[0, 0, :] - 0.0).argmin()

    phi_line_T1 = phi[:, y_idx, z_idx]
    x_line = x[:, y_idx, z_idx]
    dphi_T1 = np.gradient(phi_line_T1, h)

    # Convert to signed distance from tube surface
    s_T1 = x_line - R  # s > 0 outside tube, s < 0 inside
    profiles["T1"] = np.column_stack([s_T1, phi_line_T1, dphi_T1])

    # T2: Radial line in major torus plane - along y-axis at x=0, z=0
    x_idx = np.abs(x[:, 0, 0] - 0.0).argmin()
    z_idx2 = np.abs(z[0, 0, :] - 0.0).argmin()

    phi_line_T2 = phi[x_idx, :, z_idx2]
    y_line = y[x_idx, :, z_idx2]
    dphi_T2 = np.gradient(phi_line_T2, h)

    # Radial distance from torus center
    rho_T2 = np.abs(y_line)  # Use absolute value for symmetry
    profiles["T2"] = np.column_stack([rho_T2, phi_line_T2, dphi_T2])

    # T3: Far-field profile - along radial direction in xy-plane at z=0
    z_idx3 = np.abs(z[0, 0, :] - 0.0).argmin()
    
    # Extract diagonal line from origin to corner
    n_points = min(x.shape[0], y.shape[1])
    phi_line_T3 = np.zeros(n_points)
    rho_T3 = np.zeros(n_points)
    
    for i in range(n_points):
        phi_line_T3[i] = phi[i, i, z_idx3]
        rho_T3[i] = np.sqrt(x[i, i, z_idx3]**2 + y[i, i, z_idx3]**2)
    
    dphi_T3 = np.gradient(phi_line_T3, h)
    profiles["T3"] = np.column_stack([rho_T3, phi_line_T3, dphi_T3])

    return profiles


def fit_hypothesis_T1(profile_data: np.ndarray, cfg: Dict[str, Any]) -> Dict[str, Any]:
    """
    Fit hypothesis H1 for profile T1: exponential or exponential with cubic correction.

    Tests the hypothesis that the field decays as:
    Φ(s) = Φ₀ * exp(-s/ℓ₁) * (1 + c₃ s³) for s > 0 (outside tube)

    Args:
        profile_data: T1 profile data array of shape (N, 3)
        cfg: Configuration dictionary

    Returns:
        Dictionary with fit results:
        {
            'model': 'exp' or 'exp_cubic',
            'params': {'phi0': float, 'ell1': float, 'c3': float},
            'rmse': float,
            'aic': float,
            'bic': float
        }
    """
    # Extract data outside the tube (s > 0)
    s = profile_data[:, 0]
    phi = profile_data[:, 1]

    # Only use points outside the tube (s > 0) and with non-zero phi
    mask = (s > 0) & (phi != 0)
    s_fit = s[mask]
    phi_fit = np.abs(phi[mask])  # Use absolute value for fitting

    if len(s_fit) < 5:
        return {
            'model': 'failed',
            'params': {'phi0': None, 'ell1': None, 'c3': None},
            'rmse': float('inf'),
            'aic': float('inf'),
            'bic': float('inf')
        }

    # Try simple exponential first
    try:
        popt_exp, pcov_exp = curve_fit(exponential_decay, s_fit, phi_fit,
                                     p0=[phi_fit[0], 0.1], bounds=([0, 0.01], [np.inf, 1.0]))
        rmse_exp = compute_fit_quality(profile_data[mask], exponential_decay, {'phi0': popt_exp[0], 'ell1': popt_exp[1]})
        aic_exp = 2 * 2 + len(s_fit) * np.log(rmse_exp**2)  # 2 parameters
        bic_exp = 2 * np.log(len(s_fit)) + len(s_fit) * np.log(rmse_exp**2)
    except:
        rmse_exp = float('inf')
        aic_exp = float('inf')
        bic_exp = float('inf')
        popt_exp = [None, None]

    # Try exponential with cubic correction
    try:
        popt_cubic, pcov_cubic = curve_fit(exponential_cubic, s_fit, phi_fit,
                                         p0=[phi_fit[0], 0.1, 0.0],
                                         bounds=([0, 0.01, -1.0], [np.inf, 1.0, 1.0]))
        rmse_cubic = compute_fit_quality(profile_data[mask], exponential_cubic,
                                       {'phi0': popt_cubic[0], 'ell1': popt_cubic[1], 'c3': popt_cubic[2]})
        aic_cubic = 2 * 3 + len(s_fit) * np.log(rmse_cubic**2)  # 3 parameters
        bic_cubic = 3 * np.log(len(s_fit)) + len(s_fit) * np.log(rmse_cubic**2)
    except:
        rmse_cubic = float('inf')
        aic_cubic = float('inf')
        bic_cubic = float('inf')
        popt_cubic = [None, None, None]

    # Choose better model based on AIC
    if aic_cubic < aic_exp:
        return {
            'model': 'exp_cubic',
            'params': {'phi0': popt_cubic[0], 'ell1': popt_cubic[1], 'c3': popt_cubic[2]},
            'rmse': rmse_cubic,
            'aic': aic_cubic,
            'bic': bic_cubic
        }
    else:
        return {
            'model': 'exp',
            'params': {'phi0': popt_exp[0], 'ell1': popt_exp[1], 'c3': None},
            'rmse': rmse_exp,
            'aic': aic_exp,
            'bic': bic_exp
        }


def fit_hypothesis_T2(profile_data: np.ndarray, cfg: Dict[str, Any]) -> Dict[str, Any]:
    """
    Fit hypothesis H2 for profile T2: modified Bessel function or Gaussian.

    Tests the hypothesis of a compensatory rise around ρ ≈ R using:
    Φ(ρ) = Φ₀ * K₀(|ρ-R|/w₂) or Φ(ρ) = Φ₀ * exp(-((ρ-R)/w₂)²)

    Args:
        profile_data: T2 profile data array of shape (N, 3)
        cfg: Configuration dictionary

    Returns:
        Dictionary with fit results:
        {
            'model': 'bessel' or 'gaussian',
            'params': {'phi0': float, 'w2': float, 'center': float},
            'rmse': float,
            'aic': float,
            'bic': float
        }
    """
    R = float(cfg.get("R", 1.0))
    rho = profile_data[:, 0]
    phi = profile_data[:, 1]

    # Focus on region around major radius R
    mask = (rho > 0.5 * R) & (rho < 1.5 * R) & (phi != 0)
    rho_fit = rho[mask]
    phi_fit = np.abs(phi[mask])  # Use absolute value for fitting

    if len(rho_fit) < 5:
        return {
            'model': 'failed',
            'params': {'phi0': None, 'w2': None, 'center': None},
            'rmse': float('inf'),
            'aic': float('inf'),
            'bic': float('inf')
        }

    # Try Bessel function K0
    try:
        popt_bessel, pcov_bessel = curve_fit(
            lambda r, phi0, w2: bessel_k0_profile(r, phi0, w2, R),
            rho_fit, phi_fit, p0=[phi_fit.max(), 0.1 * R],
            bounds=([0, 0.01 * R], [np.inf, 0.5 * R])
        )
        rmse_bessel = compute_fit_quality(
            profile_data[mask],
            lambda r, phi0, w2: bessel_k0_profile(r, phi0, w2, R),
            {'phi0': popt_bessel[0], 'w2': popt_bessel[1]}
        )
        aic_bessel = 2 * 2 + len(rho_fit) * np.log(rmse_bessel**2)
        bic_bessel = 2 * np.log(len(rho_fit)) + len(rho_fit) * np.log(rmse_bessel**2)
    except:
        rmse_bessel = float('inf')
        aic_bessel = float('inf')
        bic_bessel = float('inf')
        popt_bessel = [None, None]

    # Try Gaussian
    try:
        popt_gauss, pcov_gauss = curve_fit(
            lambda r, phi0, w2: gaussian_profile(r, phi0, w2, R),
            rho_fit, phi_fit, p0=[phi_fit.max(), 0.1 * R],
            bounds=([0, 0.01 * R], [np.inf, 0.5 * R])
        )
        rmse_gauss = compute_fit_quality(
            profile_data[mask],
            lambda r, phi0, w2: gaussian_profile(r, phi0, w2, R),
            {'phi0': popt_gauss[0], 'w2': popt_gauss[1]}
        )
        aic_gauss = 2 * 2 + len(rho_fit) * np.log(rmse_gauss**2)
        bic_gauss = 2 * np.log(len(rho_fit)) + len(rho_fit) * np.log(rmse_gauss**2)
    except:
        rmse_gauss = float('inf')
        aic_gauss = float('inf')
        bic_gauss = float('inf')
        popt_gauss = [None, None]

    # Choose better model
    if aic_bessel < aic_gauss:
        return {
            'model': 'bessel',
            'params': {'phi0': popt_bessel[0], 'w2': popt_bessel[1], 'center': R},
            'rmse': rmse_bessel,
            'aic': aic_bessel,
            'bic': bic_bessel
        }
    else:
        model_result = {
            'model': 'gaussian',
            'params': {'phi0': popt_gauss[0], 'w2': popt_gauss[1], 'center': R},
            'rmse': rmse_gauss,
            'aic': aic_gauss,
            'bic': bic_gauss
        }
        return model_result


def fit_hypothesis_T3(profile_data: np.ndarray, cfg: Dict[str, Any]) -> Dict[str, Any]:
    """
    Fit hypothesis H3 for profile T3: stretched exponential or power law.

    Tests the far-field decay hypothesis:
    Φ(ρ) = Φ₀ * exp(-(ρ/L)^β) with 0<β<1 or Φ(ρ) = Φ₀ * ρ^(-p) with small p>0

    Args:
        profile_data: T3 profile data array of shape (N, 3)
        cfg: Configuration dictionary

    Returns:
        Dictionary with fit results:
        {
            'model': 'stretched_exp' or 'power_law',
            'params': {'phi0': float, 'L': float, 'beta': float, 'p': float},
            'rmse': float,
            'aic': float,
            'bic': float
        }
    """
    rho = profile_data[:, 0]
    phi_measured = profile_data[:, 1]

    # Only use data far from the source (rho > R)
    R = cfg.get('R', 1.0)
    mask = rho > R
    if not np.any(mask):
        # If no data far from source, use all positive rho
        mask = rho > 0

    rho_fit = rho[mask]
    phi_fit = np.abs(phi_measured[mask])  # Use absolute value for fitting

    if len(rho_fit) < 3:
        # Not enough data points for fitting
        return {
            'model': 'stretched_exp',
            'params': {'phi0': None, 'L': None, 'beta': None, 'p': None},
            'rmse': float('inf'),
            'aic': float('inf'),
            'bic': float('inf')
        }

    # Fit stretched exponential model
    def stretched_exp_func(rho_vals, phi0, L, beta):
        return phi0 * np.exp(-(rho_vals / L)**beta)

    # Fit power law model
    def power_law_func(rho_vals, phi0, p):
        # Avoid division by zero and negative values
        rho_vals = np.maximum(rho_vals, 1e-10)
        return phi0 * rho_vals**(-p)

    # Initial guesses
    phi0_guess = np.abs(phi_fit).max() if len(phi_fit) > 0 else 1.0
    L_guess = R * 2.0
    beta_guess = 0.5
    p_guess = 2.0  # More realistic for far-field decay

    # Fit stretched exponential
    try:
        popt_stretch, pcov_stretch = curve_fit(
            stretched_exp_func, rho_fit, phi_fit,
            p0=[phi0_guess, L_guess, beta_guess],
            bounds=([0, 0, 0], [np.inf, np.inf, 1]),  # beta < 1
            maxfev=10000
        )
        phi0_stretch, L_stretch, beta_stretch = popt_stretch
        rmse_stretch = compute_fit_quality(
            profile_data[mask], stretched_exp_func,
            {'phi0': phi0_stretch, 'L': L_stretch, 'beta': beta_stretch}
        )
        n_params_stretch = 3
        log_likelihood_stretch = -len(phi_fit)/2 * np.log(2*np.pi*rmse_stretch**2) - 1/(2*rmse_stretch**2) * np.sum((phi_fit - stretched_exp_func(rho_fit, phi0_stretch, L_stretch, beta_stretch))**2)
        aic_stretch = 2 * n_params_stretch - 2 * log_likelihood_stretch
        bic_stretch = n_params_stretch * np.log(len(phi_fit)) - 2 * log_likelihood_stretch
    except:
        rmse_stretch = float('inf')
        aic_stretch = float('inf')
        bic_stretch = float('inf')
        phi0_stretch, L_stretch, beta_stretch = None, None, None

    # Fit power law
    try:
        popt_power, pcov_power = curve_fit(
            power_law_func, rho_fit, phi_fit,
            p0=[phi0_guess, p_guess],
            bounds=([0, 0.1], [np.inf, 10.0]),  # Limit p to reasonable range
            maxfev=10000
        )
        phi0_power, p_power = popt_power
        rmse_power = compute_fit_quality(
            profile_data[mask], power_law_func,
            {'phi0': phi0_power, 'p': p_power}
        )
        n_params_power = 2
        log_likelihood_power = -len(phi_fit)/2 * np.log(2*np.pi*rmse_power**2) - 1/(2*rmse_power**2) * np.sum((phi_fit - power_law_func(rho_fit, phi0_power, p_power))**2)
        aic_power = 2 * n_params_power - 2 * log_likelihood_power
        bic_power = n_params_power * np.log(len(phi_fit)) - 2 * log_likelihood_power
    except:
        rmse_power = float('inf')
        aic_power = float('inf')
        bic_power = float('inf')
        phi0_power, p_power = None, None

    # Choose better model
    if aic_stretch < aic_power:
        return {
            'model': 'stretched_exp',
            'params': {
                'phi0': phi0_stretch,
                'L': L_stretch,
                'beta': beta_stretch,
                'p': None
            },
            'rmse': rmse_stretch,
            'aic': aic_stretch,
            'bic': bic_stretch
        }
    else:
        model_result = {
            'model': 'power_law',
            'params': {
                'phi0': phi0_power,
                'L': None,
                'beta': None,
                'p': p_power
            },
            'rmse': rmse_power,
            'aic': aic_power,
            'bic': bic_power
        }
        return model_result


def perform_model_selection(fit_exp: Dict[str, Any], fit_power: Dict[str, Any]) -> str:
    """
    Perform model selection between competing models using AIC/BIC criteria.

    Args:
        fit_exp: Results from exponential/stretched exponential fit
        fit_power: Results from power law fit

    Returns:
        Preferred model name ('stretched_exp' or 'power_law')
    """
    aic_exp = fit_exp.get('aic', float('inf'))
    aic_power = fit_power.get('aic', float('inf'))

    # Choose model with lower AIC
    if aic_exp < aic_power:
        return 'stretched_exp'
    else:
        return 'power_law'


def compute_fit_quality(profile_data: np.ndarray, model_func, params: Dict[str, float]) -> float:
    """
    Compute RMSE and other quality metrics for a fitted model.

    Args:
        profile_data: Profile data array
        model_func: Fitted model function
        params: Model parameters

    Returns:
        Root mean square error of the fit
    """
    coord = profile_data[:, 0]
    phi_measured = profile_data[:, 1]

    try:
        phi_predicted = model_func(coord, **params)
        residuals = phi_measured - phi_predicted
        rmse = np.sqrt(np.mean(residuals**2))
        return float(rmse)
    except:
        return float('inf')


def exponential_decay(s: np.ndarray, phi0: float, ell1: float) -> np.ndarray:
    """Model function for simple exponential decay."""
    # Only apply for s > 0 (outside tube)
    result = np.zeros_like(s)
    mask = s > 0
    result[mask] = phi0 * np.exp(-s[mask] / ell1)
    return result


def exponential_cubic(s: np.ndarray, phi0: float, ell1: float, c3: float) -> np.ndarray:
    """Model function for exponential with cubic correction."""
    # Only apply for s > 0 (outside tube)
    result = np.zeros_like(s)
    mask = s > 0
    result[mask] = phi0 * np.exp(-s[mask] / ell1) * (1 + c3 * s[mask]**3)
    return result


def bessel_k0_profile(rho: np.ndarray, phi0: float, w2: float, center: float) -> np.ndarray:
    """Model function using modified Bessel function K0."""
    # Use approximation for modified Bessel function K0
    # For large arguments, K0(x) ≈ sqrt(π/(2x)) * exp(-x)
    # For small arguments, we use the actual k0 function
    arg = np.abs(rho - center) / w2
    # Avoid division by zero and very small arguments
    arg = np.maximum(arg, 1e-10)

    # For arg < 1, use scipy.special.k0
    # For arg >= 1, use asymptotic approximation
    mask_small = arg < 1
    mask_large = arg >= 1

    result = np.zeros_like(rho)

    if np.any(mask_small):
        result[mask_small] = k0(arg[mask_small])

    if np.any(mask_large):
        result[mask_large] = np.sqrt(np.pi / (2 * arg[mask_large])) * np.exp(-arg[mask_large])

    return phi0 * result


def gaussian_profile(rho: np.ndarray, phi0: float, w2: float, center: float) -> np.ndarray:
    """Model function using Gaussian profile."""
    return phi0 * np.exp(-((rho - center) / w2)**2)


def stretched_exponential(rho: np.ndarray, phi0: float, L: float, beta: float) -> np.ndarray:
    """Model function for stretched exponential decay."""
    # Only apply for rho > 0
    result = np.zeros_like(rho)
    mask = rho > 0
    result[mask] = phi0 * np.exp(-(rho[mask] / L)**beta)
    return result


def power_law(rho: np.ndarray, phi0: float, p: float) -> np.ndarray:
    """Model function for power law decay."""
    # Only apply for rho > 0
    result = np.zeros_like(rho)
    mask = rho > 0
    result[mask] = phi0 * (rho[mask])**(-p)
    return result
