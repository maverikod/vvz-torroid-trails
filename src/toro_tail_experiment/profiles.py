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


def extract_profiles(cfg: Dict[str, Any], grid: Dict[str, np.ndarray],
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
    raise NotImplementedError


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
    raise NotImplementedError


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
    raise NotImplementedError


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
    raise NotImplementedError


def perform_model_selection(fit_exp: Dict[str, Any], fit_power: Dict[str, Any]) -> str:
    """
    Perform model selection between competing models using AIC/BIC criteria.

    Args:
        fit_exp: Results from exponential/stretched exponential fit
        fit_power: Results from power law fit

    Returns:
        Preferred model name ('stretched_exp' or 'power_law')
    """
    raise NotImplementedError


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
    raise NotImplementedError


def exponential_decay(s: np.ndarray, phi0: float, ell1: float) -> np.ndarray:
    """Model function for simple exponential decay."""
    raise NotImplementedError


def exponential_cubic(s: np.ndarray, phi0: float, ell1: float, c3: float) -> np.ndarray:
    """Model function for exponential with cubic correction."""
    raise NotImplementedError


def bessel_k0_profile(rho: np.ndarray, phi0: float, w2: float, center: float) -> np.ndarray:
    """Model function using modified Bessel function K0."""
    raise NotImplementedError


def gaussian_profile(rho: np.ndarray, phi0: float, w2: float, center: float) -> np.ndarray:
    """Model function using Gaussian profile."""
    raise NotImplementedError


def stretched_exponential(rho: np.ndarray, phi0: float, L: float, beta: float) -> np.ndarray:
    """Model function for stretched exponential decay."""
    raise NotImplementedError


def power_law(rho: np.ndarray, phi0: float, p: float) -> np.ndarray:
    """Model function for power law decay."""
    raise NotImplementedError
