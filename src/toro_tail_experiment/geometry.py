"""
Geometry module for toroidal tail experiment.

This module provides functions for creating computational grids and defining
the toroidal source distribution according to the technical specification.

Author: Vasiliy Zdanovskiy
email: vasilyvz@gmail.com
"""

import numpy as np
from typing import Dict, Any

# Try to import CuPy for GPU acceleration
try:
    import cupy as cp
    CUPY_AVAILABLE = True
except ImportError:
    cp = None
    CUPY_AVAILABLE = False

def get_array_module(use_gpu: bool = False):
    """Get the appropriate array module (NumPy or CuPy) based on GPU availability."""
    if use_gpu and CUPY_AVAILABLE:
        return cp
    return np


def make_grid(cfg: Dict[str, Any]) -> Dict[str, Any]:
    """
    Create a uniform 3D computational grid for the simulation domain.

    Creates a Cartesian grid in the domain Ω = [-L,L]³ with uniform
    spacing h.
    The grid is used for discretizing the differential operators and source
    terms.

    Args:
        cfg: Configuration dictionary containing:
            - Lbox: Half-size of the computational domain (default: 8.0)
            - h: Grid spacing (default: 0.05)

    Returns:
        Dictionary containing:
            - x, y, z: 3D meshgrid arrays of shape (Nx, Ny, Nz)
            - h: Grid spacing

    Note:
        The domain size L should satisfy L ≥ 8R according to convergence
        requirements. Grid spacing h should be tested with values R/40, R/60,
        R/80 for convergence studies.
    """
    use_gpu = cfg.get("use_gpu", False)
    if use_gpu:
        print("🎮 CUDA GPU: Creating computational grid on GPU...")
    xp = get_array_module(use_gpu)

    Lbox = float(cfg.get("Lbox", 8.0))
    h = float(cfg.get("h", 0.05))
    xs = xp.arange(-Lbox, Lbox + h, h)
    ys = xp.arange(-Lbox, Lbox + h, h)
    zs = xp.arange(-Lbox, Lbox + h, h)
    x, y, z = xp.meshgrid(xs, ys, zs, indexing="ij")

    # Store GPU flag for later use
    result = {"x": x, "y": y, "z": z, "h": h, "use_gpu": use_gpu}
    if use_gpu:
        print(f"🎮 CUDA GPU: Grid created - shape: {x.shape}, GPU arrays: {hasattr(x, 'device')}")
    return result


def make_torus_source(cfg: Dict[str, Any],
                      grid: Dict[str, np.ndarray]) -> np.ndarray:
    """
    Create the toroidal source distribution J(x,y,z).

    Implements the thin torus source as a Gaussian distribution around the
    torus surface: J(x) = J₀ * exp(-d_tube(x)² / (2σ²))

    where d_tube is the signed distance to the torus tube surface.

    Args:
        cfg: Configuration dictionary containing:
            - R: Major torus radius (default: 1.0)
            - a: Minor torus radius (default: 0.2)
            - sigma: Gaussian width parameter (default: 0.04)
            - J0: Source amplitude (default: 1.0)
        grid: Computational grid from make_grid()

    Returns:
        3D array J of shape (Nx, Ny, Nz) containing the source distribution

    Note:
        The source is localized in the plane z=0 with σ = 0.2a by default.
        The distance function uses the exact torus geometry for accuracy.
    """
    R = float(cfg.get("R", 1.0))
    a = float(cfg.get("a", 0.2))
    sigma = float(cfg.get("sigma", 0.04))
    J0 = float(cfg.get("J0", 1.0))

    x, y, z = grid["x"], grid["y"], grid["z"]

    use_gpu = grid.get("use_gpu", False)
    xp = get_array_module(use_gpu)
    
    d_tube = distance_to_torus_tube(x, y, z, R, a)
    J = J0 * xp.exp(-(d_tube**2) / (2 * sigma**2))

    # Convert back to NumPy if using GPU (for scipy compatibility)
    if use_gpu and hasattr(J, 'get'):
        print("🎮 CUDA GPU: Converting source array back to CPU for solver...")
        J = J.get()

    return J


def distance_to_torus_tube(x: np.ndarray, y: np.ndarray, z: np.ndarray,
                           R: float, a: float) -> np.ndarray:
    """
    Compute the signed distance to the torus tube surface.

    For a point (x,y,z), computes the distance to the nearest point on the
    torus surface defined by major radius R and minor radius a in z=0 plane.

    Args:
        x, y, z: Coordinate arrays
        R: Major torus radius
        a: Minor torus radius

    Returns:
        Signed distance array d_tube where:
        - d_tube < 0: point is inside the torus tube
        - d_tube = 0: point is on the torus surface
        - d_tube > 0: point is outside the torus tube
    """
    # Always use NumPy for compatibility
    # Distance from z-axis in xy-plane
    rho = np.sqrt(x**2 + y**2)

    # For points inside the major torus (rho < R), the distance to the tube
    # surface is the distance to the minor circle of radius 'a' around the
    # point (R, 0). For points outside (rho > R), it's distance to the
    # outer surface

    # Distance from the torus center line (major circle)
    d_major = np.abs(rho - R)

    # Distance in the toroidal direction (z-direction from the equatorial
    # plane)
    d_toroidal = np.abs(z)

    # The total distance to the torus surface
    # For a thin torus approximation, we use the minimum distance
    d_surface = np.sqrt(d_major**2 + d_toroidal**2)

    # Signed distance: negative inside the tube, positive outside
    # Inside the tube if d_surface < a, outside if d_surface > a
    d_tube = d_surface - a

    return d_tube
