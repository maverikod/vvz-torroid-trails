"""
Balance module for toroidal tail experiment.

This module implements the integral balance condition and the two methods
for ensuring neutrality: C1 (neutral source) and C2 (projection method).

Author: Vasiliy Zdanovskiy
email: vasilyvz@gmail.com
"""

import numpy as np
from typing import Dict, Any, Tuple, Optional


def compute_balance_integral(cfg: Dict[str, Any],
                           grid: Dict[str, Any], phi: np.ndarray,
                           J: np.ndarray) -> Tuple[float, Dict[str, float]]:
    """
    Compute the balance integral I_bal and its decomposition by zones.

    The balance integral is defined as:
    I_bal = ∫_Ω (α|∇Φ|² + μ²Φ² - ΦJ) dV

    For variant V2, α is replaced by the diffusion coefficient D.
    The integral should be zero for the correct solution.

    Args:
        cfg: Configuration dictionary
        grid: Computational grid
        phi: Solution field Φ
        J: Source distribution

    Returns:
        Tuple of (I_bal, zone_contributions) where zone_contributions
        contains the integral contributions from core, ring, and far zones

    Note:
        The balance condition is critical for verifying the physical
        correctness of the solution. Target tolerance is |I_bal| ≤ 10^{-6}
        * I_scale.
    """
    h = grid["h"]
    variant = cfg.get("variant", "V1")
    alpha = float(cfg.get("alpha", 1.0))
    D = float(cfg.get("D", 1.0))
    mu = float(cfg.get("mu", 0.0))
    R = float(cfg.get("R", 1.0))

    # Choose coefficient based on variant
    coeff = alpha if variant == "V1" else D

    # Handle both NumPy and CuPy arrays
    # Compute gradient - ensure all arrays are NumPy
    grad_phi = np.gradient(phi, h)
    grad2 = grad_phi[0]**2 + grad_phi[1]**2 + grad_phi[2]**2

    # Compute integrand - all arrays should be NumPy at this point
    integrand = coeff * grad2 + mu**2 * phi**2 - phi * J
    
    # Ensure integrand is NumPy array
    if hasattr(integrand, 'get'):
        integrand = integrand.get()
    
    total_sum = integrand.sum()
    I_bal = total_sum * (h**3)

    # Decompose by zones
    zone_contributions = decompose_by_zones(grid, integrand, R)

    return float(I_bal), zone_contributions


def apply_balance_method_C1(cfg: Dict[str, Any],
                           grid: Dict[str, Any], J: np.ndarray,
                           operator: Any) -> np.ndarray:
    """
    Apply balance method C1: Neutral source correction.

    Creates a neutral source J' = J - c₀K where K is chosen such that
    ∫J' dV = 0. The constant c₀ is determined to ensure integral neutrality.

    Args:
        cfg: Configuration dictionary
        grid: Computational grid
        J: Original source distribution
        operator: Linear operator instance

    Returns:
        Neutral source distribution J'

    Note:
        This method modifies the source to ensure ∫J' dV = 0 before solving.
        Requires solving for the constant c₀ using the operator properties.
    """
    h = grid["h"]

    # Compute total integral of source
    J_total = J.sum() * (h**3)

    # Volume of domain
    volume = np.prod(J.shape) * (h**3)

    # Constant c₀ to ensure neutrality
    c0 = J_total / volume

    # Create correction term K (constant function)
    K = np.ones_like(J)

    # Apply correction: J' = J - c₀K
    J_prime = J - c0 * K

    # Verify neutrality (should be close to zero)
    J_prime_total = J_prime.sum() * (h**3)
    assert abs(J_prime_total) < 1e-12, f"Neutrality check failed: {J_prime_total}"

    return J_prime


def apply_balance_method_C2(cfg: Dict[str, Any],
                           grid: Dict[str, Any], phi: np.ndarray,
                           J: np.ndarray, operator: Any,
                           basis_functions: Optional[list] = None) -> np.ndarray:
    """
    Apply balance method C2: Projection correction.

    Finds correction λ such that the modified solution Φ - ∑λₖψₖ satisfies
    the balance condition I_bal(Φ - ∑λₖψₖ) = 0.

    Args:
        cfg: Configuration dictionary
        grid: Computational grid
        phi: Initial solution field
        J: Source distribution
        operator: Linear operator instance
        basis_functions: Optional list of basis functions ψₖ (default: 1-3 smooth functions)

    Returns:
        Corrected solution field Φ'

    Note:
        Uses projection onto a low-dimensional subspace spanned by smooth basis functions.
        More general than C1 but requires solving a small linear system.
    """
    h = grid["h"]
    variant = cfg.get("variant", "V1")
    alpha = float(cfg.get("alpha", 1.0))
    D = float(cfg.get("D", 1.0))
    mu = float(cfg.get("mu", 0.0))

    # Use default basis functions if not provided
    if basis_functions is None:
        basis_functions = [
            np.ones_like(phi),  # Constant function
            grid["x"],          # Linear in x
            grid["y"],          # Linear in y
        ]

    n_basis = len(basis_functions)
    coeff = alpha if variant == "V1" else D

    # Build the matrix for the projection system
    A = np.zeros((n_basis, n_basis))
    b = np.zeros(n_basis)

    # Compute current balance integral
    I_bal_current, _ = compute_balance_integral(cfg, grid, phi, J)

    # For each basis function pair
    for i in range(n_basis):
        for j in range(n_basis):
            # Compute <∇ψᵢ, ∇ψⱼ> + μ²<ψᵢ, ψⱼ>
            grad_psi_i = np.gradient(basis_functions[i], h, axis=[0, 1, 2])
            grad_psi_j = np.gradient(basis_functions[j], h, axis=[0, 1, 2])

            grad_dot = (grad_psi_i[0] * grad_psi_j[0] +
                       grad_psi_i[1] * grad_psi_j[1] +
                       grad_psi_i[2] * grad_psi_j[2])

            A[i, j] = (coeff * grad_dot + mu**2 * basis_functions[i] * basis_functions[j]).sum() * (h**3)

        # Compute <∇ψᵢ, ∇Φ> + μ²<ψᵢ, Φ> - <ψᵢ, J>
        grad_phi = np.gradient(phi, h, axis=[0, 1, 2])
        grad_psi_i = np.gradient(basis_functions[i], h, axis=[0, 1, 2])

        grad_cross = (grad_psi_i[0] * grad_phi[0] +
                     grad_psi_i[1] * grad_phi[1] +
                     grad_psi_i[2] * grad_phi[2])

        b[i] = (coeff * grad_cross + mu**2 * basis_functions[i] * phi -
                basis_functions[i] * J).sum() * (h**3)

    # Solve for correction coefficients λ
    try:
        lambdas = np.linalg.solve(A, b)
    except np.linalg.LinAlgError:
        # If singular, use pseudoinverse
        lambdas = np.linalg.pinv(A) @ b

    # Apply correction: Φ' = Φ - ∑λₖψₖ
    phi_corrected = phi.copy()
    for i in range(n_basis):
        phi_corrected -= lambdas[i] * basis_functions[i]

    return phi_corrected


def decompose_by_zones(grid: Dict[str, Any], integrand: np.ndarray,
                      R: float) -> Dict[str, float]:
    """
    Decompose the integrand into contributions from different spatial zones.

    Zones are defined as:
    - Core: Region near the torus tube (r ≈ R, small ρ)
    - Ring: Region around the major torus radius (ρ ≈ R)
    - Far: Distant region (ρ ≫ R)

    Args:
        grid: Computational grid
        integrand: 3D array of the integrand values
        R: Major torus radius

    Returns:
        Dictionary with zone contributions: {'core': val, 'ring': val, 'far': val}
    """
    h = grid["h"]
    x, y, z = grid["x"], grid["y"], grid["z"]

    # All arrays should be NumPy at this point
    # Convert grid arrays to NumPy if they're CuPy
    if hasattr(x, 'get'):
        x = x.get()
    if hasattr(y, 'get'):
        y = y.get()
    if hasattr(z, 'get'):
        z = z.get()
    
    rho = np.sqrt(x**2 + y**2)

    # Define zone boundaries
    core_radius = 0.5 * R   # Near the tube region
    ring_inner = 0.8 * R    # Inner boundary of ring zone
    ring_outer = 1.2 * R    # Outer boundary of ring zone
    # Far zone is everything beyond ring_outer

    # Create zone masks
    core_mask = (rho <= core_radius) & (np.abs(z) <= 0.2 * R)
    ring_mask = (rho >= ring_inner) & (rho <= ring_outer) & (np.abs(z) <= 0.5 * R)
    far_mask = (rho > ring_outer) | (np.abs(z) > 0.5 * R)

    # Compute zone contributions
    core_contrib = (integrand * core_mask).sum() * (h**3)
    ring_contrib = (integrand * ring_mask).sum() * (h**3)
    far_contrib = (integrand * far_mask).sum() * (h**3)

    return {
        'core': float(core_contrib),
        'ring': float(ring_contrib),
        'far': float(far_contrib)
    }


def check_balance_convergence(I_bal: float, I_scale: float,
                            tolerance: float = 1e-6) -> bool:
    """
    Check if the balance condition is satisfied within tolerance.

    Args:
        I_bal: Computed balance integral value
        I_scale: Characteristic scale of the integral
        tolerance: Relative tolerance (default: 1e-6)

    Returns:
        True if |I_bal| ≤ tolerance * I_scale, False otherwise
    """
    return abs(I_bal) <= tolerance * I_scale


def compute_characteristic_scale(grid: Dict[str, Any], phi: np.ndarray,
                               J: np.ndarray) -> float:
    """
    Compute the characteristic scale I_scale for balance tolerance checking.

    I_scale is typically estimated as max(∫|∇Φ|² dV, ∫Φ² dV, ∫|ΦJ| dV).

    Args:
        grid: Computational grid
        phi: Solution field
        J: Source distribution

    Returns:
        Characteristic scale for tolerance checking
    """
    h = grid["h"]

    # Compute ∫|∇Φ|² dV
    grad_phi = np.gradient(phi, h, axis=[0, 1, 2])
    grad2_integral = (grad_phi[0]**2 + grad_phi[1]**2 + grad_phi[2]**2).sum() * (h**3)

    # Compute ∫Φ² dV
    phi2_integral = (phi**2).sum() * (h**3)

    # Compute ∫|ΦJ| dV
    phi_J_integral = np.abs(phi * J).sum() * (h**3)

    # Return the maximum as characteristic scale
    I_scale = max(grad2_integral, phi2_integral, phi_J_integral)

    return float(I_scale)
