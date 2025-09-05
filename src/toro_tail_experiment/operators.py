"""
Differential operators module for toroidal tail experiment.

This module implements the linear differential operators for both variants V1 and V2,
along with the numerical solution methods using iterative solvers.

Author: Vasiliy Zdanovskiy
email: vasilyvz@gmail.com
"""

import numpy as np
from typing import Dict, Any, Tuple, Optional
from scipy.sparse import csr_matrix
from scipy.sparse.linalg import cg, gmres


class LinearOperator3D:
    """
    Base class for 3D linear differential operators.

    Provides the interface for discretizing and solving the linear PDEs:
    V1: (-α∇² + μ²)Φ = J
    V2: (-∇·(D∇) + μ²)Φ = J
    """

    def __init__(self, cfg: Dict[str, Any], grid: Dict[str, np.ndarray]):
        """
        Initialize the operator with configuration and grid.

        Args:
            cfg: Configuration dictionary
            grid: Computational grid from geometry.make_grid()
        """
        raise NotImplementedError

    def discretize(self) -> csr_matrix:
        """
        Create the discrete operator matrix.

        Returns:
            Sparse CSR matrix representing the discretized operator
        """
        raise NotImplementedError

    def apply_bc(self, matrix: csr_matrix, rhs: np.ndarray) -> Tuple[csr_matrix, np.ndarray]:
        """
        Apply boundary conditions to the system.

        Args:
            matrix: The operator matrix
            rhs: Right-hand side vector

        Returns:
            Modified matrix and RHS with boundary conditions applied
        """
        raise NotImplementedError


def make_operator(cfg: Dict[str, Any], grid: Dict[str, np.ndarray]) -> LinearOperator3D:
    """
    Factory function to create the appropriate operator based on configuration.

    Args:
        cfg: Configuration dictionary with 'variant' key ('V1' or 'V2')
        grid: Computational grid

    Returns:
        Instance of the appropriate operator class

    Raises:
        ValueError: If variant is not 'V1' or 'V2'
    """
    raise NotImplementedError


def solve_system(operator: LinearOperator3D, rhs: np.ndarray,
                solver_config: Optional[Dict[str, Any]] = None) -> Tuple[np.ndarray, Dict[str, Any]]:
    """
    Solve the linear system A * phi = rhs using iterative methods.

    Uses CG/GMRES with ILU/AMG preconditioning. Supports both Dirichlet and Neumann
    boundary conditions as specified in the technical requirements.

    Args:
        operator: The discretized linear operator
        rhs: Right-hand side vector (flattened source distribution)
        solver_config: Optional solver parameters (tolerance, max_iter, etc.)

    Returns:
        Tuple of (solution_vector, solver_info) where solver_info contains
        convergence metrics and residual information

    Note:
        Target residual tolerance is 1e-8 as per technical specification.
        Supports both CG and GMRES solvers with automatic preconditioning.
    """
    raise NotImplementedError


def compute_residual(operator: LinearOperator3D, phi: np.ndarray, rhs: np.ndarray) -> float:
    """
    Compute the residual ||A*phi - rhs|| for convergence checking.

    Args:
        operator: The linear operator
        phi: Solution vector
        rhs: Right-hand side vector

    Returns:
        L2 norm of the residual
    """
    raise NotImplementedError


def apply_laplacian(phi: np.ndarray, h: float) -> np.ndarray:
    """
    Apply the discrete Laplacian operator using finite differences.

    Uses second-order central differences for ∇²φ on a uniform grid.

    Args:
        phi: 3D field array
        h: Grid spacing

    Returns:
        Laplacian of phi as 3D array
    """
    raise NotImplementedError


def apply_div_grad(phi: np.ndarray, D: np.ndarray, h: float) -> np.ndarray:
    """
    Apply the divergence-gradient operator -∇·(D∇φ) for variant V2.

    For constant D, this reduces to -D∇²φ, but supports spatially varying D.

    Args:
        phi: 3D field array
        D: Diffusion coefficient (scalar or 3D array)
        h: Grid spacing

    Returns:
        Result of -∇·(D∇φ) as 3D array
    """
    raise NotImplementedError
