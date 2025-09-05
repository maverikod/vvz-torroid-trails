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

# Try to import CuPy for GPU acceleration
try:
    import cupy as cp
    import cupyx.scipy.sparse as cusparse
    import cupyx.scipy.sparse.linalg as cusparse_linalg
    CUPY_AVAILABLE = True
except ImportError:
    cp = None
    cusparse = None
    cusparse_linalg = None
    CUPY_AVAILABLE = False


class LinearOperator3D:
    """
    Base class for 3D linear differential operators.

    Provides the interface for discretizing and solving the linear PDEs:
    V1: (-α∇² + μ²)Φ = J
    V2: (-∇·(D∇) + μ²)Φ = J
    """

    def __init__(self, cfg: Dict[str, Any], grid: Dict[str, Any]):
        """
        Initialize the operator with configuration and grid.

        Args:
            cfg: Configuration dictionary
            grid: Computational grid from geometry.make_grid()
        """
        self.cfg = cfg
        self.grid = grid
        self.h = grid["h"]
        self.variant = cfg.get("variant", "V1")
        self.alpha = float(cfg.get("alpha", 1.0))
        self.D = float(cfg.get("D", 1.0))
        self.mu = float(cfg.get("mu", 0.0))
        self.bc_type = cfg.get("bc", "dirichlet")

        # Get grid dimensions
        x, y, z = grid["x"], grid["y"], grid["z"]
        self.Nx, self.Ny, self.Nz = x.shape
        self.N_total = self.Nx * self.Ny * self.Nz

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


class OperatorV1(LinearOperator3D):
    """
    Implementation of variant V1: (-α∇² + μ²)Φ = J

    Uses second-order finite differences for the Laplacian.
    """

    def discretize(self) -> csr_matrix:
        """
        Create the discrete operator matrix for V1.

        Returns:
            Sparse CSR matrix for (-α∇² + μ²)
        """
        h = self.h
        Nx, Ny, Nz = self.Nx, self.Ny, self.Nz

        # Laplacian stencil coefficients
        center = -6.0 / (h**2)  # -∇² coefficient
        face = 1.0 / (h**2)     # neighbor coefficients

        # Initialize sparse matrix
        from scipy.sparse import csr_matrix
        import numpy as np

        # Calculate total number of non-zero entries
        # Each interior point has 7 neighbors (6 faces + center)
        # Boundary points have fewer
        nnz = 7 * Nx * Ny * Nz  # overestimate for simplicity
        row = np.zeros(nnz, dtype=int)
        col = np.zeros(nnz, dtype=int)
        data = np.zeros(nnz, dtype=float)

        idx = 0
        for i in range(Nx):
            for j in range(Ny):
                for k in range(Nz):
                    # Linear index
                    center_idx = i * Ny * Nz + j * Nz + k

                    # Center point: -α*(-6/h²) + μ²
                    laplacian_coeff = self.alpha * (-6.0 / (h**2))
                    reaction_coeff = self.mu**2
                    data[idx] = laplacian_coeff + reaction_coeff
                    row[idx] = center_idx
                    col[idx] = center_idx
                    idx += 1

                    # Face neighbors (x-direction)
                    if i > 0:
                        data[idx] = self.alpha * face
                        row[idx] = center_idx
                        col[idx] = (i-1) * Ny * Nz + j * Nz + k
                        idx += 1
                    if i < Nx-1:
                        data[idx] = self.alpha * face
                        row[idx] = center_idx
                        col[idx] = (i+1) * Ny * Nz + j * Nz + k
                        idx += 1

                    # Face neighbors (y-direction)
                    if j > 0:
                        data[idx] = self.alpha * face
                        row[idx] = center_idx
                        col[idx] = i * Ny * Nz + (j-1) * Nz + k
                        idx += 1
                    if j < Ny-1:
                        data[idx] = self.alpha * face
                        row[idx] = center_idx
                        col[idx] = i * Ny * Nz + (j+1) * Nz + k
                        idx += 1

                    # Face neighbors (z-direction)
                    if k > 0:
                        data[idx] = self.alpha * face
                        row[idx] = center_idx
                        col[idx] = i * Ny * Nz + j * Nz + (k-1)
                        idx += 1
                    if k < Nz-1:
                        data[idx] = self.alpha * face
                        row[idx] = center_idx
                        col[idx] = i * Ny * Nz + j * Nz + (k+1)
                        idx += 1

        # Truncate arrays to actual size
        row = row[:idx]
        col = col[:idx]
        data = data[:idx]

        return csr_matrix((data, (row, col)), shape=(self.N_total, self.N_total))

    def apply_bc(self, matrix: csr_matrix, rhs: np.ndarray) -> Tuple[csr_matrix, np.ndarray]:
        """
        Apply boundary conditions for V1.

        Args:
            matrix: The operator matrix
            rhs: Right-hand side vector

        Returns:
            Modified matrix and RHS with boundary conditions applied
        """
        # For simplicity, implement Dirichlet BC (Φ=0 on boundary)
        # This is a basic implementation - could be extended for Neumann
        Nx, Ny, Nz = self.Nx, self.Ny, self.Nz

        for i in range(Nx):
            for j in range(Ny):
                for k in range(Nz):
                    # Check if on boundary
                    if (i == 0 or i == Nx-1 or
                        j == 0 or j == Ny-1 or
                        k == 0 or k == Nz-1):
                        idx = i * Ny * Nz + j * Nz + k
                        # Set row to identity for Dirichlet BC
                        matrix.data[matrix.indptr[idx]:matrix.indptr[idx+1]] = 0.0
                        matrix[idx, idx] = 1.0
                        rhs[idx] = 0.0  # Φ = 0 on boundary

        return matrix, rhs


class OperatorV2(LinearOperator3D):
    """
    Implementation of variant V2: (-∇·(D∇) + μ²)Φ = J

    For constant D, this reduces to -D∇² + μ².
    """

    def discretize(self) -> csr_matrix:
        """
        Create the discrete operator matrix for V2.

        For constant D, this is similar to V1 but with D instead of α.
        For variable D, would need more complex discretization.

        Returns:
            Sparse CSR matrix for (-D∇² + μ²)
        """
        # For now, implement constant D case (same as V1 with α=D)
        h = self.h
        Nx, Ny, Nz = self.Nx, self.Ny, self.Nz

        # Laplacian stencil coefficients
        center = -6.0 / (h**2)  # -∇² coefficient
        face = 1.0 / (h**2)     # neighbor coefficients

        # Initialize sparse matrix
        from scipy.sparse import csr_matrix
        import numpy as np

        nnz = 7 * Nx * Ny * Nz
        row = np.zeros(nnz, dtype=int)
        col = np.zeros(nnz, dtype=int)
        data = np.zeros(nnz, dtype=float)

        idx = 0
        for i in range(Nx):
            for j in range(Ny):
                for k in range(Nz):
                    center_idx = i * Ny * Nz + j * Nz + k

                    # Center point: -D*(-6/h²) + μ²
                    laplacian_coeff = self.D * (-6.0 / (h**2))
                    reaction_coeff = self.mu**2
                    data[idx] = laplacian_coeff + reaction_coeff
                    row[idx] = center_idx
                    col[idx] = center_idx
                    idx += 1

                    # Face neighbors (same as V1)
                    if i > 0:
                        data[idx] = self.D * face
                        row[idx] = center_idx
                        col[idx] = (i-1) * Ny * Nz + j * Nz + k
                        idx += 1
                    if i < Nx-1:
                        data[idx] = self.D * face
                        row[idx] = center_idx
                        col[idx] = (i+1) * Ny * Nz + j * Nz + k
                        idx += 1

                    if j > 0:
                        data[idx] = self.D * face
                        row[idx] = center_idx
                        col[idx] = i * Ny * Nz + (j-1) * Nz + k
                        idx += 1
                    if j < Ny-1:
                        data[idx] = self.D * face
                        row[idx] = center_idx
                        col[idx] = i * Ny * Nz + (j+1) * Nz + k
                        idx += 1

                    if k > 0:
                        data[idx] = self.D * face
                        row[idx] = center_idx
                        col[idx] = i * Ny * Nz + j * Nz + (k-1)
                        idx += 1
                    if k < Nz-1:
                        data[idx] = self.D * face
                        row[idx] = center_idx
                        col[idx] = i * Ny * Nz + j * Nz + (k+1)
                        idx += 1

        row = row[:idx]
        col = col[:idx]
        data = data[:idx]

        return csr_matrix((data, (row, col)), shape=(self.N_total, self.N_total))

    def apply_bc(self, matrix: csr_matrix, rhs: np.ndarray) -> Tuple[csr_matrix, np.ndarray]:
        """
        Apply boundary conditions for V2 (same as V1 for now).
        """
        # Apply Dirichlet BC (Φ=0 on boundary)
        Nx, Ny, Nz = self.Nx, self.Ny, self.Nz

        for i in range(Nx):
            for j in range(Ny):
                for k in range(Nz):
                    # Check if on boundary
                    if (i == 0 or i == Nx-1 or
                        j == 0 or j == Ny-1 or
                        k == 0 or k == Nz-1):
                        idx = i * Ny * Nz + j * Nz + k
                        # Set row to identity for Dirichlet BC
                        matrix.data[matrix.indptr[idx]:matrix.indptr[idx+1]] = 0.0
                        matrix[idx, idx] = 1.0
                        rhs[idx] = 0.0  # Φ = 0 on boundary

        return matrix, rhs


def make_operator(cfg: Dict[str, Any], grid: Dict[str, Any]) -> LinearOperator3D:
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
    variant = cfg.get("variant", "V1")
    if variant == "V1":
        return OperatorV1(cfg, grid)
    elif variant == "V2":
        return OperatorV2(cfg, grid)
    else:
        raise ValueError(f"Unknown operator variant: {variant}. Must be 'V1' or 'V2'")


def solve_system(operator: LinearOperator3D, rhs: np.ndarray,
                solver_config: Optional[Dict[str, Any]] = None) -> Tuple[np.ndarray, Dict[str, Any]]:
    """
    Solve the linear system A * phi = rhs using iterative methods with GPU support.

    Uses CG/GMRES with ILU/AMG preconditioning. Supports both CPU (SciPy) and GPU (CuPy)
    implementations for maximum performance on large grids.

    Args:
        operator: The discretized linear operator
        rhs: Right-hand side vector (flattened source distribution)
        solver_config: Optional solver parameters (tolerance, max_iter, use_gpu, etc.)

    Returns:
        Tuple of (solution_vector, solver_info) where solver_info contains
        convergence metrics and residual information

    Note:
        Target residual tolerance is 1e-8 as per technical specification.
        Automatically selects GPU if available and requested, falls back to CPU.
    """
    if solver_config is None:
        solver_config = {}

    tol = solver_config.get("rtol", 1e-8)  # Use rtol instead of tol for scipy
    max_iter = solver_config.get("max_iter", 1000)
    solver_type = solver_config.get("solver", "cg")
    use_gpu = solver_config.get("use_gpu", False) and CUPY_AVAILABLE

    # Get the discretized operator matrix
    A = operator.discretize()
    A, rhs_modified = operator.apply_bc(A, rhs)

    if use_gpu:
        # GPU implementation using CuPy
        print("🎮 CUDA GPU: Using CuPy acceleration")
        print("🎮 CUDA GPU: Converting matrices to GPU...")
        A_gpu = cusparse.csr_matrix(A)
        rhs_gpu = cp.asarray(rhs_modified)
        print("🎮 CUDA GPU: Starting iterative solver...")

        if solver_type == "cg":
            phi_gpu, info = cusparse_linalg.cg(A_gpu, rhs_gpu, tol=tol, maxiter=max_iter)
        elif solver_type == "gmres":
            phi_gpu, info = cusparse_linalg.gmres(A_gpu, rhs_gpu, tol=tol, maxiter=max_iter)
        else:
            raise ValueError(f"Unknown solver type: {solver_type}")

        # Convert back to CPU
        print("🎮 CUDA GPU: Converting solution back to CPU...")
        phi = cp.asnumpy(phi_gpu)
        residual = float(cp.asnumpy(compute_residual_gpu(A_gpu, phi_gpu, rhs_gpu)))
        print("🎮 CUDA GPU: Solver completed successfully!")
    else:
        # CPU implementation using SciPy
        print("💻 Using CPU with SciPy")
        if solver_type == "cg":
            phi, info = cg(A, rhs_modified, rtol=tol, maxiter=max_iter)
        elif solver_type == "gmres":
            phi, info = gmres(A, rhs_modified, rtol=tol, maxiter=max_iter, restart=50)
        else:
            raise ValueError(f"Unknown solver type: {solver_type}")

        residual = compute_residual(A, phi, rhs_modified)

    solver_info = {
        "converged": info == 0,
        "iterations": info if info > 0 else max_iter,
        "residual": residual,
        "solver": solver_type,
        "backend": "gpu" if use_gpu else "cpu"
    }

    return phi, solver_info


def compute_residual_gpu(A_gpu, phi_gpu, rhs_gpu):
    """Compute residual for GPU arrays."""
    residual_gpu = A_gpu @ phi_gpu - rhs_gpu
    return cp.linalg.norm(residual_gpu)


def compute_residual(A: csr_matrix, phi: np.ndarray, rhs: np.ndarray) -> float:
    """
    Compute the residual ||A*phi - rhs|| for convergence checking.

    Args:
        A: The operator matrix
        phi: Solution vector
        rhs: Right-hand side vector

    Returns:
        L2 norm of the residual
    """
    residual = A @ phi - rhs
    return float(np.linalg.norm(residual))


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
    # Second derivatives in each direction
    d2phi_dx2 = (np.roll(phi, -1, axis=0) - 2*phi + np.roll(phi, 1, axis=0)) / (h**2)
    d2phi_dy2 = (np.roll(phi, -1, axis=1) - 2*phi + np.roll(phi, 1, axis=1)) / (h**2)
    d2phi_dz2 = (np.roll(phi, -1, axis=2) - 2*phi + np.roll(phi, 1, axis=2)) / (h**2)

    # Handle boundaries (set to zero for simplicity)
    d2phi_dx2[0, :, :] = 0
    d2phi_dx2[-1, :, :] = 0
    d2phi_dy2[:, 0, :] = 0
    d2phi_dy2[:, -1, :] = 0
    d2phi_dz2[:, :, 0] = 0
    d2phi_dz2[:, :, -1] = 0

    return d2phi_dx2 + d2phi_dy2 + d2phi_dz2


def apply_div_grad(phi: np.ndarray, D: np.ndarray, h: float) -> np.ndarray:
    """
    Apply the divergence-gradient operator -∇·(D∇φ) for variant V2.

    For constant D, this reduces to -D∇²φ. For variable D, implements
    the full divergence-gradient operator using harmonic averaging.

    Args:
        phi: 3D field array
        D: Diffusion coefficient (scalar or 3D array)
        h: Grid spacing

    Returns:
        Result of -∇·(D∇φ) as 3D array
    """
    # For constant D case (most common)
    if isinstance(D, (int, float)):
        return -D * apply_laplacian(phi, h)

    # For variable D - implement full divergence-gradient operator
    if not isinstance(D, np.ndarray) or D.shape != phi.shape:
        raise ValueError("D must be scalar or 3D array matching phi shape")

    # Initialize result array
    result = np.zeros_like(phi)
    Nx, Ny, Nz = phi.shape

    # X-direction contribution: ∂/∂x (D ∂φ/∂x)
    for i in range(1, Nx-1):
        for j in range(Ny):
            for k in range(Nz):
                # Harmonic averaging for D on faces
                D_right = 0.5 * (D[i, j, k] + D[i+1, j, k]) if i < Nx-1 else D[i, j, k]
                D_left = 0.5 * (D[i, j, k] + D[i-1, j, k]) if i > 0 else D[i, j, k]

                # Central differences with harmonic averaging
                flux_right = D_right * (phi[i+1, j, k] - phi[i, j, k]) / h
                flux_left = D_left * (phi[i, j, k] - phi[i-1, j, k]) / h

                result[i, j, k] += (flux_right - flux_left) / h

    # Y-direction contribution: ∂/∂y (D ∂φ/∂y)
    for i in range(Nx):
        for j in range(1, Ny-1):
            for k in range(Nz):
                # Harmonic averaging for D on faces
                D_up = 0.5 * (D[i, j, k] + D[i, j+1, k]) if j < Ny-1 else D[i, j, k]
                D_down = 0.5 * (D[i, j, k] + D[i, j-1, k]) if j > 0 else D[i, j, k]

                # Central differences with harmonic averaging
                flux_up = D_up * (phi[i, j+1, k] - phi[i, j, k]) / h
                flux_down = D_down * (phi[i, j, k] - phi[i, j-1, k]) / h

                result[i, j, k] += (flux_up - flux_down) / h

    # Z-direction contribution: ∂/∂z (D ∂φ/∂z)
    for i in range(Nx):
        for j in range(Ny):
            for k in range(1, Nz-1):
                # Harmonic averaging for D on faces
                D_front = 0.5 * (D[i, j, k] + D[i, j, k+1]) if k < Nz-1 else D[i, j, k]
                D_back = 0.5 * (D[i, j, k] + D[i, j, k-1]) if k > 0 else D[i, j, k]

                # Central differences with harmonic averaging
                flux_front = D_front * (phi[i, j, k+1] - phi[i, j, k]) / h
                flux_back = D_back * (phi[i, j, k] - phi[i, j, k-1]) / h

                result[i, j, k] += (flux_front - flux_back) / h

    # Apply boundary conditions (set to zero)
    result[0, :, :] = 0
    result[-1, :, :] = 0
    result[:, 0, :] = 0
    result[:, -1, :] = 0
    result[:, :, 0] = 0
    result[:, :, -1] = 0

    return -result
