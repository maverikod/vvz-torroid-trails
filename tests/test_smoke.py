"""
Comprehensive test suite for toroidal tail experiment.

Tests all modules: geometry, operators, balance, profiles, io_utils, cli
"""

import pytest
import numpy as np
import tempfile
import os
from pathlib import Path

from src.toro_tail_experiment import (
    geometry, operators, balance, profiles, io_utils
)


class TestGeometry:
    """Test geometry module functions."""

    def test_make_grid(self):
        """Test grid creation."""
        cfg = {'Lbox': 4.0, 'h': 0.2}
        grid = geometry.make_grid(cfg)

        assert 'x' in grid
        assert 'y' in grid
        assert 'z' in grid
        assert 'h' in grid
        assert grid['h'] == 0.2

        # Check grid dimensions
        expected_size = int(4.0 / 0.2) * 2 + 1  # From -4 to 4 with step 0.2
        assert grid['x'].shape[0] == expected_size

    def test_make_torus_source(self):
        """Test toroidal source creation."""
        cfg = {'R': 1.0, 'a': 0.2, 'J0': 1.0, 'sigma': 0.04}
        grid = geometry.make_grid({'Lbox': 4.0, 'h': 0.2})

        J = geometry.make_torus_source(cfg, grid)

        assert J.shape == grid['x'].shape
        assert J.max() > 0
        assert J.min() >= 0  # Source should be non-negative

    def test_distance_to_torus_tube(self):
        """Test distance calculation."""
        # Test point: (1, 0.2, 0)
        x = np.array([[[1.0]]])
        y = np.array([[[0.2]]])
        z = np.array([[[0.0]]])

        d = geometry.distance_to_torus_tube(x, y, z, 1.0, 0.2)

        assert d.shape == x.shape
        # Check that function returns a finite value
        assert np.isfinite(d[0,0,0])
        # For point (1, 0.2, 0) with R=1, a=0.2, distance should be reasonable
        assert abs(d[0,0,0]) < 1.0  # Less than torus radius


class TestOperators:
    """Test operators module functions."""

    def test_make_operator_v1(self):
        """Test V1 operator creation."""
        cfg = {'variant': 'V1', 'alpha': 1.0, 'mu': 0.1}
        grid = geometry.make_grid({'Lbox': 2.0, 'h': 0.5})

        op = operators.make_operator(cfg, grid)
        assert isinstance(op, operators.OperatorV1)
        assert op.alpha == 1.0
        assert op.mu == 0.1

    def test_make_operator_v2(self):
        """Test V2 operator creation."""
        cfg = {'variant': 'V2', 'D': 1.0, 'mu': 0.1}
        grid = geometry.make_grid({'Lbox': 2.0, 'h': 0.5})

        op = operators.make_operator(cfg, grid)
        assert isinstance(op, operators.OperatorV2)
        assert op.D == 1.0
        assert op.mu == 0.1

    def test_operator_discretization(self):
        """Test operator discretization."""
        cfg = {'variant': 'V1', 'alpha': 1.0, 'mu': 0.1}
        grid = geometry.make_grid({'Lbox': 2.0, 'h': 0.5})

        op = operators.make_operator(cfg, grid)
        A = op.discretize()

        assert A.shape[0] == op.N_total
        assert A.shape[1] == op.N_total
        assert A.nnz > 0  # Should have non-zero elements

    def test_apply_laplacian(self):
        """Test Laplacian application."""
        phi = np.random.rand(5, 5, 5)
        h = 0.1

        lap = operators.apply_laplacian(phi, h)

        assert lap.shape == phi.shape
        # Laplacian of constant should be zero (except boundaries)
        const_field = np.ones_like(phi)
        lap_const = operators.apply_laplacian(const_field, h)
        assert np.allclose(lap_const[1:-1, 1:-1, 1:-1], 0, atol=1e-10)

    def test_apply_div_grad_constant_d(self):
        """Test divergence-gradient with constant D."""
        phi = np.random.rand(5, 5, 5)
        h = 0.1
        D = 2.0

        div_grad = operators.apply_div_grad(phi, D, h)

        assert div_grad.shape == phi.shape
        # Should be -D * Laplacian
        lap = operators.apply_laplacian(phi, h)
        expected = -D * lap
        assert np.allclose(div_grad, expected, rtol=1e-10)

    def test_apply_div_grad_variable_d(self):
        """Test divergence-gradient with variable D."""
        phi = np.random.rand(5, 5, 5)
        h = 0.1
        D = np.ones_like(phi) * 2.0  # Constant array

        div_grad = operators.apply_div_grad(phi, D, h)

        assert div_grad.shape == phi.shape
        # Just check that it runs and produces reasonable output
        assert np.isfinite(div_grad).all()
        assert div_grad.shape == phi.shape


class TestBalance:
    """Test balance module functions."""

    def test_compute_balance_integral(self):
        """Test balance integral computation."""
        cfg = {'variant': 'V1', 'alpha': 1.0, 'mu': 0.1, 'R': 1.0}
        grid = geometry.make_grid({'Lbox': 2.0, 'h': 0.5})

        phi = np.random.rand(*grid['x'].shape)
        J = geometry.make_torus_source({'R': 1.0, 'a': 0.2}, grid)

        I_bal, zones = balance.compute_balance_integral(cfg, grid, phi, J)

        assert isinstance(I_bal, float)
        assert isinstance(zones, dict)
        assert 'core' in zones
        assert 'ring' in zones
        assert 'far' in zones

    def test_apply_balance_method_c1(self):
        """Test balance method C1."""
        cfg = {'variant': 'V1'}
        grid = geometry.make_grid({'Lbox': 2.0, 'h': 0.5})

        J = geometry.make_torus_source({'R': 1.0, 'a': 0.2}, grid)
        op = operators.make_operator({'variant': 'V1'}, grid)

        J_corrected = balance.apply_balance_method_C1(cfg, grid, J, op)

        assert J_corrected.shape == J.shape
        # Check neutrality
        total_integral = J_corrected.sum() * (grid['h']**3)
        assert abs(total_integral) < 1e-12

    def test_decompose_by_zones(self):
        """Test zone decomposition."""
        grid = geometry.make_grid({'Lbox': 4.0, 'h': 0.5})
        integrand = np.random.rand(*grid['x'].shape)
        R = 1.0

        zones = balance.decompose_by_zones(grid, integrand, R)

        assert isinstance(zones, dict)
        assert 'core' in zones
        assert 'ring' in zones
        assert 'far' in zones
        assert all(isinstance(v, float) for v in zones.values())

    def test_check_balance_convergence(self):
        """Test balance convergence check."""
        I_bal = 1e-7
        I_scale = 1.0
        tolerance = 1e-6

        converged = balance.check_balance_convergence(I_bal, I_scale, tolerance)
        assert converged == True

        I_bal = 1e-5  # Too large
        converged = balance.check_balance_convergence(I_bal, I_scale, tolerance)
        assert converged == False


class TestProfiles:
    """Test profiles module functions."""

    def test_extract_profiles(self):
        """Test profile extraction."""
        cfg = {'R': 1.0, 'a': 0.2}
        grid = geometry.make_grid({'Lbox': 4.0, 'h': 0.5})

        phi = geometry.make_torus_source(cfg, grid)
        profiles_data = profiles.extract_profiles(cfg, grid, phi)

        assert 'T1' in profiles_data
        assert 'T2' in profiles_data
        assert 'T3' in profiles_data

        for name, data in profiles_data.items():
            assert data.shape[1] == 3  # [coordinate, phi, dphi]
            assert data.shape[0] > 0   # Should have data points

    def test_fit_hypothesis_t1(self):
        """Test T1 hypothesis fitting."""
        cfg = {'R': 1.0}
        # Create synthetic exponential decay data
        s = np.linspace(-0.5, 2.0, 100)
        phi_true = np.exp(-s / 0.5) * (1 + 0.1 * s**3)
        profile_data = np.column_stack([s, phi_true, np.gradient(phi_true, s[1]-s[0])])

        fit_result = profiles.fit_hypothesis_T1(profile_data, cfg)

        assert isinstance(fit_result, dict)
        assert 'model' in fit_result
        assert 'params' in fit_result
        assert 'rmse' in fit_result

    def test_fit_hypothesis_t2(self):
        """Test T2 hypothesis fitting."""
        cfg = {'R': 1.0}
        # Create synthetic data around major radius
        rho = np.linspace(0.5, 1.5, 100)
        phi_true = np.exp(-(rho - 1.0)**2 / 0.1**2)
        profile_data = np.column_stack([rho, phi_true, np.gradient(phi_true, rho[1]-rho[0])])

        fit_result = profiles.fit_hypothesis_T2(profile_data, cfg)

        assert isinstance(fit_result, dict)
        assert 'model' in fit_result
        assert 'params' in fit_result

    def test_perform_model_selection(self):
        """Test model selection."""
        fit_exp = {'aic': 10.0, 'bic': 12.0}
        fit_power = {'aic': 8.0, 'bic': 10.0}

        selected = profiles.perform_model_selection(fit_exp, fit_power)
        assert selected == 'power_law'  # Lower AIC


class TestIOUtils:
    """Test I/O utilities."""

    def test_write_csv(self):
        """Test CSV writing."""
        data = np.array([[1.0, 2.0, 3.0], [4.0, 5.0, 6.0]])
        headers = ['col1', 'col2', 'col3']

        with tempfile.NamedTemporaryFile(mode='w', delete=False) as f:
            temp_path = f.name

        try:
            io_utils.write_csv(temp_path, data, headers)

            # Read back and verify
            with open(temp_path, 'r') as f:
                lines = f.readlines()
                assert lines[0].strip() == 'col1,col2,col3'
                assert lines[1].strip() == '1.0,2.0,3.0'
                assert lines[2].strip() == '4.0,5.0,6.0'
        finally:
            os.unlink(temp_path)

    def test_load_config(self):
        """Test YAML config loading."""
        yaml_content = """
variant: V1
R: 1.0
a: 0.2
h: 0.1
Lbox: 4.0
"""

        with tempfile.NamedTemporaryFile(mode='w', suffix='.yaml', delete=False) as f:
            f.write(yaml_content)
            temp_path = f.name

        try:
            cfg = io_utils.load_config(temp_path)

            assert cfg['variant'] == 'V1'
            assert cfg['R'] == 1.0
            assert cfg['a'] == 0.2
        finally:
            os.unlink(temp_path)

    def test_create_experiment_summary(self):
        """Test experiment summary creation."""
        cfg = {'variant': 'V1', 'R': 1.0}
        results = {
            'solver_info': {'converged': True, 'residual': 1e-8},
            'I_bal': 1e-7,
            'fits': {'T1': {'rmse': 0.1}, 'T2': {'rmse': 0.1}, 'T3': {'rmse': 0.1}}
        }

        summary = io_utils.create_experiment_summary(cfg, results)

        assert 'experiment_id' in summary
        assert 'configuration' in summary
        assert 'results' in summary
        assert 'quality_metrics' in summary


class TestIntegration:
    """Integration tests combining multiple modules."""

    def test_full_pipeline_small(self):
        """Test complete pipeline with small problem."""
        cfg = {
            'variant': 'V1',
            'R': 1.0,
            'a': 0.2,
            'h': 0.2,
            'Lbox': 2.0,
            'alpha': 1.0,
            'mu': 0.1
        }

        # Geometry
        grid = geometry.make_grid(cfg)
        J = geometry.make_torus_source(cfg, grid)

        # Operators
        op = operators.make_operator(cfg, grid)
        phi_flat, solver_info = operators.solve_system(op, J.flatten())
        phi_3d = phi_flat.reshape(J.shape)

        # Balance
        I_bal, zones = balance.compute_balance_integral(cfg, grid, phi_3d, J)

        # Profiles
        profiles_data = profiles.extract_profiles(cfg, grid, phi_3d)

        # Verify results
        assert solver_info['converged']
        assert isinstance(I_bal, float)
        assert len(profiles_data) == 3
        assert all(len(data) > 0 for data in profiles_data.values())


def test_import():
    """Test basic import functionality."""
    import toro_tail_experiment as tte
    assert hasattr(tte, "__all__")
