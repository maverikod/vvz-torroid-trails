#!/usr/bin/env python3
"""
Simple test for GPU functionality
"""

import sys
sys.path.insert(0, 'src')

from toro_tail_experiment import geometry
import numpy as np

# Test GPU geometry
print("Testing GPU geometry...")

cfg = {
    'Lbox': 4.0,
    'h': 0.5,
    'use_gpu': True
}

grid = geometry.make_grid(cfg)
print(f"Grid created with GPU: {hasattr(grid['x'], 'device')}")
print(f"Grid shape: {grid['x'].shape}")

# Test source generation
J = geometry.make_torus_source({
    'R': 1.0,
    'a': 0.2,
    'J0': 1.0,
    'sigma': 0.04
}, grid)

print(f"Source created: {J.shape}")
print(f"Source is CuPy: {hasattr(J, 'device')}")
print("GPU test completed!")
