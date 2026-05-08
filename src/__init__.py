"""
Lagrangian Radii Analysis Package

A Python package for calculating Lagrangian radii in astronomical images,
as described in Smith et al. (2025) and Lassen et al. (2026).

Main Classes:
    - AngSlicing: Angular slicing of astronomical images
    - Lag_radii: Main class for Lagrangian radii calculation

Functions:
    - bootstrap_cumsum: Bootstrap resampling for uncertainty estimation
"""

from .lagradii import AngSlicing, Lag_radii, bootstrap_cumsum

__version__ = "0.4.1"
__author__ = "A. Lassen"
__email__ = "augusto.lassen@inaf.it"

__all__ = [
    "AngSlicing",
    "Lag_radii",
    "bootstrap_cumsum",
    "__version__",
]
