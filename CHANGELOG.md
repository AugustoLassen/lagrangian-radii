# CHANGELOG

*By A. Lassen & R. Smith*  
*Last updated: November 27, 2026*

## [0.5.1] - 2026-11-27

### Fixed
- `calc_lagradii()` no longer crashes when `Lag_radii` is created with `z=None`: Physical radii and their errors are returned as zeros in that case
- Added `scipy` as a required dependency: `astropy` needs it to compute cosmological distances
- Replaced pandas `inplace=True` calls, deprecated since `pandas` 3.1

### Changed
- The package version is now defined in a single place (`src/_version.py`)
- Updated contact email.
- Version bumped from 0.5.0 to 0.5.1

---

## [0.5.0] - 2026-05-08

### Added
- Comprehensive pip-installable package infrastructure
- Added example notebook demonstrating SSD methodology
- Deprecation warning in SSD method resolved

### Fixed
- Resolved FutureWarning deprecation errors in the `calculate_SSD()` method related to uncertainty propagation
- Updated absolute value calculation to use proper uncertainty-aware mathematical operations

### Changed
- Code refactored to be installable as a standard Python package
- Version bumped from 0.4.1 to 0.5.0

---

## [0.4.0] - 2025-09-26

### Added
- Support for error arrays (`err_dict`) throughout the analysis pipeline
- `bootstrap_cumsum()` function for uncertainty estimation of Lagrangian radii via bootstrap resampling
- Uncertainty propagation in `calc_lagradii()` method, returning both values and errors (`r_err`, `rphys_err`)

### Changed
- Refactored `_process_abin()` method to use cumulative interpolation for more accurate Lagrangian radius derivation
- Improved input validation for arrays and dictionaries

### Removed
- Deprecated `fill_zeros()` utility function

### Fixed
- Simplified and corrected the SSD (Size-Shape Difference) calculation method

---

## Earlier Releases

### 2025-10-11
- Simplified SSD calculation implementation

### 2025-08-01
- Enhanced SSD calculation to properly handle uncertainty propagation with error arrays

### 2025-07-29
- Modularized the `calc_lagradii()` method for improved code organization
- Added `fill_zeros()` utility function for handling edge cases in angular bin processing

### 2025-07-24
- Updated inclination correction methods

### 2025-07-15
- Correctly implemented SSD (Size-Shape Difference) calculation into the `Lag_radii` class

### 2025-07-14
- Fixed incorrect kpc/pixel scale calculation  
