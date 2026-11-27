# Installation & Development Guide for lagrangian-radii

## Installation

### From source (development mode)

Clone the repository and install in editable mode:

```bash
git clone https://github.com/augustolassen/lagrangian-radii.git
cd lagrangian-radii
pip install -e .
```

### From PyPI (when available)

Once published to PyPI:

```bash
pip install lagrangian-radii
```

### With optional development dependencies

For development and testing:

```bash
pip install -e ".[dev]"
```

## Requirements

- **Python**: >= 3.10
- **Core Dependencies**:
  - numpy >= 1.26.0
  - pandas >= 2.2.0
  - astropy >= 7.0.0
  - scipy >= 1.11
  - tqdm >= 4.66.0
  - uncertainties >= 3.2.2

## Usage

```python
from lagradii import Lag_radii, AngSlicing, bootstrap_cumsum
import numpy as np

# Create image data
young_image = np.random.rand(100, 100)
integrated_image = np.random.rand(100, 100)
mask_young = np.zeros((100, 100), dtype=bool)
mask_integrated = np.zeros((100, 100), dtype=bool)

# Initialize Lagrangian radii calculator
lag_radii = Lag_radii(
    im_dict={"young": young_image, "int": integrated_image},
    center=(50, 50),
    mask_dict={"young": mask_young, "int": mask_integrated},
    z=0.05  # redshift
)

# Calculate Lagrangian radii
results_young = lag_radii.calc_lagradii(lag_radii.taby)
results_int = lag_radii.calc_lagradii(lag_radii.tabi)
```

## Development

### Code Style

The project follows PEP 8 style guidelines. Configuration is provided for:
- **Black**: Code formatting (line length: 100)
- **isort**: Import sorting
- **pylint**: Code analysis

### Running Tests

(Test suite setup recommended for future versions)

### Contributing

For contributions, please:
1. Fork the repository
2. Create a feature branch (`git checkout -b feature/your-feature`)
3. Commit your changes (`git commit -am 'Add new feature'`)
4. Push to the branch (`git push origin feature/your-feature`)
5. Create a Pull Request to the `dev` branch

## References

The code implements methods described in:

1. **Smith et al. (2025)**
   - https://ui.adsabs.harvard.edu/abs/2025arXiv250613884S/abstract

2. **Lassen et al. (2026)**
   - https://ui.adsabs.harvard.edu/abs/2026A%26A...706A..85L/abstract

## License

This project is licensed under the MIT License - see the [LICENSE](LICENSE) file for details.

## Contact

For questions or issues, please contact:
**Augusto Lassen** - augusto.lassen@inaf.it
