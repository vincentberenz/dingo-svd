# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

## Repository Overview

**dingo-svd** is a standalone SVD (Singular Value Decomposition) sub-package for compressing high-dimensional data, designed to be completely independent of the main dingo gravitational wave inference package.

### Key Features

- **Zero Dependencies on Dingo**: Independent of `dingo.core`, `dingo.gw`, and `dingo.pipe`
- **Type-Safe Architecture**: Full type hints throughout using dataclasses
- **Immutable Design**: `SVDBasis` is a frozen dataclass - all operations return new instances
- **HDF5 I/O**: Compatible with dingo's existing file format conventions
- **Parallel Processing**: Built-in multiprocessing utilities with thread limits
- **Supports Complex Data**: Works with both real and complex-valued arrays (important for GW waveforms)

## Development Commands

### Package Installation

```bash
# Install in development mode
pip install -e .

# Install with development dependencies
pip install -e ".[dev]"
```

### Testing

```bash
# Run all tests
pytest tests/

# Run specific test file
pytest tests/test_basis.py -v

# Run tests with verbose logging
pytest tests/ -v --log-cli-level=WARNING

# Run a single test
pytest tests/test_basis.py::TestSVDBasisCreation::test_from_training_data_real -v

# Run tests with coverage
pytest tests/ --cov=dingo_svd --cov-report=html --cov-report=term
```

### Code Quality

```bash
# Format code with black and isort
black dingo_svd/ tests/ examples/
isort dingo_svd/ tests/ examples/

# Check formatting without making changes
black --check dingo_svd/ tests/ examples/
isort --check-only dingo_svd/ tests/ examples/

# Type checking with mypy
mypy dingo_svd/
```

### Building and Distribution

```bash
# Build distribution packages
python -m build

# Clean build artifacts
rm -rf build/ dist/ *.egg-info .pytest_cache/ .mypy_cache/
```

## Architecture

### Core Design Principles

1. **Immutability**: `SVDBasis` is a frozen dataclass that cannot be modified after creation. Operations like `truncate()` and `validate()` return new instances rather than modifying in place.

2. **Type Safety**: Uses dataclasses instead of dictionaries for all configurations and results:
   - `SVDGenerationConfig` - SVD generation parameters
   - `ValidationConfig` - Validation parameters
   - `ParallelConfig` - Parallel processing parameters
   - `SVDMetadata` - Optional metadata storage
   - `SVDDecompositionResult` - SVD decomposition results
   - `ValidationResult` - Validation results
   - `CompressionResult` / `DecompressionResult` - Compression operation results

3. **Factory Pattern**: `SVDBasis` uses static factory methods for creation:
   - `SVDBasis.from_training_data(data, config)` - Generate from training data
   - `SVDBasis.from_file(filename)` - Load from HDF5 file
   - `SVDBasis.from_dict(d)` - Create from dictionary

4. **Separation of Concerns**: Each module has a single responsibility:
   - `basis.py` - High-level `SVDBasis` interface
   - `config.py` - Configuration dataclasses
   - `results.py` - Result dataclasses
   - `decomposition.py` - Core SVD algorithms (scipy/random methods)
   - `compression.py` - Compress/decompress operations
   - `validation.py` - Validation and mismatch computation
   - `io.py` - HDF5 I/O operations
   - `parallel.py` - Multiprocessing utilities
   - `utils.py` - Helper functions

### Data Flow

The typical workflow follows this pattern:

1. **Generation**: Training data → `SVDBasis.from_training_data()` → `SVDBasis` instance
2. **Compression**: Data array → `basis.compress(data)` → SVD coefficients
3. **Decompression**: Coefficients → `basis.decompress(coeffs)` → Reconstructed data
4. **Validation**: Test data → `basis.validate(data, config)` → New `SVDBasis` with mismatches + `ValidationResult`
5. **Persistence**: `basis.save(filename)` → HDF5 file or `SVDBasis.from_file(filename)` → `SVDBasis`

### SVD Methods

Two SVD algorithms are available via the `method` parameter in `SVDGenerationConfig`:

1. **`scipy`** (default): Deterministic, uses `scipy.linalg.svd`
   - Complexity: O(mn²) for m×n matrix
   - Suitable for smaller datasets or when exact reproducibility is critical
   - Works with complex-valued arrays

2. **`random`**: Randomized SVD using `sklearn.utils.extmath.randomized_svd`
   - Complexity: O(mnk + k²(m+n)) for k components
   - Much faster for large datasets when k << min(m,n)
   - **Important**: Requires scikit-learn ≤ 1.1.3 for complex-valued arrays
   - Use `random_state` parameter for reproducibility

### HDF5 File Format

Files are compatible with dingo's conventions:

- **Datasets**:
  - `V` - Right singular vectors (n_features, n_components)
  - `s` - Singular values (n_components,) in descending order
  - `mismatches` - Validation DataFrame (optional, stored as structured array)

- **Attributes**:
  - `n_components` - Number of components
  - `method` - SVD method used ("scipy" or "random")
  - `dataset_type` - Always "svd_basis"
  - `settings` - String representation of metadata dict (dingo convention)

### Multi-Stream Support

For applications with multiple data streams (e.g., multiple gravitational wave detectors H1, L1, V1), use `generate_svd_bases_from_dict()`:

```python
from dingo.svd import generate_svd_bases_from_dict, SVDGenerationConfig

data_dict = {
    "H1": h1_data,  # shape: (n_samples, n_features)
    "L1": l1_data,
}

config = SVDGenerationConfig(n_components=100, method="scipy")
bases = generate_svd_bases_from_dict(data_dict, config)

# Returns dict: {"H1": SVDBasis, "L1": SVDBasis}
```

This function automatically handles train/validation splits and can validate each basis independently.

## Important Implementation Notes

### Immutability Pattern

Since `SVDBasis` is frozen, operations that appear to modify state actually return new instances:

```python
basis = SVDBasis.from_training_data(data, config)

# Returns NEW instance with validation results
validated_basis, result = basis.validate(test_data, val_config)

# Returns NEW instance with fewer components
truncated_basis = basis.truncate(50)

# Original basis is unchanged
assert basis.n_components != truncated_basis.n_components
```

### Complex Number Support

The package fully supports complex-valued arrays (important for gravitational wave applications):

- SVD operations preserve complex dtypes
- Compression uses conjugate transpose correctly: `Vh = V.T.conj()`
- HDF5 I/O handles complex arrays natively
- Validation computes mismatches for complex data correctly

### Mismatch Computation

Validation computes reconstruction mismatch at different truncation levels:

```
mismatch = ||original - reconstructed||² / ||original||²
```

Results are stored in a pandas DataFrame with columns:
- Parameter labels (if provided during validation)
- `mismatch_n={k}` for each truncation level k tested

### Thread Limits

For parallel processing, use `ParallelConfig.thread_limits` to control BLAS threading. This prevents oversubscription when using multiprocessing:

```python
from dingo.svd.parallel import parallel_map

config = ParallelConfig(num_workers=4, thread_limits=1)
results = parallel_map(func, data_list, config)
```

## Testing

Tests use pytest fixtures for reusable test data:

- `real_training_data` - Real-valued test arrays
- `complex_training_data` - Complex-valued test arrays
- `real_svd_basis` - Pre-generated real SVD basis
- `complex_svd_basis` - Pre-generated complex SVD basis

Each module has comprehensive unit tests:
- `test_basis.py` - SVDBasis class operations
- `test_decomposition.py` - SVD algorithms
- `test_compression.py` - Compress/decompress operations
- `test_validation.py` - Validation and mismatch computation
- `test_io.py` - HDF5 save/load
- `test_parallel.py` - Parallel processing
- `test_utils.py` - Utility functions

## Examples

Two comprehensive examples are provided:

1. **`examples/svd_example.py`**: Basic workflow with single data stream
   - Generate SVD basis
   - Validate on test data
   - Compress/decompress
   - Save/load from HDF5
   - Truncate to fewer components

2. **`examples/svd_multi_stream_example.py`**: Multi-stream workflow
   - Generate bases for multiple streams (H1, L1 detectors)
   - Train/validation splits
   - Per-stream validation
   - Dictionary compression/decompression

Run examples with:
```bash
python examples/svd_example.py
python examples/svd_multi_stream_example.py
```

## Compatibility Notes

- **Python Version**: Requires Python >= 3.8
- **scikit-learn**: Use ≤ 1.1.3 if using `method="random"` with complex arrays
- **dingo File Format**: HDF5 files are backward-compatible with dingo's conventions
- The package is designed to eventually replace SVD functionality in the main dingo codebase

## Package Structure

```
dingo-svd/
├── dingo_svd/           # Main package directory
│   ├── __init__.py      # Public API exports
│   ├── __version__.py   # Version information
│   ├── basis.py         # SVDBasis class
│   ├── config.py        # Configuration dataclasses
│   ├── results.py       # Result dataclasses
│   ├── decomposition.py # Core SVD algorithms
│   ├── compression.py   # Compress/decompress operations
│   ├── validation.py    # Validation and mismatch computation
│   ├── io.py            # HDF5 I/O operations
│   ├── parallel.py      # Multiprocessing utilities
│   ├── utils.py         # Helper functions
│   └── py.typed         # PEP 561 type hint marker
├── tests/               # Test suite
├── examples/            # Example scripts
├── pyproject.toml       # Package configuration (PEP 517/518)
├── setup.py             # Backwards-compatible setup script
├── LICENSE              # MIT License
├── README.md            # Package documentation
├── CLAUDE.md            # This file
└── .gitignore           # Git ignore patterns
```

### Configuration

- **pyproject.toml**: Complete package configuration following modern Python standards (PEP 517/518)
  - Build system requirements (setuptools, wheel)
  - Project metadata (name, version, dependencies, etc.)
  - Tool configurations (black, isort, mypy, pytest)
  - All package settings in a single file

- **setup.py**: Minimal backwards-compatible script that delegates to pyproject.toml
