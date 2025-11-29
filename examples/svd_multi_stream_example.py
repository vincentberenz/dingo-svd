#!/usr/bin/env python3
"""
Example demonstrating generate_svd_bases_from_dict for multi-stream data.

This example shows how to use the generic SVD function to generate bases
for multiple data streams (e.g., different interferometers in gravitational
wave detection, or different sensors in a generic application).
"""

import numpy as np
import pandas as pd
from dingo_svd import (
    SVDGenerationConfig,
    ValidationConfig,
    generate_svd_bases_from_dict,
)


def main():
    print("=" * 70)
    print("SVD Multi-Stream Example")
    print("=" * 70)

    # Set random seed for reproducibility
    np.random.seed(42)

    # Generate synthetic complex-valued data for two streams (e.g., interferometers)
    # In a real GW application, these would be waveform strains
    n_samples = 1000
    n_features = 500

    print(f"\nGenerating synthetic complex data:")
    print(f"  Number of samples: {n_samples}")
    print(f"  Number of features: {n_features}")
    print(f"  Data streams: H1, L1 (simulating two interferometers)")

    # Generate complex data (like GW waveforms)
    h1_data = np.random.randn(n_samples, n_features) + 1j * np.random.randn(n_samples, n_features)
    l1_data = np.random.randn(n_samples, n_features) + 1j * np.random.randn(n_samples, n_features)

    # Create dictionary of data streams
    data_dict = {"H1": h1_data, "L1": l1_data}

    # Create optional parameter labels (like physical parameters for GW)
    parameters = pd.DataFrame(
        {
            "mass_1": np.random.uniform(10, 50, n_samples),
            "mass_2": np.random.uniform(10, 50, n_samples),
            "distance": np.random.uniform(100, 1000, n_samples),
        }
    )

    # Example 1: Generate SVD bases without validation
    print("\n" + "-" * 70)
    print("Example 1: Generate SVD bases (no validation)")
    print("-" * 70)

    svd_config = SVDGenerationConfig(n_components=100, method="scipy")

    bases_simple = generate_svd_bases_from_dict(data_dict, svd_config, verbose=True)

    print(f"\nResults:")
    for name, basis in bases_simple.items():
        print(f"  {name}: {basis.n_components} components, V shape = {basis.V.shape}")

    # Example 2: With training/validation split
    print("\n" + "-" * 70)
    print("Example 2: Generate SVD bases with validation")
    print("-" * 70)

    svd_config = SVDGenerationConfig(n_components=100, method="scipy")
    validation_config = ValidationConfig(increment=25)

    bases_validated = generate_svd_bases_from_dict(
        data_dict,
        svd_config,
        num_training_samples=800,
        num_validation_samples=200,
        validation_config=validation_config,
        labels=parameters,
        verbose=True,
    )

    print(f"\nValidation Results Summary:")
    for name, basis in bases_validated.items():
        print(f"\n  {name}:")
        if basis.mismatches is not None and not basis.mismatches.empty:
            # Print summary of validation at n=100
            col = "mismatch_n=100"
            if col in basis.mismatches.columns:
                mismatches = basis.mismatches[col]
                print(f"    Mean mismatch (n=100): {np.mean(mismatches):.2e}")
                print(f"    Max mismatch (n=100):  {np.max(mismatches):.2e}")
                print(f"    Median mismatch (n=100): {np.median(mismatches):.2e}")
            else:
                print(f"    Available columns: {list(basis.mismatches.columns)}")
        else:
            print(f"    No validation results available")

    # Example 3: Compress and decompress data
    print("\n" + "-" * 70)
    print("Example 3: Compress and decompress test data")
    print("-" * 70)

    # Use the validated basis for H1
    basis_h1 = bases_validated["H1"]

    # Generate test data
    test_data = np.random.randn(10, n_features) + 1j * np.random.randn(10, n_features)

    # Compress
    compressed = basis_h1.compress(test_data)
    print(f"Original shape: {test_data.shape}")
    print(f"Compressed shape: {compressed.shape}")

    # Decompress
    reconstructed = basis_h1.decompress(compressed)
    print(f"Reconstructed shape: {reconstructed.shape}")

    # Compute reconstruction error
    error = np.linalg.norm(test_data - reconstructed, axis=1) / np.linalg.norm(test_data, axis=1)
    print(f"Mean reconstruction error: {np.mean(error):.2e}")
    print(f"Max reconstruction error: {np.max(error):.2e}")

    # Example 4: Save and load
    print("\n" + "-" * 70)
    print("Example 4: Save and load SVD basis")
    print("-" * 70)

    import os
    import tempfile

    from dingo_svd import SVDBasis

    # Save to temporary file
    with tempfile.TemporaryDirectory() as tmpdir:
        filepath = os.path.join(tmpdir, "svd_h1.h5")
        basis_h1.save(filepath)
        print(f"Saved SVD basis to: {filepath}")

        # Load back
        loaded_basis = SVDBasis.from_file(filepath)
        print(f"Loaded SVD basis: {loaded_basis.n_components} components")

        # Verify they are the same
        assert np.allclose(basis_h1.V, loaded_basis.V)
        assert np.allclose(basis_h1.s, loaded_basis.s)
        print("Verification: Original and loaded bases are identical ✓")

    print("\n" + "=" * 70)
    print("All examples completed successfully!")
    print("=" * 70)


if __name__ == "__main__":
    main()
