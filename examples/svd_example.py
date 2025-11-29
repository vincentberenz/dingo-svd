#!/usr/bin/env python
"""Example usage of the dingo.svd sub-package.

This script demonstrates the basic workflow for using the standalone SVD package:
1. Generate SVD basis from training data
2. Validate the basis on test data
3. Compress and decompress data
4. Save and load the basis to/from HDF5
"""

import numpy as np
from dingo_svd import SVDBasis, SVDGenerationConfig, ValidationConfig


def main():
    print("=" * 70)
    print("Dingo SVD Sub-package Example")
    print("=" * 70)

    # Set random seed for reproducibility
    np.random.seed(42)

    # Generate synthetic training data
    print("\n1. Generating synthetic training data...")
    n_train = 500
    n_test = 100
    n_features = 200
    n_components = 50

    training_data = np.random.randn(n_train, n_features)
    test_data = np.random.randn(n_test, n_features)
    print(f"   Training data: {training_data.shape}")
    print(f"   Test data: {test_data.shape}")

    # Create and generate SVD basis
    print(f"\n2. Generating SVD basis with {n_components} components...")
    basis = SVDBasis()
    config = SVDGenerationConfig(
        n_components=n_components,
        method="scipy",
    )
    settings = {
        "example": "svd_demo",
        "n_train": n_train,
        "n_features": n_features,
    }
    basis.generate(training_data, config, settings=settings)
    print(f"   V shape: {basis.V.shape}")
    print(f"   Singular values (first 5): {basis.s[:5]}")

    # Validate the basis
    print("\n3. Validating SVD basis on test data...")
    val_config = ValidationConfig(increment=10, compute_percentiles=True)
    result = basis.validate(test_data, val_config, verbose=True)

    # Compress and decompress data
    print("\n4. Testing compression and decompression...")
    sample_data = test_data[:5]
    compressed = basis.compress(sample_data)
    reconstructed = basis.decompress(compressed)

    compression_ratio = sample_data.size / compressed.size
    relative_error = np.linalg.norm(sample_data - reconstructed) / np.linalg.norm(sample_data)

    print(f"   Original shape: {sample_data.shape}")
    print(f"   Compressed shape: {compressed.shape}")
    print(f"   Compression ratio: {compression_ratio:.2f}x")
    print(f"   Relative reconstruction error: {relative_error:.6f}")

    # Test dict compression (useful for multi-detector data)
    print("\n5. Testing dictionary compression (multi-detector)...")
    data_dict = {
        "H1": np.random.randn(10, n_features),
        "L1": np.random.randn(10, n_features),
        "V1": np.random.randn(10, n_features),
    }
    compressed_dict = basis.compress_dict(data_dict)
    reconstructed_dict = basis.decompress_dict(compressed_dict)

    for ifo in data_dict:
        error = np.linalg.norm(data_dict[ifo] - reconstructed_dict[ifo]) / np.linalg.norm(
            data_dict[ifo]
        )
        print(
            f"   {ifo}: {data_dict[ifo].shape} -> {compressed_dict[ifo].shape}, error: {error:.6f}"
        )

    # Save and load
    print("\n6. Testing save/load to HDF5...")
    filename = "/tmp/example_svd.h5"
    basis.save(filename)
    print(f"   Saved to {filename}")

    basis2 = SVDBasis()
    basis2.load(filename)
    print(f"   Loaded from {filename}")

    # Verify loaded basis
    assert np.allclose(basis.V, basis2.V), "V matrices don't match!"
    assert np.allclose(basis.s, basis2.s), "Singular values don't match!"
    print("   ✓ Loaded basis matches original")

    # Truncate basis
    print(f"\n7. Truncating basis from {basis.n_components} to 20 components...")
    basis2.truncate(20)
    print(f"   New n_components: {basis2.n_components}")
    print(f"   New V shape: {basis2.V.shape}")

    print("\n" + "=" * 70)
    print("✓ All examples completed successfully!")
    print("=" * 70)


if __name__ == "__main__":
    main()
