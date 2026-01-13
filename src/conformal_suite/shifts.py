# Author: Emrullah Erce Dutkan

import numpy as np


def apply_covariate_shift(X_cal, X_test, shift_type='mean', shift_magnitude=1.0,
                          feature_idx=0, random_state=None):
    """Apply covariate shift to test data.

    This simulates distribution shift where the test feature distribution
    differs from calibration. Under such shift, exchangeability is violated
    and coverage guarantees may fail.

    Args:
        X_cal: Calibration features, shape (n_cal, n_features)
        X_test: Test features, shape (n_test, n_features)
        shift_type: Type of shift:
            - 'mean': shift mean of selected feature
            - 'scale': scale variance of selected feature
        shift_magnitude: Magnitude of shift (additive for mean, multiplicative for scale)
        feature_idx: Index of feature to shift
        random_state: Random seed

    Returns:
        X_test_shifted: Shifted test features
        shift_info: Dictionary describing the shift applied
    """
    if random_state is not None:
        np.random.seed(random_state)

    X_test_shifted = X_test.copy()

    if shift_type == 'mean':
        # Shift mean of feature
        cal_mean = np.mean(X_cal[:, feature_idx])
        X_test_shifted[:, feature_idx] += shift_magnitude * np.std(X_cal[:, feature_idx])

        shift_info = {
            'type': 'mean_shift',
            'feature_idx': feature_idx,
            'cal_mean': float(cal_mean),
            'test_mean_before': float(np.mean(X_test[:, feature_idx])),
            'test_mean_after': float(np.mean(X_test_shifted[:, feature_idx])),
            'shift_magnitude': shift_magnitude,
        }

    elif shift_type == 'scale':
        # Scale variance of feature
        test_mean = np.mean(X_test[:, feature_idx])
        X_test_shifted[:, feature_idx] = test_mean + \
            (X_test[:, feature_idx] - test_mean) * shift_magnitude

        shift_info = {
            'type': 'scale_shift',
            'feature_idx': feature_idx,
            'cal_std': float(np.std(X_cal[:, feature_idx])),
            'test_std_before': float(np.std(X_test[:, feature_idx])),
            'test_std_after': float(np.std(X_test_shifted[:, feature_idx])),
            'shift_magnitude': shift_magnitude,
        }

    else:
        raise ValueError(f"Unknown shift_type: {shift_type}")

    return X_test_shifted, shift_info


def apply_label_noise(y_test, noise_type='gaussian', noise_level=0.5,
                      flip_probability=0.1, n_classes=None, random_state=None):
    """Apply label noise to test targets.

    This simulates target shift where test labels are corrupted.
    Under such shift, exchangeability is violated and coverage may degrade.

    Args:
        y_test: Test targets (continuous for regression, discrete for classification)
        noise_type: Type of noise:
            - 'gaussian': add Gaussian noise (regression)
            - 'uniform': add uniform noise (regression)
            - 'flip': randomly flip class labels (classification)
        noise_level: Standard deviation for Gaussian, range for uniform
        flip_probability: Probability of flipping label (for 'flip' type)
        n_classes: Number of classes (required for 'flip' type)
        random_state: Random seed

    Returns:
        y_test_noisy: Corrupted test targets
        noise_info: Dictionary describing the noise applied
    """
    if random_state is not None:
        np.random.seed(random_state)

    y_test_noisy = y_test.copy()

    if noise_type == 'gaussian':
        # Add Gaussian noise (regression)
        noise = np.random.normal(0, noise_level, size=len(y_test))
        y_test_noisy = y_test + noise

        noise_info = {
            'type': 'gaussian_noise',
            'noise_level': noise_level,
            'mean_absolute_change': float(np.mean(np.abs(noise))),
        }

    elif noise_type == 'uniform':
        # Add uniform noise (regression)
        noise = np.random.uniform(-noise_level, noise_level, size=len(y_test))
        y_test_noisy = y_test + noise

        noise_info = {
            'type': 'uniform_noise',
            'noise_level': noise_level,
            'mean_absolute_change': float(np.mean(np.abs(noise))),
        }

    elif noise_type == 'flip':
        # Flip class labels (classification)
        if n_classes is None:
            raise ValueError("n_classes must be provided for flip noise")

        n_flips = 0
        for i in range(len(y_test)):
            if np.random.rand() < flip_probability:
                # Flip to a different random class
                original = y_test[i]
                candidates = [c for c in range(n_classes) if c != original]
                y_test_noisy[i] = np.random.choice(candidates)
                n_flips += 1

        noise_info = {
            'type': 'label_flip',
            'flip_probability': flip_probability,
            'actual_flips': n_flips,
            'actual_flip_rate': float(n_flips / len(y_test)),
        }

    else:
        raise ValueError(f"Unknown noise_type: {noise_type}")

    return y_test_noisy, noise_info
