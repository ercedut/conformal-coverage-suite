# Author: Emrullah Erce Dutkan

import numpy as np


def validate_inputs(X, y=None):
    """Validate input arrays.

    Args:
        X: Features array
        y: Optional target array

    Raises:
        ValueError: If inputs have incompatible shapes or types
    """
    if not isinstance(X, np.ndarray):
        raise ValueError(f"X must be a numpy array, got {type(X)}")

    if X.ndim == 1:
        X = X.reshape(-1, 1)
    elif X.ndim != 2:
        raise ValueError(f"X must be 1D or 2D, got shape {X.shape}")

    if y is not None:
        if not isinstance(y, np.ndarray):
            raise ValueError(f"y must be a numpy array, got {type(y)}")
        if y.ndim != 1:
            raise ValueError(f"y must be 1D, got shape {y.shape}")
        if len(X) != len(y):
            raise ValueError(f"X and y must have same length, got {len(X)} and {len(y)}")

    return X, y


def validate_alpha(alpha):
    """Validate miscoverage level alpha.

    Args:
        alpha: Miscoverage level, must be in (0, 1)

    Raises:
        ValueError: If alpha is not in valid range
    """
    if not (0 < alpha < 1):
        raise ValueError(f"alpha must be in (0, 1), got {alpha}")


def conformal_quantile(scores, alpha):
    """Compute conformal prediction quantile.

    Under exchangeability, the (1-alpha) quantile of calibration scores
    guarantees marginal coverage of at least 1-alpha.

    The quantile index is ceil((n+1)*(1-alpha))/n, which ensures
    finite-sample validity.

    Args:
        scores: Calibration nonconformity scores, shape (n,)
        alpha: Miscoverage level

    Returns:
        Quantile threshold
    """
    n = len(scores)
    # Finite-sample correction: ceil((n+1)*(1-alpha)) / n
    # This is equivalent to the (1-alpha') empirical quantile where
    # alpha' = (floor((n+1)*alpha)) / n
    q_level = np.ceil((n + 1) * (1 - alpha)) / n
    # Clip to [0, 1] to handle edge cases when n is very small
    q_level = min(q_level, 1.0)
    return np.quantile(scores, q_level)


def compute_coverage(y_true, lower, upper):
    """Compute empirical coverage for regression intervals.

    Args:
        y_true: True target values, shape (n,)
        lower: Lower bounds, shape (n,)
        upper: Upper bounds, shape (n,)

    Returns:
        Empirical coverage rate
    """
    return np.mean((y_true >= lower) & (y_true <= upper))


def compute_set_coverage(y_true, prediction_sets):
    """Compute empirical coverage for classification sets.

    Args:
        y_true: True class labels, shape (n,)
        prediction_sets: Boolean array [n, n_classes] where entry [i,k]=True
                        means class k is in the prediction set for sample i

    Returns:
        Empirical coverage rate
    """
    n = len(y_true)
    covered = np.array([prediction_sets[i, y_true[i]] for i in range(n)])
    return np.mean(covered)
