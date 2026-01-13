# Author: Emrullah Erce Dutkan

import numpy as np


def compute_regression_metrics(y_true, lower, upper):
    """Compute regression conformal prediction metrics.

    Args:
        y_true: True target values, shape (n,)
        lower: Lower bounds, shape (n,)
        upper: Upper bounds, shape (n,)

    Returns:
        Dictionary with:
            - coverage: empirical coverage rate
            - avg_width: average interval width
            - median_width: median interval width
    """
    covered = (y_true >= lower) & (y_true <= upper)
    widths = upper - lower

    return {
        'coverage': float(np.mean(covered)),
        'avg_width': float(np.mean(widths)),
        'median_width': float(np.median(widths)),
    }


def compute_classification_metrics(y_true, prediction_sets):
    """Compute classification conformal prediction metrics.

    Args:
        y_true: True class labels, shape (n,)
        prediction_sets: Boolean array [n, n_classes]

    Returns:
        Dictionary with:
            - coverage: empirical coverage rate
            - avg_set_size: average prediction set size
            - median_set_size: median prediction set size
            - size_distribution: histogram of set sizes
    """
    n = len(y_true)

    # Check coverage
    covered = np.array([prediction_sets[i, y_true[i]] for i in range(n)])

    # Compute set sizes
    set_sizes = np.sum(prediction_sets, axis=1)

    # Size distribution
    unique_sizes, counts = np.unique(set_sizes, return_counts=True)
    size_dist = {int(size): int(count) for size, count in zip(unique_sizes, counts)}

    return {
        'coverage': float(np.mean(covered)),
        'avg_set_size': float(np.mean(set_sizes)),
        'median_set_size': float(np.median(set_sizes)),
        'size_distribution': size_dist,
    }
