# Author: Emrullah Erce Dutkan

import numpy as np


def stratify_coverage(y_true, lower=None, upper=None, prediction_sets=None,
                      stratifier='auto', n_bins=5):
    """Compute stratified coverage diagnostics.

    Conformal prediction provides marginal coverage guarantees under
    exchangeability, but does not guarantee conditional coverage.
    Stratified coverage is a diagnostic tool to examine coverage across
    different subgroups.

    Args:
        y_true: True labels/targets, shape (n,)
        lower: Lower bounds for regression, shape (n,) or None
        upper: Upper bounds for regression, shape (n,) or None
        prediction_sets: Boolean array [n, n_classes] for classification, or None
        stratifier: Stratification method:
            - 'y_quantiles': by target value quantiles (regression)
            - 'width': by interval width quantiles (regression)
            - 'class': by true class label (classification)
            - 'auto': choose based on task type
        n_bins: Number of bins for quantile-based stratification

    Returns:
        List of dictionaries, one per stratum, with:
            - stratum: identifier for the stratum
            - coverage: coverage in this stratum
            - avg_width or avg_set_size: average width/size
            - count: number of samples in stratum
    """
    n = len(y_true)

    # Determine task type
    is_regression = lower is not None and upper is not None
    is_classification = prediction_sets is not None

    if not is_regression and not is_classification:
        raise ValueError("Must provide either (lower, upper) or prediction_sets")

    if stratifier == 'auto':
        stratifier = 'y_quantiles' if is_regression else 'class'

    # Compute coverage indicators
    if is_regression:
        covered = (y_true >= lower) & (y_true <= upper)
        widths = upper - lower
    else:
        covered = np.array([prediction_sets[i, y_true[i]] for i in range(n)])
        set_sizes = np.sum(prediction_sets, axis=1)

    # Stratify
    if stratifier == 'y_quantiles' and is_regression:
        # Stratify by target value quantiles
        quantiles = np.linspace(0, 1, n_bins + 1)
        bins = np.quantile(y_true, quantiles)
        bins[-1] += 1e-10  # ensure last bin includes max value
        strata = np.digitize(y_true, bins[1:])

        results = []
        for i in range(n_bins):
            mask = (strata == i)
            if np.sum(mask) == 0:
                continue

            results.append({
                'stratum': f'y_quantile_{i+1}',
                'y_range': f'[{bins[i]:.2f}, {bins[i+1]:.2f})',
                'coverage': float(np.mean(covered[mask])),
                'avg_width': float(np.mean(widths[mask])),
                'count': int(np.sum(mask)),
            })

    elif stratifier == 'width' and is_regression:
        # Stratify by interval width quantiles
        quantiles = np.linspace(0, 1, n_bins + 1)
        bins = np.quantile(widths, quantiles)
        bins[-1] += 1e-10
        strata = np.digitize(widths, bins[1:])

        results = []
        for i in range(n_bins):
            mask = (strata == i)
            if np.sum(mask) == 0:
                continue

            results.append({
                'stratum': f'width_quantile_{i+1}',
                'width_range': f'[{bins[i]:.2f}, {bins[i+1]:.2f})',
                'coverage': float(np.mean(covered[mask])),
                'avg_width': float(np.mean(widths[mask])),
                'count': int(np.sum(mask)),
            })

    elif stratifier == 'class' and is_classification:
        # Stratify by true class label
        unique_classes = np.unique(y_true)

        results = []
        for cls in unique_classes:
            mask = (y_true == cls)
            if np.sum(mask) == 0:
                continue

            results.append({
                'stratum': f'class_{cls}',
                'coverage': float(np.mean(covered[mask])),
                'avg_set_size': float(np.mean(set_sizes[mask])),
                'count': int(np.sum(mask)),
            })

    else:
        raise ValueError(f"Invalid stratifier '{stratifier}' for task type")

    return results
