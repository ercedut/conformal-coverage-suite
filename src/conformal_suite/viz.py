# Author: Emrullah Erce Dutkan

import numpy as np
import matplotlib.pyplot as plt


def plot_coverage_vs_alpha(alphas, coverages, nominal_coverages=None, save_path=None):
    """Plot empirical coverage vs target coverage.

    Args:
        alphas: List of alpha values tested
        coverages: List of empirical coverage rates
        nominal_coverages: List of nominal (1-alpha) values, or None
        save_path: Optional path to save figure
    """
    if nominal_coverages is None:
        nominal_coverages = [1 - a for a in alphas]

    plt.figure(figsize=(8, 6))
    plt.plot(alphas, nominal_coverages, 'k--', label='Target coverage (1-alpha)', linewidth=2)
    plt.plot(alphas, coverages, 'o-', label='Empirical coverage', linewidth=2, markersize=8)
    plt.xlabel('Alpha (miscoverage level)', fontsize=12)
    plt.ylabel('Coverage', fontsize=12)
    plt.title('Coverage vs Alpha', fontsize=14)
    plt.legend(fontsize=11)
    plt.grid(True, alpha=0.3)
    plt.tight_layout()

    if save_path:
        plt.savefig(save_path, dpi=150, bbox_inches='tight')
        plt.close()
    else:
        plt.show()


def plot_width_vs_alpha(alphas, widths, metric_name='Average Width', save_path=None):
    """Plot interval width or set size vs alpha.

    Args:
        alphas: List of alpha values tested
        widths: List of average widths/sizes
        metric_name: Name of metric for y-axis label
        save_path: Optional path to save figure
    """
    plt.figure(figsize=(8, 6))
    plt.plot(alphas, widths, 'o-', linewidth=2, markersize=8)
    plt.xlabel('Alpha (miscoverage level)', fontsize=12)
    plt.ylabel(metric_name, fontsize=12)
    plt.title(f'{metric_name} vs Alpha', fontsize=14)
    plt.grid(True, alpha=0.3)
    plt.tight_layout()

    if save_path:
        plt.savefig(save_path, dpi=150, bbox_inches='tight')
        plt.close()
    else:
        plt.show()


def plot_stratified_coverage(strata_results, save_path=None):
    """Plot stratified coverage as bar chart.

    Args:
        strata_results: List of dictionaries from stratify_coverage()
        save_path: Optional path to save figure
    """
    strata_names = [s['stratum'] for s in strata_results]
    coverages = [s['coverage'] for s in strata_results]
    counts = [s['count'] for s in strata_results]

    fig, ax1 = plt.subplots(figsize=(10, 6))

    x = np.arange(len(strata_names))
    width = 0.6

    # Coverage bars
    bars = ax1.bar(x, coverages, width, label='Coverage', alpha=0.8)
    ax1.set_ylabel('Coverage', fontsize=12)
    ax1.set_xlabel('Stratum', fontsize=12)
    ax1.set_title('Stratified Coverage', fontsize=14)
    ax1.set_xticks(x)
    ax1.set_xticklabels(strata_names, rotation=45, ha='right')
    ax1.axhline(y=0.9, color='r', linestyle='--', linewidth=2, label='Target (0.9)')
    ax1.set_ylim([0, 1.05])
    ax1.legend(loc='upper left', fontsize=10)
    ax1.grid(True, alpha=0.3, axis='y')

    # Add count annotations
    for i, (bar, count) in enumerate(zip(bars, counts)):
        height = bar.get_height()
        ax1.text(bar.get_x() + bar.get_width()/2., height + 0.02,
                f'n={count}', ha='center', va='bottom', fontsize=9)

    plt.tight_layout()

    if save_path:
        plt.savefig(save_path, dpi=150, bbox_inches='tight')
        plt.close()
    else:
        plt.show()


def plot_score_histogram(scores, quantile=None, alpha=None, save_path=None):
    """Plot histogram of calibration scores.

    Args:
        scores: Calibration nonconformity scores
        quantile: Optional conformal quantile threshold to mark
        alpha: Optional alpha value for title
        save_path: Optional path to save figure
    """
    plt.figure(figsize=(8, 6))
    plt.hist(scores, bins=30, alpha=0.7, edgecolor='black')

    if quantile is not None:
        plt.axvline(quantile, color='r', linestyle='--', linewidth=2,
                   label=f'Conformal quantile (alpha={alpha:.2f})')
        plt.legend(fontsize=11)

    plt.xlabel('Nonconformity Score', fontsize=12)
    plt.ylabel('Frequency', fontsize=12)
    plt.title('Calibration Score Distribution', fontsize=14)
    plt.grid(True, alpha=0.3, axis='y')
    plt.tight_layout()

    if save_path:
        plt.savefig(save_path, dpi=150, bbox_inches='tight')
        plt.close()
    else:
        plt.show()


def plot_regression_intervals(X, y_true, lower, upper, max_points=100,
                              feature_idx=0, save_path=None):
    """Plot regression prediction intervals.

    Args:
        X: Features, shape (n, n_features)
        y_true: True targets, shape (n,)
        lower: Lower bounds, shape (n,)
        upper: Upper bounds, shape (n,)
        max_points: Maximum number of points to plot
        feature_idx: Feature index to use for x-axis
        save_path: Optional path to save figure
    """
    if len(y_true) > max_points:
        idx = np.random.choice(len(y_true), max_points, replace=False)
        X = X[idx]
        y_true = y_true[idx]
        lower = lower[idx]
        upper = upper[idx]

    # Sort by feature for cleaner plot
    sort_idx = np.argsort(X[:, feature_idx])
    x_plot = X[sort_idx, feature_idx]
    y_plot = y_true[sort_idx]
    lower_plot = lower[sort_idx]
    upper_plot = upper[sort_idx]

    plt.figure(figsize=(10, 6))
    plt.fill_between(x_plot, lower_plot, upper_plot, alpha=0.3, label='Prediction interval')
    plt.scatter(x_plot, y_plot, c='black', s=20, label='True values', zorder=5)
    plt.xlabel(f'Feature {feature_idx}', fontsize=12)
    plt.ylabel('Target', fontsize=12)
    plt.title('Prediction Intervals', fontsize=14)
    plt.legend(fontsize=11)
    plt.grid(True, alpha=0.3)
    plt.tight_layout()

    if save_path:
        plt.savefig(save_path, dpi=150, bbox_inches='tight')
        plt.close()
    else:
        plt.show()
