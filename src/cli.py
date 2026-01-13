# Author: Emrullah Erce Dutkan

import argparse
import sys
import os
import numpy as np
from pathlib import Path

# Add src directory to path for imports
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from conformal_suite import (
    SplitConformalRegressor,
    KFoldJackknifePlusRegressor,
    SplitConformalClassifier,
    compute_regression_metrics,
    compute_classification_metrics,
    stratify_coverage,
    apply_covariate_shift,
    apply_label_noise
)
from conformal_suite.datasets import (
    load_regression_data,
    load_classification_data,
    create_time_series_features,
    generate_synthetic_ar1
)
from conformal_suite.viz import (
    plot_coverage_vs_alpha,
    plot_stratified_coverage,
    plot_score_histogram,
    plot_regression_intervals
)
from conformal_suite.io import save_metrics

from sklearn.linear_model import Ridge, LogisticRegression
from sklearn.ensemble import RandomForestRegressor, RandomForestClassifier


def get_base_model(task, model_name):
    """Get base model instance.

    Args:
        task: 'regression' or 'classification'
        model_name: Model identifier

    Returns:
        Base model instance
    """
    if task == 'regression':
        if model_name == 'ridge':
            return Ridge(alpha=1.0, random_state=42)
        elif model_name == 'rf':
            return RandomForestRegressor(n_estimators=100, random_state=42, max_depth=10)
        else:
            raise ValueError(f"Unknown regression model: {model_name}")

    elif task == 'classification':
        if model_name == 'logreg':
            return LogisticRegression(random_state=42, max_iter=1000)
        elif model_name == 'rf':
            return RandomForestClassifier(n_estimators=100, random_state=42, max_depth=10)
        else:
            raise ValueError(f"Unknown classification model: {model_name}")

    else:
        raise ValueError(f"Unknown task: {task}")


def run_regression(args):
    """Run regression conformal prediction.

    Args:
        args: Command line arguments
    """
    print(f"\n{'='*70}")
    print(f"Conformal Regression: {args.method.upper()}")
    print(f"{'='*70}\n")

    # Load data
    print(f"Loading dataset: {args.dataset}")
    if args.dataset in ['diabetes', 'california']:
        data = load_regression_data(args.dataset, random_state=args.seed)
    elif args.dataset == 'ar1':
        # Time series
        series = generate_synthetic_ar1(n=500, random_state=args.seed)
        X, y = create_time_series_features(series, n_lags=5)
        # Manual split
        n_train = int(0.6 * len(y))
        n_cal = int(0.2 * len(y))
        data = {
            'X_train': X[:n_train],
            'y_train': y[:n_train],
            'X_cal': X[n_train:n_train+n_cal],
            'y_cal': y[n_train:n_train+n_cal],
            'X_test': X[n_train+n_cal:],
            'y_test': y[n_train+n_cal:],
            'description': 'Synthetic AR(1) time series'
        }
        print("WARNING: Time series data violates exchangeability assumption.")
        print("         Coverage is an empirical diagnostic, not a guarantee.\n")
    else:
        raise ValueError(f"Unknown dataset: {args.dataset}")

    print(f"Dataset: {data['description']}")
    print(f"Train size: {len(data['y_train'])}")
    print(f"Calibration size: {len(data['y_cal'])}")
    print(f"Test size: {len(data['y_test'])}\n")

    # Apply shift if requested
    if args.shift:
        print(f"Applying distribution shift: {args.shift}")
        if args.shift == 'covariate':
            data['X_test'], shift_info = apply_covariate_shift(
                data['X_cal'], data['X_test'],
                shift_type='mean', shift_magnitude=2.0,
                feature_idx=0, random_state=args.seed
            )
            print(f"Shift details: {shift_info}\n")
        elif args.shift == 'label':
            noise_std = np.std(data['y_cal']) * 0.5
            data['y_test'], noise_info = apply_label_noise(
                data['y_test'],
                noise_type='gaussian', noise_level=noise_std,
                random_state=args.seed
            )
            print(f"Noise details: {noise_info}\n")

    # Get base model
    base_model = get_base_model('regression', args.base)
    print(f"Base model: {type(base_model).__name__}\n")

    # Fit conformal model
    print(f"Training conformal predictor (alpha={args.alpha})...")

    if args.method == 'split':
        model = SplitConformalRegressor()
        model.fit(data['X_train'], data['y_train'], base_model)
        model.calibrate(data['X_cal'], data['y_cal'], args.alpha)
        lower, upper = model.predict_interval(data['X_test'])

    elif args.method == 'jackknife_plus':
        # Combine train and calibration for jackknife+
        X_full = np.vstack([data['X_train'], data['X_cal']])
        y_full = np.hstack([data['y_train'], data['y_cal']])

        model = KFoldJackknifePlusRegressor()
        model.fit(X_full, y_full, args.alpha, base_model, n_splits=5, random_state=args.seed)
        lower, upper = model.predict_interval(data['X_test'])

    else:
        raise ValueError(f"Unknown method: {args.method}")

    # Compute metrics
    print("\nComputing metrics...")
    metrics = compute_regression_metrics(data['y_test'], lower, upper)

    print(f"\n{'='*70}")
    print("RESULTS")
    print(f"{'='*70}")
    print(f"Target coverage (1-alpha):  {1-args.alpha:.3f}")
    print(f"Empirical coverage:         {metrics['coverage']:.3f}")
    print(f"Average interval width:     {metrics['avg_width']:.3f}")
    print(f"Median interval width:      {metrics['median_width']:.3f}")
    print(f"{'='*70}\n")

    # Stratified coverage
    strata = stratify_coverage(
        data['y_test'], lower, upper,
        stratifier='y_quantiles', n_bins=5
    )

    print("Stratified Coverage by Target Quantiles:")
    print(f"{'Stratum':<20} {'Coverage':<12} {'Avg Width':<12} {'Count':<8}")
    print('-' * 52)
    for s in strata:
        print(f"{s['stratum']:<20} {s['coverage']:<12.3f} {s['avg_width']:<12.3f} {s['count']:<8}")
    print()

    # Save outputs
    if args.plot:
        output_dir = Path('reports') / f"{args.task}_{args.method}_{args.dataset}"
        output_dir.mkdir(parents=True, exist_ok=True)

        print(f"Saving outputs to {output_dir}/")

        # Save metrics
        metrics['alpha'] = args.alpha
        metrics['target_coverage'] = 1 - args.alpha
        metrics['method'] = args.method
        metrics['dataset'] = args.dataset
        metrics['shift'] = args.shift
        metrics['stratified'] = strata
        save_metrics(metrics, output_dir / 'metrics.json')

        # Save plots
        plot_score_histogram(
            model.calibration_scores_ if hasattr(model, 'calibration_scores_') else model.residuals_,
            quantile=model.quantile_,
            alpha=args.alpha,
            save_path=output_dir / 'score_histogram.png'
        )

        plot_stratified_coverage(
            strata,
            save_path=output_dir / 'stratified_coverage.png'
        )

        plot_regression_intervals(
            data['X_test'], data['y_test'], lower, upper,
            max_points=100,
            save_path=output_dir / 'intervals.png'
        )

        print(f"Saved: metrics.json, score_histogram.png, stratified_coverage.png, intervals.png\n")


def run_classification(args):
    """Run classification conformal prediction.

    Args:
        args: Command line arguments
    """
    print(f"\n{'='*70}")
    print(f"Conformal Classification: {args.method.upper()}")
    print(f"{'='*70}\n")

    # Load data
    print(f"Loading dataset: {args.dataset}")
    data = load_classification_data(args.dataset, random_state=args.seed)

    print(f"Dataset: {data['description']}")
    print(f"Train size: {len(data['y_train'])}")
    print(f"Calibration size: {len(data['y_cal'])}")
    print(f"Test size: {len(data['y_test'])}\n")

    # Apply shift if requested
    if args.shift:
        print(f"Applying distribution shift: {args.shift}")
        if args.shift == 'covariate':
            data['X_test'], shift_info = apply_covariate_shift(
                data['X_cal'], data['X_test'],
                shift_type='mean', shift_magnitude=2.0,
                feature_idx=0, random_state=args.seed
            )
            print(f"Shift details: {shift_info}\n")
        elif args.shift == 'label':
            n_classes = len(data['target_names'])
            data['y_test'], noise_info = apply_label_noise(
                data['y_test'],
                noise_type='flip', flip_probability=0.1,
                n_classes=n_classes, random_state=args.seed
            )
            print(f"Noise details: {noise_info}\n")

    # Get base model
    base_model = get_base_model('classification', args.base)
    print(f"Base model: {type(base_model).__name__}\n")

    # Fit conformal model
    print(f"Training conformal predictor (alpha={args.alpha})...")

    model = SplitConformalClassifier()
    model.fit(data['X_train'], data['y_train'], base_model)
    model.calibrate(data['X_cal'], data['y_cal'], args.alpha)
    prediction_sets = model.predict_set(data['X_test'])

    # Compute metrics
    print("\nComputing metrics...")
    metrics = compute_classification_metrics(data['y_test'], prediction_sets)

    print(f"\n{'='*70}")
    print("RESULTS")
    print(f"{'='*70}")
    print(f"Target coverage (1-alpha):  {1-args.alpha:.3f}")
    print(f"Empirical coverage:         {metrics['coverage']:.3f}")
    print(f"Average set size:           {metrics['avg_set_size']:.3f}")
    print(f"Median set size:            {metrics['median_set_size']:.1f}")
    print(f"\nSet size distribution:")
    for size, count in sorted(metrics['size_distribution'].items()):
        print(f"  Size {size}: {count} samples")
    print(f"{'='*70}\n")

    # Stratified coverage
    strata = stratify_coverage(
        data['y_test'],
        prediction_sets=prediction_sets,
        stratifier='class'
    )

    print("Stratified Coverage by Class:")
    print(f"{'Stratum':<15} {'Coverage':<12} {'Avg Set Size':<15} {'Count':<8}")
    print('-' * 50)
    for s in strata:
        print(f"{s['stratum']:<15} {s['coverage']:<12.3f} {s['avg_set_size']:<15.3f} {s['count']:<8}")
    print()

    # Save outputs
    if args.plot:
        output_dir = Path('reports') / f"{args.task}_{args.method}_{args.dataset}"
        output_dir.mkdir(parents=True, exist_ok=True)

        print(f"Saving outputs to {output_dir}/")

        # Save metrics
        metrics['alpha'] = args.alpha
        metrics['target_coverage'] = 1 - args.alpha
        metrics['method'] = args.method
        metrics['dataset'] = args.dataset
        metrics['shift'] = args.shift
        metrics['stratified'] = strata
        save_metrics(metrics, output_dir / 'metrics.json')

        # Save plots
        plot_score_histogram(
            model.calibration_scores_,
            quantile=model.threshold_,
            alpha=args.alpha,
            save_path=output_dir / 'score_histogram.png'
        )

        plot_stratified_coverage(
            strata,
            save_path=output_dir / 'stratified_coverage.png'
        )

        print(f"Saved: metrics.json, score_histogram.png, stratified_coverage.png\n")


def main():
    """Main CLI entry point."""
    parser = argparse.ArgumentParser(
        description='Conformal Coverage Suite - Distribution-Free Uncertainty Quantification',
        formatter_class=argparse.RawDescriptionHelpFormatter
    )

    parser.add_argument('--task', type=str, required=True,
                       choices=['regression', 'classification'],
                       help='Task type')

    parser.add_argument('--method', type=str, required=True,
                       choices=['split', 'jackknife_plus'],
                       help='Conformal method (jackknife_plus only for regression)')

    parser.add_argument('--alpha', type=float, default=0.1,
                       help='Miscoverage level (default: 0.1)')

    parser.add_argument('--dataset', type=str, required=True,
                       help='Dataset name (diabetes, california, ar1, breast_cancer)')

    parser.add_argument('--base', type=str, default='ridge',
                       choices=['ridge', 'rf', 'logreg'],
                       help='Base model (default: ridge for regression, logreg for classification)')

    parser.add_argument('--shift', type=str, default=None,
                       choices=['covariate', 'label'],
                       help='Apply distribution shift stress test')

    parser.add_argument('--plot', action='store_true',
                       help='Save plots and metrics to reports/')

    parser.add_argument('--seed', type=int, default=42,
                       help='Random seed (default: 42)')

    args = parser.parse_args()

    # Validate arguments
    if args.task == 'classification' and args.method == 'jackknife_plus':
        print("ERROR: jackknife_plus is only implemented for regression")
        sys.exit(1)

    if args.task == 'classification' and args.base == 'ridge':
        args.base = 'logreg'

    # Run task
    if args.task == 'regression':
        run_regression(args)
    elif args.task == 'classification':
        run_classification(args)


if __name__ == '__main__':
    main()
