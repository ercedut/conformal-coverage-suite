# Author: Emrullah Erce Dutkan

import streamlit as st
import numpy as np
import sys
import os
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
    plot_width_vs_alpha,
    plot_stratified_coverage,
    plot_score_histogram,
    plot_regression_intervals
)
from conformal_suite.io import save_metrics

from sklearn.linear_model import Ridge, LogisticRegression
from sklearn.ensemble import RandomForestRegressor, RandomForestClassifier
import matplotlib.pyplot as plt


st.set_page_config(page_title="Conformal Coverage Suite", layout="wide")

st.title("Conformal Coverage Suite")
st.markdown("Distribution-Free Uncertainty Quantification Dashboard")


# Sidebar controls
st.sidebar.header("Configuration")

task = st.sidebar.selectbox("Task", ["Regression", "Classification"])

if task == "Regression":
    method = st.sidebar.selectbox("Method", ["Split Conformal", "Jackknife+"])
    dataset = st.sidebar.selectbox("Dataset", ["diabetes", "california", "ar1"])
    base_model = st.sidebar.selectbox("Base Model", ["Ridge", "Random Forest"])
else:
    method = "Split Conformal"
    dataset = st.sidebar.selectbox("Dataset", ["breast_cancer"])
    base_model = st.sidebar.selectbox("Base Model", ["Logistic Regression", "Random Forest"])

alpha = st.sidebar.slider("Alpha (miscoverage level)", 0.01, 0.5, 0.1, 0.01)

st.sidebar.header("Stress Tests")
apply_shift = st.sidebar.checkbox("Apply Distribution Shift")
if apply_shift:
    shift_type = st.sidebar.selectbox("Shift Type", ["Covariate Shift", "Label Noise"])

random_seed = st.sidebar.number_input("Random Seed", 0, 1000, 42, 1)

run_button = st.sidebar.button("Run Analysis", type="primary")


def get_base_model_instance(task, model_name):
    """Get base model instance."""
    if task == "Regression":
        if model_name == "Ridge":
            return Ridge(alpha=1.0, random_state=42)
        else:
            return RandomForestRegressor(n_estimators=100, random_state=42, max_depth=10)
    else:
        if model_name == "Logistic Regression":
            return LogisticRegression(random_state=42, max_iter=1000)
        else:
            return RandomForestClassifier(n_estimators=100, random_state=42, max_depth=10)


def run_regression_analysis(dataset_name, method_name, alpha, base_model, apply_shift, shift_type, seed):
    """Run regression analysis and return results."""

    # Load data
    if dataset_name in ['diabetes', 'california']:
        data = load_regression_data(dataset_name, random_state=seed)
    else:  # ar1
        series = generate_synthetic_ar1(n=500, random_state=seed)
        X, y = create_time_series_features(series, n_lags=5)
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

    # Apply shift
    shift_info = None
    if apply_shift:
        if shift_type == "Covariate Shift":
            data['X_test'], shift_info = apply_covariate_shift(
                data['X_cal'], data['X_test'],
                shift_type='mean', shift_magnitude=2.0,
                feature_idx=0, random_state=seed
            )
        else:  # Label Noise
            noise_std = np.std(data['y_cal']) * 0.5
            data['y_test'], shift_info = apply_label_noise(
                data['y_test'],
                noise_type='gaussian', noise_level=noise_std,
                random_state=seed
            )

    # Fit model
    if method_name == "Split Conformal":
        model = SplitConformalRegressor()
        model.fit(data['X_train'], data['y_train'], base_model)
        model.calibrate(data['X_cal'], data['y_cal'], alpha)
        lower, upper = model.predict_interval(data['X_test'])
    else:  # Jackknife+
        X_full = np.vstack([data['X_train'], data['X_cal']])
        y_full = np.hstack([data['y_train'], data['y_cal']])
        model = KFoldJackknifePlusRegressor()
        model.fit(X_full, y_full, alpha, base_model, n_splits=5, random_state=seed)
        lower, upper = model.predict_interval(data['X_test'])

    # Compute metrics
    metrics = compute_regression_metrics(data['y_test'], lower, upper)

    # Stratified coverage
    strata = stratify_coverage(
        data['y_test'], lower, upper,
        stratifier='y_quantiles', n_bins=5
    )

    return {
        'model': model,
        'data': data,
        'lower': lower,
        'upper': upper,
        'metrics': metrics,
        'strata': strata,
        'shift_info': shift_info
    }


def run_classification_analysis(dataset_name, alpha, base_model, apply_shift, shift_type, seed):
    """Run classification analysis and return results."""

    # Load data
    data = load_classification_data(dataset_name, random_state=seed)

    # Apply shift
    shift_info = None
    if apply_shift:
        if shift_type == "Covariate Shift":
            data['X_test'], shift_info = apply_covariate_shift(
                data['X_cal'], data['X_test'],
                shift_type='mean', shift_magnitude=2.0,
                feature_idx=0, random_state=seed
            )
        else:  # Label Noise
            n_classes = len(data['target_names'])
            data['y_test'], shift_info = apply_label_noise(
                data['y_test'],
                noise_type='flip', flip_probability=0.1,
                n_classes=n_classes, random_state=seed
            )

    # Fit model
    model = SplitConformalClassifier()
    model.fit(data['X_train'], data['y_train'], base_model)
    model.calibrate(data['X_cal'], data['y_cal'], alpha)
    prediction_sets = model.predict_set(data['X_test'])

    # Compute metrics
    metrics = compute_classification_metrics(data['y_test'], prediction_sets)

    # Stratified coverage
    strata = stratify_coverage(
        data['y_test'],
        prediction_sets=prediction_sets,
        stratifier='class'
    )

    return {
        'model': model,
        'data': data,
        'prediction_sets': prediction_sets,
        'metrics': metrics,
        'strata': strata,
        'shift_info': shift_info
    }


# Main analysis
if run_button:
    with st.spinner("Running conformal prediction analysis..."):
        try:
            base = get_base_model_instance(task, base_model)

            if task == "Regression":
                results = run_regression_analysis(
                    dataset, method, alpha, base,
                    apply_shift, shift_type if apply_shift else None,
                    random_seed
                )

                # Display results
                st.header("Results")

                col1, col2, col3, col4 = st.columns(4)
                with col1:
                    st.metric("Target Coverage", f"{1-alpha:.3f}")
                with col2:
                    st.metric("Empirical Coverage", f"{results['metrics']['coverage']:.3f}")
                with col3:
                    st.metric("Average Width", f"{results['metrics']['avg_width']:.3f}")
                with col4:
                    st.metric("Median Width", f"{results['metrics']['median_width']:.3f}")

                if results['shift_info']:
                    st.warning(f"Distribution shift applied: {results['shift_info']}")

                # Plots
                st.subheader("Visualizations")

                col1, col2 = st.columns(2)

                with col1:
                    st.write("Calibration Score Distribution")
                    fig, ax = plt.subplots(figsize=(8, 6))
                    scores = results['model'].calibration_scores_ if hasattr(results['model'], 'calibration_scores_') else results['model'].residuals_
                    ax.hist(scores, bins=30, alpha=0.7, edgecolor='black')
                    ax.axvline(results['model'].quantile_, color='r', linestyle='--', linewidth=2,
                              label=f'Conformal quantile (alpha={alpha:.2f})')
                    ax.set_xlabel('Nonconformity Score')
                    ax.set_ylabel('Frequency')
                    ax.set_title('Calibration Score Distribution')
                    ax.legend()
                    ax.grid(True, alpha=0.3, axis='y')
                    st.pyplot(fig)
                    plt.close()

                with col2:
                    st.write("Stratified Coverage")
                    fig, ax = plt.subplots(figsize=(8, 6))
                    strata_names = [s['stratum'] for s in results['strata']]
                    coverages = [s['coverage'] for s in results['strata']]
                    counts = [s['count'] for s in results['strata']]
                    x = np.arange(len(strata_names))
                    bars = ax.bar(x, coverages, alpha=0.8)
                    ax.set_ylabel('Coverage')
                    ax.set_xlabel('Stratum')
                    ax.set_title('Stratified Coverage')
                    ax.set_xticks(x)
                    ax.set_xticklabels(strata_names, rotation=45, ha='right')
                    ax.axhline(y=1-alpha, color='r', linestyle='--', linewidth=2)
                    ax.set_ylim([0, 1.05])
                    ax.grid(True, alpha=0.3, axis='y')
                    for i, (bar, count) in enumerate(zip(bars, counts)):
                        height = bar.get_height()
                        ax.text(bar.get_x() + bar.get_width()/2., height + 0.02,
                               f'n={count}', ha='center', va='bottom', fontsize=9)
                    st.pyplot(fig)
                    plt.close()

                # Stratified table
                st.subheader("Stratified Coverage Details")
                st.table({
                    'Stratum': [s['stratum'] for s in results['strata']],
                    'Coverage': [f"{s['coverage']:.3f}" for s in results['strata']],
                    'Avg Width': [f"{s['avg_width']:.3f}" for s in results['strata']],
                    'Count': [s['count'] for s in results['strata']]
                })

            else:  # Classification
                results = run_classification_analysis(
                    dataset, alpha, base,
                    apply_shift, shift_type if apply_shift else None,
                    random_seed
                )

                # Display results
                st.header("Results")

                col1, col2, col3 = st.columns(3)
                with col1:
                    st.metric("Target Coverage", f"{1-alpha:.3f}")
                with col2:
                    st.metric("Empirical Coverage", f"{results['metrics']['coverage']:.3f}")
                with col3:
                    st.metric("Average Set Size", f"{results['metrics']['avg_set_size']:.3f}")

                if results['shift_info']:
                    st.warning(f"Distribution shift applied: {results['shift_info']}")

                # Plots
                st.subheader("Visualizations")

                col1, col2 = st.columns(2)

                with col1:
                    st.write("Calibration Score Distribution")
                    fig, ax = plt.subplots(figsize=(8, 6))
                    ax.hist(results['model'].calibration_scores_, bins=30, alpha=0.7, edgecolor='black')
                    ax.axvline(results['model'].threshold_, color='r', linestyle='--', linewidth=2,
                              label=f'Conformal threshold (alpha={alpha:.2f})')
                    ax.set_xlabel('Nonconformity Score')
                    ax.set_ylabel('Frequency')
                    ax.set_title('Calibration Score Distribution')
                    ax.legend()
                    ax.grid(True, alpha=0.3, axis='y')
                    st.pyplot(fig)
                    plt.close()

                with col2:
                    st.write("Stratified Coverage")
                    fig, ax = plt.subplots(figsize=(8, 6))
                    strata_names = [s['stratum'] for s in results['strata']]
                    coverages = [s['coverage'] for s in results['strata']]
                    counts = [s['count'] for s in results['strata']]
                    x = np.arange(len(strata_names))
                    bars = ax.bar(x, coverages, alpha=0.8)
                    ax.set_ylabel('Coverage')
                    ax.set_xlabel('Stratum')
                    ax.set_title('Stratified Coverage by Class')
                    ax.set_xticks(x)
                    ax.set_xticklabels(strata_names, rotation=45, ha='right')
                    ax.axhline(y=1-alpha, color='r', linestyle='--', linewidth=2)
                    ax.set_ylim([0, 1.05])
                    ax.grid(True, alpha=0.3, axis='y')
                    for i, (bar, count) in enumerate(zip(bars, counts)):
                        height = bar.get_height()
                        ax.text(bar.get_x() + bar.get_width()/2., height + 0.02,
                               f'n={count}', ha='center', va='bottom', fontsize=9)
                    st.pyplot(fig)
                    plt.close()

                # Set size distribution
                st.subheader("Prediction Set Size Distribution")
                size_dist = results['metrics']['size_distribution']
                st.bar_chart({f"Size {k}": v for k, v in size_dist.items()})

                # Stratified table
                st.subheader("Stratified Coverage Details")
                st.table({
                    'Stratum': [s['stratum'] for s in results['strata']],
                    'Coverage': [f"{s['coverage']:.3f}" for s in results['strata']],
                    'Avg Set Size': [f"{s['avg_set_size']:.3f}" for s in results['strata']],
                    'Count': [s['count'] for s in results['strata']]
                })

            st.success("Analysis complete!")

        except Exception as e:
            st.error(f"Error during analysis: {str(e)}")
            import traceback
            st.code(traceback.format_exc())

else:
    st.info("Configure parameters in the sidebar and click 'Run Analysis' to begin.")

    st.markdown("""
    ## About Conformal Prediction

    Conformal prediction provides distribution-free prediction intervals and sets with
    finite-sample marginal coverage guarantees under the exchangeability assumption.

    Key concepts:
    - Marginal coverage: P(y in prediction region) >= 1-alpha for new test points
    - Exchangeability: (X_train, y_train), (X_cal, y_cal), (X_test, y_test) are exchangeable
    - No distributional assumptions required

    Methods:
    - Split Conformal: Simple train/calibrate/predict with symmetric intervals
    - Jackknife+: Adaptive intervals using leave-one-out predictions

    Limitations:
    - Marginal coverage guaranteed, not conditional coverage
    - Stratified coverage is a diagnostic, not a guarantee
    - Distribution shift violates exchangeability and can degrade coverage
    """)
