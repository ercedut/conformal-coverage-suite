# Author: Emrullah Erce Dutkan

import numpy as np
from sklearn.datasets import load_diabetes, load_breast_cancer, fetch_california_housing
from sklearn.model_selection import train_test_split


def load_regression_data(dataset_name='diabetes', test_size=0.2, cal_size=0.3,
                         random_state=42):
    """Load regression dataset with train/cal/test split.

    Args:
        dataset_name: Name of dataset ('diabetes', 'california')
        test_size: Fraction for test set
        cal_size: Fraction of remaining data for calibration
        random_state: Random seed

    Returns:
        Dictionary with:
            - X_train, y_train: Training data
            - X_cal, y_cal: Calibration data
            - X_test, y_test: Test data
            - feature_names: Feature names
            - description: Dataset description
    """
    if dataset_name == 'diabetes':
        data = load_diabetes()
        X, y = data.data, data.target
        feature_names = data.feature_names
        description = "Diabetes progression dataset (442 samples, 10 features)"

    elif dataset_name == 'california':
        data = fetch_california_housing()
        X, y = data.data, data.target
        feature_names = data.feature_names
        description = "California housing prices (20640 samples, 8 features)"

    else:
        raise ValueError(f"Unknown dataset: {dataset_name}")

    # Three-way split: train, calibration, test
    X_temp, X_test, y_temp, y_test = train_test_split(
        X, y, test_size=test_size, random_state=random_state
    )

    X_train, X_cal, y_train, y_cal = train_test_split(
        X_temp, y_temp, test_size=cal_size, random_state=random_state
    )

    return {
        'X_train': X_train,
        'y_train': y_train,
        'X_cal': X_cal,
        'y_cal': y_cal,
        'X_test': X_test,
        'y_test': y_test,
        'feature_names': feature_names,
        'description': description,
    }


def load_classification_data(dataset_name='breast_cancer', test_size=0.2,
                             cal_size=0.3, random_state=42):
    """Load classification dataset with train/cal/test split.

    Args:
        dataset_name: Name of dataset ('breast_cancer')
        test_size: Fraction for test set
        cal_size: Fraction of remaining data for calibration
        random_state: Random seed

    Returns:
        Dictionary with:
            - X_train, y_train: Training data
            - X_cal, y_cal: Calibration data
            - X_test, y_test: Test data
            - feature_names: Feature names
            - target_names: Class names
            - description: Dataset description
    """
    if dataset_name == 'breast_cancer':
        data = load_breast_cancer()
        X, y = data.data, data.target
        feature_names = data.feature_names
        target_names = data.target_names
        description = "Breast cancer classification (569 samples, 30 features, 2 classes)"

    else:
        raise ValueError(f"Unknown dataset: {dataset_name}")

    # Three-way split: train, calibration, test
    X_temp, X_test, y_temp, y_test = train_test_split(
        X, y, test_size=test_size, random_state=random_state, stratify=y
    )

    X_train, X_cal, y_train, y_cal = train_test_split(
        X_temp, y_temp, test_size=cal_size, random_state=random_state, stratify=y_temp
    )

    return {
        'X_train': X_train,
        'y_train': y_train,
        'X_cal': X_cal,
        'y_cal': y_cal,
        'X_test': X_test,
        'y_test': y_test,
        'feature_names': feature_names,
        'target_names': target_names,
        'description': description,
    }


def create_time_series_features(series, n_lags=5):
    """Create supervised learning features from time series.

    Converts a univariate time series into a supervised learning problem
    using lagged features.

    Note: Time series data violates the exchangeability assumption required
    for distribution-free conformal guarantees. Conformal prediction on
    time series should be interpreted as an empirical diagnostic tool.

    Args:
        series: Univariate time series, shape (n,)
        n_lags: Number of lagged features to create

    Returns:
        X: Feature matrix with lagged values, shape (n-n_lags, n_lags)
        y: Target values, shape (n-n_lags,)
    """
    n = len(series)
    X = np.zeros((n - n_lags, n_lags))
    y = np.zeros(n - n_lags)

    for i in range(n - n_lags):
        X[i] = series[i:i+n_lags]
        y[i] = series[i+n_lags]

    return X, y


def generate_synthetic_ar1(n=500, phi=0.7, sigma=1.0, random_state=42):
    """Generate synthetic AR(1) time series.

    The model is: y_t = phi * y_{t-1} + epsilon_t, epsilon_t ~ N(0, sigma^2)

    Args:
        n: Length of series
        phi: Autoregressive coefficient
        sigma: Noise standard deviation
        random_state: Random seed

    Returns:
        series: Generated time series, shape (n,)
    """
    np.random.seed(random_state)

    series = np.zeros(n)
    series[0] = np.random.normal(0, sigma)

    for t in range(1, n):
        series[t] = phi * series[t-1] + np.random.normal(0, sigma)

    return series
