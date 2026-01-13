# Conformal Coverage Suite

Production-ready conformal prediction utilities for distribution-free uncertainty quantification. This library provides clean fit/calibrate/predict APIs, coverage diagnostics, and stress tests for regression and classification tasks.

## Overview

Conformal prediction provides prediction intervals and sets with finite-sample marginal coverage guarantees. Under the assumption that calibration and test data are exchangeable, conformal methods guarantee that the true target falls within the predicted region with probability at least 1-alpha, where alpha is the user-specified miscoverage level.

This library implements:
- Split conformal prediction for regression and classification
- K-fold jackknife+ for regression with adaptive intervals
- Coverage diagnostics and stratified analysis
- Distribution shift stress tests

## What Conformal Prediction Guarantees

Under the exchangeability assumption, conformal prediction provides marginal coverage:

P(y_test in prediction_region) >= 1 - alpha

Key assumptions and limitations:
- Exchangeability: The training, calibration, and test data must be exchangeable (a weaker condition than i.i.d.)
- Marginal coverage: The guarantee holds on average over the test distribution
- Conditional coverage: Conformal prediction does not generally guarantee conditional coverage within subgroups
- Distribution shift: If the test distribution differs from calibration, exchangeability is violated and coverage may degrade

Stratified coverage diagnostics examine coverage within subgroups but do not constitute conditional coverage guarantees.

## Methods

### Split Conformal Regression

Algorithm:
1. Train base regression model f on training data
2. Compute nonconformity scores on calibration data: s_i = |y_i - f(x_i)|
3. Compute conformal quantile: q = Quantile_((n_cal+1)(1-alpha)/n_cal)(s)
4. For new input x, prediction interval: [f(x) - q, f(x) + q]

The quantile index uses a finite-sample correction: ceil((n+1)(1-alpha))/n. This ensures that the coverage guarantee holds even for small calibration sets.

The resulting intervals have constant width across all test points. Coverage is guaranteed to be at least 1-alpha under exchangeability.

### Jackknife+ Regression

K-fold jackknife+ is an approximation to full leave-one-out (LOO) jackknife+ using cross-validation:

1. Split training data into K folds
2. Train K models, each on K-1 folds
3. For each sample i, compute leave-out residual: r_i = |y_i - f_(-k(i))(x_i)| where k(i) is the fold containing i
4. For test point x, collect predictions from all K models: {f_(-k)(x)}
5. Construct interval:
   - Lower: min_k f_(-k)(x) - Q_(1-alpha)(r)
   - Upper: max_k f_(-k)(x) + Q_(1-alpha)(r)

This produces adaptive intervals where width can vary across test points based on model uncertainty. When K=n, this recovers exact jackknife+. For computational efficiency, K is typically 5-10.

Jackknife+ provides the same marginal coverage guarantee as split conformal under exchangeability.

### Split Conformal Classification

Algorithm:
1. Train base classifier that outputs class probabilities p(y|x)
2. Compute nonconformity scores on calibration data: s_i = 1 - p_(y_i)(x_i)
3. Compute threshold: t = Quantile_((n_cal+1)(1-alpha)/n_cal)(s)
4. For new input x, prediction set: {k : 1 - p_k(x) <= t} or equivalently {k : p_k(x) >= 1 - t}

The prediction set includes all classes with sufficiently high predicted probability. Under exchangeability, the true class is included in the prediction set with probability at least 1-alpha.

## Coverage vs Conditional Coverage

Important distinction:

Marginal coverage guarantee:
- P(y in prediction_region) >= 1 - alpha
- Holds on average over the test distribution
- Guaranteed by conformal prediction under exchangeability

Conditional coverage:
- P(y in prediction_region | X=x) >= 1 - alpha for all x
- Would require coverage to hold within every subgroup
- NOT generally guaranteed by conformal prediction
- Achieving conditional coverage requires additional assumptions or methods

Stratified coverage diagnostics:
- Empirical coverage within subgroups (e.g., by target quantile, by class)
- Useful for diagnosing model behavior
- NOT a guarantee, only an empirical diagnostic
- Can reveal when coverage is uneven across subgroups

## Installation

Install dependencies:

```
pip install -r requirements.txt
```

## Usage

### Command Line Interface

Basic regression with split conformal:
```
python -m src.cli --task regression --method split --alpha 0.1 --dataset diabetes --base ridge --plot
```

Regression with jackknife+:
```
python -m src.cli --task regression --method jackknife_plus --alpha 0.1 --dataset diabetes --base ridge --plot
```

Classification:
```
python -m src.cli --task classification --method split --alpha 0.1 --dataset breast_cancer --base logreg --plot
```

Time series (AR1 example):
```
python -m src.cli --task regression --method split --alpha 0.1 --dataset ar1 --base ridge --plot
```

Distribution shift stress test (covariate shift):
```
python -m src.cli --task regression --method split --alpha 0.1 --dataset diabetes --shift covariate --plot
```

Distribution shift stress test (label noise):
```
python -m src.cli --task regression --method split --alpha 0.1 --dataset diabetes --shift label --plot
```

Options:
- task: regression or classification
- method: split or jackknife_plus (regression only)
- alpha: miscoverage level (default 0.1)
- dataset: diabetes, california, ar1, breast_cancer
- base: ridge, rf (random forest), logreg (logistic regression)
- shift: covariate or label (optional stress test)
- plot: save plots and metrics to reports/ directory
- seed: random seed (default 42)

### Streamlit Dashboard

Launch interactive dashboard:
```
streamlit run src/app.py
```

The dashboard provides:
- Interactive controls for all parameters
- Real-time visualization of results
- Coverage diagnostics and stratified analysis
- Distribution shift stress tests

### Python API

Regression example:
```python
from conformal_suite import SplitConformalRegressor
from sklearn.linear_model import Ridge
import numpy as np

# Prepare data
X_train, y_train = ...  # training data
X_cal, y_cal = ...      # calibration data
X_test = ...            # test data

# Fit and calibrate
model = SplitConformalRegressor()
base_model = Ridge(alpha=1.0)
model.fit(X_train, y_train, base_model)
model.calibrate(X_cal, y_cal, alpha=0.1)

# Predict intervals
lower, upper = model.predict_interval(X_test)
```

Classification example:
```python
from conformal_suite import SplitConformalClassifier
from sklearn.linear_model import LogisticRegression

# Fit and calibrate
model = SplitConformalClassifier()
base_model = LogisticRegression()
model.fit(X_train, y_train, base_model)
model.calibrate(X_cal, y_cal, alpha=0.1)

# Predict sets (boolean array [n_test, n_classes])
prediction_sets = model.predict_set(X_test)
```

Jackknife+ example:
```python
from conformal_suite import KFoldJackknifePlusRegressor
from sklearn.ensemble import RandomForestRegressor

# Combine train and calibration data for jackknife+
X_full = np.vstack([X_train, X_cal])
y_full = np.hstack([y_train, y_cal])

# Fit with K-fold jackknife+
model = KFoldJackknifePlusRegressor()
base_model = RandomForestRegressor(n_estimators=100)
model.fit(X_full, y_full, alpha=0.1, base_model=base_model, n_splits=5)

# Predict adaptive intervals
lower, upper = model.predict_interval(X_test)
```

## Outputs and Interpretation

### CLI Outputs

When using the plot flag, outputs are saved to reports/task_method_dataset/:
- metrics.json: Coverage, interval width, set size, stratified results
- score_histogram.png: Distribution of calibration nonconformity scores
- stratified_coverage.png: Coverage by subgroup
- intervals.png: Visualization of prediction intervals (regression)

### Metrics

Regression:
- coverage: fraction of test points where y_true in [lower, upper]
- avg_width: average interval width (upper - lower)
- median_width: median interval width

Classification:
- coverage: fraction of test points where y_true in prediction_set
- avg_set_size: average number of classes in prediction set
- size_distribution: histogram of set sizes

Interpretation:
- Coverage should be close to 1-alpha (e.g., 0.90 for alpha=0.10)
- Under exchangeability, coverage >= 1-alpha is guaranteed
- If coverage is significantly below 1-alpha, check for:
  - Distribution shift
  - Violation of exchangeability
  - Implementation errors
- If coverage exceeds 1-alpha, this is expected due to the finite-sample correction
- Smaller alpha produces wider intervals/larger sets and higher coverage
- Larger alpha produces tighter intervals/smaller sets and lower coverage

### Stratified Coverage

Stratified diagnostics show coverage within subgroups:
- Regression: by target value quantiles, by interval width quantiles
- Classification: by true class label

These are empirical diagnostics, not guarantees. Uneven coverage across strata indicates that marginal coverage does not imply uniform conditional coverage. This is expected behavior for standard conformal methods.

## Distribution Shift Stress Tests

The stress tests demonstrate what happens when exchangeability is violated:

### Covariate Shift

Simulates shift in feature distribution between calibration and test. The test features are shifted (e.g., mean shift on one feature). This violates exchangeability.

Expected behavior:
- Coverage may degrade if the base model performs differently on shifted features
- The severity depends on how much the shift affects model predictions
- Demonstrates that conformal guarantees require exchangeability

### Label Noise

Simulates corruption of test labels. For regression, Gaussian noise is added to test targets. For classification, labels are randomly flipped.

Expected behavior:
- Coverage degrades because the test targets no longer match the calibration distribution
- Even if features are identical, label shift violates exchangeability
- Demonstrates that the coverage guarantee depends on joint exchangeability of (X, y)

### What Stress Tests Do Not Prove

These stress tests are demonstrations, not rigorous experiments:
- They show empirical coverage degradation on specific datasets
- They do not quantify worst-case behavior or provide bounds
- Real-world distribution shift can be more complex
- These tests serve as sanity checks, not validation of robustness

Under true exchangeability, coverage is guaranteed. Under distribution shift, coverage depends on the magnitude and nature of the shift.

## Repository Structure

```
conformal-coverage-suite/
├── README.md
├── requirements.txt
├── src/
│   ├── conformal_suite/
│   │   ├── __init__.py
│   │   ├── base.py                # Validation and utilities
│   │   ├── split_regression.py    # Split conformal regression
│   │   ├── jackknife_plus.py      # K-fold jackknife+
│   │   ├── split_classification.py # Split conformal classification
│   │   ├── diagnostics.py         # Coverage metrics
│   │   ├── stratify.py            # Stratified diagnostics
│   │   ├── shifts.py              # Distribution shift utilities
│   │   ├── viz.py                 # Visualization functions
│   │   ├── datasets.py            # Dataset loaders
│   │   └── io.py                  # Model persistence
│   ├── cli.py                     # Command line interface
│   └── app.py                     # Streamlit dashboard
├── reports/                        # Generated outputs (created at runtime)
└── models/                         # Saved models (created at runtime)
```

## Datasets

Included datasets:
- diabetes: Diabetes progression (442 samples, 10 features)
- california: California housing prices (20640 samples, 8 features)
- breast_cancer: Breast cancer classification (569 samples, 30 features, 2 classes)
- ar1: Synthetic AR(1) time series (500 timesteps)

Note on time series: Time series data violates the exchangeability assumption due to temporal dependence. Conformal prediction on time series should be interpreted as an empirical diagnostic tool, not a formal guarantee. The AR(1) dataset is included for demonstration purposes.

## Author

Emrullah Erce Dutkan

## References

Standard conformal prediction theory guarantees marginal coverage under exchangeability. The methods implemented here follow established conformal prediction algorithms. For theoretical foundations, see the conformal prediction literature on finite-sample validity and exchangeability assumptions.
