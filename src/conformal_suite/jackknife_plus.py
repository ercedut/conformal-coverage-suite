# Author: Emrullah Erce Dutkan

import numpy as np
from sklearn.model_selection import KFold
from sklearn.base import clone
from .base import validate_inputs, validate_alpha, conformal_quantile


class KFoldJackknifePlusRegressor:
    """K-fold jackknife+ conformal prediction for regression.

    This implements an approximation to full leave-one-out (LOO) jackknife+
    using K-fold cross-validation, which is computationally tractable for
    moderate to large datasets.

    Full jackknife+ requires training n models, each leaving one training
    point out. For n large, this is expensive. K-fold jackknife+ approximates
    this by:
        1. Split training data into K folds
        2. For each fold k, train model on all other folds
        3. For each sample i in fold k, compute residual using model
           trained without fold k
        4. Use these residuals as conformal scores

    The resulting intervals are adaptive: the width can vary across test points
    based on the spread of leave-out predictions.

    Algorithm:
        For test point x:
        - Compute predictions from each of the K models: {f_{-k}(x)}
        - Compute leave-one-out residuals: r_i = |y_i - f_{-k(i)}(x_i)|
          where k(i) is the fold containing sample i
        - Construct interval using jackknife+ aggregation:
          Lower: min_k f_{-k}(x) - Q_{1-alpha}({r_i})
          Upper: max_k f_{-k}(x) + Q_{1-alpha}({r_i})

    Note: This is an approximation to full LOO jackknife+. When K=n, this
    recovers exact jackknife+. For computational efficiency, K << n is typical.

    Under exchangeability, this provides marginal coverage >= 1-alpha.

    Attributes:
        models_: List of fitted models (one per fold)
        fold_indices_: List of arrays containing indices for each fold
        residuals_: LOO residuals from training data
        alpha_: Calibrated miscoverage level
        quantile_: Conformal quantile on residuals
    """

    def __init__(self):
        self.models_ = None
        self.fold_indices_ = None
        self.residuals_ = None
        self.alpha_ = None
        self.quantile_ = None
        self.base_model_template_ = None

    def fit(self, X, y, alpha, base_model, n_splits=5, random_state=None):
        """Fit K-fold jackknife+ models and calibrate.

        Args:
            X: Training features, shape (n, n_features)
            y: Training targets, shape (n,)
            alpha: Miscoverage level, must be in (0, 1)
            base_model: Base regression model template (will be cloned for each fold)
            n_splits: Number of folds for cross-validation (default: 5)
            random_state: Random seed for reproducibility

        Returns:
            self
        """
        X, y = validate_inputs(X, y)
        validate_alpha(alpha)

        if n_splits < 2 or n_splits > len(y):
            raise ValueError(f"n_splits must be in [2, {len(y)}], got {n_splits}")

        self.base_model_template_ = base_model
        self.alpha_ = alpha
        self.models_ = []
        self.fold_indices_ = []

        # K-fold split
        kf = KFold(n_splits=n_splits, shuffle=True, random_state=random_state)

        # Arrays to store LOO predictions
        loo_predictions = np.full(len(y), np.nan)

        # Train K models
        for fold_idx, (train_idx, val_idx) in enumerate(kf.split(X)):
            # Clone and train model on all folds except current
            model = clone(base_model)
            model.fit(X[train_idx], y[train_idx])

            # Store model and fold indices
            self.models_.append(model)
            self.fold_indices_.append(val_idx)

            # Predict on held-out fold (these are LOO-style predictions)
            loo_predictions[val_idx] = model.predict(X[val_idx])

        # Compute LOO residuals
        self.residuals_ = np.abs(y - loo_predictions)

        # Compute conformal quantile
        self.quantile_ = conformal_quantile(self.residuals_, alpha)

        return self

    def predict_interval(self, X, alpha=None):
        """Predict jackknife+ intervals.

        The interval for each test point is constructed by:
            Lower = min(predictions across folds) - quantile
            Upper = max(predictions across folds) + quantile

        This gives adaptive intervals that account for model instability.

        Args:
            X: Test features, shape (n_test, n_features)
            alpha: Optional miscoverage level. If None, uses fitted alpha.

        Returns:
            lower: Lower bounds, shape (n_test,)
            upper: Upper bounds, shape (n_test,)
        """
        if self.models_ is None:
            raise ValueError("Must call fit() before predict_interval()")

        X, _ = validate_inputs(X)

        # Recompute quantile if different alpha requested
        if alpha is not None:
            validate_alpha(alpha)
            quantile = conformal_quantile(self.residuals_, alpha)
        else:
            quantile = self.quantile_

        # Get predictions from all K models
        predictions = np.array([model.predict(X) for model in self.models_])

        # Jackknife+ interval: use min/max of predictions plus quantile
        lower = np.min(predictions, axis=0) - quantile
        upper = np.max(predictions, axis=0) + quantile

        return lower, upper

    def predict(self, X):
        """Point predictions (average across all fold models).

        Args:
            X: Features, shape (n, n_features)

        Returns:
            Predictions, shape (n,)
        """
        if self.models_ is None:
            raise ValueError("Must call fit() before predict()")

        X, _ = validate_inputs(X)
        predictions = np.array([model.predict(X) for model in self.models_])
        return np.mean(predictions, axis=0)
