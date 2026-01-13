# Author: Emrullah Erce Dutkan

import numpy as np
from .base import validate_inputs, validate_alpha, conformal_quantile


class SplitConformalRegressor:
    """Split conformal prediction for regression.

    Given a base regressor, this class implements the split conformal
    prediction algorithm to produce prediction intervals with finite-sample
    marginal coverage guarantees under the exchangeability assumption.

    Algorithm:
        1. Train base model on training data
        2. Compute nonconformity scores on calibration data:
           s_i = |y_i - f(x_i)|
        3. Compute quantile q at level ceil((n_cal+1)*(1-alpha))/n_cal
        4. For new input x, predict interval:
           [f(x) - q, f(x) + q]

    Under exchangeability of (X_train, y_train), (X_cal, y_cal), and (X_test, y_test),
    this guarantees P(y_test in [L, U]) >= 1 - alpha.

    Attributes:
        base_model: Fitted base regression model
        alpha_: Calibrated miscoverage level
        quantile_: Conformal quantile threshold
        calibration_scores_: Nonconformity scores from calibration
    """

    def __init__(self):
        self.base_model = None
        self.alpha_ = None
        self.quantile_ = None
        self.calibration_scores_ = None

    def fit(self, X_train, y_train, base_model):
        """Fit base model on training data.

        Args:
            X_train: Training features, shape (n_train, n_features)
            y_train: Training targets, shape (n_train,)
            base_model: Regression model with fit(X, y) and predict(X) methods

        Returns:
            self
        """
        X_train, y_train = validate_inputs(X_train, y_train)
        self.base_model = base_model
        self.base_model.fit(X_train, y_train)
        return self

    def calibrate(self, X_cal, y_cal, alpha):
        """Calibrate conformal threshold on calibration data.

        Args:
            X_cal: Calibration features, shape (n_cal, n_features)
            y_cal: Calibration targets, shape (n_cal,)
            alpha: Miscoverage level, must be in (0, 1)

        Returns:
            self
        """
        if self.base_model is None:
            raise ValueError("Must call fit() before calibrate()")

        X_cal, y_cal = validate_inputs(X_cal, y_cal)
        validate_alpha(alpha)

        # Compute nonconformity scores: |y - y_pred|
        y_pred = self.base_model.predict(X_cal)
        scores = np.abs(y_cal - y_pred)

        # Store calibration metadata
        self.calibration_scores_ = scores
        self.alpha_ = alpha
        self.quantile_ = conformal_quantile(scores, alpha)

        return self

    def predict_interval(self, X, alpha=None):
        """Predict conformal intervals.

        Args:
            X: Test features, shape (n_test, n_features)
            alpha: Optional miscoverage level. If None, uses calibrated alpha.

        Returns:
            lower: Lower bounds, shape (n_test,)
            upper: Upper bounds, shape (n_test,)
        """
        if self.base_model is None:
            raise ValueError("Must call fit() before predict_interval()")

        if alpha is not None:
            if self.calibration_scores_ is None:
                raise ValueError("Must call calibrate() before using custom alpha")
            validate_alpha(alpha)
            quantile = conformal_quantile(self.calibration_scores_, alpha)
        else:
            if self.quantile_ is None:
                raise ValueError("Must call calibrate() or provide alpha")
            quantile = self.quantile_

        X, _ = validate_inputs(X)
        y_pred = self.base_model.predict(X)

        lower = y_pred - quantile
        upper = y_pred + quantile

        return lower, upper

    def predict(self, X):
        """Point predictions from base model.

        Args:
            X: Features, shape (n, n_features)

        Returns:
            Predictions, shape (n,)
        """
        if self.base_model is None:
            raise ValueError("Must call fit() before predict()")
        X, _ = validate_inputs(X)
        return self.base_model.predict(X)
