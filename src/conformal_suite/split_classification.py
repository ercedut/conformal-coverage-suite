# Author: Emrullah Erce Dutkan

import numpy as np
from .base import validate_inputs, validate_alpha, conformal_quantile


class SplitConformalClassifier:
    """Split conformal prediction for classification.

    Given a base classifier that outputs class probabilities, this implements
    split conformal prediction to produce prediction sets with finite-sample
    marginal coverage guarantees under exchangeability.

    Algorithm:
        1. Train base model on training data
        2. Compute nonconformity scores on calibration data:
           s_i = 1 - p_{y_i}(x_i)
           where p_{y_i}(x_i) is the predicted probability for true class y_i
        3. Compute threshold t as the conformal quantile at level 1-alpha
        4. For new input x, prediction set is:
           {k : 1 - p_k(x) <= t}  equivalently  {k : p_k(x) >= 1 - t}

    Under exchangeability, this guarantees P(y_test in prediction_set) >= 1-alpha.

    Attributes:
        base_model: Fitted base classification model
        classes_: Unique class labels
        n_classes_: Number of classes
        alpha_: Calibrated miscoverage level
        threshold_: Conformal threshold
        calibration_scores_: Nonconformity scores from calibration
    """

    def __init__(self):
        self.base_model = None
        self.classes_ = None
        self.n_classes_ = None
        self.alpha_ = None
        self.threshold_ = None
        self.calibration_scores_ = None

    def fit(self, X_train, y_train, base_model):
        """Fit base model on training data.

        Args:
            X_train: Training features, shape (n_train, n_features)
            y_train: Training labels, shape (n_train,)
            base_model: Classification model with fit(X, y) and predict_proba(X)

        Returns:
            self
        """
        X_train, y_train = validate_inputs(X_train, y_train)

        if not hasattr(base_model, 'predict_proba'):
            raise ValueError("base_model must have predict_proba method")

        self.base_model = base_model
        self.base_model.fit(X_train, y_train)

        # Store class information
        self.classes_ = np.unique(y_train)
        self.n_classes_ = len(self.classes_)

        return self

    def calibrate(self, X_cal, y_cal, alpha):
        """Calibrate conformal threshold on calibration data.

        Args:
            X_cal: Calibration features, shape (n_cal, n_features)
            y_cal: Calibration labels, shape (n_cal,)
            alpha: Miscoverage level, must be in (0, 1)

        Returns:
            self
        """
        if self.base_model is None:
            raise ValueError("Must call fit() before calibrate()")

        X_cal, y_cal = validate_inputs(X_cal, y_cal)
        validate_alpha(alpha)

        # Get predicted probabilities
        proba = self.base_model.predict_proba(X_cal)

        # Compute nonconformity scores: 1 - p(true_class)
        # Need to map y_cal to class indices
        class_to_idx = {c: i for i, c in enumerate(self.base_model.classes_)}
        true_class_indices = np.array([class_to_idx[y] for y in y_cal])

        scores = 1 - proba[np.arange(len(y_cal)), true_class_indices]

        # Store calibration metadata
        self.calibration_scores_ = scores
        self.alpha_ = alpha
        self.threshold_ = conformal_quantile(scores, alpha)

        return self

    def predict_set(self, X, alpha=None):
        """Predict conformal prediction sets.

        Returns a boolean array where entry [i, k] = True means class k
        is included in the prediction set for sample i.

        Args:
            X: Test features, shape (n_test, n_features)
            alpha: Optional miscoverage level. If None, uses calibrated alpha.

        Returns:
            prediction_sets: Boolean array [n_test, n_classes]
        """
        if self.base_model is None:
            raise ValueError("Must call fit() before predict_set()")

        if alpha is not None:
            if self.calibration_scores_ is None:
                raise ValueError("Must call calibrate() before using custom alpha")
            validate_alpha(alpha)
            threshold = conformal_quantile(self.calibration_scores_, alpha)
        else:
            if self.threshold_ is None:
                raise ValueError("Must call calibrate() or provide alpha")
            threshold = self.threshold_

        X, _ = validate_inputs(X)

        # Get predicted probabilities
        proba = self.base_model.predict_proba(X)

        # Prediction set: classes where 1 - p_k <= threshold
        # Equivalently: p_k >= 1 - threshold
        prediction_sets = (1 - proba) <= threshold

        return prediction_sets

    def predict_proba(self, X):
        """Predicted class probabilities from base model.

        Args:
            X: Features, shape (n, n_features)

        Returns:
            Class probabilities, shape (n, n_classes)
        """
        if self.base_model is None:
            raise ValueError("Must call fit() before predict_proba()")
        X, _ = validate_inputs(X)
        return self.base_model.predict_proba(X)

    def predict(self, X):
        """Point predictions from base model.

        Args:
            X: Features, shape (n, n_features)

        Returns:
            Predicted classes, shape (n,)
        """
        if self.base_model is None:
            raise ValueError("Must call fit() before predict()")
        X, _ = validate_inputs(X)
        return self.base_model.predict(X)
