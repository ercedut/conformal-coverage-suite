# Author: Emrullah Erce Dutkan

import numpy as np
import json
import pickle
from pathlib import Path


def save_conformal_model(model, path):
    """Save conformal model to disk.

    Saves both the conformal metadata (alpha, quantiles, scores) and
    the base model using pickle.

    Args:
        model: Conformal prediction model instance
        path: Path to save (without extension)
    """
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)

    # Save conformal metadata as npz
    metadata = {}

    if hasattr(model, 'alpha_') and model.alpha_ is not None:
        metadata['alpha'] = model.alpha_

    if hasattr(model, 'quantile_') and model.quantile_ is not None:
        metadata['quantile'] = model.quantile_

    if hasattr(model, 'threshold_') and model.threshold_ is not None:
        metadata['threshold'] = model.threshold_

    if hasattr(model, 'calibration_scores_') and model.calibration_scores_ is not None:
        metadata['calibration_scores'] = model.calibration_scores_

    if hasattr(model, 'residuals_') and model.residuals_ is not None:
        metadata['residuals'] = model.residuals_

    if hasattr(model, 'classes_') and model.classes_ is not None:
        metadata['classes'] = model.classes_

    np.savez(f"{path}_metadata.npz", **metadata)

    # Save full model (including base model) using pickle
    with open(f"{path}_model.pkl", 'wb') as f:
        pickle.dump(model, f)


def load_conformal_model(path):
    """Load conformal model from disk.

    Args:
        path: Path to model (without extension)

    Returns:
        Loaded conformal model instance
    """
    path = Path(path)

    # Load full model
    with open(f"{path}_model.pkl", 'rb') as f:
        model = pickle.load(f)

    return model


def save_metrics(metrics, path):
    """Save metrics dictionary to JSON.

    Args:
        metrics: Dictionary of metrics
        path: Path to save JSON file
    """
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)

    with open(path, 'w') as f:
        json.dump(metrics, f, indent=2)


def load_metrics(path):
    """Load metrics from JSON.

    Args:
        path: Path to JSON file

    Returns:
        Dictionary of metrics
    """
    with open(path, 'r') as f:
        return json.load(f)
