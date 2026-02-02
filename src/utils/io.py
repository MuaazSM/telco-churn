"""
io.py — Persistence utilities: save / load models, metrics, and dataframes.

Every artifact written to disk is logged to stdout so the pipeline run
produces a clear audit trail of what was saved where.
"""

import json
from pathlib import Path
from typing import Any, Dict

import joblib
import pandas as pd

from src.config import METRICS_DIR, MODEL_DIR, OUTPUT_DIR


def save_model(model: Any, name: str) -> Path:
    """Serialise a model (or pipeline) to ``outputs/models/<name>.joblib``.

    Parameters
    ----------
    model : estimator
        Any scikit‑learn estimator, pipeline, or XGBoost model.
    name : str
        Filename stem, e.g. ``"xgb_final"``.

    Returns
    -------
    Path
        Absolute path to the saved file.
    """
    MODEL_DIR.mkdir(parents=True, exist_ok=True)
    path = MODEL_DIR / f"{name}.joblib"
    joblib.dump(model, path)
    print(f"[io] Model saved → {path}")
    return path


def load_model(name: str) -> Any:
    """Load a previously saved model by stem name."""
    path = MODEL_DIR / f"{name}.joblib"
    if not path.exists():
        raise FileNotFoundError(f"No saved model at {path}")
    return joblib.load(path)


def save_metrics(metrics: Dict[str, Any], name: str) -> Path:
    """Write a metrics dictionary as JSON to ``outputs/metrics/<name>.json``.

    Numpy types are converted to native Python types for JSON serialisation.
    """
    METRICS_DIR.mkdir(parents=True, exist_ok=True)
    path = METRICS_DIR / f"{name}.json"

    # Convert numpy types → Python builtins
    clean = _convert_numpy(metrics)
    with open(path, "w") as f:
        json.dump(clean, f, indent=2)
    print(f"[io] Metrics saved → {path}")
    return path


def save_dataframe(df: pd.DataFrame, name: str) -> Path:
    """Save a dataframe as CSV inside ``outputs/``."""
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    path = OUTPUT_DIR / f"{name}.csv"
    df.to_csv(path, index=False)
    print(f"[io] DataFrame saved → {path}  ({len(df)} rows)")
    return path


# ── helpers ──────────────────────────────────────────────

def _convert_numpy(obj: Any) -> Any:
    """Recursively convert numpy scalars / arrays to native Python types."""
    import numpy as np

    if isinstance(obj, dict):
        return {k: _convert_numpy(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [_convert_numpy(v) for v in obj]
    if isinstance(obj, (np.integer,)):
        return int(obj)
    if isinstance(obj, (np.floating,)):
        return float(obj)
    if isinstance(obj, np.ndarray):
        return obj.tolist()
    return obj
