"""
load_data.py — Load the raw Telco Churn CSV and validate its schema.

If any expected column is missing the function raises immediately with a
clear message listing which columns are absent.  This prevents silent
downstream failures caused by renamed or dropped columns.
"""

import sys
from pathlib import Path
from typing import Optional

import pandas as pd

from src.config import EXPECTED_COLUMNS


def load_raw_data(filepath: Path) -> pd.DataFrame:
    """Read the CSV and validate that every expected column is present.

    Parameters
    ----------
    filepath : Path
        Absolute or relative path to the raw CSV file.

    Returns
    -------
    pd.DataFrame
        The unmodified dataframe exactly as read from disk.

    Raises
    ------
    FileNotFoundError
        If *filepath* does not exist.
    ValueError
        If one or more expected columns are missing.
    """
    filepath = Path(filepath)
    if not filepath.exists():
        raise FileNotFoundError(
            f"Dataset not found at {filepath}. "
            "Please place the Telco Churn CSV in the data/ directory."
        )

    df = pd.read_csv(filepath)
    _validate_schema(df)
    print(f"[load_data] Loaded {len(df):,} rows × {len(df.columns)} cols from {filepath.name}")
    return df


def _validate_schema(df: pd.DataFrame) -> None:
    """Check that all EXPECTED_COLUMNS are present in *df*."""
    missing = set(EXPECTED_COLUMNS) - set(df.columns)
    if missing:
        raise ValueError(
            f"Schema validation failed.  Missing columns: {sorted(missing)}. "
            f"Got columns: {sorted(df.columns.tolist())}"
        )
