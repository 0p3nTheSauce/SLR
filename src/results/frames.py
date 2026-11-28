"""Narrow pandas results that pandas-stubs types as a union.

Several pandas calls return different types depending on their arguments, which the stubs can
only express as a union: `DataFrame.xs` gives `Series | DataFrame`, `df.loc[key]` a row, a frame
or a scalar, `df.at[r, c]` any `Scalar` (str, date, complex, ...). These helpers narrow such a
result to the type the caller knows it is, and raise `TypeError` if it isn't, rather than
`cast`ing it unchecked.
"""

import numpy as np
import pandas as pd

__all__ = ["as_float", "as_frame", "as_series"]


def as_frame(obj: object) -> pd.DataFrame:
    """`obj`, which must be a DataFrame (e.g. `df.xs(key, axis=1, level=1)`)."""
    if not isinstance(obj, pd.DataFrame):
        raise TypeError(f"expected a DataFrame, got {type(obj).__name__}")
    return obj


def as_series(obj: object) -> pd.Series:
    """`obj`, which must be a Series (e.g. one row, `df.loc[label]`)."""
    if not isinstance(obj, pd.Series):
        raise TypeError(f"expected a Series, got {type(obj).__name__}")
    return obj


def as_float(obj: object) -> float:
    """`obj` as a float; it must be a real number (e.g. one cell, `df.at[row, col]`)."""
    if not isinstance(obj, (int, float, np.integer, np.floating)):
        raise TypeError(f"expected a real number, got {type(obj).__name__}")
    return float(obj)
