"""nacheck: find every missing value in a pandas DataFrame, including the hidden ones, and fix them well.

* ``scan(df, target=None)``   where values are missing, why, and the best fix for each column
* ``report.fix()``            apply the fixes (fill values are learned once, reusable on new data)
* ``reveal(df)``              turn hidden codes like -999, "N/A", "unknown" into real NaN
* ``df.nacheck.scan()``       the same, as a DataFrame accessor
* ``make_messy()``            a realistic messy survey dataset to try it on
"""

from __future__ import annotations

from . import _accessor  # noqa: F401  (registers df.nacheck)
from ._data import make_messy
from ._detect import NUMERIC_SENTINELS, TEXT_SENTINELS, find_hidden, reveal
from ._fix import Fixer
from ._scan import ColumnReport, NAReport, scan

__all__ = ["NUMERIC_SENTINELS", "TEXT_SENTINELS", "ColumnReport", "Fixer", "NAReport", "find_hidden",
           "make_messy", "reveal", "scan"]

__version__ = "0.1.0"
