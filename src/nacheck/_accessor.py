"""``DataFrame.nacheck`` accessor, registered on import of :mod:`nacheck`."""

from __future__ import annotations

from typing import Any

import pandas as pd

from ._detect import reveal
from ._scan import NAReport, scan


@pd.api.extensions.register_dataframe_accessor("nacheck")
class NACheckAccessor:
    """``df.nacheck.scan()``, ``df.nacheck.reveal()`` and ``df.nacheck.fix()``."""

    def __init__(self, df: pd.DataFrame):
        self._df = df

    def scan(self, target: Any = None, **kwargs: Any) -> NAReport:
        return scan(self._df, target, **kwargs)

    def reveal(self, **kwargs: Any) -> pd.DataFrame:
        return reveal(self._df, **kwargs)

    def fix(self, target: Any = None, **kwargs: Any) -> pd.DataFrame:
        return scan(self._df, target, **kwargs).fix()
