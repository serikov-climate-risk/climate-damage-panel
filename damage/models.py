"""Damage-function specifications on the region-year panel.

growth  (Burke, Hsiang and Miguel 2015): growth on the level of annual temperature and its square, and on
        precipitation and its square. A warmer year changes the growth rate.
level   (Kalkuhl and Wenz 2020; Kotz et al. 2021): growth on the year-to-year change in temperature and that
        change interacted with the region's mean temperature, with distributed lags. A permanent warming of
        1 K shifts the level of output by the sum of the lag coefficients, evaluated at the region's climate.
events  extremes as counts of event days in a year, with distributed lags: the sum of the lag coefficients is
        the lasting effect of one more event day on the level of output (a transient shock that is recovered
        within the lag window sums to zero).

All models absorb region and year fixed effects and region-specific trends (linear by default).
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from .data import add_differences
from .panel import Fit, fit


def lag_names(col: str, lags: int) -> list[str]:
    return [col] + [f"L{k}_{col}" for k in range(1, lags + 1)]


def add_lags(d: pd.DataFrame, cols: list[str], lags: int) -> pd.DataFrame:
    """Lags of level variables within region on consecutive years."""
    full = d.set_index(["GID_1", "year"])
    for c in cols:
        for k in range(1, lags + 1):
            s = full[c].copy()
            s.index = pd.MultiIndex.from_arrays([s.index.get_level_values(0), s.index.get_level_values(1) + k])
            d[f"L{k}_{c}"] = s.reindex(full.index).to_numpy()
    return d


def growth_model(d: pd.DataFrame, t: str = "T_a", p: str = "P_a", **kw) -> Fit:
    d = d.copy()
    d["t2"], d["p_m"] = d[t] ** 2, d[p] / 1000
    d["p2"] = d["p_m"] ** 2
    d["t1"] = d[t]
    return fit(d, "g", ["t1", "t2", "p_m", "p2"], **kw)


def growth_marginal(f: Fit, temps: np.ndarray, kind: str = "cluster") -> pd.DataFrame:
    """Effect of +1 K on the growth rate at each temperature: b1 + 2 b2 T."""
    rows = [(T, *f.linear([1, 2 * T, 0, 0], kind)) for T in temps]
    return pd.DataFrame(rows, columns=["T", "effect", "se"])


def level_model(d: pd.DataFrame, t: str = "T_a", p: str = "P_a", lags: int = 0, extra: list[str] | None = None,
                **kw) -> Fit:
    """Growth on d(T), d(T) x mean T, d(P) (in metres) and their lags; `extra` are further regressors."""
    d = d.copy()
    d["tbar"] = d.groupby("GID_1")[t].transform("mean")
    d["p_m"] = d[p] / 1000
    d = add_differences(d, [t, "p_m"], lags)
    cols = []
    for k in range(lags + 1):
        pre = "" if k == 0 else f"L{k}_"
        d[f"{pre}dTxT"] = d[f"{pre}d_{t}"] * d["tbar"]
        cols += [f"{pre}d_{t}", f"{pre}dTxT", f"{pre}d_p_m"]
    return fit(d, "g", cols + (extra or []), **kw)


def level_effect(f: Fit, t: str, temps: np.ndarray, lags: int, kind: str = "cluster") -> pd.DataFrame:
    """Lasting effect of a permanent +1 K on the output level at mean temperature T: the sum over lags of
    b(dT) + b(dT x T) * T."""
    rows = []
    for T in temps:
        w = np.zeros(len(f.names))
        for k in range(lags + 1):
            pre = "" if k == 0 else f"L{k}_"
            w[f.names.index(f"{pre}d_{t}")] = 1.0
            w[f.names.index(f"{pre}dTxT")] = T
        rows.append((T, *f.linear(w, kind)))
    return pd.DataFrame(rows, columns=["T", "effect", "se"])


def cumulative(f: Fit, col: str, lags: int, kind: str = "cluster") -> tuple[float, float]:
    """Sum of the coefficients on col and its lags."""
    w = np.zeros(len(f.names))
    for name in lag_names(col, lags):
        w[f.names.index(name)] = 1.0
    return f.linear(w, kind)
