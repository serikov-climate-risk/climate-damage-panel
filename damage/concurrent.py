"""Concurrent heat: how hot the surrounding regions are in the same year.

Year fixed effects absorb anything that hits all regions at once, so concurrency is measured locally, from the
regions within a radius (default 2,000 km, the own region excluded):

  heat_spill  mean anomaly of hot days (against each region's own mean) of the surrounding regions
  heat_conc   share of the surrounding regions in a hot year (hot days above that region's 80th percentile
              across years)

A loss from own heat that grows with heat_conc would mean that heat hurts more when neighbours, suppliers and
markets are hit at the same time; a loss from heat_spill alone would be a spillover without own heat.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from .panel import haversine_km


def concurrency(d: pd.DataFrame, col: str = "hot_days", radius_km: float = 2000.0, q: float = 0.8) -> pd.DataFrame:
    """Frame keyed by GID_1 and year with heat_spill and heat_conc (needs lat, lon, col)."""
    x = d.dropna(subset=[col, "lat", "lon"])[["GID_1", "year", "lat", "lon", col]].copy()
    x["anom"] = x[col] - x.groupby("GID_1")[col].transform("mean")
    x["hot_year"] = (x[col] > x.groupby("GID_1")[col].transform(lambda s: s.quantile(q))).astype(float)
    out = []
    for year, g in x.groupby("year"):
        dist = haversine_km(g.lat.to_numpy(), g.lon.to_numpy())
        w = ((dist <= radius_km) & (dist > 0)).astype(float)
        n = w.sum(axis=1)
        with np.errstate(invalid="ignore", divide="ignore"):
            spill = np.where(n > 0, w @ g.anom.to_numpy() / n, np.nan)
            conc = np.where(n > 0, w @ g.hot_year.to_numpy() / n, np.nan)
        out.append(pd.DataFrame({"GID_1": g.GID_1.to_numpy(), "year": year, "heat_spill": spill,
                                 "heat_conc": conc, "n_neighbours": n}))
    return pd.concat(out, ignore_index=True)
