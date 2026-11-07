"""DOSE regional output, region boundaries and the region-year panel.

Growth is the first difference of log real gross regional product per capita in local currency at 2015 prices
(grp_pc_lcu_2015), the measure used for damage estimates on DOSE: it is free of exchange-rate movements, and
year fixed effects absorb common shocks.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
RAW = ROOT / "data" / "raw"
VERSIONS = {"V2": RAW / "dose" / "DOSE_V2.csv", "V2.11": RAW / "dose" / "DOSE_V2.11.csv"}


def load_dose(version: str = "V2.11") -> pd.DataFrame:
    cols = ["country", "region", "GID_0", "GID_1", "year", "grp_pc_lcu_2015", "pop", "StructChange", "T_a", "P_a"]
    d = pd.read_csv(VERSIONS[version], usecols=cols).sort_values(["GID_1", "year"]).reset_index(drop=True)
    d = d.drop_duplicates(["GID_1", "year"])
    return d


def growth(d: pd.DataFrame) -> pd.Series:
    """Annual growth of real GRP per capita; missing when the previous year is absent (no gaps bridged)."""
    lg = np.log(d["grp_pc_lcu_2015"].where(d["grp_pc_lcu_2015"] > 0))
    prev_year = d.groupby("GID_1")["year"].shift()
    g = lg.groupby(d["GID_1"]).diff()
    return g.where(prev_year == d["year"] - 1)


def centroids() -> pd.DataFrame:
    """Region centroids (lat, lon) and area in km2 from data/regions.gpkg."""
    import geopandas as gpd

    path = ROOT / "data" / "centroids.csv"
    if path.exists():
        return pd.read_csv(path)
    g = gpd.read_file(ROOT / "data" / "regions.gpkg")
    eq = g.to_crs("EPSG:6933")                              # equal-area projection for areas and centroids
    c = eq.geometry.centroid.to_crs("EPSG:4326")
    out = pd.DataFrame({"GID_1": g.GID_1, "lat": c.y, "lon": c.x, "area_km2": eq.area / 1e6})
    out.to_csv(path, index=False)
    return out


def panel(version: str = "V2.11", climate: pd.DataFrame | None = None) -> pd.DataFrame:
    """Region-year panel: growth, DOSE's own annual climate (T_a, P_a), centroids, and optional extra climate
    indicators (a frame keyed by GID_1 and year)."""
    d = load_dose(version)
    d["g"] = growth(d)
    d = d.merge(centroids(), on="GID_1", how="left")
    if climate is not None:
        d = d.merge(climate, on=["GID_1", "year"], how="left")
    return d


def add_differences(d: pd.DataFrame, cols: list[str], lags: int = 0) -> pd.DataFrame:
    """First differences d_<col> and their lags L<k>_d_<col>, computed within region on consecutive years."""
    d = d.sort_values(["GID_1", "year"]).copy()
    full = d.set_index(["GID_1", "year"])
    for c in cols:
        prev = full[c].rename(None).copy()
        prev.index = pd.MultiIndex.from_arrays([prev.index.get_level_values(0), prev.index.get_level_values(1) + 1])
        diff = full[c] - prev.reindex(full.index)
        d[f"d_{c}"] = diff.to_numpy()
        for k in range(1, lags + 1):
            lagged = diff.copy()
            lagged.index = pd.MultiIndex.from_arrays([diff.index.get_level_values(0),
                                                      diff.index.get_level_values(1) + k])
            d[f"L{k}_d_{c}"] = lagged.reindex(full.index).to_numpy()
    return d
