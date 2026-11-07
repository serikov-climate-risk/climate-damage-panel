"""Daily gridded weather to region-day series and region-year climate indicators.

The daily data are NOAA CPC global unified gauge-based analyses on a 0.5-degree grid (daily maximum and
minimum temperature, precipitation), 1979-2020. (ERA5 daily statistics were the first choice; the Copernicus
queue for them did not move on the day of the download, so `aggregate` for ERA5 files is kept but not used.)
Each region's value on a day is the area-weighted mean over the grid cells it overlaps, with weights equal to
the overlap area; cells without data are left out. Daily mean temperature is (max + min) / 2. Indicators are computed from these regional daily series:

  tmean      annual mean of daily mean temperature (deg C)
  tvar       day-to-day variability: the standard deviation of daily mean temperature within each calendar month,
             averaged over the 12 months (Kotz et al. 2021)
  prcp       annual precipitation (mm)
  wet_days   days with more than 1 mm (Kotz et al. 2022)
  pext       precipitation falling on days above the region's 99.9th percentile of daily precipitation (mm)
  heat_days  days with maximum temperature above the region's 95th percentile of daily maxima
  hot_dry    hot days (maximum above the 90th percentile) after a dry month (precipitation of the preceding
             30 days below the region's 10th percentile of 30-day sums): a compound hot and dry event;
             its two parts are counted as well (hot_days above the 90th percentile, dry_days after a dry month),
             so that the compound effect is measured beyond heat and dryness on their own
  tx_record  1 when the year's hottest day is hotter than every earlier year since 1979 (a record-breaking
             extreme; defined from 1989 so that every region has at least ten years of history)
  tx_margin  by how much the record was broken (K, 0 when no record)

Percentiles are taken over 1979-2020 for each region. Daily averaging over a region smooths local extremes,
so large regions show fewer extreme days than their grid cells would.
"""

from __future__ import annotations

import warnings
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import sparse

ROOT = Path(__file__).resolve().parents[1]
ERA5 = ROOT / "data" / "raw" / "era5_daily"
SERIES = ROOT / "data" / "era5_regions"
RECORD_FROM = 1989


def grid_weights(regions, lats: np.ndarray | None = None, lons: np.ndarray | None = None,
                 res: float = 1.0) -> tuple[sparse.csr_matrix, list[str]]:
    """Sparse matrix (regions x cells of a regular grid with cell centres lats x lons, longitudes 0-360,
    row-major) of overlap areas, normalised so that every row sums to one."""
    import geopandas as gpd
    from shapely.geometry import box

    lats = np.arange(90, -90.5, -res) if lats is None else np.asarray(lats, dtype=float)
    lons = np.arange(0, 360, res) if lons is None else np.asarray(lons, dtype=float)
    rows, cols, vals = [], [], []
    for i, geom in enumerate(regions.geometry):
        minx, miny, maxx, maxy = geom.bounds
        for shift in (0.0, 360.0):                         # regions west of Greenwich sit at 180-359 on the grid
            gx0, gx1 = minx + shift, maxx + shift
            if gx1 < -res / 2 or gx0 > 360 - res / 2:
                continue
            ii = np.flatnonzero((lats >= miny - res / 2) & (lats <= maxy + res / 2))
            jj = np.flatnonzero((lons >= gx0 - res / 2) & (lons <= gx1 + res / 2))
            if not len(ii) or not len(jj):
                continue
            cells = [box(lons[j] - shift - res / 2, lats[k] - res / 2, lons[j] - shift + res / 2, lats[k] + res / 2)
                     for k in ii for j in jj]
            gs = gpd.GeoSeries(cells, crs="EPSG:4326")
            inter = gs.intersection(geom)
            with warnings.catch_warnings():                 # degree areas scaled by cos(lat): accurate within a cell
                warnings.simplefilter("ignore", UserWarning)
                area = inter.area.to_numpy() * np.cos(np.radians(np.repeat(lats[ii], len(jj))))
            keep = area > 0
            idx = (np.repeat(ii, len(jj)) * len(lons) + np.tile(jj, len(ii)))[keep]
            rows += [i] * int(keep.sum())
            cols += list(idx)
            vals += list(area[keep])
    w = sparse.csr_matrix((vals, (rows, cols)), shape=(len(regions), len(lats) * len(lons)))
    s = np.asarray(w.sum(axis=1)).ravel()
    w = sparse.diags(1 / np.where(s > 0, s, 1)) @ w
    return w.tocsr(), list(regions.GID_1)


def regional_mean(w: sparse.csr_matrix, x: np.ndarray) -> np.ndarray:
    """Area-weighted regional means of x (days x cells); cells without data (NaN, e.g. sea in station-based
    grids) are left out and the weights of the remaining cells rescaled. Regions without any valid cell: NaN."""
    valid = np.isfinite(x)
    num = (w @ np.where(valid, x, 0.0).T).T
    den = (w @ valid.T.astype(float)).T
    with np.errstate(invalid="ignore", divide="ignore"):
        return np.where(den > 0.2, num / den, np.nan)       # at least a fifth of the region's area observed


def _to_unit(name: str, x: np.ndarray) -> np.ndarray:
    if name in ("tmean", "tmax"):
        return x - 273.15                                   # K to deg C
    return x * 24 * 1000                                    # mean hourly accumulation (m) to mm per day


def aggregate(name: str, w: sparse.csr_matrix, ids: list[str]) -> pd.DataFrame:
    """Region-day series for one ERA5 variable from the monthly files (days x regions)."""
    import xarray as xr

    out = SERIES / f"{name}.pkl"
    if out.exists():
        return pd.read_pickle(out)
    frames = []
    for f in sorted(ERA5.glob(f"{name}_*_*.nc")):
        with xr.open_dataset(f) as ds:
            v = next(iter(ds.data_vars))
            a = ds[v].transpose("valid_time", "latitude", "longitude").to_numpy()
            t = pd.to_datetime(ds["valid_time"].to_numpy())
        x = _to_unit(name, a.reshape(len(t), -1).astype(np.float64))
        frames.append(pd.DataFrame((w @ x.T).T.astype(np.float32), index=t, columns=ids))
    df = pd.concat(frames).sort_index()
    df = df[~df.index.duplicated()]
    SERIES.mkdir(parents=True, exist_ok=True)
    df.to_pickle(out)
    return df


def indicators(tmean: pd.DataFrame, tmax: pd.DataFrame, precip: pd.DataFrame) -> pd.DataFrame:
    """Region-year indicators from region-day series (columns are regions, index is the date)."""
    year = tmean.index.year
    res = {}
    res["tmean"] = tmean.groupby(year).mean()
    monthly_sd = tmean.groupby([year, tmean.index.month]).std()
    res["tvar"] = monthly_sd.groupby(level=0).mean()
    res["prcp"] = precip.groupby(precip.index.year).sum(min_count=300)
    res["wet_days"] = (precip > 1.0).groupby(precip.index.year).sum()
    p999 = precip.quantile(0.999)
    res["pext"] = precip.where(precip > p999, 0.0).groupby(precip.index.year).sum()
    t95, t90 = tmax.quantile(0.95), tmax.quantile(0.90)
    res["heat_days"] = (tmax > t95).groupby(tmax.index.year).sum()
    p30 = precip.rolling(30, min_periods=30).sum().shift(1)
    p30 = p30.reindex(tmax.index)
    dry = p30 < p30.quantile(0.10)
    res["dry_days"] = dry.groupby(tmax.index.year).sum()
    res["hot_days"] = (tmax > t90).groupby(tmax.index.year).sum()
    res["hot_dry"] = ((tmax > t90) & dry).groupby(tmax.index.year).sum()
    txx = tmax.groupby(tmax.index.year).max()
    prior = txx.cummax().shift(1)
    margin = (txx - prior).clip(lower=0)
    margin.loc[margin.index < RECORD_FROM] = np.nan
    res["tx_record"] = (margin > 0).astype(float).where(margin.notna())
    res["tx_margin"] = margin
    # only complete years
    days = tmean.groupby(year).size()
    full = days.index[days >= 365]
    out = []
    for k, v in res.items():
        s = v.loc[v.index.isin(full)].stack(future_stack=True).rename(k)
        out.append(s)
    df = pd.concat(out, axis=1)
    df.index.names = ["year", "GID_1"]
    return df.reset_index()
