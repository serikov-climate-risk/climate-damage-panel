import geopandas as gpd
import numpy as np
import pandas as pd
from shapely.geometry import box

from damage.climate import RECORD_FROM, grid_weights, indicators


def test_grid_weights_rows_sum_to_one_and_handle_west_longitudes():
    regions = gpd.GeoDataFrame({"GID_1": ["east", "west"]},
                               geometry=[box(10.2, 50.1, 12.8, 51.9), box(-3.4, 40.2, -2.6, 40.8)], crs="EPSG:4326")
    w, ids = grid_weights(regions)
    assert ids == ["east", "west"]
    assert np.allclose(np.asarray(w.sum(axis=1)).ravel(), 1.0)
    lon_idx = w[1].indices % 360
    assert set(lon_idx) <= {356, 357, 358}                   # -3.4..-2.6 lies on cells 357 (and its neighbours)
    lat_idx = w[0].indices // 360
    assert set(90 - lat_idx) <= set(range(49, 53))


def test_regional_mean_skips_cells_without_data():
    from scipy import sparse

    from damage.climate import regional_mean

    w = sparse.csr_matrix(np.array([[0.5, 0.5, 0.0], [0.0, 0.1, 0.9]]))
    x = np.array([[1.0, 3.0, np.nan], [2.0, np.nan, np.nan]])
    m = regional_mean(w, x)
    assert m[0, 0] == 2.0 and m[1, 0] == 2.0                   # day 2: half of region 1 observed, enough
    assert np.isnan(m[0, 1]) and np.isnan(m[1, 1])             # region 2: at most 10% of its area observed


def _series(years=range(1979, 2001), seed=0):
    rng = np.random.default_rng(seed)
    idx = pd.date_range(f"{years[0]}-01-01", f"{years[-1]}-12-31", freq="D")
    season = 10 * np.sin(2 * np.pi * (idx.day_of_year - 110) / 365.25)
    tmean = pd.DataFrame({"A": 10 + season + rng.normal(0, 2, len(idx)),
                          "B": 20 + season + rng.normal(0, 4, len(idx))}, index=idx)
    tmax = tmean + 6
    precip = pd.DataFrame(rng.gamma(0.5, 4, (len(idx), 2)), index=idx, columns=["A", "B"])
    return tmean, tmax, precip


def test_indicators_values():
    tmean, tmax, precip = _series()
    tmax.loc["1995-07-15", "A"] = 80.0                        # an unmistakable record in region A
    ind = indicators(tmean, tmax, precip).set_index(["GID_1", "year"])
    assert len(ind) == 2 * 22
    assert abs(ind.loc[("A", 1990), "tmean"] - tmean.loc["1990", "A"].mean()) < 1e-9
    # region B has twice the daily noise, so higher within-month variability
    assert ind.xs("B").tvar.mean() > 1.5 * ind.xs("A").tvar.mean()
    assert ind.loc[("A", 1995), "tx_record"] == 1 and ind.loc[("A", 1995), "tx_margin"] > 30
    assert ind.loc[("A", 1996), "tx_record"] == 0
    assert ind.xs("A").loc[: RECORD_FROM - 1, "tx_record"].isna().all()
    # about 5% of days are heat days, the extreme precipitation share is small
    assert 10 < ind.heat_days.mean() < 30
    assert (ind.pext <= ind.prcp).all()
    assert (ind.hot_dry <= 365).all() and ind.hot_dry.mean() > 0
