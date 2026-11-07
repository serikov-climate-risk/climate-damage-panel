import numpy as np
import pandas as pd

from damage.panel import absorb, fit, haversine_km


def _panel(seed=0, regions=30, years=25, countries=6):
    rng = np.random.default_rng(seed)
    r = np.repeat(np.arange(regions), years)
    t = np.tile(np.arange(2000, 2000 + years), regions)
    df = pd.DataFrame({"GID_1": [f"R{i}" for i in r], "GID_0": [f"C{i % countries}" for i in r], "year": t,
                       "lat": np.repeat(rng.uniform(-40, 60, regions), years),
                       "lon": np.repeat(rng.uniform(-100, 120, regions), years)})
    df["x1"] = rng.normal(size=len(df)) + 0.3 * r
    df["x2"] = rng.normal(size=len(df))
    alpha, beta_t = rng.normal(size=regions)[r], 0.05 * rng.normal(size=regions)[r]
    gamma = rng.normal(size=years)[t - 2000]
    df["y"] = 0.5 * df.x1 - 0.2 * df.x2 + alpha + beta_t * (t - 2000) + gamma + 0.1 * rng.normal(size=len(df))
    return df


def test_absorb_matches_dummy_regression():
    df = _panel(regions=8, years=10)
    t = df.year.to_numpy(float)
    z = absorb(df[["y", "x1", "x2"]].to_numpy(), df.GID_1.to_numpy(), df.year.to_numpy(), t, trend=1)
    b_fwl = np.linalg.lstsq(z[:, 1:], z[:, 0], rcond=None)[0]
    dummies = pd.get_dummies(df.GID_1, dtype=float)
    trends = dummies.mul(t - t.mean(), axis=0).add_suffix("_t")
    years = pd.get_dummies(df.year, dtype=float, drop_first=True)
    X = np.column_stack([df[["x1", "x2"]].to_numpy(), dummies, trends, years])
    b_full = np.linalg.lstsq(X, df.y.to_numpy(), rcond=None)[0][:2]
    assert np.allclose(b_fwl, b_full, atol=1e-6)


def test_fit_recovers_coefficients_and_reports_three_errors():
    f = fit(_panel(), "y", ["x1", "x2"], trend=1, conley_km=1000)
    assert np.allclose(f.coef, [0.5, -0.2], atol=0.03)
    assert set(f.cov) == {"ols", "cluster", "conley"}
    assert (f.se("cluster") > 0).all() and (f.se("conley") > 0).all()
    est, se = f.linear([1, 1])
    assert abs(est - 0.3) < 0.05 and se > 0


def test_haversine():
    d = haversine_km(np.array([0.0, 0.0]), np.array([0.0, 1.0]))
    assert abs(d[0, 1] - 111.19) < 0.1 and d[0, 0] == 0
