import numpy as np
import pandas as pd

from damage.concurrent import concurrency
from damage.ml import double_ml, gbm_importance


def test_concurrency_counts_only_neighbours_within_radius():
    d = pd.DataFrame({"GID_1": ["a", "b", "c"] * 2, "year": [2000] * 3 + [2001] * 3,
                      "lat": [50.0, 50.0, -30.0] * 2, "lon": [10.0, 12.0, 150.0] * 2,
                      "hot_days": [10.0, 30.0, 5.0, 20.0, 10.0, 25.0]})
    c = concurrency(d, radius_km=500).set_index(["GID_1", "year"])
    assert c.loc[("a", 2000), "n_neighbours"] == 1 and c.loc[("c", 2000), "n_neighbours"] == 0
    assert c.loc[("a", 2000), "heat_spill"] == 10.0          # b: 30 against its mean of 20
    assert np.isnan(c.loc[("c", 2000), "heat_spill"])
    assert c.loc[("a", 2000), "heat_conc"] == 1.0            # b is above its 80th percentile in 2000


def test_double_ml_recovers_effect_with_nonlinear_confounding():
    rng = np.random.default_rng(0)
    n = 6000
    W = pd.DataFrame({"w1": rng.normal(size=n), "w2": rng.normal(size=n)})
    d = np.sin(2 * W.w1) + 0.5 * W.w2 ** 2 + rng.normal(size=n)
    y = -0.4 * d + np.cos(W.w1) + W.w2 ** 2 + rng.normal(size=n)
    r = double_ml(y.to_numpy(), d.to_numpy(), W, np.arange(n) % 40, min_samples_leaf=20)
    assert abs(r["theta"] + 0.4) < 0.06 and 0 < r["se"] < 0.05


def test_gbm_importance_finds_the_informative_input():
    rng = np.random.default_rng(1)
    n = 5000
    X = pd.DataFrame({"signal": rng.normal(size=n), "noise": rng.normal(size=n)})
    y = (2 * X.signal + rng.normal(size=n)).to_numpy()
    r = gbm_importance(X, y, np.arange(n) % 25, repeats=2)
    assert r["skill_pct"] > 60 and r["importance"].index[0] == "signal"
