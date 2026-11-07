"""v0.2: concurrent heat in surrounding regions, and machine-learning checks (explainable gradient boosting and
double machine learning). Needs results/climate_indicators.csv from run_extremes.py. Outputs in results/:

  v02_concurrent.csv   own heat, heat in surrounding regions and their interaction (sum of lags 0-3)
  v02_gbm.csv          out-of-fold skill and permutation importance (% of residual growth variance)
  v02_pdp.csv          partial dependence of residual growth on hot days, poorer and richer regions
  v02_dml.csv          double machine learning effects against the linear panel estimates
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))

import run_extremes as rx  # noqa: E402
from damage import data, models  # noqa: E402
from damage.concurrent import concurrency  # noqa: E402
from damage.ml import double_ml, gbm_importance, partial_dependence  # noqa: E402
from damage.panel import absorb  # noqa: E402

RES = ROOT / "results"
LAGS = rx.LAGS
WEATHER = ["hot_days", "heat_days", "dry_days", "hot_dry", "pext", "wet_days", "tvar", "tx_record"]


def concurrent_effects(d: pd.DataFrame) -> pd.DataFrame:
    """Compound specification plus heat in surrounding regions (spillover) and the interaction of own hot days
    with the share of surrounding regions in a hot year."""
    rows = []
    for radius in (1000.0, 2000.0):
        c = concurrency(d.assign(hot_days=d.hot_days * rx.SCALE["hot_days"]), "hot_days", radius)
        x = d.drop(columns=[k for k in ("heat_spill", "heat_conc", "n_neighbours") if k in d]).merge(
            c, on=["GID_1", "year"], how="left")
        x["heat_spill"] = x["heat_spill"] / 10                                    # per 10 days
        x = models.add_lags(x, ["heat_spill"], LAGS)
        x["hot_x_conc"] = x["hot_days"] * x["heat_conc"]
        extra = rx.regressors(rx.SPECS["compound hot and dry"]) + models.lag_names("heat_spill", LAGS) + \
            ["heat_conc", "hot_x_conc"]
        f = models.level_model(x, t="tmean", p="prcp", lags=LAGS, extra=extra, conley_km=rx.CONLEY)
        for kind in ("cluster", "conley"):
            for name, w in (("own hot days, +10 (sum of lags)", {n: 1 for n in models.lag_names("hot_days", LAGS)}),
                            ("hot days in surrounding regions, +10 on average (sum of lags)",
                             {n: 1 for n in models.lag_names("heat_spill", LAGS)}),
                            ("own hot days x share of surrounding regions in a hot year",
                             {"hot_x_conc": 1}),
                            ("own hot days, +10, when no neighbour is in a hot year (this year only)",
                             {"hot_days": 1}),
                            ("own hot days, +10, when half the neighbours are in a hot year (this year only)",
                             {"hot_days": 1, "hot_x_conc": 0.5})):
                vec = np.array([w.get(n, 0.0) for n in f.names])
                est, se = f.linear(vec, kind)
                rows.append({"radius_km": radius, "term": name, "se_kind": kind, "effect": est, "se": se, "n": f.n})
    return pd.DataFrame(rows)


def ml_frame(d: pd.DataFrame) -> tuple[pd.DataFrame, np.ndarray, np.ndarray, pd.DataFrame]:
    """Residualised growth and weather (this year and last year), plus the region's mean temperature and log
    income as moderators (constant within a region, so they enter unresidualised)."""
    d = d.copy()
    d["p_m"] = d["prcp"] / 1000
    d = data.add_differences(d, ["tmean", "p_m"], 1)
    w = WEATHER + [f"L1_{c}" for c in WEATHER] + ["d_tmean", "d_p_m", "L1_d_tmean", "L1_d_p_m"]
    usd = pd.read_csv(data.VERSIONS["V2.11"], usecols=["GID_1", "grp_pc_usd_2015"]).groupby("GID_1").mean()
    d["log_income"] = np.log(d["GID_1"].map(usd.grp_pc_usd_2015))
    d["mean_temp"] = d.groupby("GID_1")["tmean"].transform("mean")
    d = d.dropna(subset=["g", *w, "log_income", "mean_temp"]).reset_index(drop=True)
    z = absorb(d[["g", *w]].to_numpy(float), d.GID_1.to_numpy(), d.year.to_numpy(), d.year.to_numpy(float), 1)
    X = pd.DataFrame(z[:, 1:], columns=w)
    X["mean_temp"], X["log_income"] = d["mean_temp"].to_numpy(), d["log_income"].to_numpy()
    return X, z[:, 0], d["GID_0"].to_numpy(), d


def main() -> None:
    ind = pd.read_csv(RES / "climate_indicators.csv")
    d = rx.prepare(data.panel("V2.11", ind))

    conc = concurrent_effects(d)
    conc.to_csv(RES / "v02_concurrent.csv", index=False)
    show = conc.assign(pct=100 * conc.effect, t=conc.effect / conc.se)
    print(show[["radius_km", "term", "se_kind", "pct", "t"]].round(3).to_string(index=False))

    X, y, groups, dd = ml_frame(d)
    g = gbm_importance(X, y, groups)
    imp = g["importance"].rename("importance_pct_of_variance").to_frame()
    imp.loc["_skill_pct"] = g["skill_pct"]
    imp.to_csv(RES / "v02_gbm.csv")
    print(f"gradient boosting, out-of-fold skill against zero: {g['skill_pct']:.2f}% of residual variance")
    print(g["importance"].head(10).round(3).to_string())

    q = np.quantile(X["log_income"], [0.25, 0.75])
    pdp = partial_dependence(X, y, "hot_days", "log_income", np.arange(-2.0, 4.01, 0.5), list(q))
    pdp["income_group"] = pdp["log_income"].map({q[0]: "poorer (p25)", q[1]: "richer (p75)"})
    pdp.to_csv(RES / "v02_pdp.csv", index=False)

    rows = []
    for treat in ("hot_days", "heat_days", "hot_dry", "tx_record"):
        W = X.drop(columns=[treat])
        r = double_ml(y, X[treat].to_numpy(), W, groups)
        rows.append({"treatment": treat, "per": rx.UNIT[treat], "method": "double ML (gradient boosting)", **r})
        lin = np.linalg.lstsq(X.to_numpy(), y, rcond=None)[0][list(X.columns).index(treat)]
        rows.append({"treatment": treat, "per": rx.UNIT[treat], "method": "linear, same inputs", "theta": lin,
                     "se": np.nan, "n": len(y)})
    dml = pd.DataFrame(rows)
    dml.to_csv(RES / "v02_dml.csv", index=False)
    print(dml.assign(pct=100 * dml.theta, t=dml.theta / dml.se).round(3).to_string(index=False))


if __name__ == "__main__":
    main()
