"""Stage 2: weather extremes, compound and record-breaking events in the regional damage function.

Region-day series from NOAA CPC (scripts/download_cpc.py) -> region-year indicators (damage/climate.py) ->
panel models with distributed lags (damage/models.py). Outputs in results/:

  climate_indicators.csv     region-year indicators
  climate_check.csv          CPC annual temperature against DOSE's own T_a
  extremes_effects.csv       lasting effect of each indicator (sum of lags 0-3), cluster and Conley errors
  extremes_robustness.csv    the same under data versions and specifications
  extremes_loco.csv          leave one country out
  extremes_heterogeneity.csv poorer and richer regions
  extremes_cv.csv            out-of-sample skill by leave-one-country-out cross-validation
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from damage import climate, data, models  # noqa: E402
from damage.panel import absorb, fit  # noqa: E402

RES = ROOT / "results"
SERIES = ROOT / "data" / "cpc_regions"
LAGS = 3
CONLEY = 500.0
EVENTS = ["heat_days", "dry_days", "hot_dry", "pext", "wet_days", "tvar", "tx_record"]
SPECS = {
    "single hazards": ["heat_days", "dry_days", "pext", "wet_days", "tvar"],
    "compound hot and dry": ["hot_days", "dry_days", "hot_dry", "pext", "wet_days", "tvar"],
    "record-breaking heat": ["heat_days", "dry_days", "pext", "wet_days", "tvar", "tx_record"],
}
SCALE = {"heat_days": 10, "hot_days": 10, "dry_days": 10, "hot_dry": 10, "wet_days": 10, "pext": 100,
         "tvar": 1, "tx_record": 1}
UNIT = {"heat_days": "10 days", "hot_days": "10 days", "dry_days": "10 days", "hot_dry": "10 days",
        "wet_days": "10 days", "pext": "100 mm", "tvar": "1 K", "tx_record": "one record year"}


def load_series(var: str) -> pd.DataFrame:
    files = sorted(SERIES.glob(f"{var}_*.pkl"))
    return pd.concat([pd.read_pickle(f) for f in files]).sort_index()


def build_indicators() -> pd.DataFrame:
    path = RES / "climate_indicators.csv"
    if path.exists():
        return pd.read_csv(path)
    tmax, tmin, precip = load_series("tmax"), load_series("tmin"), load_series("precip")
    tmean = (tmax + tmin) / 2
    ind = climate.indicators(tmean, tmax, precip)
    ind.to_csv(path, index=False)
    return ind


def check_against_dose(d: pd.DataFrame) -> pd.DataFrame:
    """Annual temperature from CPC against DOSE's T_a: level and year-to-year anomalies within region."""
    x = d.dropna(subset=["tmean", "T_a"]).copy()
    for c in ("tmean", "T_a"):
        x[f"{c}_anom"] = x[c] - x.groupby("GID_1")[c].transform("mean")
    out = pd.DataFrame({"n": [len(x)], "corr_level": [x.tmean.corr(x.T_a)],
                        "corr_anomaly": [x.tmean_anom.corr(x.T_a_anom)],
                        "mean_difference_K": [(x.tmean - x.T_a).mean()]})
    out.to_csv(RES / "climate_check.csv", index=False)
    return out


def prepare(d: pd.DataFrame) -> pd.DataFrame:
    d = d.copy()
    for c, s in SCALE.items():
        if c in d:
            d[c] = d[c] / s
    return models.add_lags(d, list(SCALE), LAGS)


def regressors(spec: list[str]) -> list[str]:
    return [n for c in spec for n in models.lag_names(c, LAGS)]


def effects(d: pd.DataFrame, spec_name: str, case: str, **kw) -> pd.DataFrame:
    spec = SPECS[spec_name]
    kw.setdefault("conley_km", CONLEY)
    f = models.level_model(d, t="tmean", p="prcp", lags=LAGS, extra=regressors(spec), **kw)
    kinds = [k for k in ("cluster", "conley") if k in f.cov]
    rows = []
    for c in spec:
        for kind in kinds:
            est, se = models.cumulative(f, c, LAGS, kind)
            rows.append({"spec": spec_name, "case": case, "indicator": c, "per": UNIT[c], "se_kind": kind,
                         "effect": est, "se": se, "n": f.n})
    for T in (10.0, 25.0):
        e = models.level_effect(f, "tmean", np.array([T]), LAGS, "cluster").iloc[0]
        rows.append({"spec": spec_name, "case": case, "indicator": f"+1 K mean temperature at {T:g} C",
                     "per": "1 K", "se_kind": "cluster", "effect": e.effect, "se": e.se, "n": f.n})
    return pd.DataFrame(rows)


def cross_validate(d: pd.DataFrame) -> pd.DataFrame:
    """Leave one country out: coefficients from the other countries predict the held-out country's growth
    after fixed effects and trends are removed (the same residualisation for every model)."""
    base = models.level_model(d, t="tmean", p="prcp", lags=LAGS, conley_km=None).names
    cands = {"no weather": [], "mean temperature and precipitation": base}
    for name, spec in SPECS.items():
        cands[f"+ {name}"] = base + regressors(spec)
    dd = d.copy()
    dd["tbar"] = dd.groupby("GID_1")["tmean"].transform("mean")
    dd["p_m"] = dd["prcp"] / 1000
    dd = data.add_differences(dd, ["tmean", "p_m"], LAGS)
    for k in range(LAGS + 1):
        pre = "" if k == 0 else f"L{k}_"
        dd[f"{pre}dTxT"] = dd[f"{pre}d_tmean"] * dd["tbar"]
    allx = sorted({c for v in cands.values() for c in v})
    dd = dd.dropna(subset=["g", *allx]).reset_index(drop=True)
    z = absorb(dd[["g", *allx]].to_numpy(float), dd.GID_1.to_numpy(), dd.year.to_numpy(), dd.year.to_numpy(float), 1)
    y = z[:, 0]
    X = pd.DataFrame(z[:, 1:], columns=allx)
    out = []
    for name, cols in cands.items():
        err = np.zeros(len(y))
        for c in dd.GID_0.unique():
            test = (dd.GID_0 == c).to_numpy()
            if not cols:
                err[test] = y[test]
                continue
            b = np.linalg.lstsq(X.loc[~test, cols].to_numpy(), y[~test], rcond=None)[0]
            err[test] = y[test] - X.loc[test, cols].to_numpy() @ b
        out.append({"model": name, "regressors": len(cols), "rmse": float(np.sqrt((err ** 2).mean()))})
    out = pd.DataFrame(out)
    out["vs_no_weather_pct"] = 100 * (out.rmse / out.rmse.iloc[0] - 1)
    return out


def main() -> None:
    RES.mkdir(exist_ok=True)
    ind = build_indicators()
    d = data.panel("V2.11", ind)
    print(check_against_dose(d).round(3).to_string(index=False))
    d = prepare(d)

    eff = pd.concat([effects(d, s, "main") for s in SPECS])
    eff.to_csv(RES / "extremes_effects.csv", index=False)
    show = eff[eff.se_kind == "cluster"].assign(t=lambda x: x.effect / x.se)
    print(show[["spec", "indicator", "per", "effect", "se", "t"]].round(4).to_string(index=False))

    rob = []
    d2 = prepare(data.panel("V2", ind))
    for s in SPECS:
        rob.append(effects(d2, s, "DOSE V2", conley_km=None))
        rob.append(effects(d[d.GID_0 != "UZB"], s, "without Uzbekistan", conley_km=None))
        rob.append(effects(d, s, "no region trends", trend=0, conley_km=None))
        rob.append(effects(d, s, "quadratic region trends", trend=2, conley_km=None))
        rob.append(effects(d[d.year >= 1990], s, "from 1990", conley_km=None))
    pd.concat(rob).to_csv(RES / "extremes_robustness.csv", index=False)

    loco = []
    for c in sorted(d.GID_0.unique()):
        e = effects(d[d.GID_0 != c], "compound hot and dry", c, conley_km=None)
        loco.append(e[e.se_kind == "cluster"].assign(dropped=c))
    pd.concat(loco).to_csv(RES / "extremes_loco.csv", index=False)

    # poorer and richer regions: below or above the median of the region's mean GRP per capita in 2015 USD
    usd = pd.read_csv(data.VERSIONS["V2.11"], usecols=["GID_1", "grp_pc_usd_2015"]).groupby("GID_1").mean()
    rich = usd.grp_pc_usd_2015 > usd.grp_pc_usd_2015.median()
    het = []
    for label, keep in (("poorer half", ~rich), ("richer half", rich)):
        het.append(effects(d[d.GID_1.isin(keep[keep].index)], "compound hot and dry", label, conley_km=None))
    pd.concat(het).to_csv(RES / "extremes_heterogeneity.csv", index=False)

    cv = cross_validate(d)
    cv.to_csv(RES / "extremes_cv.csv", index=False)
    print(cv.round(5).to_string(index=False))


if __name__ == "__main__":
    main()
