"""Stage 1: damage functions from DOSE's own annual temperature and precipitation, and how robust they are.

Outputs in results/: annual_models.csv (coefficients), annual_effects.csv (effect of +1 K by climate),
annual_robustness.csv (data version, trends, dropped data-source changes, standard errors),
annual_loco.csv (leave one country out).
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from damage import data, models  # noqa: E402

RES = ROOT / "results"
TEMPS = np.array([0.0, 5.0, 10.0, 15.0, 20.0, 25.0])
LAGS = 3
CONLEY = 500.0


def panel(version: str) -> pd.DataFrame:
    try:
        return data.panel(version)
    except Exception:                       # boundaries not built yet: no centroids, no spatial errors
        d = data.load_dose(version)
        d["g"] = data.growth(d)
        return d


def effects(d: pd.DataFrame, label: str, **kw) -> pd.DataFrame:
    kinds = ["cluster"] + (["conley"] if "lat" in d and kw.get("conley_km", CONLEY) else [])
    kw.setdefault("conley_km", CONLEY if "lat" in d else None)
    fg = models.growth_model(d, **kw)
    fl = models.level_model(d, lags=LAGS, **kw)
    out = []
    for kind in kinds:
        a = models.growth_marginal(fg, TEMPS, kind).assign(model="growth", se_kind=kind)
        b = models.level_effect(fl, "T_a", TEMPS, LAGS, kind).assign(model=f"level, lags 0-{LAGS}", se_kind=kind)
        out += [a, b]
    return pd.concat(out).assign(case=label, n=fg.n)


def main() -> None:
    RES.mkdir(exist_ok=True)
    d = panel("V2.11")
    print(f"{d['g'].notna().sum()} growth observations, {d.GID_1.nunique()} regions, {d.GID_0.nunique()} countries")
    kw = {"conley_km": CONLEY if "lat" in d else None}
    tables = []
    for name, f in (("growth", models.growth_model(d, **kw)), (f"level lags 0-{LAGS}", models.level_model(d, lags=LAGS, **kw))):
        tables.append(f.table().assign(model=name, n=f.n))
    pd.concat(tables).to_csv(RES / "annual_models.csv")

    rob = [effects(d, "main (DOSE V2.11, linear region trends)")]
    rob.append(effects(panel("V2"), "DOSE V2 (before the 2025 corrections)"))
    rob.append(effects(d[d.GID_0 != "UZB"], "without Uzbekistan"))
    rob.append(effects(d, "no region trends", trend=0))
    rob.append(effects(d, "quadratic region trends", trend=2))
    sc = d["StructChange"].fillna(0) != 0        # DOSE: first year of a new data source; its growth is spurious
    rob.append(effects(d.assign(g=d["g"].where(~sc)), "years with a change of data source dropped"))
    q = d["g"].quantile([0.005, 0.995])
    rob.append(effects(d.assign(g=d["g"].where(d["g"].between(*q))), "growth outside 0.5-99.5% dropped"))
    rob = pd.concat(rob)
    rob.to_csv(RES / "annual_robustness.csv", index=False)
    show = rob[(rob.se_kind == "cluster") & rob["T"].isin([5.0, 15.0, 25.0])]
    print(show.pivot_table(index=["model", "case"], columns="T", values="effect").round(4).to_string())

    loco = []
    for c in sorted(d.GID_0.unique()):
        e = effects(d[d.GID_0 != c], c, conley_km=None)
        loco.append(e[e.se_kind == "cluster"].assign(dropped=c))
    loco = pd.concat(loco)
    loco.to_csv(RES / "annual_loco.csv", index=False)
    for m in loco.model.unique():
        x = loco[(loco.model == m) & (loco["T"] == 25.0)].set_index("dropped").effect
        print(m, "effect at 25 C, leave one country out: min", x.idxmin(), round(x.min(), 4),
              "max", x.idxmax(), round(x.max(), 4))


if __name__ == "__main__":
    main()
