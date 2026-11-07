"""Figures for the README: figures/effects.png (lasting effects with 95% intervals under both kinds of standard
errors) and figures/loco.png (leave one country out: annual temperature against heat extremes)."""

from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
RES, FIG = ROOT / "results", ROOT / "figures"
LABEL = {"heat_days": "Heat days (> p95), +10", "hot_days": "Hot days (> p90), +10", "dry_days": "Dry days, +10",
         "hot_dry": "Compound hot and dry days, +10", "pext": "Extreme precipitation, +100 mm",
         "wet_days": "Wet days, +10", "tvar": "Day-to-day variability, +1 K", "tx_record": "Record-breaking heat year"}
BLUE, ORANGE, GREY = "#1F5FA8", "#C8590F", "#8A94A6"


def effects() -> None:
    e = pd.read_csv(RES / "extremes_effects.csv")
    rows = [("single hazards", "heat_days"), ("compound hot and dry", "hot_days"), ("compound hot and dry", "dry_days"),
            ("compound hot and dry", "hot_dry"), ("record-breaking heat", "tx_record"), ("single hazards", "pext"),
            ("single hazards", "wet_days"), ("single hazards", "tvar")]
    fig, ax = plt.subplots(figsize=(7.5, 4.6))
    for i, (spec, ind) in enumerate(rows):
        for kind, color, dy in (("cluster", BLUE, -0.12), ("conley", ORANGE, 0.12)):
            r = e[(e.spec == spec) & (e.indicator == ind) & (e.se_kind == kind)].iloc[0]
            ax.errorbar(100 * r.effect, i + dy, xerr=196 * r.se, fmt="o", color=color, ms=5, capsize=2,
                        label={"cluster": "clustered by country", "conley": "Conley, 500 km"}[kind] if i == 0 else None)
    ax.axvline(0, color=GREY, lw=1)
    ax.set_yticks(range(len(rows)))
    ax.set_yticklabels([LABEL[r[1]] for r in rows])
    ax.invert_yaxis()
    ax.set_xlabel("Lasting effect on regional output after four years, %  (95% interval)")
    ax.legend(frameon=False, loc="upper right", fontsize=9)
    ax.spines[["top", "right"]].set_visible(False)
    fig.tight_layout()
    fig.savefig(FIG / "effects.png", dpi=160)


def loco() -> None:
    a = pd.read_csv(RES / "annual_loco.csv")
    a = a[(a.model.str.startswith("level")) & (a["T"] == 25.0)].effect * 100
    x = pd.read_csv(RES / "extremes_loco.csv")
    hot = x[x.indicator == "hot_days"].effect * 100
    hd = x[x.indicator == "hot_dry"].effect * 100
    fig, ax = plt.subplots(figsize=(7.5, 3.2))
    rng = np.random.default_rng(0)
    for i, (vals, name, c) in enumerate(((a, "+1 K annual mean\ntemperature at 25 C", GREY),
                                         (hot, "+10 hot days", BLUE), (hd, "+10 compound hot\nand dry days", ORANGE))):
        ax.scatter(vals, i + rng.uniform(-0.15, 0.15, len(vals)), s=12, color=c, alpha=0.7)
    ax.axvline(0, color="#14213D", lw=1)
    ax.set_yticks(range(3))
    ax.set_yticklabels(["+1 K annual mean\ntemperature at 25 C", "+10 hot days", "+10 compound hot\nand dry days"])
    ax.invert_yaxis()
    ax.set_xlabel("Estimate with one of 83 countries left out, % of output")
    ax.spines[["top", "right"]].set_visible(False)
    fig.tight_layout()
    fig.savefig(FIG / "loco.png", dpi=160)


if __name__ == "__main__":
    FIG.mkdir(exist_ok=True)
    effects()
    loco()
