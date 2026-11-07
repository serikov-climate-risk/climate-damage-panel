"""Machine-learning checks on the panel, with the same fixed effects and the same leave-country-out logic.

All variables are first residualised on region and year effects and region trends (damage.panel.absorb), so the
learners see only within-region, within-year weather variation, as the regressions do.

gbm_importance  gradient boosting of residual growth on the weather indicators and two moderators (the region's
                mean temperature and income), folds grouped by country; permutation importance on the held-out
                folds says which inputs carry out-of-sample information, and partial dependence shows the shape
double_ml       the effect of one treatment (e.g. hot days) in a partially linear model (Chernozhukov et al.
                2018): gradient boosting predicts growth and the treatment from all other inputs, folds grouped by
                country, and the effect is the regression of one residual on the other; standard error clustered
                by country. Flexible controls instead of a linear specification.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.inspection import permutation_importance
from sklearn.model_selection import GroupKFold

PARAMS = dict(max_iter=300, learning_rate=0.05, max_leaf_nodes=15, min_samples_leaf=200, l2_regularization=1.0,
              random_state=0)


def _model(**kw) -> HistGradientBoostingRegressor:
    return HistGradientBoostingRegressor(**{**PARAMS, **kw})


def gbm_importance(X: pd.DataFrame, y: np.ndarray, groups: np.ndarray, folds: int = 5, repeats: int = 5) -> dict:
    """Out-of-fold skill against predicting zero, and permutation importance on held-out folds."""
    pred = np.zeros(len(y))
    imp = []
    for k, (tr, te) in enumerate(GroupKFold(folds).split(X, y, groups)):
        m = _model().fit(X.iloc[tr], y[tr])
        pred[te] = m.predict(X.iloc[te])
        r = permutation_importance(m, X.iloc[te], y[te], n_repeats=repeats, random_state=k,
                                   scoring="neg_mean_squared_error")
        imp.append(pd.Series(r.importances_mean, index=X.columns))
    mse0, mse = float((y ** 2).mean()), float(((y - pred) ** 2).mean())
    importance = pd.concat(imp, axis=1).mean(axis=1).sort_values(ascending=False)
    return {"rmse_zero": np.sqrt(mse0), "rmse_gbm": np.sqrt(mse), "skill_pct": 100 * (1 - mse / mse0),
            "importance": importance / mse0 * 100}          # % of the variance lost when an input is shuffled


def partial_dependence(X: pd.DataFrame, y: np.ndarray, feature: str, by: str, grid: np.ndarray,
                       by_values: list[float]) -> pd.DataFrame:
    """Average prediction as `feature` moves over `grid`, with `by` fixed at each of by_values (all else as observed)."""
    m = _model().fit(X, y)
    rows = []
    for b in by_values:
        for v in grid:
            Z = X.copy()
            Z[feature], Z[by] = v, b
            rows.append({by: b, feature: v, "prediction": float(m.predict(Z).mean())})
    out = pd.DataFrame(rows)
    out["prediction"] -= out.groupby(by)["prediction"].transform("first")
    return out


def double_ml(y: np.ndarray, d: np.ndarray, W: pd.DataFrame, groups: np.ndarray, folds: int = 5, **kw) -> dict:
    """Partially linear model y = theta d + g(W) + e with cross-fitting by country groups."""
    ry, rd = np.zeros(len(y)), np.zeros(len(y))
    for tr, te in GroupKFold(folds).split(W, y, groups):
        ry[te] = y[te] - _model(**kw).fit(W.iloc[tr], y[tr]).predict(W.iloc[te])
        rd[te] = d[te] - _model(**kw).fit(W.iloc[tr], d[tr]).predict(W.iloc[te])
    theta = float((rd @ ry) / (rd @ rd))
    e = ry - theta * rd
    g = pd.factorize(groups)[0]
    score = np.bincount(g, rd * e)
    se = float(np.sqrt((score ** 2).sum()) / (rd @ rd))
    return {"theta": theta, "se": se, "n": len(y)}
