"""Fixed-effects panel regression with absorbed effects and three kinds of standard errors.

Region and year fixed effects, and optionally region-specific linear or quadratic trends, are absorbed by
alternating projections (the method of alternating projections of Gaure 2013): each variable is projected off
every group of effects in turn until it no longer changes. By the Frisch-Waugh-Lovell theorem, OLS on the
residualised variables gives the coefficients of the full dummy regression.

Standard errors: clustered by a group (country by default), and Conley (1999) spatial HAC within each year with a
Bartlett kernel falling to zero at a cut-off distance, so that neighbouring regions hit by the same weather are not counted as
independent evidence.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd

EARTH_RADIUS_KM = 6371.0


def _demean_groups(x: np.ndarray, codes: np.ndarray, n: int) -> np.ndarray:
    s = np.zeros((n, x.shape[1]))
    np.add.at(s, codes, x)
    c = np.bincount(codes, minlength=n)[:, None]
    return x - (s / np.maximum(c, 1))[codes]


class _Detrender:
    """Removes a group-specific polynomial in t (intercept included) by OLS within each group, for all groups
    at once: the per-group normal equations are accumulated and solved as a batch."""

    def __init__(self, codes: np.ndarray, n: int, t: np.ndarray, order: int):
        tm = np.bincount(codes, t, minlength=n) / np.maximum(np.bincount(codes, minlength=n), 1)
        tt = (t - tm[codes]) / 10.0
        self.codes, self.n = codes, n
        self.B = np.vander(tt, order + 1, increasing=True)                  # n_obs x p
        p = self.B.shape[1]
        btb = np.zeros((n, p, p))
        np.add.at(btb, codes, self.B[:, :, None] * self.B[:, None, :])
        # groups with too few years for the full polynomial: a ridge term keeps the system solvable and
        # leaves the fit (the projection onto the identified directions) essentially unchanged
        self.inv = np.linalg.inv(btb + 1e-9 * np.eye(p))

    def __call__(self, x: np.ndarray) -> np.ndarray:
        btx = np.zeros((self.n, self.B.shape[1], x.shape[1]))
        np.add.at(btx, self.codes, self.B[:, :, None] * x[:, None, :])
        coef = self.inv @ btx                                                 # groups x p x k
        return x - np.einsum("ip,ipk->ik", self.B, coef[self.codes])


def absorb(x: np.ndarray, region: np.ndarray, year: np.ndarray, t: np.ndarray, trend: int = 0,
           tol: float = 1e-10, max_iter: int = 1000) -> np.ndarray:
    """Residualise the columns of x on region effects (with region trends of the given order) and year effects."""
    x = np.asarray(x, dtype=float)
    rc, rn = pd.factorize(region)[0], len(np.unique(region))
    yc, yn = pd.factorize(year)[0], len(np.unique(year))
    scale = np.maximum(np.abs(x).max(axis=0), 1e-12)
    detrend = _Detrender(rc, rn, t, trend) if trend else None
    for _ in range(max_iter):
        prev = x
        x = detrend(x) if trend else _demean_groups(x, rc, rn)
        x = _demean_groups(x, yc, yn)
        if (np.abs(x - prev).max(axis=0) / scale).max() < tol:
            break
    return x


def haversine_km(lat: np.ndarray, lon: np.ndarray) -> np.ndarray:
    la, lo = np.radians(lat)[:, None], np.radians(lon)[:, None]
    a = np.sin((la - la.T) / 2) ** 2 + np.cos(la) * np.cos(la.T) * np.sin((lo - lo.T) / 2) ** 2
    return 2 * EARTH_RADIUS_KM * np.arcsin(np.sqrt(np.clip(a, 0, 1)))


@dataclass
class Fit:
    names: list[str]
    coef: np.ndarray
    cov: dict            # kind -> covariance matrix
    n: int
    dof: int
    resid: np.ndarray

    def se(self, kind: str = "cluster") -> np.ndarray:
        return np.sqrt(np.diag(self.cov[kind]))

    def table(self) -> pd.DataFrame:
        out = pd.DataFrame({"coef": self.coef}, index=self.names)
        for k in self.cov:
            out[f"se_{k}"] = self.se(k)
        return out

    def linear(self, w: np.ndarray, kind: str = "cluster") -> tuple[float, float]:
        """Estimate and standard error of the linear combination w @ coef."""
        w = np.asarray(w, dtype=float)
        return float(w @ self.coef), float(np.sqrt(w @ self.cov[kind] @ w))


def fit(df: pd.DataFrame, y: str, x: list[str], region: str = "GID_1", year: str = "year", cluster: str = "GID_0",
        trend: int = 1, conley_km: float | None = 500.0, lat: str = "lat", lon: str = "lon") -> Fit:
    """Two-way fixed-effects regression of y on x with region trends of order `trend` (0: none)."""
    d = df.dropna(subset=[y, *x]).reset_index(drop=True)
    t = d[year].to_numpy(dtype=float)
    z = absorb(d[[y, *x]].to_numpy(dtype=float), d[region].to_numpy(), d[year].to_numpy(), t, trend)
    yy, xx = z[:, 0], z[:, 1:]
    xtx_inv = np.linalg.inv(xx.T @ xx)
    b = xtx_inv @ xx.T @ yy
    e = yy - xx @ b
    n, k = xx.shape
    n_fe = d[region].nunique() * (trend + 1) + d[year].nunique() - 1
    dof = n - k - n_fe
    cov = {"ols": xtx_inv * (e @ e) / dof}
    # cluster-robust (CR1)
    g = pd.factorize(d[cluster])[0]
    G = g.max() + 1
    sc = np.zeros((G, k))
    np.add.at(sc, g, xx * e[:, None])
    adj = G / (G - 1) * (n - 1) / dof
    cov["cluster"] = adj * xtx_inv @ (sc.T @ sc) @ xtx_inv
    if conley_km is not None and lat in d and lon in d:
        meat = np.zeros((k, k))
        u = xx * e[:, None]
        for _, idx in d.groupby(year).indices.items():
            dist = haversine_km(d[lat].to_numpy()[idx], d[lon].to_numpy()[idx])
            w = np.clip(1.0 - dist / conley_km, 0.0, None)     # Bartlett kernel: weight falls linearly to zero
            meat += u[idx].T @ w @ u[idx]
        # the Bartlett kernel on the sphere does not guarantee a positive semi-definite estimate: clip the
        # (small) negative eigenvalues of the meat to zero
        val, vec = np.linalg.eigh((meat + meat.T) / 2)
        meat = (vec * np.clip(val, 0, None)) @ vec.T
        cov["conley"] = n / dof * xtx_inv @ meat @ xtx_inv
    return Fit(list(x), b, cov, n, dof, e)
