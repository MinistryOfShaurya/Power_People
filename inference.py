"""
Further statistics for one coefficient of a regression from common.fe_ols(..., arrays=True).

The functions return a wild cluster bootstrap interval, a wild bootstrap p-value with the null hypothesis imposed,
an equivalence margin, a Conley standard error and the effective number of groups.
"""
import numpy as np, pandas as pd
from scipy import stats
from sklearn.neighbors import BallTree

R_EARTH = 6371.0088


def wild(r, term, reps=999, seed=1, level=0.95):
    """Wild cluster bootstrap-t with Rademacher weights, using the clusters of the regression.
    The null hypothesis is not imposed. Returns the lower limit, the upper limit and the p-value."""
    a = r.attrs; Xw, e, Xi, g = a['Xw'], a['e'], a['XtXi'], a['g']; n, k = Xw.shape; G = g.max() + 1; j = list(r.index).index(term)
    # Sum of the scores in each cluster.
    S = np.zeros((G, k)); np.add.at(S, g, Xw * e[:, None])
    A = np.zeros((G, k, k)); np.add.at(A, g, Xw[:, :, None] * Xw[:, None, :])
    adj = (G / (G - 1)) * ((n - 1) / (n - k)); rng = np.random.default_rng(seed); ts = np.empty(reps)
    for i in range(reps):
        # d is the coefficient of this draw minus the estimate.
        v = rng.choice([-1.0, 1.0], G); d = Xi @ (S.T @ v)
        Sb = v[:, None] * S - A @ d
        Vb = Xi @ (Sb.T @ Sb) @ Xi * adj
        ts[i] = d[j] / np.sqrt(Vb[j, j])
    b, se = r.loc[term, 'coef'], r.loc[term, 'se']; lo, hi = np.quantile(ts, [(1 - level) / 2, (1 + level) / 2])
    return b - hi * se, b - lo * se, float((np.abs(ts) >= abs(b / se)).mean())


def wild_null(r, term, reps=1999, seed=1):
    """Wild cluster bootstrap with the null hypothesis b = 0 imposed, using the clusters of the regression.
    The residuals come from the fit without the term, and the weights are Rademacher weights.
    Returns the p-value of the t statistic."""
    a = r.attrs; Xw, e, Xi, g = a['Xw'], a['e'], a['XtXi'], a['g']; n, k = Xw.shape; G = g.max() + 1; j = list(r.index).index(term)
    Yw = Xw @ r.coef.to_numpy() + e
    keep = [i for i in range(k) if i != j]
    # Fit the model without the term.
    br = np.linalg.lstsq(Xw[:, keep], Yw, rcond=None)[0]; er = Yw - Xw[:, keep] @ br
    S = np.zeros((G, k)); np.add.at(S, g, Xw * er[:, None])
    A = np.zeros((G, k, k)); np.add.at(A, g, Xw[:, :, None] * Xw[:, None, :])
    adj = (G / (G - 1)) * ((n - 1) / (n - k)); rng = np.random.default_rng(seed); ts = np.empty(reps)
    for i in range(reps):
        # d is the coefficient of this draw, which is zero on average under the null hypothesis.
        v = rng.choice([-1.0, 1.0], G); d = Xi @ (S.T @ v)
        Sb = v[:, None] * S - A @ d
        Vb = Xi @ (Sb.T @ Sb) @ Xi * adj
        ts[i] = d[j] / np.sqrt(Vb[j, j])
    t0 = r.loc[term, 'coef'] / r.loc[term, 'se']
    return float((np.abs(ts) >= abs(t0)).mean())


def equivalence(r, term, alpha=0.05):
    """Return the smallest margin m at which two one-sided tests reject both b <= -m and b >= m at the level `alpha`."""
    b, se = r.loc[term, 'coef'], r.loc[term, 'se']
    return abs(b) + stats.t.ppf(1 - alpha, r.attrs['clusters'] - 1) * se


def conley(r, term, lat, lon, km=100.0):
    """Conley (1999) standard error with a Bartlett kernel.
    The weight of a pair of observations falls linearly with distance and reaches zero at `km`.
    lat and lon are Series with the same index as the data passed to fe_ols."""
    a = r.attrs; s = a['Xw'] * a['e'][:, None]; Xi = a['XtXi']; j = list(r.index).index(term)
    pts = np.radians(np.c_[lat.reindex(a['rows']).to_numpy(float), lon.reindex(a['rows']).to_numpy(float)])
    tr = BallTree(pts, metric='haversine'); meat = np.zeros((s.shape[1],) * 2)
    # Work through the points in groups of 2,000 to limit memory use.
    for i0 in range(0, len(pts), 2000):
        ind, dist = tr.query_radius(pts[i0:i0 + 2000], r=km / R_EARTH, return_distance=True)
        for i, (q, d) in enumerate(zip(ind, dist)):
            meat += np.outer(s[i0 + i], ((1 - d * R_EARTH / km)[:, None] * s[q]).sum(axis=0))
    V = Xi @ meat @ Xi
    return float(np.sqrt(V[j, j]))


def effective(w, g):
    """Measure how concentrated the weights w are across the groups g.
    Returns the number of equal-sized groups with the same concentration (the inverse Herfindahl index), and the
    smallest number of groups that together hold half of the weight."""
    s = pd.Series(np.asarray(w, float)).groupby(np.asarray(g)).sum(); s = s / s.sum()
    c = np.cumsum(np.sort(s.to_numpy())[::-1])
    return 1 / (s ** 2).sum(), int(np.searchsorted(c, 0.5) + 1)
