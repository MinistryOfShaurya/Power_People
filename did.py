"""
Event-study estimators for a panel of utilities.

`stacked` is a stacked regression with state-by-year effects and corrective weights.
`cs` is the estimator of Callaway and Sant'Anna (2021) with units not yet treated as controls.
"""
import numpy as np, pandas as pd
from common import fe_ols


def stacked(U, first, busy_years, y, unit='us', state='state', pre=4, post=6, g_from=2005, g_to=2018, extra_fe=True, w=None, dose=None,
            corrective=True, ref=-1, lead=0, trend=False):
    """Stacked event study with one sub-panel for each event year g.

    Each sub-panel compares the units first treated in g with the units that have no event up to year g+post.

    first: first event year of the kind studied, for each unit.
    busy_years: table of unit and year for the events that rule out a unit as a control. A unit is a control only if
        it has no event in this table up to the end of the window.
    dose: size of the event for each unit. If given, the pooled coefficient is the change per unit of dose.
    corrective: if True, the controls of each sub-panel are reweighted to match its share of treated units
        (Wing, Freedman and Hollingsworth 2024).
    ref: event year that is left out and serves as the reference.
    lead: number of years before the event that get their own term in the pooled model. With lead=2, the change
        after the event is measured against years -4 and -3.
    trend: if True, the pooled model also includes a linear trend in event time for the treated units.

    Returns the event-time table, the pooled table, the number of treated units, the number of control units and the
    stacked data."""
    rows = []
    for g in range(g_from, g_to + 1):
        # Units first treated in year g, and units with an event up to the end of the window.
        tr = first.index[first == g]
        if len(tr) == 0: continue
        busy = set(busy_years[busy_years.year <= g + post][unit])
        d = U[U.year.between(g - pre, g + post) & (U[unit].isin(tr) | ~U[unit].isin(busy))].copy()
        # Keep only the units that have data for every year of the window.
        ok = d.groupby(unit).year.nunique() == pre + post + 1
        d = d[d[unit].isin(ok.index[ok])]
        d['treat'] = d[unit].isin(tr); d['rel'] = d.year - g; d['cohort'] = g
        rows.append(d)
    D = pd.concat(rows, ignore_index=True)
    # Each unit and each year (within a state if extra_fe is True) gets a separate fixed effect in each
    # sub-panel.
    D['unit_c'] = D[unit].astype(str) + '_' + D.cohort.astype(str)
    D['time_c'] = (D[state].astype(str) + '_' if extra_fe else '') + D.year.astype(str) + '_' + D.cohort.astype(str)
    D['wq'] = 1.0 if w is None else D[w].to_numpy(float)
    if corrective:
        n = D.drop_duplicates('unit_c').groupby(['cohort', 'treat']).size().unstack(fill_value=0)
        # Share of all treated units in the sub-panel divided by its share of all control units.
        q = (n[True] / n[True].sum()) / (n[False] / n[False].sum())
        D['wq'] *= np.where(D.treat, 1.0, D.cohort.map(q).to_numpy(float))
    # Event-time model: one indicator for each year around the event, except the reference year.
    X = []
    for k in range(-pre, post + 1):
        if k == ref: continue
        D[f'e{k}'] = (D.treat & (D.rel == k)).astype(float); X.append(f'e{k}')
    ev = fe_ols(D, y, X, fe=['unit_c', 'time_c'], w='wq', cluster=unit)
    ev.insert(0, 'rel', [int(c[1:]) for c in ev.index])
    ev = pd.concat([ev, pd.DataFrame({'rel': [ref], 'coef': [0.0], 'se': [0.0], 't': [np.nan], 'p': [np.nan]})]).sort_values('rel').reset_index(drop=True)
    # Pooled model: one indicator for all years from the event onwards.
    D['post'] = (D.treat & (D.rel >= 0)).astype(float); xs = ['post']
    if dose is not None: D['post'] *= D[unit].map(dose).fillna(0).to_numpy()
    for k in range(1, lead + 1): D[f'lead{k}'] = (D.treat & (D.rel == -k)).astype(float); xs.append(f'lead{k}')
    if trend: D['trend'] = D.treat * D.rel.astype(float); xs.append('trend')
    po = fe_ols(D, y, xs, fe=['unit_c', 'time_c'], w='wq', cluster=unit)
    return ev, po, D[unit][D.treat].nunique(), D[unit][~D.treat].nunique(), D


def cs(U, first, y, first_any=None, unit='us', pre=4, post=6, g_from=2005, g_to=2018, n_boot=300, seed=1, region=None):
    """Estimator of Callaway and Sant'Anna (2021).

    The effect of each treatment year (cohort) and calendar year is measured from the base year g-1. The controls are
    the units not yet treated. The effects are then averaged by event time, weighted by the number of treated units.

    first: first event year of the kind studied, for each unit. It defines the cohorts.
    first_any: first event year of any kind, for each unit. If it is not given, `first` is used.
    region: region of each unit. If given, each treated unit is compared only with controls in its own region, and at
        least three such controls are needed.

    The standard errors come from a bootstrap that resamples units."""
    W = U.pivot(index=unit, columns='year', values=y)
    G = first.reindex(W.index).fillna(np.inf)
    A = G if first_any is None else first_any.reindex(W.index).fillna(np.inf)
    # Leave out the units with an event before the first cohort.
    keep = (A >= g_from)
    W, G, A = W[keep], G[keep], A[keep]; years = list(W.columns); Y = W.to_numpy(float)
    g_arr = G.to_numpy(float); a_arr = A.to_numpy(float)
    r_arr = np.zeros(len(W), int) if region is None else pd.factorize(region.reindex(W.index))[0]
    cohorts = [g for g in range(g_from, g_to + 1) if (g_arr == g).any()]

    def estimate(idx):
        """Return the average effect at each event time for the units in idx."""
        Yb, gb, ab, rb = Y[idx], g_arr[idx], a_arr[idx], r_arr[idx]; th = {e: [] for e in range(-pre, post + 1)}
        for g in cohorts:
            tr = gb == g
            if not tr.any() or (g - 1) not in years: continue
            b = years.index(g - 1)
            for e in range(-pre, post + 1):
                t = g + e
                if t not in years or e == -1: continue
                # Controls have no event up to year t (or g, if later). dy is the change from the base year.
                c = ab > max(t, g); j = years.index(t); dy = Yb[:, j] - Yb[:, b]
                for r in np.unique(rb[tr]):
                    trr, cr = tr & (rb == r), c & (rb == r)
                    if cr.sum() < (5 if region is None else 3): continue
                    a = np.nanmean(dy[trr]) - np.nanmean(dy[cr])
                    if np.isfinite(a): th[e].append((a, trr.sum()))
        out = {e: (np.average([a for a, _ in v], weights=[n for _, n in v]) if v else np.nan) for e, v in th.items()}
        out[-1] = 0.0
        out['post'] = np.nanmean([out[e] for e in range(0, post + 1)])
        return out

    # Estimate on the full sample, then on samples of units drawn with replacement.
    n = len(Y); est = estimate(np.arange(n)); rng = np.random.default_rng(seed)
    B = [estimate(rng.integers(0, n, n)) for _ in range(n_boot)]
    rows = [{'rel': e, 'coef': est[e], 'se': np.nanstd([b[e] for b in B], ddof=1)} for e in list(range(-pre, post + 1)) + ['post']]
    # Number of units in the estimated cohorts.
    treated = int(((g_arr >= g_from) & (g_arr <= g_to)).sum())
    return pd.DataFrame(rows), treated, int((a_arr > g_to).sum())
