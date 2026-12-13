"""
Event-study estimators for a utility panel: stacked (state-by-year effects, corrective weights) and
Callaway and Sant'Anna (2021) with not-yet-treated controls
"""
import numpy as np, pandas as pd
from common import fe_ols


def stacked(U, first, busy_years, y, unit='us', state='state', pre=4, post=6, g_from=2005, g_to=2018, extra_fe=True, w=None, dose=None,
            corrective=True, ref=-1, lead=0, trend=False):
    """One sub-panel per event year g: units first treated in g vs units with no event up to g+post
    first: unit -> first event year of the kind studied
    busy_years: (unit, year) of every event of any kind, controls have none before the window ends
    dose: unit -> event size, pooled coef = change per unit of dose
    corrective: controls of each sub-panel reweighted to the share of treated units in it (Wing, Freedman and Hollingsworth 2024)
    ref: year left out of the event-time path. lead: years before the event given their own term in the pooled model
        (lead=2 -> the change after the event is measured against years -4 and -3)
    trend: the pooled model also carries a linear trend of the treated units in event time
    returns (event-time table, pooled table, treated units, control units, stacked data)"""
    rows = []
    for g in range(g_from, g_to + 1):
        tr = first.index[first == g]
        if len(tr) == 0: continue
        busy = set(busy_years[busy_years.year <= g + post][unit])
        d = U[U.year.between(g - pre, g + post) & (U[unit].isin(tr) | ~U[unit].isin(busy))].copy()
        ok = d.groupby(unit).year.nunique() == pre + post + 1           # full window only
        d = d[d[unit].isin(ok.index[ok])]
        d['treat'] = d[unit].isin(tr); d['rel'] = d.year - g; d['cohort'] = g
        rows.append(d)
    D = pd.concat(rows, ignore_index=True)
    D['unit_c'] = D[unit].astype(str) + '_' + D.cohort.astype(str)
    D['time_c'] = (D[state].astype(str) + '_' if extra_fe else '') + D.year.astype(str) + '_' + D.cohort.astype(str)
    D['wq'] = 1.0 if w is None else D[w].to_numpy(float)
    if corrective:
        n = D.drop_duplicates('unit_c').groupby(['cohort', 'treat']).size().unstack(fill_value=0)
        q = (n[True] / n[True].sum()) / (n[False] / n[False].sum())      # sub-panel's share of treated units over its share of controls
        D['wq'] *= np.where(D.treat, 1.0, D.cohort.map(q).to_numpy(float))
    X = []
    for k in range(-pre, post + 1):
        if k == ref: continue
        D[f'e{k}'] = (D.treat & (D.rel == k)).astype(float); X.append(f'e{k}')
    ev = fe_ols(D, y, X, fe=['unit_c', 'time_c'], w='wq', cluster=unit)
    ev.insert(0, 'rel', [int(c[1:]) for c in ev.index])
    ev = pd.concat([ev, pd.DataFrame({'rel': [ref], 'coef': [0.0], 'se': [0.0], 't': [np.nan], 'p': [np.nan]})]).sort_values('rel').reset_index(drop=True)
    D['post'] = (D.treat & (D.rel >= 0)).astype(float); xs = ['post']
    if dose is not None: D['post'] *= D[unit].map(dose).fillna(0).to_numpy()
    for k in range(1, lead + 1): D[f'lead{k}'] = (D.treat & (D.rel == -k)).astype(float); xs.append(f'lead{k}')
    if trend: D['trend'] = D.treat * D.rel.astype(float); xs.append('trend')
    po = fe_ols(D, y, xs, fe=['unit_c', 'time_c'], w='wq', cluster=unit)
    return ev, po, D[unit][D.treat].nunique(), D[unit][~D.treat].nunique(), D


def cs(U, first, y, first_any=None, unit='us', pre=4, post=6, g_from=2005, g_to=2018, n_boot=300, seed=1, region=None):
    """Group-time effects, not-yet-treated controls, base period g-1, aggregated by event time
    first: unit -> first event year of the kind studied (cohorts)
    first_any: unit -> first event year of any kind (= first if not given)
    region: unit -> region. Given, each treated unit is compared with the controls of its own region (3 or more)
    s.e. from a bootstrap over units"""
    W = U.pivot(index=unit, columns='year', values=y)
    G = first.reindex(W.index).fillna(np.inf)
    A = G if first_any is None else first_any.reindex(W.index).fillna(np.inf)
    keep = (A >= g_from)                                   # units with an event before the first cohort are left out
    W, G, A = W[keep], G[keep], A[keep]; years = list(W.columns); Y = W.to_numpy(float)
    g_arr = G.to_numpy(float); a_arr = A.to_numpy(float)
    r_arr = np.zeros(len(W), int) if region is None else pd.factorize(region.reindex(W.index))[0]
    cohorts = [g for g in range(g_from, g_to + 1) if (g_arr == g).any()]

    def estimate(idx):
        Yb, gb, ab, rb = Y[idx], g_arr[idx], a_arr[idx], r_arr[idx]; th = {e: [] for e in range(-pre, post + 1)}
        for g in cohorts:
            tr = gb == g
            if not tr.any() or (g - 1) not in years: continue
            b = years.index(g - 1)
            for e in range(-pre, post + 1):
                t = g + e
                if t not in years or e == -1: continue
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

    n = len(Y); est = estimate(np.arange(n)); rng = np.random.default_rng(seed)
    B = [estimate(rng.integers(0, n, n)) for _ in range(n_boot)]
    rows = [{'rel': e, 'coef': est[e], 'se': np.nanstd([b[e] for b in B], ddof=1)} for e in list(range(-pre, post + 1)) + ['post']]
    treated = int(((g_arr >= g_from) & (g_arr <= g_to)).sum())          # units in a cohort that is estimated
    return pd.DataFrame(rows), treated, int((a_arr > g_to).sum())
