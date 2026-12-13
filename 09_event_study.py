#!/usr/bin/env python3
"""
Does a plant opening or retirement change the residential price of the utility that hosts it?

A utility hosts a plant when it serves the tract nearest to the plant (05_territories.py; other definitions below).
An event is 100 MW or more opened, or retired, at one plant in one year. Utilities are
followed from four years before their first event to six years after and compared with utilities of the same state that
have no event in that window (stacked design, utility and state-by-year effects, standard errors clustered by utility).
The group-time estimator of Callaway and Sant'Anna with not-yet-treated controls is run beside it.
A second form scales the event by its size: the change in price per log point of 1 + kW of new (or retired) capacity per
residential customer of the host (a log, because a small utility can host a plant of several kW per customer). Every pooled estimate carries mde_80, the smallest change it would detect at the 5% level four
times in five (2.8 standard errors).

Output: results/event_study_paths.csv   coefficient by year relative to the event
        results/event_study_pooled.csv  average change after the event
"""
import numpy as np, pandas as pd
from common import *
import did

PRE, POST, G0, G1 = 4, 6, 2005, 2018
U = pd.read_csv(os.path.join(PROC, 'utility_year.csv'))
T = pd.read_parquet(os.path.join(PROC, 'utility_county.parquet'))
EV = pd.read_csv(os.path.join(PROC, 'plant_events.csv'), dtype={'county_fips': str})
PY = pd.read_parquet(os.path.join(PROC, 'plant_year.parquet'), columns=['plant_id', 'year', 'grid_owner_id'])

us = lambda d: d.utility_id_eia.astype(int).astype(str) + '_' + d.state
U = U[(U.kind != 'rep') & ~U.short_form].copy(); U['us'] = us(U)
n = U.groupby('us').year.nunique(); U = U[U.us.isin(n.index[n == len(YEARS)])]          # utilities reporting every year
for c, k in [('res_price', 'lp'), ('res_bill', 'lb'), ('res_use', 'lu'), ('com_price', 'lc'), ('ind_price', 'li')]: U[k] = np.log(U[c])
T['us'] = us(T); T['cshare'] = T.customers_est / T.groupby(['fips', 'year']).customers_est.transform('sum')
cust = U[U.year == 2010].set_index('us').res_customers
U['cust_2010'] = U.us.map(cust)                    # weight for the estimates that count households: residential customers in 2010
print('utilities in the panel', U.us.nunique(), '| share of residential customers', round(U[U.year == YEAR].res_customers.sum() /
      pd.read_csv(os.path.join(PROC, 'utility_year.csv')).query('year == @YEAR').res_customers.sum(), 3))

E = EV.groupby(['plant_id', 'year', 'event']).agg(mw=('mw', 'sum'), fips=('county_fips', 'first'), state=('state', 'first'), operator=('utility_id_eia', 'first'),
                                                  owner_type=('owner_type', 'first')).reset_index()
HOST = pd.read_csv(os.path.join(PROC, 'plant_utility.csv'), dtype={'geoid': str}).set_index('plant_id').host_utility_id
top = EV.sort_values('mw', ascending=False).drop_duplicates(['plant_id', 'year', 'event']).set_index(['plant_id', 'year', 'event']).group
E['group'] = top.reindex(pd.MultiIndex.from_frame(E[['plant_id', 'year', 'event']])).to_numpy()
E = E[E.fips.notna() & E.year.between(2002, 2024)]


def hosts(e, how='tract', share=0.10):
    """Utility-states that host each event."""
    if how == 'tract':                                # the utility of the tract nearest to the plant
        e = e.assign(utility_id_eia_host=e.plant_id.map(HOST)).dropna(subset=['utility_id_eia_host'])
        return e.assign(us=e.utility_id_eia_host.astype(int).astype(str) + '_' + e.state)
    if how == 'county':                               # every utility with a given share of the customers of the plant's county
        m = e.drop(columns='state').merge(T[T.cshare >= share][['us', 'utility_id_eia', 'fips', 'year']], on=['fips', 'year'])
        return m.rename(columns={'utility_id_eia': 'utility_id_eia_host'})
    if how == 'grid':                                 # the utility whose lines the plant connects to (reported from 2007)
        g = PY.dropna(subset=['grid_owner_id']).sort_values('year').drop_duplicates('plant_id', keep='last').set_index('plant_id').grid_owner_id
        e = e.assign(utility_id_eia_host=e.plant_id.map(g)).dropna(subset=['utility_id_eia_host'])
        return e.merge(U[['us', 'utility_id_eia', 'state']].drop_duplicates(), left_on=['utility_id_eia_host', 'state'], right_on=['utility_id_eia', 'state'])


def run(label, event, y='lp', mw=100, groups=None, own=None, kind=None, how='tract', share=0.10, rel_size=None, cs=True, w=None, per_kw=False):
    e = E[(E.event == event) & (E.mw >= mw)]
    if groups: e = e[e.group.isin(groups)]
    m = hosts(e, how, share)
    hostid = m.utility_id_eia_host
    if own is True: m = m[m.operator == hostid]
    if own is False: m = m[m.operator != hostid]
    if rel_size is not None:                          # event size against the utility's customers, kW per customer
        k = 1000 * m.mw / m.us.map(cust); m = m[(k >= rel_size[0]) & (k < rel_size[1])]
    Uk = U if kind is None else U[U.kind == kind]
    m = m[m.us.isin(set(Uk.us))]
    first = m.groupby('us').year.min()
    if first.between(G0, G1).sum() < 10: return None
    anyev = hosts(E[(E.event == event) & (E.mw >= min(mw, 100))], how, share)       # every event of this kind, whoever runs the plant
    anyev = anyev[anyev.us.isin(set(Uk.us))]; first_any = anyev.groupby('us').year.min()
    dose = None
    if per_kw:                                        # kW of the first event per residential customer of the host, log of 1 + kW
        dose = np.log1p(1000 * m[m.year == m.us.map(first)].groupby('us').mw.sum() / cust.reindex(first.index))
    ev, po, nt, nc, _ = did.stacked(Uk, first, anyev[['us', 'year']], y, pre=PRE, post=POST, g_from=G0, g_to=G1, w=w, dose=dose)
    ev = ev.assign(design='stacked'); pooled = [dict(design='stacked', coef=po.coef.iat[0], se=po.se.iat[0], p=po.p.iat[0], treated=nt, controls=nc)]
    if cs:
        c, n1, n0 = did.cs(Uk[['us', 'year', y]], first, y, first_any=first_any, pre=PRE, post=POST, g_from=G0, g_to=G1)
        pooled.append(dict(design='group-time', coef=c.coef.iloc[-1], se=c.se.iloc[-1], p=np.nan, treated=n1, controls=n0))
        ev = pd.concat([ev, c.iloc[:-1].assign(design='group-time')])
    tag = dict(label=label, event=event, outcome=y)
    return ev.assign(**tag), pd.DataFrame(pooled).assign(**tag)


OUTC = {'lp': 'log residential price', 'lb': 'log residential bill', 'lu': 'log residential use', 'lc': 'log commercial price',
        'li': 'log industrial price'}
SPECS = []
for event in ['opening', 'retirement']:
    SPECS += [dict(label='all plants', event=event),
              dict(label='plant run by the host utility', event=event, own=True),
              dict(label='plant run by another company', event=event, own=False),
              dict(label='fossil', event=event, groups=['fossil']),
              dict(label='300 MW or more', event=event, mw=300),
              dict(label='hosts are the utilities with a tenth of the county or more', event=event, how='county', cs=False),
              dict(label='hosts are the utilities with half of the county or more', event=event, how='county', share=0.5, cs=False),
              dict(label='host owns the lines the plant connects to', event=event, how='grid', cs=False),
              dict(label='investor-owned hosts', event=event, kind='iou', cs=False),
              dict(label='cooperative hosts', event=event, kind='coop', cs=False),
              dict(label='public power hosts', event=event, kind='public', cs=False),
              dict(label='below 1 kW per customer', event=event, rel_size=(0, 1), cs=False),
              dict(label='1 kW per customer or more', event=event, rel_size=(1, np.inf), cs=False)]
    for y in ['lb', 'lu', 'lc', 'li']: SPECS.append(dict(label='all plants', event=event, y=y, cs=False))
SPECS += [dict(label='all plants, weighted by customers', event='opening', w='cust_2010', cs=False),
          dict(label='plant run by the host utility, weighted by customers', event='opening', own=True, w='cust_2010', cs=False),
          dict(label='all plants, weighted by customers', event='retirement', w='cust_2010', cs=False),
          dict(label='wind and solar', event='opening', groups=['wind', 'solar']),
          dict(label='plant run by the host utility', event='opening', own=True, y='lb', cs=False),
          dict(label='plant run by the host utility', event='opening', own=True, y='lc', cs=False),
          dict(label='plant run by the host utility', event='opening', own=True, y='li', cs=False),
          dict(label='plant run by the host utility, fossil', event='opening', own=True, groups=['fossil'], cs=False),
          dict(label='plant run by the host utility, wind and solar', event='opening', own=True, groups=['wind', 'solar'], cs=False),
          dict(label='all plants, per log of 1 + kW per customer', event='opening', per_kw=True, cs=False),
          dict(label='plant run by the host utility, per log of 1 + kW per customer', event='opening', own=True, per_kw=True, cs=False),
          dict(label='host owns the lines the plant connects to, per log of 1 + kW per customer', event='opening', how='grid', per_kw=True, cs=False),
          dict(label='all plants, per log of 1 + kW per customer', event='retirement', per_kw=True, cs=False)]

paths, pooled = [], []
for s in SPECS:
    out = run(**s)
    if out is None:                                   # too few events to say anything
        print('skipped', s['label'], s['event'], '| fewer than 10 treated utilities'); continue
    a, b = out; r = b.iloc[0]
    if r.treated < 10:
        print('skipped', s['label'], s['event'], '| treated utilities', r.treated); continue
    paths.append(a); pooled.append(b)
    print(f"{s['event']:10s} {OUTC[s.get('y', 'lp')][4:]:18s} {s['label']:45s} {100 * r.coef:6.2f} ({100 * r.se:.2f})  treated {r.treated:4d}  controls {r.controls:4d}"
          + (f"  | group-time {100 * b.iloc[1].coef:6.2f} ({100 * b.iloc[1].se:.2f})" if len(b) > 1 else ''))
P = pd.concat(paths, ignore_index=True); Q = pd.concat(pooled, ignore_index=True)
for d in (P, Q): d['outcome'] = d.outcome.map(OUTC)
Q['mde_80'] = 2.8 * Q.se
P[['event', 'label', 'outcome', 'design', 'rel', 'coef', 'se']].to_csv(os.path.join(OUT, 'event_study_paths.csv'), index=False)
Q[['event', 'label', 'outcome', 'design', 'coef', 'se', 'mde_80', 'p', 'treated', 'controls']].to_csv(os.path.join(OUT, 'event_study_pooled.csv'), index=False)
