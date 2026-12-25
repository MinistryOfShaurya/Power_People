#!/usr/bin/env python3
"""
Event study of the host utility's residential price around plant openings and retirements.

The host is the main utility of the tract nearest to the plant, in the state of that tract. Other definitions of the host
are also used (see below).
An event is the opening or retirement of 100 MW or more at one plant in one year. An opening can be a new plant or new
units at an existing plant. Two estimates use only the hosts whose first opening was at a new plant.
The window covers 4 years before the event to 6 years after it. The controls are utilities of the same state that have
no event of the same kind (opening or retirement) up to the end of the window, counting events from 2002.
The main design is a stacked regression with utility effects, state-by-year effects and corrective weights. Standard
errors are clustered by utility. The second design is the estimator of Callaway and Sant'Anna, with controls that are not
yet treated, taken either from all states or from the same census division.
In the dose version, the estimate is the price change per log point of 1 + kW per residential customer of the host.
mde_80 is the smallest change that a test at the 5% level would detect in 80% of samples (2.8 standard errors).
p_holm and p_bh are p-values adjusted over the subgroups of the price estimate (definitions of the host and the plant,
sizes, owners, wind and solar), separately for openings and for retirements.

Output:
    results/event_study_paths.csv   coefficient for each year relative to the event
    results/event_study_pooled.csv  average change after the event
    results/event_study_sample.csv  coverage of the panel, number of hosts in each group of events, and overlap of the groups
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
# Keep the utilities that report in every year.
n = U.groupby('us').year.nunique(); U = U[U.us.isin(n.index[n == len(YEARS)])]
for c, k in [('res_price', 'lp'), ('res_bill', 'lb'), ('res_use', 'lu'), ('com_price', 'lc'), ('ind_price', 'li')]: U[k] = np.log(U[c])
T['us'] = us(T); T['cshare'] = T.customers_est / T.groupby(['fips', 'year']).customers_est.transform('sum')
cust = U[U.year == 2010].set_index('us').res_customers
U['cust_2010'] = U.us.map(cust)                    # weight for the household estimates: residential customers in 2010
DIV = U.drop_duplicates('us').set_index('us').state.map(STATE_DIVISION)
print('utilities in the panel', U.us.nunique(), '| share of residential customers', round(U[U.year == YEAR].res_customers.sum() /
      pd.read_csv(os.path.join(PROC, 'utility_year.csv')).query('year == @YEAR').res_customers.sum(), 3))

E = EV.groupby(['plant_id', 'year', 'event']).agg(mw=('mw', 'sum'), fips=('county_fips', 'first'), state=('state', 'first'), operator=('utility_id_eia', 'first'),
                                                  owner_type=('owner_type', 'first')).reset_index()
HOST = pd.read_csv(os.path.join(PROC, 'plant_utility.csv'), dtype={'geoid': str}).set_index('plant_id')
top = EV.sort_values('mw', ascending=False).drop_duplicates(['plant_id', 'year', 'event']).set_index(['plant_id', 'year', 'event']).group
E['group'] = top.reindex(pd.MultiIndex.from_frame(E[['plant_id', 'year', 'event']])).to_numpy()
EA = E[E.fips.notna()]                              # events of every year from 1990, used to find earlier openings of the hosts
E = EA[EA.year.between(2002, 2024)].copy()
# A plant is new in the year in which its first unit opened.
GEN = pd.read_csv(os.path.join(PROC, 'generators.csv'), low_memory=False)
GEN = GEN[GEN.status_class.isin(['operable', 'retired']) & GEN.lat.notna() & GEN.open_year.notna() & (GEN.cap_mw > 0)]
E['new_site'] = E.year == E.plant_id.map(GEN.groupby('plant_id').open_year.min())


def hosts(e, how='tract', share=0.10):
    """Return the utilities (by state) that host each event."""
    if how == 'tract':                                # the main utility of the tract nearest to the plant
        e = e.assign(utility_id_eia_host=e.plant_id.map(HOST.host_utility_id), host_state=e.plant_id.map(HOST.host_state)).dropna(subset=['utility_id_eia_host'])
        return e.assign(us=e.utility_id_eia_host.astype(int).astype(str) + '_' + e.host_state)
    if how == 'county':                               # every utility with at least a given share of the customers in the plant's county
        m = e.drop(columns='state').merge(T[T.cshare >= share][['us', 'utility_id_eia', 'fips', 'year']], on=['fips', 'year'])
        return m.rename(columns={'utility_id_eia': 'utility_id_eia_host'})
    if how == 'grid':                                 # the utility whose lines the plant connects to (reported from 2007)
        g = PY.dropna(subset=['grid_owner_id']).sort_values('year').drop_duplicates('plant_id', keep='last').set_index('plant_id').grid_owner_id
        e = e.assign(utility_id_eia_host=e.plant_id.map(g)).dropna(subset=['utility_id_eia_host'])
        return e.merge(U[['us', 'utility_id_eia', 'state']].drop_duplicates(), left_on=['utility_id_eia_host', 'state'], right_on=['utility_id_eia', 'state'])


def run(label, event, y='lp', mw=100, groups=None, own=None, kind=None, how='tract', share=0.10, rel_size=None, cs=True, w=None, per_kw=False,
        corrective=True, ref=-1, lead=0, trend=False, division=False, single=False, new=False):
    """Estimate one specification with the stacked design, and with the group-time design if requested.
    Return None if fewer than 10 utilities have a first event in the study period."""
    e = E[(E.event == event) & (E.mw >= mw)]
    if groups: e = e[e.group.isin(groups)]
    m = hosts(e, how, share)
    hostid = m.utility_id_eia_host
    if own is True: m = m[m.operator == hostid]
    if own is False: m = m[m.operator != hostid]
    if rel_size is not None:                          # limits for the event size, in kW per customer of the utility
        k = 1000 * m.mw / m.us.map(cust); m = m[(k >= rel_size[0]) & (k < rel_size[1])]
    Uk = U if kind is None else U[U.kind == kind]
    m = m[m.us.isin(set(Uk.us))]
    first = m.groupby('us').year.min()
    if first.between(G0, G1).sum() < 10: return None
    # Every event of this kind, whoever runs the plant and whatever its fuel.
    anyev = hosts(E[(E.event == event) & (E.mw >= min(mw, 100))], how, share)
    anyev = anyev[anyev.us.isin(set(Uk.us))]; first_any = anyev.groupby('us').year.min()
    if single:                                        # keep only hosts with no other event of this kind in the POST years after their first one
        a = anyev[anyev.us.isin(first.index)]; a = a[(a.year > a.us.map(first)) & (a.year <= a.us.map(first) + POST)]
        first = first[~first.index.isin(a.us)]
        if first.between(G0, G1).sum() < 10: return None
    if new:                                           # keep only hosts whose first event was at a new plant
        a = m[m.year == m.us.map(first)].groupby('us').new_site.any(); first = first[a.reindex(first.index)]
        if first.between(G0, G1).sum() < 10: return None
    dose = None
    if per_kw:                                        # dose: log of 1 + kW of the first event per residential customer of the host
        dose = np.log1p(1000 * m[m.year == m.us.map(first)].groupby('us').mw.sum() / cust.reindex(first.index))
    ev, po, nt, nc, _ = did.stacked(Uk, first, anyev[['us', 'year']], y, pre=PRE, post=POST, g_from=G0, g_to=G1, w=w, dose=dose, corrective=corrective, ref=ref,
                                    lead=lead, trend=trend)
    ev = ev.assign(design='stacked'); pooled = [dict(design='stacked', coef=po.loc['post', 'coef'], se=po.loc['post', 'se'], p=po.loc['post', 'p'], treated=nt, controls=nc)]
    if cs:
        c, n1, n0 = did.cs(Uk[['us', 'year', y]], first, y, first_any=first_any, pre=PRE, post=POST, g_from=G0, g_to=G1)
        pooled.append(dict(design='group-time', coef=c.coef.iloc[-1], se=c.se.iloc[-1], p=np.nan, treated=n1, controls=n0))
        ev = pd.concat([ev, c.iloc[:-1].assign(design='group-time')])
    if division:                                      # group-time design with controls from the same census division
        c, n1, n0 = did.cs(Uk[['us', 'year', y]], first, y, first_any=first_any, pre=PRE, post=POST, g_from=G0, g_to=G1, region=DIV)
        pooled.append(dict(design='group-time, controls of the same census division', coef=c.coef.iloc[-1], se=c.se.iloc[-1], p=np.nan, treated=n1, controls=n0))
    tag = dict(label=label, event=event, outcome=y)
    return ev.assign(**tag), pd.DataFrame(pooled).assign(**tag)


OUTC = {'lp': 'log residential price', 'lb': 'log residential bill', 'lu': 'log residential use', 'lc': 'log commercial price',
        'li': 'log industrial price'}
SPECS = []
for event in ['opening', 'retirement']:
    SPECS += [dict(label='all plants', event=event, division=True),
              dict(label='plant operated by the host utility', event=event, own=True, division=True),
              dict(label='plant operated by another company', event=event, own=False, division=True),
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
    for lab, own in [('all plants', None), ('plant operated by the host utility', True), ('plant operated by another company', False)]:
        SPECS += [dict(label=lab + '; controls not reweighted', event=event, own=own, corrective=False, cs=False),
                  dict(label=lab + '; measured against years -4 and -3', event=event, own=own, ref=-3, lead=2, cs=False),
                  dict(label=lab + '; linear trend of the hosts', event=event, own=own, trend=True, cs=False)]
SPECS += [dict(label='all plants, weighted by customers', event='opening', w='cust_2010', cs=False),
          dict(label='plant operated by the host utility, weighted by customers', event='opening', own=True, w='cust_2010', cs=False),
          dict(label='all plants, weighted by customers', event='retirement', w='cust_2010', cs=False),
          dict(label='wind and solar', event='opening', groups=['wind', 'solar']),
          dict(label='all plants, hosts with no other opening within 6 years', event='opening', single=True, cs=False),
          dict(label='plant operated by the host utility, hosts with no other opening within 6 years', event='opening', own=True, single=True, cs=False),
          dict(label='all plants, hosts with no other retirement within 6 years', event='retirement', single=True, cs=False),
          dict(label='plant operated by the host utility', event='opening', own=True, y='lb', cs=False),
          dict(label='plant operated by the host utility', event='opening', own=True, y='lc', cs=False),
          dict(label='plant operated by the host utility', event='opening', own=True, y='li', cs=False),
          dict(label='plant operated by the host utility, fossil', event='opening', own=True, groups=['fossil'], cs=False),
          dict(label='plant operated by the host utility, wind and solar', event='opening', own=True, groups=['wind', 'solar'], cs=False),
          dict(label='all plants, per log of 1 + kW per customer', event='opening', per_kw=True, cs=False),
          dict(label='plant operated by the host utility, per log of 1 + kW per customer', event='opening', own=True, per_kw=True, cs=False),
          dict(label='host owns the lines the plant connects to, per log of 1 + kW per customer', event='opening', how='grid', per_kw=True, cs=False),
          dict(label='all plants, per log of 1 + kW per customer', event='retirement', per_kw=True, cs=False),
          dict(label='all plants, hosts whose first opening was at a new plant', event='opening', new=True, cs=False),
          dict(label='plant operated by the host utility, hosts whose first opening was at a new plant', event='opening', own=True, new=True, cs=False)]

# Utilities in the panel, and the overlap between the groups of events.
allc = pd.read_csv(os.path.join(PROC, 'utility_year.csv')).query('year == @YEAR').res_customers.sum()
rows = [{'event': '', 'what': 'utility-states reporting every year 2001-2024', 'value': U.us.nunique()},
        {'event': '', 'what': 'their share of residential customers in 2022', 'value': U[U.year == YEAR].res_customers.sum() / allc}]
for event in ['opening', 'retirement']:
    f = {}
    for lab, own in [('any plant', None), ('plant operated by the host utility', True), ('plant operated by another company', False)]:
        m = hosts(E[(E.event == event) & (E.mw >= 100)]); m = m[m.us.isin(set(U.us))]
        if own is not None: m = m[(m.operator == m.utility_id_eia_host) == own]
        g = m.groupby('us').year.min(); g = g[g.between(G0, G1)]; f[lab] = g
        again = m.merge(g.rename('g'), left_on='us', right_index=True); again = again[(again.year > again.g) & (again.year <= again.g + POST)]
        rows += [{'event': event, 'what': f'hosts with a first event in {G0}-{G1}: ' + lab, 'value': len(g)},
                 {'event': event, 'what': f'of those, hosts with another event of this group within {POST} years: ' + lab, 'value': again.us.nunique()}]
        if event == 'opening':
            new = m[m.year == m.us.map(g)].groupby('us').new_site.any()
            rows.append({'event': event, 'what': 'of those, hosts whose first event was at a new plant: ' + lab, 'value': int(new.sum())})
    both = f['plant operated by the host utility'].index.intersection(f['plant operated by another company'].index)
    either = f['plant operated by the host utility'].index.union(f['plant operated by another company'].index)
    rows += [{'event': event, 'what': 'hosts in both groups (a plant of their own and a plant of another company)', 'value': len(both)},
             {'event': event, 'what': f'hosts in either group whose first event with any plant came before {G0}', 'value': len(either.difference(f['any plant'].index))}]
    # For openings, also count the events that the panel leaves out, the hosts with earlier openings, and the
    # hosts without a control utility in their state.
    if event == 'opening':
        h = hosts(E[(E.event == event) & (E.mw >= 100)]); early = hosts(EA[(EA.event == event) & (EA.mw >= 100) & (EA.year < 2002)])
        rows += [{'event': event, 'what': 'events of 100 MW or more in 2002-2024 with a host utility', 'value': len(h)},
                 {'event': event, 'what': 'of those, host outside the panel (short-form utility, Texas retail provider or a year not reported)',
                  'value': int((~h.us.isin(set(U.us))).sum())},
                 {'event': event, 'what': f'hosts with a first event in {G0}-{G1} that also hosted an event of 100 MW or more in 1990-2001: any plant',
                  'value': int(f['any plant'].index.isin(set(early.us)).sum())}]
        for lab, Uk in [('all hosts', U), ('investor-owned hosts', U[U.kind == 'iou'])]:
            m = h[h.us.isin(set(Uk.us))]; g = m.groupby('us').year.min(); g = g[g.between(G0, G1)]
            st = Uk.drop_duplicates('us').set_index('us').state
            none = sum(int(((st == st[k]) & ~st.index.isin(set(m.us[m.year <= y + POST]))).sum() == 0) for k, y in g.items())
            rows += [{'event': event, 'what': f'hosts with a first event in {G0}-{G1}: ' + lab, 'value': len(g)},
                     {'event': event, 'what': f'of those, hosts with no control utility in their state: ' + lab, 'value': none}]
pd.DataFrame(rows).to_csv(os.path.join(OUT, 'event_study_sample.csv'), index=False)

paths, pooled = [], []
for s in SPECS:
    out = run(**s)
    if out is None:                                   # too few events for an estimate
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
# Adjust the p-values of the subgroups of the price estimate, which are tested together, with the Holm and the
# Benjamini-Hochberg methods. Openings and retirements are two separate families.
FAMILY = [s['label'] for s in SPECS[1:13]] + ['wind and solar']
fam = (Q.design == 'stacked') & (Q.outcome == OUTC['lp']) & Q.label.isin(FAMILY)
for ev, d in Q[fam].groupby('event'):
    p = d.p.to_numpy(); o = np.argsort(p); m = len(p)
    holm = np.minimum(1, np.maximum.accumulate((m - np.arange(m)) * p[o]))
    bh = np.minimum(1, np.minimum.accumulate(((m / np.arange(1, m + 1)) * p[o])[::-1])[::-1])
    Q.loc[d.index[o], 'p_holm'] = holm; Q.loc[d.index[o], 'p_bh'] = bh; Q.loc[d.index, 'family_size'] = m
    print(ev, '| subgroups tested together', m, '| smallest p', round(p.min(), 3), '-> Holm', round(holm.min(), 3), ', Benjamini-Hochberg', round(bh.min(), 3))
P[['event', 'label', 'outcome', 'design', 'rel', 'coef', 'se']].to_csv(os.path.join(OUT, 'event_study_paths.csv'), index=False)
Q[['event', 'label', 'outcome', 'design', 'coef', 'se', 'mde_80', 'p', 'p_holm', 'p_bh', 'family_size', 'treated', 'controls']].to_csv(os.path.join(OUT, 'event_study_pooled.csv'), index=False)
