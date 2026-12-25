#!/usr/bin/env python3
"""
Count the residents near the sites opened in each period, and measure poverty near the sites opened in 2015-2024.

Sites are defined as in 12b_siting.py: their operating capacity reached 25 MW and their location is known. A block is near a
site if it is within 5 km. Residents are counted from the 2020 census blocks (blocks2020 in common.py) for every period.
Each block has the poverty rate of its tract (ACS 2019-2023) and is weighted by its residents. Blocks are in one of
four categories: no site within 5 km, only a site that operated in 2014 (older site), only a site opened in 2015-2024
(new site), or both. The reference is first the blocks without a site, and then the blocks near only older sites.
The regressions have state effects and are clustered by state. They are repeated with tract centres, as in 12b_siting.py.
Each wind farm is one point (the coordinates of the plant), not one point per turbine.

Output:
    results/new_sites_residents.csv   number of sites, GW, and residents within 5 km per site and per GW, by period and kind of plant
    results/new_sites_poverty.csv     poverty, income and people of colour near new sites, from blocks and tract centres, with several reference groups
    results/new_sites_capacity.csv    capacity added in 2015-2024, for all units and for the first openings of sites
    results/new_sites_storage.csv     residents within 5 km of the sites of each period, with storage counted separately
"""
import numpy as np, pandas as pd, geopandas as gpd
from common import *

R_KM = 5.0
WINDOWS = [(1985, 1994), (1995, 2004), (2005, 2014), (2015, 2024)]
KINDS = {'fossil': 'fossil', 'wind': 'wind', 'solar': 'solar', 'nuclear': 'other', 'hydro': 'other', 'storage': 'other', 'other': 'other'}

# Plant sites, defined as in 12b_siting.py.
G = pd.read_csv(os.path.join(PROC, 'generators.csv'), low_memory=False)
G = G[G.status_class.isin(['operable', 'retired']) & G.lat.notna() & G.open_year.notna() & (G.cap_mw > 0)].copy()
G['retire_year'] = G.retire_year.where(G.status_class == 'retired')
G['group'] = G.fuel.map(GROUP)
YRS = np.arange(1950, 2026)
on = (G.open_year.to_numpy()[:, None] <= YRS) & (G.retire_year.fillna(9999).to_numpy()[:, None] > YRS)
CAP = pd.DataFrame(G.cap_mw.to_numpy()[:, None] * on, index=G.plant_id, columns=YRS).groupby(level=0).sum()
S = G.groupby('plant_id').agg(lat=('lat', 'first'), lon=('lon', 'first'), first_open=('open_year', 'min'),
                              coord=('coord_source', lambda s: s.mode().iloc[0]))
S['max_mw'] = CAP.max(axis=1)
first = G[G.open_year == G.plant_id.map(S.first_open)]
S['open_mw'] = first.groupby('plant_id').cap_mw.sum()
S['tech'] = first.groupby(['plant_id', 'group']).cap_mw.sum().reset_index().sort_values(['plant_id', 'cap_mw'], ascending=[True, False]) \
    .drop_duplicates('plant_id').set_index('plant_id').group                   # technology with the most capacity at the first opening
S['kind'] = S.tech.map(KINDS)
S['on_2014'] = CAP.reindex(S.index)[2014] > 0
S25 = S[S.max_mw >= 25]; S = S25[~S25.coord.str.startswith('county')]

# Capacity added in 2015-2024, as counted in the county series (12d_host_counties.py) and in the site series.
a, b = WINDOWS[-1]; add = G[G.open_year.between(a, b)]; site_first = G.plant_id.map(S25.first_open)
# The county series keeps only the units within 20 km of a 2020 county, which excludes offshore wind
# (12d_host_counties.py).
C = boundaries('county', conus=False); C = C[C.state_fips.isin(STATE_FIPS)][['GEOID', 'geometry']]
P = G[G.plant_id.isin(add.plant_id)].groupby('plant_id')[['lat', 'lon']].first()
P = gpd.GeoDataFrame(P, geometry=gpd.points_from_xy(P.lon, P.lat), crs=4326).to_crs(5070)
J = gpd.sjoin_nearest(P, C, how='left', max_distance=20000)
onshore = add.plant_id.map(J[~J.index.duplicated()].GEOID.notna())
pd.DataFrame([{'capacity': k, 'gw': v / 1e3} for k, v in [
    ('all units opened', add.cap_mw.sum()),
    ('units within 20 km of a 2020 county (county series)', add.cap_mw[onshore].sum()),
    ('units more than 20 km from a county (offshore)', add.cap_mw[~onshore].sum()),
    ('units at sites first opened in the window', add.cap_mw[site_first.reindex(add.index).between(a, b)].sum()),
    ('units at sites that opened earlier', add.cap_mw[site_first.reindex(add.index) < a].sum()),
    ('units at sites that never reached 25 MW', add.cap_mw[~add.plant_id.isin(S25.index)].sum()),
    ('first openings of sites of 25 MW or more (site series)', S25.open_mw[S25.first_open.between(a, b)].sum()),
    ('the same, site location known', S.open_mw[S.first_open.between(a, b)].sum())]]).to_csv(os.path.join(OUT, 'new_sites_capacity.csv'), index=False)

# Residents within 5 km, from the 2020 blocks.
BK = blocks2020(); ktr = tree(BK.lat, BK.lon); bpop = BK['pop'].to_numpy()


def near_blocks(s):
    """Return the blocks within R_KM of any site of s, and the number of residents within R_KM of each site."""
    ind = ktr.query_radius(np.radians(np.c_[s.lat, s.lon]), r=R_KM / R_EARTH)
    m = np.zeros(len(BK), bool)
    for i in ind: m[i] = True
    return m, np.array([bpop[i].sum() for i in ind])


rows = []
groups = {('operating in 2014', 'all'): S[S.on_2014]}
for a, b in WINDOWS:
    o = S[S.first_open.between(a, b)]; groups[(f'opened {a}-{b}', 'all')] = o
    for k in ['fossil', 'wind', 'solar', 'other']: groups[(f'opened {a}-{b}', k)] = o[o.kind == k]
MASK = {}
for (g, k), s in groups.items():
    if len(s) == 0: continue
    m, per = near_blocks(s); MASK[(g, k)] = m
    gw = (CAP.reindex(s.index)[2014] if g == 'operating in 2014' else s.open_mw).sum() / 1e3
    rows.append({'group': g, 'kind': k, 'sites': len(s), 'gw': gw, 'sites_with_residents': int((per > 0).sum()), 'share_with_residents': (per > 0).mean(),
                 'residents_within_5km_m': bpop[m].sum() / 1e6, 'residents_per_site_median': np.median(per), 'residents_per_site_mean': per.mean(),
                 'residents_per_gw': bpop[m].sum() / gw, 'residents_per_gw_sites_summed': per.sum() / gw})
new, old = MASK[('opened 2015-2024', 'all')], MASK[('operating in 2014', 'all')]
rows.append({'group': 'opened 2015-2024, also within 5 km of a site operating in 2014', 'kind': 'all', 'residents_within_5km_m': bpop[new & old].sum() / 1e6,
             'share_of_residents_near_new': bpop[new & old].sum() / bpop[new].sum()})
N = pd.DataFrame(rows); N.to_csv(os.path.join(OUT, 'new_sites_residents.csv'), index=False)

# Storage counted separately. It is the largest part of "other" among the sites of 2015-2024.
St = []
for a, b in WINDOWS:
    o = S[S.first_open.between(a, b)]
    for lab, s in [('storage', o[o.tech == 'storage']), ('other technologies without storage', o[(o.kind == 'other') & (o.tech != 'storage')]),
                   ('all technologies without storage', o[o.tech != 'storage']), ('all technologies', o)]:
        if len(s) == 0: continue
        m, per = near_blocks(s); gw = s.open_mw.sum() / 1e3
        St.append({'group': f'opened {a}-{b}', 'sites_counted': lab, 'sites': len(s), 'gw': gw, 'residents_within_5km_m': bpop[m].sum() / 1e6,
                   'residents_per_site_median': np.median(per), 'residents_per_gw': bpop[m].sum() / gw})
St = pd.DataFrame(St); St.to_csv(os.path.join(OUT, 'new_sites_storage.csv'), index=False)

# Poverty near new sites.
t = pd.read_parquet(os.path.join(PROC, 'tracts.parquet'), columns=['geoid', 'geoid_2020', 'state_fips', 'lat', 'lon', 'pop', 'poverty_rate', 'med_hh_income', 'nh_white_share'])
t = t[(t['pop'] > 0) & t.lat.notna()].copy()
t['li'] = np.log(t.med_hh_income.where(t.med_hh_income > 0)); t['nonwhite_share'] = 1 - t.nh_white_share; t['state'] = t.state_fips
t['g20'] = t.geoid_2020.fillna(t.geoid)
OUTCOMES = [('poverty_rate', 'poverty rate, points', 100), ('li', 'median household income, log x 100', 100), ('nonwhite_share', 'people of colour, points', 100)]
P = []


def gap(d, x, ref, unit, w, outcome, sample, kind='all'):
    """Regress each outcome on the location terms x with state effects, and store the coefficients."""
    for c, lab, sc in OUTCOMES:
        if outcome and c != outcome: continue
        r = fe_ols(d, c, x, fe=['state'], w=w, cluster='state')
        for term in x:
            P.append({'unit': unit, 'reference': ref, 'sample': sample, 'kind': kind, 'term': term, 'outcome': lab, 'coef': sc * r.loc[term, 'coef'],
                      'se': sc * r.loc[term, 'se'], 'p': r.loc[term, 'p'], 'n': r.attrs['n'], 'residents_in_term': (d[w] * d[term]).sum()})


# Blocks: add up the residents of each tract by category, and give each block the rates of its tract.
cat = np.select([new & old, new, old], ['both', 'new only', 'older only'], 'none')
B = pd.DataFrame({'g20': BK.tract_geoid.to_numpy(), 'cat': cat, 'pop_b': bpop}).groupby(['g20', 'cat']).pop_b.sum().reset_index()
B = B.merge(t.drop(columns='pop'), on='g20')
for c in ['both', 'new only', 'older only']: B[c] = (B.cat == c).astype(float)
B['near new'] = B['both'] + B['new only']
gap(B, ['new only', 'older only', 'both'], 'no site within 5 km', 'blocks', 'pop_b', None, 'all blocks')
# The same regression, with the blocks near only older sites as the reference.
B['no site'] = (B.cat == 'none').astype(float)
gap(B, ['new only', 'no site', 'both'], 'only a site operating in 2014', 'blocks', 'pop_b', None, 'all blocks')
gap(B, ['near new'], 'all other blocks of the state', 'blocks', 'pop_b', None, 'all blocks')
gap(B[B.cat.isin(['new only', 'both', 'none'])], ['near new'], 'no site within 5 km', 'blocks', 'pop_b', None, 'blocks near a new site or near no site')
for k in ['fossil', 'wind', 'solar', 'other']:
    mk = MASK.get(('opened 2015-2024', k))
    if mk is None: continue
    bk = pd.DataFrame({'g20': BK.tract_geoid.to_numpy(), 'k': np.select([mk, new | old], ['near', 'other site'], 'none'), 'pop_b': bpop}) \
        .groupby(['g20', 'k']).pop_b.sum().reset_index().merge(t.drop(columns='pop'), on='g20')
    bk = bk[bk.k != 'other site'].assign(near=lambda d: (d.k == 'near').astype(float))
    gap(bk, ['near'], 'no site within 5 km', 'blocks', 'pop_b', 'poverty_rate', 'blocks near a new site of this kind or near no site', k)

# Tract centres, as in 12b_siting.py.
for lab, s in [('new', S[S.first_open.between(2015, 2024)]), ('older', S[S.on_2014])]:
    ind = tree(s.lat, s.lon).query_radius(np.radians(np.c_[t.lat, t.lon]), r=R_KM / R_EARTH)
    t[lab] = np.array([len(i) > 0 for i in ind], float)
t['new only'] = t.new * (1 - t.older); t['older only'] = t.older * (1 - t.new); t['both'] = t.new * t.older
gap(t, ['new'], 'all other tracts of the state', 'tract centres', 'pop', None, 'all tracts')
gap(t[(t.older == 0) | (t.new == 1)], ['new'], 'no site within 5 km', 'tract centres', 'pop', None, 'tracts near a new site or near no site')
gap(t, ['new only', 'older only', 'both'], 'no site within 5 km', 'tract centres', 'pop', None, 'all tracts')
t['no site'] = (1 - t.new) * (1 - t.older)
gap(t, ['new only', 'no site', 'both'], 'only a site operating in 2014', 'tract centres', 'pop', None, 'all tracts')
P = pd.DataFrame(P); P.to_csv(os.path.join(OUT, 'new_sites_poverty.csv'), index=False)

pd.set_option('display.width', 220)
print(pd.read_csv(os.path.join(OUT, 'new_sites_capacity.csv')).round(1).to_string(index=False))
print(N.round(3).to_string(index=False))
print(St.round(3).to_string(index=False))
print(P[P.outcome.str.startswith('poverty')][['unit', 'reference', 'sample', 'kind', 'term', 'coef', 'se', 'n', 'residents_in_term']].round(2).to_string(index=False))
