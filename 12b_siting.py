#!/usr/bin/env python3
"""
Find where plants opened and closed in 1985-2024, and who lived near them.

A site is a plant whose operating capacity reached 25 MW at some time. A tract is near a site if its centre of population is
within 5 km. Each period is matched with one census: 1990 (1985-1994), 2000 (1995-2004), ACS 2006-2010 (2005-2014) and
ACS 2019-2023 (2015-2024).
The poverty rate, log median income and share of people of colour near a group of sites are compared with the other
tracts of the state. The regressions have state effects, are weighted by people and are clustered by state, as in
poverty_near_plants.csv.
The groups are the sites operating in the census year, the sites opened in the period (in total and by kind), the sites
closed in the period, and the places where plants operated in 1990.
Sites that are located only by the centre of their county are left out. Most of these are units that retired before 2005.
The script also counts residents within 5 km from block-group centres (2000 data for 1990 and 2000, then 2010 and 2020)
and from 2020 blocks (blocks2020 in common.py).

Output:
    results/siting_gaps.csv    differences in poverty, income and people of colour, by census year, group and kind of plant
    results/siting_sites.csv   number of sites, capacity and people within 5 km, by census year, group and kind of plant
"""
import numpy as np, pandas as pd
from common import *

R_KM = 5.0
CENSUS = {1990: '1990 census', 2000: '2000 census', 2010: 'ACS 2006-2010', 2020: 'ACS 2019-2023'}
KINDS = {'fossil': 'fossil', 'wind': 'wind', 'solar': 'solar', 'nuclear': 'other', 'hydro': 'other', 'storage': 'other', 'other': 'other'}

# Plant sites.
G = pd.read_csv(os.path.join(PROC, 'generators.csv'), low_memory=False)
G = G[G.status_class.isin(['operable', 'retired']) & G.lat.notna() & G.open_year.notna() & (G.cap_mw > 0)].copy()
G['retire_year'] = G.retire_year.where(G.status_class == 'retired')
G['group'] = G.fuel.map(GROUP)
YRS = np.arange(1950, 2026)
on = (G.open_year.to_numpy()[:, None] <= YRS) & (G.retire_year.fillna(9999).to_numpy()[:, None] > YRS)
# Capacity operating at the end of each year (MW), with one row per site and one column per year.
CAP = pd.DataFrame(G.cap_mw.to_numpy()[:, None] * on, index=G.plant_id, columns=YRS).groupby(level=0).sum()

S = G.groupby('plant_id').agg(lat=('lat', 'first'), lon=('lon', 'first'), state=('state', 'first'), first_open=('open_year', 'min'),
                              coord=('coord_source', lambda s: s.mode().iloc[0]), all_retired=('status_class', lambda s: (s == 'retired').all()),
                              last_retire=('retire_year', 'max'))
S['max_mw'] = CAP.max(axis=1)
# First year with 25 MW or more, a second way to date the opening of a site.
S['first_25mw'] = (CAP >= 25).idxmax(axis=1).where(S.max_mw >= 25)
first = G[G.open_year == G.plant_id.map(S.first_open)]
S['open_mw'] = first.groupby('plant_id').cap_mw.sum()
S['kind'] = first.groupby(['plant_id', 'group']).cap_mw.sum().reset_index().sort_values(['plant_id', 'cap_mw'], ascending=[True, False]) \
    .drop_duplicates('plant_id').set_index('plant_id').group.map(KINDS)
S['closed'] = S.last_retire.where(S.all_retired)
S = S[S.max_mw >= 25]
n_all = len(S)
# Leave out the sites that are located only by the centre of their county.
S = S[~S.coord.str.startswith('county')]
print(f'sites of 25 MW or more: {n_all}; with a site location: {len(S)}')


# Tracts of each census.
def tracts(y):
    """Return the tracts of census year y that have residents and a location."""
    if y == 2020:
        t = pd.read_parquet(os.path.join(PROC, 'tracts.parquet'), columns=['geoid', 'state_fips', 'lat', 'lon', 'pop', 'poverty_rate', 'med_hh_income', 'nh_white_share'])
        t['nonwhite_share'] = 1 - t.nh_white_share
    else:
        t = H[H.year == y].copy()
    t = t[(t['pop'] > 0) & t.lat.notna()].copy()
    t['li'] = np.log(t.med_hh_income.where(t.med_hh_income > 0))
    t['state'] = t.state_fips.astype(str).str.zfill(2)
    return t.reset_index(drop=True)


H = pd.read_parquet(os.path.join(PROC, 'tracts_hist.parquet'))
BG_YEAR = {1990: 2000, 2000: 2000, 2010: 2010, 2020: 2020}
BG = {y: blockgroups(y) for y in sorted(set(BG_YEAR.values()))}
BK = blocks2020(); ktr = tree(BK.lat, BK.lon)
OUTCOMES = [('poverty_rate', 'poverty rate, points', 100), ('li', 'median household income, log x 100', 100),
            ('nonwhite_share', 'people of colour, points', 100)]

gaps, sites = [], []
for y, src in CENSUS.items():
    t = tracts(y); tr = tree(t.lat, t.lon)
    bg = BG[BG_YEAR[y]]; btr = tree(bg.lat, bg.lon)
    win = (y - 5, y + 4)
    operating = CAP.reindex(S.index)[min(y, 2025)] > 0
    groups = {('fleet operating', 'all'): S[operating],
              ('places of the 1990 fleet', 'all'): S[CAP.reindex(S.index)[1990] > 0],
              ('closed', 'all'): S[S.closed.between(*win)]}
    opened = S[S.first_open.between(*win)]
    groups[('opened', 'all')] = opened
    groups[('opened, dated by the first year at 25 MW', 'all')] = S[S.first_25mw.between(*win)]
    for k in ['fossil', 'wind', 'solar', 'other']: groups[('opened', k)] = opened[opened.kind == k]
    for (g, k), s in groups.items():
        if len(s) == 0: continue
        ind = tr.query_radius(np.radians(np.c_[s.lat, s.lon]), r=R_KM / R_EARTH)
        people = np.array([t['pop'].to_numpy()[i].sum() for i in ind])
        ib = btr.query_radius(np.radians(np.c_[s.lat, s.lon]), r=R_KM / R_EARTH)
        people_bg = np.array([bg['pop'].to_numpy()[i].sum() for i in ib])
        near_bg = np.zeros(len(bg), bool)
        for i in ib: near_bg[i] = True
        people_bk = radius_sum(ktr, BK['pop'], s.lat, s.lon, R_KM) if y == 2020 else np.full(len(s), np.nan)
        near = np.zeros(len(t), bool)
        for i in ind: near[i] = True
        mw = {'opened': s.open_mw, 'opened, dated by the first year at 25 MW': s.open_mw, 'closed': s.max_mw, 'fleet operating': CAP.reindex(s.index)[min(y, 2025)],
              # Capacity at opening, highest capacity, capacity in the census year, or capacity in 1990,
              # depending on the group.
              'places of the 1990 fleet': CAP.reindex(s.index)[1990]}[g]
        sites.append({'census_year': y, 'source': src, 'window': f'{win[0]}-{win[1]}' if g.startswith('opened') or g == 'closed' else str(y), 'group': g, 'kind': k,
                      'sites': len(s), 'gw': mw.sum() / 1e3, 'sites_with_people': int((people > 0).sum()), 'share_with_people': (people > 0).mean(),
                      'people_within_5km_m': t['pop'][near].sum() / 1e6, 'people_share': t['pop'][near].sum() / t['pop'].sum(),
                      'people_per_site_median': np.median(people), 'people_per_gw': people.sum() / (mw.sum() / 1e3),
                      'blockgroup_year': BG_YEAR[y], 'sites_with_people_bg': int((people_bg > 0).sum()), 'share_with_people_bg': (people_bg > 0).mean(),
                      'people_within_5km_bg_m': bg['pop'][near_bg].sum() / 1e6, 'people_share_bg': bg['pop'][near_bg].sum() / bg['pop'].sum(),
                      'share_with_people_block': (people_bk > 0).mean() if y == 2020 else np.nan})
        d = t.assign(near=near.astype(float))
        if near.sum() < 5: continue
        for c, lab, sc in OUTCOMES:
            r = fe_ols(d, c, ['near'], fe=['state'], w='pop', cluster='state')
            gaps.append({'census_year': y, 'source': src, 'group': g, 'kind': k, 'outcome': lab, 'coef': sc * r.loc['near', 'coef'], 'se': sc * r.loc['near', 'se'],
                         'p': r.loc['near', 'p'], 'n': r.attrs['n'], 'tracts_near': int(near.sum()),
                         'mean_near': sc * wmean(d.loc[near, c], d.loc[near, 'pop']), 'mean_state': sc * wmean(d[c], d['pop'])})
    print(y, 'done')

G_ = pd.DataFrame(gaps); P_ = pd.DataFrame(sites)
G_.to_csv(os.path.join(OUT, 'siting_gaps.csv'), index=False)
P_.to_csv(os.path.join(OUT, 'siting_sites.csv'), index=False)
pd.set_option('display.width', 220)
print(P_[['census_year', 'group', 'kind', 'sites', 'gw', 'share_with_people', 'share_with_people_bg', 'people_within_5km_m', 'people_within_5km_bg_m']].round(3).to_string(index=False))
print(G_[G_.outcome.str.startswith('poverty')][['census_year', 'group', 'kind', 'coef', 'se', 'tracts_near']].round(2).to_string(index=False))
