#!/usr/bin/env python3
"""
Where plants opened and closed, and who lived near them, 1985-2024

Each plant site whose operating capacity reached 25 MW is placed with the tracts whose centre of population lies within
5 km of it. Each opening or closure is measured with the census nearest to its year: 1990 (events of 1985-1994),
2000 (1995-2004), the ACS 2006-2010 (2005-2014) and the ACS 2019-2023 (2015-2024). In each census year the poverty rate,
the log median household income and the share of people of colour of the tracts near a group of sites are compared with
the other tracts of the same state (state effects, weights = people, standard errors clustered by state), as in
poverty_near_plants.csv.

Groups of sites: the fleet operating in the census year; sites first opened in the window around it, all and by kind;
sites whose last unit retired in that window; and the places of the sites that operated in 1990, followed through the
later censuses. Sites placed only at a county centre (mostly units retired before 2005) are left out.

Whether anyone lives within 5 km of a site is also counted from block-group centres of population, which split each tract
into about three parts: those of 2000 for the 1990 and 2000 censuses (no 1990 file is published), of 2010 and of 2020;
for 2020 also from census blocks (12c_blocks.py).

Output: results/placement_gaps.csv    gaps in poverty, income and people of colour, by census year, group and kind
        results/placement_sites.csv   sites, capacity and people within 5 km, by census year, group and kind
"""
import numpy as np, pandas as pd
from common import *

R_KM = 5.0
CENSUS = {1990: '1990 census', 2000: '2000 census', 2010: 'ACS 2006-2010', 2020: 'ACS 2019-2023'}
KINDS = {'fossil': 'fossil', 'wind': 'wind', 'solar': 'solar', 'nuclear': 'other', 'hydro': 'other', 'storage': 'other', 'other': 'other'}

# ---- plant sites ----
G = pd.read_csv(os.path.join(PROC, 'generators.csv'), low_memory=False)
G = G[G.status_class.isin(['operable', 'retired']) & G.lat.notna() & G.open_year.notna() & (G.cap_mw > 0)].copy()
G['retire_year'] = G.retire_year.where(G.status_class == 'retired')
G['group'] = G.fuel.map(GROUP)
YRS = np.arange(1950, 2026)
on = (G.open_year.to_numpy()[:, None] <= YRS) & (G.retire_year.fillna(9999).to_numpy()[:, None] > YRS)
CAP = pd.DataFrame(G.cap_mw.to_numpy()[:, None] * on, index=G.plant_id, columns=YRS).groupby(level=0).sum()   # site x year, MW operating at year end

S = G.groupby('plant_id').agg(lat=('lat', 'first'), lon=('lon', 'first'), state=('state', 'first'), first_open=('open_year', 'min'),
                              coord=('coord_source', lambda s: s.mode().iloc[0]), all_retired=('status_class', lambda s: (s == 'retired').all()),
                              last_retire=('retire_year', 'max'))
S['max_mw'] = CAP.max(axis=1)
first = G[G.open_year == G.plant_id.map(S.first_open)]
S['open_mw'] = first.groupby('plant_id').cap_mw.sum()
S['kind'] = first.groupby(['plant_id', 'group']).cap_mw.sum().reset_index().sort_values(['plant_id', 'cap_mw'], ascending=[True, False]) \
    .drop_duplicates('plant_id').set_index('plant_id').group.map(KINDS)
S['closed'] = S.last_retire.where(S.all_retired)
S = S[S.max_mw >= 25]
n_all = len(S)
S = S[~S.coord.str.startswith('county')]                     # no site location
print(f'sites of 25 MW or more: {n_all}; with a site location: {len(S)}')


# ---- tracts of each census ----
def tracts(y):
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
        mw = {'opened': s.open_mw, 'closed': s.max_mw, 'fleet operating': CAP.reindex(s.index)[min(y, 2025)],
              'places of the 1990 fleet': CAP.reindex(s.index)[1990]}[g]   # capacity at opening, at its peak, in the census year, in 1990
        sites.append({'census_year': y, 'source': src, 'window': f'{win[0]}-{win[1]}' if g in ('opened', 'closed') else str(y), 'group': g, 'kind': k,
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
G_.to_csv(os.path.join(OUT, 'placement_gaps.csv'), index=False)
P_.to_csv(os.path.join(OUT, 'placement_sites.csv'), index=False)
pd.set_option('display.width', 220)
print(P_[['census_year', 'group', 'kind', 'sites', 'gw', 'share_with_people', 'share_with_people_bg', 'people_within_5km_m', 'people_within_5km_bg_m']].round(3).to_string(index=False))
print(G_[G_.outcome.str.startswith('poverty')][['census_year', 'group', 'kind', 'coef', 'se', 'tracts_near']].round(2).to_string(index=False))
