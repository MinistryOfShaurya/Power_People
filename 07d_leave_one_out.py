#!/usr/bin/env python3
"""
Further estimates of the price near plants: with each state left out, by operator of the nearest plant, and in New York.

The model is the same as in 07_gradients.py (Eq. 1). The log price is regressed on the share of residents in each band
(0-2, 2-5, 5-10 and 10-25 km from a plant of 25 MW or more, with >25 km as the reference), log density and log income,
with state or county effects and household weights. Standard errors are clustered by state.
The owner groups are all utilities, investor-owned utilities, public power and cooperatives.

Output:
    results/loso_price_gradient.csv     estimates for 0-2 and 2-5 km with all states and with each state left out
    results/price_own_plant.csv         estimate for 0-2 km, split by whether the tract's utility operates the nearest plant
    results/gradient_periods_ny.csv     pooled series for 2001-2024 (section 8 of 07_gradients.py) with and without New York
    results/host_utility_prices.csv     EIA-861 price in 2022 of public utilities in host areas (mid-Columbia PUDs and Massena)
    results/new_york_near_plants.csv    New York households within 2 km of a plant by utility, with the 2022 price
"""
import numpy as np, pandas as pd
from scipy import stats
from common import *

t = pd.read_parquet(os.path.join(PROC, 'tracts.parquet'))
t = t[t.res_price.notna() & (t.hh > 0)].copy()
t['state'] = t.state_fips; t['st'] = t.state_fips.map(STATE_FIPS)
t['lp'] = np.log(t.res_price)
t['ld'] = np.log(t.pop_density_km2.clip(lower=0.1)); t['li'] = np.log(t.med_hh_income)

# Share of residents in each band, from blocks. Tracts without a block match use the tract centre (as in
# 07_gradients.py).
BB = pd.read_parquet(os.path.join(PROC, 'tract_block_bands.parquet')).set_index('geoid')
cen = band(t.d25).astype(str)
for k in BAND_LABEL: t['b_' + k] = t.geoid.map(BB[f'd25_{k}']).fillna((cen == k).astype(float))
NEAR = BAND_LABEL[:-1]; CTRL = ['ld', 'li']
XS = ['b_' + k for k in NEAR] + CTRL
GROUPS = {'all': None, 'investor-owned': 'iou', 'public power': 'public', 'cooperative': 'coop'}
FE = {'state': 'state', 'county': 'county_fips'}

# 1. Leave out one state at a time.
rows = []
for g, kind in GROUPS.items():
    d0 = t if kind is None else t[t.kind == kind]
    for fl, fe in FE.items():
        for drop in [None] + sorted(d0.st.dropna().unique()):
            d = d0 if drop is None else d0[d0.st != drop]
            r = fe_ols(d, 'lp', XS, fe=[fe], w='hh', cluster='state')
            near = d0[d0.st == drop] if drop else d0.iloc[:0]
            rows.append({'group': g, 'fixed_effects': fl, 'state_left_out': drop or 'none',
                         'coef_0_2': 100 * r.loc['b_0-2 km', 'coef'], 'se_0_2': 100 * r.loc['b_0-2 km', 'se'], 'p_0_2': r.loc['b_0-2 km', 'p'],
                         'coef_2_5': 100 * r.loc['b_2-5 km', 'coef'], 'se_2_5': 100 * r.loc['b_2-5 km', 'se'],
                         'n': r.attrs['n'], 'clusters': r.attrs['clusters'], 'hh_0_2_left_out': (near.hh * near['b_0-2 km']).sum()})
L = pd.DataFrame(rows); L.to_csv(os.path.join(OUT, 'loso_price_gradient.csv'), index=False)
for (g, fl), d in L.groupby(['group', 'fixed_effects'], sort=False):
    b = d[d.state_left_out == 'none'].iloc[0]; o = d[d.state_left_out != 'none']; ny = d[d.state_left_out == 'NY']
    print(f'{g:15s} {fl:7s} all {b.coef_0_2:6.2f} ({b.se_0_2:.2f}) | NY out {ny.coef_0_2.iloc[0]:6.2f} ({ny.se_0_2.iloc[0]:.2f})'
          f' | others {o[o.state_left_out != "NY"].coef_0_2.min():.2f} to {o[o.state_left_out != "NY"].coef_0_2.max():.2f}')

# 2. Operator of the nearest plant.
# Split each band share in two: the nearest plant is operated by the tract's utility (06_tracts.py) or by
# another operator.
t['own'] = t.near_run_by_own_utility
for k in NEAR:
    t['own_' + k] = t['b_' + k] * (t.own == 1); t['oth_' + k] = t['b_' + k] * (t.own == 0)
XO = ['own_' + k for k in NEAR] + ['oth_' + k for k in NEAR] + CTRL
rows = []
for g, kind in GROUPS.items():
    for fl, fe in FE.items():
        for drop in [None, 'NY']:
            d = (t if kind is None else t[t.kind == kind]).dropna(subset=['own'])
            if drop: d = d[d.st != drop]
            r = fe_ols(d, 'lp', XO, fe=[fe], w='hh', cluster='state', arrays=True)
            # Difference between the two coefficients, and its standard error.
            V = r.attrs['V']; i, j = XO.index('own_0-2 km'), XO.index('oth_0-2 km')
            diff = r.coef.iloc[i] - r.coef.iloc[j]; sd = np.sqrt(V[i, i] + V[j, j] - 2 * V[i, j])
            u = d.loc[r.attrs['rows']]; w2 = u.hh * u['b_0-2 km']
            rows.append({'group': g, 'fixed_effects': fl, 'state_left_out': drop or 'none',
                         'own_0_2': 100 * r.coef.iloc[i], 'own_se': 100 * r.se.iloc[i], 'own_p': r.p.iloc[i],
                         'other_0_2': 100 * r.coef.iloc[j], 'other_se': 100 * r.se.iloc[j], 'other_p': r.p.iloc[j],
                         'diff': 100 * diff, 'diff_se': 100 * sd, 'diff_p': 2 * stats.t.sf(abs(diff / sd), r.attrs['clusters'] - 1),
                         'hh_0_2_own': w2[u.own == 1].sum(), 'hh_0_2_other': w2[u.own == 0].sum(),
                         'utilities_own_0_2': u[(u.own == 1) & (u['b_0-2 km'] > 0)].utility_id_eia.nunique(),
                         'n': r.attrs['n'], 'clusters': r.attrs['clusters']})
O = pd.DataFrame(rows); O.to_csv(os.path.join(OUT, 'price_own_plant.csv'), index=False)
print(O[O.group == 'public power'].round(2).to_string(index=False))

# 3. Pooled series for 2001-2024 with and without New York.
# As in section 8 of 07_gradients.py: the yearly price of each tract comes from its utility shares, distance
# is measured from the tract centre to the plants of that year, and the model has state-by-year effects and
# separate slopes of the controls in each year.
X = pd.read_parquet(os.path.join(PROC, 'tract_utility_shares.parquet'), columns=['geoid', 'utility_id_eia', 'state', 'share'])
UY = pd.read_csv(os.path.join(PROC, 'utility_year.csv'), usecols=['utility_id_eia', 'state', 'year', 'res_price'])
PY = pd.read_parquet(os.path.join(PROC, 'plant_year.parquet'), columns=['plant_id', 'year', 'lat', 'lon', 'cap_mw'])
stack = []
for y in YEARS:
    m = X.merge(UY[UY.year == y], on=['utility_id_eia', 'state']).dropna(subset=['res_price'])
    m['ps'] = m.res_price * m.share; g = m.groupby('geoid')[['ps', 'share']].sum()
    d = t[['geoid', 'state', 'hh', 'lat', 'lon', 'ld', 'li', 'kind']].copy(); d['lpy'] = np.log(d.geoid.map(g.ps / g.share))
    p = PY[(PY.year == y) & (PY.cap_mw >= 25)]
    d['dy'] = nearest_km(tree(p.lat, p.lon), d.lat, d.lon)[0][:, 0]
    stack.append(d[['geoid', 'state', 'hh', 'ld', 'li', 'lpy', 'dy', 'kind']].assign(year=y))
Sk = pd.concat(stack, ignore_index=True); Sk['sy'] = Sk.state + '_' + Sk.year.astype(str)
rows = []
for a, b in [(2001, 2010), (2011, 2020), (2021, 2024), (2001, 2024)]:
    d0 = Sk[Sk.year.between(a, b)].copy(); xs = []
    for y in range(a, b + 1):
        for c in CTRL: d0[f'{c}_{y}'] = d0[c].where(d0.year == y, 0.0); xs.append(f'{c}_{y}')
    bd = band(d0.dy).astype(str)
    for k in NEAR: d0['c_' + k] = (bd == k).astype(float)
    for drop in [None, '36']:
        d1 = d0 if drop is None else d0[d0.state != drop]
        for g in ['all', 'iou', 'public']:
            d = d1 if g == 'all' else d1[d1.kind == g]
            r = fe_ols(d, 'lpy', ['c_' + k for k in NEAR] + xs, fe=['sy'], w='hh', cluster='state')
            rows.append({'period': f'{a}-{b}', 'group': g, 'new_york': 'out' if drop else 'in',
                         'within_state_0_2km': 100 * r.loc['c_0-2 km', 'coef'], 'se_0_2km': 100 * r.loc['c_0-2 km', 'se'], 'n': r.attrs['n']})
P = pd.DataFrame(rows); P.to_csv(os.path.join(OUT, 'gradient_periods_ny.csv'), index=False)
print(P.round(2).to_string(index=False))

# 4. Public utilities in host areas.
# The mid-Columbia PUDs own the dams in their counties. Massena hosts the St. Lawrence-FDR project, which NYPA
# operates.
HOSTS = {3413: 'Chelan County PUD', 5326: 'Douglas County PUD', 14624: 'Grant County PUD', 11811: 'Massena Electric'}
u22 = pd.read_csv(os.path.join(PROC, 'utility_year.csv'))
u22 = u22[(u22.year == 2022) & u22.utility_id_eia.isin(HOSTS)][['utility_id_eia', 'state', 'name', 'kind', 'res_price', 'res_customers', 'own_gen_share']]
u22['short'] = u22.utility_id_eia.map(HOSTS)
w = (t.hh * t['b_0-2 km']).groupby(t.utility_id_eia).sum()
u22['hh_0_2'] = u22.utility_id_eia.map(w).fillna(0)
u22['own_plant_share_0_2'] = u22.utility_id_eia.map(((t.hh * t['b_0-2 km']) * (t.own == 1)).groupby(t.utility_id_eia).sum() / w)
u22.to_csv(os.path.join(OUT, 'host_utility_prices.csv'), index=False)
print(u22.round(2).to_string(index=False))

# 5. New York households within 2 km of a plant, by utility.
ny = t[t.st == 'NY'].assign(w=lambda d: d.hh * d['b_0-2 km'], wp=lambda d: d.hh * d.res_price)
g = ny.groupby('utility_id_eia')
N = pd.DataFrame({'hh_0_2': g.w.sum(), 'res_price': g.wp.sum() / g.hh.sum()}).sort_values('hh_0_2', ascending=False, kind='stable')
u22 = pd.read_csv(os.path.join(PROC, 'utility_year.csv')); u22 = u22[(u22.year == 2022) & (u22.state == 'NY')].drop_duplicates('utility_id_eia').set_index('utility_id_eia')
N['name'] = N.index.map(u22.name); N['kind'] = N.index.map(u22.kind); N['share_of_new_york_0_2'] = N.hh_0_2 / N.hh_0_2.sum()
N['share_of_us_0_2'] = N.hh_0_2 / (t.hh * t['b_0-2 km']).sum()
N = N.reset_index(); N['utility_id_eia'] = N.utility_id_eia.astype(int); N.to_csv(os.path.join(OUT, 'new_york_near_plants.csv'), index=False)
print(N.head(6).round(3).to_string(index=False))
