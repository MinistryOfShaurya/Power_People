#!/usr/bin/env python3
"""
Public power near plants: how far the lower price within counties holds

Same model as 07_gradients.py (Eq. 1), public-power tracts, 0-2 km band
    1. each allocation of households to utilities (05_territories.py, 06b_territory_check.py), public-power tracts of the main allocation kept fixed,
       then public-power tracts of each allocation
    2. one county left out, every county with public-power households within 2 km
    3. owner type x distance in one regression (investor-owned = reference)
    4. tracts where the mapped territory and the ZIP list (06b_territory_check.py) both give the main utility
    5. tracts served by one utility (99% of households or more)
p_wild_null: wild cluster bootstrap with the null imposed (inference.py)

Output: results/public_power_checks.csv   0-2 km estimate by check
        results/public_power_loco.csv     0-2 km estimate with each county left out
"""
import numpy as np, pandas as pd
from common import *
import inference

t = pd.read_parquet(os.path.join(PROC, 'tracts.parquet'))
t = t[t.res_price.notna() & (t.hh > 0)].copy()
t['state'] = t.state_fips; t['st'] = t.state_fips.map(STATE_FIPS)
t['lp'] = np.log(t.res_price)
t['ld'] = np.log(t.pop_density_km2.clip(lower=0.1)); t['li'] = np.log(t.med_hh_income)
Zp = pd.read_csv(os.path.join(PROC, 'tract_price_zip.csv'), dtype={'geoid': str}).set_index('geoid')
for c in ['res_price_zip', 'main_listed_main_zip', 'main_listed_any_zip', 'main_kind_zip']: t[c] = t.geoid.map(Zp[c])

# share of residents in each band: blocks, tract centre where no block match (as in 07)
BB = pd.read_parquet(os.path.join(PROC, 'tract_block_bands.parquet')).set_index('geoid')
cen = band(t.d25).astype(str)
for k in BAND_LABEL: t['b_' + k] = t.geoid.map(BB[f'd25_{k}']).fillna((cen == k).astype(float))
NEAR = BAND_LABEL[:-1]; CTRL = ['ld', 'li']
XS = ['b_' + k for k in NEAR] + CTRL
FE = {'county': 'county_fips', 'state': 'state'}
pp = t[t.kind == 'public'].copy()
rows = []


def est(d, check, sample, fe, y='lp', x='b_0-2 km', X=XS):
    r = fe_ols(d, y, X, fe=[FE[fe]], w='hh', cluster='state', arrays=True)
    rows.append({'check': check, 'sample': sample, 'fixed_effects': fe, 'term': x.replace('b_', ''),
                 'coef_0_2': 100 * r.loc[x, 'coef'], 'se_0_2': 100 * r.loc[x, 'se'], 'p_0_2': r.loc[x, 'p'], 'p_wild_null': inference.wild_null(r, x),
                 'n': r.attrs['n'], 'clusters': r.attrs['clusters'], 'hh_0_2': (d.hh * d['b_0-2 km']).sum()})
    return r


# ---- 1. allocations ----
ALLOC = [('res_price', 'main allocation'), ('res_price_list', 'county lists only'), ('res_price_map', 'mapped territories taken as exact'),
         ('res_price_off_map_0.25', 'off-map weight halved'), ('res_price_off_map_2', 'off-map weight quadrupled'),
         ('res_price_ties_reversed', 'tie-break reversed'), ('res_price_zip', 'utilities listed for the ZIP codes of the tract')]
for fe in FE:
    for c, lab in ALLOC:
        est(pp.assign(lpa=np.log(pp[c])), 'allocation', lab, fe, y='lpa')
# public-power tracts of each allocation: largest utility of the tract under that allocation (ZIP list: utility with the largest weight)
S = pd.read_csv(os.path.join(PROC, 'utility_year.csv'), usecols=['utility_id_eia', 'state', 'year', 'kind']).query('year == @YEAR').drop(columns='year')
Aa = pd.read_parquet(os.path.join(PROC, 'tract_utility_shares_alt.parquet')).merge(S, on=['utility_id_eia', 'state'], how='left')
main_kind = Aa.sort_values(['run', 'geoid', 'share', 'utility_id_eia'], ascending=[True, True, False, True], kind='mergesort') \
    .drop_duplicates(['run', 'geoid']).set_index(['run', 'geoid']).kind
RUN = {'res_price_list': 'list', 'res_price_map': 'map', 'res_price_off_map_0.25': 'off_map_0.25', 'res_price_off_map_2': 'off_map_2', 'res_price_ties_reversed': 'ties_reversed'}
for fe in FE:
    for c, lab in ALLOC:
        if c in RUN and RUN[c] not in main_kind.index.get_level_values('run'):
            print('no shares saved for', lab, '(run 05_territories.py again)'); continue
        k = t.kind if c == 'res_price' else t.main_kind_zip if c == 'res_price_zip' else t.geoid.map(main_kind.xs(RUN[c]))
        est(t[k == 'public'].assign(lpa=lambda d: np.log(d[c])), 'allocation, public-power tracts of that allocation', lab, fe, y='lpa')

# ---- 2. one county left out ----
cs = sorted(pp.loc[pp['b_0-2 km'] > 0, 'county_fips'].unique())
L = []
for c in cs:
    r = fe_ols(pp[pp.county_fips != c], 'lp', XS, fe=['county_fips'], w='hh', cluster='state')
    L.append({'county_left_out': c, 'state': STATE_FIPS.get(c[:2]), 'coef_0_2': 100 * r.loc['b_0-2 km', 'coef'], 'se_0_2': 100 * r.loc['b_0-2 km', 'se'],
              'p_0_2': r.loc['b_0-2 km', 'p'], 'hh_0_2_left_out': (pp.hh * pp['b_0-2 km'])[pp.county_fips == c].sum()})
L = pd.DataFrame(L).sort_values('coef_0_2'); L.to_csv(os.path.join(OUT, 'public_power_loco.csv'), index=False)
base = est(pp, 'one county left out', 'none', 'county')
# the five counties whose removal moves the estimate most towards zero, then five large counties named in review
top5 = L.sort_values('coef_0_2', ascending=False).county_left_out.head(5).tolist()
est(pp[~pp.county_fips.isin(top5)], 'counties left out', 'five most influential: ' + ', '.join(top5), 'county')
named = ['06037', '36059', '04013', '36081', '36103']             # Los Angeles, Nassau, Maricopa, Queens, Suffolk
est(pp[~pp.county_fips.isin(named)], 'counties left out', 'Los Angeles, Nassau, Maricopa, Queens, Suffolk', 'county')
print('public power, county effects, 0-2 km:', round(100 * base.loc['b_0-2 km', 'coef'], 2), f'| {len(cs)} counties left out one at a time:',
      round(L.coef_0_2.min(), 2), 'to', round(L.coef_0_2.max(), 2))

# ---- 3. owner type x distance ----
d = t[t.kind.isin(['iou', 'coop', 'public'])].copy()
for g in ['public', 'coop']:
    d[g] = (d.kind == g).astype(float)
    for k in NEAR: d[f'{g}_{k}'] = d['b_' + k] * d[g]
INT = [f'{g}_{k}' for g in ['public', 'coop'] for k in NEAR]
for fe in FE:
    for x in ['b_0-2 km', 'public_0-2 km', 'coop_0-2 km']:
        est(d, 'owner x distance', 'owner main effects', fe, x=x, X=XS + INT + ['public', 'coop'])
# owner-specific county (state) effects and controls: the public-power term equals the public-power regression
for g in ['public', 'coop']:
    for c in CTRL: d[f'{g}_{c}'] = d[c] * d[g]
for fe, col in FE.items(): d[f'{col}_kind'] = d[col] + '_' + d.kind
FE.update({'county x owner': 'county_fips_kind', 'state x owner': 'state_kind'})
for fe in ['county x owner', 'state x owner']:
    for x in ['b_0-2 km', 'public_0-2 km', 'coop_0-2 km']:
        est(d, 'owner x distance', 'owner effects and controls interacted', fe, x=x, X=XS + INT + [f'{g}_{c}' for g in ['public', 'coop'] for c in CTRL])

# ---- 4. tracts where the mapped territory and the ZIP list agree ----
hc = (t.main_mapped == True) & (t.main_listed_main_zip == 1)
for fe in ['county', 'state']:
    for lab, dd in [('all tracts', t), ('all tracts, high confidence', t[hc]), ('public power', pp), ('public power, high confidence', pp[hc[pp.index]])]:
        est(dd, 'high-confidence tracts', lab, fe)
print('households in high-confidence tracts:', round(100 * wmean(hc, t.hh), 1), '% of all,', round(100 * wmean(hc[pp.index], pp.hh * pp['b_0-2 km']), 1),
      '% of public-power households within 2 km')

# ---- 5. tracts served by one utility ----
one = t.main_share >= 0.99
for fe in ['county', 'state']:
    for lab, dd in [('all tracts, one utility', t[one]), ('public power, one utility', pp[one[pp.index]])]:
        est(dd, 'one-utility tracts', lab, fe)
print('households in one-utility tracts:', round(100 * wmean(one, t.hh), 1), '% of all,', round(100 * wmean(one[pp.index], pp.hh * pp['b_0-2 km']), 1),
      '% of public-power households within 2 km')

R = pd.DataFrame(rows); R.to_csv(os.path.join(OUT, 'public_power_checks.csv'), index=False)
print(R[['check', 'sample', 'fixed_effects', 'term', 'coef_0_2', 'se_0_2', 'p_0_2', 'p_wild_null', 'n']].round(3).to_string(index=False))
