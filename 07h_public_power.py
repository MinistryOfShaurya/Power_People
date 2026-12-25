#!/usr/bin/env python3
"""
Test how robust the lower price of public power near plants is, within counties.

The model is the same as in 07_gradients.py (Eq. 1), and the estimate is for the 0-2 km band. The checks are:
    1. Each allocation of households to utilities (05_territories.py, 06b_territory_check.py). The sample is first held fixed at the
       public-power tracts of the main allocation, and then set to the public-power tracts of each allocation.
    2. Each county that has public-power households within 2 km is left out in turn.
    3. Owner type is interacted with distance in one regression, with investor-owned utilities as the reference.
    4. Only tracts where the mapped territory and the ZIP list (06b_territory_check.py) both give the main utility.
    5. Only tracts where one utility serves 99% of households or more.
    6. Counties that contain both sides of the comparison. This section estimates the model
       - for public-power tracts, and for all tracts, in counties with residents within 2 km and beyond 25 km,
       - for 0-2 km against 5-10 km, among tracts almost entirely within 10 km,
       - without the public-power tracts, and with county-by-owner effects,
       - for counties where both the price and the share within 2 km differ between tracts (as counted in 07_gradients.py, on complete cases).
       It also splits the public-power estimate into the contribution of each kind of county.
p_wild_null is the p-value of the wild cluster bootstrap with the null hypothesis imposed (inference.py).

Output:
    results/public_power_checks.csv          estimate for 0-2 km in each check
    results/public_power_loco.csv            estimate for 0-2 km with each county left out
    results/public_power_contributions.csv   contribution of each kind of county to the public-power estimate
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

# Share of residents in each band, from blocks. Tracts without a block match use the tract centre (as in
# 07_gradients.py).
BB = pd.read_parquet(os.path.join(PROC, 'tract_block_bands.parquet')).set_index('geoid')
cen = band(t.d25).astype(str)
for k in BAND_LABEL: t['b_' + k] = t.geoid.map(BB[f'd25_{k}']).fillna((cen == k).astype(float))
NEAR = BAND_LABEL[:-1]; CTRL = ['ld', 'li']
XS = ['b_' + k for k in NEAR] + CTRL
FE = {'county': 'county_fips', 'state': 'state'}
pp = t[t.kind == 'public'].copy()
rows = []


def est(d, check, sample, fe, y='lp', x='b_0-2 km', X=XS):
    """Estimate the model for one sample and store the result for the term x."""
    r = fe_ols(d, y, X, fe=[FE[fe]], w='hh', cluster='state', arrays=True)
    rows.append({'check': check, 'sample': sample, 'fixed_effects': fe, 'term': x.replace('b_', ''),
                 'coef_0_2': 100 * r.loc[x, 'coef'], 'se_0_2': 100 * r.loc[x, 'se'], 'p_0_2': r.loc[x, 'p'], 'p_wild_null': inference.wild_null(r, x),
                 'n': r.attrs['n'], 'clusters': r.attrs['clusters'], 'counties': d.loc[r.attrs['rows'], 'county_fips'].nunique(), 'hh_0_2': (d.hh * d['b_0-2 km']).sum()})
    return r


# 1. Allocations.
ALLOC = [('res_price', 'main allocation'), ('res_price_list', 'county lists only'), ('res_price_map', 'mapped territories taken as exact'),
         ('res_price_off_map_0.25', 'off-map weight halved'), ('res_price_off_map_2', 'off-map weight quadrupled'),
         ('res_price_ties_reversed', 'tie-break reversed'), ('res_price_zip', 'utilities listed for the ZIP codes of the tract')]
for fe in FE:
    for c, lab in ALLOC:
        est(pp.assign(lpa=np.log(pp[c])), 'allocation', lab, fe, y='lpa')
# Public-power tracts of each allocation: the ownership type is that of the tract's largest utility under that
# allocation. For the ZIP list, it is that of the utility with the largest weight.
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

# 2. Leave out one county at a time.
cs = sorted(pp.loc[pp['b_0-2 km'] > 0, 'county_fips'].unique())
L = []
for c in cs:
    r = fe_ols(pp[pp.county_fips != c], 'lp', XS, fe=['county_fips'], w='hh', cluster='state')
    L.append({'county_left_out': c, 'state': STATE_FIPS.get(c[:2]), 'coef_0_2': 100 * r.loc['b_0-2 km', 'coef'], 'se_0_2': 100 * r.loc['b_0-2 km', 'se'],
              'p_0_2': r.loc['b_0-2 km', 'p'], 'hh_0_2_left_out': (pp.hh * pp['b_0-2 km'])[pp.county_fips == c].sum()})
L = pd.DataFrame(L).sort_values('coef_0_2'); L.to_csv(os.path.join(OUT, 'public_power_loco.csv'), index=False)
base = est(pp, 'one county left out', 'none', 'county')
# First leave out the five counties whose removal moves the estimate most towards zero. Then leave out five
# large counties.
top5 = L.sort_values('coef_0_2', ascending=False).county_left_out.head(5).tolist()
est(pp[~pp.county_fips.isin(top5)], 'counties left out', 'five most influential: ' + ', '.join(top5), 'county')
named = ['06037', '36059', '04013', '36081', '36103']             # Los Angeles, Nassau, Maricopa, Queens, Suffolk
est(pp[~pp.county_fips.isin(named)], 'counties left out', 'Los Angeles, Nassau, Maricopa, Queens, Suffolk', 'county')
print('public power, county effects, 0-2 km:', round(100 * base.loc['b_0-2 km', 'coef'], 2), f'| {len(cs)} counties left out one at a time:',
      round(L.coef_0_2.min(), 2), 'to', round(L.coef_0_2.max(), 2))

# 3. Owner type interacted with distance.
d = t[t.kind.isin(['iou', 'coop', 'public'])].copy()
for g in ['public', 'coop']:
    d[g] = (d.kind == g).astype(float)
    for k in NEAR: d[f'{g}_{k}'] = d['b_' + k] * d[g]
INT = [f'{g}_{k}' for g in ['public', 'coop'] for k in NEAR]
for fe in FE:
    for x in ['b_0-2 km', 'public_0-2 km', 'coop_0-2 km']:
        est(d, 'owner x distance', 'owner main effects', fe, x=x, X=XS + INT + ['public', 'coop'])
# With separate county (or state) effects and controls for each owner type, the investor-owned and
# public-power coefficients are the same as in separate regressions.
for g in ['public', 'coop']:
    for c in CTRL: d[f'{g}_{c}'] = d[c] * d[g]
for fe, col in FE.items(): d[f'{col}_kind'] = d[col] + '_' + d.kind
FE.update({'county x owner': 'county_fips_kind', 'state x owner': 'state_kind'})
for fe in ['county x owner', 'state x owner']:
    for x in ['b_0-2 km', 'public_0-2 km', 'coop_0-2 km']:
        est(d, 'owner x distance', 'owner effects and controls interacted', fe, x=x, X=XS + INT + [f'{g}_{c}' for g in ['public', 'coop'] for c in CTRL])

# 4. Tracts where the mapped territory and the ZIP list agree.
hc = (t.main_mapped == True) & (t.main_listed_main_zip == 1)
for fe in ['county', 'state']:
    for lab, dd in [('all tracts', t), ('all tracts, high confidence', t[hc]), ('public power', pp), ('public power, high confidence', pp[hc[pp.index]])]:
        est(dd, 'high-confidence tracts', lab, fe)
print('households in high-confidence tracts:', round(100 * wmean(hc, t.hh), 1), '% of all,', round(100 * wmean(hc[pp.index], pp.hh * pp['b_0-2 km']), 1),
      '% of public-power households within 2 km')

# 5. Tracts served by one utility.
one = t.main_share >= 0.99
for fe in ['county', 'state']:
    for lab, dd in [('all tracts, one utility', t[one]), ('public power, one utility', pp[one[pp.index]])]:
        est(dd, 'one-utility tracts', lab, fe)
print('households in one-utility tracts:', round(100 * wmean(one, t.hh), 1), '% of all,', round(100 * wmean(one[pp.index], pp.hh * pp['b_0-2 km']), 1),
      '% of public-power households within 2 km')

# 6. Counties that contain both sides of the comparison.
# Use complete cases, as fe_ols does. A county counts as having residents in a band if any of its tracts has
# residents there.
cc = t.dropna(subset=['lp', 'state', 'county_fips'] + XS)
cc = cc[np.isfinite(cc[['lp'] + XS]).all(axis=1)].copy()
FAR = 'b_' + BAND_LABEL[-1]


def ends(d):
    """For each county, record whether it has residents within 2 km and beyond 25 km, and how many households are in each band."""
    g = d.assign(hn=d.hh * d['b_0-2 km'], hf=d.hh * d[FAR]).groupby('county_fips')
    return pd.DataFrame({'near': g['b_0-2 km'].max() > 0, 'far': g[FAR].max() > 0, 'hh_near': g.hn.sum(), 'hh_far': g.hf.sum(),
                         'half_near': g['b_0-2 km'].max() >= 0.5, 'half_far': g[FAR].max() >= 0.5})


EB = 'both ends of the comparison'
for lab, d in [('all tracts', cc), ('public power', cc[cc.kind == 'public'])]:
    E = ends(d)
    est(d, EB, lab, 'county')
    est(d[d.county_fips.isin(E.index[E.near & E.far])], EB, lab + ', counties with residents within 2 km and beyond 25 km', 'county')
d = cc[cc.kind == 'public']; E = ends(d)
est(d[d.county_fips.isin(E.index[(E.hh_near > 100) & (E.hh_far > 100)])], EB, 'public power, counties with over 100 households within 2 km and beyond 25 km', 'county')
est(d[d.county_fips.isin(E.index[E.half_near & E.half_far])], EB, 'public power, counties with a tract at least half within 2 km and one at least half beyond 25 km', 'county')
w10 = d[(d['b_0-2 km'] + d['b_2-5 km'] + d['b_5-10 km']) >= 0.99]          # here the reference band is 5-10 km
est(w10, EB, 'public power, tracts 99% or more within 10 km, 0-2 km against 5-10 km', 'county', X=['b_0-2 km', 'b_2-5 km'] + CTRL)
est(cc[cc.kind != 'public'], EB, 'all tracts, public power left out', 'county')
cc['county_fips_kind'] = cc.county_fips + '_' + cc.kind.astype(str)
est(cc, EB, 'all tracts', 'county x owner')
# Use the counties counted in county_price_spread.csv (07_gradients.py), on complete cases. In these counties,
# the price range is above 1%, and the share of residents within 2 km differs by more than 0.1.
sp = cc.groupby('county_fips').agg(lo=('res_price', 'min'), hi=('res_price', 'max'), smin=('b_0-2 km', 'min'), smax=('b_0-2 km', 'max'))
est(cc[cc.county_fips.isin(sp.index[(sp.hi / sp.lo > 1.01) & (sp.smax - sp.smin > 0.1)])], EB, 'all tracts, counties where price and the share within 2 km differ', 'county')

# Contribution of each kind of county to the public-power estimate.
# First, the share within 2 km is regressed on the other variables (within counties), and the residual is
# kept. The product of the residual and the price is then added up by county and divided by the sum of squares
# of the residual. The parts add up to the estimate.
r = fe_ols(d, 'lp', XS, fe=['county_fips'], w='hh', cluster='state', arrays=True)
a = r.attrs; j = XS.index('b_0-2 km'); o = [i for i in range(len(XS)) if i != j]
xr = a['Xw'][:, j] - a['Xw'][:, o] @ np.linalg.lstsq(a['Xw'][:, o], a['Xw'][:, j], rcond=None)[0]
part = pd.Series(100 * xr * (a['Xw'] @ r.coef.to_numpy() + a['e']) / (xr @ xr), index=d.loc[a['rows'], 'county_fips'].to_numpy()).groupby(level=0).sum()
kind = pd.Series(np.select([E.near & E.far, E.near & ~E.far, ~E.near & E.far], ['within 2 km and beyond 25 km', 'within 2 km, none beyond 25 km',
                                                                                    'beyond 25 km, none within 2 km'], 'neither'), index=E.index)
hn = (d.hh * d['b_0-2 km']).groupby(d.county_fips).sum()
C = pd.DataFrame({'group': kind.reindex(part.index), 'part': part, 'hh_0_2': hn.reindex(part.index)}).groupby('group') \
    .agg(contribution_log_points=('part', 'sum'), counties=('part', 'size'), hh_0_2=('hh_0_2', 'sum')).reset_index()
C['counties_before_singletons'] = C.group.map(kind.value_counts())
C['hh_0_2_share'] = C.group.map(hn.groupby(kind.reindex(hn.index)).sum() / hn.sum())
named2 = {'36059': 'Nassau, NY', '06037': 'Los Angeles, CA'}
C = pd.concat([C, pd.DataFrame([{'group': 'all counties', 'contribution_log_points': part.sum(), 'counties': len(part), 'hh_0_2': hn.reindex(part.index).sum(),
                                 'counties_before_singletons': len(E), 'hh_0_2_share': 1.0}]),
               pd.DataFrame([{'group': f'{named2[c]} ({kind[c]})', 'contribution_log_points': part[c], 'counties': 1, 'hh_0_2': hn[c]} for c in named2])], ignore_index=True)
C.to_csv(os.path.join(OUT, 'public_power_contributions.csv'), index=False)
print(C.round(3).to_string(index=False))

R = pd.DataFrame(rows); R.to_csv(os.path.join(OUT, 'public_power_checks.csv'), index=False)
print(R[['check', 'sample', 'fixed_effects', 'term', 'coef_0_2', 'se_0_2', 'p_0_2', 'p_wild_null', 'n']].round(3).to_string(index=False))
