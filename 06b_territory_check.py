#!/usr/bin/env python3
"""
Compare the utilities given to each tract with the utilities listed for its ZIP codes.

Input: the NREL / OpenEI table of utility rates by ZIP code for 2023 (data_raw/openei_zip) and the Census 2020
relationship file between ZIP code areas (ZCTAs) and tracts.
A household counts as placed with a listed utility if its utility is listed for any ZIP area that overlaps the tract.
The stricter measure uses only the ZIP area that covers most of the tract's land.
Two groups are left out: tracts with no listed utility, and households of the Texas retail providers, because the list
has no ZIP codes for the competitive part of Texas.
The same comparison is made for the other allocation runs of 05_territories.py.
The script also calculates a second price for each tract. It is the mean price of the listed utilities. ZIP areas are
weighted by the land they share with the tract, and the utilities of a ZIP area have equal weight.

Output:
    results/allocation_validation.csv   share of households placed with a listed utility, by run, distance band, owner type and retail choice
    data_processed/tract_price_zip.csv  price of each tract from the ZIP list, owner type of the utility with the largest weight in that price,
                                        and whether the tract's main utility is listed for its ZIP areas
"""
import numpy as np, pandas as pd
from common import *

REP = 900001                                                    # ID given to all Texas retail providers taken together

# Utilities listed for each ZIP code.
Z = pd.concat([pd.read_csv(os.path.join(RAW, 'openei_zip', f), dtype={'zip': str}, usecols=['zip', 'eiaid', 'state'])
               for f in ('iou_zipcodes_2023.csv', 'non_iou_zipcodes_2023.csv')], ignore_index=True)
Z = Z.dropna(subset=['eiaid']); Z['zip'] = Z.zip.str.zfill(5); Z['eiaid'] = Z.eiaid.astype(int)
Z = Z.drop_duplicates(['zip', 'eiaid'])

# ZIP code areas that overlap each tract (2020 codes).
R = pd.read_csv(os.path.join(RAW, 'census', 'tab20_zcta520_tract20_natl.txt'), sep='|', dtype=str, encoding='utf-8-sig',
                usecols=['GEOID_ZCTA5_20', 'GEOID_TRACT_20', 'AREALAND_PART'])
R = R.dropna(subset=['GEOID_ZCTA5_20']); R['land'] = R.AREALAND_PART.astype(float)
R = R.rename(columns={'GEOID_ZCTA5_20': 'zip', 'GEOID_TRACT_20': 'geoid_2020'})[['zip', 'geoid_2020', 'land']]
R['main_zip'] = R.land == R.groupby('geoid_2020').land.transform('max')

t = pd.read_parquet(os.path.join(PROC, 'tracts.parquet'), columns=['geoid', 'geoid_2020', 'state_fips', 'hh', 'd25', 'choice_state'])
t['geoid_2020'] = t.geoid_2020.fillna(t.geoid); t['state'] = t.state_fips.map(STATE_FIPS)
L = R.merge(Z.rename(columns={'state': 'zip_state'}), on='zip').merge(t[['geoid', 'geoid_2020', 'state']], on='geoid_2020')
# Keep only the utilities listed in the tract's own state.
L = L[L.zip_state == L.state].drop(columns='zip_state').rename(columns={'eiaid': 'utility_id_eia'})
any_ = L[['geoid', 'utility_id_eia']].drop_duplicates().assign(listed_any=1)
main = L[L.main_zip][['geoid', 'utility_id_eia']].drop_duplicates().assign(listed_main=1)
covered = set(L.geoid)
X0 = pd.read_parquet(os.path.join(PROC, 'tract_utility_shares.parquet'))
rep_hh = X0[X0.utility_id_eia == REP].hh.sum()
print('ZIP codes listed', Z.zip.nunique(), '| tracts with a listed utility', len(covered), 'of', len(t),
      '| households covered', round(100 * t.hh[t.geoid.isin(covered)].sum() / t.hh.sum(), 1), '% | households placed with the Texas retail providers (not checked)',
      round(rep_hh / 1e6, 2), 'million')


def check(X, run):
    """Calculate the share of households placed with a listed utility, for one allocation run and for each group of tracts."""
    X = X[X.geoid.isin(covered) & (X.utility_id_eia != REP)].drop(columns=['hh'], errors='ignore').merge(any_, on=['geoid', 'utility_id_eia'], how='left').merge(main, on=['geoid', 'utility_id_eia'], how='left')
    X = X.fillna({'listed_any': 0, 'listed_main': 0}).merge(t[['geoid', 'hh', 'd25', 'choice_state']], on='geoid')
    X['w'] = X.share * X.hh
    nz = L.groupby('geoid').utility_id_eia.nunique()
    X['several_listed'] = X.geoid.map(nz).fillna(0) >= 2
    X['band'] = band(X.d25).astype(str)
    groups = [('all', X), ('within 5 km', X[X.d25 <= 5]), ('beyond 5 km', X[X.d25 > 5])]
    groups += [(k, X[X.band == k]) for k in BAND_LABEL]
    groups += [('placed with ' + KIND_LABEL.get(k, k), X[X.kind == k]) for k in ['iou', 'coop', 'public']]
    groups += [(f'within {r} km, placed with ' + KIND_LABEL.get(k, k), X[(X.kind == k) & (X.d25 <= r)]) for r in (2, 5) for k in ['iou', 'coop', 'public']]
    groups += [('retail-choice states', X[X.choice_state == 1]), ('other states', X[X.choice_state == 0]),
               ('tracts where the list names two or more utilities', X[X.several_listed]),
               ('within 5 km, list names two or more utilities', X[(X.d25 <= 5) & X.several_listed])]
    return [{'run': run, 'group': g, 'households': d.w.sum(), 'listed_any_zip': wmean(d.listed_any, d.w),
             'listed_main_zip': wmean(d.listed_main, d.w)} for g, d in groups]


X = X0; rows = check(X, 'main')
alt = os.path.join(PROC, 'tract_utility_shares_alt.parquet')
if os.path.exists(alt):
    A = pd.read_parquet(alt).merge(X[['utility_id_eia', 'state', 'kind']].drop_duplicates(['utility_id_eia', 'state']), on=['utility_id_eia', 'state'], how='left')
    for k, d in A.groupby('run'): rows += check(d, k)
V = pd.DataFrame(rows); V.to_csv(os.path.join(OUT, 'allocation_validation.csv'), index=False)
print(V[V.group.isin(['all', 'within 5 km', 'tracts where the list names two or more utilities'])].round(3).to_string(index=False))

# Second price for each tract, calculated from the ZIP list.
U = pd.read_csv(os.path.join(PROC, 'utility_year.csv'), usecols=['utility_id_eia', 'state', 'year', 'res_price', 'kind']); U = U[U.year == YEAR]
P = L.merge(U[['utility_id_eia', 'state', 'res_price', 'kind']], on=['utility_id_eia', 'state'])
P['w'] = P.land / P.groupby(['geoid', 'zip']).utility_id_eia.transform('size')
g = P.assign(pw=P.res_price * P.w).groupby('geoid')[['pw', 'w']].sum()
out = pd.DataFrame({'geoid': g.index, 'res_price_zip': (g.pw / g.w).to_numpy(), 'zip_utilities': P.groupby('geoid').utility_id_eia.nunique().reindex(g.index).to_numpy()})
# Owner type of the utility with the largest weight in that price.
kz = P.groupby(['geoid', 'utility_id_eia', 'kind'], dropna=False).w.sum().reset_index() \
    .sort_values(['geoid', 'w', 'utility_id_eia'], ascending=[True, False, True], kind='mergesort').drop_duplicates('geoid').set_index('geoid').kind
out['main_kind_zip'] = out.geoid.map(kz)
# Whether the main utility of the tract (the one with the largest share) is listed for any overlapping ZIP
# area, and for the ZIP area that covers most of the tract.
mu = X0.sort_values(['geoid', 'share', 'utility_id_eia'], ascending=[True, False, True], kind='mergesort').drop_duplicates('geoid')[['geoid', 'utility_id_eia']]
mu = mu[mu.geoid.isin(covered) & (mu.utility_id_eia != REP)].merge(any_, on=['geoid', 'utility_id_eia'], how='left').merge(main, on=['geoid', 'utility_id_eia'], how='left')
mu = mu.fillna({'listed_any': 0, 'listed_main': 0}).rename(columns={'listed_any': 'main_listed_any_zip', 'listed_main': 'main_listed_main_zip'})
out = out.merge(mu.drop(columns='utility_id_eia'), on='geoid', how='outer')
for c in ['zip_utilities', 'main_listed_any_zip', 'main_listed_main_zip']:
    out[c] = out[c].astype('Int64')
out.to_csv(os.path.join(PROC, 'tract_price_zip.csv'), index=False)
print('main utility listed for the ZIP area with most of the tract:', round(100 * wmean(mu.main_listed_main_zip, mu.geoid.map(t.set_index('geoid').hh)), 1), '% of households checked')
priced = out.geoid[out.res_price_zip.notna()]
print('tracts with a price from the ZIP code list', len(priced), '| households', round(100 * t.hh[t.geoid.isin(priced)].sum() / t.hh.sum(), 1), '%')
