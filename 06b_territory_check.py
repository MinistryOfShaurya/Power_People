#!/usr/bin/env python3
"""
Check of the tract-to-utility placement against an independent list: the utilities that serve each ZIP code, compiled by
NREL from ABB's Velocity Suite and EIA-861 (2023 file, data_raw/openei_zip), joined to tracts through the Census
relationship file of 2020 ZIP code tabulation areas and tracts

A household counts as placed with a listed utility when its utility is listed for a ZIP code area that overlaps its tract
(and, more strictly, for the ZIP code area that covers most of the tract's land). Households in tracts for which the list
names no utility are left out, and so are households placed with the Texas retail providers: the list leaves the
competitive areas of Texas empty.
The same check is made for the runs of the placement with other costs and with the tie-break reversed (05_territories.py).
The list also gives a second price for each tract: the mean price of the utilities listed for the overlapping ZIP code
areas, each area weighted by the land it shares with the tract and its utilities weighted equally.

Output: results/placement_validation.csv   share of households placed with a listed utility, by run, distance band, owner and retail choice
        data_processed/tract_price_zip.csv  tract price from the ZIP code list
"""
import numpy as np, pandas as pd
from common import *

REP = 900001                                                    # the Texas retail providers taken together

# ---- utilities listed for each ZIP code ----
Z = pd.concat([pd.read_csv(os.path.join(RAW, 'openei_zip', f), dtype={'zip': str}, usecols=['zip', 'eiaid', 'state'])
               for f in ('iou_zipcodes_2023.csv', 'non_iou_zipcodes_2023.csv')], ignore_index=True)
Z = Z.dropna(subset=['eiaid']); Z['zip'] = Z.zip.str.zfill(5); Z['eiaid'] = Z.eiaid.astype(int)
Z = Z.drop_duplicates(['zip', 'eiaid'])

# ---- ZIP code areas overlapping each tract (2020 codes) ----
R = pd.read_csv(os.path.join(RAW, 'census', 'tab20_zcta520_tract20_natl.txt'), sep='|', dtype=str, encoding='utf-8-sig',
                usecols=['GEOID_ZCTA5_20', 'GEOID_TRACT_20', 'AREALAND_PART'])
R = R.dropna(subset=['GEOID_ZCTA5_20']); R['land'] = R.AREALAND_PART.astype(float)
R = R.rename(columns={'GEOID_ZCTA5_20': 'zip', 'GEOID_TRACT_20': 'geoid_2020'})[['zip', 'geoid_2020', 'land']]
R['main_zip'] = R.land == R.groupby('geoid_2020').land.transform('max')

t = pd.read_parquet(os.path.join(PROC, 'tracts.parquet'), columns=['geoid', 'geoid_2020', 'state_fips', 'hh', 'd25', 'choice_state'])
t['geoid_2020'] = t.geoid_2020.fillna(t.geoid); t['state'] = t.state_fips.map(STATE_FIPS)
L = R.merge(Z.rename(columns={'state': 'zip_state'}), on='zip').merge(t[['geoid', 'geoid_2020', 'state']], on='geoid_2020')
L = L[L.zip_state == L.state].drop(columns='zip_state').rename(columns={'eiaid': 'utility_id_eia'})     # utilities listed in the tract's own state
any_ = L[['geoid', 'utility_id_eia']].drop_duplicates().assign(listed_any=1)
main = L[L.main_zip][['geoid', 'utility_id_eia']].drop_duplicates().assign(listed_main=1)
covered = set(L.geoid)
X0 = pd.read_parquet(os.path.join(PROC, 'tract_utility_shares.parquet'))
rep_hh = X0[X0.utility_id_eia == REP].hh.sum()
print('ZIP codes listed', Z.zip.nunique(), '| tracts with a listed utility', len(covered), 'of', len(t),
      '| households covered', round(100 * t.hh[t.geoid.isin(covered)].sum() / t.hh.sum(), 1), '% | households placed with the Texas retail providers (not checked)',
      round(rep_hh / 1e6, 2), 'million')


def check(X, run):
    X = X[X.geoid.isin(covered) & (X.utility_id_eia != REP)].drop(columns=['hh'], errors='ignore').merge(any_, on=['geoid', 'utility_id_eia'], how='left').merge(main, on=['geoid', 'utility_id_eia'], how='left')
    X = X.fillna({'listed_any': 0, 'listed_main': 0}).merge(t[['geoid', 'hh', 'd25', 'choice_state']], on='geoid')
    X['w'] = X.share * X.hh
    nz = L.groupby('geoid').utility_id_eia.nunique()
    X['several_listed'] = X.geoid.map(nz).fillna(0) >= 2
    X['band'] = band(X.d25).astype(str)
    groups = [('all', X), ('within 5 km', X[X.d25 <= 5]), ('beyond 5 km', X[X.d25 > 5])]
    groups += [(k, X[X.band == k]) for k in BAND_LABEL]
    groups += [('placed with ' + KIND_LABEL.get(k, k), X[X.kind == k]) for k in ['iou', 'coop', 'public']]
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
V = pd.DataFrame(rows); V.to_csv(os.path.join(OUT, 'placement_validation.csv'), index=False)
print(V[V.group.isin(['all', 'within 5 km', 'tracts where the list names two or more utilities'])].round(3).to_string(index=False))

# ---- a second tract price from the list ----
U = pd.read_csv(os.path.join(PROC, 'utility_year.csv'), usecols=['utility_id_eia', 'state', 'year', 'res_price']); U = U[U.year == YEAR]
P = L.merge(U[['utility_id_eia', 'state', 'res_price']], on=['utility_id_eia', 'state'])
P['w'] = P.land / P.groupby(['geoid', 'zip']).utility_id_eia.transform('size')
g = P.assign(pw=P.res_price * P.w).groupby('geoid')[['pw', 'w']].sum()
out = pd.DataFrame({'geoid': g.index, 'res_price_zip': (g.pw / g.w).to_numpy(), 'zip_utilities': P.groupby('geoid').utility_id_eia.nunique().reindex(g.index).to_numpy()})
out.to_csv(os.path.join(PROC, 'tract_price_zip.csv'), index=False)
print('tracts with a price from the ZIP code list', len(out), '| households', round(100 * t.hh[t.geoid.isin(out.geoid)].sum() / t.hh.sum(), 1), '%')
