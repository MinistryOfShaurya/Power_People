#!/usr/bin/env python3
"""
One table of census tracts: who lives there, how far the nearest plants are, and what households pay

Distance runs from the tract's centre of population to the nearest plant of each kind operating at the end of YEAR.
The headline definition of a plant is 25 MW or more of any fuel. The price is that of the utility that serves the tract
(05_territories.py); the customer-weighted price of the county is kept beside it as a second measure.

Output: data_processed/tracts.parquet
"""
import glob
import numpy as np, pandas as pd
from common import *

t = pd.read_csv(os.path.join(PROC, 'tract_acs.csv'), dtype={'geoid': str, 'state_fips': str, 'county_fips': str, 'geoid_2020': str,
                                                             'county_fips_2020': str})
t = t[(t.state_fips.astype(int) <= 56) & t.lat.notna() & (t['pop'] > 0)].reset_index(drop=True)      # 50 states and DC, tracts with residents
P = pd.read_csv(os.path.join(PROC, 'plants.csv'), dtype={'county_fips': str})

# ---- distance to the nearest plant of each kind ----
KINDS = {
    'd25': P.cap_mw >= 25, 'd1': P.cap_mw >= 1, 'd100': P.cap_mw >= 100, 'd500': P.cap_mw >= 500,
    'd_fossil': P.mw_fossil >= 25, 'd_coal': (P.main_fuel == 'coal') & (P.cap_mw >= 25),
    'd_gas': P.main_fuel.isin(['gas', 'gas_peaker']) & (P.cap_mw >= 25), 'd_nuclear': P.mw_nuclear >= 25, 'd_hydro': P.mw_hydro >= 25,
    'd_wind': P.mw_wind >= 25, 'd_solar': P.mw_solar >= 25,
    'd_utility': (P.owner_type == 'utility') & (P.cap_mw >= 25), 'd_ipp': (P.owner_type == 'ipp') & (P.cap_mw >= 25),
}
for k, m in KINDS.items():
    p = P[m]; d, i = nearest_km(tree(p.lat, p.lon), t.lat, t.lon)
    t[k] = d[:, 0].round(3)
    if k == 'd25':
        near = p.iloc[i[:, 0]]
        for c in ['plant_id', 'main_group', 'main_fuel', 'cap_mw', 'owner_type', 'first_open', 'utility_id_eia']:
            t['near_' + c] = near[c].to_numpy()
t['band'] = band(t.d25).astype(str)
big = P[P.cap_mw >= 25]; tr = tree(big.lat, big.lon)
for r in (5, 10, 25):
    t[f'mw_{r}km'] = radius_sum(tr, big.cap_mw, t.lat, t.lon, r).round(1)
    t[f'fossil_mw_{r}km'] = radius_sum(tr, big.mw_fossil, t.lat, t.lon, r).round(1)
tr = tree(P.lat, P.lon)
t['gen_mwh_10km'] = radius_sum(tr, P.net_gen_mwh.fillna(0).clip(lower=0), t.lat, t.lon, 10).round(0)

# ---- LEAD: bills and burden ----
L = pd.read_csv(os.path.join(PROC, 'lead_tract.csv'), dtype={'geoid': str}).add_prefix('lead_').rename(columns={'lead_geoid': 'geoid'})
t = t.merge(L, on='geoid', how='left')
miss = t.lead_households.isna()
if miss.any():                                   # LEAD uses 2020 tract codes in Connecticut
    L2 = L.set_index('geoid'); k = t.loc[miss, 'geoid_2020']
    for c in L.columns.drop('geoid'): t.loc[miss, c] = k.map(L2[c]).to_numpy()
print('tracts', len(t), '| with LEAD', int(t.lead_households.notna().sum()))

# ---- price: the utility of the tract, and the county mean beside it ----
A = pd.read_csv(os.path.join(PROC, 'tract_utility.csv'), dtype={'geoid': str})
t = t.merge(A, on='geoid', how='left').copy()
C = pd.read_csv(os.path.join(PROC, 'county_price.csv'), dtype={'fips': str}); C = C[C.year == YEAR].set_index('fips')
for c in ['res_price', 'res_bill', 'res_use']:
    t['county_' + c] = t.county_fips_2020.map(C[c]).fillna(t.county_fips.map(C[c]))
# retail choice in the tract's state (01_utilities.py)
Q = pd.read_csv(os.path.join(PROC, 'state_choice.csv')); Q = Q[Q.year == YEAR].set_index('state')
t['choice_state'] = t.state_fips.map(STATE_FIPS).map(Q.choice_state)
t['supplier_share_state'] = t.state_fips.map(STATE_FIPS).map(Q.supplier_share)

# ---- is the nearest plant on the tract's own utility ----
H = pd.read_csv(os.path.join(PROC, 'plant_utility.csv')).set_index('plant_id').host_utility_id
t['near_host_utility'] = t.near_plant_id.map(H)
t['near_same_utility'] = (t.near_host_utility == t.utility_id_eia).astype(float).where(t.utility_id_eia.notna())    # plant stands in the territory of the tract's utility
t['near_run_by_own_utility'] = (t.near_utility_id_eia == t.utility_id_eia).astype(float).where(t.utility_id_eia.notna())
t['d_own'] = np.nan                               # distance to the nearest plant that the tract's own utility runs
big = P[(P.cap_mw >= 25) & P.utility_id_eia.notna()]
for u, p in big.groupby('utility_id_eia'):
    m = t.utility_id_eia == u
    if m.any(): t.loc[m, 'd_own'] = nearest_km(tree(p.lat, p.lon), t.lat[m], t.lon[m])[0][:, 0].round(3)

# ---- climate: heating and cooling degree days of the county, mean of 2019-2023 (NOAA county series) ----
ids = pd.read_csv(os.path.join(RAW, 'climate', 'county-to-climdivs.txt'), sep=r'\s+', skiprows=3, names=['fips', 'ncdc', 'div'], dtype=str).set_index('ncdc').fips
for k in ('hdd', 'cdd'):
    f = glob.glob(os.path.join(RAW, 'climate', f'climdiv-{k}ccy-*'))[0]
    d = pd.read_fwf(f, widths=[5, 2, 4] + [7] * 12, header=None, dtype={0: str})
    d = d[d[2].between(2019, 2023)]; d['dd'] = d.iloc[:, 3:].where(d.iloc[:, 3:] > -99).sum(axis=1)
    dd = d.groupby(0).dd.mean(); dd.index = dd.index.map(ids)
    t[k] = t.county_fips_2020.map(dd[dd.index.notna()])
    t[k] = t[k].fillna(t.groupby('state_fips')[k].transform('mean')).fillna(t[k].mean())   # a few counties take the state mean; Alaska and Hawaii are not in the series and take one value each

t['hh'] = t.households.fillna(t.lead_households)
t['bill_acs'] = 12 * t.elec_cost_month                     # USD a year, households that pay for electricity themselves
t['burden_acs_pct'] = 100 * t.bill_acs / t.med_hh_income
t.to_parquet(os.path.join(PROC, 'tracts.parquet'), index=False)
w = t['pop']
print('people (million) by band:', (t.groupby('band')['pop'].sum() / 1e6).round(1).reindex(BAND_LABEL).to_dict())
print('with a utility price:', round(100 * w[t.res_price.notna()].sum() / w.sum(), 1), '% of people | nearest plant in the territory of the own utility:',
      round(100 * wmean(t.near_same_utility, w), 1), '% | run by the own utility:', round(100 * wmean(t.near_run_by_own_utility, w), 1), '%')
