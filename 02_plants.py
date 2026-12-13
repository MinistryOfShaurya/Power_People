#!/usr/bin/env python3
"""
Plants operating in each year, with place, size, fuel group, operator and owner type; and the list of openings and retirements

The fleet is the one assembled from the EIA-860 files for the companion study (data_processed/generators.csv). PUDL adds the
operating utility, the sector, the balancing authority, the price node and net generation.

Output: data_processed/plants.csv         one row per plant operating at the end of YEAR
        data_processed/plant_year.parquet plant x year, 2001 on: capacity by fuel group and net generation
        data_processed/plant_events.csv   capacity opened and retired by plant and year
"""
import numpy as np, pandas as pd
from common import *

G = pd.read_csv(os.path.join(PROC, 'generators.csv'), low_memory=False)
G = G[G.status_class.isin(['operable', 'retired']) & G.lat.notna() & G.open_year.notna() & (G.cap_mw > 0)].copy()
G['group'] = G.fuel.map(GROUP)


def fleet(y):
    """Units operating at the end of year y."""
    return G[(G.open_year <= y) & (G.retire_year.isna() | (G.retire_year > y))]


def plants(y):
    f = fleet(y)
    p = f.groupby('plant_id').agg(plant_name=('plant_name', 'first'), state=('state', 'first'), lat=('lat', 'first'), lon=('lon', 'first'),
                                  cap_mw=('cap_mw', 'sum'), first_open=('open_year', 'min'), last_open=('open_year', 'max'), units=('cap_mw', 'size'))
    c = f.pivot_table(index='plant_id', columns='group', values='cap_mw', aggfunc='sum', fill_value=0).reindex(columns=GROUPS, fill_value=0)
    p['main_group'] = c.idxmax(axis=1); p = p.join(c.add_prefix('mw_'))
    fu = f.groupby(['plant_id', 'fuel']).cap_mw.sum().reset_index().sort_values(['plant_id', 'cap_mw', 'fuel'], ascending=[True, False, True], kind='mergesort')
    p['main_fuel'] = fu.drop_duplicates('plant_id').set_index('plant_id').fuel
    return p.reset_index()


# ---- PUDL attributes by plant and year ----
P = pq('out_eia__yearly_plants', ['plant_id_eia', 'report_date', 'utility_id_eia', 'sector_id_eia', 'balancing_authority_code_eia',
                                  'iso_rto_code', 'transmission_distribution_owner_id'])
GEN = pq('out_eia__yearly_generators', ['plant_id_eia', 'generator_id', 'report_date', 'capacity_mw', 'net_generation_mwh', 'county_id_fips',
                                        'rto_iso_lmp_node_id', 'rto_iso_location_wholesale_reporting_id'])
gen = GEN.groupby(['plant_id_eia', 'year']).agg(net_gen_mwh=('net_generation_mwh', lambda s: s.sum(min_count=1)),
                                                county_fips=('county_id_fips', 'first')).reset_index()
node = GEN[GEN.rto_iso_lmp_node_id.notna()].sort_values(['plant_id_eia', 'year', 'capacity_mw'], ascending=[True, True, False], kind='mergesort') \
    .drop_duplicates(['plant_id_eia', 'year'])[['plant_id_eia', 'year', 'rto_iso_lmp_node_id', 'rto_iso_location_wholesale_reporting_id']]
A = P.merge(gen, on=['plant_id_eia', 'year'], how='left').merge(node, on=['plant_id_eia', 'year'], how='left').rename(columns={'plant_id_eia': 'plant_id'})
sec = A.sector_id_eia.astype(float)                        # 1 electric utility, 2-3 independent producer, 4-7 commercial and industrial
A['owner_type'] = np.select([(sec == 1).to_numpy(), sec.isin([2, 3]).to_numpy(), sec.isin([4, 5, 6, 7]).to_numpy()], ['utility', 'ipp', 'site'], 'unknown')
A['grid_owner_id'] = A.transmission_distribution_owner_id.astype(float)
A = A.rename(columns={'balancing_authority_code_eia': 'ba', 'rto_iso_lmp_node_id': 'node', 'rto_iso_location_wholesale_reporting_id': 'node_ferc'})
A['plant_id'] = A.plant_id.astype('int64'); A['year'] = A.year.astype('int64'); A['utility_id_eia'] = A.utility_id_eia.astype(float)
KEEP = ['utility_id_eia', 'owner_type', 'grid_owner_id', 'ba', 'iso_rto_code', 'county_fips', 'node', 'node_ferc', 'net_gen_mwh']
# the county is taken from the latest record that has one
cf = A[A.county_fips.notna()].sort_values('year').drop_duplicates('plant_id', keep='last').set_index('plant_id').county_fips

# ---- plant x year ----
rows = []
for y in range(2001, 2025):
    p = plants(y); p.insert(1, 'year', y); rows.append(p)
PY = pd.concat(rows, ignore_index=True).merge(A[['plant_id', 'year'] + KEEP], on=['plant_id', 'year'], how='left')
PY['county_fips'] = PY.plant_id.map(cf).fillna(PY.county_fips)
PY.to_parquet(os.path.join(PROC, 'plant_year.parquet'), index=False)
now = PY[PY.year == YEAR].drop(columns='year'); now.to_csv(os.path.join(PROC, 'plants.csv'), index=False)
print(YEAR, 'plants', len(now), '| GW', round(now.cap_mw.sum() / 1e3, 1), '| with operator', int(now.utility_id_eia.notna().sum()),
      '| with county', int(now.county_fips.notna().sum()), '| with price node', int(now.node.notna().sum()))
print(now.groupby('main_group').agg(plants=('cap_mw', 'size'), gw=('cap_mw', lambda s: round(s.sum() / 1e3, 1)),
                                    utility_owned_gw=('cap_mw', lambda s: round(s[now.loc[s.index, 'owner_type'] == 'utility'].sum() / 1e3, 1)),
                                    ipp_gw=('cap_mw', lambda s: round(s[now.loc[s.index, 'owner_type'] == 'ipp'].sum() / 1e3, 1))))

# ---- openings and retirements, by plant, year and fuel group ----
o = G[G.open_year.between(1990, 2024)].groupby(['plant_id', 'open_year', 'group']).cap_mw.sum().reset_index().rename(columns={'open_year': 'year', 'cap_mw': 'mw'}); o['event'] = 'opening'
r = G[G.retire_year.between(1990, 2024)].groupby(['plant_id', 'retire_year', 'group']).cap_mw.sum().reset_index().rename(columns={'retire_year': 'year', 'cap_mw': 'mw'}); r['event'] = 'retirement'
EV = pd.concat([o, r], ignore_index=True); EV['year'] = EV.year.astype(int)
loc = G.groupby('plant_id').agg(lat=('lat', 'first'), lon=('lon', 'first'), state=('state', 'first'))
EV = EV.join(loc, on='plant_id'); EV['county_fips'] = EV.plant_id.map(cf)
# operator in the event year (the year before a retirement), else the nearest year on record
ak = A[A.utility_id_eia.notna()][['plant_id', 'year', 'utility_id_eia', 'owner_type']].sort_values('year')
EV['ref_year'] = np.where(EV.event == 'retirement', EV.year - 1, EV.year).clip(2001, 2024).astype('int64')
EV = pd.merge_asof(EV.sort_values('ref_year'), ak.rename(columns={'year': 'ref_year'}), on='ref_year', by='plant_id', direction='nearest')
EV = EV.drop(columns='ref_year').sort_values(['year', 'plant_id', 'event', 'group'])
EV.to_csv(os.path.join(PROC, 'plant_events.csv'), index=False)
big = EV[EV.mw >= 100]
print('events of 100 MW or more, 2001-2024:', big[big.year >= 2001].groupby(['event', 'group']).mw.agg(['size', 'sum']).round(0).to_dict('index'))
