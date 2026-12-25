#!/usr/bin/env python3
"""
Share of each tract's residents in each distance band, calculated from the 2020 census blocks.

Distance is measured from the internal point of each block to the nearest plant, under the same 13 definitions of a
plant as in 06_tracts.py.
The share is the population of the tract's blocks in the band divided by the population of all its blocks. This is more
exact than the tract centre, which gives every home in the tract the same distance.
The number of households near a plant is the block population multiplied by the tract's households per person.

Output:
    data_processed/tract_block_bands.parquet   for each tract, the share of residents in each band under each definition of a plant, and the mean distance
    data_processed/plant_blocks.csv            for each plant of 25 MW or more, the people and households within 2, 5 and 10 km
"""
import numpy as np, pandas as pd
from common import *

t = pd.read_parquet(os.path.join(PROC, 'tracts.parquet'), columns=['geoid', 'geoid_2020', 'pop', 'hh', 'd25'])
t['key'] = t.geoid_2020.fillna(t.geoid)                          # the block files use the 2020 tract codes
b = blocks2020()
P = pd.read_csv(os.path.join(PROC, 'plants.csv'))
DEFS = {'d25': P.cap_mw >= 25, 'd1': P.cap_mw >= 1, 'd100': P.cap_mw >= 100, 'd500': P.cap_mw >= 500,
        'd_fossil': P.mw_fossil >= 25, 'd_coal': (P.main_fuel == 'coal') & (P.cap_mw >= 25),
        'd_gas': P.main_fuel.isin(['gas', 'gas_peaker']) & (P.cap_mw >= 25), 'd_nuclear': P.mw_nuclear >= 25, 'd_hydro': P.mw_hydro >= 25,
        'd_wind': P.mw_wind >= 25, 'd_solar': P.mw_solar >= 25,
        'd_utility': (P.owner_type == 'utility') & (P.cap_mw >= 25), 'd_ipp': (P.owner_type == 'ipp') & (P.cap_mw >= 25)}

out = pd.DataFrame(index=pd.Index(sorted(b.tract_geoid.unique()), name='key'))
out['block_people'] = b.groupby('tract_geoid')['pop'].sum(); out['blocks'] = b.groupby('tract_geoid').size()
# For each definition of a plant, find the distance of every block and add up the residents of each tract by
# band.
for k, m in DEFS.items():
    p = P[m]; d = nearest_km(tree(p.lat, p.lon), b.lat, b.lon)[0][:, 0]
    bb = band(d).astype(str)
    s = (b['pop'].groupby([b.tract_geoid, bb]).sum().unstack(fill_value=0).reindex(columns=BAND_LABEL, fill_value=0)).div(out.block_people, axis=0)
    for x in BAND_LABEL: out[f'{k}_{x}'] = s[x]
    # Mean distance of the tract's residents.
    out[k + '_block_km'] = (b['pop'] * d).groupby(b.tract_geoid).sum() / out.block_people
    if k == 'd25': b['d25'] = d
T = t[['geoid', 'key']].merge(out.reset_index(), on='key', how='left').drop(columns='key')
T.to_parquet(os.path.join(PROC, 'tract_block_bands.parquet'), index=False)

# People and households around each plant.
ratio = (t.hh / t['pop']).where(t['pop'] > 0).groupby(t.key).first(); r0 = t.hh.sum() / t['pop'].sum()
b['hh'] = b['pop'] * b.tract_geoid.map(ratio).fillna(r0)
p = P[P.cap_mw >= 25].reset_index(drop=True); tr = tree(b.lat, b.lon)
Q = p[['plant_id', 'cap_mw', 'main_group', 'net_gen_mwh']].copy()
for r in (2, 5, 10):
    Q[f'people_{r}km'] = radius_sum(tr, b['pop'], p.lat, p.lon, r).round(0); Q[f'households_{r}km'] = radius_sum(tr, b.hh, p.lat, p.lon, r).round(1)
Q.to_csv(os.path.join(PROC, 'plant_blocks.csv'), index=False)

w = t.set_index('geoid')['pop'].reindex(T.geoid).to_numpy()
print('blocks', len(b), '| tracts matched', int(T.block_people.notna().sum()), 'of', len(T))
print('people by band, blocks (%):', {x: round(100 * np.nansum(T[f'd25_{x}'] * w) / w[T.block_people.notna().to_numpy()].sum(), 1) for x in BAND_LABEL})
print('people by band, tract centres (%):', (100 * t.groupby(band(t.d25).astype(str))['pop'].sum() / t['pop'].sum()).round(1).reindex(BAND_LABEL).to_dict())
print('plants of 25 MW or more with nobody within 5 km:', int((Q.people_5km == 0).sum()), 'of', len(Q))
