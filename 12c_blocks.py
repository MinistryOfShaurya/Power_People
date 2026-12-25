#!/usr/bin/env python3
"""
Count the people near plants from census blocks and from block-group centres, and compare the counts with tract centres.

Tract centres miss people in large rural tracts, where many wind and solar plants are. A block group is about a third of
a tract, and about 6 million of the 2020 blocks have residents.
The plants are those operating at the end of 2022. The script uses ten of the plant definitions of 06_tracts.py. The
number of households is the number of people multiplied by the tract's households per person.

Output:
    results/blocks_bands.csv    people and households in each distance band, counted from blocks, block-group centres and tract centres
    results/blocks_plants.csv   number of plants with residents within 2 and 5 km, and share of generation from plants without residents there
"""
import numpy as np, pandas as pd
from common import *

t = pd.read_parquet(os.path.join(PROC, 'tracts.parquet'), columns=['geoid', 'geoid_2020', 'pop', 'hh', 'lat', 'lon', 'd25', 'd100', 'd500', 'd_fossil', 'd_coal', 'd_gas',
                                                                    'd_nuclear', 'd_hydro', 'd_wind', 'd_solar'])
t = t[t['pop'] > 0]
b = blockgroups(2020)
ratio = (t.hh / t['pop']).groupby(t.geoid_2020.fillna(t.geoid)).first()
r0 = np.average(t.hh / t['pop'], weights=t['pop'])
b['hh'] = b['pop'] * b.tract_geoid.map(ratio).fillna(r0)
blk = blocks2020(); blk['hh'] = blk['pop'] * blk.tract_geoid.map(ratio).fillna(r0)
print('blocks', len(blk), '| people', round(blk['pop'].sum() / 1e6, 1), 'million | block groups', len(b), '| people', round(b['pop'].sum() / 1e6, 1),
      'million | tracts', len(t), '| people', round(t['pop'].sum() / 1e6, 1), 'million')

P = pd.read_csv(os.path.join(PROC, 'plants.csv'))
DEFS = {'d25': ('25 MW or more', P.cap_mw >= 25), 'd100': ('100 MW or more', P.cap_mw >= 100), 'd500': ('500 MW or more', P.cap_mw >= 500),
        'd_fossil': ('fossil', P.mw_fossil >= 25), 'd_coal': ('coal', (P.main_fuel == 'coal') & (P.cap_mw >= 25)),
        'd_gas': ('gas', P.main_fuel.isin(['gas', 'gas_peaker']) & (P.cap_mw >= 25)), 'd_nuclear': ('nuclear', P.mw_nuclear >= 25),
        'd_hydro': ('hydro', P.mw_hydro >= 25), 'd_wind': ('wind', P.mw_wind >= 25), 'd_solar': ('solar', P.mw_solar >= 25)}

rows = []
for k, (lab, m) in DEFS.items():
    p = P[m]; tp = tree(p.lat, p.lon)
    bb, tb = band(nearest_km(tp, b.lat, b.lon)[0][:, 0]).astype(str), band(t[k]).astype(str)
    kb = band(nearest_km(tp, blk.lat, blk.lon)[0][:, 0]).astype(str)
    for x in BAND_LABEL:
        rows.append({'plants': lab, 'band': x, 'people_block_m': blk['pop'][kb == x].sum() / 1e6, 'people_blockgroup_m': b['pop'][bb == x].sum() / 1e6,
                     'people_tract_m': t['pop'][tb == x].sum() / 1e6, 'households_block_m': blk.hh[kb == x].sum() / 1e6,
                     'households_blockgroup_m': b.hh[bb == x].sum() / 1e6, 'households_tract_m': t.hh[tb == x].sum() / 1e6})
B = pd.DataFrame(rows); B.to_csv(os.path.join(OUT, 'blocks_bands.csv'), index=False)

# Plants with residents nearby.
rows = []
btr, ttr, ktr = tree(b.lat, b.lon), tree(t.lat, t.lon), tree(blk.lat, blk.lon)
for k, (lab, m) in list(DEFS.items()) + [('gen', ('25 MW or more, generating in the year', (P.cap_mw >= 25) & (P.net_gen_mwh > 0)))]:
    p = P[m].reset_index(drop=True); g = p.net_gen_mwh.fillna(0).clip(lower=0)
    r = {'plants': lab, 'n': len(p)}
    for km in (2, 5):
        pb = radius_sum(btr, b['pop'], p.lat, p.lon, km); pt = radius_sum(ttr, t['pop'], p.lat, p.lon, km); pk = radius_sum(ktr, blk['pop'], p.lat, p.lon, km)
        hk = radius_sum(ktr, blk.hh, p.lat, p.lon, km)
        for nm, v in [('block', pk), ('blockgroup', pb), ('tract', pt)]:
            r.update({f'with_people_{km}km_{nm}': int((v > 0).sum()), f'share_with_people_{km}km_{nm}': (v > 0).mean(),
                      f'generation_share_nobody_{km}km_{nm}': g[v == 0].sum() / g.sum()})
        r.update({f'households_near_median_{km}km_block': np.median(hk)})
    rows.append(r)
Q = pd.DataFrame(rows); Q.to_csv(os.path.join(OUT, 'blocks_plants.csv'), index=False)
pd.set_option('display.width', 200)
print(B[B.plants.isin(['25 MW or more', 'fossil', 'wind', 'solar'])].round(2).to_string(index=False))
print(Q[['plants', 'n', 'share_with_people_5km_tract', 'share_with_people_5km_blockgroup', 'share_with_people_5km_block', 'generation_share_nobody_5km_tract',
         'generation_share_nobody_5km_block']].round(3).to_string(index=False))
