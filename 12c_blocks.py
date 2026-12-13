#!/usr/bin/env python3
"""
People near plants counted from census blocks and block-group centres of population, beside the tract centres used
everywhere else

A tract centre stands for everyone in the tract, which matters where tracts are large: wind and solar farms stand in large
rural tracts, and people can live within 5 km of a plant whose tract centre lies farther away. Block groups split each
tract into about three parts, and 2020 census blocks (about six million with residents) are small enough to stand for
the homes in them. Block-group centres of population and the internal points of blocks (Census Bureau, 2020) are set
against the plants of the end of 2022, with the same definitions of a plant as 06_tracts.py. Households of a block group
or block are its people times the households per person of its tract.

Output: results/blocks_bands.csv    people and households by distance band to the nearest plant, from blocks, block-group and tract centres
        results/blocks_plants.csv   plants with anyone living within 2 and 5 km, from blocks, block-group and tract centres,
                                        and the share of generation of the plants with nobody within 2 and 5 km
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

# ---- plants with anyone nearby ----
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
