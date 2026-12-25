#!/usr/bin/env python3
"""
Tract table from the ACS 2019-2023, with population, income, housing and reported electricity cost (table B25132).

The script adds the land area and the 2020 population-weighted centre of each tract. Tracts in Connecticut are matched
to their 2020 GEOID, because planning regions replaced the state's counties in 2022.

Output: data_processed/tract_acs.csv
"""
import os, sys, zipfile
import numpy as np, pandas as pd

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from paths import RAW, PROC
ACS = os.path.join(RAW, 'acs2023'); CEN = os.path.join(RAW, 'census')
TABLES = ['b01003', 'b19013', 'b17001', 'b03002', 'b15003', 'b25077', 'b25132', 'b25133', 'b25040', 'b25024', 'b25003',
          'b25034', 'b25010', 'b25018', 'b19001', 'b25002']


def table(t):
    """Read one ACS table and keep the rows for census tracts."""
    f = os.path.join(ACS, f'acsdt5y2023-{t}.dat')
    if not os.path.exists(f):
        print('missing', f); return None
    d = pd.read_csv(f, sep='|', dtype=str)
    d = d[d.GEO_ID.str.startswith('1400000US', na=False)]
    num = d.columns.drop('GEO_ID')
    d[num] = d[num].apply(pd.to_numeric, errors='coerce')
    return d.set_index('GEO_ID')


def gaz(name):
    """Read a Census Gazetteer file from its zip file."""
    with zipfile.ZipFile(os.path.join(CEN, name)) as z:
        g = pd.read_csv(z.open([n for n in z.namelist() if n.endswith('.txt')][0]), sep='\t', dtype=str, encoding='latin1')
    g.columns = g.columns.str.strip()
    return g.apply(lambda s: s.str.strip())


T = {t: table(t) for t in TABLES}
d = pd.concat([v for v in T.values() if v is not None], axis=1)
# If a table is missing, its columns are filled with missing values.
E = lambda c: d[c] if c in d else pd.Series(np.nan, index=d.index)
share = lambda a, b: (a / b.where(b > 0)).round(5)
# Negative medians are ACS codes for missing or suppressed values, so they are dropped.
med = lambda c: E(c).where(E(c) >= 0)

o = pd.DataFrame(index=d.index)
o['geoid'] = d.index.str.split('US').str[1]
o['pop'] = E('B01003_E001')
o['med_hh_income'] = med('B19013_E001'); o['med_hh_income_moe'] = med('B19013_M001')
o['med_home_value'] = med('B25077_E001')
o['poverty_rate'] = share(E('B17001_E002'), E('B17001_E001'))
o['nh_white_share'] = share(E('B03002_E003'), E('B03002_E001'))
o['nh_black_share'] = share(E('B03002_E004'), E('B03002_E001'))
o['hispanic_share'] = share(E('B03002_E012'), E('B03002_E001'))
o['ba_plus_share'] = share(sum(E(f'B15003_E{i:03d}') for i in range(22, 26)), E('B15003_E001'))
# Housing.
o['housing_units'] = E('B25002_E001'); o['households'] = E('B25003_E001')
o['renter_share'] = share(E('B25003_E003'), E('B25003_E001'))
o['elec_heat_share'] = share(E('B25040_E004'), E('B25040_E001'))
o['gas_heat_share'] = share(E('B25040_E002'), E('B25040_E001'))
o['detached_share'] = share(E('B25024_E002'), E('B25024_E001'))
o['mobile_home_share'] = share(E('B25024_E010'), E('B25024_E001'))
o['multi5_share'] = share(sum(E(f'B25024_E{i:03d}') for i in range(6, 10)), E('B25024_E001'))
# Lines 7-11 of the table are homes built in 1979 or earlier.
o['built_pre1980_share'] = share(sum(E(f'B25034_E{i:03d}') for i in range(7, 12)), E('B25034_E001'))
o['built_2000on_share'] = share(sum(E(f'B25034_E{i:03d}') for i in range(2, 5)), E('B25034_E001'))
o['hh_size'] = med('B25010_E001'); o['med_rooms'] = med('B25018_E001')
o['inc_lt35k_share'] = share(sum(E(f'B19001_E{i:03d}') for i in range(2, 8)), E('B19001_E001'))
o['inc_ge100k_share'] = share(sum(E(f'B19001_E{i:03d}') for i in range(14, 18)), E('B19001_E001'))
# Mean monthly electricity cost reported by households. Each band is set to its midpoint, and the open top
# band is set to $325.
MID = {4: 25, 5: 75, 6: 125, 7: 175, 8: 225, 9: 325}
ch = E('B25132_E003')
o['elec_charged_hh'] = ch; o['elec_not_charged_share'] = share(E('B25132_E002'), E('B25132_E001'))
o['elec_cost_month'] = (sum(E(f'B25132_E{i:03d}') * m for i, m in MID.items()) / ch.where(ch > 0)).round(2)
o['elec_cost_ge200_share'] = share(E('B25132_E008') + E('B25132_E009'), ch)
o['elec_cost_ge250_share'] = share(E('B25132_E009'), ch)
o['elec_cost_lt100_share'] = share(E('B25132_E004') + E('B25132_E005'), ch)
for i in range(4, 10): o[f'elec_band{i - 3}'] = E(f'B25132_E{i:03d}')
gch = E('B25133_E003')
o['gas_charged_share'] = share(gch, E('B25133_E001'))
# The gas bands are narrower. The open top band ($150 or more) is set to $225.
GMID = {4: 12.5, 5: 37.5, 6: 62.5, 7: 87.5, 8: 125, 9: 225}
o['gas_cost_month'] = (sum(E(f'B25133_E{i:03d}') * m for i, m in GMID.items()) / gch.where(gch > 0)).round(2)
o = o.reset_index(drop=True)
o.insert(1, 'state_fips', o.geoid.str[:2]); o.insert(2, 'county_fips', o.geoid.str[:5])

# Land area and internal point of each tract.
g = gaz('2023_Gaz_tracts_national.zip').rename(columns={'GEOID': 'geoid'})
o = o.merge(g[['geoid', 'ALAND', 'INTPTLAT', 'INTPTLONG']], on='geoid', how='left')
o['aland_km2'] = o.ALAND.astype(float) / 1e6; o['intpt_lat'] = o.INTPTLAT.astype(float); o['intpt_lon'] = o.INTPTLONG.astype(float)
o['pop_density_km2'] = (o['pop'] / o.aland_km2.where(o.aland_km2 > 0)).round(3)
o = o.drop(columns=['ALAND', 'INTPTLAT', 'INTPTLONG'])

# 2020 GEOID of each tract. It equals the 2023 GEOID except in Connecticut, whose counties were replaced by
# planning regions in 2022.
o['geoid_2020'] = o.geoid.where(o.state_fips != '09')
a = gaz('2020_Gaz_tracts_national.zip'); a = a[a.GEOID.str[:2] == '09'].copy()
a['tr'] = a.GEOID.str[5:]; a['lat'] = a.INTPTLAT.astype(float); a['lon'] = a.INTPTLONG.astype(float)
# In Connecticut, match each tract to the nearest 2020 tract with the same tract number, up to 5 km away.
for i, r in o[o.state_fips == '09'].iterrows():
    c = a[a.tr == r.geoid[5:]]
    if c.empty or not np.isfinite(r.intpt_lat): continue
    dk = 6371.0 * np.hypot(np.radians(c.lat - r.intpt_lat), np.radians(c.lon - r.intpt_lon) * np.cos(np.radians(r.intpt_lat)))
    if dk.min() <= 5.0: o.at[i, 'geoid_2020'] = c.at[dk.idxmin(), 'GEOID']

cp = pd.read_csv(os.path.join(CEN, 'CenPop2020_Mean_TR.txt'), dtype=str, encoding='utf-8-sig')
cp['geoid_2020'] = cp.STATEFP + cp.COUNTYFP + cp.TRACTCE
cp['pop2020'] = cp.POPULATION.astype(float); cp['lat'] = cp.LATITUDE.astype(float); cp['lon'] = cp.LONGITUDE.astype(float)
o = o.merge(cp[['geoid_2020', 'pop2020', 'lat', 'lon']], on='geoid_2020', how='left')
# Tracts without a 2020 centre of population (nobody lived there) use the internal point.
o['lat'] = o.lat.fillna(o.intpt_lat); o['lon'] = o.lon.fillna(o.intpt_lon)
o['county_fips_2020'] = o.geoid_2020.str[:5]

o.to_csv(os.path.join(PROC, 'tract_acs.csv'), index=False)
print('tracts', len(o), '| with centre', int(o.lat.notna().sum()), '| with 2020 GEOID', int(o.geoid_2020.notna().sum()),
      '| with electricity cost', int(o.elec_cost_month.notna().sum()))
print(o[['pop', 'med_hh_income', 'elec_cost_month', 'elec_heat_share', 'detached_share', 'renter_share']].describe().T.round(3))
