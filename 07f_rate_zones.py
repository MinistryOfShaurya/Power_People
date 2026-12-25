#!/usr/bin/env python3
"""
Test whether tracts near a plant are in cheaper price zones of their own utility.

The test uses the six utilities whose standard residential rate differed by zone in 2022 (URDB, 07e_rate_schedules.py).
The zone of each tract comes from data_processed/rate_zones/zone_crosswalk_*.csv. These files were built by hand from
the tariff of each utility (see data_processed/README.md).
The zone price is the URDB standard bill at 900 kWh per month divided by 900.

Output:
    results/zone_prices.csv      price and number of households in each zone
    results/zone_near_far.csv    mean zone price of households within 2 km, within 5 km and beyond 5 km, by utility
    results/zone_gradients.csv   log zone price by distance band, with utility effects (or utility-by-county effects) and standard
                                 errors clustered by county
"""
import re
import numpy as np, pandas as pd
from common import *

SHORT = {13573: 'Niagara Mohawk (NY)', 56697: 'Ameren Illinois', 14328: 'PG&E (CA)', 16609: 'SDG&E (CA)', 11208: 'LADWP (CA)', 18429: 'Tacoma Power (WA)'}
FILES = {13573: 'nimo', 56697: 'ameren_il', 14328: 'pge', 16609: 'sdge', 11208: 'ladwp', 18429: 'tacoma'}
ROMAN = {'1': 'I', '2': 'II', '3': 'III'}


def zone_of(eid, name):
    """Return the zone in the name of a URDB schedule, written as in the crosswalk files."""
    n = str(name)
    if eid == 13573: m = re.match(r'SC1- Zone ([A-F])$', n); return m.group(1) if m else None
    if eid == 56697: m = re.search(r'Zone\s*(\d)', n); return ROMAN[m.group(1)] if m else None
    if eid == 14328: m = re.search(r'^E-1 .*Baseline Region ([A-Z])$', n); return m.group(1) if m else None
    # The low-income schedules (DR-LI) are left out.
    if eid == 16609: m = re.match(r'DR - (\w+) Baseline Region$', n); return m.group(1) if m else None
    # Use the schedules whose kWh range includes 900 kWh.
    if eid == 11208:
        if 'Zone 1 (350 - 1050 kWh)' in n: return 'Zone 1'
        if 'Zone 2 (500 - 1500 kWh)' in n: return 'Zone 2'
        return None
    if eid == 18429:
        m = re.search(r'City of (.+)$', n)
        return m.group(1).strip() if m else ('Other (standard A-1)' if n.strip() == 'Residential Service - Schedule A-1' else None)
    return None


S = pd.read_csv(os.path.join(OUT, 'urdb_zone_schedules.csv'))
S['zone'] = [zone_of(e, n) for e, n in zip(S.eiaid, S.name)]
ZP = (S.dropna(subset=['zone']).groupby(['eiaid', 'zone'])
      .agg(schedule=('name', 'first'), price_900=('price_900', 'first'), price_600=('price_600', 'first')).reset_index().rename(columns={'eiaid': 'utility_id_eia'}))

t = pd.read_parquet(os.path.join(PROC, 'tracts.parquet'))
t = t[t.res_price.notna() & (t.hh > 0)].copy()
BB = pd.read_parquet(os.path.join(PROC, 'tract_block_bands.parquet')).set_index('geoid')
cen = band(t.d25).astype(str)
for k in BAND_LABEL: t['s_' + k] = t.geoid.map(BB[f'd25_{k}']).fillna((cen == k).astype(float))
t['s5'] = t['s_0-2 km'] + t['s_2-5 km']
t['ld'] = np.log(t.pop_density_km2.clip(lower=0.1)); t['li'] = np.log(t.med_hh_income)

X = pd.concat([pd.read_csv(os.path.join(PROC, 'rate_zones', f'zone_crosswalk_{f}.csv'), dtype={'geoid': str})
               .sort_values('share', ascending=False).drop_duplicates('geoid').assign(utility_id_eia=eid) for eid, f in FILES.items()], ignore_index=True)
D = t.merge(X[['geoid', 'utility_id_eia', 'zone', 'share']], on=['geoid', 'utility_id_eia'], how='inner')
D = D.merge(ZP[['utility_id_eia', 'zone', 'price_900', 'price_600']], on=['utility_id_eia', 'zone'], how='left')
D['utility'] = D.utility_id_eia.map(SHORT)
print('tracts with a zone', len(D), '| with a zone price', int(D.price_900.notna().sum()))
D = D[D.price_900.notna()].copy(); D['lz'] = np.log(D.price_900); D['lz6'] = np.log(D.price_600)

# 1. Price of each zone and the households that live in it.
Z = (D.assign(h2=D.hh * D['s_0-2 km'], h5=D.hh * D.s5).groupby(['utility', 'zone'])
     .agg(price_900=('price_900', 'first'), price_600=('price_600', 'first'), tracts=('geoid', 'size'), households=('hh', 'sum'),
          households_within_2km=('h2', 'sum'), households_within_5km=('h5', 'sum')).reset_index())
Z['share_of_households'] = Z.households / Z.groupby('utility').households.transform('sum')
Z['share_of_households_within_5km'] = Z.households_within_5km / Z.groupby('utility').households_within_5km.transform('sum')
Z.to_csv(os.path.join(OUT, 'zone_prices.csv'), index=False)

# 2. Within each utility: zone price of households near plants and of households farther away.
rows = []
for u, d in D.groupby('utility'):
    p2, p5, pr = wmean(d.price_900, d.hh * d['s_0-2 km']), wmean(d.price_900, d.hh * d.s5), wmean(d.price_900, d.hh * (1 - d.s5))
    rows.append({'utility': u, 'zones': d.zone.nunique(), 'tracts': len(d), 'households': d.hh.sum(), 'households_within_5km': (d.hh * d.s5).sum(),
                 'zone_price_min': d.price_900.min(), 'zone_price_max': d.price_900.max(), 'zone_spread_pct': 100 * (d.price_900.max() / d.price_900.min() - 1),
                 'price_within_2km': p2, 'price_within_5km': p5, 'price_beyond_5km': pr,
                 'within_5km_vs_beyond_5km_pct': 100 * (p5 / pr - 1), 'within_2km_vs_beyond_5km_pct': 100 * (p2 / pr - 1)})
NF = pd.DataFrame(rows)
NF['share_of_us_households_within_5km'] = NF.households_within_5km / (t.hh * t.s5).sum()
NF.to_csv(os.path.join(OUT, 'zone_near_far.csv'), index=False)

# 3. Log zone price by distance band.
NEAR = BAND_LABEL[:-1]; XS = ['s_' + k for k in NEAR]
D['uc'] = D.utility_id_eia.astype(str) + '_' + D.county_fips
GR = []


def grad(d, y, fe, lab, ctrl=('ld', 'li')):
    """Regress the log zone price on the band shares and the controls, and store the result for each band."""
    d = d.dropna(subset=[y, 'hh', fe] + list(ctrl) + XS)
    r = fe_ols(d, y, XS + list(ctrl), fe=[fe], w='hh', cluster='county_fips')
    for k in NEAR:
        GR.append({'sample': lab, 'outcome': {'lz': 'zone price at 900 kWh', 'lz6': 'zone price at 600 kWh'}[y], 'fixed_effects': fe,
                   'controls': '+'.join(ctrl) or 'none', 'band': k, 'coef': 100 * r.loc['s_' + k, 'coef'], 'se': 100 * r.loc['s_' + k, 'se'],
                   'p': r.loc['s_' + k, 'p'], 'n': r.attrs['n'], 'clusters': r.attrs['clusters']})


for y in ['lz', 'lz6']:
    grad(D, y, 'utility_id_eia', 'six utilities', ctrl=())
    grad(D, y, 'utility_id_eia', 'six utilities')
    grad(D, y, 'uc', 'six utilities, within county')
for eid, u in SHORT.items():
    d = D[D.utility_id_eia == eid]
    if d.zone.nunique() > 1 and d.county_fips.nunique() > 5: grad(d, 'lz', 'utility_id_eia', u)
pd.DataFrame(GR).to_csv(os.path.join(OUT, 'zone_gradients.csv'), index=False)
print(NF[['utility', 'zones', 'within_5km_vs_beyond_5km_pct']].round(2).to_string(index=False))
print('these utilities hold %.1f%% of US households within 5 km of a plant' % (100 * NF.share_of_us_households_within_5km.sum()))
