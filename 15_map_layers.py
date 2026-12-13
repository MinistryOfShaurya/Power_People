"""
Layers for the QGIS project (qgis/power_people.qgz)

Writes qgis/power_people.gpkg with four layers, all in EPSG:4326:
    plants          points: plants operating at the end of YEAR, with capacity, fuel group and operator type
    tract_centres   points: one per census tract, with its distance band, price, reported bill and main utility
    counties        polygons: share of households within 5 km of a plant, price, property tax and capacity per resident
    states          polygons: price within 5 km of a plant against beyond 25 km

Run after the other scripts. The project file reads the layers from this one file.
"""
import os
import numpy as np, pandas as pd
import geopandas as gpd
from common import *
from paths import ROOT

QDIR = os.path.join(ROOT, 'qgis'); os.makedirs(QDIR, exist_ok=True)
GPKG = os.path.join(QDIR, 'power_people.gpkg')
if os.path.exists(GPKG): os.remove(GPKG)

# ---- plants ----
P = pd.read_csv(os.path.join(PROC, 'plants.csv'))
keep = ['plant_id', 'plant_name', 'state', 'cap_mw', 'main_group', 'main_fuel', 'owner_type', 'first_open', 'net_gen_mwh']
p = gpd.GeoDataFrame(P[keep], geometry=gpd.points_from_xy(P.lon, P.lat), crs=4326)
p['size_class'] = pd.cut(P.cap_mw, [0, 25, 100, 500, 1e9], labels=['under 25 MW', '25-100 MW', '100-500 MW', '500 MW or more'], right=False).astype(str)
p.to_file(GPKG, layer='plants', driver='GPKG')

# ---- tract centres ----
t = pd.read_parquet(os.path.join(PROC, 'tracts.parquet'))
t = t[t.lat.notna() & t.lon.notna()]
cols = {'geoid': 'geoid', 'state_fips': 'state_fips', 'county_fips': 'county_fips', 'pop': 'people', 'hh': 'households', 'band': 'band', 'd25': 'km_to_plant', 'near_main_group': 'nearest_plant_kind',
        'res_price': 'price_cents_kwh', 'bill_acs': 'bill_usd_year', 'burden_acs_pct': 'bill_over_income_pct', 'utility_name': 'utility', 'kind': 'owner_type', 'med_hh_income': 'median_income',
        'poverty_rate': 'poverty_rate', 'renter_share': 'renter_share', 'pop_density_km2': 'people_per_km2'}
cols = {k: v for k, v in cols.items() if k in t.columns}
c = gpd.GeoDataFrame(t[list(cols)].rename(columns=cols), geometry=gpd.points_from_xy(t.lon, t.lat), crs=4326)
c['band'] = c.band.astype(str)
c.to_file(GPKG, layer='tract_centres', driver='GPKG')

# ---- counties ----
C = boundaries('county', conus=False); C['fips'] = C.GEOID.astype(str).str.zfill(5)
t['near5'] = (t.d25 <= 5) * t.hh
g = t.groupby('county_fips_2020').agg(households=('hh', 'sum'), near5=('near5', 'sum'), km_median=('d25', 'median'))
g['share_within_5km'] = g.near5 / g.households.where(g.households > 0)
F = pd.read_csv(os.path.join(PROC, 'county_finance.csv'), dtype={'fips': str}); F['fips'] = F.fips.str.zfill(5)
C = C[['fips', 'geometry'] + [k for k in ('NAME', 'STUSPS') if k in C.columns]].merge(g[['households', 'share_within_5km', 'km_median']].reset_index().rename(columns={'county_fips_2020': 'fips'}), on='fips', how='left')
C = C.merge(F[['fips', 'res_price', 'bill_acs', 'ptax_pc', 'kw_all', 'cap_mw']].rename(columns={'res_price': 'price_cents_kwh', 'bill_acs': 'bill_usd_year', 'ptax_pc': 'property_tax_per_resident', 'kw_all': 'kw_per_resident'}), on='fips', how='left')
C.to_crs(4326).to_file(GPKG, layer='counties', driver='GPKG')

# ---- states ----
S = boundaries('state', conus=False)
G = pd.read_csv(os.path.join(OUT, 'state_gradient.csv')); G['state_fips'] = G.state_fips.astype(str).str.zfill(2)
S = S[['state_fips', 'geometry'] + [k for k in ('NAME', 'STUSPS') if k in S.columns]].merge(G[['state_fips', 'share_within_5km', 'price_near', 'price_far', 'price_gap_pct', 'bill_gap_pct']], on='state_fips', how='left')
S.to_crs(4326).to_file(GPKG, layer='states', driver='GPKG')

print('layers written to', os.path.relpath(GPKG, ROOT), '| plants', len(p), '| tract centres', len(c))
