#!/usr/bin/env python3
"""
What host places get and what they bear

Returns: property tax per resident of all local governments in a county (Censuses of Governments, unit files)
         vs capacity per resident, 2022 + panel of 2012, 2017, 2022
Costs  : PM2.5, NO2, diesel PM at the tract (EJScreen 2024), NOx and SO2 emitted within 10 km (eGRID 2023),
         outage minutes of the utility (EIA-861), by distance band
         with traffic held, hydro / wind / solar plants as negative control

Output: data_processed/county_finance.csv    county: property tax, all taxes, people, capacity by kind
        data_processed/tract_costs.csv       tract: air measures and emissions within 10 km
        results/host_county_taxes.csv        property tax on capacity (per resident, and in levels with people held constant), all counties and without Texas
        results/host_county_groups.csv       counties by capacity per resident: taxes, income, bills
        results/host_county_tax_panel.csv    the same in 2012, 2017, 2022 with county and state-by-year effects
        results/costs_by_band.csv            air, emissions, outages by distance band
        results/costs_gradient.csv           the same vs the >25 km band within states
"""
import glob, zipfile
import numpy as np, pandas as pd
from common import *

t = pd.read_parquet(os.path.join(PROC, 'tracts.parquet'))
P = pd.read_csv(os.path.join(PROC, 'plants.csv'), dtype={'county_fips': str})

# ---- returns: county-area taxes ----
with zipfile.ZipFile(os.path.join(RAW, 'govfinance', '2022_Individual_Unit_File.zip')) as z:
    n = [x for x in z.namelist() if 'FinEstDAT' in x][0]
    F = pd.read_fwf(z.open(n), widths=[12, 3, 12, 4, 1], names=['id', 'item', 'amount', 'year', 'flag'], dtype={'id': str, 'item': str})
F = F[F.id.str[2].isin(list('12345'))]                                  # counties, municipalities, townships, special and school districts
F['fips'] = F.id.str[:2] + F.id.str[3:6]                                # state and county of the unit, as FIPS codes
F['kind'] = np.where(F.item == 'T01', 'property_tax', np.where(F.item.str[0] == 'T', 'other_tax', None))
C = (F.dropna(subset=['kind']).groupby(['fips', 'kind']).amount.sum().unstack(fill_value=0) * 1000).reset_index()       # file is in thousand USD
C['all_taxes'] = C.property_tax + C.other_tax
g = t.groupby('county_fips_2020')
A = pd.DataFrame({'people': g['pop'].sum(), 'households': g.hh.sum(), 'income': g.apply(lambda d: wmean(d.med_hh_income, d.hh), include_groups=False),
                  'home_value': g.apply(lambda d: wmean(d.med_home_value, d.hh), include_groups=False),
                  'density': g.apply(lambda d: d['pop'].sum() / d.aland_km2.sum(), include_groups=False),
                  'bill_acs': g.apply(lambda d: wmean(d.bill_acs, d.elec_charged_hh), include_groups=False),
                  'res_price': g.apply(lambda d: wmean(d.res_price, d.hh), include_groups=False)}).reset_index().rename(columns={'county_fips_2020': 'fips'})
cap = P.groupby('county_fips')[['cap_mw', 'mw_fossil', 'mw_nuclear', 'mw_hydro', 'mw_wind', 'mw_solar']].sum().reset_index().rename(columns={'county_fips': 'fips'})
C = A.merge(C, on='fips', how='left').merge(cap, on='fips', how='left')
for c in ['cap_mw', 'mw_fossil', 'mw_nuclear', 'mw_hydro', 'mw_wind', 'mw_solar']: C[c] = C[c].fillna(0)
C['state'] = C.fips.str[:2]
C = C[C.property_tax.notna() & (C.people > 0)].copy()
C['ptax_pc'] = C.property_tax / C.people; C['tax_pc'] = C.all_taxes / C.people
for c in ['cap_mw', 'mw_fossil', 'mw_nuclear', 'mw_hydro', 'mw_wind', 'mw_solar']: C['kw_' + c.replace('mw_', '').replace('cap_mw', 'all')] = 1000 * C[c] / C.people
C['li'] = np.log(C.income); C['ld'] = np.log(C.density.clip(lower=0.01)); C['lh'] = np.log(C.home_value)
C.to_csv(os.path.join(PROC, 'county_finance.csv'), index=False)

rows = []
KW = ['kw_fossil', 'kw_nuclear', 'kw_hydro', 'kw_wind', 'kw_solar']
D0 = C[C.kw_all <= C.kw_all.quantile(0.995)]                                   # a handful of near-empty counties with large plants set aside
# Texas also run apart: its solar farms sit in Permian Basin oil and gas counties (mineral tax base)
for smp, d in [('all counties', D0), ('without Texas', D0[D0.state != '48'])]:
    for y, yl in [('ptax_pc', 'property tax per resident, USD'), ('tax_pc', 'all local taxes per resident, USD')]:
        for xs, xl in [(['kw_all'], 'all capacity'), (KW, 'by kind')]:
            for ctl, cl in [([], 'state'), (['li', 'ld', 'lh'], 'state, income, density and home value')]:
                if smp != 'all counties' and not ctl: continue
                for w, wl in [(None, 'each county counts once'), ('people', 'weighted by people')]:
                    r = fe_ols(d, y, xs + ctl, fe=['state'], w=w, cluster='state')
                    for x in xs:
                        rows.append({'sample': smp, 'outcome': yl, 'capacity': xl, 'term': x, 'controls': cl, 'weights': wl, 'usd_per_kw': r.loc[x, 'coef'],
                                     'se': r.loc[x, 'se'], 'p': r.loc[x, 'p'], 'counties': r.attrs['n']})
# the same in levels: property tax (USD) on capacity (kW) with people held constant, no ratio to people on either side
D0 = D0.assign(cap_kw=1000 * D0.cap_mw, **{'kwl_' + k[3:]: 1000 * D0['mw_' + k[3:]] for k in KW})
KWL = ['kwl_' + k[3:] for k in KW]
for smp, d in [('all counties', D0), ('without Texas', D0[D0.state != '48'])]:
    for xs, xl in [(['cap_kw'], 'all capacity'), (KWL, 'by kind')]:
        for ctl, cl in [(['people'], 'state and people'), (['people', 'li', 'ld', 'lh'], 'state, people, income, density and home value')]:
            r = fe_ols(d, 'property_tax', xs + ctl, fe=['state'], cluster='state')
            for x in xs:
                rows.append({'sample': smp, 'outcome': 'property tax in levels, USD', 'capacity': xl, 'term': x.replace('cap_kw', 'kw_all').replace('kwl_', 'kw_'), 'controls': cl,
                             'weights': 'each county counts once', 'usd_per_kw': r.loc[x, 'coef'], 'se': r.loc[x, 'se'], 'p': r.loc[x, 'p'], 'counties': r.attrs['n']})
X = pd.DataFrame(rows); X.to_csv(os.path.join(OUT, 'host_county_taxes.csv'), index=False)

C['group'] = np.select([C.kw_all == 0, C.kw_all < 1, C.kw_all < 5, C.kw_all < 20], ['no plant', 'under 1 kW per resident', '1 to 5 kW', '5 to 20 kW'], '20 kW or more')
G = C.groupby('group').apply(lambda d: pd.Series({
    'counties': len(d), 'people_million': d.people.sum() / 1e6, 'capacity_gw': d.cap_mw.sum() / 1e3, 'property_tax_per_resident': d.property_tax.sum() / d.people.sum(),
    'property_tax_per_resident_median': d.ptax_pc.median(), 'all_taxes_per_resident': d.all_taxes.sum() / d.people.sum(), 'income': wmean(d.income, d.households),
    'property_tax_over_income_pct': 100 * (d.property_tax.sum() / d.households.sum()) / wmean(d.income, d.households),
    'bill_acs': wmean(d.bill_acs, d.households), 'res_price': wmean(d.res_price, d.households), 'density_median': d.density.median()}), include_groups=False)
G = G.reindex(['no plant', 'under 1 kW per resident', '1 to 5 kW', '5 to 20 kW', '20 kW or more']).reset_index()
G.to_csv(os.path.join(OUT, 'host_county_groups.csv'), index=False)

# ---- returns over time: same counties in the 2012, 2017, 2022 Censuses of Governments ----
# county effects take out what is fixed about a county, state-by-year effects take out state tax changes
# capacity = operating at end of the year before the census (usual assessment year)
CPI = {2012: 229.594, 2017: 245.120, 2022: 292.655}                     # CPI-U annual average (BLS) -> 2022 USD

def finance(year):
    """County property tax and all taxes of local governments (types 1-5), USD of the year, 2020 county FIPS"""
    z = zipfile.ZipFile(os.path.join(RAW, 'govfinance', f'{year}_Individual_Unit_File.zip'))
    n = [x for x in z.namelist() if 'FinEstDAT' in x][0]
    w = [14, 3, 12, 4, 1] if year == 2012 else [12, 3, 12, 4, 1]       # 2012 file still has the old 14-digit government ID
    F = pd.read_fwf(z.open(n), widths=w, names=['id', 'item', 'amount', 'year', 'flag'], dtype={'id': str, 'item': str})
    if year == 2012:                                                    # old IDs number states and counties alphabetically -> FIPS from the ID file
        g = [x for x in z.namelist() if 'Fin_GID' in x][0]                 # positions 114-115 and 116-118: FIPS state and county of the unit
        G = pd.read_fwf(z.open(g), colspecs=[(0, 14), (113, 115), (115, 118)], names=['id', 'st', 'co'], dtype=str)
        G['fips'] = G.st + G.co
        F = F.merge(G[['id', 'fips']], on='id', how='left')
        F = F[F.id.str[2].isin(list('12345'))]
    else:
        F = F[F.id.str[2].isin(list('12345'))]
        F['fips'] = F.id.str[:2] + F.id.str[3:6]
    F['kind'] = np.select([F.item == 'T01', F.item.str[0] == 'T', F.item == 'U99'], ['property_tax', 'other_tax', 'misc_u99'], None)
    C = (F.dropna(subset=['kind', 'fips']).groupby(['fips', 'kind']).amount.sum().unstack(fill_value=0) * 1000).reset_index()
    for c in ['property_tax', 'other_tax', 'misc_u99']:
        if c not in C: C[c] = 0.0
    C['all_taxes'] = C.property_tax + C.other_tax
    C['year'] = year
    return C

def county_people():
    a = pd.read_csv(os.path.join(RAW, 'govfinance', 'co-est2019-alldata.csv'), encoding='latin-1', dtype={'STATE': str, 'COUNTY': str})
    b = pd.read_csv(os.path.join(RAW, 'govfinance', 'co-est2024-alldata.csv'), encoding='latin-1', dtype={'STATE': str, 'COUNTY': str})
    out = []
    for d, y in [(a, 2012), (a, 2017), (b, 2022)]:
        d = d[d.SUMLEV == 50]
        out.append(pd.DataFrame({'fips': d.STATE + d.COUNTY, 'year': y, 'people': d[f'POPESTIMATE{y}']}))
    return pd.concat(out)

PY = pd.read_parquet(os.path.join(PROC, 'plant_year.parquet'), columns=['plant_id', 'year', 'county_fips', 'cap_mw', 'mw_fossil', 'mw_nuclear', 'mw_hydro', 'mw_wind', 'mw_solar'])
capy = PY[PY.year.isin([2011, 2016, 2021])].groupby(['county_fips', 'year'])[['cap_mw', 'mw_fossil', 'mw_nuclear', 'mw_hydro', 'mw_wind', 'mw_solar']].sum().reset_index()
capy = capy.rename(columns={'county_fips': 'fips'}); capy['year'] += 1
Pn = pd.concat([finance(y) for y in (2012, 2017, 2022)]).merge(county_people(), on=['fips', 'year'], how='inner').merge(capy, on=['fips', 'year'], how='left')
for c in ['cap_mw', 'mw_fossil', 'mw_nuclear', 'mw_hydro', 'mw_wind', 'mw_solar']: Pn[c] = Pn[c].fillna(0)
Pn = Pn[(Pn.people > 0) & (Pn.fips.str[:2] != '09')].copy()          # Connecticut has no county governments and changed its county units in 2022
Pn['state'] = Pn.fips.str[:2]; Pn['state_year'] = Pn.state + '_' + Pn.year.astype(str)
k = Pn.groupby('fips').year.transform('size'); Pn = Pn[k == 3].copy()   # counties present in all three censuses
Pn['ptax_u99'] = Pn.property_tax + Pn.misc_u99                         # payments in lieu of taxes from firms are booked at U99 (T01 = property tax)
for c in ['property_tax', 'all_taxes', 'ptax_u99']: Pn[c + '_real'] = Pn[c] * CPI[2022] / Pn.year.map(CPI)
Pn['ptax_pc'] = Pn.property_tax_real / Pn.people; Pn['tax_pc'] = Pn.all_taxes_real / Pn.people; Pn['lptax_pc'] = np.log(Pn.ptax_pc.clip(lower=1))
Pn['ptax_u99_pc'] = Pn.ptax_u99_real / Pn.people
for c in ['cap_mw', 'mw_fossil', 'mw_nuclear', 'mw_hydro', 'mw_wind', 'mw_solar']: Pn['kw_' + c.replace('mw_', '').replace('cap_mw', 'all')] = 1000 * Pn[c] / Pn.people
top = Pn.groupby('fips').kw_all.max(); Pn = Pn[Pn.fips.map(top) <= top.quantile(0.995)].copy()      # same near-empty counties set aside
rows = []
for smp, d in [('all counties', Pn), ('without Texas', Pn[Pn.state != '48'])]:
    for y, yl, sc in [('ptax_pc', 'property tax per resident, 2022 USD', 1), ('lptax_pc', 'log property tax per resident, per cent', 100),
                      ('ptax_u99_pc', 'property tax and miscellaneous revenue (U99) per resident, 2022 USD', 1), ('tax_pc', 'all local taxes per resident, 2022 USD', 1)]:
        for xs, xl in [(['kw_all'], 'all capacity'), (KW, 'by kind')]:
            for w, wl in [(None, 'each county counts once'), ('people', 'weighted by people')]:
                r = fe_ols(d, y, xs, fe=['fips', 'state_year'], w=w, cluster='state')
                for x in xs:
                    rows.append({'sample': smp, 'outcome': yl, 'capacity': xl, 'term': x, 'weights': wl, 'coef': sc * r.loc[x, 'coef'], 'se': sc * r.loc[x, 'se'],
                                 'p': r.loc[x, 'p'], 'counties': d.fips.nunique(), 'county_years': r.attrs['n'],
                                 'counties_with_change': int((d.groupby('fips')[x].nunique() > 1).sum())})
Pn = Pn.assign(cap_kw=1000 * Pn.cap_mw, **{'kwl_' + k[3:]: 1000 * Pn['mw_' + k[3:]] for k in KW})
for smp, d in [('all counties', Pn), ('without Texas', Pn[Pn.state != '48'])]:            # levels, people held constant
    for xs, xl in [(['cap_kw'], 'all capacity'), (KWL, 'by kind')]:
        r = fe_ols(d, 'property_tax_real', xs + ['people'], fe=['fips', 'state_year'], cluster='state')
        for x in xs:
            rows.append({'sample': smp, 'outcome': 'property tax in levels with people held constant, 2022 USD', 'capacity': xl,
                         'term': x.replace('cap_kw', 'kw_all').replace('kwl_', 'kw_'), 'weights': 'each county counts once', 'coef': r.loc[x, 'coef'], 'se': r.loc[x, 'se'],
                         'p': r.loc[x, 'p'], 'counties': d.fips.nunique(), 'county_years': r.attrs['n'], 'counties_with_change': int((d.groupby('fips')[x].nunique() > 1).sum())})
XP = pd.DataFrame(rows); XP.to_csv(os.path.join(OUT, 'host_county_tax_panel.csv'), index=False)

# ---- costs: air at the tract, emissions nearby, outages ----
f = glob.glob(os.path.join(RAW, 'ejscreen', '*Tract*.csv.zip'))[0]
with zipfile.ZipFile(f) as z:
    E = pd.read_csv(z.open(z.namelist()[0]), usecols=['ID', 'PM25', 'NO2', 'DSLPM', 'OZONE', 'RSEI_AIR', 'PTRAF'], dtype={'ID': str})
E = E.rename(columns={'ID': 'geoid', 'PM25': 'pm25', 'NO2': 'no2', 'DSLPM': 'diesel_pm', 'OZONE': 'ozone', 'RSEI_AIR': 'toxic_air', 'PTRAF': 'traffic'}).drop_duplicates('geoid').set_index('geoid')
for c in E.columns: t[c] = t.geoid.map(E[c]).fillna(t.geoid_2020.map(E[c]))
f = glob.glob(os.path.join(RAW, 'egrid', 'egrid*_data*.xlsx'))[0]
sheet = [s for s in pd.ExcelFile(f).sheet_names if s.startswith('PLNT')][0]
Eg = pd.read_excel(f, sheet_name=sheet, header=1, usecols=['ORISPL', 'LAT', 'LON', 'PLNOXAN', 'PLSO2AN', 'PLCO2AN'])
Eg = Eg.dropna(subset=['LAT', 'LON']); Eg['tons'] = Eg.PLNOXAN.fillna(0).clip(lower=0) + Eg.PLSO2AN.fillna(0).clip(lower=0)
tr = tree(Eg.LAT, Eg.LON)
t['nox_so2_tons_10km'] = radius_sum(tr, Eg.tons, t.lat, t.lon, 10).round(1)
t['co2_kt_10km'] = (radius_sum(tr, Eg.PLCO2AN.fillna(0).clip(lower=0), t.lat, t.lon, 10) / 1e3).round(1)
t[['geoid', 'pm25', 'no2', 'diesel_pm', 'ozone', 'toxic_air', 'traffic', 'nox_so2_tons_10km', 'co2_kt_10km']].to_csv(os.path.join(PROC, 'tract_costs.csv'), index=False)

MEAS = {'pm25': 'fine particles, ug/m3', 'no2': 'nitrogen dioxide, ppb', 'diesel_pm': 'diesel particles, ug/m3', 'ozone': 'ozone, ppb',
        'nox_so2_tons_10km': 'NOx and SO2 emitted within 10 km, tons a year', 'saidi_no_med': 'SAIDI, minutes a year, major events left out',
        'saidi_all': 'SAIDI, minutes a year, all events'}
t['state'] = t.state_fips; t['ld'] = np.log(t.pop_density_km2.clip(lower=0.1)); t['li'] = np.log(t.med_hh_income)
t['lt'] = np.log1p(t.traffic)                                    # EJScreen traffic proximity = daily vehicles on nearby major roads / distance
# negative control: hydro, wind, solar (burn nothing), all and in tracts with no fossil plant within 10 km
t['d_clean'] = t[['d_hydro', 'd_wind', 'd_solar']].min(axis=1)
rows, grad = [], []
for col, lab in [('d25', '25 MW or more'), ('d_fossil', 'fossil'), ('d_clean', 'hydro, wind and solar'), ('d_clean_far', 'hydro, wind and solar; no fossil plant within 10 km')]:
    if col == 'd_clean_far': t[col] = t.d_clean.where(t.d_fossil > 10)
    b = band(t[col]).astype(str)
    for k in BAND_LABEL:
        d = t[b == k]
        rows.append({'plants': lab, 'band': k, **{m: wmean(d[m], d['pop']) for m in MEAS}})
    D = pd.DataFrame({'b_' + k: (b == k).astype(float) for k in BAND_LABEL[:-1]}, index=t.index)
    for m, ml in MEAS.items():
        for ctl, cl in [([], 'state'), (['ld', 'li'], 'state, density and income'), (['ld', 'li', 'lt'], 'state, density, income and traffic')]:
            d = pd.concat([t[[m, 'pop', 'state', 'county_fips', 'ld', 'li', 'lt']], D], axis=1)[t[col].notna()]
            r = fe_ols(d, m, list(D.columns) + ctl, fe=['state'], w='pop', cluster='state')
            for k in BAND_LABEL[:-1]:
                grad.append({'plants': lab, 'measure': ml, 'controls': cl, 'band': k, 'coef': r.loc['b_' + k, 'coef'], 'se': r.loc['b_' + k, 'se'], 'p': r.loc['b_' + k, 'p'],
                             'mean_beyond_25km': wmean(t[m][b == BAND_LABEL[-1]], t['pop'][b == BAND_LABEL[-1]]), 'n': r.attrs['n']})
pd.DataFrame(rows).rename(columns=MEAS).to_csv(os.path.join(OUT, 'costs_by_band.csv'), index=False)
Gr = pd.DataFrame(grad); Gr.to_csv(os.path.join(OUT, 'costs_gradient.csv'), index=False)

print('counties', len(C), '| property tax, USD billion', round(C.property_tax.sum() / 1e9, 1), '| per resident', round(C.property_tax.sum() / C.people.sum()))
print(X[(X.controls != 'state') & (X.outcome.str.startswith('property'))].drop(columns='outcome').round(3).to_string(index=False))
print(G.round(2).to_string(index=False))
print(XP[(XP.capacity == 'all capacity')].drop(columns=['capacity', 'term']).round(3).to_string(index=False))
print(pd.DataFrame(rows).round(2).to_string(index=False))
print(Gr[(Gr.measure.str.startswith('nitrogen')) & (Gr.controls != 'state') & (Gr.band == '0-2 km')][['plants', 'controls', 'coef', 'se', 'mean_beyond_25km']].round(3).to_string(index=False))
