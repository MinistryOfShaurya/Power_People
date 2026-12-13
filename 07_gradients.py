#!/usr/bin/env python3
"""
What households near power plants pay: prices, bills and burden by distance band

Bands run from the tract's centre of population to the nearest plant of 25 MW or more (0-2, 2-5, 5-10, 10-25, >25 km).
Every regression has the >25 km band as the reference and reports the other four bands in percent (log outcomes) or in
percentage points (burden). Prices are weighted by households and clustered by utility; bills by households that pay
for electricity and clustered by county.

Output: results/band_profile.csv          who lives in each band and what they pay, for 13 definitions of a plant
        results/price_gradient.csv        log price on the bands, by specification and by definition of a plant
        results/county_price_spread.csv   counties where tract prices differ, which carry the county specifications
        results/bill_gradient.csv         log bill (ACS B25132), utility bill and use on the bands
        results/burden_gradient.csv       electricity burden (ACS, LEAD all households, LEAD low income) on the bands
        results/burden_by_income.csv      LEAD bill and burden by income band and distance band
        results/gap_decomposition.csv     raw price gap near/far split between states, between owners and within
        results/state_gradient.csv        price within 5 km against beyond 25 km, state by state
        results/own_utility_gradient.csv  price by distance to the nearest plant that the tract's own utility runs
        results/gradient_by_year.csv      the price gap near/far in every year from 2001, with the plants operating in that year
        results/poverty_near_plants.csv   income and poverty within 5 km of a plant, and income of host counties, against the rest of the state
        results/poverty_by_state.csv      the same state by state, with the share of capacity in the poorer half of the state's counties
                                          and in counties poorer than the county of the state's median household
        results/choice_variance.csv       spread of the tract price within states, with and without the imputed energy price of
                                          retail-supplier customers, in states with and without retail choice
Every band coefficient carries mde_80, the smallest difference the regression would detect at the 5% level four times
in five (2.8 standard errors).
"""
import numpy as np, pandas as pd
from common import *

t = pd.read_parquet(os.path.join(PROC, 'tracts.parquet'))
t = t[t.res_price.notna() & (t.hh > 0)].copy()
t['state'] = t.state_fips
for c in ['burden_acs_pct', 'lead_elec_burden_pct', 'lead_low_elec_burden_pct']: t[c] = t[c].where(t[c].between(0, 50))   # a few tracts with almost no income
Zp = pd.read_csv(os.path.join(PROC, 'tract_price_zip.csv'), dtype={'geoid': str}).set_index('geoid')
t['res_price_zip'] = t.geoid.map(Zp.res_price_zip)
t['lp'] = np.log(t.res_price); t['lcp'] = np.log(t.county_res_price); t['lpb'] = np.log(t.res_price_bundled)
t['ld'] = np.log(t.pop_density_km2.clip(lower=0.1)); t['li'] = np.log(t.med_hh_income)
t['lb'] = np.log(t.bill_acs.where(t.bill_acs > 0)); t['lub'] = np.log(t.res_bill); t['lu'] = np.log(t.res_use)
t['llb'] = np.log(t.lead_elec_per_hh.where(t.lead_elec_per_hh > 0))
t['wb'] = t.elec_charged_hh.where(t.elec_charged_hh > 0)
t['nonwhite_share'] = 1 - t.nh_white_share
DEFS = {'d25': '25 MW or more', 'd1': '1 MW or more', 'd100': '100 MW or more', 'd500': '500 MW or more', 'd_fossil': 'fossil', 'd_coal': 'coal',
        'd_gas': 'gas', 'd_nuclear': 'nuclear', 'd_hydro': 'hydro', 'd_wind': 'wind', 'd_solar': 'solar', 'd_utility': 'run by a utility',
        'd_ipp': 'run by an independent producer'}
NEAR = BAND_LABEL[:-1]
CTRL = ['ld', 'li']
HOUSE = ['elec_heat_share', 'detached_share', 'mobile_home_share', 'multi5_share', 'built_pre1980_share', 'renter_share', 'med_rooms', 'hh_size', 'hdd', 'cdd']


def dummies(d, col):
    b = band(d[col]).astype(str)
    return pd.DataFrame({'b_' + k: (b == k).astype(float) for k in NEAR}, index=d.index)


def gradient(d, y, col='d25', fe=(), x=(), w='hh', cluster='utility_id_eia', scale=100.0, **tag):
    """Band coefficients of y against the >25 km band, one row per band."""
    D = dummies(d, col); xs = list(D.columns) + list(x)
    d = pd.concat([d.drop(columns=[c for c in D.columns if c in d]), D], axis=1).dropna(subset=[y, w, cluster] + xs + list(fe))
    r = fe_ols(d, y, xs, fe=list(fe), w=w, cluster=cluster)
    o = pd.DataFrame({'band': NEAR, 'coef': [scale * r.loc['b_' + k, 'coef'] for k in NEAR], 'se': [scale * r.loc['b_' + k, 'se'] for k in NEAR],
                      'p': [r.loc['b_' + k, 'p'] for k in NEAR], 'n': r.attrs['n'], 'clusters': r.attrs['clusters']})
    o['mde_80'] = 2.8 * o.se
    for k, v in tag.items(): o[k] = v
    return o


# ---- 1. who lives in each band and what they pay ----
MEANS_POP = ['med_hh_income', 'poverty_rate', 'nonwhite_share', 'nh_black_share', 'hispanic_share', 'ba_plus_share']
MEANS_HH = ['res_price', 'county_res_price', 'res_bill', 'res_use', 'bill_acs', 'burden_acs_pct', 'lead_elec_per_hh', 'lead_elec_burden_pct',
            'lead_low_elec_burden_pct', 'lead_low_income_share', 'renter_share', 'elec_heat_share', 'detached_share', 'mobile_home_share',
            'coop_share', 'public_share', 'iou_share', 'rep_share', 'near_same_utility', 'near_run_by_own_utility', 'saidi_no_med',
            'elec_not_charged_share', 'elec_cost_lt100_share', 'elec_cost_ge250_share', 'choice_state']
rows = []
for col, lab in DEFS.items():
    b = band(t[col]).astype(str)
    for k in BAND_LABEL:
        d = t[b == k]
        r = {'plants': lab, 'band': k, 'tracts': len(d), 'people': d['pop'].sum(), 'households': d.hh.sum(),
             'people_share': d['pop'].sum() / t['pop'].sum(), 'density_median': wmedian(d.pop_density_km2, d['pop']),
             'distance_median_km': wmedian(d[col], d['pop']), 'tract_area_median_km2': wmedian(d.aland_km2, d.hh)}
        for c in MEANS_POP: r[c] = wmean(d[c], d['pop'])
        for c in MEANS_HH: r[c] = wmean(d[c], d.hh)
        rows.append(r)
    rows.append({'plants': lab, 'band': 'all', 'tracts': len(t), 'people': t['pop'].sum(), 'households': t.hh.sum(), 'people_share': 1.0,
                 'density_median': wmedian(t.pop_density_km2, t['pop']), 'distance_median_km': wmedian(t[col], t['pop']), 'tract_area_median_km2': wmedian(t.aland_km2, t.hh),
                 **{c: wmean(t[c], t['pop']) for c in MEANS_POP}, **{c: wmean(t[c], t.hh) for c in MEANS_HH}})
pd.DataFrame(rows).to_csv(os.path.join(OUT, 'band_profile.csv'), index=False)

# ---- 2. price ----
t['sk'] = t.state.astype(str) + '_' + t.kind.astype(str)          # one effect per state and owner type
t['ck'] = t.county_fips + '_' + t.kind.astype(str)
SPEC = [('raw', (), ()), ('state', ('state',), ()), ('state, density and income', ('state',), CTRL),
        ('state by owner type, density and income', ('sk',), CTRL), ('county, density and income', ('county_fips',), CTRL)]
G = [gradient(t, 'lp', fe=fe, x=x, spec=s, plants=DEFS['d25'], outcome='price') for s, fe, x in SPEC]
G.append(gradient(t, 'lp', fe=('ck',), x=CTRL, spec='county by owner type, density and income', plants=DEFS['d25'], outcome='price'))
G.append(gradient(t, 'lp', fe=('state',), x=CTRL, cluster='state', spec='state, density and income; clustered by state', plants=DEFS['d25'], outcome='price'))
G.append(gradient(t, 'lp', fe=('state',), x=CTRL, w='pop', spec='state, density and income; weighted by people', plants=DEFS['d25'], outcome='price'))
G.append(gradient(t, 'lcp', fe=('state',), x=CTRL, cluster='county_fips', spec='state, density and income; county mean price', plants=DEFS['d25'], outcome='price'))
for c, lab in [('res_price_list', 'county lists alone'), ('res_price_map', 'mapped territories taken as exact')]:
    t['lpa'] = np.log(t[c])
    G.append(gradient(t, 'lpa', fe=('state',), x=CTRL, spec='state, density and income; utility assigned by ' + lab, plants=DEFS['d25'], outcome='price'))
    G.append(gradient(t, 'lpa', fe=('county_fips',), x=CTRL, spec='county, density and income; utility assigned by ' + lab, plants=DEFS['d25'], outcome='price'))
G.append(gradient(t[t.main_mapped == 1], 'lp', fe=('county_fips',), x=CTRL, spec='county, density and income; tracts whose utility is mapped over them', plants=DEFS['d25'], outcome='price'))
G.append(gradient(t[t.main_share >= 0.99], 'lp', fe=('state',), x=CTRL, spec='state, density and income; tracts with one utility', plants=DEFS['d25'], outcome='price'))
small = t.aland_km2 <= 10                                         # tracts small enough that the centre stands for every home in them
G.append(gradient(t[small], 'lp', fe=('state',), x=CTRL, spec='state, density and income; tracts of 10 km2 or less', plants=DEFS['d25'], outcome='price'))
G.append(gradient(t[small], 'lp', fe=('county_fips',), x=CTRL, spec='county, density and income; tracts of 10 km2 or less', plants=DEFS['d25'], outcome='price'))
G.append(gradient(t[t.short_form != 1], 'lp', fe=('state',), x=CTRL, spec='state, density and income; no short-form utilities', plants=DEFS['d25'], outcome='price'))
G.append(gradient(t[t.rep_share < 0.5], 'lp', fe=('state',), x=CTRL, spec='state, density and income; without Texas retail providers', plants=DEFS['d25'], outcome='price'))
for k in ['iou', 'coop', 'public']:
    G.append(gradient(t[t.kind == k], 'lp', fe=('state',), x=CTRL, spec='state, density and income; ' + KIND_LABEL.get(k, k), plants=DEFS['d25'], outcome='price'))
# retail choice: states where suppliers sell 5% or more of residential power, and Texas, against the other states
for v, lab in [(1, 'retail-choice states'), (0, 'states without retail choice')]:
    d = t[t.choice_state == v]
    G.append(gradient(d, 'lp', fe=('state',), x=CTRL, spec='state, density and income; ' + lab, plants=DEFS['d25'], outcome='price'))
    G.append(gradient(d, 'lp', fe=('state',), x=CTRL, cluster='state', spec='state, density and income; clustered by state; ' + lab, plants=DEFS['d25'], outcome='price'))
    G.append(gradient(d, 'lp', fe=('county_fips',), x=CTRL, spec='county, density and income; ' + lab, plants=DEFS['d25'], outcome='price'))
# bundled customers only (default or standard-offer service where retail choice exists): no imputed energy price
for d, lab in [(t, ''), (t[t.choice_state == 1], '; retail-choice states')]:
    G.append(gradient(d, 'lpb', fe=('state',), x=CTRL, spec='state, density and income; bundled customers only' + lab, plants=DEFS['d25'], outcome='price'))
    G.append(gradient(d, 'lpb', fe=('county_fips',), x=CTRL, spec='county, density and income; bundled customers only' + lab, plants=DEFS['d25'], outcome='price'))
# other runs of the placement, and the price from the ZIP code list of utilities (06b_territory_check.py)
for c, lab in [('res_price_off_map_0.25', 'cost outside mapped territories halved'), ('res_price_off_map_2', 'cost outside mapped territories quadrupled'),
               ('res_price_ties_reversed', 'tie-break reversed'), ('res_price_zip', 'utilities listed for the ZIP codes of the tract')]:
    t['lpa'] = np.log(t[c])
    G.append(gradient(t, 'lpa', fe=('state',), x=CTRL, spec='state, density and income; placement: ' + lab, plants=DEFS['d25'], outcome='price'))
    G.append(gradient(t, 'lpa', fe=('county_fips',), x=CTRL, spec='county, density and income; placement: ' + lab, plants=DEFS['d25'], outcome='price'))
for col, lab in DEFS.items():
    if col == 'd25': continue
    G.append(gradient(t, 'lp', col=col, fe=('state',), x=CTRL, spec='state, density and income', plants=lab, outcome='price'))
    G.append(gradient(t, 'lp', col=col, fe=('sk',), x=CTRL, spec='state by owner type, density and income', plants=lab, outcome='price'))
    G.append(gradient(t, 'lp', col=col, fe=('county_fips',), x=CTRL, spec='county, density and income', plants=lab, outcome='price'))
P = pd.concat(G, ignore_index=True); P.to_csv(os.path.join(OUT, 'price_gradient.csv'), index=False)

# counties where the price differs between tracts: these are what the county specifications compare
c = t.groupby('county_fips').agg(lo=('res_price', 'min'), hi=('res_price', 'max'), hh=('hh', 'sum'), dmin=('d25', 'min'), dmax=('d25', 'max'))
c['differs'] = c.hi / c.lo > 1.01; c['both'] = (c.dmin <= 2) & (c.dmax > 2)
pd.DataFrame([{'counties_group': k, 'counties': len(x), 'households_share': x.hh.sum() / c.hh.sum()} for k, x in
              [('all counties', c), ('tract prices differ by more than 1%', c[c.differs]), ('tracts within 2 km of a plant and tracts farther away', c[c.both]),
               ('both conditions', c[c.differs & c.both])]]).to_csv(os.path.join(OUT, 'county_price_spread.csv'), index=False)

# ---- 3. bills and use ----
B = [gradient(t, 'lb', fe=fe, x=x, w='wb', cluster='county_fips', spec=s, plants=DEFS['d25'], outcome='bill households report (ACS)')
     for s, fe, x in SPEC[:3] + [('state, density, income, housing and climate', ('state',), CTRL + HOUSE), ('county, density, income, housing and climate', ('county_fips',), CTRL + HOUSE)]]
B.append(gradient(t, 'lb', fe=('state',), x=CTRL + HOUSE + ['lp'], w='wb', cluster='county_fips', spec='state, density, income, housing, climate and price',
                  plants=DEFS['d25'], outcome='bill households report (ACS)'))
B.append(gradient(t[t.aland_km2 <= 10], 'lb', fe=('state',), x=CTRL + HOUSE, w='wb', cluster='county_fips', spec='state, density, income, housing and climate; tracts of 10 km2 or less',
                  plants=DEFS['d25'], outcome='bill households report (ACS)'))
# the ACS bill comes in bands with an open top: shares of paying households in the lowest and the top bands, in points
for y, lab in [('elec_cost_lt100_share', 'share of paying households billed under 100 USD a month'), ('elec_cost_ge250_share', 'share of paying households billed 250 USD a month or more')]:
    for s, fe, x in [('state, density and income', ('state',), CTRL), ('state, density, income, housing and climate', ('state',), CTRL + HOUSE)]:
        B.append(gradient(t, y, fe=fe, x=x, w='wb', cluster='county_fips', scale=100.0, spec=s, plants=DEFS['d25'], outcome=lab))
for y, lab in [('lub', 'average bill of the utility'), ('lu', 'average use of the utility'), ('llb', 'bill modelled by LEAD')]:
    for s, fe, x in SPEC[:3]:
        B.append(gradient(t, y, fe=fe, x=x, spec=s, plants=DEFS['d25'], outcome=lab))
for col, lab in DEFS.items():
    if col != 'd25': B.append(gradient(t, 'lb', col=col, fe=('state',), x=CTRL + HOUSE, w='wb', cluster='county_fips', spec='state, density, income, housing and climate',
                                       plants=lab, outcome='bill households report (ACS)'))
B = pd.concat(B, ignore_index=True); B.to_csv(os.path.join(OUT, 'bill_gradient.csv'), index=False)

# ---- 4. burden (percentage points) ----
Q = []
for y, lab, w in [('burden_acs_pct', 'ACS bill over median income', 'wb'), ('lead_elec_burden_pct', 'LEAD, all households', 'lead_households'),
                  ('lead_low_elec_burden_pct', 'LEAD, households at or below 80% of area median income', 'lead_low_households')]:
    d = t[t[y].between(0, 50)]
    for s, fe, x in [('raw', (), ()), ('state', ('state',), ()), ('state and density', ('state',), ['ld']), ('county and density', ('county_fips',), ['ld'])]:
        Q.append(gradient(d, y, fe=fe, x=x, w=w, cluster='county_fips', scale=1.0, spec=s, plants=DEFS['d25'], outcome=lab))
pd.concat(Q, ignore_index=True).to_csv(os.path.join(OUT, 'burden_gradient.csv'), index=False)

# LEAD cells: bill and burden by income band and distance band
C = pd.read_parquet(os.path.join(PROC, 'lead_tract_cells.parquet'))
key = t.set_index('geoid').band.astype(str)
C['band'] = C.geoid.map(key)
miss = C.band.isna()
if miss.any(): C.loc[miss, 'band'] = C.loc[miss, 'geoid'].map(t.dropna(subset=['geoid_2020']).set_index('geoid_2020').band.astype(str))
g = C.dropna(subset=['band']).groupby(['ami', 'band'])[['units', 'hincp_x_units', 'elep_x_units', 'gasp_x_units', 'fulp_x_units', 'hincp_units', 'elep_units']].sum()
a = C.dropna(subset=['band']).groupby('band')[g.columns.tolist()].sum(); a['ami'] = 'all'; g = pd.concat([g.reset_index(), a.reset_index()], ignore_index=True)
g['households'] = g.units; g['income_per_hh'] = g.hincp_x_units / g.hincp_units; g['elec_per_hh'] = g.elep_x_units / g.elep_units
g['elec_burden_pct'] = 100 * g.elep_x_units / g.hincp_x_units
g['energy_burden_pct'] = 100 * (g.elep_x_units + g.gasp_x_units + g.fulp_x_units) / g.hincp_x_units
g[['ami', 'band', 'households', 'income_per_hh', 'elec_per_hh', 'elec_burden_pct', 'energy_burden_pct']].to_csv(os.path.join(OUT, 'burden_by_income.csv'), index=False)

# ---- 5. where the raw gap comes from ----
# Each household is given the mean price of its state, then of its state and owner type; the gaps of those means between
# near (within 5 km) and far (beyond 25 km) households are the parts that lie between states and between owner types.
t['near5'] = (t.d25 <= 5).astype(float); t['far25'] = (t.d25 > 25).astype(float)
ps = t.groupby('state').apply(lambda d: wmean(d.res_price, d.hh), include_groups=False)
pk = t.groupby(['state', 'kind']).apply(lambda d: wmean(d.res_price, d.hh), include_groups=False)
t['p_state'] = t.state.map(ps); t['p_state_kind'] = pd.MultiIndex.from_frame(t[['state', 'kind']]).map(pk)
gap = lambda c: wmean(t[c], t.hh * t.near5) - wmean(t[c], t.hh * t.far25)
raw, bs, bk = gap('res_price'), gap('p_state'), gap('p_state_kind')
# the same split in the other order: owner types across the country first, then states within owner types
pn = t.groupby('kind').apply(lambda d: wmean(d.res_price, d.hh), include_groups=False); t['p_kind'] = t.kind.map(pn)
bn = gap('p_kind')
D = pd.DataFrame({'order': ['states first'] * 4 + ['owner types first'] * 4,
                  'part': ['raw gap, within 5 km minus beyond 25 km', 'between states', 'between owner types within states', 'within state and owner type',
                           'raw gap, within 5 km minus beyond 25 km', 'between owner types', 'between states within owner types', 'within state and owner type'],
                  'cents_per_kwh': [raw, bs, bk - bs, raw - bk, raw, bn, bk - bn, raw - bk]}); D['share_of_gap'] = D.cents_per_kwh / raw
D['price_near'] = wmean(t.res_price, t.hh * t.near5); D['price_far'] = wmean(t.res_price, t.hh * t.far25)
D.to_csv(os.path.join(OUT, 'gap_decomposition.csv'), index=False)

# how much of the spread of the tract price within states the imputed energy price of retail-supplier customers removes:
# household-weighted standard deviation of the log price around the state mean, with every utility's price and with the
# price of its bundled customers, on the tracts that have both
rows = []
for v, lab in [(1, 'retail-choice states'), (0, 'states without retail choice')]:
    d = t[(t.choice_state == v) & t.lpb.notna()].copy()
    for c in ['lp', 'lpb']: d[c + '_w'] = d[c] - d.groupby('state')[c].transform(lambda x: np.average(x, weights=d.loc[x.index, 'hh']))
    rows.append({'states': lab, 'households': d.hh.sum(), 'households_share_with_bundled_price': d.hh.sum() / t.hh[t.choice_state == v].sum(),
                 'sd_within_state_all_customers': np.sqrt(wmean(d.lp_w ** 2, d.hh)), 'sd_within_state_bundled': np.sqrt(wmean(d.lpb_w ** 2, d.hh)),
                 'households_within_5km_share': d.hh[d.d25 <= 5].sum() / d.hh.sum(), 'supplier_share_mean': wmean(d.supplier_share_state, d.hh)})
pd.DataFrame(rows).to_csv(os.path.join(OUT, 'choice_variance.csv'), index=False)

# ---- 6. state by state ----
rows = []
for s, d in t.groupby('state'):
    n, f = d[d.d25 <= 5], d[d.d25 > 25]
    if f.hh.sum() < 0.02 * d.hh.sum(): f = d[d.d25 > 10]                # states with almost nobody beyond 25 km: beyond 10 km
    r = {'state_fips': s, 'households': d.hh.sum(), 'share_within_5km': n.hh.sum() / d.hh.sum(), 'far_is': '>25 km' if (d.d25 > 25).mul(d.hh).sum() >= 0.02 * d.hh.sum() else '>10 km',
         'price_near': wmean(n.res_price, n.hh), 'price_far': wmean(f.res_price, f.hh), 'bill_near': wmean(n.bill_acs, n.wb), 'bill_far': wmean(f.bill_acs, f.wb),
         'burden_near': wmean(n.burden_acs_pct, n.wb), 'burden_far': wmean(f.burden_acs_pct, f.wb), 'utilities': d.utility_id_eia.nunique()}
    rows.append(r)
S = pd.DataFrame(rows); S['price_gap_pct'] = 100 * (S.price_near / S.price_far - 1); S['bill_gap_pct'] = 100 * (S.bill_near / S.bill_far - 1)
S.to_csv(os.path.join(OUT, 'state_gradient.csv'), index=False)

# ---- 7. the tract's own utility ----
t['own_band'] = np.where(t.d_own.isna(), 'runs no plant', band(t.d_own.fillna(0)).astype(str))
for k in BAND_LABEL: t['o_' + k] = (t.own_band == k).astype(float)
ox = ['o_' + k for k in BAND_LABEL]
rows = []
for s, fe, x in [('state', ['state'], []), ('state, density and income', ['state'], CTRL), ('state by owner type, density and income', ['sk'], CTRL)]:
    d = t.dropna(subset=['lp', 'hh', 'utility_id_eia'] + x)
    r = fe_ols(d, 'lp', ox + x, fe=fe, w='hh', cluster='utility_id_eia')
    for k in BAND_LABEL:
        rows.append({'spec': s, 'own_plant_distance': k, 'coef': 100 * r.loc['o_' + k, 'coef'], 'se': 100 * r.loc['o_' + k, 'se'], 'p': r.loc['o_' + k, 'p'],
                     'households_share': d.hh[d.own_band == k].sum() / d.hh.sum(), 'n': r.attrs['n']})
    # among households within 5 km of a plant: is the plant on their utility, and does their utility run it
    d5 = d[d.d25 <= 5]
    r = fe_ols(d5, 'lp', ['near_same_utility', 'near_run_by_own_utility'] + x, fe=fe, w='hh', cluster='utility_id_eia')
    for k in ['near_same_utility', 'near_run_by_own_utility']:
        rows.append({'spec': s + '; within 5 km', 'own_plant_distance': k, 'coef': 100 * r.loc[k, 'coef'], 'se': 100 * r.loc[k, 'se'], 'p': r.loc[k, 'p'],
                     'households_share': wmean(d5[k], d5.hh), 'n': r.attrs['n']})
pd.DataFrame(rows).to_csv(os.path.join(OUT, 'own_utility_gradient.csv'), index=False)

# ---- 8. every year since 2001: the plants of that year, the utility prices of that year, the tract-utility shares of YEAR ----
X = pd.read_parquet(os.path.join(PROC, 'tract_utility_shares.parquet'), columns=['geoid', 'utility_id_eia', 'state', 'share'])
UY = pd.read_csv(os.path.join(PROC, 'utility_year.csv'), usecols=['utility_id_eia', 'state', 'year', 'res_price'])
PY = pd.read_parquet(os.path.join(PROC, 'plant_year.parquet'), columns=['plant_id', 'year', 'lat', 'lon', 'cap_mw'])
rows = []
for y in YEARS:
    m = X.merge(UY[UY.year == y], on=['utility_id_eia', 'state']).dropna(subset=['res_price'])
    m['ps'] = m.res_price * m.share
    g = m.groupby('geoid')[['ps', 'share']].sum()
    d = t[['geoid', 'state', 'hh', 'lat', 'lon', 'ld', 'li', 'utility_id_eia']].copy(); d['price'] = d.geoid.map(g.ps / g.share); d['lpy'] = np.log(d.price)
    p = PY[(PY.year == y) & (PY.cap_mw >= 25)]
    d['dy'] = nearest_km(tree(p.lat, p.lon), d.lat, d.lon)[0][:, 0]
    near, far = d[d.dy <= 5], d[d.dy > 25]
    r = gradient(d, 'lpy', col='dy', fe=('state',), x=CTRL)
    rows.append({'year': y, 'plants': len(p), 'households_within_5km_share': near.hh.sum() / d.hh.sum(), 'price_near': wmean(near.price, near.hh),
                 'price_far': wmean(far.price, far.hh), 'within_state_0_2km': r.coef.iat[0], 'se_0_2km': r.se.iat[0], 'within_state_2_5km': r.coef.iat[1],
                 'se_2_5km': r.se.iat[1], 'households_with_price_share': d.hh[d.price.notna()].sum() / d.hh.sum()})
Yr = pd.DataFrame(rows); Yr['raw_gap_pct'] = 100 * (Yr.price_near / Yr.price_far - 1)
Yr.to_csv(os.path.join(OUT, 'gradient_by_year.csv'), index=False)

show = lambda d: ' | '.join(f"{r.band}: {r.coef:+.2f} ({r.se:.2f})" for r in d.itertuples())
print('price,', ', '.join(f'{k} {v:.2f}' for k, v in zip(BAND_LABEL, pd.read_csv(os.path.join(OUT, 'band_profile.csv')).query("plants == '25 MW or more'").res_price)))
for s in ['raw', 'state', 'state, density and income', 'county, density and income']:
    print('log price |', s, '|', show(P[(P.spec == s) & (P.plants == DEFS['d25'])]))
for s in ['raw', 'state, density, income, housing and climate']:
    print('log bill  |', s, '|', show(B[(B.spec == s) & (B.plants == DEFS['d25']) & (B.outcome == 'bill households report (ACS)')]))
print(D.round(3).to_string(index=False))
print(pd.read_csv(os.path.join(OUT, 'choice_variance.csv')).round(3).to_string(index=False))
for s in ['state, density and income; retail-choice states', 'state, density and income; states without retail choice', 'state, density and income; bundled customers only']:
    print('log price |', s, '|', show(P[(P.spec == s) & (P.plants == DEFS['d25'])]))
print(Yr[Yr.year.isin([2001, 2005, 2010, 2015, 2020, 2024])][['year', 'households_within_5km_share', 'price_near', 'price_far', 'raw_gap_pct', 'within_state_0_2km', 'se_0_2km']].round(3).to_string(index=False))
print('states where households within 5 km pay less than far ones:', int((S.price_gap_pct < 0).sum()), 'of', int(S.price_gap_pct.notna().sum()))

# ---- 9. income and poverty near plants, within states ----
# tracts: households within 5 km of a plant of 25 MW or more against all other households of the same state
# counties: counties with a plant of 25 MW or more against the other counties of the same state
t['near5'] = (t.d25 <= 5).astype(float); t['pov'] = 100 * t.poverty_rate
Pl = pd.read_csv(os.path.join(PROC, 'plants.csv'), dtype={'county_fips': str}); Pl = Pl[Pl.cap_mw >= 25]
g = t.groupby('county_fips_2020')
K = pd.DataFrame({'state': g.state.first(), 'households': g.hh.sum(), 'income': g.apply(lambda d: wmean(d.med_hh_income, d.hh), include_groups=False),
                  'density': g['pop'].sum() / g.aland_km2.sum()})
K['cap_mw'] = Pl.groupby('county_fips').cap_mw.sum().reindex(K.index).fillna(0); K['host'] = (K.cap_mw > 0).astype(float)
K['li'] = np.log(K.income); K['ld'] = np.log(K.density.clip(lower=0.01))
rows = []
for y, lab, sc in [('li', 'tract median household income, log x 100', 100.0), ('pov', 'tract poverty rate, points', 1.0)]:
    for x, cl in [([], 'state'), (['ld'], 'state and density')]:
        r = fe_ols(t, y, ['near5'] + x, fe=['state'], w='hh', cluster='state')
        rows.append({'unit': 'tract', 'term': 'within 5 km of a plant', 'outcome': lab, 'controls': cl, 'weights': 'households', 'coef': sc * r.loc['near5', 'coef'],
                     'se': sc * r.loc['near5', 'se'], 'p': r.loc['near5', 'p'], 'n': r.attrs['n'], 'treated': int((t.near5 > 0).sum())})
for x, cl in [([], 'state'), (['ld'], 'state and density')]:
    for w, wl in [('households', 'households'), (None, 'each county counts once')]:
        r = fe_ols(K.reset_index(), 'li', ['host'] + x, fe=['state'], w=w, cluster='state')
        rows.append({'unit': 'county', 'term': 'county hosts a plant', 'outcome': 'county income, log x 100', 'controls': cl, 'weights': wl, 'coef': 100 * r.loc['host', 'coef'],
                     'se': 100 * r.loc['host', 'se'], 'p': r.loc['host', 'p'], 'n': r.attrs['n'], 'treated': int(K.host.sum())})
pd.DataFrame(rows).to_csv(os.path.join(OUT, 'poverty_near_plants.csv'), index=False)
rows = []
for s, d in t.groupby('state'):
    n, f = d[d.near5 > 0], d[d.near5 == 0]; k = K[K.state == s]; h = k[k.host > 0]
    rows.append({'state_fips': s, 'households': d.hh.sum(), 'share_within_5km': n.hh.sum() / d.hh.sum(),
                 'poverty_near': wmean(n.poverty_rate, n.hh), 'poverty_rest': wmean(f.poverty_rate, f.hh),
                 'income_near': wmean(n.med_hh_income, n.hh), 'income_rest': wmean(f.med_hh_income, f.hh),
                 'counties': len(k), 'host_counties': len(h), 'capacity_gw': k.cap_mw.sum() / 1e3,
                 'host_income_over_state': wmean(h.income, h.cap_mw) / wmean(k.income, k.households) if len(h) else np.nan,   # capacity-weighted
                 'capacity_share_below_median_county': k.cap_mw[k.income < k.income.median()].sum() / k.cap_mw.sum() if k.cap_mw.sum() > 0 else np.nan,
                 'capacity_share_below_county_of_median_household': k.cap_mw[k.income < wmedian(k.income, k.households)].sum() / k.cap_mw.sum() if k.cap_mw.sum() > 0 else np.nan})
V = pd.DataFrame(rows); V['poverty_gap_points'] = 100 * (V.poverty_near - V.poverty_rest); V['income_gap_pct'] = 100 * (V.income_near / V.income_rest - 1)
V.to_csv(os.path.join(OUT, 'poverty_by_state.csv'), index=False)
