#!/usr/bin/env python3
"""
Estimate how electricity prices, bills and energy burden change with distance to a power plant.

Distance is measured by the share of each tract's residents in each band (0-2, 2-5, 5-10, 10-25 and more than 25 km),
from the 2020 census blocks (06c_block_bands.py). Unless stated otherwise, a plant is one of 25 MW or more, and the
reference group is residents beyond 25 km. Distance from the tract centre is kept as a second measure.
Differences in log outcomes are in log points (100 times the log difference). Differences in burden are in percentage points.
Estimates are weighted by households, and for bills by the households that pay a bill. Standard errors are clustered by state.
mde_80 is the smallest difference that a test at the 5% level would detect in 80% of samples (2.8 standard errors).

Output:
    results/band_profile.csv             who lives in each band and what they pay, for 13 definitions of a plant
    results/band_profile_centres.csv     the same for the main definition, with distance from tract centres
    results/price_gradient.csv           differences in log price between bands, by specification and definition of a plant
    results/price_inference.csv          for the main price estimates: intervals clustered by state and by utility, wild bootstrap intervals
                                         and p-values (also with the null hypothesis imposed), equivalence margins and Conley standard errors
    results/county_price_spread.csv      counties where tract prices differ, which are the ones that the county specifications use
    results/band_share_distribution.csv  number of tracts with none, some or all of their residents in each band
    results/bill_gradient.csv            differences between bands in the log bill (ACS B25132), the utility's average bill and average use
    results/bill_decomposition.csv       contribution of each control to the change in the bill difference (Gelbach 2016)
    results/burden_gradient.csv          differences in burden between bands (ACS, LEAD for all households, LEAD for low-income households)
    results/burden_by_income.csv         LEAD bill and burden by income band and distance band
    results/gap_decomposition.csv        raw price gap between near and far households, split into parts between states, between owner types and within both
    results/state_gradient.csv           price, bill and burden within 5 km and beyond 25 km in each state (beyond 10 km in states with
                                         less than 2% of households beyond 25 km)
    results/own_utility_gradient.csv     price by distance to the nearest plant of the tract's own utility
    results/gradient_by_year.csv         price gap between near and far households in each year from 2001, with the plants of that year (tract centres)
    results/gradient_by_year_groups.csv  the same by owner type and by retail choice
    results/gradient_periods.csv         the same pooled over 2001-2010, 2011-2020, 2021-2024, 2001-2020 and 2001-2024
    results/poverty_near_plants.csv      income and poverty within 5 km of a plant, and in host counties, compared with the rest of the state
    results/poverty_by_state.csv         the same by state, with the share of capacity in the poorer counties of the state
    results/choice_variance.csv          spread of tract prices within states, with and without the estimated energy price of retail suppliers
"""
import numpy as np, pandas as pd
from scipy import stats
from common import *
import inference

t = pd.read_parquet(os.path.join(PROC, 'tracts.parquet'))
t = t[t.res_price.notna() & (t.hh > 0)].copy()
t['state'] = t.state_fips
# Drop burdens above 50% of income. They occur in a few tracts with almost no income.
for c in ['burden_acs_pct', 'lead_elec_burden_pct', 'lead_low_elec_burden_pct']: t[c] = t[c].where(t[c].between(0, 50))
Zp = pd.read_csv(os.path.join(PROC, 'tract_price_zip.csv'), dtype={'geoid': str}).set_index('geoid')
t['res_price_zip'] = t.geoid.map(Zp.res_price_zip)
# Logs of the outcomes and of the main controls.
t['lp'] = np.log(t.res_price); t['lcp'] = np.log(t.county_res_price); t['lpb'] = np.log(t.res_price_bundled)
t['ld'] = np.log(t.pop_density_km2.clip(lower=0.1)); t['li'] = np.log(t.med_hh_income)
t['lb'] = np.log(t.bill_acs.where(t.bill_acs > 0)); t['lub'] = np.log(t.res_bill); t['lu'] = np.log(t.res_use)
t['llb'] = np.log(t.lead_elec_per_hh.where(t.lead_elec_per_hh > 0))
t['wb'] = t.elec_charged_hh.where(t.elec_charged_hh > 0)
t['nonwhite_share'] = 1 - t.nh_white_share
DEFS = {'d25': '25 MW or more', 'd1': '1 MW or more', 'd100': '100 MW or more', 'd500': '500 MW or more', 'd_fossil': 'fossil', 'd_coal': 'coal',
        'd_gas': 'gas', 'd_nuclear': 'nuclear', 'd_hydro': 'hydro', 'd_wind': 'wind', 'd_solar': 'solar', 'd_utility': 'operated by a utility',
        'd_ipp': 'operated by an independent producer'}
NEAR = BAND_LABEL[:-1]
# Control variables: density and income, and then housing and climate.
CTRL = ['ld', 'li']
HOUSE = ['elec_heat_share', 'detached_share', 'mobile_home_share', 'multi5_share', 'built_pre1980_share', 'renter_share', 'med_rooms', 'hh_size', 'hdd', 'cdd']

# Share of residents in each band, from blocks. The columns with |c| use the tract centre instead: 1 for the
# band of the centre and 0 for the others. Tracts without a block match also use the tract centre.
BB = pd.read_parquet(os.path.join(PROC, 'tract_block_bands.parquet')).set_index('geoid')
new = {}
for col in DEFS:
    cen = band(t[col]).astype(str)
    for k in BAND_LABEL:
        new[f'{col}|c|{k}'] = (cen == k).astype(float)
        new[f'{col}|{k}'] = t.geoid.map(BB[f'{col}_{k}']).fillna(new[f'{col}|c|{k}'])
t = pd.concat([t, pd.DataFrame(new, index=t.index)], axis=1)
print('tracts', len(t), '| with block shares', int(t.geoid.isin(BB.index[BB.block_people.notna()]).sum()))


def shares(d, col='d25', centre=False):
    """Return the share of each tract's residents in each distance band."""
    return pd.DataFrame({k: d[f'{col}|c|{k}' if centre else f'{col}|{k}'] for k in BAND_LABEL}, index=d.index)


def fit(d, y, col='d25', fe=(), x=(), w='hh', cluster='state', centre=False, bands=NEAR, keep=False):
    """Regress y on the band shares, the controls x and the fixed effects fe."""
    D = shares(d, col, centre)[list(bands)].add_prefix('b_'); xs = list(D.columns) + list(x)
    d = pd.concat([d[list(dict.fromkeys([y, w, cluster] + list(x) + list(fe)))], D], axis=1).dropna()
    return fe_ols(d, y, xs, fe=list(fe), w=w, cluster=cluster, arrays=keep)


def gradient(d, y, col='d25', fe=(), x=(), w='hh', cluster='state', scale=100.0, centre=False, bands=NEAR, **tag):
    """Return the coefficient of each band relative to the band left out, with one row for each band.
    The band left out is >25 km unless `bands` is changed."""
    r = fit(d, y, col, fe, x, w, cluster, centre, bands)
    o = pd.DataFrame({'band': list(bands), 'coef': [scale * r.loc['b_' + k, 'coef'] for k in bands], 'se': [scale * r.loc['b_' + k, 'se'] for k in bands],
                      'p': [r.loc['b_' + k, 'p'] for k in bands], 'n': r.attrs['n'], 'clusters': r.attrs['clusters']})
    o['mde_80'] = 2.8 * o.se
    for k, v in tag.items(): o[k] = v
    return o


# 1. Who lives in each band and what they pay.
MEANS_POP = ['med_hh_income', 'poverty_rate', 'nonwhite_share', 'nh_black_share', 'hispanic_share', 'ba_plus_share']
MEANS_HH = ['res_price', 'county_res_price', 'res_bill', 'res_use', 'bill_acs', 'burden_acs_pct', 'lead_elec_per_hh', 'lead_elec_burden_pct',
            'lead_low_elec_burden_pct', 'lead_low_income_share', 'renter_share', 'elec_heat_share', 'detached_share', 'mobile_home_share',
            'coop_share', 'public_share', 'iou_share', 'rep_share', 'near_same_utility', 'near_run_by_own_utility', 'saidi_no_med',
            'elec_not_charged_share', 'elec_cost_lt100_share', 'elec_cost_ge250_share', 'choice_state']


def profile(centre=False):
    """Return the average characteristics of residents and households in each band, for each definition of a plant."""
    rows = []
    for col, lab in DEFS.items():
        S = shares(t, col, centre); S['all'] = 1.0
        for k in BAND_LABEL + ['all']:
            wp, wh = t['pop'] * S[k], t.hh * S[k]
            rows.append({'plants': lab, 'band': k, 'tracts': S[k].sum(), 'people': wp.sum(), 'households': wh.sum(), 'people_share': wp.sum() / t['pop'].sum(),
                         'density_median': wmedian(t.pop_density_km2, wp), 'tract_area_median_km2': wmedian(t.aland_km2, wh),
                         **{c: wmean(t[c], wp) for c in MEANS_POP}, **{c: wmean(t[c], wh) for c in MEANS_HH}})
        if centre: break                                           # tract centres are used only for the main definition
    return pd.DataFrame(rows)


profile().to_csv(os.path.join(OUT, 'band_profile.csv'), index=False)
profile(centre=True).to_csv(os.path.join(OUT, 'band_profile_centres.csv'), index=False)

# 2. Price.
t['sk'] = t.state.astype(str) + '_' + t.kind.astype(str)          # one fixed effect for each combination of state and owner type
t['ck'] = t.county_fips + '_' + t.kind.astype(str)
M = dict(plants=DEFS['d25'], outcome='price')
ST, CO = 'state, density and income', 'county, density and income'
SPEC = [('raw', (), ()), ('state', ('state',), ()), (ST, ('state',), CTRL),
        ('state by owner type, density and income', ('sk',), CTRL), (CO, ('county_fips',), CTRL)]
G = [gradient(t, 'lp', fe=fe, x=x, spec=s, **M) for s, fe, x in SPEC]
G.append(gradient(t, 'lp', fe=('ck',), x=CTRL, spec='county by owner type, density and income', **M))
for s, fe in [(ST, ('state',)), (CO, ('county_fips',))]:
    G.append(gradient(t, 'lp', fe=fe, x=CTRL, cluster='utility_id_eia', spec=s + '; clustered by utility', **M))
    G.append(gradient(t, 'lp', fe=fe, x=CTRL, centre=True, spec=s + '; distance from tract centres', **M))
G.append(gradient(t, 'lp', fe=('state',), x=CTRL, w='pop', spec=ST + '; weighted by people', **M))
G.append(gradient(t, 'lcp', fe=('state',), x=CTRL, spec=ST + '; county mean price', **M))
# Residents within 10 km only: 0-2 km and 2-5 km compared with 5-10 km, within the state and within the
# county.
ring = t[t['d25|10-25 km'] + t['d25|>25 km'] <= 0.01]
for s, fe in [(ST, ('state',)), (CO, ('county_fips',))]:
    G.append(gradient(ring, 'lp', fe=fe, x=CTRL, bands=NEAR[:2], spec=s + '; residents within 10 km, reference 5-10 km', **M))
# Prices from the two other allocation rules in 05_territories.py.
for c, lab in [('res_price_list', 'county lists alone'), ('res_price_map', 'mapped territories taken as exact')]:
    t['lpa'] = np.log(t[c])
    G.append(gradient(t, 'lpa', fe=('state',), x=CTRL, spec=ST + '; utility assigned by ' + lab, **M))
    G.append(gradient(t, 'lpa', fe=('county_fips',), x=CTRL, spec=CO + '; utility assigned by ' + lab, **M))
G.append(gradient(t[t.main_mapped == 1], 'lp', fe=('county_fips',), x=CTRL, spec=CO + '; tracts whose utility is mapped over them', **M))
G.append(gradient(t[t.main_share >= 0.99], 'lp', fe=('state',), x=CTRL, spec=ST + '; tracts with one utility', **M))
small = t.aland_km2 <= 10
G.append(gradient(t[small], 'lp', fe=('state',), x=CTRL, spec=ST + '; tracts of 10 km2 or less', **M))
G.append(gradient(t[small], 'lp', fe=('county_fips',), x=CTRL, spec=CO + '; tracts of 10 km2 or less', **M))
G.append(gradient(t[t.short_form != 1], 'lp', fe=('state',), x=CTRL, spec=ST + '; no short-form utilities', **M))
G.append(gradient(t[t.rep_share < 0.5], 'lp', fe=('state',), x=CTRL, spec=ST + '; without Texas retail providers', **M))
for k in ['iou', 'coop', 'public']:
    G.append(gradient(t[t.kind == k], 'lp', fe=('state',), x=CTRL, spec=ST + '; ' + KIND_LABEL.get(k, k), **M))
    G.append(gradient(t[t.kind == k], 'lp', fe=('state',), x=CTRL, cluster='utility_id_eia', spec=ST + '; clustered by utility; ' + KIND_LABEL.get(k, k), **M))
# Retail-choice states (suppliers sell at least 5% of residential electricity, or the state is Texas) and all
# other states.
for v, lab in [(1, 'retail-choice states'), (0, 'states without retail choice')]:
    d = t[t.choice_state == v]
    G.append(gradient(d, 'lp', fe=('state',), x=CTRL, spec=ST + '; ' + lab, **M))
    G.append(gradient(d, 'lp', fe=('county_fips',), x=CTRL, spec=CO + '; ' + lab, **M))
# Customers with bundled service only (default or standard offer service), so that no energy price has to be
# estimated.
for d, lab in [(t, ''), (t[t.choice_state == 1], '; retail-choice states')]:
    G.append(gradient(d, 'lpb', fe=('state',), x=CTRL, spec=ST + '; bundled customers only' + lab, **M))
    G.append(gradient(d, 'lpb', fe=('county_fips',), x=CTRL, spec=CO + '; bundled customers only' + lab, **M))
# Prices from the other allocation runs, and the price from the ZIP list (06b_territory_check.py).
for c, lab in [('res_price_off_map_0.25', 'cost outside mapped territories halved'), ('res_price_off_map_2', 'cost outside mapped territories quadrupled'),
               ('res_price_ties_reversed', 'tie-break reversed'), ('res_price_zip', 'utilities listed for the ZIP codes of the tract')]:
    t['lpa'] = np.log(t[c])
    G.append(gradient(t, 'lpa', fe=('state',), x=CTRL, spec=ST + '; allocation: ' + lab, **M))
    G.append(gradient(t, 'lpa', fe=('county_fips',), x=CTRL, spec=CO + '; allocation: ' + lab, **M))
# The main specifications for the other definitions of a plant.
for col, lab in DEFS.items():
    if col == 'd25': continue
    G.append(gradient(t, 'lp', col=col, fe=('state',), x=CTRL, spec=ST, plants=lab, outcome='price'))
    G.append(gradient(t, 'lp', col=col, fe=('sk',), x=CTRL, spec='state by owner type, density and income', plants=lab, outcome='price'))
    G.append(gradient(t, 'lp', col=col, fe=('county_fips',), x=CTRL, spec=CO, plants=lab, outcome='price'))
P = pd.concat(G, ignore_index=True); P.to_csv(os.path.join(OUT, 'price_gradient.csv'), index=False)

# Uncertainty of the main estimates: clusters by state and by utility, wild bootstrap, equivalence margin and
# Conley standard error.
tu = t.dropna(subset=['utility_id_eia'])
ns, hs = inference.effective(t.hh, t.state); nu, hu = inference.effective(tu.hh, tu.utility_id_eia)
rows = []
for s, fe in [(ST, ('state',)), (CO, ('county_fips',))]:
    r = fit(t, 'lp', fe=fe, x=CTRL, keep=True); ru = fit(t, 'lp', fe=fe, x=CTRL, cluster='utility_id_eia')
    for k in NEAR[:2]:
        b, se, G_ = r.loc['b_' + k, 'coef'], r.loc['b_' + k, 'se'], r.attrs['clusters']; q = stats.t.ppf(0.975, G_ - 1)
        bu, su, Gu = ru.loc['b_' + k, 'coef'], ru.loc['b_' + k, 'se'], ru.attrs['clusters']; qu = stats.t.ppf(0.975, Gu - 1)
        lo, hi, pw = inference.wild(r, 'b_' + k)
        rows.append({'spec': s, 'band': k, 'coef': 100 * b, 'se_state': 100 * se, 'low_state': 100 * (b - q * se), 'high_state': 100 * (b + q * se), 'states': G_,
                     'se_utility': 100 * su, 'low_utility': 100 * (bu - qu * su), 'high_utility': 100 * (bu + qu * su), 'utilities': Gu,
                     'mde_80_state': 280 * se, 'mde_80_utility': 280 * su, 'equivalence_margin_state': 100 * inference.equivalence(r, 'b_' + k),
                     'wild_low': 100 * lo, 'wild_high': 100 * hi, 'wild_p': pw, 'wild_p_null': inference.wild_null(r, 'b_' + k), 'se_conley_100km': 100 * inference.conley(r, 'b_' + k, t.lat, t.lon),
                     'effective_states': ns, 'states_with_half_of_households': hs, 'effective_utilities': nu, 'utilities_with_half_of_households': hu})
I = pd.DataFrame(rows); I.to_csv(os.path.join(OUT, 'price_inference.csv'), index=False)

# Counties where the price differs between tracts. Only these counties inform the county specifications.
t['in2'] = t['d25|0-2 km']
c = t.groupby('county_fips').agg(lo=('res_price', 'min'), hi=('res_price', 'max'), hh=('hh', 'sum'), smin=('in2', 'min'), smax=('in2', 'max'))
c['differs'] = c.hi / c.lo > 1.01; c['both'] = c.smax - c.smin > 0.1
pd.DataFrame([{'counties_group': k, 'counties': len(x), 'households_share': x.hh.sum() / c.hh.sum()} for k, x in
              [('all counties', c), ('tract prices differ by more than 1%', c[c.differs]), ('share of residents within 2 km of a plant differs between tracts', c[c.both]),
               ('both conditions', c[c.differs & c.both]), ('share of residents within 2 km of a plant differs at all', c[c.smax > c.smin])]]) \
  .to_csv(os.path.join(OUT, 'county_price_spread.csv'), index=False)
# Distribution of the band shares: tracts with none, some or all of their residents in each band.
pd.DataFrame([{'band': k, 'tracts': len(t), 'tracts_share_zero': int((t['d25|' + k] == 0).sum()), 'tracts_share_one': int((t['d25|' + k] == 1).sum()),
               'tracts_share_between': int(t['d25|' + k].between(0, 1, inclusive='neither').sum()), 'households_in_band': (t.hh * t['d25|' + k]).sum(),
               'households_in_band_from_tracts_all_in_band': (t.hh * t['d25|' + k])[t['d25|' + k] == 1].sum()} for k in BAND_LABEL]) \
  .to_csv(os.path.join(OUT, 'band_share_distribution.csv'), index=False)

# 3. Bills and electricity use.
AC = 'bill households report (ACS)'; HC = 'state, density, income, housing and climate'
t['lb300'] = np.log(12 * (t.elec_cost_month + t.elec_cost_ge250_share * (300 - 325))); t['lb400'] = np.log(12 * (t.elec_cost_month + t.elec_cost_ge250_share * (400 - 325)))
B = [gradient(t, 'lb', fe=fe, x=x, w='wb', spec=s, plants=DEFS['d25'], outcome=AC)
     for s, fe, x in SPEC[:3] + [(HC, ('state',), CTRL + HOUSE), ('county, density, income, housing and climate', ('county_fips',), CTRL + HOUSE)]]
B.append(gradient(t, 'lb', fe=('state',), x=CTRL + HOUSE + ['lp'], w='wb', spec='state, density, income, housing, climate and price', plants=DEFS['d25'], outcome=AC))
B.append(gradient(t, 'lb', fe=('state',), x=CTRL + HOUSE, w='wb', centre=True, spec=HC + '; distance from tract centres', plants=DEFS['d25'], outcome=AC))
B.append(gradient(t[t.aland_km2 <= 10], 'lb', fe=('state',), x=CTRL + HOUSE, w='wb', spec=HC + '; tracts of 10 km2 or less', plants=DEFS['d25'], outcome=AC))
B.append(gradient(ring, 'lb', fe=('county_fips',), x=CTRL + HOUSE, w='wb', bands=NEAR[:2], spec='county, density, income, housing and climate; residents within 10 km, reference 5-10 km',
                  plants=DEFS['d25'], outcome=AC))
# The top band of the ACS bill is open (250 USD per month or more) and is set to 325. These rows set it to 300
# and to 400 instead.
for y, v in [('lb300', 300), ('lb400', 400)]:
    for s, fe, x in [('state', ('state',), ()), (HC, ('state',), CTRL + HOUSE)]:
        B.append(gradient(t, y, fe=fe, x=x, w='wb', spec=f'{s}; top band at {v} USD a month', plants=DEFS['d25'], outcome=AC))
# Share of households in the lowest band, in the top band and not charged for electricity (percentage points).
for y, lab in [('elec_cost_lt100_share', 'share of paying households billed under 100 USD a month'), ('elec_cost_ge250_share', 'share of paying households billed 250 USD a month or more'),
               ('elec_not_charged_share', 'share of households with electricity in the rent or not charged')]:
    for s, fe, x in [(ST, ('state',), CTRL), (HC, ('state',), CTRL + HOUSE)]:
        B.append(gradient(t, y, fe=fe, x=x, w='hh' if 'not_charged' in y else 'wb', scale=100.0, spec=s, plants=DEFS['d25'], outcome=lab))
for y, lab in [('lub', 'average bill of the utility'), ('lu', 'average use of the utility'), ('llb', 'bill modelled by LEAD')]:
    for s, fe, x in SPEC[:3]:
        B.append(gradient(t, y, fe=fe, x=x, spec=s, plants=DEFS['d25'], outcome=lab))
for col, lab in DEFS.items():
    if col != 'd25': B.append(gradient(t, 'lb', col=col, fe=('state',), x=CTRL + HOUSE, w='wb', spec=HC, plants=lab, outcome=AC))
B = pd.concat(B, ignore_index=True); B.to_csv(os.path.join(OUT, 'bill_gradient.csv'), index=False)

# Decomposition of the change in the bill difference between 'state' and 'state + controls' (Gelbach 2016).
# The part of each control is its difference across bands multiplied by its coefficient in the full model. The
# parts add up to the change in the band coefficient.
GROUPS_Z = {'density': ['ld'], 'income': ['li'], 'type and size of home': ['detached_share', 'mobile_home_share', 'multi5_share', 'med_rooms', 'built_pre1980_share', 'hh_size'],
            'renting': ['renter_share'], 'electric heating': ['elec_heat_share'], 'climate': ['hdd', 'cdd']}
Zs = [z for g in GROUPS_Z.values() for z in g]; XB = ['b_' + k for k in NEAR]
d = pd.concat([t[['lb', 'wb', 'state'] + Zs], shares(t)[NEAR].add_prefix('b_')], axis=1).dropna()
base = fe_ols(d, 'lb', XB, fe=['state'], w='wb', cluster='state'); full = fe_ols(d, 'lb', XB + Zs, fe=['state'], w='wb', cluster='state')
gam = {z: fe_ols(d, z, XB, fe=['state'], w='wb', cluster='state').coef for z in Zs}
rows = []
for k in NEAR:
    rows.append({'band': k, 'part': 'difference with state effects only', 'log_points_x100': 100 * base.loc['b_' + k, 'coef']})
    for g, zs in GROUPS_Z.items():
        rows.append({'band': k, 'part': g, 'log_points_x100': 100 * sum(gam[z]['b_' + k] * full.loc[z, 'coef'] for z in zs)})
    rows.append({'band': k, 'part': 'difference with all of them held constant', 'log_points_x100': 100 * full.loc['b_' + k, 'coef']})
BD = pd.DataFrame(rows); BD.to_csv(os.path.join(OUT, 'bill_decomposition.csv'), index=False)

# 4. Burden, in percentage points.
Q = []
for y, lab, w in [('burden_acs_pct', 'ACS bill over median income', 'wb'), ('lead_elec_burden_pct', 'LEAD, all households', 'lead_households'),
                  ('lead_low_elec_burden_pct', 'LEAD, households at or below 80% of area median income', 'lead_low_households')]:
    d = t[t[y].between(0, 50)]
    for s, fe, x in [('raw', (), ()), ('state', ('state',), ()), ('state and density', ('state',), ['ld']), ('county and density', ('county_fips',), ['ld']),
                     ('state, density, housing and climate', ('state',), ['ld'] + HOUSE)]:
        Q.append(gradient(d, y, fe=fe, x=x, w=w, scale=1.0, spec=s, plants=DEFS['d25'], outcome=lab))
pd.concat(Q, ignore_index=True).to_csv(os.path.join(OUT, 'burden_gradient.csv'), index=False)

# Bill and burden by income band and distance band, from the LEAD cells.
C = pd.read_parquet(os.path.join(PROC, 'lead_tract_cells.parquet'))
S5 = shares(t).set_index(t.geoid); S5b = shares(t[t.geoid_2020.notna()]).set_index(t.geoid_2020.dropna())
S5 = pd.concat([S5, S5b[~S5b.index.isin(S5.index)]])
cols = ['units', 'hincp_x_units', 'elep_x_units', 'gasp_x_units', 'fulp_x_units', 'hincp_units', 'elep_units']
C = C[C.geoid.isin(S5.index)]; out = []
for k in BAND_LABEL:
    x = C[cols].mul(C.geoid.map(S5[k]).to_numpy(), axis=0); x['ami'] = C.ami.to_numpy()
    g = x.groupby('ami')[cols].sum().reset_index(); a = x[cols].sum().to_frame().T.assign(ami='all')
    out.append(pd.concat([g, a], ignore_index=True).assign(band=k))
g = pd.concat(out, ignore_index=True)
g['households'] = g.units; g['income_per_hh'] = g.hincp_x_units / g.hincp_units; g['elec_per_hh'] = g.elep_x_units / g.elep_units
g['elec_burden_pct'] = 100 * g.elep_x_units / g.hincp_x_units
g['energy_burden_pct'] = 100 * (g.elep_x_units + g.gasp_x_units + g.fulp_x_units) / g.hincp_x_units
g[['ami', 'band', 'households', 'income_per_hh', 'elec_per_hh', 'elec_burden_pct', 'energy_burden_pct']].to_csv(os.path.join(OUT, 'burden_by_income.csv'), index=False)

# 5. Sources of the raw price gap.
# Each household is given the mean price of its state, and then the mean price of its state and owner type.
# The gap in these means between near households (<5 km) and far households (>25 km) gives the part between
# states and the part between owner types.
# Share of residents within 5 km and share beyond 25 km.
t['near5'] = t['d25|0-2 km'] + t['d25|2-5 km']; t['far25'] = t['d25|>25 km']
ps = t.groupby('state').apply(lambda d: wmean(d.res_price, d.hh), include_groups=False)
pk = t.groupby(['state', 'kind']).apply(lambda d: wmean(d.res_price, d.hh), include_groups=False)
t['p_state'] = t.state.map(ps); t['p_state_kind'] = pd.MultiIndex.from_frame(t[['state', 'kind']]).map(pk)
gap = lambda c: wmean(t[c], t.hh * t.near5) - wmean(t[c], t.hh * t.far25)
raw, bs, bk = gap('res_price'), gap('p_state'), gap('p_state_kind')
# The same split in the other order: owner types first, then states within owner types.
pn = t.groupby('kind').apply(lambda d: wmean(d.res_price, d.hh), include_groups=False); t['p_kind'] = t.kind.map(pn)
bn = gap('p_kind')
D = pd.DataFrame({'order': ['states first'] * 4 + ['owner types first'] * 4,
                  'part': ['raw gap, within 5 km minus beyond 25 km', 'between states', 'between owner types within states', 'within state and owner type',
                           'raw gap, within 5 km minus beyond 25 km', 'between owner types', 'between states within owner types', 'within state and owner type'],
                  'cents_per_kwh': [raw, bs, bk - bs, raw - bk, raw, bn, bk - bn, raw - bk]}); D['share_of_gap'] = D.cents_per_kwh / raw
D['price_near'] = wmean(t.res_price, t.hh * t.near5); D['price_far'] = wmean(t.res_price, t.hh * t.far25)
D.to_csv(os.path.join(OUT, 'gap_decomposition.csv'), index=False)

# How much of the spread of tract prices within states comes from the estimated energy price.
# This is the household-weighted standard deviation of the log price around the state mean, for all customers
# and for bundled customers, on tracts that have both prices.
rows = []
for v, lab in [(1, 'retail-choice states'), (0, 'states without retail choice')]:
    d = t[(t.choice_state == v) & t.lpb.notna()].copy()
    for c in ['lp', 'lpb']: d[c + '_w'] = d[c] - d.groupby('state')[c].transform(lambda x: np.average(x, weights=d.loc[x.index, 'hh']))
    rows.append({'states': lab, 'households': d.hh.sum(), 'households_share_with_bundled_price': d.hh.sum() / t.hh[t.choice_state == v].sum(),
                 'sd_within_state_all_customers': np.sqrt(wmean(d.lp_w ** 2, d.hh)), 'sd_within_state_bundled': np.sqrt(wmean(d.lpb_w ** 2, d.hh)),
                 'households_within_5km_share': (d.hh * d.near5).sum() / d.hh.sum(), 'supplier_share_mean': wmean(d.supplier_share_state, d.hh)})
pd.DataFrame(rows).to_csv(os.path.join(OUT, 'choice_variance.csv'), index=False)

# 6. Results for each state.
rows = []
for s, d in t.groupby('state'):
    n, f = d.near5, d.far25; far_ok = (d.hh * f).sum() >= 0.02 * d.hh.sum()
    # In states with almost no households beyond 25 km, use the households beyond 10 km.
    if not far_ok: f = d['d25|10-25 km'] + d['d25|>25 km']
    rows.append({'state_fips': s, 'households': d.hh.sum(), 'share_within_5km': (d.hh * n).sum() / d.hh.sum(), 'far_is': '>25 km' if far_ok else '>10 km',
                 'price_near': wmean(d.res_price, d.hh * n), 'price_far': wmean(d.res_price, d.hh * f), 'bill_near': wmean(d.bill_acs, d.wb * n),
                 'bill_far': wmean(d.bill_acs, d.wb * f), 'burden_near': wmean(d.burden_acs_pct, d.wb * n), 'burden_far': wmean(d.burden_acs_pct, d.wb * f),
                 'utilities': d.utility_id_eia.nunique()})
S = pd.DataFrame(rows); S['price_gap_pct'] = 100 * (S.price_near / S.price_far - 1); S['bill_gap_pct'] = 100 * (S.bill_near / S.bill_far - 1)
S.to_csv(os.path.join(OUT, 'state_gradient.csv'), index=False)

# 7. Distance from the tract centre to the nearest plant that the tract's own utility runs.
t['own_band'] = np.where(t.d_own.isna(), 'runs no plant', band(t.d_own.fillna(0)).astype(str))
for k in BAND_LABEL: t['o_' + k] = (t.own_band == k).astype(float)
ox = ['o_' + k for k in BAND_LABEL]
rows = []
for s, fe, x in [('state', ['state'], []), (ST, ['state'], CTRL), ('state by owner type, density and income', ['sk'], CTRL)]:
    d = t.dropna(subset=['lp', 'hh', 'utility_id_eia'] + x)
    r = fe_ols(d, 'lp', ox + x, fe=fe, w='hh', cluster='state')
    for k in BAND_LABEL:
        rows.append({'spec': s, 'own_plant_distance': k, 'coef': 100 * r.loc['o_' + k, 'coef'], 'se': 100 * r.loc['o_' + k, 'se'], 'p': r.loc['o_' + k, 'p'],
                     'households_share': d.hh[d.own_band == k].sum() / d.hh.sum(), 'n': r.attrs['n']})
    # Among households within 5 km of a plant: whether the plant is in the territory of their utility, and
    # whether their utility runs it.
    d5 = d[d.d25 <= 5]
    r = fe_ols(d5, 'lp', ['near_same_utility', 'near_run_by_own_utility'] + x, fe=fe, w='hh', cluster='state')
    for k in ['near_same_utility', 'near_run_by_own_utility']:
        rows.append({'spec': s + '; within 5 km', 'own_plant_distance': k, 'coef': 100 * r.loc[k, 'coef'], 'se': 100 * r.loc[k, 'se'], 'p': r.loc[k, 'p'],
                     'households_share': wmean(d5[k], d5.hh), 'n': r.attrs['n']})
pd.DataFrame(rows).to_csv(os.path.join(OUT, 'own_utility_gradient.csv'), index=False)

# 8. Every year since 2001, with the plants and prices of that year, the tract-utility shares of YEAR, and
# distance from tract centres.
X = pd.read_parquet(os.path.join(PROC, 'tract_utility_shares.parquet'), columns=['geoid', 'utility_id_eia', 'state', 'share'])
UY = pd.read_csv(os.path.join(PROC, 'utility_year.csv'), usecols=['utility_id_eia', 'state', 'year', 'res_price'])
PY = pd.read_parquet(os.path.join(PROC, 'plant_year.parquet'), columns=['plant_id', 'year', 'lat', 'lon', 'cap_mw'])
GRP = {'all': slice(None), 'investor-owned': t.kind == 'iou', 'cooperative': t.kind == 'coop', 'public power': t.kind == 'public',
       'retail-choice states': t.choice_state == 1, 'states without retail choice': t.choice_state == 0}


def centre_bands(d, fe, x=CTRL, cluster='state'):
    """Return the coefficients and standard errors of the 0-2 km and 2-5 km bands for the log price of one year.
    Distance is measured from tract centres to the plants of that year."""
    b = band(d.dy).astype(str); D = pd.DataFrame({'b_' + k: (b == k).astype(float) for k in NEAR}, index=d.index)
    r = fe_ols(pd.concat([d, D], axis=1), 'lpy', list(D.columns) + list(x), fe=list(fe), w='hh', cluster=cluster)
    return [100 * r.loc['b_' + NEAR[0], 'coef'], 100 * r.loc['b_' + NEAR[0], 'se'], 100 * r.loc['b_' + NEAR[1], 'coef'], 100 * r.loc['b_' + NEAR[1], 'se']]


rows, grp, stack = [], [], []
for y in YEARS:
    m = X.merge(UY[UY.year == y], on=['utility_id_eia', 'state']).dropna(subset=['res_price'])
    m['ps'] = m.res_price * m.share
    g = m.groupby('geoid')[['ps', 'share']].sum()
    d = t[['geoid', 'state', 'sk', 'hh', 'lat', 'lon', 'ld', 'li', 'utility_id_eia']].copy(); d['price'] = d.geoid.map(g.ps / g.share); d['lpy'] = np.log(d.price)
    p = PY[(PY.year == y) & (PY.cap_mw >= 25)]
    d['dy'] = nearest_km(tree(p.lat, p.lon), d.lat, d.lon)[0][:, 0]
    near, far = d[d.dy <= 5], d[d.dy > 25]
    c = centre_bands(d, ['state']); ck = centre_bands(d, ['sk'])
    rows.append({'year': y, 'plants': len(p), 'households_within_5km_share': near.hh.sum() / d.hh.sum(), 'price_near': wmean(near.price, near.hh),
                 'price_far': wmean(far.price, far.hh), 'within_state_0_2km': c[0], 'se_0_2km': c[1], 'within_state_2_5km': c[2], 'se_2_5km': c[3],
                 'within_state_owner_0_2km': ck[0], 'se_owner_0_2km': ck[1],
                 'households_with_price_share': d.hh[d.price.notna()].sum() / d.hh.sum()})
    for k, msk in GRP.items():
        if k == 'all': continue
        c = centre_bands(d[msk], ['state']); grp.append({'year': y, 'group': k, 'within_state_0_2km': c[0], 'se_0_2km': c[1], 'within_state_2_5km': c[2], 'se_2_5km': c[3]})
    stack.append(d[['geoid', 'state', 'hh', 'ld', 'li', 'lpy', 'dy']].assign(year=y))
Yr = pd.DataFrame(rows); Yr['raw_gap_pct'] = 100 * (Yr.price_near / Yr.price_far - 1)
Yr.to_csv(os.path.join(OUT, 'gradient_by_year.csv'), index=False)
pd.DataFrame(grp).to_csv(os.path.join(OUT, 'gradient_by_year_groups.csv'), index=False)
# Pooled periods, with state-by-year effects, a separate slope of the controls in each year, and clusters by
# state.
Sk = pd.concat(stack, ignore_index=True); Sk['sy'] = Sk.state + '_' + Sk.year.astype(str)
kind = t.set_index('geoid').kind; choice = t.set_index('geoid').choice_state
rows = []
for a, b in [(2001, 2010), (2011, 2020), (2021, 2024), (2001, 2020), (2001, 2024)]:
    d = Sk[Sk.year.between(a, b)].copy(); xs = []
    for y in range(a, b + 1):
        for c in CTRL: d[f'{c}_{y}'] = d[c].where(d.year == y, 0.0); xs.append(f'{c}_{y}')
    for k, msk in [('all', None), ('investor-owned', d.geoid.map(kind) == 'iou'), ('cooperative', d.geoid.map(kind) == 'coop'), ('public power', d.geoid.map(kind) == 'public'),
                   ('retail-choice states', d.geoid.map(choice) == 1), ('states without retail choice', d.geoid.map(choice) == 0)]:
        c = centre_bands(d if msk is None else d[msk], ['sy'], x=xs)
        rows.append({'period': f'{a}-{b}', 'group': k, 'within_state_0_2km': c[0], 'se_0_2km': c[1], 'within_state_2_5km': c[2], 'se_2_5km': c[3]})
Pd = pd.DataFrame(rows); Pd['mde_80'] = 2.8 * Pd.se_0_2km; Pd.to_csv(os.path.join(OUT, 'gradient_periods.csv'), index=False)

show = lambda d: ' | '.join(f"{r.band}: {r.coef:+.2f} ({r.se:.2f})" for r in d.itertuples())
print('price,', ', '.join(f'{k} {v:.2f}' for k, v in zip(BAND_LABEL, pd.read_csv(os.path.join(OUT, 'band_profile.csv')).query("plants == '25 MW or more'").res_price)))
for s in ['raw', 'state', ST, ST + '; clustered by utility', ST + '; distance from tract centres', CO, CO + '; residents within 10 km, reference 5-10 km']:
    print('log price |', s, '|', show(P[(P.spec == s) & (P.plants == DEFS['d25'])]))
for k in ['iou', 'coop', 'public']: print('log price |', KIND_LABEL[k], '|', show(P[(P.spec == ST + '; ' + KIND_LABEL[k]) & (P.plants == DEFS['d25'])]))
print(I.round(2).T.to_string())
for s in ['raw', 'state', HC, HC + '; distance from tract centres']:
    print('log bill  |', s, '|', show(B[(B.spec == s) & (B.plants == DEFS['d25']) & (B.outcome == AC)]))
print(BD[BD.band == '0-2 km'].round(2).to_string(index=False))
print(D.round(3).to_string(index=False))
print(Yr[Yr.year.isin([2001, 2005, 2010, 2015, 2020, 2022, 2024])][['year', 'households_within_5km_share', 'raw_gap_pct', 'within_state_0_2km', 'se_0_2km', 'within_state_owner_0_2km', 'se_owner_0_2km']].round(2).to_string(index=False))
print(Pd.round(2).to_string(index=False))
print('states where households within 5 km pay less than far ones:', int((S.price_gap_pct < 0).sum()), 'of', int(S.price_gap_pct.notna().sum()))

# 9. Income and poverty near plants, within states.
# For tracts, compare residents within 5 km of a plant of 25 MW or more with the other residents of the state.
# For counties, compare counties that have a plant of 25 MW or more with the other counties of the state.
t['pov'] = 100 * t.poverty_rate
Pl = pd.read_csv(os.path.join(PROC, 'plants.csv'), dtype={'county_fips': str}); Pl = Pl[Pl.cap_mw >= 25]
g = t.groupby('county_fips_2020')
K = pd.DataFrame({'state': g.state.first(), 'households': g.hh.sum(), 'income': g.apply(lambda d: wmean(d.med_hh_income, d.hh), include_groups=False),
                  'density': g['pop'].sum() / g.aland_km2.sum()})
K['cap_mw'] = Pl.groupby('county_fips').cap_mw.sum().reindex(K.index).fillna(0); K['host'] = (K.cap_mw > 0).astype(float)
K['li'] = np.log(K.income); K['ld'] = np.log(K.density.clip(lower=0.01))
rows = []
for y, lab, sc in [('li', 'tract median household income, log x 100', 100.0), ('pov', 'tract poverty rate, points', 1.0), ('nonwhite_share', 'people of colour, points', 100.0)]:
    for x, cl in [([], 'state'), (['ld'], 'state and density')]:
        r = fe_ols(t, y, ['near5'] + x, fe=['state'], w='pop', cluster='state')
        rows.append({'unit': 'tract', 'term': 'residents within 5 km of a plant', 'outcome': lab, 'controls': cl, 'weights': 'people', 'coef': sc * r.loc['near5', 'coef'],
                     'se': sc * r.loc['near5', 'se'], 'p': r.loc['near5', 'p'], 'n': r.attrs['n'], 'treated': (t['pop'] * t.near5).sum() / 1e6})
for x, cl in [([], 'state'), (['ld'], 'state and density')]:
    for w, wl in [('households', 'households'), (None, 'each county counts once')]:
        r = fe_ols(K.reset_index(), 'li', ['host'] + x, fe=['state'], w=w, cluster='state')
        rows.append({'unit': 'county', 'term': 'county hosts a plant', 'outcome': 'county income, log x 100', 'controls': cl, 'weights': wl, 'coef': 100 * r.loc['host', 'coef'],
                     'se': 100 * r.loc['host', 'se'], 'p': r.loc['host', 'p'], 'n': r.attrs['n'], 'treated': int(K.host.sum())})
pd.DataFrame(rows).to_csv(os.path.join(OUT, 'poverty_near_plants.csv'), index=False)
rows = []
for s, d in t.groupby('state'):
    wn, wf = d['pop'] * d.near5, d['pop'] * (1 - d.near5); k = K[K.state == s]; h = k[k.host > 0]
    rows.append({'state_fips': s, 'households': d.hh.sum(), 'share_within_5km': (d.hh * d.near5).sum() / d.hh.sum(),
                 'poverty_near': wmean(d.poverty_rate, wn), 'poverty_rest': wmean(d.poverty_rate, wf),
                 'income_near': wmean(d.med_hh_income, wn), 'income_rest': wmean(d.med_hh_income, wf),
                 'counties': len(k), 'host_counties': len(h), 'capacity_gw': k.cap_mw.sum() / 1e3,
                 'host_income_over_state': wmean(h.income, h.cap_mw) / wmean(k.income, k.households) if len(h) else np.nan,   # weighted by capacity
                 'capacity_share_below_median_county': k.cap_mw[k.income < k.income.median()].sum() / k.cap_mw.sum() if k.cap_mw.sum() > 0 else np.nan,
                 'capacity_share_below_county_of_median_household': k.cap_mw[k.income < wmedian(k.income, k.households)].sum() / k.cap_mw.sum() if k.cap_mw.sum() > 0 else np.nan})
V = pd.DataFrame(rows); V['poverty_gap_points'] = 100 * (V.poverty_near - V.poverty_rest); V['income_gap_pct'] = 100 * (V.income_near / V.income_rest - 1)
V.to_csv(os.path.join(OUT, 'poverty_by_state.csv'), index=False)
