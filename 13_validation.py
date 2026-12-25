#!/usr/bin/env python3
"""
Check the input data and the main results.

Each check compares one value with an allowed range and is saved as one row.
    1   prices of utilities against the raw EIA-861 sales files (2020, 2023)
    2   national price in 2001, 2010, 2022 and 2024 (revenue divided by sales, all sellers), and the number of customers
    3   tract table: people, households, distance bands, one row for each tract, range of prices
    4   households placed with each utility against the customers that the utility reports
    5   distances from the search tree against great-circle distances, for a sample of tracts
    6   three measures of the bill: ACS, EIA-861 and LEAD
    7   regression routine against least squares with dummy variables, and its clustered standard errors against statsmodels
    8   event study with the plant openings given to random utilities of the same state (1,000 draws)
    9   tracts of earlier censuses: people, centres, poverty rate, states
    10  block groups of 2000, 2010 and 2020 and blocks of 2020: people against published counts, band shares of tracts
    11  concentration among counties, and the bill decomposition
    12  event-study estimators on a simulated panel with a known effect
    13  results with one state left out, rate schedules, price zones, bills and programmes that were checked by hand
    14  public power, tariff gap, adjusted p-values of the event-study subgroups, targeted credits
    15  p-values with the null hypothesis imposed, county series, new sites, hosts with a single event, credit per household
    16  public power in counties that contain both sides of the comparison, and new sites against older sites
    17  further checks of the price and of the rate search, and hosting by plants of 25 MW or more
    18  distance words in the rate records, storage sites, and the tariff gap without two New York utilities
The ranges are tolerances set for this project. They are not external standards.
If a file needed for check 1, 17 or 18 is missing, the check is listed as skipped and `passed` is left empty.

Output:
    results/validation.csv           one row for each check
    results/validation_placebo.csv   the event study with random hosts (check 8)
"""
import glob, zipfile
import numpy as np, pandas as pd
from common import *
import did

R = []
def check(group, what, value, lo, hi):
    """Record one check. It passes if the value lies between lo and hi."""
    ok = bool(np.isfinite(value) and lo <= value <= hi)
    R.append({'check': group, 'what': what, 'value': value, 'lowest_allowed': lo, 'highest_allowed': hi, 'passed': ok})
    print(('ok   ' if ok else 'FAIL ') + f'{group:10s} {what}: {value:.6g}')


def skip(group, what, why):
    """Record a check that could not be run, with the reason."""
    R.append({'check': group, 'what': what, 'value': np.nan, 'lowest_allowed': np.nan, 'highest_allowed': np.nan, 'passed': None, 'skipped': why})
    print(f'skip {group:10s} {what}: {why}')


U = pd.read_csv(os.path.join(PROC, 'utility_year.csv'))
t = pd.read_parquet(os.path.join(PROC, 'tracts.parquet'))

# 1. Raw EIA-861 files.
for y in (2020, 2023):
    f = os.path.join(RAW, 'eia861', f'f861{y}.zip')
    if not os.path.exists(f):
        skip('eia861', f'{y}: utility prices vs the raw file', 'data_raw/eia861/f861' + f'{y}.zip not found'); continue
    with zipfile.ZipFile(f) as z:
        raw = pd.read_excel(z.open(f'Sales_Ult_Cust_{y}.xlsx'), sheet_name='States', header=2)
    raw = raw.iloc[:, [1, 3, 6, 7, 8, 9, 10, 11]]; raw.columns = ['id', 'part', 'state', 'own', 'ba', 'rev', 'mwh', 'cust']
    raw = raw[raw.part.isin(['A', 'C']) | raw.part.isna()].copy()
    for c in ['id', 'rev', 'mwh', 'cust']: raw[c] = pd.to_numeric(raw[c], errors='coerce')
    raw = raw[(raw.mwh > 0) & ~raw.id.isin([88888, 99999])]
    # Thousand USD divided by MWh, converted to cents per kWh.
    a = raw[raw.part == 'A'].groupby(['id', 'state'])[['rev', 'mwh', 'cust']].sum(); a['price'] = 100 * a.rev / a.mwh
    a.index.names = ['utility_id_eia', 'state']
    b = U[(U.year == y) & (U.choice_share == 0) & (U.short_form != 1) & (U.kind != 'rep')].set_index(['utility_id_eia', 'state'])
    m = a.join(b[['res_price', 'res_customers']], how='inner')
    check('eia861', f'{y}: bundled utilities matched to the raw file', len(m), 800, 5000)
    check('eia861', f'{y}: largest price difference from the raw file, c/kWh', (m.price - m.res_price).abs().max(), 0, 0.005)
    check('eia861', f'{y}: customers in the table over customers in the raw file', m.res_customers.sum() / m.cust.sum(), 0.999, 1.001)

# 2. National price.
for y in (2001, 2010, 2022, 2024):
    d = U[U.year == y]
    check('national', f'{y}: revenue over sales, c/kWh', d.res_revenue.sum() / d.res_mwh.sum() / 10, {2001: 8.3, 2010: 11.3, 2022: 14.8, 2024: 16.2}[y],
          {2001: 8.9, 2010: 11.8, 2022: 15.3, 2024: 16.8}[y])
d = U[U.year == YEAR]
check('national', 'residential customers in the table, million', d.res_customers.sum() / 1e6, 130, 145)

# 3. Tract table.
check('tracts', 'tracts listed twice', int(t.geoid.duplicated().sum()), 0, 0)
check('tracts', 'people, million', t['pop'].sum() / 1e6, 325, 340)
check('tracts', 'households, million', t.hh.sum() / 1e6, 120, 135)
check('tracts', 'share of people with a utility price', t['pop'][t.res_price.notna()].sum() / t['pop'].sum(), 0.995, 1.0)
check('tracts', 'lowest price, c/kWh', t.res_price.min(), 2, 60); check('tracts', 'highest price, c/kWh', t.res_price.max(), 2, 150)
check('tracts', 'share of households paying more than 50 c/kWh', t.hh[t.res_price > 50].sum() / t.hh.sum(), 0, 0.001)
check('tracts', 'band shares add to one', t.groupby('band')['pop'].sum().sum() / t['pop'].sum(), 0.999999, 1.000001)
check('tracts', 'household-weighted price over customer-weighted price of utilities', wmean(t.res_price, t.hh) / wmean(d.res_price, d.res_customers), 0.98, 1.02)
check('tracts', 'share of households with a reported electricity bill', t.hh[t.bill_acs.notna()].sum() / t.hh.sum(), 0.97, 1.0)
check('tracts', 'LEAD households over ACS households', t.lead_households.sum() / t.households.sum(), 0.93, 1.05)

# 4. Service territories.
K = pd.read_csv(os.path.join(OUT, 'territory_check.csv'))
check('territory', 'households placed against customers, total mismatch', (K.households_placed - K.customers_scaled).abs().sum() / K.customers_scaled.sum(), 0, 0.03)
check('territory', 'customers at utilities placed within 10%', K.customers_scaled[(K.ratio - 1).abs() <= 0.1].sum() / K.customers_scaled.sum(), 0.9, 1.0)
check('territory', 'tracts served by one utility', (t.main_share >= 0.99).mean(), 0.9, 1.0)
files = [f for e in ('gpkg', 'geojson', 'shp') for f in sorted(glob.glob(os.path.join(RAW, 'service_territories', '*.' + e)))]
if files:
    check('territory', 'households whose main utility is mapped over the tract centre', wmean(t.main_mapped, t.hh), 0.85, 1.0)
    check('territory', 'correlation of the price with the price under county lists alone', t[['res_price', 'res_price_list']].corr().iat[0, 1], 0.85, 1.0)
    check('territory', 'correlation of the price with the price under mapped territories taken as exact', t[['res_price', 'res_price_map']].corr().iat[0, 1], 0.85, 1.0)

# 5. Distances.
P = pd.read_csv(os.path.join(PROC, 'plants.csv')); P = P[P.cap_mw >= 25]
s = t.sample(300, random_state=1)
la, lo = np.radians(s.lat.to_numpy())[:, None], np.radians(s.lon.to_numpy())[:, None]; pa, po = np.radians(P.lat.to_numpy())[None], np.radians(P.lon.to_numpy())[None]
h = np.sin((pa - la) / 2) ** 2 + np.cos(la) * np.cos(pa) * np.sin((po - lo) / 2) ** 2
direct = (2 * R_EARTH * np.arcsin(np.sqrt(h))).min(axis=1)
check('distance', 'largest gap between tree and direct distance for 300 tracts, km', np.abs(direct - s.d25.to_numpy()).max(), 0, 0.01)

# 6. Three measures of the bill.
a = t.dropna(subset=['bill_acs', 'res_bill', 'utility_id_eia'])
g = a.groupby(['utility_id_eia', 'state_fips'])
u = pd.DataFrame({'acs': g.apply(lambda d: wmean(d.bill_acs, d.elec_charged_hh), include_groups=False),
                  'eia': g.apply(lambda d: wmean(d.res_bill, d.hh), include_groups=False), 'hh': g.hh.sum()}).dropna()
u = u[u.hh >= 5000]
w = u.hh / u.hh.sum(); cw = lambda x, y: (w * (x - (w * x).sum()) * (y - (w * y).sum())).sum() / np.sqrt((w * (x - (w * x).sum()) ** 2).sum() * (w * (y - (w * y).sum()) ** 2).sum())
check('bills', 'utilities compared (5,000 households or more)', len(u), 300, 5000)
check('bills', 'correlation of the ACS bill with the EIA-861 bill across utilities, household-weighted', cw(u.acs, u.eia), 0.6, 1.0)
check('bills', 'ACS bill over EIA-861 bill, all households', wmean(a.bill_acs, a.elec_charged_hh) / wmean(a.res_bill, a.hh), 0.8, 1.4)
b = t.dropna(subset=['bill_acs', 'lead_elec_per_hh'])
check('bills', 'correlation of the ACS bill with the LEAD bill across tracts', np.corrcoef(b.bill_acs, b.lead_elec_per_hh)[0, 1], 0.5, 1.0)

# 7. Regression routine.
s = t.dropna(subset=['res_price', 'pop_density_km2', 'med_hh_income', 'utility_id_eia']).sample(6000, random_state=2).copy()
s['lp'] = np.log(s.res_price); s['ld'] = np.log(s.pop_density_km2.clip(lower=0.1)); s['li'] = np.log(s.med_hh_income); s['near'] = (s.d25 <= 5).astype(float)
r = fe_ols(s, 'lp', ['near', 'ld', 'li'], fe=['state_fips'], w='hh', cluster='utility_id_eia')
Dm = pd.get_dummies(s.state_fips, dtype=float).to_numpy(); X = np.c_[s[['near', 'ld', 'li']].to_numpy(float), Dm]; sw = np.sqrt(s.hh.to_numpy(float))
beta = np.linalg.lstsq(X * sw[:, None], s.lp.to_numpy() * sw, rcond=None)[0][:3]
check('regression', 'largest gap between the routine and least squares with dummies', np.abs(beta - r.coef.to_numpy()).max(), 0, 1e-8)
# Compare the clustered standard errors with those of statsmodels (weighted least squares with state dummies,
# CR1 by utility).
# statsmodels counts the state dummies in its small-sample factor, and the routine does not. The adjustment
# `adj` removes this difference.
import statsmodels.api as sm
m = sm.WLS(s.lp.to_numpy(), X, weights=s.hh.to_numpy(float)).fit(cov_type='cluster', cov_kwds={'groups': pd.factorize(s.utility_id_eia)[0]})
k_fe = Dm.shape[1]; adj = np.sqrt((len(s) - 3) / (len(s) - 3 - k_fe))
check('regression', 'largest relative gap between clustered standard errors of the routine and of statsmodels', np.abs(m.bse[:3] / adj / r.se.to_numpy() - 1).max(), 0, 1e-6)

# 8. Event study with random hosts.
EV = pd.read_csv(os.path.join(PROC, 'plant_events.csv')); HOST = pd.read_csv(os.path.join(PROC, 'plant_utility.csv')).set_index('plant_id')
us = lambda d: d.utility_id_eia.astype(int).astype(str) + '_' + d.state
V = U[(U.kind != 'rep') & (U.short_form != 1)].copy(); V['us'] = us(V); n = V.groupby('us').year.nunique(); V = V[V.us.isin(n.index[n == len(YEARS)])]; V['lp'] = np.log(V.res_price)
E = EV.groupby(['plant_id', 'year', 'event']).agg(mw=('mw', 'sum'), fips=('county_fips', 'first'), state=('state', 'first'), operator=('utility_id_eia', 'first')).reset_index()
# The same openings as in 09_event_study.py.
E = E[(E.mw >= 100) & E.fips.notna() & E.year.between(2002, 2024) & (E.event == 'opening')]
E['host'] = E.plant_id.map(HOST.host_utility_id); E = E.dropna(subset=['host']); E['state'] = E.plant_id.map(HOST.host_state); E['us'] = E.host.astype(int).astype(str) + '_' + E.state
E = E[E.us.isin(set(V.us))].reset_index(drop=True)
rng = np.random.default_rng(7); pool = V.drop_duplicates('us').groupby('state').us.apply(list).to_dict(); rows = []
# The host utilities. In each draw, all openings of a host move together to the same utility.
hs = E.drop_duplicates('us')[['us', 'state']]
for label, own in [('openings, all plants', np.ones(len(E), bool)), ('openings, plant operated by the host utility', (E.operator == E.host).to_numpy())]:
    po = did.stacked(V, E[own].groupby('us').year.min(), E[['us', 'year']], 'lp')[1]; est, se = po.loc['post', 'coef'], po.loc['post', 'se']
    draws = []
    # Give the openings of each host to one random utility of its state. No two hosts get the same utility.
    for _ in range(1000):
        m = {}
        for s, d in hs.groupby('state'): m.update(zip(d.us, rng.choice(pool[s], size=len(d), replace=False)))
        f = E[['state', 'year']].assign(us=E.us.map(m))
        draws.append(did.stacked(V, f[own].groupby('us').year.min(), f[['us', 'year']], 'lp')[1].loc['post', 'coef'])
    draws = np.array(draws); p = (np.abs(draws) >= abs(est)).mean()
    rows.append({'events': label, 'estimate_pct': 100 * est, 'se_pct': 100 * se, 'random_mean_pct': 100 * draws.mean(), 'random_sd_pct': 100 * draws.std(ddof=1),
                 'share_of_random_draws_as_large': p, 'draws': len(draws), 'hosts': int(E[own].us.nunique()), 'hosts_in_a_draw': int(f[own].us.nunique())})
    check('placebo', f'{label}: mean of estimates with random hosts, %', 100 * draws.mean(), -0.5, 0.5)
    check('placebo', f'{label}: spread of estimates with random hosts over the reported standard error', draws.std(ddof=1) / se, 0.5, 2.0)
pd.DataFrame(rows).to_csv(os.path.join(OUT, 'validation_placebo.csv'), index=False)

# 9. Tracts of earlier censuses.
Hh = pd.read_parquet(os.path.join(PROC, 'tracts_hist.parquet'))
for y, (lo, hi), (plo, phi) in [(1990, (246, 251), (0.125, 0.137)), (2000, (278, 285), (0.118, 0.130)), (2010, (298, 310), (0.130, 0.145))]:
    # Published values: 248.7 million people (1990), 281.4 million (2000) and about 303 million (ACS
    # 2006-2010). Published poverty rates: 13.1, 12.4 and 13.8%.
    h = Hh[Hh.year == y]
    check('history', f'{y}: people in tracts, million', h['pop'].sum() / 1e6, lo, hi)
    check('history', f'{y}: share of people in tracts with a centre', h['pop'][h.lat.notna()].sum() / h['pop'].sum(), 0.995, 1.0)
    check('history', f'{y}: poverty rate, weighted by people', wmean(h.poverty_rate, h['pop']), plo, phi)
    check('history', f'{y}: states', h.state_fips.nunique(), 51, 51)

# 10. Block groups and blocks.
# Published counts: 281.4, 308.7 and 331.4 million people.
for y, (lo, hi) in [(2000, (281.0, 281.8)), (2010, (308.4, 309.1)), (2020, (331.0, 331.9))]:
    check('blocks', f'{y}: people in block groups with a centre, million', blockgroups(y)['pop'].sum() / 1e6, lo, hi)
check('blocks', '2020: people in census blocks, million', blocks2020()['pop'].sum() / 1e6, 331.0, 331.9)

BB = pd.read_parquet(os.path.join(PROC, 'tract_block_bands.parquet'))
sh = BB[[f'd25_{k}' for k in BAND_LABEL]].dropna()
check('blocks', 'tracts matched to census blocks, share', len(sh) / len(BB), 0.995, 1.0)
check('blocks', 'largest gap of the band shares of a tract from one', (sh.sum(axis=1) - 1).abs().max(), 0, 1e-9)
check('blocks', 'people in the blocks of the matched tracts, million', BB.block_people.sum() / 1e6, 329.0, 331.9)

# 11. Concentration among counties, and the bill decomposition.
HC = pd.read_csv(os.path.join(OUT, 'host_concentration.csv')); HL = pd.read_csv(os.path.join(OUT, 'host_lorenz.csv'))
k = HC[(HC.measure == 'capacity') & (HC.kind == 'all')]
check('counties', 'capacity operating at the end of 2024, GW', k[k.year == 2024].total.iat[0], 1250, 1400)
check('counties', 'curves end at all residents and all capacity', HL[HL.people_share == 1].share_held.min(), 0.999999, 1.000001)
check('counties', 'share of residents holding 25% < 50% < 75% of capacity, every year', float(((k.people_share_holding_25pct < k.people_share_holding_50pct) &
                                                                                          (k.people_share_holding_50pct < k.people_share_holding_75pct)).mean()), 1, 1)
BD = pd.read_csv(os.path.join(OUT, 'bill_decomposition.csv')); g = BD[BD.band == '0-2 km'].set_index('part').log_points_x100
check('bills', 'bill decomposition, 0-2 km: parts add to the change in the difference', abs(g.iloc[0] - g.iloc[1:-1].sum() - g.iloc[-1]), 0, 1e-6)

# 12. Event-study estimators on a simulated panel with a known effect.
# The panel has 600 units in 12 states. Of these, 150 units have an event in 2005-2018. The effect is larger
# for later events (0.020 to 0.046). Random shocks are added for each unit and for each state and year.
rng = np.random.default_rng(11); n_u = 600; yrs = np.arange(2001, 2025)
g = pd.Series(np.where(np.arange(n_u) < 150, rng.integers(2005, 2019, n_u), 0), index=np.arange(n_u).astype(str))
sim = pd.DataFrame({'us': np.repeat(g.index, len(yrs)), 'year': np.tile(yrs, n_u)}); sim['state'] = (sim.us.astype(int) % 12).astype(str)
gy = sim.us.map(g).to_numpy(); tau = np.where((gy > 0) & (sim.year >= gy), 0.02 + 0.002 * (gy - 2005), 0.0)
shock = pd.Series(rng.normal(0, 0.01, 12 * len(yrs)), index=pd.MultiIndex.from_product([[str(i) for i in range(12)], yrs]))
sim['y'] = np.repeat(rng.normal(0, 0.2, n_u), len(yrs)) + shock.reindex(pd.MultiIndex.from_frame(sim[['state', 'year']])).to_numpy() + rng.normal(0, 0.02, len(sim)) + tau
first = g[g > 0]; truth = float((0.02 + 0.002 * (first - 2005)).mean()); ev = pd.DataFrame({'us': first.index, 'year': first.to_numpy()})
est = did.stacked(sim, first, ev, 'y')[1].loc['post', 'coef']; cst = did.cs(sim[['us', 'year', 'y']], first, 'y', n_boot=20)[0].coef.iloc[-1]
check('simulation', 'stacked design: estimate minus the true mean effect (true 0.033)', est - truth, -0.004, 0.004)
check('simulation', 'group-time estimator: estimate minus the true mean effect', cst - truth, -0.006, 0.006)

# 13. One state left out, rate schedules, price zones, and checks made by hand.
PG = pd.read_csv(os.path.join(OUT, 'price_gradient.csv')); PG = PG[(PG.band == '0-2 km') & (PG.plants == '25 MW or more') & (PG.outcome == 'price')].set_index('spec')
LO = pd.read_csv(os.path.join(OUT, 'loso_price_gradient.csv')); LO = LO[(LO.group == 'all') & (LO.state_left_out == 'none')].set_index('fixed_effects')
check('states', 'all states, within states: one-state-out table minus the main estimate', LO.coef_0_2['state'] - PG.coef['state, density and income'], -1e-6, 1e-6)
check('states', 'all states, within counties: one-state-out table minus the main estimate', LO.coef_0_2['county'] - PG.coef['county, density and income'], -1e-6, 1e-6)
UC = pd.read_csv(os.path.join(OUT, 'urdb_counts.csv')).set_index('what').n
check('tariffs', 'residential schedules in force in 2022', UC.filter(like='one record per').iat[0], 5000, 6500)
check('tariffs', 'schedules in force in 2022 with a bill of 4-80 c/kWh, share', UC.filter(like='4-80').iat[0] / UC.filter(like='one record per').iat[0], 0.9, 1.0)
HT = pd.read_csv(os.path.join(OUT, 'urdb_host_terms.csv')).set_index('what').schedules
check('tariffs', 'schedules naming a host, plant or credit term that the hand review does not cover', HT['any term, not in the hand review'], 0, 0)
UV = pd.read_csv(os.path.join(OUT, 'urdb_coverage.csv'))
check('tariffs', 'households with a standard schedule, share', UV[(UV.kind == 'all') & (UV.households == 'all households')].share_main_sample.iat[0], 0.7, 0.9)
UE = pd.read_csv(os.path.join(OUT, 'urdb_vs_eia861.csv')).set_index('sample')
check('tariffs', 'tariff at 900 kWh over EIA-861 price, median, main sample', UE.median_ratio['main sample'], 0.8, 1.1)
UG = pd.read_csv(os.path.join(OUT, 'urdb_gradients.csv'))
u = UG[(UG['sample'] == 'all tracts (as in 07_gradients.py)') & (UG.band == '0-2 km')].set_index('fixed_effects').coef
check('tariffs', 'all tracts in 07e minus the main estimate, within states', u['state'] - PG.coef['state, density and income'], -1e-6, 1e-6)
ZN = pd.read_csv(os.path.join(OUT, 'zone_near_far.csv'))
check('zones', 'utilities with price zones', len(ZN), 6, 6)
check('zones', 'largest zone price difference within 5 km vs beyond 5 km, %', ZN.within_5km_vs_beyond_5km_pct.abs().max(), 0, 5)
ZP = pd.read_csv(os.path.join(OUT, 'zone_prices.csv'))
check('zones', 'zones with a URDB price', len(ZP), 20, 40)
BC = pd.read_csv(os.path.join(OUT, 'bill_check_summary.csv')).set_index('sample')
check('bills', 'utilities in the verified July-2022 bill check', BC.utilities['verified rows'], 10, 20)
check('bills', 'URDB standard bill over the July-2022 all-in bill, median of verified rows', BC.median_urdb_over_allin['verified rows'], 0.9, 1.1)
HP = pd.read_csv(os.path.join(PROC, 'host_benefit_programs.csv'))
check('programmes', 'programmes in the inventory', len(HP), 20, 40)
check('programmes', 'programmes with a category from A to D', HP.category.isin(list('ABCD')).mean(), 1, 1)
check('programmes', 'programmes with a form of payment and an eligibility rule', (HP.payment_form.notna() & HP.eligibility.notna()).mean(), 1, 1)

# 14. Public power, tariff gap, p-values of the subgroups, and targeted credits.
PP = pd.read_csv(os.path.join(OUT, 'public_power_checks.csv'))
LP = pd.read_csv(os.path.join(OUT, 'loso_price_gradient.csv')); LP = LP[LP.state_left_out == 'none'].set_index(['group', 'fixed_effects']).coef_0_2
pc = lambda c, s_, fe, term='0-2 km': PP[(PP.check == c) & (PP['sample'] == s_) & (PP.fixed_effects == fe) & (PP.term == term)].coef_0_2.iat[0]
check('public power', 'main allocation in 07h minus the public-power estimate of 07d, within counties', pc('allocation', 'main allocation', 'county') - LP['public power', 'county'], -1e-6, 1e-6)
check('public power', 'owner x distance, all interacted: public term minus (public - investor-owned) of 07d', pc('owner x distance', 'owner effects and controls interacted', 'county x owner', 'public_0-2 km')
      - (LP['public power', 'county'] - LP['investor-owned', 'county']), -1e-6, 1e-6)
LC = pd.read_csv(os.path.join(OUT, 'public_power_loco.csv'), dtype={'county_left_out': str})
check('public power', 'counties left out one at a time', len(LC), 150, 500)
ZF = pd.read_csv(os.path.join(PROC, 'tract_price_zip.csv'), dtype={'geoid': str}).dropna(subset=['main_listed_main_zip'])
check('public power', 'main utility listed for the ZIP area with most of the tract, household share',
      wmean(ZF.main_listed_main_zip, ZF.geoid.map(t.set_index('geoid').hh)), 0.8, 1.0)
gp = UG[(UG['sample'] == 'main; public') & (UG.band == '0-2 km') & (UG.fixed_effects == 'county') & (UG.cluster_by == 'state_fips')].set_index('outcome').coef
check('tariffs', 'public power, within counties: tariff-minus-EIA estimate minus the difference of the two', gp['tariff minus EIA-861 price'] - (gp['tariff price at 900 kWh'] - gp['EIA-861 average price']), -1e-6, 1e-6)
EP = pd.read_csv(os.path.join(OUT, 'event_study_pooled.csv')).dropna(subset=['p_holm'])
check('event study', 'subgroups in the opening family', EP[EP.event == 'opening'].family_size.iat[0], 13, 13)
check('event study', 'adjusted p below the unadjusted p, count', int(((EP.p_holm < EP.p - 1e-12) | (EP.p_bh < EP.p - 1e-12)).sum()), 0, 0)
CT = pd.read_csv(os.path.join(OUT, 'credit_targeted.csv')).set_index('scheme')
CF = pd.read_csv(os.path.join(OUT, 'credit_flat.csv'))
cf = CF[(CF.plants == '25 MW or more') & (CF.radius_km == 2) & (CF.credit_share_of_bill == 0.25) & (CF['pool'] == 'country')].iloc[0]
check('credit', 'flat credit in the targeted table minus the flat-credit table, USD billion', CT.cost_usd_billion['flat: all households within 2 km'] - cf.cost_usd_billion, -1e-9, 1e-9)
check('credit', 'credit to all low-income households: share of the cost within 2 km', CT.cost_share_to_households_within_2km['affordability: all low-income households, no distance rule'], 0, 0.1)

# 15. Null-imposed p-values, county series, new sites, single-event hosts, and credits per household.
PI = pd.read_csv(os.path.join(OUT, 'price_inference.csv')).set_index(['spec', 'band'])
check('inference', 'wild bootstrap p with the null imposed, within counties, 0-2 km', PI.wild_p_null['county, density and income', '0-2 km'], 0, 1)
pn = lambda s_, fe: PP[(PP.check == 'allocation') & (PP['sample'] == s_) & (PP.fixed_effects == fe)].p_wild_null.iat[0]
check('public power', 'p with the null imposed, main allocation, within counties: 07h minus 07', pn('main allocation', 'county') -
      PP[(PP.check == 'high-confidence tracts') & (PP['sample'] == 'public power') & (PP.fixed_effects == 'county')].p_wild_null.iat[0], -1e-9, 1e-9)
check('public power', 'main allocation, sample of that allocation minus the fixed sample, within counties',
      PP[(PP.check == 'allocation, public-power tracts of that allocation') & (PP['sample'] == 'main allocation') & (PP.fixed_effects == 'county')].coef_0_2.iat[0]
      - pc('allocation', 'main allocation', 'county'), -1e-9, 1e-9)
HD = pd.read_csv(os.path.join(OUT, 'host_dynamics.csv')); hd = HD[(HD.window == '2015-2024') & (HD.move == 'opened') & (HD.kind == 'all')].iloc[0]
check('counties', '2015-2024: counties poorer than their state, share', hd.county_share_poorer_than_state, 0.45, 0.65)
check('counties', '2015-2024: land in counties poorer than their state minus the county share', hd.land_share_poorer_than_state - hd.county_share_poorer_than_state, 0, 0.2)
check('counties', '2015-2024: land null between its 2.5% and 97.5% draws', float(hd.land_null_low <= hd.land_null_share_poorer <= hd.land_null_high), 1, 1)
NC = pd.read_csv(os.path.join(OUT, 'new_sites_capacity.csv')).set_index('capacity').gw
SS = pd.read_csv(os.path.join(OUT, 'siting_sites.csv')); ss = SS[(SS.group == 'opened') & (SS.kind == 'all') & (SS.window == '2015-2024')].iloc[0]
check('new sites', '2015-2024: GW of first openings, 12e minus 12b', NC['the same, site location known'] - ss.gw, -1e-6, 1e-6)
check('new sites', '2015-2024: GW of the county series, 12e minus 12d', NC['units within 20 km of a 2020 county (county series)'] - hd.gw, -1e-6, 1e-6)
check('new sites', '2015-2024: parts of the capacity added sum to the whole, GW', NC['units at sites first opened in the window'] + NC['units at sites that opened earlier']
      + NC['units at sites that never reached 25 MW'] - NC['all units opened'], -1e-6, 1e-6)
NP = pd.read_csv(os.path.join(OUT, 'new_sites_poverty.csv'))
SG = pd.read_csv(os.path.join(OUT, 'siting_gaps.csv'))
sg = SG[(SG.group == 'opened') & (SG.kind == 'all') & (SG.census_year == 2020) & SG.outcome.str.startswith('poverty')].coef.iat[0]
npv = NP[(NP.unit == 'tract centres') & (NP.reference == 'all other tracts of the state') & NP.outcome.str.startswith('poverty')].coef.iat[0]
check('new sites', '2015-2024: poverty gap from tract centres, 12e minus 12b', npv - sg, -1e-6, 1e-6)
NR = pd.read_csv(os.path.join(OUT, 'new_sites_residents.csv'))
nr = NR[(NR.group == 'opened 2015-2024') & (NR.kind == 'all')].iloc[0]
check('new sites', '2015-2024: sites with residents within 5 km on blocks minus the block share of 12b', nr.share_with_residents - ss.share_with_people_block, -1e-9, 1e-9)
EQ = pd.read_csv(os.path.join(OUT, 'event_study_pooled.csv'))
eq = lambda lab: EQ[(EQ.event == 'opening') & (EQ.label == lab) & (EQ.design == 'stacked') & (EQ.outcome == 'log residential price')].treated.iat[0]
check('event study', 'openings: hosts with no other opening within 6 years over all hosts', eq('all plants, hosts with no other opening within 6 years') / eq('all plants'), 0.3, 0.9)
check('credit', 'flat credit per eligible household over credit per paying household, 2 km, 25%', cf.credit_per_eligible_household_usd / cf.credit_per_household_usd, 0.8, 1.0)
CL = pd.read_csv(os.path.join(OUT, 'credit_levy.csv')).set_index('levy_usd_per_mwh')
check('credit', 'levy of 1 USD/MWh: money paid with the cap plus money above the bills minus the fund, USD billion',
      CL.capped_paid_usd_billion[1.0] + CL.fund_share_above_the_bill[1.0] * CL.fund_usd_billion[1.0] - CL.fund_usd_billion[1.0], -0.01, 0.01)

# 16. Both sides of the comparison, and new sites against older sites.
EB = 'both ends of the comparison'
pe = lambda s_, fe='county', col='coef_0_2': PP[(PP.check == EB) & (PP['sample'] == s_) & (PP.fixed_effects == fe) & (PP.term == '0-2 km')][col].iat[0]
check('public power', 'public power, endpoint section minus the main allocation, within counties', pe('public power') - pc('allocation', 'main allocation', 'county'), -1e-6, 1e-6)
check('public power', 'all tracts, endpoint section minus the all-utility estimate of 07d, within counties', pe('all tracts') - LP['all', 'county'], -1e-6, 1e-6)
PC = pd.read_csv(os.path.join(OUT, 'public_power_contributions.csv')).set_index('group')
check('public power', 'parts of the public-power estimate by kind of county, sum minus the estimate',
      PC.contribution_log_points[['within 2 km and beyond 25 km', 'within 2 km, none beyond 25 km', 'beyond 25 km, none within 2 km', 'neither']].sum() - pe('public power'), -1e-6, 1e-6)
check('public power', 'counties with both ends in the fit over those before singletons are dropped', pe('public power, counties with residents within 2 km and beyond 25 km', col='counties')
      / PC.counties_before_singletons['within 2 km and beyond 25 km'], 0.5, 1)
CS = pd.read_csv(os.path.join(OUT, 'county_price_spread.csv')).set_index('counties_group').counties
check('public power', 'counties where price and share differ: complete cases (07h) over all tracts with a price (07)',
      pe('all tracts, counties where price and the share within 2 km differ', col='counties') / CS['both conditions'], 0.9, 1)
for u_, s_ in [('blocks', 'all blocks'), ('tract centres', 'all tracts')]:
    q_ = NP[(NP.unit == u_) & (NP['sample'] == s_) & NP.outcome.str.startswith('poverty') & (NP.kind == 'all')].set_index(['reference', 'term']).coef
    check('new sites', f'{u_}: new only against older only minus the difference of both against no site',
          q_['only a site operating in 2014', 'new only'] - (q_['no site within 5 km', 'new only'] - q_['no site within 5 km', 'older only']), -1e-6, 1e-6)

# 17. Further checks of the price and of the rate search (07i_price_checks.py), and hosting by plants of 25 MW
# or more.
if os.path.exists(os.path.join(OUT, 'price_checks.csv')):
    K7 = pd.read_csv(os.path.join(OUT, 'price_checks.csv')).set_index(['check', 'sample', 'fixed_effects'])
    PI = pd.read_csv(os.path.join(OUT, 'price_inference.csv')).set_index(['spec', 'band'])
    NY = 'with and without New York'
    check('price checks', 'within states: estimate of 07i minus price_inference.csv', K7.coef_0_2[NY, 'all tracts', 'state'] - PI.coef['state, density and income', '0-2 km'], -1e-6, 1e-6)
    check('price checks', 'within states: clustered equivalence margin of 07i minus price_inference.csv',
          K7.equivalence_margin_clustered[NY, 'all tracts', 'state'] - PI.equivalence_margin_state['state, density and income', '0-2 km'], -1e-6, 1e-6)
    check('price checks', 'within states: bootstrap p with the null imposed, 07i minus price_inference.csv',
          K7.p_wild_null[NY, 'all tracts', 'state'] - PI.wild_p_null['state, density and income', '0-2 km'], -1e-9, 1e-9)
    check('price checks', 'within counties, public power: estimate of 07i minus 07h', K7.coef_0_2[NY, 'public power', 'county'] - pe('public power'), -1e-6, 1e-6)
    check('price checks', 'bootstrap equivalence margin over the clustered margin, within states', K7.equivalence_margin_wild[NY, 'all tracts', 'state']
          / K7.equivalence_margin_clustered[NY, 'all tracts', 'state'], 1.0, 2.0)
    IX = pd.read_csv(os.path.join(OUT, 'public_power_interaction.csv')).set_index('model')
    check('price checks', 'public power: counties with both ends in the interaction model minus the count of 07h',
          IX.counties_both_ends['every regressor x both ends'] - pe('public power, counties with residents within 2 km and beyond 25 km', col='counties'), 0, 0)
    check('price checks', 'public power, every regressor interacted: other counties plus the difference minus the both-ends estimate of 07h',
          IX.other_counties_0_2['every regressor x both ends'] + IX.difference_both_ends['every regressor x both ends']
          - pe('public power, counties with residents within 2 km and beyond 25 km'), -1e-6, 1e-6)
    UD = pd.read_csv(os.path.join(OUT, 'urdb_dates.csv')).set_index('what').value
    UC = pd.read_csv(os.path.join(OUT, 'urdb_counts.csv')).set_index('what').n
    UV = pd.read_csv(os.path.join(OUT, 'urdb_coverage.csv')).set_index(['kind', 'households'])
    check('rate search', 'records in force in 2022, 07i minus 07e', UD['records in force some day of 2022'] - UC['records in force some day of 2022'], 0, 0)
    check('rate search', 'households with a standard schedule started 2019 or later, 07i minus urdb_coverage.csv',
          UD['share of all households whose standard schedule started 2019-2022'] - UV.share_main_started_2019_on['all', 'all households'], -1e-6, 1e-6)
    check('rate search', 'households with a standard schedule, start-year groups minus the main sample',
          sum(UD[f'share of all households whose standard schedule started {g}'] for g in ['before 2016', '2016-2018', '2019-2022'])
          - UD['share of all households whose utility has a standard schedule in the main sample'], -0.005, 1e-6)
    TC = pd.read_csv(os.path.join(OUT, 'urdb_term_checks.csv')).set_index(['text', 'term']).records
    HT = pd.read_csv(os.path.join(OUT, 'urdb_host_terms.csv')).set_index('what').schedules
    check('rate search', 'PILOT records in force in 2022, 07i minus 07e', TC['records in force in 2022', 'PILOT (rule of 07e_rate_schedules.py)'] - HT['term: PILOT'], 0, 0)
    PR = pd.read_csv(os.path.join(OUT, 'urdb_place_rates.csv'))
    check('rate search', 'utilities with place-named standard schedules that are mapped in 07f', int(PR.mapped_in_07f.sum()), 6, 6)
else: skip('price checks', 'further checks on the price and the rate search', 'results/price_checks.csv (run 07i_price_checks.py)')
if os.path.exists(os.path.join(OUT, 'hosting_cross_section_25mw.csv')):
    H25 = pd.read_csv(os.path.join(OUT, 'hosting_cross_section_25mw.csv'))
    HX = pd.read_csv(os.path.join(OUT, 'hosting_cross_section.csv'))
    k_ = ['outcome', 'measure', 'term', 'controls', 'weights']
    mm = H25[H25.plants == 'every plant'].merge(HX, on=k_, suffixes=('', '_main'))
    check('hosting', 'hosting from every plant, second table minus the first, largest difference', (mm.coef - mm.coef_main).abs().max(), 0, 1e-9)
    check('hosting', 'utilities hosting a plant of 25 MW or more over utilities hosting any plant',
          H25.utilities_hosting[H25.plants == 'plants of 25 MW or more'].iat[0] / H25.utilities_hosting[H25.plants == 'every plant'].iat[0], 0.3, 1.0)
else: skip('hosting', 'hosting from plants of 25 MW or more', 'results/hosting_cross_section_25mw.csv (run 08_hosting.py)')
check('plants', 'plants of 1 MW or more in the plant table', int((pd.read_csv(os.path.join(PROC, 'plants.csv')).cap_mw >= 1).sum()), 12000, 12200)

# 18. Distance words in the rate records, storage sites, and the tariff gap without two utilities.
f18 = [os.path.join(OUT, k) for k in ('urdb_distance_terms.csv', 'new_sites_storage.csv')]
if all(os.path.exists(k) for k in f18):
    DT = pd.read_csv(f18[0]).set_index(['field', 'term']).records
    check('tariffs', 'records with a distance word or a term in a comment field that the hand review does not cover', DT[('either', 'any, not in the hand review')], 0, 0)
    check('tariffs', 'records with a distance word or a term in a comment field', DT[('either', 'any')], 300, 700)
    SS = pd.read_csv(f18[1]).set_index(['group', 'sites_counted']); NR = pd.read_csv(os.path.join(OUT, 'new_sites_residents.csv')).set_index(['group', 'kind'])
    g_ = 'opened 2015-2024'
    check('new sites', 'storage and other sites without storage minus the other sites of 2015-2024',
          SS.sites[(g_, 'storage')] + SS.sites[(g_, 'other technologies without storage')] - NR.sites[(g_, 'other')], 0, 0)
    check('new sites', 'residents near all sites of 2015-2024, storage table minus the residents table, million',
          SS.residents_within_5km_m[(g_, 'all technologies')] - NR.residents_within_5km_m[(g_, 'all')], -1e-9, 1e-9)
    check('new sites', 'residents near the sites of 2015-2024 without storage over all, share', SS.residents_within_5km_m[(g_, 'all technologies without storage')] /
          SS.residents_within_5km_m[(g_, 'all technologies')], 0.3, 1.0)
    GG = pd.read_csv(os.path.join(OUT, 'urdb_gradients.csv'))
    GG = GG[(GG.band == '0-2 km') & (GG.outcome == 'tariff minus EIA-861 price') & (GG.fixed_effects == 'state') & (GG.cluster_by == 'state_fips')].set_index('sample').coef
    check('tariffs', 'tariff minus average price within 2 km, within states: without two New York utilities minus the main sample, log points',
          GG['main; without Consolidated Edison and Niagara Mohawk'] - GG['main sample'], 0, 5)
else: skip('tariffs', 'distance words, storage sites and the tariff gap', 'results/urdb_distance_terms.csv, results/new_sites_storage.csv (run 07i_price_checks.py, 12e_new_sites.py)')

V = pd.DataFrame(R); V.to_csv(os.path.join(OUT, 'validation.csv'), index=False)
run_ = V.passed.notna()
print(f'{int(V.passed[run_].astype(bool).sum())} of {int(run_.sum())} checks passed' + (f', {int((~run_).sum())} skipped for missing files' if (~run_).any() else ''))
