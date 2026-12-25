#!/usr/bin/env python3
"""
Compare the prices and bills of utilities that host power plants with those of other utilities.

The host of a plant is the main utility of the tract nearest to the plant (05_territories.py).
Hosting is measured by the capacity per customer and the generation relative to sales. The share of the utility's power
that comes from its own plants (EIA-861) is a further measure.
The cross-section uses YEAR. The panel uses the utilities that report in every year, with utility effects and
state-by-year effects.

Output:
    results/hosting_utilities.csv           one row for each utility and state in YEAR
    results/hosting_groups.csv              price and bill of utilities that host no generation, and of three equal groups of those that host some
    results/hosting_cross_section.csv       regressions of the log price and the log bill on hosting and on own generation
    results/hosting_cross_section_25mw.csv  the same regressions with hosting counted only from plants of 25 MW or more
    results/hosting_panel.csv               changes within utilities, 2001-2024
"""
import numpy as np, pandas as pd
from common import *

U = pd.read_csv(os.path.join(PROC, 'utility_year.csv'))
PY = pd.read_parquet(os.path.join(PROC, 'plant_year.parquet'), columns=['plant_id', 'year', 'state', 'cap_mw', 'mw_fossil', 'mw_wind', 'mw_solar', 'owner_type',
                                                                         'utility_id_eia', 'net_gen_mwh'])
H = pd.read_csv(os.path.join(PROC, 'plant_utility.csv'), dtype={'geoid': str}).set_index('plant_id')
# The state is that of the host's customers, which can differ from the state of the plant near a border.
PY['host'] = PY.plant_id.map(H.host_utility_id); PY['state'] = PY.plant_id.map(H.host_state)
# Equal to 1 if the host utility runs the plant itself.
PY['own'] = ((PY.owner_type == 'utility') & (PY.utility_id_eia == PY.host)).astype(float)
PY['renew_mw'] = PY.mw_wind + PY.mw_solar
for c in ['cap_mw', 'mw_fossil', 'renew_mw']: PY['own_' + c] = PY[c] * PY.own
PY['gen'] = PY.net_gen_mwh.fillna(0).clip(lower=0)
h = PY.groupby(['host', 'state', 'year'])[['cap_mw', 'mw_fossil', 'renew_mw', 'own_cap_mw', 'own_mw_fossil', 'own_renew_mw', 'gen']].sum().reset_index()
h = h.rename(columns={'host': 'utility_id_eia', 'cap_mw': 'host_mw', 'mw_fossil': 'host_fossil_mw', 'renew_mw': 'host_renew_mw', 'gen': 'host_gen_mwh'})
U = U[U.kind != 'rep'].merge(h, on=['utility_id_eia', 'state', 'year'], how='left')
for c in ['host_mw', 'host_fossil_mw', 'host_renew_mw', 'own_cap_mw', 'own_mw_fossil', 'own_renew_mw', 'host_gen_mwh']: U[c] = U[c].fillna(0)
sales = U.retail_sales_mwh.fillna(U.res_mwh + U.com_mwh.fillna(0) + U.ind_mwh.fillna(0))
U['host_kw_cust'] = 1000 * U.host_mw / U.res_customers; U['own_kw_cust'] = 1000 * U.own_cap_mw / U.res_customers
U['other_kw_cust'] = U.host_kw_cust - U.own_kw_cust
U['gen_ratio'] = U.host_gen_mwh / sales.where(sales > 0)
U['lp'] = np.log(U.res_price); U['lb'] = np.log(U.res_bill); U['lcust'] = np.log(U.res_customers)
for c in ['host_kw_cust', 'own_kw_cust', 'other_kw_cust']: U['l_' + c] = np.log1p(U[c].clip(lower=0))
U['l_gen_ratio'] = np.log1p(U.gen_ratio.clip(upper=50))
for k in ['coop', 'public']: U['k_' + k] = (U.kind == k).astype(float)

# Customers near plants, from the tract table.
t = pd.read_parquet(os.path.join(PROC, 'tracts.parquet'), columns=['geoid', 'hh', 'd25', 'pop_density_km2'])
S = pd.read_parquet(os.path.join(PROC, 'tract_utility_shares.parquet'), columns=['geoid', 'utility_id_eia', 'state', 'share']).merge(t, on='geoid')
S['w'] = S.hh * S.share
g = S.groupby(['utility_id_eia', 'state'])
near = pd.DataFrame({'hh_within_5km_share': g.apply(lambda d: wmean(d.d25 <= 5, d.w), include_groups=False),
                     'hh_distance_median_km': g.apply(lambda d: wmedian(d.d25, d.w), include_groups=False),
                     'density_median': g.apply(lambda d: wmedian(d.pop_density_km2, d.w), include_groups=False)}).reset_index()
u = U[U.year == YEAR].merge(near, on=['utility_id_eia', 'state'], how='left')
u['ld'] = np.log(u.density_median.clip(lower=0.1))
keep = ['utility_id_eia', 'state', 'name', 'kind', 'short_form', 'res_customers', 'res_price', 'res_bill', 'res_use', 'host_mw', 'own_cap_mw', 'host_gen_mwh',
        'host_kw_cust', 'own_kw_cust', 'gen_ratio', 'own_gen_share', 'hh_within_5km_share', 'hh_distance_median_km', 'density_median']
u[keep].to_csv(os.path.join(OUT, 'hosting_utilities.csv'), index=False)

# Utilities that host no generation form one group. The others are split into three equal groups by generation
# relative to sales.
q = pd.Series('none', index=u.index, dtype=object); h = u.gen_ratio > 0
q[h] = pd.qcut(u.gen_ratio[h].rank(method='first'), 3, labels=['lowest third', 'middle third', 'highest third']).astype(str)
q = pd.Categorical(q, ['none', 'lowest third', 'middle third', 'highest third'], ordered=True)
Q = u.groupby(q, observed=True).apply(lambda d: pd.Series({
    'utilities': len(d), 'customers_million': d.res_customers.sum() / 1e6, 'gen_over_sales_median': d.gen_ratio.median(),
    'price_customer_weighted': wmean(d.res_price, d.res_customers), 'price_median': d.res_price.median(),
    'bill_customer_weighted': wmean(d.res_bill, d.res_customers), 'coop_share': (d.kind == 'coop').mean(), 'public_share': (d.kind == 'public').mean()}),
    include_groups=False)
Q.reset_index(names='group').to_csv(os.path.join(OUT, 'hosting_groups.csv'), index=False)

# Cross-section regressions for YEAR, for each measure of hosting.
rows = []
BASE = ['k_coop', 'k_public', 'lcust', 'ld']
for y, yl in [('lp', 'price'), ('lb', 'bill')]:
    for xs, xl in [(['l_gen_ratio'], 'generation hosted over sales (log of 1 + ratio)'), (['l_host_kw_cust'], 'capacity hosted per customer (log of 1 + kW)'),
                   (['l_own_kw_cust', 'l_other_kw_cust'], 'own and other capacity hosted per customer'), (['own_gen_share'], 'share of power from own plants'),
                   (['hh_within_5km_share'], 'share of customers within 5 km of a plant')]:
        for ctl, cl in [([], 'state'), (BASE, 'state, owner type, size and density')]:
            for w, wl in [(None, 'each utility counts once'), ('res_customers', 'weighted by customers')]:
                r = fe_ols(u, y, xs + ctl, fe=['state'], w=w, cluster='state')
                for x in xs:
                    rows.append({'outcome': yl, 'measure': xl, 'term': x, 'controls': cl, 'weights': wl, 'coef': r.loc[x, 'coef'], 'se': r.loc[x, 'se'],
                                 'p': r.loc[x, 'p'], 'n': r.attrs['n']})
X = pd.DataFrame(rows); X.to_csv(os.path.join(OUT, 'hosting_cross_section.csv'), index=False)

# The same regressions with hosting counted only from plants of 25 MW or more, which are the plants used for
# the distance bands. The count from every plant is reported next to it.
PY25 = PY[(PY.year == YEAR) & (PY.cap_mw >= 25)]
h25 = PY25.groupby(['host', 'state'])[['cap_mw', 'own_cap_mw', 'gen']].sum().reset_index() \
    .rename(columns={'host': 'utility_id_eia', 'cap_mw': 'host_mw_25', 'own_cap_mw': 'own_mw_25', 'gen': 'host_gen_25'})
u = u.merge(h25, on=['utility_id_eia', 'state'], how='left')
for c in ['host_mw_25', 'own_mw_25', 'host_gen_25']: u[c] = u[c].fillna(0)
s25 = u.retail_sales_mwh.fillna(u.res_mwh + u.com_mwh.fillna(0) + u.ind_mwh.fillna(0))
u['l_gen_ratio_25'] = np.log1p((u.host_gen_25 / s25.where(s25 > 0)).clip(upper=50))
u['l_host_kw_cust_25'] = np.log1p(1000 * u.host_mw_25 / u.res_customers)
u['l_own_kw_cust_25'] = np.log1p(1000 * u.own_mw_25 / u.res_customers)
u['l_other_kw_cust_25'] = np.log1p((1000 * (u.host_mw_25 - u.own_mw_25) / u.res_customers).clip(lower=0))
rows = []
for y, yl in [('lp', 'price'), ('lb', 'bill')]:
    for xs, xl in [(['l_gen_ratio'], 'generation hosted over sales (log of 1 + ratio)'), (['l_host_kw_cust'], 'capacity hosted per customer (log of 1 + kW)'),
                   (['l_own_kw_cust', 'l_other_kw_cust'], 'own and other capacity hosted per customer')]:
        for pl, suf in [('every plant', ''), ('plants of 25 MW or more', '_25')]:
            for ctl, cl in [([], 'state'), (BASE, 'state, owner type, size and density')]:
                for w, wl in [(None, 'each utility counts once'), ('res_customers', 'weighted by customers')]:
                    r = fe_ols(u, y, [x + suf for x in xs] + ctl, fe=['state'], w=w, cluster='state')
                    for x in xs:
                        rows.append({'outcome': yl, 'measure': xl, 'term': x, 'plants': pl, 'controls': cl, 'weights': wl, 'coef': r.loc[x + suf, 'coef'],
                                     'se': r.loc[x + suf, 'se'], 'p': r.loc[x + suf, 'p'], 'n': r.attrs['n'],
                                     'utilities_hosting': int((u.host_mw_25 > 0).sum() if suf else (u.host_mw > 0).sum())})
X25 = pd.DataFrame(rows); X25.to_csv(os.path.join(OUT, 'hosting_cross_section_25mw.csv'), index=False)

# Panel of the utilities that report in every year.
full = U[U.short_form != 1].groupby(['utility_id_eia', 'state']).year.nunique()
P = U.merge(full[full == len(YEARS)].rename('n').reset_index()[['utility_id_eia', 'state']], on=['utility_id_eia', 'state'])
P['unit'] = P.utility_id_eia.astype(str) + '_' + P.state; P['sy'] = P.state + '_' + P.year.astype(str)
rows = []
for y, yl in [('lp', 'price'), ('lb', 'bill')]:
    for xs, xl in [(['l_host_kw_cust'], 'capacity hosted per customer'), (['l_own_kw_cust', 'l_other_kw_cust'], 'own and other capacity hosted per customer'),
                   (['own_gen_share'], 'share of power from own plants')]:
        for w, wl in [(None, 'each utility counts once'), ('res_customers', 'weighted by customers')]:
            r = fe_ols(P, y, xs, fe=['unit', 'sy'], w=w, cluster='unit')
            for x in xs:
                rows.append({'outcome': yl, 'measure': xl, 'term': x, 'design': 'utility and state-by-year effects', 'weights': wl, 'coef': r.loc[x, 'coef'],
                             'se': r.loc[x, 'se'], 'p': r.loc[x, 'p'], 'n': r.attrs['n'], 'utilities': r.attrs['clusters']})
# Long difference: the mean of the last three years minus the mean of the first three years.
a = P[P.year <= YEARS[0] + 2].groupby('unit')[['lp', 'lb', 'l_host_kw_cust', 'l_own_kw_cust', 'l_other_kw_cust', 'own_gen_share']].mean()
b = P[P.year >= YEARS[-1] - 2].groupby('unit')[['lp', 'lb', 'l_host_kw_cust', 'l_own_kw_cust', 'l_other_kw_cust', 'own_gen_share']].mean()
Dl = (b - a).join(P.drop_duplicates('unit').set_index('unit')[['state', 'res_customers']])
for y, yl in [('lp', 'price'), ('lb', 'bill')]:
    for xs, xl in [(['l_host_kw_cust'], 'capacity hosted per customer'), (['l_own_kw_cust', 'l_other_kw_cust'], 'own and other capacity hosted per customer')]:
        r = fe_ols(Dl.reset_index(), y, xs, fe=['state'], cluster='state')
        for x in xs:
            rows.append({'outcome': yl, 'measure': xl, 'term': x, 'design': 'change from first to last three years, within state', 'weights': 'each utility counts once',
                         'coef': r.loc[x, 'coef'], 'se': r.loc[x, 'se'], 'p': r.loc[x, 'p'], 'n': r.attrs['n'], 'utilities': r.attrs['n']})
Pn = pd.DataFrame(rows); Pn.to_csv(os.path.join(OUT, 'hosting_panel.csv'), index=False)

print('utilities', len(u), '| hosting any plant', int((u.host_mw > 0).sum()), '| running a hosted plant', int((u.own_cap_mw > 0).sum()),
      '| customers of utilities hosting more generation than they sell:', round(100 * u.res_customers[u.gen_ratio > 1].sum() / u.res_customers.sum(), 1), '%')
print(Q.round(2).to_string())
print(X[(X.outcome == 'price') & (X.controls != 'state')].round(4).to_string(index=False))
print(Pn[Pn.outcome == 'price'].round(4).to_string(index=False))
print(X25[(X25.outcome == 'price') & (X25.controls != 'state')].round(4).to_string(index=False))
