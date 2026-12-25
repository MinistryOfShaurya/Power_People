#!/usr/bin/env python3
"""
Residential price, bill and electricity use of each utility by state and year (EIA-861, read from PUDL), and the
counties that each utility serves.

For customers of retail suppliers, the price is the utility's delivery revenue per kWh plus the average price of
energy-only service in that state and year.
All retail providers in Texas are treated as one seller, named "TX retail providers".
The price paid by customers with bundled service only (default or standard offer service) is kept in its own column.

Output:
    data_processed/utility_year.csv        one row for each utility, state and year
    data_processed/utility_county.parquet  one row for each utility, state, county and year, with the customers in the county
    data_processed/county_price.csv        one row for each county and year, weighted by customers
    data_processed/state_choice.csv        share of residential sales from retail suppliers, by state and year
"""
import numpy as np, pandas as pd
from common import *

REP = 900001                                         # ID given to all Texas retail providers taken together
KIND = {'Investor Owned': 'iou', 'Cooperative': 'coop', 'Municipal': 'public', 'Political Subdivision': 'public',
        'State': 'public', 'Federal': 'public'}

# Sales reported to EIA-861, without the special IDs 88888 and 99999, which are not utilities, and without
# behind-the-meter sellers.
S = pq('core_eia861__yearly_sales'); S = S[S.year.isin(YEARS) & ~S.utility_id_eia.isin([88888, 99999])]
S = S[S.entity_type != 'Behind the Meter']
for c in ['customers', 'sales_mwh', 'sales_revenue']: S[c] = S[c].astype(float).fillna(0)
# Texas retail providers. This also includes the sales that a cooperative makes outside its own lines.
tx_rep = (S.state == 'TX') & (S.business_model == 'energy_services') & (S.service_type == 'bundled')
S.loc[tx_rep, ['utility_id_eia', 'utility_name_eia']] = [REP, 'TX retail providers']

# Price of energy-only service by state and year, from suppliers and aggregators.
E = S[(S.service_type == 'energy') & (S.customer_class == 'residential')].groupby(['state', 'year'])[['sales_revenue', 'sales_mwh']].sum()
E = (E.sales_revenue / E.sales_mwh.where(E.sales_mwh > 0)).rename('energy_only_usd_mwh').reset_index()


def by_class(cls):
    """Add up customers, sales and revenue by utility, state and year for one customer class.
    For residential customers, the energy cost of delivery-only customers is added to the revenue."""
    d = S[(S.customer_class == cls) & S.service_type.isin(['bundled', 'delivery'])].copy()
    d['mwh_del'] = np.where(d.service_type == 'delivery', d.sales_mwh, 0.0)
    d['mwh_bun'] = np.where(d.service_type == 'bundled', d.sales_mwh, 0.0); d['rev_bun'] = np.where(d.service_type == 'bundled', d.sales_revenue, 0.0)
    g = d.groupby(['utility_id_eia', 'state', 'year']).agg(customers=('customers', 'sum'), mwh=('sales_mwh', 'sum'), revenue=('sales_revenue', 'sum'),
                                                           mwh_del=('mwh_del', 'sum'), mwh_bun=('mwh_bun', 'sum'), rev_bun=('rev_bun', 'sum')).reset_index()
    if cls == 'residential':
        g = g.merge(E, on=['state', 'year'], how='left')
        g['revenue'] += g.mwh_del * g.energy_only_usd_mwh.fillna(0)
    return g


U = by_class('residential')
U = U[(U.customers > 0) & (U.mwh > 0) & (U.revenue > 0)]
U['res_price'] = 0.1 * U.revenue / U.mwh                       # cents per kWh
U['res_use'] = U.mwh / U.customers                             # MWh per customer per year
U['res_bill'] = U.revenue / U.customers                        # USD per customer per year
# Share of the utility's residential sales that it only delivers for retail suppliers.
U['choice_share'] = U.mwh_del / U.mwh
# Price for customers with bundled service only, without the estimated energy price.
U['res_price_bundled'] = 0.1 * U.rev_bun / U.mwh_bun.where(U.mwh_bun > 0)
U['res_price_bundled'] = U.res_price_bundled.where(U.res_price_bundled.between(1, 100))
U = U.rename(columns={'customers': 'res_customers', 'mwh': 'res_mwh', 'revenue': 'res_revenue'}).drop(columns=['mwh_del', 'energy_only_usd_mwh', 'mwh_bun', 'rev_bun'])
for cls, k in [('commercial', 'com'), ('industrial', 'ind')]:
    g = by_class(cls); g = g[(g.mwh > 0) & (g.revenue > 0)]
    g[f'{k}_price'] = 0.1 * g.revenue / g.mwh; g[f'{k}_mwh'] = g.mwh
    U = U.merge(g[['utility_id_eia', 'state', 'year', f'{k}_price', f'{k}_mwh']], on=['utility_id_eia', 'state', 'year'], how='left')

# For the name and the ownership type of each utility, use the label that occurs most often.
lab = S.groupby('utility_id_eia').agg(name=('utility_name_eia', lambda s: s.mode().iat[0] if s.notna().any() else ''),
                                      entity=('entity_type', lambda s: s.mode().iat[0] if s.notna().any() else ''))
U['name'] = U.utility_id_eia.map(lab.name); U['kind'] = U.utility_id_eia.map(lab.entity.map(KIND)).fillna('other')
U.loc[U.utility_id_eia == REP, 'kind'] = 'rep'
# The Texas retail providers have one combined price and no default service, so this column is left empty for
# them.
U.loc[U.utility_id_eia == REP, 'res_price_bundled'] = np.nan
raw = len(U)
# Remove rows with implausible values, which are probably reporting errors.
U = U[(U.res_price > 1) & (U.res_price < 100) & (U.res_use > 1) & (U.res_use < 60)]
print('utility-state-years', len(U), '| dropped as implausible', raw - len(U))
U['short_form'] = False

# Since 2012, small utilities have filed a short form that gives one total for all customer classes.
# Their residential price is estimated as the price over all classes, multiplied by a ratio. The ratio is the
# median of residential price to all-class price among small utilities that file the full form, with the same
# ownership type and in the same year.
tot = S[S.service_type.isin(['bundled', 'delivery'])].groupby(['utility_id_eia', 'state', 'year'])[['sales_revenue', 'sales_mwh', 'customers']].sum().reset_index()
tot = tot.merge(U[['utility_id_eia', 'state', 'year', 'res_price', 'res_customers', 'res_mwh', 'kind', 'choice_share']], on=['utility_id_eia', 'state', 'year'])
tot = tot[(tot.choice_share == 0) & (tot.sales_mwh > 0)]
tot['r_price'] = tot.res_price / (0.1 * tot.sales_revenue / tot.sales_mwh); tot['r_cust'] = tot.res_customers / tot.customers
tot['r_mwh'] = tot.res_mwh / tot.sales_mwh
# The short form is for utilities with sales under 200,000 MWh per year.
small = tot[tot.sales_mwh < 200_000]
ratio = small.groupby(['kind', 'year'])[['r_price', 'r_cust', 'r_mwh']].median()
F = pq('core_eia861__yearly_short_form', ['utility_id_eia', 'utility_name_eia', 'entity_type', 'state', 'report_date', 'sales_revenue',
                                          'sales_mwh', 'customers'])
F = F[F.year.isin(YEARS) & (F.customers.fillna(0) > 0) & (F.sales_mwh.fillna(0) > 0) & (F.sales_revenue.fillna(0) > 0)].copy()
# If the type is missing, use public power, because nearly all of these utilities are municipal.
F['kind'] = F.entity_type.map(KIND).fillna(F.utility_id_eia.map(lab.entity.map(KIND))).fillna('public')
F = F.merge(ratio.reset_index(), on=['kind', 'year'], how='left').dropna(subset=['r_price'])
F['res_price'] = 0.1 * F.sales_revenue / F.sales_mwh * F.r_price
F['res_customers'] = F.customers.astype(float) * F.r_cust; F['res_mwh'] = F.sales_mwh * F.r_mwh
F['res_revenue'] = 10 * F.res_price * F.res_mwh; F['res_use'] = F.res_mwh / F.res_customers; F['res_bill'] = F.res_revenue / F.res_customers
F['choice_share'] = 0.0; F['res_price_bundled'] = F.res_price; F['short_form'] = True; F = F.rename(columns={'utility_name_eia': 'name'})
F = F[(F.res_price > 1) & (F.res_price < 100) & (F.res_use > 1) & (F.res_use < 60)]
# Add a short-form row only where the utility has no full-form row for that state and year.
F = F.merge(U[['utility_id_eia', 'state', 'year']].assign(full=1), on=['utility_id_eia', 'state', 'year'], how='left'); F = F[F.full.isna()]
U = pd.concat([U, F[[c for c in U.columns if c in F.columns]]], ignore_index=True)
print('short-form utility-state-years added', len(F))

# Sources of each utility's electricity. These are totals for the utility over all states.
O = pq('core_eia861__yearly_operational_data_misc', ['utility_id_eia', 'report_date', 'net_generation_mwh', 'wholesale_power_purchases_mwh',
                                                     'total_sources_mwh', 'retail_sales_mwh', 'sales_for_resale_mwh', 'summer_peak_demand_mw'])
O = O.groupby(['utility_id_eia', 'year'])[['net_generation_mwh', 'wholesale_power_purchases_mwh', 'total_sources_mwh', 'retail_sales_mwh',
                                           'sales_for_resale_mwh']].sum(min_count=1).reset_index()
O['own_gen_share'] = (O.net_generation_mwh.fillna(0) / O.total_sources_mwh.where(O.total_sources_mwh > 0)).clip(0, 1)
U = U.merge(O, on=['utility_id_eia', 'year'], how='left')

# Reliability, measured by SAIDI in minutes per customer per year. The IEEE standard is used where it is
# reported.
R = pq('core_eia861__yearly_reliability', ['utility_id_eia', 'state', 'report_date', 'standard', 'saidi_w_major_event_days_minutes',
                                           'saidi_wo_major_event_days_minutes', 'customers'])
# 'ieee_standard' comes first in alphabetical order, so sorting keeps it.
R = R.sort_values('standard').drop_duplicates(['utility_id_eia', 'state', 'year'])
U = U.merge(R[['utility_id_eia', 'state', 'year', 'saidi_w_major_event_days_minutes', 'saidi_wo_major_event_days_minutes']]
            .rename(columns={'saidi_w_major_event_days_minutes': 'saidi_all', 'saidi_wo_major_event_days_minutes': 'saidi_no_med'}),
            on=['utility_id_eia', 'state', 'year'], how='left')
U.to_csv(os.path.join(PROC, 'utility_year.csv'), index=False)

# Retail choice is the share of residential sales in a state that is delivered for retail suppliers.
# Texas counts as a retail-choice state because of its retail providers, whose sales are reported as bundled.
Q = U.assign(mwh_del=U.res_mwh * U.choice_share.fillna(0)).groupby(['state', 'year'])[['mwh_del', 'res_mwh']].sum().reset_index()
Q['supplier_share'] = Q.mwh_del / Q.res_mwh
Q['choice_state'] = ((Q.supplier_share >= 0.05) | ((Q.state == 'TX') & (Q.year >= 2002))).astype(int)
Q[['state', 'year', 'supplier_share', 'choice_state']].to_csv(os.path.join(PROC, 'state_choice.csv'), index=False)
print(YEAR, 'retail-choice states:', ' '.join(Q[(Q.year == YEAR) & (Q.choice_state == 1)].state))
for y in [2001, 2010, YEAR, 2024]:
    d = U[U.year == y]
    print(y, 'utilities', d.utility_id_eia.nunique(), '| customers', round(d.res_customers.sum() / 1e6, 1), 'million | price',
          round(100 * d.res_revenue.sum() / d.res_mwh.sum() / 1000, 2), 'c/kWh | bill', round(d.res_revenue.sum() / d.res_customers.sum()))

# Counties served by each utility.
T = pq('out_eia861__yearly_utility_service_territory', ['utility_id_eia', 'state', 'county_id_fips', 'population', 'report_date'])
T = T[T.year.isin(YEARS) & T.county_id_fips.notna()].drop_duplicates(['utility_id_eia', 'state', 'county_id_fips', 'year'])
sold = U[['utility_id_eia', 'year']].drop_duplicates().assign(sells=1)
tdu = T[T.state == 'TX'].merge(sold, on=['utility_id_eia', 'year'], how='left')
# Texas companies that only deliver electricity. Retail competition began there in 2002.
tdu = tdu[tdu.sells.isna() & (tdu.year >= 2002)].drop(columns='sells')
rep = tdu.drop_duplicates(['county_id_fips', 'year']).assign(utility_id_eia=REP)
T = pd.concat([T, rep], ignore_index=True)
T = T.merge(U[['utility_id_eia', 'state', 'year', 'res_customers', 'res_price', 'res_use', 'res_bill', 'kind']], on=['utility_id_eia', 'state', 'year'])
T['population'] = T.population.astype(float)
# Divide the customers of each utility among its counties in proportion to population.
T['customers_est'] = T.res_customers * T.population / T.groupby(['utility_id_eia', 'state', 'year']).population.transform('sum')
T = T[T.customers_est > 0].rename(columns={'county_id_fips': 'fips'})
T[['utility_id_eia', 'state', 'fips', 'year', 'customers_est', 'res_price', 'res_use', 'res_bill', 'kind']].to_parquet(os.path.join(PROC, 'utility_county.parquet'), index=False)

# Customer-weighted mean price, use and bill of each county.
w = T.customers_est
g = T.assign(pw=T.res_price * w, uw=T.res_use * w, bw=T.res_bill * w, coop=w * (T.kind == 'coop'), public=w * (T.kind == 'public'),
             iou=w * (T.kind == 'iou')).groupby(['fips', 'year'])
C = g.agg(customers_est=('customers_est', 'sum'), pw=('pw', 'sum'), uw=('uw', 'sum'), bw=('bw', 'sum'), coop=('coop', 'sum'),
          public=('public', 'sum'), iou=('iou', 'sum'), utilities=('utility_id_eia', 'nunique')).reset_index()
C['res_price'] = C.pw / C.customers_est; C['res_use'] = C.uw / C.customers_est; C['res_bill'] = C.bw / C.customers_est
for k in ['coop', 'public', 'iou']: C[k + '_share'] = C[k] / C.customers_est
C = C.drop(columns=['pw', 'uw', 'bw', 'coop', 'public', 'iou'])
C.to_csv(os.path.join(PROC, 'county_price.csv'), index=False)
d = C[C.year == YEAR]; u = U[U.year == YEAR]
print(YEAR, 'counties', len(d), '| customers placed', round(d.customers_est.sum() / 1e6, 1), 'of', round(u.res_customers.sum() / 1e6, 1),
      'million | price', round(wmean(d.res_price, d.customers_est), 2))
