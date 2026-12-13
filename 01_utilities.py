#!/usr/bin/env python3
"""
Residential price, bill and use by utility, state and year (EIA-861 through PUDL), and the counties each utility serves

A customer who buys energy from a retail supplier pays the utility for delivery and the supplier for energy. Their price is
the utility's delivery revenue per kWh plus the state's average energy-only price of that year. Texas retail providers sell
bundled service across the areas of the delivery-only companies and enter as one seller ("TX retail providers").
The price of bundled customers alone (default or standard-offer service where retail choice exists) is kept beside it.

Output: data_processed/utility_year.csv        utility x state x year
        data_processed/utility_county.parquet  utility x state x county x year, with the customers placed in each county
        data_processed/county_price.csv        county x year, customer-weighted
        data_processed/state_choice.csv        state x year, share of residential sales bought from retail suppliers
"""
import numpy as np, pandas as pd
from common import *

REP = 900001                                         # id given to the Texas retail providers taken together
KIND = {'Investor Owned': 'iou', 'Cooperative': 'coop', 'Municipal': 'public', 'Political Subdivision': 'public',
        'State': 'public', 'Federal': 'public'}

S = pq('core_eia861__yearly_sales'); S = S[S.year.isin(YEARS) & ~S.utility_id_eia.isin([88888, 99999])]
S = S[S.entity_type != 'Behind the Meter']
for c in ['customers', 'sales_mwh', 'sales_revenue']: S[c] = S[c].astype(float).fillna(0)
tx_rep = (S.state == 'TX') & (S.business_model == 'energy_services') & (S.service_type == 'bundled')    # also a cooperative's sales outside its own lines
S.loc[tx_rep, ['utility_id_eia', 'utility_name_eia']] = [REP, 'TX retail providers']

# energy-only price by state and year (suppliers and aggregators)
E = S[(S.service_type == 'energy') & (S.customer_class == 'residential')].groupby(['state', 'year'])[['sales_revenue', 'sales_mwh']].sum()
E = (E.sales_revenue / E.sales_mwh.where(E.sales_mwh > 0)).rename('energy_only_usd_mwh').reset_index()


def by_class(cls):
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
U['res_use'] = U.mwh / U.customers                             # MWh per customer a year
U['res_bill'] = U.revenue / U.customers                        # USD per customer a year
U['choice_share'] = U.mwh_del / U.mwh
U['res_price_bundled'] = 0.1 * U.rev_bun / U.mwh_bun.where(U.mwh_bun > 0)    # bundled customers only: no imputed energy price
U['res_price_bundled'] = U.res_price_bundled.where(U.res_price_bundled.between(1, 100))
U = U.rename(columns={'customers': 'res_customers', 'mwh': 'res_mwh', 'revenue': 'res_revenue'}).drop(columns=['mwh_del', 'energy_only_usd_mwh', 'mwh_bun', 'rev_bun'])
for cls, k in [('commercial', 'com'), ('industrial', 'ind')]:
    g = by_class(cls); g = g[(g.mwh > 0) & (g.revenue > 0)]
    g[f'{k}_price'] = 0.1 * g.revenue / g.mwh; g[f'{k}_mwh'] = g.mwh
    U = U.merge(g[['utility_id_eia', 'state', 'year', f'{k}_price', f'{k}_mwh']], on=['utility_id_eia', 'state', 'year'], how='left')

# name and ownership: the most frequent label of each utility
lab = S.groupby('utility_id_eia').agg(name=('utility_name_eia', lambda s: s.mode().iat[0] if s.notna().any() else ''),
                                      entity=('entity_type', lambda s: s.mode().iat[0] if s.notna().any() else ''))
U['name'] = U.utility_id_eia.map(lab.name); U['kind'] = U.utility_id_eia.map(lab.entity.map(KIND)).fillna('other')
U.loc[U.utility_id_eia == REP, 'kind'] = 'rep'
U.loc[U.utility_id_eia == REP, 'res_price_bundled'] = np.nan     # one price for all Texas retail providers, with no default service behind it
raw = len(U)
U = U[(U.res_price > 1) & (U.res_price < 100) & (U.res_use > 1) & (U.res_use < 60)]     # drops reporting slips
print('utility-state-years', len(U), '| dropped as implausible', raw - len(U))
U['short_form'] = False

# small utilities file a short form from 2012 on, with one total for all customer classes. Their residential price is the
# all-class price times the residential to all-class ratio of the full-form utilities of the same ownership and year
tot = S[S.service_type.isin(['bundled', 'delivery'])].groupby(['utility_id_eia', 'state', 'year'])[['sales_revenue', 'sales_mwh', 'customers']].sum().reset_index()
tot = tot.merge(U[['utility_id_eia', 'state', 'year', 'res_price', 'res_customers', 'res_mwh', 'kind', 'choice_share']], on=['utility_id_eia', 'state', 'year'])
tot = tot[(tot.choice_share == 0) & (tot.sales_mwh > 0)]
tot['r_price'] = tot.res_price / (0.1 * tot.sales_revenue / tot.sales_mwh); tot['r_cust'] = tot.res_customers / tot.customers
tot['r_mwh'] = tot.res_mwh / tot.sales_mwh
small = tot[tot.sales_mwh < 200_000]                         # the short form is for utilities below 200,000 MWh a year
ratio = small.groupby(['kind', 'year'])[['r_price', 'r_cust', 'r_mwh']].median()
F = pq('core_eia861__yearly_short_form', ['utility_id_eia', 'utility_name_eia', 'entity_type', 'state', 'report_date', 'sales_revenue',
                                          'sales_mwh', 'customers'])
F = F[F.year.isin(YEARS) & (F.customers.fillna(0) > 0) & (F.sales_mwh.fillna(0) > 0) & (F.sales_revenue.fillna(0) > 0)].copy()
F['kind'] = F.entity_type.map(KIND).fillna(F.utility_id_eia.map(lab.entity.map(KIND))).fillna('public')     # nearly all are municipal
F = F.merge(ratio.reset_index(), on=['kind', 'year'], how='left').dropna(subset=['r_price'])
F['res_price'] = 0.1 * F.sales_revenue / F.sales_mwh * F.r_price
F['res_customers'] = F.customers.astype(float) * F.r_cust; F['res_mwh'] = F.sales_mwh * F.r_mwh
F['res_revenue'] = 10 * F.res_price * F.res_mwh; F['res_use'] = F.res_mwh / F.res_customers; F['res_bill'] = F.res_revenue / F.res_customers
F['choice_share'] = 0.0; F['res_price_bundled'] = F.res_price; F['short_form'] = True; F = F.rename(columns={'utility_name_eia': 'name'})
F = F[(F.res_price > 1) & (F.res_price < 100) & (F.res_use > 1) & (F.res_use < 60)]
F = F.merge(U[['utility_id_eia', 'state', 'year']].assign(full=1), on=['utility_id_eia', 'state', 'year'], how='left'); F = F[F.full.isna()]
U = pd.concat([U, F[[c for c in U.columns if c in F.columns]]], ignore_index=True)
print('short-form utility-state-years added', len(F))

# where the power comes from (utility total, all states)
O = pq('core_eia861__yearly_operational_data_misc', ['utility_id_eia', 'report_date', 'net_generation_mwh', 'wholesale_power_purchases_mwh',
                                                     'total_sources_mwh', 'retail_sales_mwh', 'sales_for_resale_mwh', 'summer_peak_demand_mw'])
O = O.groupby(['utility_id_eia', 'year'])[['net_generation_mwh', 'wholesale_power_purchases_mwh', 'total_sources_mwh', 'retail_sales_mwh',
                                           'sales_for_resale_mwh']].sum(min_count=1).reset_index()
O['own_gen_share'] = (O.net_generation_mwh.fillna(0) / O.total_sources_mwh.where(O.total_sources_mwh > 0)).clip(0, 1)
U = U.merge(O, on=['utility_id_eia', 'year'], how='left')

# reliability (IEEE standard where reported), minutes without power per customer a year
R = pq('core_eia861__yearly_reliability', ['utility_id_eia', 'state', 'report_date', 'standard', 'saidi_w_major_event_days_minutes',
                                           'saidi_wo_major_event_days_minutes', 'customers'])
R = R.sort_values('standard').drop_duplicates(['utility_id_eia', 'state', 'year'])          # 'ieee_standard' sorts first
U = U.merge(R[['utility_id_eia', 'state', 'year', 'saidi_w_major_event_days_minutes', 'saidi_wo_major_event_days_minutes']]
            .rename(columns={'saidi_w_major_event_days_minutes': 'saidi_all', 'saidi_wo_major_event_days_minutes': 'saidi_no_med'}),
            on=['utility_id_eia', 'state', 'year'], how='left')
U.to_csv(os.path.join(PROC, 'utility_year.csv'), index=False)

# retail choice: share of residential sales delivered for retail suppliers, by state. Texas counts as a choice state through its
# retail providers, whose sales are reported as bundled
Q = U.assign(mwh_del=U.res_mwh * U.choice_share.fillna(0)).groupby(['state', 'year'])[['mwh_del', 'res_mwh']].sum().reset_index()
Q['supplier_share'] = Q.mwh_del / Q.res_mwh
Q['choice_state'] = ((Q.supplier_share >= 0.05) | ((Q.state == 'TX') & (Q.year >= 2002))).astype(int)
Q[['state', 'year', 'supplier_share', 'choice_state']].to_csv(os.path.join(PROC, 'state_choice.csv'), index=False)
print(YEAR, 'retail-choice states:', ' '.join(Q[(Q.year == YEAR) & (Q.choice_state == 1)].state))
for y in [2001, 2010, YEAR, 2024]:
    d = U[U.year == y]
    print(y, 'utilities', d.utility_id_eia.nunique(), '| customers', round(d.res_customers.sum() / 1e6, 1), 'million | price',
          round(100 * d.res_revenue.sum() / d.res_mwh.sum() / 1000, 2), 'c/kWh | bill', round(d.res_revenue.sum() / d.res_customers.sum()))

# ---- counties served ----
T = pq('out_eia861__yearly_utility_service_territory', ['utility_id_eia', 'state', 'county_id_fips', 'population', 'report_date'])
T = T[T.year.isin(YEARS) & T.county_id_fips.notna()].drop_duplicates(['utility_id_eia', 'state', 'county_id_fips', 'year'])
sold = U[['utility_id_eia', 'year']].drop_duplicates().assign(sells=1)
tdu = T[T.state == 'TX'].merge(sold, on=['utility_id_eia', 'year'], how='left')
tdu = tdu[tdu.sells.isna() & (tdu.year >= 2002)].drop(columns='sells')                 # Texas delivery-only companies (retail competition from 2002)
rep = tdu.drop_duplicates(['county_id_fips', 'year']).assign(utility_id_eia=REP)
T = pd.concat([T, rep], ignore_index=True)
T = T.merge(U[['utility_id_eia', 'state', 'year', 'res_customers', 'res_price', 'res_use', 'res_bill', 'kind']], on=['utility_id_eia', 'state', 'year'])
T['population'] = T.population.astype(float)
T['customers_est'] = T.res_customers * T.population / T.groupby(['utility_id_eia', 'state', 'year']).population.transform('sum')
T = T[T.customers_est > 0].rename(columns={'county_id_fips': 'fips'})
T[['utility_id_eia', 'state', 'fips', 'year', 'customers_est', 'res_price', 'res_use', 'res_bill', 'kind']].to_parquet(os.path.join(PROC, 'utility_county.parquet'), index=False)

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
