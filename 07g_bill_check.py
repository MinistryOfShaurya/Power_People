#!/usr/bin/env python3
"""
Checks that use data collected by hand: July 2022 bills from tariff documents, and the inventory of host-benefit programmes.

The bills at 900 and 600 kWh per month were read from the tariff sheets and rider statements of each utility
(data_processed/bill_check_2022.csv).
    base: customer and energy charges only
    all-in: includes every rider and the default supply price, but no taxes
Only the rows marked verified = yes are included in the summary.

The inventory lists programmes that return money to places or people near plants (data_processed/host_benefit_programs.csv).
    A: bill credit to households
    B: payment to a local government or fund
    C: payment to neighbours
    D: cheaper power through local ownership or allocation
The programmes are also counted by form of payment (bill credit, electricity-indexed cheque, cash, payment to a government
or fund, cheaper power) and by who is eligible (households of the host town, households of the host county, owners or
residents near the plant, local governments, all customers of a utility).

Output:
    results/bill_check.csv             tariff bill, URDB standard bill (07e) and EIA-861 average price of each utility
    results/bill_check_summary.csv     medians over the verified rows
    results/host_programs.csv          number of programmes by category and verification
    results/host_programs_by_form.csv  number of programmes by form of payment and by who is eligible
"""
import numpy as np, pandas as pd
from common import *

A = pd.read_csv(os.path.join(PROC, 'bill_check_2022.csv'))
B = pd.read_csv(os.path.join(OUT, 'urdb_standard_bill_2022.csv'))
UY = pd.read_csv(os.path.join(PROC, 'utility_year.csv'), usecols=['utility_id_eia', 'state', 'year', 'res_price'])
UY = UY[UY.year == 2022].drop(columns='year').rename(columns={'res_price': 'eia_price'})
for k in ['base', 'allin']: A[f'{k}_price_900'] = 100 * pd.to_numeric(A[f'{k}_bill_900'], errors='coerce') / 900
m = (A.merge(B[['utility_id_eia', 'state', 'schedule', 'rule', 'main', 'start', 'price_900']], on=['utility_id_eia', 'state'], how='left')
      .merge(UY, on=['utility_id_eia', 'state'], how='left'))
m['urdb_over_allin'] = m.price_900 / m.allin_price_900; m['eia_over_allin'] = m.eia_price / m.allin_price_900
m[['utility_id_eia', 'state', 'utility', 'schedule_name', 'verified', 'schedule', 'rule', 'main', 'start', 'base_price_900', 'allin_price_900', 'price_900',
   'eia_price', 'urdb_over_allin', 'eia_over_allin']].to_csv(os.path.join(OUT, 'bill_check.csv'), index=False)

v = m[(m.verified == 'yes') & m.allin_price_900.notna()]
vm = v[v.main == True]  # noqa: E712
S = []
for lab, d in [('verified rows', v), ('verified rows, URDB main sample', vm)]:
    S.append({'sample': lab, 'rows': len(d), 'utilities': d.utility_id_eia.nunique(), 'median_urdb_over_allin': d.urdb_over_allin.median(),
              'median_eia_over_allin': d.eia_over_allin.median(), 'urdb_within_10pct': int((d.urdb_over_allin.sub(1).abs() <= 0.10).sum())})
# Zones A and F of Niagara Mohawk at the all-in prices of July 2022: households within 5 km compared with
# households beyond 5 km (zone households from 07f).
Z = pd.read_csv(os.path.join(OUT, 'zone_prices.csv'))
Z = Z[Z.utility.str.startswith('Niagara') & Z.zone.isin(['A', 'F'])].set_index('zone')
Z['allin'] = pd.Series({z: v.loc[v.utility.str.contains(f'Zone {z}'), 'allin_price_900'].iloc[0] for z in ['A', 'F']})
Z['beyond'] = Z.households - Z.households_within_5km
near = wmean(Z.allin, Z.households_within_5km); far = wmean(Z.allin, Z.beyond)
S.append({'sample': 'Niagara Mohawk zones A and F, July-2022 all-in price: within 5 km vs beyond 5 km (%)', 'rows': 2, 'utilities': 1,
          'near_vs_far_pct': 100 * (near / far - 1), 'zone_A_vs_F_pct': 100 * (Z.allin['A'] / Z.allin['F'] - 1)})
pd.DataFrame(S).to_csv(os.path.join(OUT, 'bill_check_summary.csv'), index=False)

H = pd.read_csv(os.path.join(PROC, 'host_benefit_programs.csv'))
H.groupby(['category', 'verified']).size().rename('programmes').reset_index().to_csv(os.path.join(OUT, 'host_programs.csv'), index=False)
H.groupby(['payment_form', 'eligibility']).size().rename('programmes').reset_index().to_csv(os.path.join(OUT, 'host_programs_by_form.csv'), index=False)
print(pd.DataFrame(S).round(3).to_string(index=False))
print('programmes:', len(H), '| verified:', int((H.verified == 'yes').sum()), '| bill credits to households (A):', int((H.category == 'A').sum()),
      '| paid to households of the host town:', int((H.eligibility == 'households of the host town').sum()))
