#!/usr/bin/env python3
"""
What a bill credit by distance would cost, and who would receive it

Two designs. (a) A flat credit: every household within a radius of a plant has a share of its electricity bill taken
off, paid for by the other households of the same utility, state or country. (b) A levy on generation: every plant
of 25 MW or more pays a fixed amount per MWh generated, shared equally among the households within 5 km of it.
Bills are those that households report in the ACS, counted for the households that pay a bill of their own; the cost
is also shown at the bills that utilities report. Incomes by band come from LEAD.

Output: results/credit_flat.csv        eligible households, cost and the surcharge on everyone else, by radius, plant size and pool
        results/credit_recipients.csv  who the eligible households are (income, tenure, owner type of utility) by radius and plant size
        results/credit_levy.csv        spread of the credit per household under the levy on generation, and the levy per MW of capacity
"""
import numpy as np, pandas as pd
from common import *

t = pd.read_parquet(os.path.join(PROC, 'tracts.parquet'))
t = t[(t.hh > 0) & t.bill_acs.notna()].copy()
t['payers'] = t.elec_charged_hh.fillna(t.hh).clip(upper=t.hh)     # households that pay an electricity bill of their own
t['bill_total'] = t.bill_acs * t.payers                 # USD a year, the bill-paying households of the tract at the mean reported bill
t['bill_total_861'] = t.res_bill * t.payers             # the same at the mean bill that the tract's utility reports
SIZE = {'d25': '25 MW or more', 'd100': '100 MW or more', 'd500': '500 MW or more', 'd_fossil': 'fossil, 25 MW or more'}
POOL = {'utility': ['utility_id_eia', 'state_fips'], 'state': ['state_fips'], 'country': []}

# ---- (a) flat credit ----
rows, who = [], []
for col, lab in SIZE.items():
    for r in (2, 5, 10):
        e = t[col] <= r
        for share in (0.1, 0.25, 0.5):
            cost = share * t.bill_total.where(e, 0)
            for pool, keys in POOL.items():
                if keys:
                    g = t.assign(cost=cost, rest=t.bill_total.where(~e, 0), e=e * t.hh).groupby(keys)
                    c, rest, eh = g.cost.transform('sum'), g.rest.transform('sum'), g.e.transform('sum')
                else:
                    c, rest, eh = cost.sum(), t.bill_total.where(~e, 0).sum(), (e * t.hh).sum()
                s = pd.Series(100 * c / rest, index=t.index).replace([np.inf, -np.inf], np.nan)      # surcharge on the others, % of bill
                o = ~e & (pd.Series(eh, index=t.index) > 0)                                          # households that pay for somebody
                rows.append({'plants': lab, 'radius_km': r, 'credit_share_of_bill': share, 'pool': pool,
                             'eligible_households': (e * t.hh).sum(), 'eligible_share': (e * t.hh).sum() / t.hh.sum(),
                             'eligible_payers': t.payers[e].sum(),                                      # the households that would see the credit on a bill of their own
                             'cost_usd_billion': cost.sum() / 1e9, 'cost_usd_billion_at_utility_bills': share * t.bill_total_861.where(e, 0).sum() / 1e9,
                             'credit_per_household_usd': wmean(share * t.bill_acs[e], t.payers[e]),
                             'surcharge_mean_pct': wmean(s[o], t.hh[o]), 'surcharge_p90_pct': wquant(s[o], t.hh[o], 0.9),
                             'households_with_no_one_to_pay_share': (t.hh[e & s.isna()]).sum() / max((e * t.hh).sum(), 1)})
        d, f = t[e], t[~e]
        who.append({'plants': lab, 'radius_km': r, **{k + '_eligible': wmean(d[k], d.hh) for k in
                    ['med_hh_income', 'poverty_rate', 'lead_low_income_share', 'renter_share', 'burden_acs_pct', 'bill_acs', 'res_price', 'coop_share', 'public_share', 'iou_share']},
                    **{k + '_others': wmean(f[k], f.hh) for k in ['med_hh_income', 'poverty_rate', 'lead_low_income_share', 'renter_share', 'burden_acs_pct', 'bill_acs', 'res_price']}})
F = pd.DataFrame(rows); F.to_csv(os.path.join(OUT, 'credit_flat.csv'), index=False)
pd.DataFrame(who).to_csv(os.path.join(OUT, 'credit_recipients.csv'), index=False)

# ---- (b) levy on generation, shared within 5 km of each plant ----
P = pd.read_csv(os.path.join(PROC, 'plants.csv')); P = P[(P.cap_mw >= 25) & (P.net_gen_mwh > 0)].reset_index(drop=True)
tr = tree(t.lat, t.lon); hh = t.hh.to_numpy(float); bill = t.bill_acs.to_numpy(float)
ind = tr.query_radius(np.radians(np.c_[P.lat, P.lon]), r=5 / R_EARTH)
P['hh_5km'] = [hh[i].sum() for i in ind]
rows = []
for levy in (0.5, 1.0, 2.0):                                   # USD per MWh generated
    credit = np.zeros(len(t))
    for i, g, n in zip(ind, P.net_gen_mwh.to_numpy(), P.hh_5km.to_numpy()):
        if n > 0: credit[i] += levy * g / n
    e = credit > 0; pct = 100 * credit[e] / bill[e]
    q = lambda x, a: wquant(x, hh[e], a)
    rows.append({'levy_usd_per_mwh': levy, 'plants': len(P), 'plants_with_no_household_within_5km': int((P.hh_5km == 0).sum()),
                 'generation_share_of_those_plants': P.net_gen_mwh[P.hh_5km == 0].sum() / P.net_gen_mwh.sum(),
                 'levy_usd_billion': levy * P.net_gen_mwh.sum() / 1e9, 'fund_usd_billion': levy * P.net_gen_mwh[P.hh_5km > 0].sum() / 1e9,
                 'eligible_households': hh[e].sum(),
                 'credit_mean_usd': np.average(credit[e], weights=hh[e]), 'credit_p10_usd': q(credit[e], 0.1), 'credit_median_usd': q(credit[e], 0.5),
                 'credit_p90_usd': q(credit[e], 0.9), 'credit_p99_usd': q(credit[e], 0.99), 'credit_median_pct_of_bill': q(pct, 0.5),
                 'households_credit_above_bill_share': hh[e][pct >= 100].sum() / hh[e].sum(),
                 'fund_share_to_top_tenth_of_households': (credit[e] * hh[e])[credit[e] >= q(credit[e], 0.9)].sum() / (credit[e] * hh[e]).sum(),
                 **{f'levy_usd_per_mw_year_{k}': levy * P.net_gen_mwh[P.main_group.isin(g)].sum() / P.cap_mw[P.main_group.isin(g)].sum()       # the levy as a fee per MW of capacity
                    for k, g in [('all', P.main_group.unique()), ('wind', ['wind']), ('solar', ['solar'])]}})
L = pd.DataFrame(rows); L.to_csv(os.path.join(OUT, 'credit_levy.csv'), index=False)
print(F[(F.plants == '25 MW or more') & (F.credit_share_of_bill == 0.25)].round(3).to_string(index=False))
print(L.round(3).T.to_string())
