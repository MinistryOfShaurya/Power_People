#!/usr/bin/env python3
"""
Cost of a bill credit by distance and who would get it

(a) flat credit: households within a radius of a plant get a share of the bill off, paid by the rest of the utility, state or country
(b) levy on generation: plants of 25 MW+ pay a fixed USD per MWh, shared equally among households within 5 km
Who is within a radius = 2020 census blocks (06c_block_bands.py). Bills = ACS reported bills of households paying their own
(cost also at utility-reported bills)

Output: results/credit_flat.csv        eligible households, cost, surcharge on everyone else, by radius, plant size and pool
        results/credit_recipients.csv  who is eligible (income, tenure, owner type of utility) by radius and plant size
        results/credit_levy.csv        credit per household under the levy, and the levy per MW of capacity
"""
import numpy as np, pandas as pd
from common import *

t = pd.read_parquet(os.path.join(PROC, 'tracts.parquet'))
t = t[(t.hh > 0) & t.bill_acs.notna()].copy()
t['payers'] = t.elec_charged_hh.fillna(t.hh).clip(upper=t.hh)     # households that pay an electricity bill of their own
t['bill_total'] = t.bill_acs * t.payers                 # USD a year, bill-paying households x mean reported bill
t['bill_total_861'] = t.res_bill * t.payers             # same at the utility's mean bill
BB = pd.read_parquet(os.path.join(PROC, 'tract_block_bands.parquet')).set_index('geoid')
SIZE = {'d25': '25 MW or more', 'd100': '100 MW or more', 'd500': '500 MW or more', 'd_fossil': 'fossil, 25 MW or more'}
POOL = {'utility': ['utility_id_eia', 'state_fips'], 'state': ['state_fips'], 'country': []}
WITHIN = {2: BAND_LABEL[:1], 5: BAND_LABEL[:2], 10: BAND_LABEL[:3]}


def within(col, r):
    """Share of the residents of each tract within r km of a plant (tract centre where a tract has no block match)"""
    s = sum(t.geoid.map(BB[f'{col}_{k}']) for k in WITHIN[r])
    return s.fillna((t[col] <= r).astype(float)).clip(0, 1)


# ---- (a) flat credit ----
rows, who = [], []
for col, lab in SIZE.items():
    for r in (2, 5, 10):
        e = within(col, r); eh = e * t.hh
        for share in (0.1, 0.25, 0.5):
            cost = share * t.bill_total * e; rest = t.bill_total * (1 - e)
            for pool, keys in POOL.items():
                if keys:
                    g = t.assign(cost=cost, rest=rest, eh=eh).groupby(keys)
                    c, rs, ehp = g.cost.transform('sum'), g.rest.transform('sum'), g.eh.transform('sum')
                else:
                    c, rs, ehp = cost.sum(), rest.sum(), eh.sum()
                s = pd.Series(100 * c / rs, index=t.index).replace([np.inf, -np.inf], np.nan)        # surcharge on the others, % of bill
                wo = (t.hh * (1 - e)).where(pd.Series(ehp, index=t.index) > 0, 0)                    # households paying the surcharge
                rows.append({'plants': lab, 'radius_km': r, 'credit_share_of_bill': share, 'pool': pool,
                             'eligible_households': eh.sum(), 'eligible_share': eh.sum() / t.hh.sum(),
                             'eligible_payers': (t.payers * e).sum(),                                   # households that would see the credit on their own bill
                             'cost_usd_billion': cost.sum() / 1e9, 'cost_usd_billion_at_utility_bills': share * (t.bill_total_861 * e).sum() / 1e9,
                             'credit_per_household_usd': wmean(share * t.bill_acs, t.payers * e),
                             'surcharge_mean_pct': wmean(s, wo), 'surcharge_p90_pct': wquant(s, wo, 0.9),
                             'surcharge_low_income_mean_pct': wmean(s, wo * t.lead_low_income_share),       # the same on households at or below 80% of area median income
                             'payers_low_income_share': wmean(t.lead_low_income_share, wo),
                             'households_with_no_one_to_pay_share': eh[s.isna()].sum() / max(eh.sum(), 1)})
        we, wf = t.hh * e, t.hh * (1 - e)
        who.append({'plants': lab, 'radius_km': r, **{k + '_eligible': wmean(t[k], we) for k in
                    ['med_hh_income', 'poverty_rate', 'lead_low_income_share', 'renter_share', 'elec_not_charged_share', 'burden_acs_pct', 'bill_acs', 'res_price',
                     'coop_share', 'public_share', 'iou_share']},
                    **{k + '_others': wmean(t[k], wf) for k in ['med_hh_income', 'poverty_rate', 'lead_low_income_share', 'renter_share', 'elec_not_charged_share',
                                                                 'burden_acs_pct', 'bill_acs', 'res_price']}})
F = pd.DataFrame(rows); F.to_csv(os.path.join(OUT, 'credit_flat.csv'), index=False)
pd.DataFrame(who).to_csv(os.path.join(OUT, 'credit_recipients.csv'), index=False)

# ---- (b) levy on generation, shared within 5 km of each plant, block by block ----
P = pd.read_csv(os.path.join(PROC, 'plants.csv')); P = P[(P.cap_mw >= 25) & (P.net_gen_mwh > 0)].reset_index(drop=True)
b = blocks2020(); key = t.geoid_2020.fillna(t.geoid)
ratio = (t.hh / t['pop']).where(t['pop'] > 0).groupby(key).first(); bills = t.bill_acs.groupby(key).first()
b['hh'] = b['pop'] * b.tract_geoid.map(ratio); b['bill'] = b.tract_geoid.map(bills); b = b[b.hh.notna() & b.bill.notna()].reset_index(drop=True)
hh = b.hh.to_numpy(float); bill = b.bill.to_numpy(float)
ind = tree(b.lat, b.lon).query_radius(np.radians(np.c_[P.lat, P.lon]), r=5 / R_EARTH)
P['hh_5km'] = [hh[i].sum() for i in ind]
Pt = pd.read_parquet(os.path.join(PROC, 'tracts.parquet'), columns=['lat', 'lon', 'hh']); Pt = Pt[Pt.hh > 0]
P['hh_5km_tract'] = radius_sum(tree(Pt.lat, Pt.lon), Pt.hh, P.lat, P.lon, 5)                    # the same from tract centres, for comparison
rows = []
for levy in (0.5, 1.0, 2.0):                                   # USD per MWh generated
    credit = np.zeros(len(b))
    for i, g, n in zip(ind, P.net_gen_mwh.to_numpy(), P.hh_5km.to_numpy()):
        if n > 0: credit[i] += levy * g / n
    e = credit > 0; pct = 100 * credit[e] / bill[e]
    q = lambda x, a: wquant(x, hh[e], a)
    rows.append({'levy_usd_per_mwh': levy, 'plants': len(P), 'plants_with_no_household_within_5km': int((P.hh_5km == 0).sum()),
                 'generation_share_of_those_plants': P.net_gen_mwh[P.hh_5km == 0].sum() / P.net_gen_mwh.sum(),
                 'plants_with_no_household_within_5km_tract_centres': int((P.hh_5km_tract == 0).sum()),
                 'generation_share_of_those_plants_tract_centres': P.net_gen_mwh[P.hh_5km_tract == 0].sum() / P.net_gen_mwh.sum(),
                 'levy_usd_billion': levy * P.net_gen_mwh.sum() / 1e9, 'fund_usd_billion': levy * P.net_gen_mwh[P.hh_5km > 0].sum() / 1e9,
                 'eligible_households': hh[e].sum(),
                 'credit_mean_usd': np.average(credit[e], weights=hh[e]), 'credit_p10_usd': q(credit[e], 0.1), 'credit_median_usd': q(credit[e], 0.5),
                 'credit_p90_usd': q(credit[e], 0.9), 'credit_p99_usd': q(credit[e], 0.99), 'credit_median_pct_of_bill': q(pct, 0.5),
                 'households_credit_above_bill_share': hh[e][pct >= 100].sum() / hh[e].sum(),
                 'fund_share_to_top_tenth_of_households': (credit[e] * hh[e])[credit[e] >= q(credit[e], 0.9)].sum() / (credit[e] * hh[e]).sum(),
                 'fund_share_above_the_bill': (np.clip(credit[e] - bill[e], 0, None) * hh[e]).sum() / (credit[e] * hh[e]).sum(),      # money left once every bill is paid in full
                 **{f'levy_usd_per_mw_year_{k}': levy * P.net_gen_mwh[P.main_group.isin(g)].sum() / P.cap_mw[P.main_group.isin(g)].sum()       # the levy as a fee per MW of capacity
                    for k, g in [('all', P.main_group.unique()), ('wind', ['wind']), ('solar', ['solar'])]}})
L = pd.DataFrame(rows); L.to_csv(os.path.join(OUT, 'credit_levy.csv'), index=False)
print(F[(F.plants == '25 MW or more') & (F.credit_share_of_bill == 0.25)].round(3).to_string(index=False))
print(L.round(3).T.to_string())
