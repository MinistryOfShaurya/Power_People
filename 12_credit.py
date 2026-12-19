#!/usr/bin/env python3
"""
Cost of a bill credit by distance and who would get it

(a) flat credit: households within a radius of a plant get a share of the bill off, paid by the rest of the utility, state or country
(b) levy on generation: plants of 25 MW+ pay a fixed USD per MWh, shared equally among households within 5 km
(c) the flat credit aimed at low-income households or graded by technology, beside a credit to low-income households everywhere
Who is within a radius = 2020 census blocks (06c_block_bands.py). Bills = ACS reported bills of households paying their own
(cost also at utility-reported bills, and with 300 or 400 USD a month for the open top band of the ACS, 325 in the main bill)
Each tract's bill, share paying their own bill and income mix are given to all of its households within the radius
The levy step needs the 2020 blocks (00_download.py blocks); without them it is skipped

Output: results/credit_flat.csv        eligible households, cost, surcharge on everyone else, by radius, plant size and pool
        results/credit_recipients.csv  who is eligible (income, tenure, owner type of utility) by radius and plant size
        results/credit_levy.csv        credit per household under the levy, also capped at the bill, and the levy per MW of capacity
        results/credit_targeted.csv    credit aimed at low-income households or graded by technology, and a credit to all low-income households
"""
import numpy as np, pandas as pd
from common import *

t = pd.read_parquet(os.path.join(PROC, 'tracts.parquet'))
t = t[(t.hh > 0) & t.bill_acs.notna()].copy()
t['payers'] = t.elec_charged_hh.fillna(t.hh).clip(upper=t.hh)     # households that pay an electricity bill of their own
t['bill_total'] = t.bill_acs * t.payers                 # USD a year, bill-paying households x mean reported bill
t['bill_total_861'] = t.res_bill * t.payers             # same at the utility's mean bill
for v in (300, 400): t[f'bill_total_{v}'] = 12 * (t.elec_cost_month + t.elec_cost_ge250_share * (v - 325)) * t.payers   # open top band at v USD a month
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
                             'cost_usd_billion_top_band_300': share * (t.bill_total_300 * e).sum() / 1e9, 'cost_usd_billion_top_band_400': share * (t.bill_total_400 * e).sum() / 1e9,
                             'credit_per_household_usd': wmean(share * t.bill_acs, t.payers * e),             # per household paying its own bill
                             'credit_per_eligible_household_usd': cost.sum() / eh.sum(),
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
try:
    b = blocks2020()
except AssertionError as err:
    print('levy skipped:', err); b = None
L = None
if b is not None:
    key = t.geoid_2020.fillna(t.geoid)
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
        e = credit > 0; pct = 100 * credit[e] / bill[e]; capped = np.minimum(credit[e], bill[e])    # credit no larger than the bill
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
                     'capped_credit_mean_usd': np.average(capped, weights=hh[e]), 'capped_credit_p10_usd': q(capped, 0.1), 'capped_credit_median_usd': q(capped, 0.5),
                     'capped_credit_p90_usd': q(capped, 0.9), 'capped_paid_usd_billion': (capped * hh[e]).sum() / 1e9,
                     'capped_credit_p10_pct_of_bill': q(np.minimum(pct, 100), 0.1), 'capped_credit_median_pct_of_bill': q(np.minimum(pct, 100), 0.5),
                     'capped_credit_p90_pct_of_bill': q(np.minimum(pct, 100), 0.9),
                     **{f'levy_usd_per_mw_year_{k}': levy * P.net_gen_mwh[P.main_group.isin(g)].sum() / P.cap_mw[P.main_group.isin(g)].sum()       # the levy as a fee per MW of capacity
                        for k, g in [('all', P.main_group.unique()), ('wind', ['wind']), ('solar', ['solar'])]}})
    L = pd.DataFrame(rows); L.to_csv(os.path.join(OUT, 'credit_levy.csv'), index=False)

# ---- (c) credits aimed at income or at technology, against an affordability credit with no distance rule ----
# low-income = at or below 80% of area median income (LEAD); payers of each group taken in the tract's proportion
# cost at ACS bills (tract mean) and at LEAD electricity spending of the group; surcharge = cost over the bills of everyone else in the country
e25, efos = within('d25', 2), within('d_fossil', 2)
eoth = (e25 - efos).clip(lower=0)                               # within 2 km of a 25 MW+ plant, none of them fossil
low = t.lead_low_income_share.fillna(0); pr = t.payers / t.hh
SCHEMES = [('flat: all households within 2 km', [(0.25, e25)], 1.0, 'lead_elec_per_hh'),
           ('fossil only: households within 2 km of a fossil plant', [(0.25, efos)], 1.0, 'lead_elec_per_hh'),
           ('by technology: within 2 km of a fossil plant, other plants only', [(0.25, efos), (0.10, eoth)], 1.0, 'lead_elec_per_hh'),
           ('income-targeted: low-income households within 2 km', [(0.25, e25)], low, 'lead_low_elec_per_hh'),
           ('affordability: all low-income households, no distance rule', [(0.25, pd.Series(1.0, index=t.index))], low, 'lead_low_elec_per_hh')]
rows = []
for lab, tiers, grp, spend in SCHEMES:
    hh_e = sum(e for _, e in tiers) * grp * t.hh
    pay_e = hh_e * pr
    cost = sum(sh * e * grp * t.bill_total for sh, e in tiers)
    cost_lead = sum(sh * e * grp * pr * t.hh * t[spend].fillna(t.bill_acs) for sh, e in tiers)
    near = sum(sh * np.minimum(e, e25) * grp * t.bill_total for sh, e in tiers)      # part of the cost paid to households within 2 km
    lowc = sum(sh * e * low * t.bill_total for sh, e in tiers)                # part paid to low-income households (all of it when targeted)
    rec = sum(e * grp * t.bill_total for _, e in tiers)
    rows.append({'scheme': lab, 'credit_share_of_bill': '; '.join(f'{100 * sh:.0f}%' for sh, _ in tiers),
                 'eligible_households': hh_e.sum(), 'eligible_payers': pay_e.sum(), 'eligible_low_income_households': (sum(e for _, e in tiers) * low * t.hh).sum(),
                 'cost_usd_billion': cost.sum() / 1e9, 'cost_usd_billion_at_lead_spending': cost_lead.sum() / 1e9,
                 'credit_per_payer_usd': cost.sum() / pay_e.sum(), 'credit_per_payer_usd_at_lead_spending': cost_lead.sum() / pay_e.sum(),
                 'credit_per_eligible_household_usd': cost.sum() / hh_e.sum(),
                 'cost_share_to_households_within_2km': near.sum() / cost.sum(), 'cost_share_to_low_income': lowc.sum() / cost.sum(),
                 'surcharge_country_pct': 100 * cost.sum() / (t.bill_total.sum() - rec.sum())})
C = pd.DataFrame(rows); C.to_csv(os.path.join(OUT, 'credit_targeted.csv'), index=False)
print(C.round(3).to_string(index=False))
print(F[(F.plants == '25 MW or more') & (F.credit_share_of_bill == 0.25)].round(3).to_string(index=False))
if L is not None: print(L.round(3).T.to_string())
