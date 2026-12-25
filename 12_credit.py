#!/usr/bin/env python3
"""
Calculate the cost of a bill credit that depends on distance to a plant, and show who would receive it.

(a) Flat credit: households within a given radius of a plant receive a share of their bill as a credit. The other customers
    of the utility, state or country pay for it.
(b) Levy on generation: plants of 25 MW or more pay a fixed amount in USD per MWh. The money is shared equally among
    the households within 5 km.
(c) Targeted credit: the flat credit is limited to low-income households or varies by technology. It is compared with a
    credit to low-income households everywhere.

The households within a radius are found from the 2020 census blocks (06c_block_bands.py). Bills are the ACS reported bills
of households that pay their own bill. The cost is also calculated with the bills that utilities report, and with 300 or
400 USD per month for the open top band of the ACS (the main bill uses 325).
Each tract's bill, share of households that pay their own bill, and income mix are applied to all of its households within
the radius.
The levy step needs the 2020 blocks (00_download.py blocks). Without them, this step is skipped.

Output:
    results/credit_flat.csv           eligible households, cost and surcharge on the other customers, by radius, plant size and paying group
    results/credit_recipients.csv     income, tenure and utility type of the eligible households, by radius and plant size
    results/credit_levy.csv           credit per household under the levy, also with the credit capped at the bill, and the levy per MW of capacity
    results/credit_targeted.csv       credits limited to low-income households or graded by technology, and a credit to all low-income households
    results/credit_income_bounds.csv  low-income households within the radius if they live as far from or as close to the plant as their tract allows
"""
import numpy as np, pandas as pd
from common import *

t = pd.read_parquet(os.path.join(PROC, 'tracts.parquet'))
t = t[(t.hh > 0) & t.bill_acs.notna()].copy()
# Households that pay their own electricity bill.
t['payers'] = t.elec_charged_hh.fillna(t.hh).clip(upper=t.hh)
# USD per year: number of households that pay a bill multiplied by the mean reported bill.
t['bill_total'] = t.bill_acs * t.payers
# The same with the mean bill of the utility.
t['bill_total_861'] = t.res_bill * t.payers
# The same with the open top band set to v USD per month.
for v in (300, 400): t[f'bill_total_{v}'] = 12 * (t.elec_cost_month + t.elec_cost_ge250_share * (v - 325)) * t.payers
BB = pd.read_parquet(os.path.join(PROC, 'tract_block_bands.parquet')).set_index('geoid')
SIZE = {'d25': '25 MW or more', 'd100': '100 MW or more', 'd500': '500 MW or more', 'd_fossil': 'fossil, 25 MW or more'}
POOL = {'utility': ['utility_id_eia', 'state_fips'], 'state': ['state_fips'], 'country': []}
WITHIN = {2: BAND_LABEL[:1], 5: BAND_LABEL[:2], 10: BAND_LABEL[:3]}


def within(col, r):
    """Return the share of each tract's residents within r km of a plant. Tracts without a block match use the tract centre."""
    s = sum(t.geoid.map(BB[f'{col}_{k}']) for k in WITHIN[r])
    return s.fillna((t[col] <= r).astype(float)).clip(0, 1)


# (a) Flat credit.
rows, who = [], []
for col, lab in SIZE.items():
    for r in (2, 5, 10):
        e = within(col, r); eh = e * t.hh
        for share in (0.1, 0.25, 0.5):
            # Cost of the credit, and the total bills of the households that pay for it.
            cost = share * t.bill_total * e; rest = t.bill_total * (1 - e)
            for pool, keys in POOL.items():
                if keys:
                    g = t.assign(cost=cost, rest=rest, eh=eh).groupby(keys)
                    c, rs, ehp = g.cost.transform('sum'), g.rest.transform('sum'), g.eh.transform('sum')
                else:
                    c, rs, ehp = cost.sum(), rest.sum(), eh.sum()
                # Surcharge on the other customers, as a percentage of their bill.
                s = pd.Series(100 * c / rs, index=t.index).replace([np.inf, -np.inf], np.nan)
                # Number of households that pay the surcharge.
                wo = (t.hh * (1 - e)).where(pd.Series(ehp, index=t.index) > 0, 0)
                rows.append({'plants': lab, 'radius_km': r, 'credit_share_of_bill': share, 'pool': pool,
                             'eligible_households': eh.sum(), 'eligible_share': eh.sum() / t.hh.sum(),
                             'eligible_payers': (t.payers * e).sum(),                                   # households that would see the credit on their own bill
                             'cost_usd_billion': cost.sum() / 1e9, 'cost_usd_billion_at_utility_bills': share * (t.bill_total_861 * e).sum() / 1e9,
                             'cost_usd_billion_top_band_300': share * (t.bill_total_300 * e).sum() / 1e9, 'cost_usd_billion_top_band_400': share * (t.bill_total_400 * e).sum() / 1e9,
                             'credit_per_household_usd': wmean(share * t.bill_acs, t.payers * e),             # mean over households that pay their own bill
                             'credit_per_eligible_household_usd': cost.sum() / eh.sum(),
                             'surcharge_mean_pct': wmean(s, wo), 'surcharge_p90_pct': wquant(s, wo, 0.9),
                             'surcharge_low_income_mean_pct': wmean(s, wo * t.lead_low_income_share),       # the same for households at or below 80% of area median income
                             'payers_low_income_share': wmean(t.lead_low_income_share, wo),
                             'households_with_no_one_to_pay_share': eh[s.isna()].sum() / max(eh.sum(), 1),
                             'cost_with_no_one_to_pay_usd_billion': cost[s.isna()].sum() / 1e9})
        we, wf = t.hh * e, t.hh * (1 - e)
        who.append({'plants': lab, 'radius_km': r, **{k + '_eligible': wmean(t[k], we) for k in
                    ['med_hh_income', 'poverty_rate', 'lead_low_income_share', 'renter_share', 'elec_not_charged_share', 'burden_acs_pct', 'bill_acs', 'res_price',
                     'coop_share', 'public_share', 'iou_share']},
                    **{k + '_others': wmean(t[k], wf) for k in ['med_hh_income', 'poverty_rate', 'lead_low_income_share', 'renter_share', 'elec_not_charged_share',
                                                                 'burden_acs_pct', 'bill_acs', 'res_price']}})
F = pd.DataFrame(rows); F.to_csv(os.path.join(OUT, 'credit_flat.csv'), index=False)
pd.DataFrame(who).to_csv(os.path.join(OUT, 'credit_recipients.csv'), index=False)

# (b) Levy on generation, shared among the households within 5 km of each plant, block by block.
P = pd.read_csv(os.path.join(PROC, 'plants.csv')); P = P[(P.cap_mw >= 25) & (P.net_gen_mwh > 0)].reset_index(drop=True)
try:
    b = blocks2020()
except AssertionError as err:
    print('levy skipped:', err); b = None
L = None
if b is not None:
    key = t.geoid_2020.fillna(t.geoid)
    ratio = (t.hh / t['pop']).where(t['pop'] > 0).groupby(key).first(); bills = t.bill_acs.groupby(key).first()
    # Households in each block, from the tract's households per person.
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
        # The capped credit is no larger than the household's bill.
        e = credit > 0; pct = 100 * credit[e] / bill[e]; capped = np.minimum(credit[e], bill[e])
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
                     # Share of the money that remains after every bill is paid in full.
                     'fund_share_above_the_bill': (np.clip(credit[e] - bill[e], 0, None) * hh[e]).sum() / (credit[e] * hh[e]).sum(),
                     'capped_credit_mean_usd': np.average(capped, weights=hh[e]), 'capped_credit_p10_usd': q(capped, 0.1), 'capped_credit_median_usd': q(capped, 0.5),
                     'capped_credit_p90_usd': q(capped, 0.9), 'capped_paid_usd_billion': (capped * hh[e]).sum() / 1e9,
                     'capped_credit_p10_pct_of_bill': q(np.minimum(pct, 100), 0.1), 'capped_credit_median_pct_of_bill': q(np.minimum(pct, 100), 0.5),
                     'capped_credit_p90_pct_of_bill': q(np.minimum(pct, 100), 0.9),
                     **{f'levy_usd_per_mw_year_{k}': levy * P.net_gen_mwh[P.main_group.isin(g)].sum() / P.cap_mw[P.main_group.isin(g)].sum()       # the levy expressed as a fee per MW of capacity
                        for k, g in [('all', P.main_group.unique()), ('wind', ['wind']), ('solar', ['solar'])]}})
    L = pd.DataFrame(rows); L.to_csv(os.path.join(OUT, 'credit_levy.csv'), index=False)

# (c) Credits that depend on income or technology, compared with a credit to low-income households that does
# not depend on distance.
# Low-income households are those at or below 80% of area median income (LEAD). The share that pays its own
# bill is assumed to be the same for every income group in a tract.
# The cost is calculated from ACS bills (tract mean) and from the group's electricity spending in LEAD. The
# surcharge is the cost divided by the bills of all other households in the country.
e25, efos = within('d25', 2), within('d_fossil', 2)
# Within 2 km of a plant of 25 MW or more, but not within 2 km of a fossil plant.
eoth = (e25 - efos).clip(lower=0)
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
    # Part of the cost that goes to households within 2 km.
    near = sum(sh * np.minimum(e, e25) * grp * t.bill_total for sh, e in tiers)
    # Part that goes to low-income households (all of it when the credit is limited to them).
    lowc = sum(sh * e * low * t.bill_total for sh, e in tiers)
    rec = sum(e * grp * t.bill_total for _, e in tiers)
    rows.append({'scheme': lab, 'credit_share_of_bill': '; '.join(f'{100 * sh:.0f}%' for sh, _ in tiers),
                 'eligible_households': hh_e.sum(), 'eligible_payers': pay_e.sum(), 'eligible_low_income_households': (sum(e for _, e in tiers) * low * t.hh).sum(),
                 'cost_usd_billion': cost.sum() / 1e9, 'cost_usd_billion_at_lead_spending': cost_lead.sum() / 1e9,
                 'credit_per_payer_usd': cost.sum() / pay_e.sum(), 'credit_per_payer_usd_at_lead_spending': cost_lead.sum() / pay_e.sum(),
                 'credit_per_eligible_household_usd': cost.sum() / hh_e.sum(),
                 'cost_share_to_households_within_2km': near.sum() / cost.sum(), 'cost_share_to_low_income': lowc.sum() / cost.sum(),
                 'surcharge_country_pct': 100 * cost.sum() / (t.bill_total.sum() - rec.sum())})
C = pd.DataFrame(rows); C.to_csv(os.path.join(OUT, 'credit_targeted.csv'), index=False)

# The targeted credit assumes that low-income households are spread evenly within each tract. These rows also show the
# fewest and the most of them that could live within the radius, given the two shares of the tract.
rows = []
for r in (2, 5):
    e = within('d25', r)
    for lab, j in [('fewest', (e + low - 1).clip(lower=0)), ('spread evenly', e * low), ('most', np.minimum(e, low))]:
        c = (0.25 * j * t.bill_total).sum()
        rows.append({'radius_km': r, 'low_income_households_within_the_radius': lab, 'households': (j * t.hh).sum(),
                     'share_of_low_income_households': (j * t.hh).sum() / (low * t.hh).sum(), 'cost_usd_billion': c / 1e9,
                     'surcharge_country_pct': 100 * c / (t.bill_total.sum() - (j * t.bill_total).sum())})
I = pd.DataFrame(rows); I.to_csv(os.path.join(OUT, 'credit_income_bounds.csv'), index=False)
print(I.round(4).to_string(index=False))
print(C.round(3).to_string(index=False))
print(F[(F.plants == '25 MW or more') & (F.credit_share_of_bill == 0.25)].round(3).to_string(index=False))
if L is not None: print(L.round(3).T.to_string())
