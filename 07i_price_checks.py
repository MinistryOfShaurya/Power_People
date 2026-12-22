#!/usr/bin/env python3
"""
Further checks on the price near plants and on the search of the rate schedules

Same model as 07_gradients.py (Eq. 1), 0-2 km band
    1. equivalence margin from the wild cluster bootstrap (largest absolute end of the 90% bootstrap-t interval) beside the margin from the
       clustered standard error, bootstrap p with the null imposed, with and without New York, within states and within counties
    2. short-form utilities left out, within counties, all tracts and public power
    3. public power within counties: is the estimate different in counties with public-power residents within 2 km and beyond 25 km?
       share within 2 km x (county has both ends), then every regressor x (county has both ends)
Rate schedules (URDB records as in 07e_rate_schedules.py)
    4. start years and recorded end dates of the records in force in 2022 and of the standard schedules, by households
    5. the terms that mark a host, over the residential records of every year, and "payment in lieu" with case ignored
    6. the same terms on the text of the host-benefit programmes of data_processed/host_benefit_programs.csv (what the search would find if a
       record were worded like the programmes)
    7. utilities whose concurrent standard schedules name places (results/urdb_zone_schedules.csv), those with rates inside and outside a
       city, and the ones among them that operate a plant of 25 MW or more
    8. words for a distance (mile, radius, feet, adjacent, vicinity, dam, power station, kilometre, reservoir) on the name and description of
       the records in force in 2022, and every term on their three comment fields, which list the riders of a rate. Every matched record
       was read and given one category (data_processed/urdb_distance_term_review.csv)

Output: results/price_checks.csv             0-2 km estimate, intervals, margins and p values by check
        results/public_power_interaction.csv difference in the public-power estimate between counties with both ends and the others
        results/urdb_dates.csv               start years and end dates
        results/urdb_term_checks.csv         terms over every year and on the programme texts
        results/urdb_place_rates.csv         place-named standard schedules by utility, inside and outside rates
        results/urdb_distance_terms.csv      distance words and comment fields: records matched and what they are
"""
import re, warnings
import numpy as np, pandas as pd
from scipy import stats
from common import *
import inference

warnings.filterwarnings('ignore', message='This pattern is interpreted as a regular expression')

t = pd.read_parquet(os.path.join(PROC, 'tracts.parquet'))
t = t[t.res_price.notna() & (t.hh > 0)].copy()
t['state'] = t.state_fips; t['st'] = t.state_fips.map(STATE_FIPS)
t['lp'] = np.log(t.res_price)
t['ld'] = np.log(t.pop_density_km2.clip(lower=0.1)); t['li'] = np.log(t.med_hh_income)
BB = pd.read_parquet(os.path.join(PROC, 'tract_block_bands.parquet')).set_index('geoid')
cen = band(t.d25).astype(str)
for k in BAND_LABEL: t['b_' + k] = t.geoid.map(BB[f'd25_{k}']).fillna((cen == k).astype(float))
NEAR = BAND_LABEL[:-1]; CTRL = ['ld', 'li']; N0 = 'b_0-2 km'; FAR = 'b_' + BAND_LABEL[-1]
XS = ['b_' + k for k in NEAR] + CTRL
FE = {'state': 'state', 'county': 'county_fips'}
rows = []


def est(d, check, sample, fe, x=N0, X=XS, boot=True):
    r = fe_ols(d, 'lp', X, fe=[FE[fe]], w='hh', cluster='state', arrays=True)
    b, se = 100 * r.loc[x, 'coef'], 100 * r.loc[x, 'se']
    row = {'check': check, 'sample': sample, 'fixed_effects': fe, 'term': x.replace('b_', ''), 'coef_0_2': b, 'se_0_2': se, 'p_0_2': r.loc[x, 'p'],
           'n': r.attrs['n'], 'clusters': r.attrs['clusters'], 'hh_0_2': (d.hh * d[N0]).sum()}
    if boot:
        lo, hi, _ = inference.wild(r, x); lo90, hi90, _ = inference.wild(r, x, level=0.90)
        row.update({'wild_low_95': 100 * lo, 'wild_high_95': 100 * hi, 'wild_low_90': 100 * lo90, 'wild_high_90': 100 * hi90,
                    'p_wild_null': inference.wild_null(r, x), 'equivalence_margin_clustered': 100 * inference.equivalence(r, x),
                    'equivalence_margin_wild': 100 * max(abs(lo90), abs(hi90))})
    rows.append(row)
    return r


# ---- 1. margins and p values with and without New York ----
for fe in FE:
    est(t, 'with and without New York', 'all tracts', fe)
    est(t[t.st != 'NY'], 'with and without New York', 'all tracts, New York left out', fe)
pp = t[t.kind == 'public']
est(pp, 'with and without New York', 'public power', 'county')
est(pp[pp.st != 'NY'], 'with and without New York', 'public power, New York left out', 'county')

# ---- 2. short-form utilities left out ----
full = t[t.short_form != 1]
for fe in FE:
    est(full, 'short-form utilities left out', 'all tracts', fe)
    est(full[full.kind == 'public'], 'short-form utilities left out', 'public power', fe)
print('households of short-form utilities:', round(100 * wmean(t.short_form == 1, t.hh), 2), '% of all,',
      round(100 * wmean(pp.short_form == 1, pp.hh), 2), '% of public power,', round(100 * wmean(pp.short_form == 1, pp.hh * pp[N0]), 2), '% of public power within 2 km')

# ---- 3. public power: counties with both ends against the others ----
cc = pp.dropna(subset=['lp', 'state', 'county_fips'] + XS)
cc = cc[np.isfinite(cc[['lp'] + XS]).all(axis=1)].copy()
g = cc.groupby('county_fips'); both = (g[N0].max() > 0) & (g[FAR].max() > 0)
cc['both'] = cc.county_fips.map(both).astype(float)
cc['near_x_both'] = cc[N0] * cc.both
INT = []
for c in XS: cc[c + '_x_both'] = cc[c] * cc.both; INT.append(c + '_x_both')
INT[0] = 'near_x_both'; cc = cc.drop(columns=[N0 + '_x_both'])
D = []
for lab, X in [('share within 2 km x both ends', XS + ['near_x_both']), ('every regressor x both ends', XS + INT)]:
    r = fe_ols(cc, 'lp', X, fe=['county_fips'], w='hh', cluster='state', arrays=True)
    lo, hi, _ = inference.wild(r, 'near_x_both')
    D.append({'model': lab, 'other_counties_0_2': 100 * r.loc[N0, 'coef'], 'other_counties_se': 100 * r.loc[N0, 'se'],
              'difference_both_ends': 100 * r.loc['near_x_both', 'coef'], 'difference_se': 100 * r.loc['near_x_both', 'se'],
              'difference_p': r.loc['near_x_both', 'p'], 'difference_p_wild_null': inference.wild_null(r, 'near_x_both'),
              'difference_wild_low_95': 100 * lo, 'difference_wild_high_95': 100 * hi, 'n': r.attrs['n'], 'clusters': r.attrs['clusters'],
              'counties_both_ends': int(cc.loc[r.attrs['rows']].query('both == 1').county_fips.nunique()),
              'counties_other': int(cc.loc[r.attrs['rows']].query('both == 0').county_fips.nunique())})
D = pd.DataFrame(D); D.to_csv(os.path.join(OUT, 'public_power_interaction.csv'), index=False)
R = pd.DataFrame(rows); R.to_csv(os.path.join(OUT, 'price_checks.csv'), index=False)
print(R.round(3).to_string(index=False)); print(D.round(3).to_string(index=False))

# ---- 4. dates of the rate records ----
u = pd.read_csv(os.path.join(RAW, 'urdb', 'usurdb.csv.gz'), low_memory=False)
r = u[(u.sector == 'Residential') & u.eiaid.notna()].copy(); r['eiaid'] = r.eiaid.astype(int)
for c in ['startdate', 'enddate']: r[c] = pd.to_datetime(r[c], errors='coerce').dt.normalize()       # calendar days, as in 07e
succ = r[r.supersedes.notna()].groupby('supersedes').startdate.min()
r['superseded'] = r.label.map(succ)
r['end_eff'] = r[['enddate']].assign(s=r.superseded - pd.Timedelta(days=1)).min(axis=1)
a0, a1 = pd.Timestamp(f'{YEAR}-01-01'), pd.Timestamp(f'{YEAR}-12-31')
days = ((r.end_eff.fillna(a1).clip(upper=a1) - r.startdate.clip(lower=a0)).dt.days + 1).clip(lower=0)       # days in force in the year, as in 07e
r22 = r[days > 0].copy()
GROUPS = [('before 2016', -np.inf, 2015), ('2016-2018', 2016, 2018), ('2019-2022', 2019, 2022)]
days_rec = ((r.enddate.fillna(a1).clip(upper=a1) - r.startdate.clip(lower=a0)).dt.days + 1).clip(lower=0)
Dt = [{'what': 'records in force some day of 2022', 'value': len(r22)},
      {'what': 'records in force some day of 2022 by the recorded end date alone', 'value': int((days_rec > 0).sum())},
      {'what': 'of those, no end date recorded and not superseded', 'value': int(r22.end_eff.isna().sum())},
      {'what': 'of those, end date recorded', 'value': int(r22.enddate.notna().sum())},
      {'what': 'of those, superseded by a later record and no end date recorded', 'value': int((r22.enddate.isna() & r22.superseded.notna()).sum())},
      {'what': 'median start year, records in force in 2022', 'value': float(r22.startdate.dt.year.median())}]
for lab, lo, hi in GROUPS:
    Dt.append({'what': 'share of records in force in 2022 that started ' + lab, 'value': float(r22.startdate.dt.year.between(lo, hi).mean())})
# standard schedule of the main utility of each tract (07e_rate_schedules.py), by households
B = pd.read_csv(os.path.join(OUT, 'urdb_standard_bill_2022.csv'))
B = B[B.main == True].drop_duplicates(['utility_id_eia', 'state'])  # noqa: E712
m = t[['geoid', 'utility_id_eia', 'st', 'hh', N0, 'kind']].merge(B[['utility_id_eia', 'state', 'start_year']], left_on=['utility_id_eia', 'st'],
                                                                 right_on=['utility_id_eia', 'state'], how='left')
for wl, w in [('all households', t.hh.to_numpy()), ('households within 2 km', (t.hh * t[N0]).to_numpy())]:
    has = m.start_year.notna().to_numpy()
    Dt.append({'what': f'share of {wl} whose utility has a standard schedule in the main sample', 'value': w[has].sum() / w.sum()})
    for lab, lo, hi in GROUPS:
        Dt.append({'what': f'share of {wl} whose standard schedule started {lab}', 'value': w[m.start_year.between(lo, hi).to_numpy()].sum() / w.sum()})
    Dt.append({'what': f'median start year of the standard schedule, {wl}', 'value': wmedian(m.start_year[has], w[has])})
pd.DataFrame(Dt).to_csv(os.path.join(OUT, 'urdb_dates.csv'), index=False)

# ---- 5. host terms over every year ----
rule = pd.read_csv(os.path.join(OUT, 'urdb_search_rule.csv')); rule = rule[rule.part.str.startswith('term: ')]
TERMS = dict(zip(rule.part.str[6:], rule.rule))
HOST = ['host', 'generating station', 'nuclear', 'solar farm', 'community benefit', 'good neighbor', 'proximity']     # terms other than plant, wind, credit, discount


def hits(s, pat, case=False):
    return s.fillna('').str.contains(pat, regex=True, flags=0 if case else re.I)


text = r.name.fillna('') + ' ' + r.description.fillna(''); text22 = r22.name.fillna('') + ' ' + r22.description.fillna('')
Tm = []
for k in TERMS:
    Tm.append({'text': 'residential records of every year', 'term': k, 'records': int(hits(text, TERMS[k], k == 'PILOT').sum()), 'of': len(r)})
Tm.append({'text': 'residential records of every year', 'term': 'any of: ' + ', '.join(HOST),
           'records': int(pd.concat([hits(text, TERMS[k]) for k in HOST], axis=1).any(axis=1).sum()), 'of': len(r)})
# PILOT is matched as written; "payment in lieu" with case ignored
Tm.append({'text': 'records in force in 2022', 'term': 'PILOT as written, or payment in lieu with case ignored',
           'records': int((hits(text22, r'\bPILOT\b', True) | hits(text22, r'payments? in lieu')).sum()), 'of': len(r22)})
Tm.append({'text': 'records in force in 2022', 'term': 'PILOT (rule of 07e_rate_schedules.py)', 'records': int(hits(text22, TERMS['PILOT'], True).sum()), 'of': len(r22)})

# ---- 6. the terms on the text of the host-benefit programmes ----
Pg = pd.read_csv(os.path.join(PROC, 'host_benefit_programs.csv'))
ptxt = Pg[['program', 'recipients', 'amount', 'legal_basis']].fillna('').agg(' '.join, axis=1)
for k in TERMS:
    Tm.append({'text': 'host-benefit programmes (name, recipients, amount, legal basis)', 'term': k, 'records': int(hits(ptxt, TERMS[k], k == 'PILOT').sum()), 'of': len(Pg)})
anyh = pd.concat([hits(ptxt, TERMS[k], k == 'PILOT') for k in TERMS], axis=1).any(axis=1)
Tm.append({'text': 'host-benefit programmes (name, recipients, amount, legal basis)', 'term': 'any term', 'records': int(anyh.sum()), 'of': len(Pg)})
for cat in sorted(Pg.category.dropna().unique()):
    Tm.append({'text': f'host-benefit programmes of category {cat}', 'term': 'any term', 'records': int(anyh[Pg.category == cat].sum()), 'of': int((Pg.category == cat).sum())})
pd.DataFrame(Tm).to_csv(os.path.join(OUT, 'urdb_term_checks.csv'), index=False)

# ---- 7. place-named standard schedules ----
Z = pd.read_csv(os.path.join(OUT, 'urdb_zone_schedules.csv'))
INSIDE = r'inside|within (the )?(city|corporate|town|village)|\bin[- ]city\b|\burban\b|\bcity\b(?!.*outside)'
OUTSIDE = r'outside|beyond (the )?(city|corporate|town|village)|\brural\b|out[- ]of[- ]city|suburban'
Z['outside'] = hits(Z.name, OUTSIDE); Z['inside'] = hits(Z.name, INSIDE) & ~Z.outside
PL = pd.read_csv(os.path.join(PROC, 'plants.csv'))
op = PL[PL.cap_mw >= 25].groupby('utility_id_eia').agg(plants_25mw=('plant_id', 'nunique'), mw=('cap_mw', 'sum'))      # operator of plants of 25 MW or more
kind = pd.read_csv(os.path.join(PROC, 'utility_year.csv'), usecols=['utility_id_eia', 'state', 'year', 'kind', 'res_customers']).query('year == @YEAR')
Zr = []
for (eid, st), d in Z.groupby(['eiaid', 'state']):
    i, o = d.price_900[d.inside], d.price_900[d.outside]
    k = kind[(kind.utility_id_eia == eid) & (kind.state == st)]
    Zr.append({'utility_id_eia': eid, 'utility': d.utility.iat[0], 'state': st, 'kind': k.kind.iat[0] if len(k) else None,
               'res_customers': k.res_customers.iat[0] if len(k) else np.nan, 'standard_schedules': len(d), 'naming_a_place': int(d.geo_in_name.sum()),
               'inside_schedules': len(i), 'outside_schedules': len(o), 'price_inside': i.median() if len(i) else np.nan, 'price_outside': o.median() if len(o) else np.nan,
               'plants_25mw_operated': int(op.plants_25mw.get(eid, 0)), 'mw_operated': float(op.mw.get(eid, 0.0)),
               'mapped_in_07f': eid in (13573, 56697, 14328, 16609, 11208, 18429)})
Zr = pd.DataFrame(Zr); Zr['outside_over_inside_pct'] = 100 * (Zr.price_outside / Zr.price_inside - 1)
Zr.to_csv(os.path.join(OUT, 'urdb_place_rates.csv'), index=False)
io = Zr[Zr.price_inside.notna() & Zr.price_outside.notna()]

# ---- 8. words for a distance, and every term on the comment fields ----
DIST = {'mile': r'\bmiles?\b', 'radius': r'\bradius\b', 'feet': r'\b(feet|foot|ft)\b', 'adjacent': r'adjacent|adjoining|abutting', 'vicinity': r'vicinity',
        'dam': r'\bdams?\b', 'power station': r'power (station|house|plant)|powerhouse', 'kilometre': r'\b(km|kilomet(er|re)s?)\b',
        'reservoir': r'reservoir|hydro(electric)? project'}
COMM = ['basicinformationcomments', 'energycomments', 'demandcomments']          # free text on the riders and adjustments of a record
ctxt = r22[COMM].fillna('').agg(' '.join, axis=1)
ALLT = {**TERMS, **DIST}
d_nd = pd.concat([hits(text22, DIST[k]).rename(k) for k in DIST], axis=1)                         # distance words, name and description
t_cm = pd.concat([hits(ctxt, ALLT[k], k == 'PILOT').rename(k) for k in ALLT], axis=1)             # every term, comment fields
old = pd.concat([hits(text22, TERMS[k], k == 'PILOT') for k in TERMS], axis=1).any(axis=1)        # the records found by 07e_rate_schedules.py
found = d_nd.any(axis=1) | t_cm.any(axis=1)
Ds = [{'field': 'comment fields', 'term': 'records with any text in a comment field', 'records': int((ctxt.str.strip() != '').sum())}]
Ds += [{'field': 'name and description', 'term': k, 'records': int(d_nd[k].sum())} for k in DIST]
Ds += [{'field': 'comment fields', 'term': k, 'records': int(t_cm[k].sum())} for k in ALLT]
Ds += [{'field': 'name and description', 'term': 'any word for a distance', 'records': int(d_nd.any(axis=1).sum())},
       {'field': 'comment fields', 'term': 'any term', 'records': int(t_cm.any(axis=1).sum())},
       {'field': 'either', 'term': 'any', 'records': int(found.sum())},
       {'field': 'either', 'term': 'any, not among the records found by the terms of 07e_rate_schedules.py', 'records': int((found & ~old).sum())}]
rev8 = pd.read_csv(os.path.join(PROC, 'urdb_distance_term_review.csv')).drop_duplicates('uri').set_index('uri').cat
cat8 = ('https://apps.openei.org/USURDB/rate/view/' + r22.label[found]).map(rev8)
Ds += [{'field': 'either', 'term': 'any, not in the hand review', 'records': int(cat8.isna().sum())}]
Ds += [{'field': 'either', 'term': 'reviewed as: ' + c, 'records': int(n)} for c, n in cat8.value_counts().items()]
pd.DataFrame(Ds).assign(of=len(r22)).to_csv(os.path.join(OUT, 'urdb_distance_terms.csv'), index=False)

print(pd.DataFrame(Dt).round(4).to_string(index=False)); print(pd.DataFrame(Tm).to_string(index=False))
print(pd.DataFrame(Ds).to_string(index=False))
print('utilities with place-named standard schedules:', Zr.utility_id_eia.nunique(), '| utility x state pairs:', len(Zr), '| schedules:', len(Z), '| with an inside and an outside rate:', len(io),
      '| of those operating a plant of 25 MW or more:', int((io.plants_25mw_operated > 0).sum()))
print(io[io.plants_25mw_operated > 0].round(2).to_string(index=False))
