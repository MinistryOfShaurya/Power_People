#!/usr/bin/env python3
"""
Compare residential rate schedules from the OpenEI Utility Rate Database (URDB) with distance to plants.

The script calculates the standard residential bill at 900 and 600 kWh per month in 2022 for the main utility of each
tract. Electricity use is spread evenly over the hours of each month. Fixed and minimum charges are included, and demand
charges and taxes are left out. The distance model of 07_gradients.py (Eq. 1) is then run with this tariff price in place
of the EIA-861 price.

Output:
    results/urdb_counts.csv              number of schedules in force in 2022
    results/urdb_host_terms.csv          number of schedules that name a place, plant, host or credit, and what the named items are (read by hand)
    results/urdb_search_rule.csv         rule of that search: records, fields, dates and the pattern for each term
    results/urdb_standard_bill_2022.csv  standard schedule and bill of each utility in each state
    results/urdb_coverage.csv            share of households with a standard schedule (all, within 2 km, within 5 km)
    results/urdb_vs_eia861.csv           tariff price at 900 kWh compared with the EIA-861 average price, by sample
    results/urdb_gradients.csv           tariff price and EIA-861 price by distance band, by sample
    results/urdb_composition.csv         why the more recent schedules give a smaller county estimate: the counties and owner types that identify it
    results/urdb_loso.csv                tariff sample within states, with each state left out
    results/urdb_zone_schedules.csv      standard schedules of utilities with two or more schedules in force that name a place (read by 07f)
"""
import re, json, calendar, warnings
import numpy as np, pandas as pd
from common import *

warnings.filterwarnings('ignore', message='This pattern is interpreted as a regular expression')
URI = 'https://apps.openei.org/USURDB/rate/view/'

# 1. Residential records and the dates when they are in force.
u = pd.read_csv(os.path.join(RAW, 'urdb', 'usurdb.csv.gz'), low_memory=False)
r = u[(u.sector == 'Residential') & u.eiaid.notna()].copy(); r['eiaid'] = r.eiaid.astype(int)
# Keep only the date and drop the time of day.
for c in ['startdate', 'enddate']: r[c] = pd.to_datetime(r[c], errors='coerce').dt.normalize()
# A record ends no later than the day before the start of the record that replaces it.
succ = r[r.supersedes.notna()].groupby('supersedes').startdate.min()
r['end_eff'] = r[['enddate']].assign(s=r.label.map(succ) - pd.Timedelta(days=1)).min(axis=1)


def days_in(d, y):
    """Return the number of days of year y on which each record is in force."""
    a, b = pd.Timestamp(f'{y}-01-01'), pd.Timestamp(f'{y}-12-31')
    s = d.startdate.clip(lower=a); e = d.end_eff.fillna(b).clip(upper=b)
    return ((e - s).dt.days + 1).clip(lower=0)


r['days_2022'] = days_in(r, 2022)
a0, a1 = pd.Timestamp('2022-01-01'), pd.Timestamp('2022-12-31')
r['dist_2022'] = np.where(r.days_2022 > 0, 0, np.where(r.startdate > a1, (r.startdate - a1).dt.days, (a0 - r.end_eff).dt.days)).astype(float)
# dist_2022 is the number of days between the record and 2022. It is 0 if the record is in force on any day of
# 2022.
r.loc[r.startdate.isna(), 'dist_2022'] = np.nan
r['start_year'] = r.startdate.dt.year
r['nname'] = r.name.fillna('').str.lower().str.replace(r'[^a-z0-9]+', ' ', regex=True).str.strip()
r22 = r[r.dist_2022 == 0].copy()

# 2. Schedules that name a place, a plant, a host or a credit.
GEO = (r"\bzones?\b|territor|\bregions?\b|\barea\b|rate area|district|division|baseline|\bcity\b|\btowns?\b|count(y|ies)\b|township|village|borough|"
       r"(inside|outside|within|beyond)\s+(the\s+)?(city|corporate|town|village)?\s*limits|\binside\b|\boutside\b|\burban\b|\brural\b|island")
TERMS = {'host': r'\bhost', 'plant': r'\bplants?\b', 'generating station': r'generating station', 'nuclear': r'nuclear', 'wind': r'\bwind\b',
         'solar farm': r'solar farm', 'community benefit': r'community benefit', 'credit': r'\bcredits?\b', 'discount': r'discount',
         'PILOT': r'\bPILOT\b|payments? in lieu', 'good neighbor': r'good[- ]neighbou?r', 'proximity': r'proximity|near(by)? the (plant|station|facility)'}


def hits(s, pat, case=False):
    """Return True where the text contains the pattern. Upper and lower case are treated as the same unless `case` is True."""
    return s.fillna('').str.contains(pat, regex=True, flags=0 if case else re.I)


r22['geo_in_name'] = hits(r22.name, GEO); r22['geo_in_desc'] = hits(r22.description, GEO)
for k, p in TERMS.items(): r22['h_' + k] = hits(r22.name, p, k == 'PILOT') | hits(r22.description, p, k == 'PILOT')
r22['host_any'] = r22[['h_' + k for k in TERMS]].any(axis=1)
# Every record with one of the terms was read by hand and given one category
# (data_processed/urdb_host_term_review.csv).
rev = pd.read_csv(os.path.join(PROC, 'urdb_host_term_review.csv'))
named = r22[r22.host_any]
cats = (URI + named.label).map(rev.drop_duplicates('uri').set_index('uri').cat)
H = [{'what': 'records in force in 2022', 'schedules': len(r22)},
     {'what': 'place in the name', 'schedules': int(r22.geo_in_name.sum())},
     {'what': 'place in the description only', 'schedules': int((~r22.geo_in_name & r22.geo_in_desc).sum())}]
H += [{'what': 'term: ' + k, 'schedules': int(r22['h_' + k].sum())} for k in TERMS]
H += [{'what': 'any term', 'schedules': int(r22.host_any.sum())}, {'what': 'any term, not in the hand review', 'schedules': int(cats.isna().sum())}]
H += [{'what': 'reviewed as: ' + c, 'schedules': int(n)} for c, n in cats.value_counts().items()]
pd.DataFrame(H).to_csv(os.path.join(OUT, 'urdb_host_terms.csv'), index=False)
rule = [{'part': 'source', 'rule': 'OpenEI Utility Rate Database, data_raw/urdb/usurdb.csv.gz'},
        {'part': 'records', 'rule': 'sector Residential, with an EIA utility number'},
        {'part': 'dates', 'rule': 'in force some day of 2022: start date on or before 31 Dec 2022, end date (or the day before the start of the record that supersedes it) on or after 1 Jan 2022'},
        {'part': 'fields', 'rule': 'name and description of the record'},
        {'part': 'case', 'rule': 'case ignored, except PILOT'},
        {'part': 'not searched', 'rule': 'riders and tariff sheets outside the record text, municipal ordinances, Texas retail products, payments made outside a tariff'}]
rule += [{'part': 'term: ' + k, 'rule': p} for k, p in TERMS.items()] + [{'part': 'place in name or description', 'rule': GEO}]
pd.DataFrame(rule).to_csv(os.path.join(OUT, 'urdb_search_rule.csv'), index=False)

# 3. Bill of every record at 900 and 600 kWh per month.
PER = sorted({int(m.group(1)) for c in r.columns for m in [re.match(r'energyratestructure/period(\d+)/', c)] if m})
TIER = sorted({int(m.group(1)) for c in r.columns for m in [re.match(r'energyratestructure/period\d+/tier(\d+)', c)] if m})
# Days, weekdays and weekend days in each month of 2022.
DAYS = np.array([calendar.monthrange(2022, m)[1] for m in range(1, 13)])
WD = np.array([sum(1 for d in range(1, DAYS[m - 1] + 1) if calendar.weekday(2022, m, d) < 5) for m in range(1, 13)]); WE = DAYS - WD
DAY_MONTH = 365 / 12                                  # average days per month, used to convert daily charges to monthly charges


def structure(row):
    """Read the energy rates of a record. Return a dictionary that gives the tiers of each period as (upper limit, rate plus adjustment, unit)."""
    out = {}
    for p in PER:
        tiers = []
        for k in TIER:
            g = lambda f: row.get(f'energyratestructure/period{p}/tier{k}{f}', np.nan)
            rate, adj = g('rate'), g('adj')
            if pd.isna(rate) and pd.isna(adj): break
            tiers.append((g('max'), (0 if pd.isna(rate) else rate) + (0 if pd.isna(adj) else adj), g('unit')))
        if tiers: out[p] = tiers
    return out


def sched(s):
    """Read an hourly schedule as a table of 12 months by 24 hours. Return None if it cannot be read."""
    try:
        a = np.array(json.loads(s), int); return a if a.shape == (12, 24) else None
    except Exception:
        return None


def energy_cost(tiers, q, days):
    """Return the cost of q kWh in a month under the tiers of one period.
    The upper limits of the tiers are cumulative. Limits in 'kWh daily' are multiplied by the number of days."""
    cost, lo = 0.0, 0.0
    for i, (mx, rate, unit) in enumerate(tiers):
        unit = unit if isinstance(unit, str) else 'kWh'
        if unit not in ('kWh', 'kWh daily'): return np.nan
        hi = np.inf if (pd.isna(mx) or i == len(tiers) - 1) else mx * (days if unit == 'kWh daily' else 1)
        take = max(0.0, min(q, hi) - lo); cost += take * rate; lo = max(lo, hi)
        if q <= lo: break
    return cost


def bill(row, q):
    """Return the mean monthly bill (USD) at q kWh in every month of 2022, with use spread evenly over the hours of the month.
    The second value gives the reason if the bill cannot be calculated."""
    st = structure(row); wd, we = sched(row.energyweekdayschedule), sched(row.energyweekendschedule)
    if not st: return np.nan, 'no energy rates'
    if wd is None: wd = np.zeros((12, 24), int) if len(st) == 1 else None
    if wd is None: return np.nan, 'no weekday schedule'
    if we is None: we = wd
    fx = row.fixedchargefirstmeter if pd.notna(row.fixedchargefirstmeter) else 0.0
    fx = fx * DAY_MONTH if row.fixedchargeunits == '$/day' else fx
    mn = row.mincharge if pd.notna(row.mincharge) else 0.0
    mn = {'$/day': mn * DAY_MONTH, '$/year': mn / 12}.get(row.minchargeunits, mn)
    bills = []
    for m in range(12):
        hrs = {p: WD[m] * (wd[m] == p).sum() + WE[m] * (we[m] == p).sum() for p in set(wd[m]) | set(we[m])}
        tot = sum(hrs.values()); e = 0.0
        for p, h in hrs.items():
            if p not in st: return np.nan, 'schedule names a missing period'
            c = energy_cost(st[p], q, DAYS[m])
            if np.isnan(c): return np.nan, 'tiers in kWh per kW'
            e += h / tot * c
        bills.append(max(fx + e, mn))
    return float(np.mean(bills)), ''


def tou(row):
    """Return True if the rate changes with the hour of the day (time of use)."""
    f = lambda a: a is not None and any(len(set(a[m])) > 1 for m in range(12))
    return f(sched(row.energyweekdayschedule)) or f(sched(row.energyweekendschedule))


# Words that mark schedules a household has to choose or qualify for (time of use, electric vehicles, net
# metering, low income, heating, closed and others).
OPTIONAL = (r"time[- ]of[- ](use|day)|\btou\b|\btod\b|\bev\b|electric vehicle|plug[- ]in|net[- ]meter|\bnem\b|demand|optional|experimental|pilot|"
            r"low[- ]income|\bcare\b|\bfera\b|assistance|senior|medical|life[- ]support|employee|retired|controlled|off[- ]peak|on[- ]peak|peak time|critical peak|"
            r"water heat|heat pump|space heat|electric heat|heating|all[- ]electric|dual[- ]fuel|interruptible|load (management|control)|renewable|green|"
            r"solar|wind|unmetered|light|farm|irrigation|three[- ]phase|3[- ]phase|prepa|net billing|standby|seasonal|security|outdoor|church|school|"
            r"non[- ]?residential|commercial|vacation|cabin|second home|storage|battery|smart|flex|budget|levelized|thermal|subscription|"
            r"backup|partial requirement|cogeneration|qualifying facility|\bqf\b|distributed generation|\bdg\b|multi[- ]?family|apartment|"
            r"mobile home|collectively metered|master[- ]meter|wholesale|primary voltage|time[- ]varying|variable peak|rebate|curtail|electrification|"
            r"\bevs?\b|charging|direct load|nonfirm|non[- ]firm|frozen|closed|grandfather|limited|temporary|construction|"
            r"purchase of|buy[- ]?back|alternative energy|\bpae\b|small power|parallel generation|net generation|excess energy|"
            r"life[- ]?line|discount|disab|handicap|veteran|military|assist")
NAME2AB = {v: k for k, v in {
    'AL': 'Alabama', 'AK': 'Alaska', 'AZ': 'Arizona', 'AR': 'Arkansas', 'CA': 'California', 'CO': 'Colorado', 'CT': 'Connecticut', 'DE': 'Delaware',
    'DC': 'District of Columbia', 'FL': 'Florida', 'GA': 'Georgia', 'HI': 'Hawaii', 'ID': 'Idaho', 'IL': 'Illinois', 'IN': 'Indiana', 'IA': 'Iowa',
    'KS': 'Kansas', 'KY': 'Kentucky', 'LA': 'Louisiana', 'ME': 'Maine', 'MD': 'Maryland', 'MA': 'Massachusetts', 'MI': 'Michigan', 'MN': 'Minnesota',
    'MS': 'Mississippi', 'MO': 'Missouri', 'MT': 'Montana', 'NE': 'Nebraska', 'NV': 'Nevada', 'NH': 'New Hampshire', 'NJ': 'New Jersey',
    'NM': 'New Mexico', 'NY': 'New York', 'NC': 'North Carolina', 'ND': 'North Dakota', 'OH': 'Ohio', 'OK': 'Oklahoma', 'OR': 'Oregon',
    'PA': 'Pennsylvania', 'RI': 'Rhode Island', 'SC': 'South Carolina', 'SD': 'South Dakota', 'TN': 'Tennessee', 'TX': 'Texas', 'UT': 'Utah',
    'VT': 'Vermont', 'VA': 'Virginia', 'WA': 'Washington', 'WV': 'West Virginia', 'WI': 'Wisconsin', 'WY': 'Wyoming'}.items()}
ST_RE = re.compile(r'\b(' + '|'.join(sorted(NAME2AB, key=len, reverse=True)) + r')\b')


def state_of(util, name):
    """Find the state of a schedule. Look first for '(Utah)' or ' - Minnesota' at the end of the utility or schedule name.
    Otherwise, use the state named in the text if there is exactly one."""
    for s in [util, name]:
        m = re.search(r'\(([A-Za-z .]+)\)\s*$', s) or re.search(r'\s-\s([A-Za-z .]+)$', s)
        if m and m.group(1).strip() in NAME2AB: return NAME2AB[m.group(1).strip()]
    for s in [name, util]:
        f = set(ST_RE.findall(s))
        f = {x for x in f if not (x == 'Washington' and re.search(r'Washington\s+(Electric|Gas|Water|Public|Co\b|County|City)', s))}
        f = {x for x in f if not (x == 'Virginia' and 'West Virginia' in f)}
        if len(f) == 1: return NAME2AB[f.pop()]
    return None


def bin_fit(n, q=900):
    """Return +3 if the name gives a monthly kWh range that includes q, -3 if the range does not include q, and 0 if no range is given."""
    n = n.lower(); f = lambda x: float(x.replace(',', ''))
    m = re.search(r'(\d[\d,]*)\s*-\s*(\d[\d,]*)\s*kwh', n)
    if m: return 3 if f(m.group(1)) <= q <= f(m.group(2)) else -3
    m = re.search(r'(less than|under|below)\s*(\d[\d,]*)\s*kwh', n)
    if m: return 3 if q < f(m.group(2)) else -3
    m = re.search(r'(greater than|more than|over|above)\s*(\d[\d,]*)\s*kwh', n)
    if m: return 3 if q > f(m.group(2)) else -3
    return 0


A = r[r.dist_2022.notna()].copy()
A['sched_state'] = [state_of(a, b) for a, b in zip(A.utility.fillna(''), A.name.fillna(''))]
A['tou'] = A.apply(tou, axis=1)
A['has_demand'] = A['demandratestructure/period0/tier0rate'].notna() | A['flatdemandstructure/period0/tier0rate'].notna()
A['optional_name'] = hits(A.name, OPTIONAL)
A['delivery_only'] = A.servicetype.isin(['Delivery', 'Energy'])
A['geo_in_name'] = hits(A.name, GEO)
for q in (900, 600):
    b = [bill(row, q) for _, row in A.iterrows()]
    A[f'bill_{q}'] = [x[0] for x in b]; A[f'why_not_{q}'] = [x[1] for x in b]
    A[f'price_{q}'] = 100 * A[f'bill_{q}'] / q
# Plausible range in cents per kWh at 900 kWh. Prices outside it come from unit errors, missing adjustments or
# zero rates.
PLAUS = (4, 80)
A['computable'] = A.bill_900.notna() & A.price_900.between(*PLAUS)
A['score'] = (2 * hits(A.name, r'residen|domestic') + hits(A.name, r'service|standard|general|regular|basic|single[- ]phase')
              + A.servicetype.isin(['Bundled', 'Delivery with Standard Offer'])).astype(int) + A.name.fillna('').map(bin_fit)
A['name_len'] = A.name.fillna('').str.len()
A['standard'] = A.computable & ~A.delivery_only & ((A.is_default == True) | (~A.optional_name & ~A.tou & ~A.has_demand))  # noqa: E712

# Keep one record for each schedule in force in 2022 (same utility, name and service type): the one in force
# on the most days of 2022.
S = A[A.dist_2022 == 0].sort_values(['eiaid', 'nname', 'servicetype', 'days_2022', 'startdate'], ascending=[True, True, True, False, False])
S = S.drop_duplicates(['eiaid', 'utility', 'nname', 'servicetype']).copy()
pd.DataFrame([
    {'what': 'residential records with an EIA utility ID', 'n': len(r)},
    {'what': 'records in force some day of 2022', 'n': len(r22)},
    {'what': 'schedules in force in 2022 (one record per utility, name and service type)', 'n': len(S)},
    {'what': 'schedules in force in 2022 with a computable bill', 'n': int(S.bill_900.notna().sum())},
    {'what': 'schedules in force in 2022 with a bill of 4-80 cents/kWh at 900 kWh', 'n': int(S.computable.sum())},
    {'what': 'utilities with a schedule in force in 2022', 'n': S.eiaid.nunique()},
]).to_csv(os.path.join(OUT, 'urdb_counts.csv'), index=False)

# 4. The standard schedule of each utility in each state.
# The schedule is chosen in this order:
# 1. Keep schedules with a plausible bill that are not delivery-only. Delivery-only schedules are used if
# there are no others.
# 2. Take the schedules marked is_default, if there are any.
# 3. Otherwise, take the schedules that are not optional by name and have no time-of-use periods and no demand
# charge.
# 4. Among these, take the highest score (residential, standard, bundled, kWh range), then the most days in
# force in 2022.
# The main sample contains the utilities for which step 2 or step 3 finds a schedule. For the others, the
# extended sample uses the nearest standard version within two years of 2022.


def pick(g):
    """Choose the standard schedule from the schedules of one utility. Return the schedule and the rule that selected it."""
    c = g[g.computable]
    if c.empty: return None, 'no plausible schedule'
    d = c[~c.delivery_only]; flag = ''
    if d.empty: d, flag = c, '; delivery only'
    dflt = d[d.is_default == True]  # noqa: E712
    std = d[~d.optional_name & ~d.tou & ~d.has_demand]
    if len(dflt): pool, how = dflt, 'is_default'
    elif len(std): pool, how = std, 'generic name'
    else:
        pool, how = d[~d.has_demand], 'only optional/TOU schedules'
        if pool.empty: pool, how = d, 'only schedules with demand charges'
    return pool.sort_values(['score', 'days_2022', 'startdate', 'name_len'], ascending=[False, False, False, True]).iloc[0], how + flag


def restrict(g, st, multi):
    """If the utility works in several states, keep only the schedules of state st."""
    if not multi: return g, 'utility in one state'
    gs = g[g.sched_state == st]
    if len(gs): return gs, 'state named'
    return g[g.sched_state.isna()], 'state not named'


t = pd.read_parquet(os.path.join(PROC, 'tracts.parquet'))
t = t[t.res_price.notna() & (t.hh > 0)].copy(); t['state'] = t.state_fips.map(STATE_FIPS)
pairs = t.dropna(subset=['utility_id_eia']).groupby(['utility_id_eia', 'state']).hh.sum().reset_index()
pairs['utility_id_eia'] = pairs.utility_id_eia.astype(int)
nstates = pairs.groupby('utility_id_eia').state.nunique()
rows, std_sets = [], {}
for (eid, st), _ in pairs.groupby(['utility_id_eia', 'state']):
    ga = A[A.eiaid == eid]
    if ga.empty: continue
    multi = nstates.get(eid, 1) > 1 or ga.sched_state.dropna().nunique() > 1
    g, st_flag = restrict(S[S.eiaid == eid], st, multi)
    row = {'utility_id_eia': eid, 'state': st, 'state_match': st_flag, 'schedules_2022': len(g)}
    best, how = pick(g) if len(g) else (None, 'no schedule in force in 2022')
    row['rule'] = how
    if best is not None:
        std_sets[(eid, st)] = g[g.computable & ~g.delivery_only & ~g.optional_name & ~g.tou & ~g.has_demand]
        row.update({'utility': best.utility, 'schedule': best['name'], 'servicetype': best.servicetype, 'is_default': best.is_default, 'tou': best.tou,
                    'start': best.startdate.date() if pd.notna(best.startdate) else None, 'start_year': best.start_year,
                    'bill_900': best.bill_900, 'price_900': best.price_900, 'bill_600': best.bill_600, 'price_600': best.price_600, 'uri': URI + best.label})
    row['main'] = best is not None and how in ('is_default', 'generic name')
    if not row['main']:
        gn, _ = restrict(ga, st, multi)
        gn = gn[gn.standard & (gn.dist_2022 <= 730)].sort_values(['dist_2022', 'score', 'startdate'], ascending=[True, False, False])
        if len(gn):
            n = gn.iloc[0]
            row.update({'near_schedule': n['name'], 'near_start': n.startdate.date(), 'near_days_from_2022': n.dist_2022,
                        'near_price_900': n.price_900, 'near_price_600': n.price_600, 'near_uri': URI + n.label})
    rows.append(row)
B = pd.DataFrame(rows)
B['price_900_main'] = B.price_900.where(B.main); B['price_600_main'] = B.price_600.where(B.main)
B['price_900_ext'] = B.price_900_main.fillna(B.near_price_900)
B.to_csv(os.path.join(OUT, 'urdb_standard_bill_2022.csv'), index=False)

# 5. Tracts: share of households covered.
BB = pd.read_parquet(os.path.join(PROC, 'tract_block_bands.parquet')).set_index('geoid')
cen = band(t.d25).astype(str)
for k in BAND_LABEL: t['s_' + k] = t.geoid.map(BB[f'd25_{k}']).fillna((cen == k).astype(float))
t['s5'] = t['s_0-2 km'] + t['s_2-5 km']
key = B.set_index(['utility_id_eia', 'state'])
idx = pd.MultiIndex.from_arrays([t.utility_id_eia.fillna(-1).astype(int), t.state])
for c in ['price_900', 'price_600', 'price_900_main', 'price_600_main', 'price_900_ext', 'rule', 'start_year', 'state_match', 'main']:
    t[c] = key[c].reindex(idx).to_numpy()
t['any_urdb'] = idx.isin(pd.MultiIndex.from_frame(B[['utility_id_eia', 'state']]))
t['matched'] = t.price_900_main.notna()
cov = []
for grp, d in [('all', t)] + [(k, t[t.kind == k]) for k in ['iou', 'coop', 'public', 'rep']]:
    for lab, w in [('all households', d.hh), ('households within 2 km', d.hh * d['s_0-2 km']), ('households within 5 km', d.hh * d.s5)]:
        cov.append({'kind': grp, 'households': lab, 'total': w.sum(), 'share_any_urdb_record': w[d.any_urdb].sum() / w.sum(),
                    'share_schedule_in_force_2022': w[d.price_900.notna()].sum() / w.sum(), 'share_main_sample': w[d.matched].sum() / w.sum(),
                    'share_main_or_nearest_version': w[d.price_900_ext.notna()].sum() / w.sum(),
                    'share_main_started_2019_on': w[d.matched & (d.start_year >= 2019)].sum() / w.sum(),
                    'tracts_main': int(d.matched.sum()), 'utilities_main': d.utility_id_eia[d.matched].nunique()})
pd.DataFrame(cov).to_csv(os.path.join(OUT, 'urdb_coverage.csv'), index=False)

# 6. Tariff price compared with the EIA-861 average price.
UY = pd.read_csv(os.path.join(PROC, 'utility_year.csv'))
UY = UY[UY.year == 2022][['utility_id_eia', 'state', 'res_price', 'res_customers', 'res_use', 'kind', 'choice_share']]
E = B.merge(UY, on=['utility_id_eia', 'state'], how='left')
E['ratio_900'] = E.price_900 / E.res_price
E['use_month_kwh'] = 1000 * E.res_use / 12                 # res_use is in MWh per customer per year
Ai = A.set_index('label')
E['price_at_use'] = [100 * bill(Ai.loc[l.replace(URI, '')], q)[0] / q if m and pd.notna(q) and q > 0 else np.nan
                     for l, q, m in zip(E.uri.fillna(''), E.use_month_kwh, E.main)]


def compare(d, tag):
    """Compare the tariff price with the EIA-861 price for one sample of utilities."""
    w = d.res_customers.fillna(0)
    return {'sample': tag, 'pairs': len(d), 'customers_m': w.sum() / 1e6, 'pearson_logs': np.log(d.price_900).corr(np.log(d.res_price)),
            'spearman': d.price_900.corr(d.res_price, method='spearman'), 'median_ratio': d.ratio_900.median(),
            'customer_weighted_median_ratio': wmedian(d.ratio_900, w), 'share_within_10pct': (d.ratio_900.sub(1).abs() <= 0.10).mean(),
            'median_price_at_own_use_ratio': (d.price_at_use / d.res_price).median()}


ok = E.dropna(subset=['res_price', 'price_900']); okm = ok[ok.main]
CMP = [compare(ok, 'any schedule in force in 2022'), compare(okm, 'main sample')]
CMP += [compare(okm[okm.kind == k], 'main sample; ' + k) for k in ['iou', 'coop', 'public']]
CMP += [compare(okm[okm.start_year >= 2019], 'main sample; schedule started 2019 or later'),
        compare(okm[okm.start_year < 2016], 'main sample; schedule started before 2016')]
pd.DataFrame(CMP).to_csv(os.path.join(OUT, 'urdb_vs_eia861.csv'), index=False)

# 7. Price by distance, on the tracts with a standard schedule.
t['price_at_use'] = E.set_index(['utility_id_eia', 'state']).price_at_use.reindex(idx).to_numpy()
t['lp'] = np.log(t.res_price); t['ltar'] = np.log(t.price_900_main); t['ltar6'] = np.log(t.price_600_main)
t['ltarx'] = np.log(t.price_900_ext); t['luse'] = np.log(t.price_at_use); t['gap'] = t.ltar - t.lp
t['ld'] = np.log(t.pop_density_km2.clip(lower=0.1)); t['li'] = np.log(t.med_hh_income)
NEAR = BAND_LABEL[:-1]; XS = ['s_' + k for k in NEAR] + ['ld', 'li']
Y = {'ltar': 'tariff price at 900 kWh', 'lp': 'EIA-861 average price', 'gap': 'tariff minus EIA-861 price', 'ltar6': 'tariff price at 600 kWh',
     'luse': 'tariff price at the utility average use', 'ltarx': 'tariff price at 900 kWh, nearest version where none in force'}
GR = []
TWO_NY = [4226, 13573]                   # EIA utility numbers of Consolidated Edison and Niagara Mohawk


def grad(d, y, fe, sample, cluster='state_fips'):
    """Regress a price on the band shares and the controls, and store the result for each band."""
    d = d.dropna(subset=[y, 'hh', fe] + XS)
    r = fe_ols(d, y, XS, fe=[fe], w='hh', cluster=cluster)
    for k in NEAR:
        GR.append({'sample': sample, 'outcome': Y[y], 'fixed_effects': fe.split('_')[0], 'cluster_by': cluster, 'band': k,
                   'coef': 100 * r.loc['s_' + k, 'coef'], 'se': 100 * r.loc['s_' + k, 'se'], 'p': r.loc['s_' + k, 'p'], 'n': r.attrs['n'],
                   'clusters': r.attrs['clusters'], 'households': d.hh.sum(), 'households_within_2km': (d.hh * d['s_0-2 km']).sum()})


M = t[t.matched].copy()
for fe in ['state_fips', 'county_fips']:
    grad(t, 'lp', fe, 'all tracts (as in 07_gradients.py)')
    for y in ['ltar', 'lp', 'gap', 'ltar6', 'luse']: grad(M, y, fe, 'main sample')
    for y in ['ltarx', 'lp']: grad(t[t.price_900_ext.notna()], y, fe, 'main sample + nearest version')
    for sub, lab in [(M.start_year >= 2019, 'schedule started 2019 or later'), (M.rule == 'is_default', 'is_default schedules'),
                     (M.state != 'NY', 'without New York'), ((M.price_900_main / M.res_price).between(0.75, 1 / 0.75), 'tariff within 0.75-1.33 of EIA price')]:
        for y in ['ltar', 'lp']: grad(M[sub], y, fe, 'main; ' + lab)
    # Estimates of the gap without New York and without its two largest utilities. In the database, the
    # standard schedules of these two utilities are about two fifths below their average price, and the
    # utilities serve many households near plants.
    for sub, lab in [(M.state != 'NY', 'without New York'), (~M.utility_id_eia.isin(TWO_NY), 'without Consolidated Edison and Niagara Mohawk')]:
        for y in (['gap'] if lab == 'without New York' else ['ltar', 'lp', 'gap']): grad(M[sub], y, fe, 'main; ' + lab)
    for k in ['iou', 'coop', 'public']:
        for y in ['ltar', 'lp', 'gap']: grad(M[M.kind == k], y, fe, 'main; ' + k)
for y in ['ltar', 'lp']:
    for fe in ['state_fips', 'county_fips']: grad(M, y, fe, 'main sample', cluster='utility_id_eia')
pd.DataFrame(GR).to_csv(os.path.join(OUT, 'urdb_gradients.csv'), index=False)

# 8. Within counties: all standard schedules compared with the schedules that started in 2019 or later.
# A county estimate comes only from counties with two or more utilities among the tracts used. The same
# counties are compared in both samples and with both prices.
C = M[M.start_year >= 2019]
nu = lambda d: d.groupby('county_fips').utility_id_eia.nunique()
multi_c = set(nu(C)[nu(C) >= 2].index)
CO = []


def comp(d, y, sample):
    """Estimate the county model for one sample, and store the coefficient and the make-up of the sample."""
    d = d.dropna(subset=[y, 'hh', 'county_fips'] + XS)
    r = fe_ols(d, y, XS, fe=['county_fips'], w='hh', cluster='state_fips')
    w2 = d.hh * d['s_0-2 km']; sh = w2.groupby(d.kind).sum() / w2.sum()
    CO.append({'sample': sample, 'outcome': Y[y], 'coef_0_2': 100 * r.loc['s_0-2 km', 'coef'], 'se_0_2': 100 * r.loc['s_0-2 km', 'se'],
               'p_0_2': r.loc['s_0-2 km', 'p'], 'n': r.attrs['n'], 'counties_multi_utility': int((nu(d) >= 2).sum()), 'hh_0_2': w2.sum(),
               **{'share_hh_0_2_' + k: sh.get(k, 0.0) for k in ['iou', 'coop', 'public', 'rep']}})


for y in ['ltar', 'lp']:
    comp(M, y, 'all standard schedules')
    comp(C, y, 'schedules started 2019 or later')
    comp(M[M.start_year < 2019], y, 'schedules started before 2019')
    comp(M[M.county_fips.isin(multi_c)], y, 'all standard schedules; counties with 2+ utilities among 2019+ tracts')
    comp(C[C.county_fips.isin(multi_c)], y, 'schedules started 2019 or later; same counties')
    comp(M[~M.county_fips.isin(multi_c)], y, 'all standard schedules; other counties')
pd.DataFrame(CO).assign(counties_identifying_2019_on=len(multi_c)).to_csv(os.path.join(OUT, 'urdb_composition.csv'), index=False)

# 9. Tariff sample within states, with each state left out.
LO = []
for y in ['ltar', 'lp']:
    for drop in [None] + sorted(M.state.unique()):
        d = M if drop is None else M[M.state != drop]
        r = fe_ols(d.dropna(subset=[y] + XS), y, XS, fe=['state_fips'], w='hh', cluster='state_fips')
        LO.append({'outcome': Y[y], 'state_left_out': drop or 'none', 'coef_0_2': 100 * r.loc['s_0-2 km', 'coef'], 'se_0_2': 100 * r.loc['s_0-2 km', 'se'],
                   'n': r.attrs['n']})
pd.DataFrame(LO).to_csv(os.path.join(OUT, 'urdb_loso.csv'), index=False)

# 10. Utilities with several standard schedules in force that name places (zones, baseline regions or cities).
Z = []
for (eid, st), sd in std_sets.items():
    if len(sd) < 2 or sd.geo_in_name.sum() < 2: continue
    Z.append(sd[['eiaid', 'utility', 'name', 'geo_in_name', 'startdate', 'end_eff', 'servicetype', 'is_default', 'price_900', 'price_600', 'label']].assign(state=st))
Z = pd.concat(Z, ignore_index=True)
Z['uri'] = URI + Z.label
Z.drop(columns='label').to_csv(os.path.join(OUT, 'urdb_zone_schedules.csv'), index=False)

n_main = int(B.main.sum())
print('schedules in force in 2022:', len(S), '| utility x state pairs:', len(pairs), '| main sample:', n_main,
      '| tracts:', int(t.matched.sum()), '| households covered: %.3f' % (t.hh[t.matched].sum() / t.hh.sum()))
g = pd.DataFrame(GR); g = g[(g.band == '0-2 km') & (g.cluster_by == 'state_fips')]
print(g[g['sample'].isin(['main sample', 'main; schedule started 2019 or later'])][['sample', 'outcome', 'fixed_effects', 'coef', 'se']].round(2).to_string(index=False))
