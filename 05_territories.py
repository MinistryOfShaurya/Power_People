#!/usr/bin/env python3
"""
Estimate which utilities serve each census tract, and with what share of its households.

The candidates for a tract are the utilities that list its county in EIA-861, and the utilities whose mapped territory
contains the centre of the tract.
A linear programme for each state divides the households among the candidates. It keeps the households placed with each
utility close to the number of customers that the utility reports, and it places few households outside a mapped territory.
Where several solutions are equally good, cooperatives get the least dense tracts and municipal utilities the densest.
The Texas retail providers are treated as one seller that covers the areas of the delivery-only companies.
The allocation is repeated with county lists only, with mapped territories taken as exact, with a lower and a higher
off_map cost, and with the preference for ties reversed. 06b_territory_check.py checks these runs.

Output:
    data_processed/tract_utility.csv                  price, bill and electricity use of each tract, weighted by share, and its main utility
    data_processed/tract_utility_shares.parquet       share of each tract's households served by each utility
    data_processed/tract_utility_shares_alt.parquet   the same shares for the other runs (named in the column run)
    data_processed/plant_utility.csv                  main utility and state of the tract nearest to each plant
    results/territory_check.csv                       households placed with each utility and the customers it reports
"""
import glob
import numpy as np, pandas as pd
from scipy import sparse
from scipy.optimize import linprog
from common import *

FIPS = {'01': 'AL', '02': 'AK', '04': 'AZ', '05': 'AR', '06': 'CA', '08': 'CO', '09': 'CT', '10': 'DE', '11': 'DC', '12': 'FL', '13': 'GA',
        '15': 'HI', '16': 'ID', '17': 'IL', '18': 'IN', '19': 'IA', '20': 'KS', '21': 'KY', '22': 'LA', '23': 'ME', '24': 'MD', '25': 'MA',
        '26': 'MI', '27': 'MN', '28': 'MS', '29': 'MO', '30': 'MT', '31': 'NE', '32': 'NV', '33': 'NH', '34': 'NJ', '35': 'NM', '36': 'NY',
        '37': 'NC', '38': 'ND', '39': 'OH', '40': 'OK', '41': 'OR', '42': 'PA', '44': 'RI', '45': 'SC', '46': 'SD', '47': 'TN', '48': 'TX',
        '49': 'UT', '50': 'VT', '51': 'VA', '53': 'WA', '54': 'WV', '55': 'WI', '56': 'WY'}
REP = 900001
TDU = [44372, 20404, 3278, 40051, 8901]                          # Texas companies that only deliver electricity

t = pd.read_csv(os.path.join(PROC, 'tract_acs.csv'), dtype={'geoid': str, 'geoid_2020': str, 'state_fips': str, 'county_fips': str, 'county_fips_2020': str})
t = t[t.lat.notna() & t.state_fips.isin(FIPS) & (t.households > 0)].copy()
t['state'] = t.state_fips.map(FIPS)
U = pd.read_csv(os.path.join(PROC, 'utility_year.csv')); U = U[U.year == YEAR].copy()
T = pd.read_parquet(os.path.join(PROC, 'utility_county.parquet')); T = T[T.year == YEAR]

# Candidates from the county lists: utilities that list the tract's county.
by_county = T[['utility_id_eia', 'state', 'fips']].drop_duplicates()
c1 = t[['geoid', 'state', 'county_fips_2020']].merge(by_county, left_on=['county_fips_2020', 'state'], right_on=['fips', 'state'])
c2 = t[~t.geoid.isin(c1.geoid)][['geoid', 'state', 'county_fips']].merge(by_county, left_on=['county_fips', 'state'], right_on=['fips', 'state'])
cand = pd.concat([c1, c2], ignore_index=True)[['geoid', 'state', 'utility_id_eia']]
# Some counties are listed by no utility (mostly independent cities). Their tracts take the candidates of the
# nearest tract in the state that has some.
lost = t[~t.geoid.isin(cand.geoid)]; extra = []
for st, m in lost.groupby('state'):
    a = t[(t.state == st) & t.geoid.isin(cand.geoid)]
    if len(a) == 0: continue
    _, i = nearest_km(tree(a.lat, a.lon), m.lat, m.lon)
    near = pd.DataFrame({'geoid': m.geoid.to_numpy(), 'from': a.geoid.to_numpy()[i[:, 0]]})
    extra.append(near.merge(cand.rename(columns={'geoid': 'from'}), on='from')[['geoid', 'state', 'utility_id_eia']])
print('tracts in a listed county', cand.geoid.nunique(), 'of', len(t), '| tracts given the candidates of the nearest listed tract', len(lost))
cand = pd.concat([cand] + extra, ignore_index=True)

# Candidates from the maps: utilities whose mapped territory contains the tract centre.
cand['listed'] = True; cand['mapped'] = False
files = [f for e in ('gpkg', 'geojson', 'shp') for f in sorted(glob.glob(os.path.join(RAW, 'service_territories', '*.' + e)))]
if files:
    import geopandas as gpd
    S = gpd.read_file(files[0])
    idc = [c for c in S.columns if c.upper() in ('ID', 'UTILITY_ID', 'EIA_ID', 'UTILITYID')][0]
    S['utility_id_eia'] = pd.to_numeric(S[idc], errors='coerce')
    S = S[S.utility_id_eia.notna() & S.geometry.notna()].copy(); S['geometry'] = S.geometry.make_valid()
    S = S.dissolve('utility_id_eia').reset_index()[['utility_id_eia', 'geometry']].to_crs(4326)
    pts = gpd.GeoDataFrame({'geoid': t.geoid.to_numpy(), 'state': t.state.to_numpy()}, geometry=gpd.points_from_xy(t.lon, t.lat), crs=4326)
    inside = gpd.sjoin(pts, S, predicate='within')[['geoid', 'state', 'utility_id_eia']]
    # Texas retail providers have no polygon, so they count as mapped wherever a delivery-only company is
    # mapped.
    in_tdu = inside[inside.utility_id_eia.isin(TDU) & (inside.state == 'TX')].geoid.unique()
    # Keep only the utilities that sell in the state of the tract.
    inside = inside.merge(U[['utility_id_eia', 'state']], on=['utility_id_eia', 'state'])
    inside = pd.concat([inside, pd.DataFrame({'geoid': in_tdu, 'state': 'TX', 'utility_id_eia': REP})], ignore_index=True)
    inside['mapped'] = True
    cand = cand.drop(columns='mapped').merge(inside, on=['geoid', 'state', 'utility_id_eia'], how='outer')
    cand['listed'] = cand.listed.fillna(False).astype(bool); cand['mapped'] = cand.mapped.fillna(False).astype(bool)
    print('polygons', len(S), '| tract-utility pairs: listed and mapped', int((cand.listed & cand.mapped).sum()), '| listed only', int((cand.listed & ~cand.mapped).sum()),
          '| mapped only', int((~cand.listed & cand.mapped).sum()), '| tracts inside a mapped territory', cand.geoid[cand.mapped].nunique(), 'of', len(t))
print('tracts with candidates', cand.geoid.nunique(), 'of', len(t), '| pairs', len(cand))

cand = cand.merge(U[['utility_id_eia', 'state', 'res_customers', 'kind']], on=['utility_id_eia', 'state'])
hh = t.set_index('geoid').households; dens = t.set_index('geoid').pop_density_km2.fillna(0)


def allocate(c, off_map=0.5, eps=1e-3, flip=False):
    """Divide the households of one state among its pairs of tract and utility.

    The cost is off_map for each household placed outside a mapped territory, and 1 for each household of difference
    between the households placed with a utility and its reported customers.
    If flip is True, ties are broken the other way (cooperatives get dense tracts and municipal utilities sparse tracts)."""
    keys, ki = np.unique(c.geoid.to_numpy(), return_inverse=True); us, ui = np.unique(c.utility_id_eia.to_numpy(), return_inverse=True)
    n, K, M = len(c), len(keys), len(us)
    h = hh.reindex(keys).to_numpy(float)
    cu = c.drop_duplicates('utility_id_eia').set_index('utility_id_eia').res_customers.reindex(us).to_numpy(float)
    # Scale the customers so that they add up to the state's households.
    cu = cu * h.sum() / cu.sum()
    r = c.geoid.map(dens).rank(pct=True).to_numpy()
    # This small cost breaks ties: cooperatives prefer sparse tracts, and municipal utilities prefer dense
    # tracts.
    pref = np.where(c.kind == 'coop', r, np.where(c.kind == 'public', 1 - r, 0.5))
    if flip: pref = 1 - pref
    cost = off_map * (~c.mapped.to_numpy()) + eps * pref
    # A1 adds up the households of each tract, and A2 adds up the households of each utility.
    A1 = sparse.csr_matrix((np.ones(n), (ki, np.arange(n))), shape=(K, n)); A2 = sparse.csr_matrix((np.ones(n), (ui, np.arange(n))), shape=(M, n))
    # The two extra variables for each utility measure the gap above and below its reported customers.
    A = sparse.vstack([sparse.hstack([A1, sparse.csr_matrix((K, 2 * M))]), sparse.hstack([A2, -sparse.identity(M), sparse.identity(M)])]).tocsr()
    res = linprog(np.r_[cost, np.ones(2 * M)], A_eq=A, b_eq=np.r_[h, cu], bounds=(0, None), method='highs')
    assert res.status == 0, res.message
    return res.x[:n], pd.DataFrame({'utility_id_eia': us, 'customers_scaled': cu})


def run(c, **kw):
    """Run the allocation for every state. Return the share of each utility in each tract, and the totals for each utility."""
    parts, checks = [], []
    for st, d in c.groupby('state'):
        d = d.copy(); d['hh'], k = allocate(d, **kw); parts.append(d[d.hh > 1e-6]); checks.append(k.assign(state=st))
    X = pd.concat(parts, ignore_index=True); X['share'] = X.hh / X.geoid.map(hh)
    X = X.merge(U[['utility_id_eia', 'state', 'res_price', 'res_price_bundled', 'res_bill', 'res_use', 'name', 'short_form', 'own_gen_share', 'saidi_all', 'saidi_no_med']],
                on=['utility_id_eia', 'state'])
    K = pd.concat(checks, ignore_index=True).merge(X.groupby(['utility_id_eia', 'state']).hh.sum().rename('households_placed').reset_index(),
                                                   on=['utility_id_eia', 'state'], how='left').fillna({'households_placed': 0})
    return X, K


# Price of each tract, weighted by the share of each utility.
price = lambda X: X.assign(ps=X.res_price * X.share).groupby('geoid')[['ps', 'share']].sum().pipe(lambda g: g.ps / g.share)
# Two other rules, kept for comparison: county lists only, and mapped territories taken as exact.
listed = cand[cand.listed]
Xl = run(listed.assign(mapped=True))[0]; alt_list = price(Xl)
both = cand[cand.listed & cand.mapped]; exact = pd.concat([both, listed[~listed.geoid.isin(both.geoid)]], ignore_index=True)
Xm, Km = run(exact.assign(mapped=True)); alt_map = price(Xm)
# Runs with half and four times the off_map cost, and with ties reversed.
ALT = {'off_map_0.25': dict(off_map=0.25), 'off_map_2': dict(off_map=2.0), 'ties_reversed': dict(flip=True)}
alt_runs = {k: run(cand, **kw)[0] for k, kw in ALT.items()}
pd.concat([x[['geoid', 'utility_id_eia', 'state', 'share']].assign(run=k) for k, x in {'list': Xl, 'map': Xm, **alt_runs}.items()], ignore_index=True) \
  .to_parquet(os.path.join(PROC, 'tract_utility_shares_alt.parquet'), index=False)
X, K = run(cand)
X[['geoid', 'utility_id_eia', 'state', 'share', 'hh', 'kind', 'res_price', 'listed', 'mapped']].to_parquet(os.path.join(PROC, 'tract_utility_shares.parquet'), index=False)

g = X.groupby('geoid')
A = pd.DataFrame({'res_price': g.apply(lambda d: np.average(d.res_price, weights=d.share), include_groups=False),
                  'res_bill': g.apply(lambda d: np.average(d.res_bill, weights=d.share), include_groups=False),
                  'res_use': g.apply(lambda d: np.average(d.res_use, weights=d.share), include_groups=False),
                  'n_utilities': g.size()})
for k in ['coop', 'public', 'iou', 'rep']: A[k + '_share'] = X[X.kind == k].groupby('geoid').share.sum().reindex(A.index).fillna(0)
main = X.sort_values(['geoid', 'share', 'utility_id_eia'], ascending=[True, False, True], kind='mergesort').drop_duplicates('geoid').set_index('geoid')
for c_ in ['utility_id_eia', 'name', 'kind', 'share', 'short_form', 'own_gen_share', 'saidi_all', 'saidi_no_med', 'mapped', 'listed']:
    A[{'name': 'utility_name', 'share': 'main_share', 'mapped': 'main_mapped', 'listed': 'main_listed'}.get(c_, c_)] = main[c_]
A['res_price_list'] = alt_list.reindex(A.index); A['res_price_map'] = alt_map.reindex(A.index)
for k, x in alt_runs.items(): A['res_price_' + k] = price(x).reindex(A.index)
# Price for customers with bundled service only, from the utilities of the tract that have such customers.
b = X.dropna(subset=['res_price_bundled'])
A['res_price_bundled'] = b.assign(ps=b.res_price_bundled * b.share).groupby('geoid')[['ps', 'share']].sum().pipe(lambda g: g.ps / g.share).reindex(A.index)
A['n_candidates'] = cand.groupby('geoid').size().reindex(A.index)
A.reset_index().to_csv(os.path.join(PROC, 'tract_utility.csv'), index=False)

K = K.merge(U[['utility_id_eia', 'state', 'name', 'kind', 'res_customers']], on=['utility_id_eia', 'state'])
K['ratio'] = K.households_placed / K.customers_scaled
K.to_csv(os.path.join(OUT, 'territory_check.csv'), index=False)
w = hh.reindex(A.index)
print('tracts with a utility', len(A), 'of', len(t), '| households covered', round(100 * w.sum() / hh.sum(), 2), '%',
      '| tracts served by one utility (99% or more)', round(100 * (A.main_share >= 0.99).mean(), 1), '%')
print('households placed against customers reported: total mismatch', round(100 * (K.households_placed - K.customers_scaled).abs().sum() / K.customers_scaled.sum(), 2),
      '% | utilities within 10%:', round(100 * ((K.ratio - 1).abs() <= 0.1).mean(), 1), '%')
mm = lambda k: round(100 * (k.households_placed - k.customers_scaled).abs().sum() / k.customers_scaled.sum(), 2)
print('households with a main utility mapped over the tract:', round(100 * wmean(A.main_mapped, w), 1), '% | mismatch if mapped territories are taken as exact:', mm(Km), '%')
for k, x in alt_runs.items():
    print(k, '| tracts served by one utility (99% or more)', round(100 * (x.groupby('geoid').share.max() >= 0.99).mean(), 1),
          '% | households whose tract price moves by more than 1%', round(100 * wmean((A['res_price_' + k] / A.res_price - 1).abs() > 0.01, w), 1), '%')
print('price, household-weighted:', round(wmean(A.res_price, w), 2), 'c/kWh | cooperatives serve tracts of median density',
      round(wmedian(dens.reindex(A.index), w * A.coop_share), 0), 'per km2, investor-owned', round(wmedian(dens.reindex(A.index), w * A.iou_share), 0))

# Main utility of the tract nearest to each plant, including plants that have retired or opened in other
# years. host_state is the state of that tract, which can differ from the state of the plant near a border.
P = pd.read_parquet(os.path.join(PROC, 'plant_year.parquet'), columns=['plant_id', 'lat', 'lon', 'state']).drop_duplicates('plant_id')
ev = pd.read_csv(os.path.join(PROC, 'plant_events.csv'), usecols=['plant_id', 'lat', 'lon', 'state']).drop_duplicates('plant_id')
P = pd.concat([P, ev[~ev.plant_id.isin(P.plant_id)]], ignore_index=True)
a = t[t.geoid.isin(A.index)]
d, i = nearest_km(tree(a.lat, a.lon), P.lat, P.lon)
P['geoid'] = a.geoid.to_numpy()[i[:, 0]]; P['host_state'] = a.state.to_numpy()[i[:, 0]]; P['tract_km'] = d[:, 0].round(2)
P = P.join(A[['utility_id_eia', 'utility_name', 'kind', 'main_share']], on='geoid').rename(columns={'utility_id_eia': 'host_utility_id'})
P[['plant_id', 'geoid', 'tract_km', 'host_utility_id', 'host_state', 'utility_name', 'kind', 'main_share']].to_csv(os.path.join(PROC, 'plant_utility.csv'), index=False)
print('plants with a host utility', int(P.host_utility_id.notna().sum()), 'of', len(P))
