#!/usr/bin/env python3
"""
Measure how concentrated generating capacity is among counties, and where new capacity opened, 1990-2024.

A county is the 2020 county that contains the plant site. Its population is the sum of the tract counts of each census.
Each year is matched with one census: 1990, 2000, ACS 2006-2010 (for 2010) and ACS 2019-2023 (for 2020 and 2024).
To measure concentration, counties are ranked by capacity per resident, highest first. This gives the share of people who
live in the counties that hold a given share of capacity, and the Gini coefficient.
A host county has 25 MW or more operating at the end of the year.
The periods are the same as in 12b_siting.py: 1985-1994, 1995-2004, 2005-2014 and 2015-2024.
For comparison with each share, the script reports the share of all counties, land and people that are in counties poorer
than their state in the same census.
The intervals come from resampling the counties that received capacity (999 draws). In the land comparison, the capacity of
each receiving county is moved to a county of the same state, drawn in proportion to land area (999 draws).

Output:
    results/host_concentration.csv   concentration by year and kind of plant (capacity 1990-2024, generation 2001-2024)
    results/host_lorenz.csv          the concentration curves
    results/host_dynamics.csv        capacity opened and retired in each period, by whether the county already hosted plants, density and poverty
    results/host_profile.csv         poverty, income and density of host counties compared with the other counties of the state, by year
"""
import numpy as np, pandas as pd, geopandas as gpd
from common import *

YEARS_C = [1990, 2000, 2010, 2020, 2024]
CENSUS = {1990: 1990, 2000: 2000, 2010: 2010, 2020: 2020, 2024: 2020}
WINDOWS = [(1985, 1994, 1990), (1995, 2004, 2000), (2005, 2014, 2010), (2015, 2024, 2020)]
KINDS = {'all': GROUPS, 'fossil': ['fossil'], 'nuclear': ['nuclear'], 'hydro': ['hydro'], 'wind': ['wind'], 'solar': ['solar'], 'wind and solar': ['wind', 'solar']}
DENS = [0, 10, 50, 200, np.inf]; DENS_LABEL = ['under 10 people per km2', '10 to 50', '50 to 200', '200 or more']

# Counties and the plants in them.
C = boundaries('county', conus=False); C = C[C.state_fips.isin(STATE_FIPS)][['GEOID', 'state_fips', 'ALAND', 'geometry']].rename(columns={'GEOID': 'fips'})
C['land_km2'] = C.ALAND.astype(float) / 1e6


def county_of(lat, lon):
    """Return the 2020 county of each point. A point just off the coast is given the nearest county, up to 20 km away."""
    p = gpd.GeoDataFrame(geometry=gpd.points_from_xy(lon, lat), crs=4326).to_crs(5070)
    j = gpd.sjoin_nearest(p, C[['fips', 'geometry']], how='left', max_distance=20000)
    return j[~j.index.duplicated()].fips.reindex(p.index).to_numpy()


G = pd.read_csv(os.path.join(PROC, 'generators.csv'), low_memory=False)
G = G[G.status_class.isin(['operable', 'retired']) & G.lat.notna() & G.open_year.notna() & (G.cap_mw > 0)].copy()
G['retire_year'] = G.retire_year.where(G.status_class == 'retired').fillna(9999)
G['group'] = G.fuel.map(GROUP)
S = G.groupby('plant_id')[['lat', 'lon']].first(); S['fips'] = county_of(S.lat, S.lon)
G['fips'] = G.plant_id.map(S.fips); G = G[G.fips.notna()]
print('units', len(G), '| sites', G.plant_id.nunique(), '| counties with a unit', G.fips.nunique())


def capacity(year, groups=GROUPS):
    """Return the capacity (MW) operating at the end of the year in each county."""
    g = G[(G.open_year <= year) & (G.retire_year > year) & G.group.isin(groups)]
    return g.groupby('fips').cap_mw.sum()


# People, poverty and income of each county in each census.
H = pd.read_parquet(os.path.join(PROC, 'tracts_hist.parquet'))
T = pd.read_parquet(os.path.join(PROC, 'tracts.parquet'), columns=['county_fips_2020', 'pop', 'poverty_rate', 'med_hh_income'])
POP = {}
for y in (1990, 2000, 2010, 2020):
    if y == 2020: t = T.rename(columns={'county_fips_2020': 'fips'})
    else:
        t = H[(H.year == y) & (H['pop'] > 0) & H.lat.notna()].copy(); t['fips'] = county_of(t.lat, t.lon)
    t = t[t.fips.notna() & (t['pop'] > 0)]
    g = t.groupby('fips')
    k = pd.DataFrame({'people': g['pop'].sum(), 'poverty': g.apply(lambda d: wmean(d.poverty_rate, d['pop']), include_groups=False),
                      'income': g.apply(lambda d: wmean(d.med_hh_income.where(d.med_hh_income > 0), d['pop']), include_groups=False)})
    k = k.reindex(C.fips).assign(state=C.state_fips.to_numpy(), land_km2=C.land_km2.to_numpy()); k['people'] = k.people.fillna(0)
    k['density'] = k.people / k.land_km2
    k['dens_class'] = pd.cut(k.density, DENS, labels=DENS_LABEL, right=False).astype(str)
    st = k[k.people > 0].groupby('state').apply(lambda d: wmean(d.poverty, d.people), include_groups=False)
    k['poverty_state'] = k.state.map(st)
    POP[y] = k
    print(y, 'counties with people', int((k.people > 0).sum()), '| people', round(k.people.sum() / 1e6, 1), 'million')


# Concentration.
def lorenz(x, people):
    """Rank the counties by x per resident, highest first. Return the cumulative shares of people and of x, and the ranked table."""
    d = pd.DataFrame({'x': x, 'people': people}).fillna(0); d = d[d.people > 0]
    d = d.assign(r=d.x / d.people).sort_values(['r', 'people'], ascending=[False, True], kind='stable')
    cp = np.r_[0, np.cumsum(d.people) / d.people.sum()]; cx = np.r_[0, np.cumsum(d.x) / d.x.sum()]
    return cp, cx, d


conc, curves = [], []
PYR = pd.read_parquet(os.path.join(PROC, 'plant_year.parquet'), columns=['plant_id', 'year', 'lat', 'lon', 'main_group', 'net_gen_mwh'])
pf = PYR.drop_duplicates('plant_id').set_index('plant_id'); pf['fips'] = S.fips.reindex(pf.index)
m = pf.fips.isna() & pf.lat.notna()
if m.any(): pf.loc[m, 'fips'] = county_of(pf.lat[m], pf.lon[m])
PYR['fips'] = PYR.plant_id.map(pf.fips)
for measure in ('capacity', 'generation'):
    # Generation by plant is available from 2001.
    for y in (YEARS_C if measure == 'capacity' else [2001] + YEARS_C[2:]):
        k = POP[CENSUS.get(y, 2000)]
        for kind, groups in KINDS.items():
            if measure == 'capacity': x = capacity(y, groups)
            else:
                g = PYR[(PYR.year == y) & PYR.main_group.isin(groups)]; x = g.groupby('fips').net_gen_mwh.sum().clip(lower=0)
                if kind == 'wind and solar': continue
            x = x.reindex(k.index).fillna(0)
            if x.sum() <= 0: continue
            cp, cx, d = lorenz(x, k.people)
            big = d.sort_values('x', ascending=False); n_half = int(np.searchsorted(np.cumsum(big.x) / big.x.sum(), 0.5) + 1)
            r = {'measure': measure, 'year': y, 'census': CENSUS.get(y, 2000), 'kind': kind, 'total': x.sum() / 1e3, 'unit': 'GW' if measure == 'capacity' else 'GWh',
                 'counties': int((k.people > 0).sum()), 'counties_with_any': int((x > 0).sum()),
                 'host_counties_25mw': int((x >= 25).sum()) if measure == 'capacity' else np.nan,
                 'people_share_of_host_counties': k.people[x >= 25].sum() / k.people.sum() if measure == 'capacity' else np.nan,
                 'counties_holding_half': n_half, 'people_share_of_those_counties': big.people.iloc[:n_half].sum() / d.people.sum(),
                 'gini': 2 * np.trapezoid(cx, cp) - 1}
            for q in (0.25, 0.4, 0.5, 0.75, 0.9): r[f'people_share_holding_{int(100 * q)}pct'] = float(np.interp(q, cx, cp))
            for q in (0.01, 0.03, 0.05, 0.1, 0.25): r[f'share_held_by_top_{int(100 * q)}pct_of_people'] = float(np.interp(q, cp, cx))
            conc.append(r)
            if kind == 'all' or (measure == 'capacity' and kind in ('fossil', 'wind and solar')):
                grid = np.r_[np.linspace(0, 0.1, 101), np.linspace(0.11, 1, 90)]
                curves.append(pd.DataFrame({'measure': measure, 'year': y, 'kind': kind, 'people_share': grid, 'share_held': np.interp(grid, cp, cx)}))
K = pd.DataFrame(conc); K.to_csv(os.path.join(OUT, 'host_concentration.csv'), index=False)
pd.concat(curves, ignore_index=True).to_csv(os.path.join(OUT, 'host_lorenz.csv'), index=False)

# Capacity opened and retired in each period.
def interval(x, kk, reps=999, seed=1):
    """Return 95% intervals for the share of capacity in poorer counties and for the capacity-weighted poverty gap.
    The counties that received capacity are resampled with replacement."""
    r = x[x > 0]; v = r.to_numpy(); poor = (kk.poverty > kk.poverty_state).loc[r.index].to_numpy(float)
    gap = 100 * (kk.poverty - kk.poverty_state).loc[r.index].to_numpy(); ok = np.isfinite(gap)
    B = np.random.default_rng(seed).integers(0, len(v), (reps, len(v))); xb = v[B]
    sh = (xb * poor[B]).sum(1) / xb.sum(1); gp = (xb * np.where(ok, gap, 0)[B]).sum(1) / (xb * ok[B]).sum(1)
    return (*np.quantile(sh, [0.025, 0.975]), *np.quantile(gp, [0.025, 0.975]))


def land_null(x, kk, reps=999, seed=1):
    """Calculate the share of capacity in poorer counties if the capacity of each receiving county had gone to another county
    of its state, drawn by land area.
    Returns the mean and the 2.5% and 97.5% quantiles of the draws, and the share of draws at least as high as the observed value."""
    rng = np.random.default_rng(seed); poor = (kk.poverty > kk.poverty_state).to_numpy(float); land = kk.land_km2.fillna(0).to_numpy()
    st = kk.state.to_numpy(); r = np.flatnonzero(x.to_numpy() > 0); v = x.to_numpy()[r]
    num = np.zeros(reps)
    for s in np.unique(st[r]):
        pool = np.flatnonzero((st == s) & (land > 0)); vs = v[st[r] == s]
        if len(pool) == 0: continue
        dr = rng.choice(pool, size=(reps, len(vs)), p=land[pool] / land[pool].sum())
        num += (vs * poor[dr]).sum(1)
    sh = num / v.sum(); obs = (v * poor[r]).sum() / v.sum()
    return sh.mean(), *np.quantile(sh, [0.025, 0.975]), float((sh >= obs).mean())


rows = []
for a, b, cy in WINDOWS:
    k = POP[cy]; before = capacity(a - 1).reindex(k.index).fillna(0)
    for move, col in (('opened', 'open_year'), ('retired', 'retire_year')):
        for kind, groups in KINDS.items():
            if kind in ('nuclear', 'hydro', 'wind and solar'): continue
            g = G[G[col].between(a, b) & G.group.isin(groups)]
            if g.cap_mw.sum() < 100: continue
            x = g.groupby('fips').cap_mw.sum().reindex(k.index).fillna(0); x = x[k.people > 0]; kk = k.loc[x.index]; w = x / x.sum()
            lo_s, hi_s, lo_g, hi_g = interval(x, kk); nm, nlo, nhi, npv = land_null(x, kk)
            r = {'window': f'{a}-{b}', 'census': cy, 'move': move, 'kind': kind, 'gw': x.sum() / 1e3, 'counties': int((x > 0).sum()),
                 'share_in_counties_hosting_before': x[before.loc[x.index] >= 25].sum() / x.sum(),
                 'new_host_counties': int(((x >= 25) & (before.loc[x.index] < 25)).sum()) if move == 'opened' else np.nan,
                 'people_share_of_receiving_counties': kk.people[x > 0].sum() / kk.people.sum(),
                 'density_median_weighted': wmedian(kk.density, x), 'density_median_us_people': wmedian(kk.density, kk.people),
                 'poverty_weighted': 100 * wmean(kk.poverty, x), 'poverty_us': 100 * wmean(kk.poverty, kk.people),
                 'poverty_minus_state': 100 * wmean(kk.poverty - kk.poverty_state, x),
                 'share_in_counties_poorer_than_state': x[kk.poverty > kk.poverty_state].sum() / x.sum(),
                 'people_share_in_counties_poorer_than_state': kk.people[kk.poverty > kk.poverty_state].sum() / kk.people.sum(),
                 'county_share_poorer_than_state': (kk.poverty > kk.poverty_state).mean(),
                 'land_share_poorer_than_state': kk.land_km2[kk.poverty > kk.poverty_state].sum() / kk.land_km2.sum(),
                 'share_poorer_low': lo_s, 'share_poorer_high': hi_s, 'poverty_minus_state_low': lo_g, 'poverty_minus_state_high': hi_g,
                 'land_null_share_poorer': nm, 'land_null_low': nlo, 'land_null_high': nhi, 'land_null_p_at_least': npv}
            for c in DENS_LABEL:
                r['share_' + c] = x[kk.dens_class == c].sum() / x.sum()
            rows.append(r)
    # Where people live, for comparison.
    rows.append({'window': f'{a}-{b}', 'census': cy, 'move': 'people', 'kind': 'all', **{'share_' + c: k.people[k.dens_class == c].sum() / k.people.sum() for c in DENS_LABEL}})
D = pd.DataFrame(rows); D.to_csv(os.path.join(OUT, 'host_dynamics.csv'), index=False)

# Host counties compared with the other counties of the state.
rows = []
for y in YEARS_C:
    k = POP[CENSUS[y]].copy(); k = k[k.people > 0]; k['cap'] = capacity(y).reindex(k.index).fillna(0)
    k['host'] = (k.cap >= 25).astype(float); k['pov'] = 100 * k.poverty; k['li'] = np.log(k.income); k['ld'] = np.log(k.density.clip(lower=0.01))
    cp, cx, d = lorenz(k.cap, k.people); top = d.index[: int(np.searchsorted(cx[1:], 0.5) + 1)]
    k['top_half'] = k.index.isin(top).astype(float)                     # the counties that hold half of the capacity, ranked by capacity per resident
    for term, lab in (('host', 'county holds 25 MW or more'), ('top_half', 'county is among those holding half of capacity')):
        for yv, yl, sc in (('pov', 'poverty rate, points', 1.0), ('li', 'median household income, log x 100', 100.0), ('ld', 'people per km2, log x 100', 100.0)):
            for w, wl in ((None, 'each county counts once'), ('people', 'weighted by people')):
                r = fe_ols(k.reset_index(), yv, [term], fe=['state'], w=w, cluster='state')
                rows.append({'year': y, 'census': CENSUS[y], 'term': lab, 'outcome': yl, 'weights': wl, 'coef': sc * r.loc[term, 'coef'], 'se': sc * r.loc[term, 'se'],
                             'p': r.loc[term, 'p'], 'counties': r.attrs['n'], 'counties_in_group': int(k[term].sum()),
                             'people_share_in_group': k.people[k[term] > 0].sum() / k.people.sum(), 'capacity_share_in_group': k.cap[k[term] > 0].sum() / k.cap.sum()})
    kept = (capacity(1990).reindex(k.index).fillna(0) >= 25)
    rows.append({'year': y, 'census': CENSUS[y], 'term': 'capacity in counties that held 25 MW or more in 1990', 'outcome': 'share of capacity', 'weights': '',
                 'coef': k.cap[kept].sum() / k.cap.sum(), 'counties': len(k), 'counties_in_group': int(kept.sum())})
Pf = pd.DataFrame(rows); Pf.to_csv(os.path.join(OUT, 'host_profile.csv'), index=False)

pd.set_option('display.width', 250)
print(K[(K.kind == 'all')][['measure', 'year', 'total', 'host_counties_25mw', 'counties_holding_half', 'people_share_of_those_counties', 'people_share_holding_40pct',
                              'people_share_holding_50pct', 'share_held_by_top_3pct_of_people', 'share_held_by_top_10pct_of_people', 'gini']].round(3).to_string(index=False))
print(K[(K.measure == 'capacity') & K.kind.isin(['fossil', 'wind and solar'])][['year', 'kind', 'total', 'people_share_holding_50pct', 'share_held_by_top_3pct_of_people', 'gini']].round(3).to_string(index=False))
print(D[D.move != 'people'][['window', 'move', 'kind', 'gw', 'share_in_counties_hosting_before', 'new_host_counties', 'density_median_weighted', 'poverty_minus_state',
                             'share_in_counties_poorer_than_state', 'share_poorer_low', 'share_poorer_high', 'county_share_poorer_than_state', 'land_share_poorer_than_state',
                             'people_share_in_counties_poorer_than_state', 'land_null_share_poorer', 'land_null_p_at_least', 'share_' + DENS_LABEL[0], 'share_' + DENS_LABEL[-1]]].round(3).to_string(index=False))
print(Pf[(Pf.weights != 'weighted by people')][['year', 'term', 'outcome', 'coef', 'se', 'counties_in_group', 'people_share_in_group']].round(3).to_string(index=False))
