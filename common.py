"""
Shared helpers: paths, labels, great-circle nearest-neighbour and radius queries, weighted statistics.
"""
import os, sys, glob
import numpy as np, pandas as pd
from sklearn.neighbors import BallTree

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from paths import ROOT, ROOT_PATH, RAW, PROC, FIG, OUT
R_EARTH = 6371.0088
PUDL = os.path.join(RAW, 'pudl')
YEAR = 2022                       # year of the cross-section (the LEAD year)
YEARS = list(range(2001, 2025))   # utility panel

FUELS = ['coal', 'gas', 'gas_peaker', 'oil', 'nuclear', 'hydro', 'wind', 'solar', 'storage', 'other']
GROUP = {'coal': 'fossil', 'gas': 'fossil', 'gas_peaker': 'fossil', 'oil': 'fossil', 'nuclear': 'nuclear', 'hydro': 'hydro',
         'wind': 'wind', 'solar': 'solar', 'storage': 'storage', 'other': 'other'}
GROUPS = ['fossil', 'nuclear', 'hydro', 'wind', 'solar', 'storage', 'other']
GROUP_LABEL = {'fossil': 'Fossil', 'nuclear': 'Nuclear', 'hydro': 'Hydro', 'wind': 'Wind', 'solar': 'Solar', 'storage': 'Storage',
               'other': 'Other'}
GROUP_COLOR = {'fossil': '#5b5b5b', 'nuclear': '#c23b3b', 'hydro': '#2f6fa7', 'wind': '#3f9e8c', 'solar': '#e0b020',
               'storage': '#8fb04a', 'other': '#9a9a9a'}
BANDS = [0, 2, 5, 10, 25, np.inf]                       # km from the tract centre to the nearest plant
BAND_LABEL = ['0-2 km', '2-5 km', '5-10 km', '10-25 km', '>25 km']
KIND_LABEL = {'iou': 'Investor-owned', 'coop': 'Cooperative', 'public': 'Public power', 'rep': 'Retail provider'}
CONUS_DROP = ['AK', 'HI', 'PR', 'VI', 'GU', 'AS', 'MP']
STATE_FIPS = {'01': 'AL', '02': 'AK', '04': 'AZ', '05': 'AR', '06': 'CA', '08': 'CO', '09': 'CT', '10': 'DE', '11': 'DC', '12': 'FL', '13': 'GA',
              '15': 'HI', '16': 'ID', '17': 'IL', '18': 'IN', '19': 'IA', '20': 'KS', '21': 'KY', '22': 'LA', '23': 'ME', '24': 'MD', '25': 'MA',
              '26': 'MI', '27': 'MN', '28': 'MS', '29': 'MO', '30': 'MT', '31': 'NE', '32': 'NV', '33': 'NH', '34': 'NJ', '35': 'NM', '36': 'NY',
              '37': 'NC', '38': 'ND', '39': 'OH', '40': 'OK', '41': 'OR', '42': 'PA', '44': 'RI', '45': 'SC', '46': 'SD', '47': 'TN', '48': 'TX',
              '49': 'UT', '50': 'VT', '51': 'VA', '53': 'WA', '54': 'WV', '55': 'WI', '56': 'WY'}


def pq(name, columns=None):
    """A PUDL table, with the report year as an integer column."""
    d = pd.read_parquet(os.path.join(PUDL, name + '.parquet'), columns=columns)
    if 'report_date' in d: d['year'] = pd.to_datetime(d.report_date).dt.year
    return d


def tree(lat, lon):
    return BallTree(np.radians(np.c_[lat, lon]), metric='haversine')


def nearest_km(t, lat, lon, k=1):
    d, i = t.query(np.radians(np.c_[lat, lon]), k=k)
    return d * R_EARTH, i


def radius_sum(t, weights, lat, lon, r_km):
    """Sum of weights of tree points within r_km of each query point."""
    ind = t.query_radius(np.radians(np.c_[lat, lon]), r=r_km / R_EARTH)
    w = np.asarray(weights, float)
    return np.array([w[i].sum() for i in ind])


def band(d):
    return pd.cut(d, BANDS, labels=BAND_LABEL, right=False)


def wmean(x, w):
    x = np.asarray(x, float); w = np.asarray(w, float); m = np.isfinite(x) & np.isfinite(w) & (w > 0)
    return np.average(x[m], weights=w[m]) if m.any() else np.nan


def wmedian(x, w):
    """Weighted median: the smallest value at which the cumulative weight reaches half the total."""
    x = np.asarray(x, float); w = np.asarray(w, float); m = np.isfinite(x) & (w > 0)
    if not m.any(): return np.nan
    o = np.argsort(x[m], kind='stable'); c = np.cumsum(w[m][o])
    return x[m][o][np.searchsorted(c, 0.5 * c[-1])]


def wquant(x, w, q):
    x = np.asarray(x, float); w = np.asarray(w, float); m = np.isfinite(x) & (w > 0)
    if not m.any(): return np.nan
    o = np.argsort(x[m], kind='stable'); c = np.cumsum(w[m][o])
    return x[m][o][min(np.searchsorted(c, q * c[-1]), m.sum() - 1)]


def _codes(s):
    return pd.factorize(s, sort=False)[0]


def demean(M, fes, w, tol=1e-9, itmax=500):
    """Weighted within transformation for one or more fixed effects (alternating projections)."""
    M = M.astype(float).copy(); sw = [np.bincount(f, weights=w) for f in fes]
    for _ in range(itmax):
        big = 0.0
        for f, s in zip(fes, sw):
            m = np.stack([np.bincount(f, weights=w * M[:, j]) / s for j in range(M.shape[1])], axis=1)[f]
            M -= m; big = max(big, np.abs(m).max())
        if big < tol or len(fes) == 1: break
    return M


def fe_ols(d, y, x, fe=(), w=None, cluster=None):
    """Weighted least squares of y on x with fixed effects absorbed and standard errors clustered on `cluster`.
    Returns a table of coefficient, standard error, t and p, with n, clusters and within R2 in .attrs."""
    from scipy import stats
    cols = [y] + list(x) + list(fe) + ([w] if w else []) + ([cluster] if cluster else [])
    d = d[list(dict.fromkeys(cols))].replace([np.inf, -np.inf], np.nan).dropna()
    ww = d[w].to_numpy(float) if w else np.ones(len(d)); d = d[ww > 0]; ww = ww[ww > 0]
    fes = [_codes(d[f]) for f in fe]
    if fes:                                    # drop singleton groups, which add nothing
        keep = np.ones(len(d), bool)
        for f in fes: keep &= np.bincount(f)[f] > 1
        d = d[keep]; ww = ww[keep]; fes = [_codes(d[f]) for f in fe]
    M = d[[y] + list(x)].to_numpy(float)
    M = demean(M, fes, ww) if fes else M - np.average(M, axis=0, weights=ww)
    Y, X = M[:, 0], M[:, 1:]
    sw = np.sqrt(ww); Xw = X * sw[:, None]; Yw = Y * sw
    XtX = np.linalg.pinv(Xw.T @ Xw); b = XtX @ (Xw.T @ Yw); e = Yw - Xw @ b
    n, k = X.shape; nfe = sum(len(np.unique(f)) for f in fes) if fes else 1
    if cluster:
        g = _codes(d[cluster]); G = g.max() + 1
        S = np.zeros((G, k)); np.add.at(S, g, Xw * e[:, None])
        V = XtX @ (S.T @ S) @ XtX * (G / (G - 1)) * ((n - 1) / (n - k))
        dof = G - 1
    else:
        V = XtX * (e @ e) / (n - k - nfe); dof = n - k - nfe; G = np.nan
    dv = np.diag(V); se = np.sqrt(np.where(dv > 0, dv, np.nan)); t = b / se
    out = pd.DataFrame({'coef': b, 'se': se, 't': t, 'p': 2 * stats.t.sf(np.abs(t), dof)}, index=list(x))
    out.attrs.update(n=n, clusters=G, r2_within=1 - (e @ e) / (Yw @ Yw))
    return out


def blockgroups(year):
    """Block-group centres of population of the 50 states and DC, with their population: 2020 or 2010 (one national file
    each) or 2000 (one file per state, no header). Census Bureau, Centers of Population."""
    cols = ['state_fips', 'county', 'tract', 'bg', 'pop', 'lat', 'lon']
    if year == 2000:
        files = sorted(glob.glob(os.path.join(RAW, 'census_hist', 'blkgrp_2000', 'bg_*.txt')))
        d = pd.concat([pd.read_csv(f, header=None, names=cols, dtype=str) for f in files], ignore_index=True)
    else:
        d = pd.read_csv(os.path.join(RAW, 'census' if year == 2020 else 'census_hist', f'CenPop{year}_Mean_BG.txt'), dtype=str, encoding='utf-8-sig')
        d.columns = cols
    for c in ['pop', 'lat', 'lon']: d[c] = pd.to_numeric(d[c], errors='coerce')        # block groups with nobody have no centre ('+.')
    d['tract_geoid'] = d.state_fips + d.county + d.tract
    return d[d.state_fips.isin(STATE_FIPS) & (d['pop'] > 0) & d.lat.notna()].reset_index(drop=True)


def blocks2020():
    """2020 census blocks with people, from the geographic header of each state's redistricting file (P.L. 94-171): block
    code, population, housing units and internal point. The header is pipe-delimited and POP100, HU100, INTPTLAT and INTPTLON
    follow one another; their places are found from the first file."""
    import zipfile, csv, re
    files = sorted(glob.glob(os.path.join(RAW, 'census', 'pl2020', '*2020.pl.zip')))
    assert files, 'no redistricting files: run 00_download.py blocks'
    # the headers are Latin-1: place names such as Piñon and Cañon City are not valid UTF-8
    rd = lambda z, n, **kw: pd.read_csv(z.open(n), sep='|', header=None, dtype=str, encoding='latin-1', quoting=csv.QUOTE_NONE, **kw)
    with zipfile.ZipFile(files[0]) as z:
        g = [n for n in z.namelist() if n.endswith('geo2020.pl')][0]
        h = rd(z, g, nrows=20000); h = h[h[2] == '750']
    pt = re.compile(r'^[+-]\d+\.\d+$')
    lat = [c for c in h.columns if h[c].dropna().map(lambda v: bool(pt.match(v))).all() and h[c].notna().all()][0]
    assert h[lat - 2].str.isdigit().all() and h[lat - 1].str.isdigit().all() and (h[9].str.len() == 15).all(), 'unexpected header layout'
    out = []
    for f in files:
        with zipfile.ZipFile(f) as z:
            g = [n for n in z.namelist() if n.endswith('geo2020.pl')][0]
            d = rd(z, g, usecols=[2, 9, lat - 2, lat - 1, lat, lat + 1])
        d = d[d[2] == '750']
        out.append(pd.DataFrame({'block': d[9].to_numpy(), 'pop': d[lat - 2].astype(float).to_numpy(), 'hu': d[lat - 1].astype(float).to_numpy(),
                                 'lat': d[lat].astype(float).to_numpy(), 'lon': d[lat + 1].astype(float).to_numpy()}))
    d = pd.concat(out, ignore_index=True)
    d['state_fips'] = d.block.str[:2]; d['tract_geoid'] = d.block.str[:11]
    return d[d.state_fips.isin(STATE_FIPS) & (d['pop'] > 0)].reset_index(drop=True)


def boundaries(level, conus=True):
    """Census cartographic boundaries (1:500,000) in the Albers equal-area projection (EPSG:5070): states and tracts of 2023,
    counties of 2020 (the counties of county_fips_2020 and of plants.csv). With conus, the 48 contiguous states and DC only."""
    import geopandas as gpd
    year = 2020 if level == 'county' else 2023
    g = gpd.read_file('zip://' + os.path.join(RAW, 'census', f'cb_{year}_us_{level}_500k.zip'))
    g['state_fips'] = g.STATEFP.astype(str).str.zfill(2)
    if conus: g = g[~g.state_fips.isin(['02', '15', '60', '66', '69', '72', '78'])]
    return g.to_crs(5070)
