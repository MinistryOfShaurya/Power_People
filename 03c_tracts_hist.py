#!/usr/bin/env python3
"""
Tract tables for the 1990 and 2000 censuses and the ACS 2006-2010, with population, poverty rate, median household
income and share of people of colour.

Input: data_raw/census_hist, downloaded with "00_download.py hist". It holds the 1990 STF3A dBase files, the 2000 SF3
state files and the ACS 2006-2010 summary file. Tracts are summary level 140.

Each tract is located at its centre of population. A 1990 tract is located at the mean centre of the 2000 tracts that
it became, weighted by their 2000 population (us2kpop.txt).
The poverty rate is the share of people below the poverty line among those whose poverty status is known.
People of colour are all people except non-Hispanic white people.
Income is in USD of 1989, 1999 and 2010.

Output: data_processed/tracts_hist.parquet, with the columns year, geoid, state_fips, lat, lon, pop, poverty_rate,
    med_hh_income and nonwhite_share
"""
import glob, io, json, re, zipfile
import numpy as np, pandas as pd
from common import *

D = os.path.join(RAW, 'census_hist')


def dbf(path, keep, sumlev=None):
    """Read the columns `keep` of a dBase III file as text. If sumlev is given, keep only the records of that summary level."""
    b = open(path, 'rb').read()
    # Number of records, length of the header and length of one record.
    n, hl, rl = int.from_bytes(b[4:8], 'little'), int.from_bytes(b[8:10], 'little'), int.from_bytes(b[10:12], 'little')
    # The header has 32 bytes for each field. They give its name and its width.
    fields, pos = {}, 1
    for i in range(32, hl - 1, 32):
        if b[i] == 0x0D: break
        name = b[i:i + 11].split(b'\0')[0].decode('ascii').strip(); w = b[i + 16]
        fields[name] = (pos, w); pos += w
    rec = pd.Series(np.frombuffer(b[hl:hl + n * rl], dtype=f'S{rl}'))
    del b
    col = lambda r, name: r.str[fields[name][0]:sum(fields[name])].str.decode('latin-1').str.strip()
    if sumlev: rec = rec[col(rec, 'SUMLEV') == sumlev]
    return pd.DataFrame({name: col(rec, name) for name in keep if name in fields}).reset_index(drop=True)


def tract_code(s):
    # Write the tract number (TRACTBNA) as four digits followed by a two-digit suffix.
    s = s.str.replace(' ', '', regex=False)
    has = s.str.contains('.', regex=False)
    base = np.where(has, s.str.split('.').str[0], s.str[:4]); suf = np.where(has, s.str.split('.').str[1], s.str[4:6])
    return pd.Series(base, index=s.index).str.zfill(4) + pd.Series(suf, index=s.index).str.ljust(2, '0')


def stf3a():
    """Read the 1990 tracts and block numbering areas (summary level 140) from STF3A segments 01, 14 and 22."""
    ID = ['SUMLEV', 'STATEFP', 'CNTY', 'TRACTBNA']
    P12 = [f'P012{i:04d}' for i in range(1, 11)]                  # Hispanic origin by race (cell 1 is non-Hispanic white)
    P117 = [f'P117{i:04d}' for i in range(1, 25)]                 # poverty status in 1989 by age (cells 13-24 are below the poverty line)
    parts = []
    # One CD can hold several states.
    for f01 in sorted(glob.glob(os.path.join(D, 'stf3a', 'CD90_3A_*', 'stf301??.dbf'))):
        f14, f22 = f01.replace('stf301', 'stf314'), f01.replace('stf301', 'stf322')
        a = dbf(f01, ID + P12, '140'); b = dbf(f14, ID + ['P080A001'], '140'); c = dbf(f22, ID + P117, '140')
        parts.append(a.merge(b, on=ID).merge(c, on=ID))
    t = pd.concat(parts, ignore_index=True)
    t['geoid'] = t.STATEFP.str.zfill(2) + t.CNTY.str.zfill(3) + tract_code(t.TRACTBNA)
    t = t.drop_duplicates('geoid')
    num = lambda ks: t[ks].apply(pd.to_numeric, errors='coerce')
    return pd.DataFrame({'geoid': t.geoid, 'pop': num(P12).sum(axis=1), 'pov_universe': num(P117).sum(axis=1), 'pov_below': num(P117[12:]).sum(axis=1),
                         'med_hh_income': num(['P080A001']).iloc[:, 0], 'white_nh': num(['P0120001']).iloc[:, 0]})


def sf3_2000():
    """Read the 2000 tracts (summary level 140) from SF3 files 00001 (table P7), 00006 (P53) and 00007 (P87).
    The files have no column names. The position of each cell follows the order of the tables and cells in the variable list."""
    v = json.load(open(os.path.join(D, 'variables_2000.json')))['variables']
    # For each file: first table, last table, expected number of cells, and the cells to read.
    files = {'00001': (1, 14, 248, ['P007001', 'P007003']), '00006': (51, 67, 250, ['P053001']), '00007': (68, 91, 213, ['P087001', 'P087002'])}
    cols = {}
    for f, (a, b, n, want) in files.items():
        ks = sorted((k for k in v if re.fullmatch(r'P\d{3}[A-Z]?\d{3}', k) and a <= int(k[1:4]) <= b),
                    key=lambda k: (int(k[1:4]), k[4:-3], int(k[-3:])))
        if len(ks) != n: raise RuntimeError(f'SF3 file {f}: {len(ks)} cells in the variable list, {n} expected')
        # Five fields come before the cells: FILEID, STUSAB, CHARITER, CIFSN and LOGRECNO.
        cols[f] = {k: 5 + ks.index(k) for k in want}
    parts = []
    for g in sorted(glob.glob(os.path.join(D, 'sf3_2000', '??geo_uf3.zip'))):
        st = os.path.basename(g)[:2]
        with zipfile.ZipFile(g) as z:
            lines = io.TextIOWrapper(z.open(z.namelist()[0]), encoding='latin-1')
            geo = pd.DataFrame([(l[18:25], l[29:31] + l[31:34] + l[55:61]) for l in lines if l[8:11] == '140' and l[11:13] == '00'],
                               columns=['logrecno', 'geoid'])
        for f, c in cols.items():
            with zipfile.ZipFile(os.path.join(D, 'sf3_2000', f'{st}{f}_uf3.zip')) as z:
                t = pd.read_csv(z.open(z.namelist()[0]), header=None, dtype=str, usecols=[4] + list(c.values()))
            t = t.rename(columns={4: 'logrecno', **{p: k for k, p in c.items()}})
            geo = geo.merge(t, on='logrecno', how='left')
        parts.append(geo)
    t = pd.concat(parts, ignore_index=True)
    n = lambda c: pd.to_numeric(t[c], errors='coerce')
    return pd.DataFrame({'geoid': t.geoid, 'pop': n('P007001'), 'pov_universe': n('P087001'), 'pov_below': n('P087002'),
                         'med_hh_income': n('P053001'), 'white_nh': n('P007003')})


def acs2010():
    """Read the ACS 2006-2010 tracts (summary level 140) from the state summary files.
    The lookup file gives the position of each column."""
    L = pd.read_csv(os.path.join(D, 'acs2010', 'Sequence_Number_and_Table_Number_Lookup.txt'), dtype=str, encoding='latin-1')
    L.columns = [c.strip() for c in L.columns]
    want = {'B03002': [1, 3], 'B17001': [1, 2], 'B19013': [1]}
    seqs = {}
    for tab, cells in want.items():
        r = L[L['Table ID'].str.strip() == tab]
        seq, start = int(r['Sequence Number'].dropna().iloc[0]), int(r['Start Position'].dropna().iloc[0])
        lines = pd.to_numeric(r['Line Number'], errors='coerce').dropna()
        lines = sorted(int(x) for x in lines if x == int(x))
        ncell = int(re.match(r'\s*(\d+)', r['Total Cells in Table'].dropna().iloc[0]).group(1))
        if lines != list(range(1, ncell + 1)): raise RuntimeError(f'{tab}: line numbers do not run from 1 to {ncell}')
        for k in cells: seqs.setdefault(seq, {})[f'{tab}_{k:03d}'] = start - 1 + k - 1   # six fields come before the cells
    parts = []
    for g in sorted(glob.glob(os.path.join(D, 'acs2010', 'g20105??.txt'))):
        st = os.path.basename(g)[6:8]; rows = []
        for l in open(g, encoding='latin-1'):
            m, gid = re.match(r'ACSSF\s*[A-Za-z]{2}(\d{3})(\d{2})(\d{7})', l), re.search(r'14000US(\d{11})', l)
            if m and m.group(1) == '140' and m.group(2) == '00' and gid: rows.append((m.group(3), gid.group(1)))
        geo = pd.DataFrame(rows, columns=['logrecno', 'geoid'])
        for seq, c in seqs.items():
            with zipfile.ZipFile(os.path.join(D, 'acs2010', f'20105{st}{seq:04d}000.zip')) as z:
                name = [x for x in z.namelist() if os.path.basename(x).lower().startswith('e')][0]
                t = pd.read_csv(z.open(name), header=None, dtype=str, usecols=[5] + list(c.values()))
            t = t.rename(columns={5: 'logrecno', **{p: k for k, p in c.items()}})
            geo = geo.merge(t, on='logrecno', how='left')
        parts.append(geo)
    t = pd.concat(parts, ignore_index=True)
    n = lambda c: pd.to_numeric(t[c], errors='coerce')
    return pd.DataFrame({'geoid': t.geoid, 'pop': n('B03002_001'), 'pov_universe': n('B17001_001'), 'pov_below': n('B17001_002'),
                         'med_hh_income': n('B19013_001'), 'white_nh': n('B03002_003')})


def centres_2000():
    """Read the 2000 centres of population of the tracts."""
    c = pd.read_csv(os.path.join(D, 'tract_pop_2000.txt'), header=None, dtype=str, encoding='latin-1')
    if not c.iloc[0, 0].strip().isdigit(): c = c.iloc[1:]
    c = c.iloc[:, :6]; c.columns = ['st', 'co', 'tr', 'p', 'lat', 'lon']
    c = pd.DataFrame({'geoid': c.st.str.strip().str.zfill(2) + c.co.str.strip().str.zfill(3) + c.tr.str.strip().str.zfill(6),
                      'lat': pd.to_numeric(c.lat, errors='coerce'), 'lon': pd.to_numeric(c.lon, errors='coerce')})
    return c.dropna()                                     # tracts without residents have no centre


def centres_2010():
    """Read the 2010 centres of population of the tracts."""
    c = pd.read_csv(os.path.join(D, 'CenPop2010_Mean_TR.txt'), dtype=str, encoding='utf-8-sig')
    c.columns = [x.strip().upper() for x in c.columns]
    return pd.DataFrame({'geoid': c.STATEFP.str.zfill(2) + c.COUNTYFP.str.zfill(3) + c.TRACTCE.str.zfill(6),
                         'lat': pd.to_numeric(c.LATITUDE), 'lon': pd.to_numeric(c.LONGITUDE)})


def centres_1990(c2000):
    """Calculate a centre for each 1990 tract from the centres of the 2000 tracts that it became.
    The weights are the 2000 population, or the land area if none of those tracts has residents."""
    rows = []
    with open(os.path.join(D, 'us2kpop.txt'), encoding='latin-1') as f:
        for line in f:
            if len(line) < 60: continue
            g90 = line[0:2] + line[2:5] + (line[5:9].strip().zfill(4) + (line[9:11].strip() or '00').zfill(2))
            g00 = line[25:27] + line[27:30] + (line[30:34].strip().zfill(4) + (line[34:36].strip() or '00').zfill(2))
            rows.append((g90, g00, float(line[50:59] or 0), float(line[59:73] or 0)))
    r = pd.DataFrame(rows, columns=['g90', 'geoid', 'pop', 'area']).merge(c2000, on='geoid', how='inner')
    r['w'] = np.where(r.groupby('g90')['pop'].transform('sum') > 0, r['pop'], r['area'])
    r = r[r.w > 0]
    g = r.assign(wlat=r.lat * r.w, wlon=r.lon * r.w).groupby('g90')[['wlat', 'wlon', 'w']].sum()
    return pd.DataFrame({'geoid': g.index, 'lat': (g.wlat / g.w).to_numpy(), 'lon': (g.wlon / g.w).to_numpy()})


c00 = centres_2000()
parts = []
for y, tab, cen in [(1990, stf3a(), centres_1990(c00)), (2000, sf3_2000(), c00), (2010, acs2010(), centres_2010())]:
    d = tab.merge(cen, on='geoid', how='left')
    d['med_hh_income'] = d.med_hh_income.where(d.med_hh_income > 0)
    d['poverty_rate'] = (d.pov_below / d.pov_universe).where(d.pov_universe > 0)
    d['nonwhite_share'] = (1 - d.white_nh / d['pop']).where(d['pop'] > 0)
    d['year'] = y; d['state_fips'] = d.geoid.str[:2]
    print(f"{y}: {len(d)} tracts, {d['pop'].sum() / 1e6:.1f} million people, placed {d.lat.notna().mean():.1%} of tracts and "
          f"{d.loc[d.lat.notna(), 'pop'].sum() / d['pop'].sum():.1%} of people; poverty {wmean(d.poverty_rate, d.pov_universe):.3f}")
    parts.append(d[['year', 'geoid', 'state_fips', 'lat', 'lon', 'pop', 'poverty_rate', 'med_hh_income', 'nonwhite_share']])
pd.concat(parts, ignore_index=True).to_parquet(os.path.join(PROC, 'tracts_hist.parquet'), index=False)
