#!/usr/bin/env python3
"""
Compare the day-ahead price at generator nodes with the price of the load zone in NYISO, ISO-NE and MISO.

The node names that plants report to EIA are matched to the market files. Hourly prices are averaged over each of the
years 2022 and 2023.
The load zone is the NYISO zone, the ISO-NE load zone (for Massachusetts, the mean of its three zones), or the MISO load
zones of the plant's local balancing area.
The gap is the node price minus the zone price, and every hour has equal weight. Plants are weighted by capacity and, as
a second measure, by net generation in 2022 (EIA-923).
Plants that report a node but could not be matched are compared with the matched plants.

Output:
    data_processed/node_prices.csv       mean price and number of hours for each market, node and year
    results/node_basis_plants.csv        node price, zone price and gap for each plant and year
    results/node_basis_summary.csv       gap by market, by year and by fuel group
    results/node_basis_households.csv    gap at the nearest matched plant for households within 5 km, and its effect on their bills
    results/node_match.csv               plants of 25 MW or more in the three markets, by whether a node is reported and matched
"""
import glob, io, zipfile
import numpy as np, pandas as pd
from common import *

W = os.path.join(RAW, 'wholesale')
norm = lambda s: s.astype(str).str.upper().str.replace(r'\s+', '', regex=True)


def add(acc, d, key):
    """Add the sum and the number of the prices in d for each key to the running list."""
    g = d.groupby(key).agg(s=('lmp', 'sum'), n=('lmp', 'size'))
    acc.append(g)


def close(acc, **tag):
    """Combine the partial sums and return the mean price and the number of hours for each key."""
    g = pd.concat(acc).groupby(level=list(range(pd.concat(acc).index.nlevels))).sum()
    g['lmp'] = g.s / g.n
    return g.reset_index().rename(columns={'n': 'hours'}).drop(columns='s').assign(**tag)


def nyiso():
    """Read the NYISO prices at generators and zones."""
    out = []
    for kind in ('gen', 'zone'):
        acc = []
        for f in sorted(glob.glob(os.path.join(W, 'nyiso', f'*damlbmp_{kind}_csv.zip'))):
            with zipfile.ZipFile(f) as z:
                for n in z.namelist():
                    d = pd.read_csv(z.open(n), usecols=[0, 1, 2, 3]); d.columns = ['time', 'name', 'node', 'lmp']
                    d['year'] = int(n[:4]); add(acc, d, ['year', 'node', 'name'])
        if acc: out.append(close(acc, market='NYISO', type=kind))
    return out


def isone():
    """Read the ISO-NE prices at nodes, load zones and hubs."""
    acc = []
    for f in sorted(glob.glob(os.path.join(W, 'isone', 'WW_DALMP_ISO_*.csv'))):
        d = pd.read_csv(f, skiprows=6, header=None, usecols=[0, 3, 4, 5, 6], names=['r', 'node', 'name', 'type', 'lmp'], dtype={'node': str})
        d = d[d.r == 'D']; d['year'] = int(os.path.basename(f)[13:17]); d['lmp'] = pd.to_numeric(d.lmp, errors='coerce')
        add(acc, d, ['year', 'node', 'name', 'type'])
    if not acc: return []
    g = close(acc, market='ISO-NE')
    g['type'] = g.type.map({'NETWORK NODE': 'gen', 'LOAD ZONE': 'zone', 'HUB': 'hub'}).fillna('other')
    return [g]


def miso():
    """Read the MISO prices at nodes, load zones and hubs from the monthly and the daily files."""
    acc = []

    def one(src, name):
        d = pd.read_csv(src, skiprows=4)
        d = d[d.Value == 'LMP']; he = [c for c in d.columns if c.startswith('HE')]
        d = pd.DataFrame({'node': d.Node, 'type': d.Type, 's': d[he].sum(axis=1), 'n': d[he].notna().sum(axis=1), 'year': int(name[:4])})
        acc.append(d.groupby(['year', 'node', 'type'])[['s', 'n']].sum())
    for f in sorted(glob.glob(os.path.join(W, 'miso', '*_da_expost_lmp_csv.zip'))):
        with zipfile.ZipFile(f) as z:
            for n in z.namelist(): one(z.open(n), os.path.basename(n))
    for f in sorted(glob.glob(os.path.join(W, 'miso', '*_da_expost_lmp.csv'))): one(f, os.path.basename(f))
    if not acc: return []
    g = pd.concat(acc).groupby(level=[0, 1, 2]).sum(); g['lmp'] = g.s / g.n
    g = g.reset_index().rename(columns={'n': 'hours'}).drop(columns='s').assign(market='MISO')
    g['name'] = g.node; g['type'] = g.type.map({'Gennode': 'gen', 'Loadzone': 'zone', 'Hub': 'hub'}).fillna('other')
    return [g]


# Use the saved table of mean prices if it exists. Run the script with --again to build it again from the raw
# files.
f = os.path.join(PROC, 'node_prices.csv')
if not os.path.exists(f) or '--again' in sys.argv:
    N = pd.concat(nyiso() + isone() + miso(), ignore_index=True)[['market', 'year', 'node', 'name', 'type', 'lmp', 'hours']]
    N['lmp'] = N.lmp.round(4); N.to_csv(f, index=False)
N = pd.read_csv(f, dtype={'node': str})
# Keep the nodes that have a price for at least 90% of the hours of the year.
N = N[N.hours >= 0.9 * N.groupby(['market', 'year']).hours.transform('max')]
print(N.groupby(['market', 'year', 'type']).size().unstack().fillna(0).astype(int))

# Match the plants to the nodes.
P = pd.read_csv(os.path.join(PROC, 'plants.csv'), dtype={'node': str})
P = P[P.node.notna() & P.ba.isin(['NYIS', 'ISNE', 'MISO'])].copy(); P['key'] = norm(P.node)
rows = []
for y in sorted(N.year.unique()):
    n = N[N.year == y]
    # NYISO: the node is the generator number, and the zone comes from the list of generators.
    g = n[(n.market == 'NYISO') & (n.type == 'gen')]; z = n[(n.market == 'NYISO') & (n.type == 'zone')].set_index('name').lmp
    G = pd.read_csv(os.path.join(W, 'nyiso', 'generator.csv'), dtype={'Generator PTID': str}).drop_duplicates('Generator PTID').set_index('Generator PTID').Zone
    p = P[P.ba == 'NYIS'].merge(g[['node', 'lmp']].drop_duplicates('node'), left_on='key', right_on='node', suffixes=('', '_n'))
    p['zone'] = p.key.map(G); p['ref'] = p.zone.map(z)
    rows.append(p.assign(market='NYISO', year=y))
    # ISO-NE: the node is matched by number, or by name if the number is not found. The load zone is set by
    # the state.
    g = n[(n.market == 'ISO-NE') & (n.type == 'gen')].copy(); g['k2'] = norm(g.name)
    z = n[(n.market == 'ISO-NE') & (n.type == 'zone')].set_index('node').lmp
    ZS = {'ME': ['4001'], 'NH': ['4002'], 'VT': ['4003'], 'CT': ['4004'], 'RI': ['4005'], 'MA': ['4006', '4007', '4008']}
    p = P[P.ba == 'ISNE']
    a = p.merge(g[['node', 'lmp']].drop_duplicates('node'), left_on='key', right_on='node', suffixes=('', '_n'))
    b = p[~p.plant_id.isin(a.plant_id)].merge(g[['k2', 'lmp']].drop_duplicates('k2'), left_on='key', right_on='k2')
    p = pd.concat([a, b], ignore_index=True)
    p['zone'] = p.state; p['ref'] = p.state.map({s: z.reindex(v).mean() for s, v in ZS.items()})
    rows.append(p.assign(market='ISO-NE', year=y))
    # MISO: the node is matched by name. The reference is the mean of the load zones that share the first part
    # of the name (the local balancing area). If there are none, it is the mean of all MISO load zones.
    g = n[(n.market == 'MISO') & (n.type == 'gen')].copy(); g['k2'] = norm(g.node)
    z = n[(n.market == 'MISO') & (n.type == 'zone')].copy(); z['area'] = z.node.str.split('.').str[0]
    za = z.groupby('area').lmp.mean()
    p = P[P.ba == 'MISO'].merge(g[['k2', 'lmp']].drop_duplicates('k2'), left_on='key', right_on='k2')
    p['zone'] = p.key.str.split('.').str[0]; p['ref'] = p.zone.map(za).fillna(z.lmp.mean())
    rows.append(p.assign(market='MISO', year=y))
B = pd.concat(rows, ignore_index=True).dropna(subset=['lmp', 'ref'])
B['gap'] = B.lmp - B.ref                                          # USD per MWh, node price minus zone price
B = B[['market', 'year', 'plant_id', 'plant_name', 'state', 'cap_mw', 'net_gen_mwh', 'main_group', 'main_fuel', 'owner_type', 'node', 'zone', 'lmp', 'ref', 'gap', 'lat', 'lon']]
B.to_csv(os.path.join(OUT, 'node_basis_plants.csv'), index=False)

# Summary of the gaps.
t = pd.read_parquet(os.path.join(PROC, 'tracts.parquet'), columns=['geoid', 'hh', 'lat', 'lon', 'res_use', 'res_price', 'bill_acs'])
def stats(d, **tag):
    """Return the size of a group of plants and the distribution of its price gap, weighted by capacity."""
    w = d.cap_mw
    return {**tag, 'plants': d.plant_id.nunique(), 'capacity_gw': d.drop_duplicates('plant_id').cap_mw.sum() / 1e3, 'node_price': wmean(d.lmp, w), 'zone_price': wmean(d.ref, w),
            'gap_mean': wmean(d.gap, w), 'gap_p10': wquant(d.gap, w, 0.1), 'gap_median': wquant(d.gap, w, 0.5), 'gap_p90': wquant(d.gap, w, 0.9),
            'capacity_share_below_zone': w[d.gap < 0].sum() / w.sum(), 'capacity_share_gap_beyond_5usd': w[d.gap.abs() > 5].sum() / w.sum(),
            'gap_mean_generation_weighted': wmean(d.gap, d.net_gen_mwh.clip(lower=0)), 'gap_mean_unweighted': d.gap.mean(),
            'generation_twh': d.drop_duplicates('plant_id').net_gen_mwh.clip(lower=0).sum() / 1e6}
rows = [stats(B, market='all', group='all', year='both')]
for y, d in B.groupby('year'): rows.append(stats(d, market='all', group='all', year=y))
for m, d in B.groupby('market'): rows.append(stats(d, market=m, group='all', year='both'))
for k, d in B.groupby('main_group'): rows.append(stats(d, market='all', group=k, year='both'))
S = pd.DataFrame(rows)
# Households within 5 km of a matched plant: gap of the nearest plant multiplied by the household's
# electricity use.
b = B.groupby('plant_id').agg(gap=('gap', 'mean'), lat=('lat', 'first'), lon=('lon', 'first'), cap_mw=('cap_mw', 'first')).reset_index()
b = b[b.cap_mw >= 25]
d, i = nearest_km(tree(b.lat, b.lon), t.lat, t.lon)
t['d'] = d[:, 0]; t['gap'] = b.gap.to_numpy()[i[:, 0]]
h = t[(t.d <= 5) & t.res_use.notna()].copy(); h['change_usd'] = h.gap * h.res_use        # USD per year
H = pd.DataFrame([{'households_million': h.hh.sum() / 1e6, 'gap_mean_usd_mwh': wmean(h.gap, h.hh), 'bill_change_mean_usd': wmean(h.change_usd, h.hh),
                   'bill_change_p10_usd': wquant(h.change_usd, h.hh, 0.1), 'bill_change_median_usd': wquant(h.change_usd, h.hh, 0.5),
                   'bill_change_p90_usd': wquant(h.change_usd, h.hh, 0.9), 'share_who_would_pay_less': h.hh[h.change_usd < 0].sum() / h.hh.sum(),
                   'change_over_utility_bill_pct_mean': wmean(100 * h.change_usd / (10 * h.res_price * h.res_use), h.hh),
                   'share_with_change_under_25usd': h.hh[h.change_usd.abs() < 25].sum() / h.hh.sum()}])
S.to_csv(os.path.join(OUT, 'node_basis_summary.csv'), index=False)

# Matched and unmatched plants in the three markets.
A = pd.read_csv(os.path.join(PROC, 'plants.csv'), dtype={'node': str}); A = A[A.ba.isin(['NYIS', 'ISNE', 'MISO']) & (A.cap_mw >= 25)].copy()
A['status'] = np.where(A.plant_id.isin(B.plant_id), 'matched', np.where(A.node.notna(), 'node reported, not matched', 'no node reported'))
tp = tree(t.lat, t.lon); A['hh_5km'] = radius_sum(tp, t.hh, A.lat, A.lon, 5)
rows = []
for (m, st), d in list(A.groupby(['ba', 'status'])) + [(('all', k), d) for k, d in A.groupby('status')]:
    g = d.net_gen_mwh.clip(lower=0)
    rows.append({'ba': m, 'status': st, 'plants': len(d), 'capacity_gw': d.cap_mw.sum() / 1e3, 'generation_twh': g.sum() / 1e6,
                 'capacity_factor': g.sum() / (8760 * d.cap_mw.sum()), 'median_mw': d.cap_mw.median(), 'households_within_5km_per_plant': d.hh_5km.mean(),
                 **{f'capacity_share_{k}': d.cap_mw[d.main_group == k].sum() / d.cap_mw.sum() for k in ['fossil', 'nuclear', 'hydro', 'wind', 'solar']},
                 'capacity_share_independent_producers': d.cap_mw[d.owner_type == 'ipp'].sum() / d.cap_mw.sum()})
pd.DataFrame(rows).to_csv(os.path.join(OUT, 'node_match.csv'), index=False)
H.to_csv(os.path.join(OUT, 'node_basis_households.csv'), index=False)
print(S.round(2).to_string(index=False)); print(H.round(2).T.to_string())
