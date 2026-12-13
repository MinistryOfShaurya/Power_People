#!/usr/bin/env python3
"""
Maps for the supplement, drawn from the processed tables and the result tables

    fig10_price_map    residential price of the utilities that serve each tract, 2022
    fig11_tax_map      capacity per resident and property tax per resident, county by county
    fig12_node_map     day-ahead price at the plant's node minus the price of its load zone, 2022-2023
    fig13_credit_map   a credit of 25% of the bill within 5 km of a plant: who receives it and the surcharge on everyone else of the same utility

Contiguous states in the Albers equal-area projection (EPSG:5070). Classes are fixed by hand and shown in each legend.
"""
import numpy as np, pandas as pd
import geopandas as gpd
from common import *
from figstyle import *

ST = boundaries('state')
NONE = '#E6E6E6'


def ramp(name, n, lo=0.15, hi=0.95):
    return [matplotlib.colors.to_hex(c) for c in plt.get_cmap(name)(np.linspace(lo, hi, n))]


def shade(v, breaks, colors, missing='white'):
    """Colour of each value: class 0 below breaks[0], class i between breaks[i-1] and breaks[i], the last class at or above breaks[-1]."""
    v = np.asarray(v, float); c = np.array(colors, dtype=object)[np.digitize(np.nan_to_num(v, nan=-np.inf), breaks)]
    return np.where(np.isnan(v), missing, c)


def labels(breaks, unit='', fmt='{:,g}', sep='-'):
    f = lambda x: fmt.format(x).replace('-', '\u2212')
    return [f'Under {f(breaks[0])}{unit}'] + [f'{f(a)}{sep}{f(b)}{unit}' for a, b in zip(breaks[:-1], breaks[1:])] + [f'{f(breaks[-1])}{unit} or more']


def base(ax, color='#F0F0F0'):
    ST.plot(ax=ax, color=color, edgecolor='white', lw=0.4); ax.set_axis_off()


T = pd.read_parquet(os.path.join(PROC, 'tracts.parquet'), columns=['geoid', 'state_fips', 'hh', 'res_price', 'bill_acs', 'elec_charged_hh', 'utility_id_eia', 'd25'])
TR = boundaries('tract')[['GEOID', 'geometry']].merge(T, left_on='GEOID', right_on='geoid', how='left')
Pl = pd.read_csv(os.path.join(PROC, 'plants.csv')); Pl = Pl[(Pl.cap_mw >= 25) & ~Pl.state.isin(CONUS_DROP)]
pts = gpd.GeoDataFrame(Pl, geometry=gpd.points_from_xy(Pl.lon, Pl.lat), crs=4326).to_crs(5070)

# ---- 10. price of each tract ----
br = [11, 13, 15, 18, 22, 28]; cols = ramp('YlGnBu', len(br) + 1)
fig, a = plt.subplots(figsize=(W2, 125 * MM))
TR.plot(ax=a, color=shade(TR.res_price, br, cols), edgecolor='none', lw=0)
ST.boundary.plot(ax=a, color='white', lw=0.5)
a.scatter(pts.geometry.x, pts.geometry.y, s=0.25, color=INK, lw=0, label='Plant of 25 MW or more')
a.set_axis_off(); scalebar(a)
classes(a, cols + ['white'], labels(br) + ['No price'], title='Residential price of the tract\'s utilities (cents per kWh)', y=0.0)
save(fig, 'fig10_price_map')

# ---- 11. capacity and property tax of each county ----
C = pd.read_csv(os.path.join(PROC, 'county_finance.csv'), dtype={'fips': str}); C['fips'] = C.fips.str.zfill(5)
CO = boundaries('county')[['GEOID', 'geometry']].merge(C[['fips', 'kw_all', 'ptax_pc']], left_on='GEOID', right_on='fips', how='left')
fig, axs = plt.subplots(1, 2, figsize=(W2, 70 * MM), gridspec_kw={'wspace': 0.04})
kb = [1e-9, 1, 5, 20]; kc = [NONE] + ramp('Purples', 4, 0.35, 0.95)
CO.plot(ax=axs[0], color=shade(CO.kw_all, kb, kc), edgecolor='none', lw=0)
classes(axs[0], kc + ['white'], ['No plant', 'Under 1', '1-5', '5-20', '20 or more', 'No data'], title='Capacity per resident (kW)', y=0.02)
tb = [600, 1000, 1500, 2000, 3000]; tc = ramp('Greens', len(tb) + 1)
CO.plot(ax=axs[1], color=shade(CO.ptax_pc, tb, tc), edgecolor='none', lw=0)
classes(axs[1], tc + ['white'], labels(tb) + ['No data'], title='Property tax per resident (USD)', y=0.02, ncol=4)
for a, let in zip(axs, 'ab'):
    ST.boundary.plot(ax=a, color='white', lw=0.4); a.set_axis_off(); letter(a, let, x=0.0, y=0.98)
scalebar(axs[0])
save(fig, 'fig11_tax_map')

# ---- 12. node prices ----
N = pd.read_csv(os.path.join(OUT, 'node_basis_plants.csv'))
N = N.groupby(['market', 'plant_id']).agg(gap=('gap', 'mean'), cap_mw=('cap_mw', 'first'), lat=('lat', 'first'), lon=('lon', 'first')).reset_index()
N = gpd.GeoDataFrame(N, geometry=gpd.points_from_xy(N.lon, N.lat), crs=4326).to_crs(5070).sort_values('cap_mw', ascending=False)
gb = [-10, -3, -1, 1, 3, 10]; gc = ramp('RdBu_r', len(gb) + 1, 0.05, 0.95)
fig = plt.figure(figsize=(W2, 95 * MM)); gs = fig.add_gridspec(2, 2, width_ratios=[1.5, 1], wspace=0.05, hspace=0.12)
for (m, let), sl in zip([('MISO', 'a'), ('NYISO', 'b'), ('ISO-NE', 'c')], [gs[:, 0], gs[0, 1], gs[1, 1]]):
    a = fig.add_subplot(sl); d = N[N.market == m]; base(a)
    a.scatter(d.geometry.x, d.geometry.y, s=1.5 + d.cap_mw / 60, c=shade(d.gap, gb, gc), edgecolor=INK, lw=0.15)
    x0, y0, x1, y1 = d.total_bounds; px, py = 0.08 * (x1 - x0), 0.08 * (y1 - y0)
    a.set_xlim(x0 - px, x1 + px); a.set_ylim(y0 - py, y1 + py); a.set_aspect('equal')
    letter(a, let, x=0.0, y=0.98); a.annotate(m, xy=(0.0, 0.98), xycoords='axes fraction', xytext=(9, 0), textcoords='offset points', fontsize=6.5, va='bottom', ha='left')
    if m == 'MISO':
        scalebar(a, km=200)
        classes(a, gc, labels(gb, sep=' to '), title='Node price minus load-zone price (USD per MWh)', y=0.0, ncol=4)
save(fig, 'fig12_node_map')

# ---- 13. a credit within 5 km, paid by the other households of the same utility ----
t = T[(T.hh > 0) & T.bill_acs.notna()].copy()
t['payers'] = t.elec_charged_hh.fillna(t.hh).clip(upper=t.hh); t['bill_total'] = t.bill_acs * t.payers
e = t.d25 <= 5
t['cost'] = 0.25 * t.bill_total.where(e, 0); t['rest'] = t.bill_total.where(~e, 0)
g = t.groupby(['utility_id_eia', 'state_fips'])[['cost', 'rest']].transform('sum')
t['surcharge'] = (100 * g.cost / g.rest).replace([np.inf, -np.inf], np.nan).where(~e)
sb = [1e-9, 1, 2.5, 5, 10]; sc = [NONE] + ramp('Oranges', 4, 0.3, 0.9) + ['#7F2010']
colour = pd.Series(shade(t.surcharge, sb, sc), index=t.index).where(~e, CONTRAST)
TR['colour'] = TR.geoid.map(pd.Series(colour.values, index=t.geoid)).fillna('white')
fig, a = plt.subplots(figsize=(W2, 125 * MM))
TR.plot(ax=a, color=TR.colour, edgecolor='none', lw=0)
ST.boundary.plot(ax=a, color='white', lw=0.5); a.set_axis_off(); scalebar(a)
classes(a, [CONTRAST] + sc + ['white'], ['Receives the credit', 'No surcharge'] + labels([1, 2.5, 5, 10], unit='%') + ['No data'],
        title='Surcharge on the bills of the other households of the same utility', y=0.0, ncol=4)
save(fig, 'fig13_credit_map')
o = t.surcharge.notna() & (t.surcharge > 0)
print('mean surcharge on households that pay for somebody, %:', round(wmean(t.surcharge[o], t.hh[o]), 3))
print('maps written to', FIG)
