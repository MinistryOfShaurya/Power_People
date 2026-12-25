#!/usr/bin/env python3
"""
Draw the figures from the result tables.

Main text:
    fig01_capacity_by_county      share of capacity and generation held by the counties with the most capacity per resident, 1990 and 2024
    fig02_residents_by_distance   plants, residents within 5 km by county, and residents by distance band and technology
    fig03_siting_since_1985       capacity opened since 1985, residents near new plants per GW, and poverty and people of colour by census
    fig04_price_by_distance       utility price by distance band, by specification, by ownership type within states and counties, and by year
    fig05_bills_and_burden        reported bills by distance band, and electricity burden by income
    fig06_plant_openings          price of utilities by generation hosted, and price of the host utility around plant openings
    fig07_bill_credit             households within the radius of a credit, the surcharge, and the credit paid by a levy
Supplement:
    figS1_state_maps              price and poverty differences near plants, by state
    figS2_price_by_state_and_year price within 5 km and beyond 25 km, by state and by year
    figS3_property_tax_and_air    property tax of host counties, and air quality by distance band
    figS4_node_prices             node price minus load zone price
    figS9_counties_over_time      residents of the counties that hold 25, 50 and 75% of capacity, and density and poverty of the counties that
                                  received new capacity
Figures S5 to S8 are drawn by 16_maps.py.
Differences in log outcomes are in log points (100 times the log difference). Intervals are 95%. Standard errors are clustered by state,
except in the event study (Figure 6), where they are clustered by utility.
"""
import numpy as np, pandas as pd
import geopandas as gpd
from common import *
from figstyle import *

# Read one table from results/.
R = lambda f: pd.read_csv(os.path.join(OUT, f + '.csv'))
ABBR = {'01': 'AL', '02': 'AK', '04': 'AZ', '05': 'AR', '06': 'CA', '08': 'CO', '09': 'CT', '10': 'DE', '11': 'DC', '12': 'FL', '13': 'GA', '15': 'HI', '16': 'ID',
        '17': 'IL', '18': 'IN', '19': 'IA', '20': 'KS', '21': 'KY', '22': 'LA', '23': 'ME', '24': 'MD', '25': 'MA', '26': 'MI', '27': 'MN', '28': 'MS', '29': 'MO',
        '30': 'MT', '31': 'NE', '32': 'NV', '33': 'NH', '34': 'NJ', '35': 'NM', '36': 'NY', '37': 'NC', '38': 'ND', '39': 'OH', '40': 'OK', '41': 'OR', '42': 'PA',
        '44': 'RI', '45': 'SC', '46': 'SD', '47': 'TN', '48': 'TX', '49': 'UT', '50': 'VT', '51': 'VA', '53': 'WA', '54': 'WV', '55': 'WI', '56': 'WY'}
H25 = '25 MW or more'
LP = 'log points'                                      # unit of the differences in log outcomes
SHORT = ['0–2', '2–5', '5–10', '10–25', '>25']
GROUP_COLOR = {'fossil': '#6B6B6B', 'nuclear': PURPLE, 'hydro': CONTRAST, 'wind': TEAL, 'solar': OCHRE, 'storage': ACCENT, 'other': '#A8A8A8'}
# Colours for the share of households near a plant: none, under 10%, 10-25%, 25-50%, and 50% or more.
NEAR_SHADES = ['#E6E6E6', '#F6D5CB', '#EDA998', '#C8442C', '#7F2010']


def coefplot(ax, d, specs, labels, colors=None, unit=LP):
    """Draw the coefficients of the four distance bands with 95% intervals. Each specification has its own colour."""
    n = len(specs); x0 = np.arange(len(BAND_LABEL) - 1)
    for j, (s, lab) in enumerate(zip(specs, labels)):
        g = d[d.spec == s].set_index('band').reindex(BAND_LABEL[:-1])
        x = x0 + (j - (n - 1) / 2) * 0.8 / n; c = (colors or [INK, CONTRAST, ACCENT, TEAL, OCHRE, PURPLE])[j]
        ax.errorbar(x, g.coef, yerr=1.96 * g.se, fmt='o', color=c, ms=3, lw=0.8, capsize=0, label=lab)
    zero(ax); ax.set_xticks(x0); ax.set_xticklabels(SHORT[:-1]); ax.set_xlabel('Distance to the nearest plant (km)')
    ax.set_ylabel(f'Difference from beyond 25 km\n({unit})')


def bandbars(ax, values, ylabel, fmt='{:.1f}'):
    """Draw one bar for each distance band and write the value above it."""
    ax.bar(range(5), values, color=NEAR_FAR, width=0.7)
    for i, v in enumerate(values): ax.text(i, v, fmt.format(v), ha='center', va='bottom', fontsize=5.3)
    ax.set_xticks(range(5)); ax.set_xticklabels(SHORT, rotation=40); ax.set_ylabel(ylabel); ax.set_xlabel('Distance to the nearest plant (km)')


# Figure 1: capacity by county.
HC = R('host_concentration'); HL = R('host_lorenz'); HD = R('host_dynamics')
fig, a = plt.subplots(figsize=(W1, 70 * MM))
a.plot([0, 25], [0, 25], color=GREY, lw=0.5)
for m, y, c, ls, lab in [('capacity', 1990, GREY, '--', 'Capacity, 1990'), ('capacity', 2024, INK, '-', 'Capacity, 2024'), ('generation', 2024, ACCENT, ':', 'Generation, 2024')]:
    g = HL[(HL.measure == m) & (HL.year == y) & (HL.kind == 'all')]; a.plot(100 * g.people_share, 100 * g.share_held, color=c, ls=ls, label=lab)
# Mark the point where each curve reaches 40% of capacity. X40 stores the share of residents who live in those
# counties.
a.axhline(40, color=GREY, lw=0.5, ls=':'); X40 = {}
for y, c in [(1990, GREY), (2024, INK)]:
    g = HL[(HL.measure == 'capacity') & (HL.year == y) & (HL.kind == 'all')].sort_values('share_held')
    x40 = 100 * np.interp(0.4, g.share_held, g.people_share); print(f'residents of the counties holding 40% of capacity, {y}: {x40:.2f}%')
    a.plot([x40, x40], [0, 40], color=c, lw=0.6, ls=':'); a.plot(x40, 40, marker='o', ms=3, color=c); X40[y] = x40
a.text(4.2, 36, f'Counties holding 40% of capacity:\n{X40[1990]:.1f}% of residents in 1990, {X40[2024]:.1f}% in 2024', fontsize=5.8, va='top')
a.set_xlim(0, 25); a.set_ylim(0, 100); a.set_xlabel('Cumulative share of residents (%)'); a.set_ylabel('Cumulative share held (%)')
a.legend(loc='center right')
save(fig, 'fig01_capacity_by_county')

# Figure S9: counties over time.
fig, axs = plt.subplots(1, 3, figsize=(W2, 62 * MM), gridspec_kw={'wspace': 0.55, 'width_ratios': [1, 1.2, 1]})
a = axs[0]; k = HC[(HC.measure == 'capacity') & (HC.kind == 'all')].sort_values('year'); x = np.arange(len(k))
for q, c in [(75, CONTRAST), (50, INK), (25, ACCENT)]:
    v = 100 * k[f'people_share_holding_{q}pct']; a.plot(x, v, marker='o', color=c); a.text(x[-1] + 0.12, v.iat[-1], f'Counties holding\n{q}% of capacity', color=c, fontsize=5.8, va='center' if q > 25 else 'bottom')
a.set_xticks(x); a.set_xticklabels(k.year.astype(int), fontsize=5.5); a.set_xlim(-0.3, len(k) + 0.9); a.set_ylim(0, None)
a.set_ylabel('Share of residents (%)'); letter(a, 'a', x=-0.2, y=1.3)
a = axs[1]; o = HD[(HD.move == 'opened') & (HD.kind == 'all')].sort_values('window'); pp = HD[HD.move == 'people'].sort_values('window').iloc[-1]
DL = ['under 10 people per km2', '10 to 50', '50 to 200', '200 or more']; DC = ['#1F4E79', '#5289B5', '#9EC3DC', '#DDE8F1']
bottom = np.zeros(len(o) + 1)
for dl, c, lab in zip(DL, DC, ['Under 10', '10–50', '50–200', '200 or more']):
    v = 100 * np.r_[o['share_' + dl].to_numpy(), pp['share_' + dl]]; a.bar(range(len(v)), v, bottom=bottom, color=c, width=0.7, label=lab); bottom += v
a.axvline(len(o) - 0.5, color=GREY, lw=0.5, ls=':'); a.set_xticks(range(len(o) + 1)); a.set_xticklabels([w.replace('-', '–\n') for w in o.window] + ['Resi-\ndents'], fontsize=5.5)
a.set_ylim(0, 100); a.set_xlabel('Years of opening'); a.set_ylabel('Share of capacity opened (%)')
a.legend(title='Residents per km$^2$ of the county', title_fontsize=6, fontsize=5.8, ncol=2, loc='lower center', bbox_to_anchor=(0.5, 1.0), columnspacing=0.9, handlelength=1.0); letter(a, 'b', x=-0.2, y=1.3)
a = axs[2]
for kd, c, lab in [('all', INK, 'All capacity'), ('fossil', GROUP_COLOR['fossil'], 'Fossil'), ('wind', GROUP_COLOR['wind'], 'Wind'), ('solar', GROUP_COLOR['solar'], 'Solar')]:
    # Only periods with at least 1 GW of new capacity are drawn.
    g = HD[(HD.move == 'opened') & (HD.kind == kd) & (HD.gw >= 1)].set_index('window').reindex(o.window)
    a.plot(range(len(o)), g.poverty_minus_state, marker='o', color=c, lw=1.4 if kd == 'all' else 0.9, label=lab)
zero(a); a.set_xticks(range(len(o))); a.set_xticklabels([w.replace('-', '–\n') for w in o.window], fontsize=5.5); a.set_xlabel('Years of opening')
a.set_ylabel('County minus state poverty rate\n(points)'); a.legend(fontsize=5.8, ncol=2, loc='lower center', bbox_to_anchor=(0.5, 1.0)); letter(a, 'c', x=-0.2, y=1.3)
save(fig, 'figS9_counties_over_time')

# Figure 2: residents by distance.
B = R('band_profile')
ST = boundaries('state'); CO = boundaries('county')
Pl = pd.read_csv(os.path.join(PROC, 'plants.csv')); Pl = Pl[(Pl.cap_mw >= 25) & ~Pl.state.isin(CONUS_DROP)]
# Sort the plants by capacity so that small plants are drawn last and stay visible.
pts = gpd.GeoDataFrame(Pl, geometry=gpd.points_from_xy(Pl.lon, Pl.lat), crs=4326).to_crs(5070).sort_values('cap_mw', ascending=False)
T = pd.read_parquet(os.path.join(PROC, 'tracts.parquet'), columns=['geoid', 'county_fips_2020', 'hh', 'd25'])
BK = pd.read_parquet(os.path.join(PROC, 'tract_block_bands.parquet')).set_index('geoid')
# Households within 5 km of a plant in each tract, from census blocks. Tracts without a block match use the
# tract centre.
T['near'] = T.geoid.map(BK['d25_0-2 km'] + BK['d25_2-5 km']).fillna((T.d25 <= 5).astype(float)) * T.hh; g = T.groupby('county_fips_2020')[['near', 'hh']].sum()
CO['share'] = 100 * CO.GEOID.map(g.near / g.hh.where(g.hh > 0))
fig = plt.figure(figsize=(W2, 150 * MM))
top = fig.add_gridspec(1, 2, top=1.0, bottom=0.52, left=0.0, right=1.0, wspace=0.04)
gs = fig.add_gridspec(2, 4, top=0.40, bottom=0.0, width_ratios=[2.3, 0.25, 1, 1], hspace=0.9, wspace=0.55)
a = fig.add_subplot(top[0, 0]); ST.plot(ax=a, color='#F0F0F0', edgecolor='white', lw=0.4)
a.scatter(pts.geometry.x, pts.geometry.y, s=0.3 + pts.cap_mw / 150, c=pts.main_group.map(GROUP_COLOR).fillna(GREY), alpha=0.8, lw=0)
a.set_axis_off(); scalebar(a)
kinds = ['fossil', 'nuclear', 'hydro', 'wind', 'solar', 'storage', 'other']
hs = [plt.Line2D([], [], ls='', marker='o', ms=3, color=GROUP_COLOR[k], label=k.capitalize()) for k in kinds]
lg = a.legend(handles=hs, loc='upper center', bbox_to_anchor=(0.5, 0.02), ncol=7, fontsize=5.8, columnspacing=0.8, handletextpad=0.2); a.add_artist(lg)
hs = [plt.scatter([], [], s=0.3 + m / 150, color=GREY, lw=0, label=f'{m:,} MW') for m in (100, 500, 2000)]
a.legend(handles=hs, loc='upper center', bbox_to_anchor=(0.5, -0.06), ncol=3, fontsize=5.8, columnspacing=1.2, handletextpad=0.2); letter(a, 'a', x=0.0, y=0.98)
a = fig.add_subplot(top[0, 1])
k = np.select([CO.share.isna(), CO.share < 0.05, CO.share < 10, CO.share < 25, CO.share < 50], [0, 1, 2, 3, 4], 5)
CO.plot(ax=a, color=np.array(['white'] + NEAR_SHADES, dtype=object)[k], edgecolor='none', lw=0)
ST.boundary.plot(ax=a, color='white', lw=0.4); a.set_axis_off(); scalebar(a)
classes(a, NEAR_SHADES, ['None', 'Under 10%', '10–25%', '25–50%', '50% or more'], title='Households within 5 km of a plant', y=0.02)
letter(a, 'b', x=0.0, y=0.98)
ax = fig.add_subplot(gs[:, 0])
order = ['1 MW or more', H25, '100 MW or more', '500 MW or more', 'fossil', 'coal', 'gas', 'nuclear', 'hydro', 'wind', 'solar', 'operated by a utility', 'operated by an independent producer']
names = ['All plants, 1 MW or more', '25 MW or more', '100 MW or more', '500 MW or more', 'Fossil', 'Coal', 'Gas', 'Nuclear', 'Hydro', 'Wind', 'Solar', 'Operated by a utility',
         'Operated by an independent producer']
left = np.zeros(len(order))
for kk, c in zip(BAND_LABEL, NEAR_FAR):
    v = np.array([100 * B[(B.plants == p) & (B.band == kk)].people_share.iat[0] for p in order])
    ax.barh(range(len(order)), v, left=left, color=c, height=0.72, label=kk.replace('-', '–')); left += v
ax.set_yticks(range(len(order))); ax.set_yticklabels(names); ax.invert_yaxis(); ax.set_xlim(0, 100); ax.set_xlabel('Share of residents (%)')
ax.legend(ncol=5, loc='lower center', bbox_to_anchor=(0.5, 1.0), columnspacing=1.0, handlelength=1.0); letter(ax, 'c', x=-0.42, y=1.06)
b = B[(B.plants == H25) & (B.band != 'all')].set_index('band').reindex(BAND_LABEL)
for i, (col, lab, sc) in enumerate([('med_hh_income', 'Median household income\n(thousand USD)', 1e-3), ('nonwhite_share', 'People of colour (%)', 100), ('renter_share', 'Renters (%)', 100),
                                    ('density_median', 'Residents per km$^2$\n(median)', 1)]):
    a = fig.add_subplot(gs[i // 2, 2 + i % 2]); a.bar(range(5), b[col] * sc, color=NEAR_FAR, width=0.7)
    a.set_xticks(range(5)); a.set_xticklabels(SHORT, fontsize=5, rotation=40); a.set_title(lab, fontsize=6.5, fontweight='normal')
    if i >= 2: a.set_xlabel('km')
    if i == 0: letter(a, 'd', x=-0.35, y=1.2)
save(fig, 'fig02_residents_by_distance')

# Figure 3: siting since 1985.
PS = R('siting_sites'); PG = R('siting_gaps')
CY = [1990, 2000, 2010, 2020]; WIN = ['1985–94', '1995–2004', '2005–14', '2015–24']; CYL = ['1990', '2000', '2006–10', '2019–23']
KC = {'fossil': GROUP_COLOR['fossil'], 'wind': GROUP_COLOR['wind'], 'solar': GROUP_COLOR['solar'], 'other': GROUP_COLOR['other']}
fig, axs = plt.subplots(2, 2, figsize=(W2, 110 * MM), gridspec_kw={'wspace': 0.4, 'hspace': 0.5})
a = axs[0, 0]; o = PS[PS.group == 'opened']; bottom = np.zeros(4)
for k, c in KC.items():
    v = o[o.kind == k].set_index('census_year').reindex(CY).gw.fillna(0).to_numpy(); a.bar(range(4), v, bottom=bottom, color=c, width=0.7, label=k.capitalize()); bottom += v
a.set_xticks(range(4)); a.set_xticklabels(WIN); a.set_xlabel('Years of opening'); a.set_ylabel('Capacity of new plants (GW)'); a.legend(fontsize=5.8, loc='upper left'); letter(a, 'a', x=-0.22)
# Residents near new sites, from 12e_new_sites.py.
a = axs[0, 1]; NS = R('new_sites_residents'); OPEN = ['opened 1985-1994', 'opened 1995-2004', 'opened 2005-2014', 'opened 2015-2024']
for k, c in [('all', INK)] + list(KC.items()):
    # Only groups with at least 10 sites are drawn.
    g = NS[(NS.kind == k) & (NS.sites >= 10)].set_index('group').reindex(OPEN)
    a.plot(range(4), g.residents_per_gw / 1000, marker='o', color=c, lw=1.4 if k == 'all' else 0.9, label='All new plants' if k == 'all' else k.capitalize())
# The upper limit leaves room for the legend above the lines.
a.set_yscale('log'); a.set_ylim(1, 5000); a.set_yticks([1, 10, 100, 1000]); a.set_yticklabels(['1', '10', '100', '1,000']); a.minorticks_off()
a.set_xticks(range(4)); a.set_xticklabels(WIN); a.set_xlabel('Years of opening')
a.set_ylabel('Residents within 5 km per GW\nof new capacity (thousands)'); a.legend(fontsize=5.8, ncol=3, loc='upper center', handlelength=1.6, columnspacing=1.0); letter(a, 'b', x=-0.22)
for a, out, lab, let in [(axs[1, 0], 'poverty rate, points', 'Difference in poverty rate\nwithin 5 km (points)', 'c'),
                         (axs[1, 1], 'people of colour, points', 'Difference in share of people\nof colour within 5 km (points)', 'd')]:
    for j, (g_, k, c, m, name) in enumerate([('fleet operating', 'all', INK, 'o', 'All plants operating'), ('places of the 1990 fleet', 'all', GREY, 's', 'Sites of the plants of 1990'),
                                             ('opened', 'all', ACCENT, 'D', 'Plants opened in the ten years around the census'),
                                             ('closed', 'all', CONTRAST, 'v', 'Plants closed in the ten years around the census')]):
        d = PG[(PG.group == g_) & (PG.kind == k) & (PG.outcome == out)].set_index('census_year').reindex(CY)
        x = np.arange(4) + (j - 1.5) * 0.16
        a.errorbar(x, d.coef, yerr=1.96 * d.se, fmt=m + ('-' if g_ == 'fleet operating' else '--' if g_.startswith('places') else ''), color=c, ms=3, lw=0.8, capsize=0, label=name)
    zero(a); a.set_xticks(range(4)); a.set_xticklabels(CYL); a.set_xlabel('Census'); a.set_ylabel(lab); letter(a, let, x=-0.22)
# One legend for panels c and d.
fig.legend(*axs[1, 0].get_legend_handles_labels(), fontsize=5.8, ncol=2, loc='upper center', bbox_to_anchor=(0.5, 0.03), frameon=False)
save(fig, 'fig03_siting_since_1985')

# Figure 4: price by distance.
P = R('price_gradient'); P = P[P.plants == H25]; Y = R('gradient_by_year'); YG = R('gradient_by_year_groups')
SD, CD = 'state, density and income', 'county, density and income'
# The price panel and the bill panel have the same range.
YL = (-25, 45)
fig, axs = plt.subplots(2, 2, figsize=(W2, 125 * MM), gridspec_kw={'width_ratios': [1, 1.25], 'wspace': 0.34, 'hspace': 0.62})
bandbars(axs[0, 0], b.res_price.to_numpy(), 'Residential price (cents per kWh)'); letter(axs[0, 0], 'a', x=-0.2)
coefplot(axs[0, 1], P, ['raw', 'state', SD, CD, CD + '; residents within 10 km, reference 5-10 km'],
         ['No controls', 'State', 'State, density and income', 'County, density and income', 'County, residents within 10 km (reference 5–10 km)'])
axs[0, 1].set_ylim(*YL); axs[0, 1].legend(loc='lower center', bbox_to_anchor=(0.5, 1.0), ncol=2, fontsize=5.8, columnspacing=1.0, handletextpad=0.2); letter(axs[0, 1], 'b', x=-0.16, y=1.2)
# Panel c: difference within 2 km by ownership type, within states (filled) and within counties (open), from
# 07d_leave_one_out.py. The triangle uses only the counties with public-power customers at both distances
# (07h_public_power.py).
LO = R('loso_price_gradient'); LO = LO[LO.state_left_out == 'none']; a = axs[1, 0]
OWNERS = [('investor-owned', 'iou', 'Investor-owned'), ('cooperative', 'coop', 'Cooperative'), ('public power', 'public', 'Public power')]
for j, fe in enumerate(['state', 'county']):
    for i, (g, k, _) in enumerate(OWNERS):
        r = LO[(LO.group == g) & (LO.fixed_effects == fe)].iloc[0]
        a.errorbar(i + (j - 0.5) * 0.3, r.coef_0_2, yerr=1.96 * r.se_0_2, fmt='o' if fe == 'state' else 's', color=KIND_COLOR[k], mfc=KIND_COLOR[k] if fe == 'state' else 'white',
                   ms=3.5, lw=0.9, capsize=0)
BE = R('public_power_checks'); BE = BE[(BE.check == 'both ends of the comparison') & (BE['sample'] == 'public power, counties with residents within 2 km and beyond 25 km') & (BE.fixed_effects == 'county')].iloc[0]
a.errorbar(2.45, BE.coef_0_2, yerr=1.96 * BE.se_0_2, fmt='^', color=KIND_COLOR['public'], mfc='white', ms=3.8, lw=0.9, capsize=0)
zero(a); a.set_xticks(range(3)); a.set_xticklabels([o[2] for o in OWNERS]); a.set_xlim(-0.6, 2.8); a.set_ylabel(f'Difference within 2 km\n({LP})')
from matplotlib.lines import Line2D
a.legend([Line2D([], [], ls='', marker='o', color=INK, ms=3.5), Line2D([], [], ls='', marker='s', color=INK, mfc='white', ms=3.5), Line2D([], [], ls='', marker='^', color=INK, mfc='white', ms=3.8)],
         ['Within states', 'Within counties', 'Counties with customers\nat both distances'],
         loc='lower center', bbox_to_anchor=(0.45, 1.0), ncol=3, fontsize=5.8, columnspacing=0.8, handletextpad=0.1); letter(a, 'c', x=-0.2, y=1.12)
a = axs[1, 1]; a.fill_between(Y.year, Y.within_state_0_2km - 1.96 * Y.se_0_2km, Y.within_state_0_2km + 1.96 * Y.se_0_2km, color=INK, alpha=0.12, lw=0)
a.plot(Y.year, Y.within_state_0_2km, color=INK, marker='o', label='All utilities')
for kd, lab in [('investor-owned', 'Investor-owned'), ('public power', 'Public power')]:
    g = YG[YG.group == kd]; a.plot(g.year, g.within_state_0_2km, color=KIND_COLOR['iou' if kd.startswith('inv') else 'public'], lw=0.9, ls='--', label=lab)
zero(a); a.set_xlabel('Year'); a.set_ylabel(f'Difference within 2 km\n({LP})')
a.legend(loc='lower center', bbox_to_anchor=(0.5, 1.0), ncol=3, fontsize=5.8, columnspacing=1.0); letter(a, 'd', x=-0.16, y=1.12)
save(fig, 'fig04_price_by_distance')

# Figure 5: bills and burden.
G = R('bill_gradient'); G = G[(G.plants == H25) & (G.outcome == 'bill households report (ACS)')]; I = R('burden_by_income')
fig, axs = plt.subplots(1, 3, figsize=(W2, 62 * MM), gridspec_kw={'width_ratios': [0.8, 1.5, 1.1], 'wspace': 0.46})
bandbars(axs[0], b.bill_acs.to_numpy(), 'Reported electricity bill (USD a year)', fmt='{:,.0f}'); letter(axs[0], 'a', x=-0.3)
coefplot(axs[1], G, ['raw', 'state', 'state, density and income', 'state, density, income, housing and climate', 'county, density, income, housing and climate'],
         ['No controls', 'State', 'State, density, income', 'State, all controls', 'County, all controls'])     # all controls are density, income, housing and climate
axs[1].set_ylim(*YL); axs[1].legend(loc='upper right', ncol=1, fontsize=5.8, handletextpad=0.2); letter(axs[1], 'b')
a = axs[2]; AMI = ['0-30%', '30-60%', '60-80%', '80-100%', '100-150%', '150%+']
for k, c in zip(BAND_LABEL, NEAR_FAR):
    g = I[I.band == k].set_index('ami').reindex(AMI); a.plot(range(len(AMI)), g.elec_burden_pct, marker='o', color=c, label=k.replace('-', '–'))
a.set_xticks(range(len(AMI))); a.set_xticklabels([s.replace('-', '–') for s in AMI], rotation=30, ha='right'); a.set_xlabel('Household income, share of area median')
a.set_ylabel('Electricity bill over income (%)'); a.legend(title='Distance to the nearest plant', title_fontsize=6); letter(a, 'c', x=-0.2)
save(fig, 'fig05_bills_and_burden')

# Figure 6: plant openings.
Q = R('hosting_groups'); E = R('event_study_paths'); E = E[(E.outcome == 'log residential price') & (E.event == 'opening')]
fig, axs = plt.subplots(1, 3, figsize=(W2, 60 * MM), gridspec_kw={'wspace': 0.42})
a = axs[0]; x = np.arange(len(Q)); a.bar(x - 0.2, Q.price_customer_weighted, 0.4, color=CONTRAST, label='Mean, weighted by customers')
a.bar(x + 0.2, Q.price_median, 0.4, color=LIGHT, label='Median utility'); a.set_xticks(x); a.set_xticklabels(['None', 'Lowest\nthird', 'Middle\nthird', 'Highest\nthird'])
a.set_xlabel('Generation hosted over sales'); a.set_ylabel('Residential price (cents per kWh)'); a.legend(loc='upper left', fontsize=5.8); a.set_ylim(0, Q.price_customer_weighted.max() * 1.3)
letter(a, 'a', x=-0.2)
OWN, OTH = 'plant operated by the host utility', 'plant operated by another company'
for a, labs, cols, let in [(axs[1], ['all plants'], [INK], 'b'), (axs[2], [OWN, OTH], [ACCENT, CONTRAST], 'c')]:
    for lab, c in zip(labs, cols):
        g = E[(E.label == lab) & (E.design == 'stacked')].sort_values('rel')
        a.fill_between(g.rel, 100 * (g.coef - 1.96 * g.se), 100 * (g.coef + 1.96 * g.se), color=c, alpha=0.15, lw=0)
        a.plot(g.rel, 100 * g.coef, marker='o', color=c, label={'all plants': 'Stacked design'}.get(lab, lab.capitalize()))
        # For all plants, also draw the group-time estimator with its 95% interval.
        if lab == 'all plants':
            g = E[(E.label == lab) & (E.design == 'group-time')].sort_values('rel')
            for sgn in (-1.96, 1.96): a.plot(g.rel, 100 * (g.coef + sgn * g.se), color=GREY, lw=0.5, ls=':')
            a.plot(g.rel, 100 * g.coef, marker='s', ls='--', color=GREY, label='Group-time estimator')
    zero(a); a.axvline(-0.5, color=GREY, lw=0.5, ls=':'); a.set_xticks(range(-4, 7, 2)); a.set_xlabel('Years from the opening')
    a.set_ylabel(f'Change in residential price\n({LP})'); a.legend(loc='upper left', fontsize=5.8); letter(a, let, x=-0.24)
axs[2].set_ylim(axs[2].get_ylim()[0], axs[2].get_ylim()[1] * 1.25)
save(fig, 'fig06_plant_openings')

# Figure 7: bill credit.
F = R('credit_flat'); L = R('credit_levy')
fig, axs = plt.subplots(1, 3, figsize=(W2, 58 * MM), gridspec_kw={'wspace': 0.55})
a = axs[0]; f = F[(F.pool == 'country') & (F.credit_share_of_bill == 0.25)]
for j, (p, c) in enumerate([('25 MW or more', CONTRAST), ('100 MW or more', TEAL), ('500 MW or more', OCHRE)]):
    g = f[f.plants == p].set_index('radius_km').reindex([2, 5, 10]); a.bar(np.arange(3) + (j - 1) * 0.27, 100 * g.eligible_share, 0.27, color=c, label=p)
a.set_xticks(range(3)); a.set_xticklabels(['2 km', '5 km', '10 km']); a.set_xlabel('Radius of the credit'); a.set_ylabel('Households within the radius (%)'); a.legend(fontsize=5.8); letter(a, 'a', x=-0.22)
a = axs[1]; f = F[(F.plants == '25 MW or more') & (F.credit_share_of_bill == 0.25)]
for j, (p, c, lab) in enumerate([('utility', INK, 'Within the utility'), ('state', ACCENT, 'Within the state'), ('country', CONTRAST, 'Across the country')]):
    g = f[f.pool == p].set_index('radius_km').reindex([2, 5, 10]); x = np.arange(3) + (j - 1) * 0.27
    a.bar(x, g.surcharge_mean_pct, 0.27, color=c, label=lab); a.plot(x, g.surcharge_p90_pct, ls='none', marker='_', color=GREY, ms=6, label='90th percentile' if j == 2 else None)
a.set_xticks(range(3)); a.set_xticklabels(['2 km', '5 km', '10 km']); a.set_xlabel('Radius of the credit'); a.set_ylabel('Surcharge on the bills of\nother customers (%)')
a.set_ylim(0, 40); a.legend(fontsize=5.8, ncol=1, loc='upper left', handlelength=1.2); letter(a, 'b', x=-0.26)
a = axs[2]; l = L[L.levy_usd_per_mwh == 1.0].iloc[0]; v = [l.credit_p10_usd, l.credit_median_usd, l.credit_mean_usd, l.capped_credit_mean_usd, l.credit_p90_usd, l.credit_p99_usd]
a.plot(v, range(6), ls='none', marker='o', ms=4, color=CONTRAST); a.plot(v[2:4], [2, 3], ls='none', marker='o', ms=4, color=ACCENT)
a.set_xscale('log'); a.set_yticks(range(6)); a.set_yticklabels(['10th percentile', 'Median', 'Mean', 'Mean, capped\nat the bill', '90th percentile', '99th percentile'])
for i, x in enumerate(v): a.text(x * 1.35, i, f'{x:,.0f}' if x >= 10 else f'{x:.1f}', va='center', fontsize=6)
a.set_xlim(min(v) / 2, max(v) * 8); a.set_ylim(-0.6, 5.6); a.invert_yaxis(); a.set_xlabel('Credit per household (USD a year)'); letter(a, 'c', x=-0.62)
save(fig, 'fig07_bill_credit')

# Figure S1: maps by state.
M = ST.copy(); S2 = R('state_gradient'); V = R('poverty_by_state')
for d in (S2, V): d['state_fips'] = d.state_fips.astype(str).str.zfill(2)
M = M.merge(S2[['state_fips', 'price_gap_pct']], on='state_fips', how='left').merge(V[['state_fips', 'poverty_gap_points']], on='state_fips', how='left')
fig, axs = plt.subplots(1, 2, figsize=(W2, 62 * MM), gridspec_kw={'wspace': 0.04})
for a, col, v, lab, let in [(axs[0], 'price_gap_pct', 40, 'Price within 5 km of a plant relative to beyond 25 km (%)', 'a'),
                            (axs[1], 'poverty_gap_points', 10, 'Poverty rate within 5 km of a plant minus the rest of the state (points)', 'b')]:
    M.plot(ax=a, column=col, cmap='RdBu_r', vmin=-v, vmax=v, edgecolor=GREY, lw=0.25, missing_kwds={'color': '#F4F4F4'})
    sm = plt.cm.ScalarMappable(cmap='RdBu_r', norm=plt.Normalize(-v, v)); cb = fig.colorbar(sm, ax=a, orientation='horizontal', fraction=0.035, pad=0.02, shrink=0.6, extend='both')
    cb.set_label(lab, fontsize=6); cb.ax.tick_params(labelsize=6); cb.outline.set_linewidth(0.4)
    a.set_axis_off(); letter(a, let, x=0.02, y=0.95)
save(fig, 'figS1_state_maps')

# Figure S2: price by state and by year.
S = R('state_gradient')
fig, axs = plt.subplots(1, 2, figsize=(W15, 60 * MM), gridspec_kw={'wspace': 0.4})
a = axs[0]; S['ab'] = S.state_fips.astype(str).str.zfill(2).map(ABBR); S = S.dropna(subset=['price_near', 'price_far'])
lim = [min(S.price_far.min(), S.price_near.min()) - 1, max(S.price_far.max(), S.price_near.max()) + 1.5]
a.plot(lim, lim, color=GREY, lw=0.5); a.scatter(S.price_far, S.price_near, s=4 + 30 * S.households / S.households.max(), color=CONTRAST, alpha=0.75, lw=0)
# Move these labels away from the crowded middle of the panel. The offsets are in points.
MOVE = {'WY': (-2, 10, 'center'), 'FL': (10, -1, 'left'), 'TX': (10, -8, 'left')}
for r in S.itertuples():
    if abs(r.price_gap_pct) > 20 or r.price_far > 30 or r.ab in ('CA', 'TX', 'FL'):
        if r.ab in MOVE:
            dx, dy, ha = MOVE[r.ab]; a.annotate(r.ab, (r.price_far, r.price_near), xytext=(dx, dy), textcoords='offset points', fontsize=5.5, va='center', ha=ha,
                                                arrowprops=dict(arrowstyle='-', lw=0.3, color=GREY, shrinkA=0, shrinkB=1))
        else: a.text(r.price_far + 0.3, r.price_near, r.ab, fontsize=5.5, va='center')
a.set_xlim(lim); a.set_ylim(lim); a.set_xlabel('Price beyond 25 km (cents per kWh)'); a.set_ylabel('Price within 5 km (cents per kWh)'); letter(a, 'a', x=-0.2)
a = axs[1]; a.plot(Y.year, Y.price_near, color=ACCENT, marker='o', label='Within 5 km of a plant'); a.plot(Y.year, Y.price_far, color=CONTRAST, marker='o', label='Beyond 25 km')
a.set_xlabel('Year'); a.set_ylabel('Residential price (cents per kWh)'); a.legend(); letter(a, 'b', x=-0.2)
save(fig, 'figS2_price_by_state_and_year')

# Figure S3: property tax and air quality.
T = R('host_county_taxes'); Hg = R('host_county_groups'); C = R('costs_gradient'); C = C[C.controls == 'state, density, income and traffic']
fig, axs = plt.subplots(1, 3, figsize=(W2, 60 * MM), gridspec_kw={'wspace': 0.45})
a = axs[0]; a.bar(range(len(Hg)), Hg.property_tax_per_resident_median, color=[LIGHT, '#B9CCDD', '#86A9C8', '#5289B5', CONTRAST], width=0.7)
a.set_xticks(range(len(Hg))); a.set_xticklabels(['None', '<1', '1–5', '5–20', '20+']); a.set_xlabel('Capacity in the county (kW per resident)')
a.set_ylabel('Property tax per resident,\nmedian county (USD)'); letter(a, 'a', x=-0.34)
a = axs[1]; d = T[(T.capacity == 'by kind') & T.outcome.str.startswith('property tax per resident') & (T.controls != 'state') & (T.weights == 'each county counts once')]
for j, (smp, c, lab) in enumerate([('all counties', INK, 'All counties'), ('without Texas', ACCENT, 'Without Texas')]):
    g = d[d['sample'] == smp].set_index('term').reindex(['kw_fossil', 'kw_nuclear', 'kw_hydro', 'kw_wind', 'kw_solar'])
    a.errorbar(np.arange(5) + (j - 0.5) * 0.25, g.usd_per_kw, yerr=1.96 * g.se, fmt='o', color=c, ms=3, lw=0.8, label=lab)
zero(a); a.set_xticks(range(5)); a.set_xticklabels(['Fossil', 'Nuclear', 'Hydro', 'Wind', 'Solar'], fontsize=6); a.set_ylabel('Property tax per kW (USD a year)'); a.legend(fontsize=5.8, loc='upper left'); letter(a, 'b', x=-0.3)
a = axs[2]
# Air quality near plants of 25 MW or more. As a negative control, nitrogen dioxide is also shown near hydro,
# wind and solar plants with no fossil plant within 10 km, because these plants do not burn fuel.
for j, (pl, m, lab, c) in enumerate([(H25, 'fine particles, ug/m3', 'PM$_{2.5}$', INK), (H25, 'nitrogen dioxide, ppb', 'NO$_2$', ACCENT),
                                     ('hydro, wind and solar; no fossil plant within 10 km', 'nitrogen dioxide, ppb', 'NO$_2$, hydro, wind and\nsolar plants only', GREY)]):
    g = C[(C.plants == pl) & (C.measure == m)].set_index('band').reindex(BAND_LABEL[:-1]); base = g.mean_beyond_25km.iat[0]
    a.errorbar(np.arange(4) + (j - 1) * 0.12, 100 * g.coef / base, yerr=196 * g.se / base, fmt='o-', color=c, ms=3, lw=0.8, label=lab)
zero(a); a.set_xticks(range(4)); a.set_xticklabels(SHORT[:-1]); a.set_xlabel('Distance to the nearest plant (km)'); a.set_ylabel('Difference from tracts beyond 25 km\n(% of their mean)')
a.legend(fontsize=5.8); letter(a, 'c', x=-0.3)
save(fig, 'figS3_property_tax_and_air')

# Figure S4: node prices.
# This figure is drawn only if 10_wholesale.py has written its results.
f = os.path.join(OUT, 'node_basis_summary.csv')
if os.path.exists(f):
    N = pd.read_csv(f)
    fig, axs = plt.subplots(1, 2, figsize=(W15, 55 * MM), gridspec_kw={'wspace': 0.5})
    for a, d, lab, let in [(axs[0], N[(N.group == 'all') & (N.year.astype(str) == 'both')], 'market', 'a'), (axs[1], N[(N.market == 'all') & (N.group != 'all')].sort_values('gap_mean'), 'group', 'b')]:
        y = np.arange(len(d)); a.hlines(y, d.gap_p10, d.gap_p90, color=GREY, lw=1.2); a.plot(d.gap_median, y, 'o', color=INK, ms=3.5, label='Median'); a.plot(d.gap_mean, y, 'D', color=ACCENT, ms=3, label='Mean')
        zero(a, horizontal=False); a.set_yticks(y); a.set_yticklabels([str(s).replace('all', 'All three').capitalize() if lab == 'group' else str(s).replace('all', 'All three') for s in d[lab]])
        a.set_xlabel('Node price minus load-zone price (USD per MWh)'); letter(a, let, x=-0.3)
    axs[0].legend(fontsize=5.8, loc='center right')
    save(fig, 'figS4_node_prices')
print('figures written to', FIG)
