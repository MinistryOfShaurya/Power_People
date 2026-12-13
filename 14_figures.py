#!/usr/bin/env python3
"""
Figures from the result tables

    fig01_who_lives_near        map of plants and households near them, people by band per kind of plant, who they are
    fig02_price_by_distance     price by band, within states and counties, by state
    fig03_bills_and_burden      reported bills by band, burden by income
    fig04_utilities_and_events  utilities hosting generation, plant openings
    fig05_node_prices           node vs load zone prices
    fig06_returns_and_costs     property tax of host counties, air by band (traffic held, vs plants that burn nothing)
    fig07_credit                bill credit by distance
    fig08_map                   price gap and poverty gap near plants by state
    fig09_by_year               price gap every year since 2001
    fig14_placement             capacity opened since 1985, people near new plants, poverty and people of colour by census
"""
import numpy as np, pandas as pd
import geopandas as gpd
from common import *
from figstyle import *

R = lambda f: pd.read_csv(os.path.join(OUT, f + '.csv'))
ABBR = {'01': 'AL', '02': 'AK', '04': 'AZ', '05': 'AR', '06': 'CA', '08': 'CO', '09': 'CT', '10': 'DE', '11': 'DC', '12': 'FL', '13': 'GA', '15': 'HI', '16': 'ID',
        '17': 'IL', '18': 'IN', '19': 'IA', '20': 'KS', '21': 'KY', '22': 'LA', '23': 'ME', '24': 'MD', '25': 'MA', '26': 'MI', '27': 'MN', '28': 'MS', '29': 'MO',
        '30': 'MT', '31': 'NE', '32': 'NV', '33': 'NH', '34': 'NJ', '35': 'NM', '36': 'NY', '37': 'NC', '38': 'ND', '39': 'OH', '40': 'OK', '41': 'OR', '42': 'PA',
        '44': 'RI', '45': 'SC', '46': 'SD', '47': 'TN', '48': 'TX', '49': 'UT', '50': 'VT', '51': 'VA', '53': 'WA', '54': 'WV', '55': 'WI', '56': 'WY'}
H25 = '25 MW or more'
SHORT = ['0-2', '2-5', '5-10', '10-25', '>25']
GROUP_COLOR = {'fossil': '#6B6B6B', 'nuclear': PURPLE, 'hydro': CONTRAST, 'wind': TEAL, 'solar': OCHRE, 'storage': ACCENT, 'other': '#A8A8A8'}
NEAR_SHADES = ['#E6E6E6', '#F6D5CB', '#EDA998', '#C8442C', '#7F2010']          # share of households near a plant: none, <10, 10-25, 25-50, 50+ %


def coefplot(ax, d, specs, labels, colors=None, unit='%'):
    """Four band coefficients with 95% intervals per specification, side by side"""
    n = len(specs); x0 = np.arange(len(BAND_LABEL) - 1)
    for j, (s, lab) in enumerate(zip(specs, labels)):
        g = d[d.spec == s].set_index('band').reindex(BAND_LABEL[:-1])
        x = x0 + (j - (n - 1) / 2) * 0.8 / n; c = (colors or [INK, CONTRAST, ACCENT, TEAL, OCHRE, PURPLE])[j]
        ax.errorbar(x, g.coef, yerr=1.96 * g.se, fmt='o', color=c, ms=3, lw=0.8, capsize=0, label=lab)
    zero(ax); ax.set_xticks(x0); ax.set_xticklabels(SHORT[:-1]); ax.set_xlabel('Distance to the nearest plant (km)')
    ax.set_ylabel(f'Difference from beyond 25 km ({unit})')


def bandbars(ax, values, ylabel, fmt='{:.1f}'):
    ax.bar(range(5), values, color=NEAR_FAR, width=0.7)
    for i, v in enumerate(values): ax.text(i, v, fmt.format(v), ha='center', va='bottom', fontsize=5.3)
    ax.set_xticks(range(5)); ax.set_xticklabels(SHORT, rotation=40); ax.set_ylabel(ylabel); ax.set_xlabel('Distance to the nearest plant (km)')


# ============ fig01_who_lives_near ============
B = R('band_profile')
ST = boundaries('state'); CO = boundaries('county')
Pl = pd.read_csv(os.path.join(PROC, 'plants.csv')); Pl = Pl[(Pl.cap_mw >= 25) & ~Pl.state.isin(CONUS_DROP)]
pts = gpd.GeoDataFrame(Pl, geometry=gpd.points_from_xy(Pl.lon, Pl.lat), crs=4326).to_crs(5070).sort_values('cap_mw', ascending=False)   # small plants drawn last, on top
T = pd.read_parquet(os.path.join(PROC, 'tracts.parquet'), columns=['county_fips_2020', 'hh', 'd25'])
T['near'] = (T.d25 <= 5) * T.hh; g = T.groupby('county_fips_2020')[['near', 'hh']].sum()
CO['share'] = 100 * CO.GEOID.map(g.near / g.hh.where(g.hh > 0))
fig = plt.figure(figsize=(W2, 150 * MM))
top = fig.add_gridspec(1, 2, top=1.0, bottom=0.52, left=0.0, right=1.0, wspace=0.04)
gs = fig.add_gridspec(2, 4, top=0.40, bottom=0.0, width_ratios=[2.3, 0.25, 1, 1], hspace=0.55, wspace=0.55)
a = fig.add_subplot(top[0, 0]); ST.plot(ax=a, color='#F0F0F0', edgecolor='white', lw=0.4)
a.scatter(pts.geometry.x, pts.geometry.y, s=0.3 + pts.cap_mw / 150, c=pts.main_group.map(GROUP_COLOR).fillna(GREY), alpha=0.8, lw=0)
a.set_axis_off(); scalebar(a)
kinds = ['fossil', 'nuclear', 'hydro', 'wind', 'solar', 'storage', 'other']
hs = [plt.Line2D([], [], ls='', marker='o', ms=3, color=GROUP_COLOR[k], label=k.capitalize()) for k in kinds]
lg = a.legend(handles=hs, loc='upper center', bbox_to_anchor=(0.5, 0.02), ncol=7, fontsize=5.8, columnspacing=0.8, handletextpad=0.2); a.add_artist(lg)
hs = [plt.scatter([], [], s=0.3 + m / 150, color=GREY, lw=0, label=f'{m:,} MW') for m in (100, 500, 2000)]
a.legend(handles=hs, loc='upper center', bbox_to_anchor=(0.5, -0.06), ncol=3, fontsize=5.8, columnspacing=1.2, handletextpad=0.2); letter(a, 'a', x=0.0, y=0.98)
a = fig.add_subplot(top[0, 1])
k = np.select([CO.share.isna(), CO.share == 0, CO.share < 10, CO.share < 25, CO.share < 50], [0, 1, 2, 3, 4], 5)
CO.plot(ax=a, color=np.array(['white'] + NEAR_SHADES, dtype=object)[k], edgecolor='none', lw=0)
ST.boundary.plot(ax=a, color='white', lw=0.4); a.set_axis_off(); scalebar(a)
classes(a, NEAR_SHADES, ['None', 'Under 10%', '10-25%', '25-50%', '50% or more'], title='Households within 5 km of a plant', y=0.02)
letter(a, 'b', x=0.0, y=0.98)
ax = fig.add_subplot(gs[:, 0])
order = ['1 MW or more', H25, '100 MW or more', '500 MW or more', 'fossil', 'coal', 'gas', 'nuclear', 'hydro', 'wind', 'solar', 'run by a utility', 'run by an independent producer']
names = ['All plants, 1 MW or more', '25 MW or more', '100 MW or more', '500 MW or more', 'Fossil', 'Coal', 'Gas', 'Nuclear', 'Hydro', 'Wind', 'Solar', 'Run by a utility', 'Run by an independent producer']
left = np.zeros(len(order))
for kk, c in zip(BAND_LABEL, NEAR_FAR):
    v = np.array([100 * B[(B.plants == p) & (B.band == kk)].people_share.iat[0] for p in order])
    ax.barh(range(len(order)), v, left=left, color=c, height=0.72, label=kk); left += v
ax.set_yticks(range(len(order))); ax.set_yticklabels(names); ax.invert_yaxis(); ax.set_xlim(0, 100); ax.set_xlabel('Share of people (%)')
ax.legend(ncol=5, loc='lower center', bbox_to_anchor=(0.5, 1.0), columnspacing=1.0, handlelength=1.0); letter(ax, 'c', x=-0.42, y=1.06)
b = B[(B.plants == H25) & (B.band != 'all')].set_index('band').reindex(BAND_LABEL)
for i, (col, lab, sc) in enumerate([('med_hh_income', 'Household income\n(thousand USD)', 1e-3), ('nonwhite_share', 'People of colour (%)', 100), ('renter_share', 'Renters (%)', 100),
                                    ('density_median', 'People per km$^2$\n(median)', 1)]):
    a = fig.add_subplot(gs[i // 2, 2 + i % 2]); a.bar(range(5), b[col] * sc, color=NEAR_FAR, width=0.7)
    a.set_xticks(range(5)); a.set_xticklabels(SHORT, fontsize=5, rotation=40); a.set_title(lab, fontsize=6.5, fontweight='normal')
    if i >= 2: a.set_xlabel('km')
    if i == 0: letter(a, 'd', x=-0.35, y=1.2)
save(fig, 'fig01_who_lives_near')

# ============ fig02_price_by_distance ============
P = R('price_gradient'); P = P[P.plants == H25]; S = R('state_gradient')
fig, axs = plt.subplots(1, 3, figsize=(W2, 62 * MM), gridspec_kw={'width_ratios': [0.8, 1.5, 1], 'wspace': 0.42})
bandbars(axs[0], b.res_price.to_numpy(), 'Residential price (cents per kWh)'); letter(axs[0], 'a', x=-0.25)
coefplot(axs[1], P, ['raw', 'state', 'state, density and income', 'county, density and income', 'county by owner type, density and income'],
         ['No controls', 'Within state', 'Within state, density and income', 'Within county, density and income', 'Within county and owner type'])
axs[1].legend(loc='lower center', bbox_to_anchor=(0.5, 1.0), ncol=2, fontsize=5.8, columnspacing=1.0); letter(axs[1], 'b', y=1.27)
a = axs[2]; S['ab'] = S.state_fips.astype(str).str.zfill(2).map(ABBR); S = S.dropna(subset=['price_near', 'price_far'])
lim = [min(S.price_far.min(), S.price_near.min()) - 1, max(S.price_far.max(), S.price_near.max()) + 1.5]
a.plot(lim, lim, color=GREY, lw=0.5); a.scatter(S.price_far, S.price_near, s=4 + 30 * S.households / S.households.max(), color=CONTRAST, alpha=0.75, lw=0)
MOVE = {'WY': (-3, 0, 'right'), 'FL': (10, -1, 'left'), 'TX': (10, -8, 'left')}          # labels moved off the crowded middle, in points
for r in S.itertuples():
    if abs(r.price_gap_pct) > 20 or r.price_far > 30 or r.ab in ('CA', 'TX', 'FL'):
        if r.ab in MOVE:
            dx, dy, ha = MOVE[r.ab]; a.annotate(r.ab, (r.price_far, r.price_near), xytext=(dx, dy), textcoords='offset points', fontsize=5.5, va='center', ha=ha,
                                                arrowprops=None if dx < 0 else dict(arrowstyle='-', lw=0.3, color=GREY, shrinkA=0, shrinkB=1))
        else: a.text(r.price_far + 0.3, r.price_near, r.ab, fontsize=5.5, va='center')
a.set_xlim(lim); a.set_ylim(lim); a.set_xlabel('Price beyond 25 km (cents per kWh)'); a.set_ylabel('Price within 5 km (cents per kWh)'); letter(a, 'c', x=-0.2)
save(fig, 'fig02_price_by_distance')

# ============ fig03_bills_and_burden ============
G = R('bill_gradient'); G = G[(G.plants == H25) & (G.outcome == 'bill households report (ACS)')]; I = R('burden_by_income')
fig, axs = plt.subplots(1, 3, figsize=(W2, 62 * MM), gridspec_kw={'width_ratios': [0.8, 1.5, 1.1], 'wspace': 0.42})
bandbars(axs[0], b.bill_acs.to_numpy(), 'Reported electricity bill (USD a year)', fmt='{:,.0f}'); letter(axs[0], 'a', x=-0.3)
coefplot(axs[1], G, ['raw', 'state', 'state, density and income', 'state, density, income, housing and climate', 'county, density, income, housing and climate'],
         ['No controls', 'Within state', 'Within state, density and income', 'Within state, with housing and climate', 'Within county, with housing and climate'])
axs[1].legend(loc='lower center', bbox_to_anchor=(0.5, 1.0), ncol=2, fontsize=5.8, columnspacing=1.0); letter(axs[1], 'b', y=1.27)
a = axs[2]; AMI = ['0-30%', '30-60%', '60-80%', '80-100%', '100-150%', '150%+']
for k, c in zip(BAND_LABEL, NEAR_FAR):
    g = I[I.band == k].set_index('ami').reindex(AMI); a.plot(range(len(AMI)), g.elec_burden_pct, marker='o', color=c, label=k)
a.set_xticks(range(len(AMI))); a.set_xticklabels(AMI, rotation=30, ha='right'); a.set_xlabel('Household income, share of area median')
a.set_ylabel('Electricity bill over income (%)'); a.legend(title='Distance to the nearest plant', title_fontsize=6); letter(a, 'c', x=-0.2)
save(fig, 'fig03_bills_and_burden')

# ============ fig04_utilities_and_events ============
Q = R('hosting_groups'); E = R('event_study_paths'); E = E[(E.outcome == 'log residential price') & (E.event == 'opening')]
fig, axs = plt.subplots(1, 3, figsize=(W2, 60 * MM), gridspec_kw={'wspace': 0.4})
a = axs[0]; x = np.arange(len(Q)); a.bar(x - 0.2, Q.price_customer_weighted, 0.4, color=CONTRAST, label='Mean, weighted by customers')
a.bar(x + 0.2, Q.price_median, 0.4, color=LIGHT, label='Median utility'); a.set_xticks(x); a.set_xticklabels(['None', 'Lowest\nthird', 'Middle\nthird', 'Highest\nthird'])
a.set_xlabel('Generation hosted over sales'); a.set_ylabel('Residential price (cents per kWh)'); a.legend(loc='upper left', fontsize=5.8); a.set_ylim(0, Q.price_customer_weighted.max() * 1.3)
letter(a, 'a', x=-0.2)
for a, labs, cols, let in [(axs[1], ['all plants'], [INK], 'b'), (axs[2], ['plant run by the host utility', 'plant run by another company'], [ACCENT, CONTRAST], 'c')]:
    for lab, c in zip(labs, cols):
        g = E[(E.label == lab) & (E.design == 'stacked')].sort_values('rel')
        a.fill_between(g.rel, 100 * (g.coef - 1.96 * g.se), 100 * (g.coef + 1.96 * g.se), color=c, alpha=0.15, lw=0)
        a.plot(g.rel, 100 * g.coef, marker='o', color=c, label={'all plants': 'Stacked design'}.get(lab, lab.capitalize()))
        if lab == 'all plants':                       # both designs with their 95% intervals
            g = E[(E.label == lab) & (E.design == 'group-time')].sort_values('rel')
            a.fill_between(g.rel, 100 * (g.coef - 1.96 * g.se), 100 * (g.coef + 1.96 * g.se), facecolor='none', edgecolor=GREY, hatch='////', lw=0, alpha=0.6)
            a.plot(g.rel, 100 * g.coef, marker='s', ls='--', color=GREY, label='Group-time estimator')
    zero(a); a.axvline(-0.5, color=GREY, lw=0.5, ls=':'); a.set_xticks(range(-4, 7, 2)); a.set_xlabel('Years from the opening'); a.set_ylabel('Change in residential price (%)'); a.legend(loc='upper left', fontsize=5.8); letter(a, let, x=-0.2)
save(fig, 'fig04_utilities_and_events')

# ============ fig06_returns_and_costs ============
T = R('host_county_taxes'); Hg = R('host_county_groups'); C = R('costs_gradient'); C = C[C.controls == 'state, density, income and traffic']
fig, axs = plt.subplots(1, 3, figsize=(W2, 60 * MM), gridspec_kw={'wspace': 0.45})
a = axs[0]; a.bar(range(len(Hg)), Hg.property_tax_per_resident_median, color=[LIGHT, '#B9CCDD', '#86A9C8', '#5289B5', CONTRAST], width=0.7)
a.set_xticks(range(len(Hg))); a.set_xticklabels(['None', '<1', '1-5', '5-20', '20+']); a.set_xlabel('Capacity in the county (kW per resident)')
a.set_ylabel('Property tax per resident (USD)'); letter(a, 'a', x=-0.3)
a = axs[1]; d = T[(T.capacity == 'by kind') & T.outcome.str.startswith('property') & (T.controls != 'state') & (T.weights == 'each county counts once')]
for j, (smp, c, lab) in enumerate([('all counties', INK, 'All counties'), ('without Texas', ACCENT, 'Without Texas')]):
    g = d[d['sample'] == smp].set_index('term').reindex(['kw_fossil', 'kw_nuclear', 'kw_hydro', 'kw_wind', 'kw_solar'])
    a.errorbar(np.arange(5) + (j - 0.5) * 0.25, g.usd_per_kw, yerr=1.96 * g.se, fmt='o', color=c, ms=3, lw=0.8, label=lab)
zero(a); a.set_xticks(range(5)); a.set_xticklabels(['Fossil', 'Nuclear', 'Hydro', 'Wind', 'Solar'], fontsize=6); a.set_ylabel('Property tax per kW (USD a year)'); a.legend(fontsize=5.8, loc='upper left'); letter(a, 'b', x=-0.3)
a = axs[2]
# 25 MW+ plants vs negative control (hydro, wind, solar with no fossil plant within 10 km)
for j, (pl, m, lab, c) in enumerate([(H25, 'fine particles, ug/m3', 'Fine particles', INK), (H25, 'nitrogen dioxide, ppb', 'Nitrogen dioxide', ACCENT),
                                     ('hydro, wind and solar; no fossil plant within 10 km', 'nitrogen dioxide, ppb', 'Nitrogen dioxide,\nhydro, wind and solar only', GREY)]):
    g = C[(C.plants == pl) & (C.measure == m)].set_index('band').reindex(BAND_LABEL[:-1]); base = g.mean_beyond_25km.iat[0]
    a.errorbar(np.arange(4) + (j - 1) * 0.12, 100 * g.coef / base, yerr=196 * g.se / base, fmt='o-', color=c, ms=3, lw=0.8, label=lab)
zero(a); a.set_xticks(range(4)); a.set_xticklabels(SHORT[:-1]); a.set_xlabel('Distance to the nearest plant (km)'); a.set_ylabel('Difference from beyond 25 km (%)')
a.legend(fontsize=5.8); letter(a, 'c', x=-0.3)
save(fig, 'fig06_returns_and_costs')

# ============ fig07_credit ============
F = R('credit_flat'); L = R('credit_levy')
fig, axs = plt.subplots(1, 3, figsize=(W2, 58 * MM), gridspec_kw={'wspace': 0.45})
a = axs[0]; f = F[(F.pool == 'country') & (F.credit_share_of_bill == 0.25)]
for j, (p, c) in enumerate([('25 MW or more', CONTRAST), ('100 MW or more', TEAL), ('500 MW or more', OCHRE)]):
    g = f[f.plants == p].set_index('radius_km').reindex([2, 5, 10]); a.bar(np.arange(3) + (j - 1) * 0.27, 100 * g.eligible_share, 0.27, color=c, label=p)
a.set_xticks(range(3)); a.set_xticklabels(['2 km', '5 km', '10 km']); a.set_xlabel('Radius of the credit'); a.set_ylabel('Households that would receive it (%)'); a.legend(fontsize=5.8); letter(a, 'a', x=-0.22)
a = axs[1]; f = F[(F.plants == '25 MW or more') & (F.credit_share_of_bill == 0.25)]
for j, (p, c, lab) in enumerate([('utility', INK, 'Same utility'), ('state', ACCENT, 'Same state'), ('country', CONTRAST, 'Whole country')]):
    g = f[f.pool == p].set_index('radius_km').reindex([2, 5, 10]); x = np.arange(3) + (j - 1) * 0.27
    a.bar(x, g.surcharge_mean_pct, 0.27, color=c, label=lab); a.plot(x, g.surcharge_p90_pct, ls='none', marker='_', color=GREY, ms=6, label='90th percentile' if j == 2 else None)
a.set_xticks(range(3)); a.set_xticklabels(['2 km', '5 km', '10 km']); a.set_xlabel('Radius of the credit'); a.set_ylabel('Added to the bills of everyone else (%)'); a.legend(title='Who pays', title_fontsize=6, fontsize=5.8); letter(a, 'b', x=-0.22)
a = axs[2]; l = L[L.levy_usd_per_mwh == 1.0].iloc[0]; v = [l.credit_p10_usd, l.credit_median_usd, l.credit_mean_usd, l.credit_p90_usd, l.credit_p99_usd]
a.barh(range(5), v, color=[LIGHT, LIGHT, CONTRAST, LIGHT, LIGHT], height=0.65); a.set_xscale('log'); a.set_yticks(range(5)); a.set_yticklabels(['10th percentile', 'Median', 'Mean', '90th percentile', '99th percentile'])
for i, x in enumerate(v): a.text(x * 1.15, i, f'{x:,.0f}' if x >= 10 else f'{x:.1f}', va='center', fontsize=6)
a.set_xlim(min(v) / 2, max(v) * 6); a.invert_yaxis(); a.set_xlabel('Credit per household (USD a year)'); letter(a, 'c', x=-0.62)
save(fig, 'fig07_credit')

# ============ fig05_node_prices ============
f = os.path.join(OUT, 'node_basis_summary.csv')
if os.path.exists(f):
    N = pd.read_csv(f)
    fig, axs = plt.subplots(1, 2, figsize=(W15, 55 * MM), gridspec_kw={'wspace': 0.5})
    for a, d, lab, let in [(axs[0], N[(N.group == 'all') & (N.year.astype(str) == 'both')], 'market', 'a'), (axs[1], N[(N.market == 'all') & (N.group != 'all')].sort_values('gap_mean'), 'group', 'b')]:
        y = np.arange(len(d)); a.hlines(y, d.gap_p10, d.gap_p90, color=GREY, lw=1.2); a.plot(d.gap_median, y, 'o', color=INK, ms=3.5, label='Median'); a.plot(d.gap_mean, y, 'D', color=ACCENT, ms=3, label='Mean')
        zero(a, horizontal=False); a.set_yticks(y); a.set_yticklabels([str(s).replace('all', 'All three').capitalize() if lab == 'group' else str(s).replace('all', 'All three') for s in d[lab]])
        a.set_xlabel('Node price minus load-zone price (USD per MWh)'); letter(a, let, x=-0.3)
    axs[0].legend(fontsize=5.8, loc='center right')
    save(fig, 'fig05_node_prices')

# ============ fig08_map ============
M = ST.copy(); S2 = R('state_gradient'); V = R('poverty_by_state')
for d in (S2, V): d['state_fips'] = d.state_fips.astype(str).str.zfill(2)
M = M.merge(S2[['state_fips', 'price_gap_pct']], on='state_fips', how='left').merge(V[['state_fips', 'poverty_gap_points']], on='state_fips', how='left')
fig, axs = plt.subplots(1, 2, figsize=(W2, 62 * MM), gridspec_kw={'wspace': 0.04})
for a, col, v, lab, let in [(axs[0], 'price_gap_pct', 40, 'Price within 5 km against beyond 25 km of a plant (%)', 'a'),
                            (axs[1], 'poverty_gap_points', 10, 'Poverty rate within 5 km of a plant minus the rest of the state (points)', 'b')]:
    M.plot(ax=a, column=col, cmap='RdBu_r', vmin=-v, vmax=v, edgecolor=GREY, lw=0.25, missing_kwds={'color': '#F4F4F4'})
    sm = plt.cm.ScalarMappable(cmap='RdBu_r', norm=plt.Normalize(-v, v)); cb = fig.colorbar(sm, ax=a, orientation='horizontal', fraction=0.035, pad=0.02, shrink=0.6, extend='both')
    cb.set_label(lab, fontsize=6); cb.ax.tick_params(labelsize=6); cb.outline.set_linewidth(0.4)
    a.set_axis_off(); letter(a, let, x=0.02, y=0.95)
save(fig, 'fig08_map')

# ============ fig09_by_year ============
Y = R('gradient_by_year')
fig, axs = plt.subplots(1, 2, figsize=(W15, 52 * MM), gridspec_kw={'wspace': 0.4})
a = axs[0]; a.plot(Y.year, Y.price_near, color=ACCENT, marker='o', label='Within 5 km of a plant'); a.plot(Y.year, Y.price_far, color=CONTRAST, marker='o', label='Beyond 25 km')
a.set_ylabel('Residential price (cents per kWh)'); a.legend(); letter(a, 'a', x=-0.2)
a = axs[1]; a.fill_between(Y.year, Y.within_state_0_2km - 1.96 * Y.se_0_2km, Y.within_state_0_2km + 1.96 * Y.se_0_2km, color=INK, alpha=0.12, lw=0)
a.plot(Y.year, Y.within_state_0_2km, color=INK, marker='o'); zero(a); a.set_ylabel('Price gap within 2 km, same state (%)'); letter(a, 'b', x=-0.25)
save(fig, 'fig09_by_year')
# ============ fig14_placement ============
PS = R('placement_sites'); PG = R('placement_gaps')
CY = [1990, 2000, 2010, 2020]; WIN = ['1985–94', '1995–2004', '2005–14', '2015–24']; CYL = ['1990', '2000', '2006–10', '2019–23']
KC = {'fossil': GROUP_COLOR['fossil'], 'wind': GROUP_COLOR['wind'], 'solar': GROUP_COLOR['solar'], 'other': GROUP_COLOR['other']}
fig, axs = plt.subplots(2, 2, figsize=(W2, 110 * MM), gridspec_kw={'wspace': 0.4, 'hspace': 0.5})
a = axs[0, 0]; o = PS[PS.group == 'opened']; bottom = np.zeros(4)
for k, c in KC.items():
    v = o[o.kind == k].set_index('census_year').reindex(CY).gw.fillna(0).to_numpy(); a.bar(range(4), v, bottom=bottom, color=c, width=0.7, label=k.capitalize()); bottom += v
a.set_xticks(range(4)); a.set_xticklabels(WIN); a.set_xlabel('Years of opening'); a.set_ylabel('Capacity of new plants (GW)'); a.legend(fontsize=5.8, loc='upper left'); letter(a, 'a', x=-0.22)
a = axs[0, 1]
for k, c in [('all', INK)] + list(KC.items()):
    g = o[(o.kind == k) & (o.sites >= 10)].set_index('census_year').reindex(CY)
    a.plot(range(4), 100 * g.share_with_people_bg, marker='o', color=c, lw=1.4 if k == 'all' else 0.9, label='All new plants' if k == 'all' else k.capitalize())
    if k == 'all': a.plot(range(4), 100 * g.share_with_people, marker='o', mfc='white', ls=':', color=c, lw=0.9, label='All, tract centres')
a.set_xticks(range(4)); a.set_xticklabels(WIN); a.set_xlabel('Years of opening'); a.set_ylabel('Plants with a block group\nwithin 5 km (%)')
a.set_ylim(0, 122); a.set_yticks(range(0, 101, 20)); a.spines['left'].set_bounds(0, 100)            # room for the legend above the lines
a.legend(fontsize=5.8, ncol=3, loc='upper center', handlelength=1.6, columnspacing=1.0); letter(a, 'b', x=-0.22)
for a, out, lab, let in [(axs[1, 0], 'poverty rate, points', 'Poverty gap\nwithin 5 km (points)', 'c'),
                         (axs[1, 1], 'people of colour, points', 'Gap in people of colour\nwithin 5 km (points)', 'd')]:
    for j, (g_, k, c, m, name) in enumerate([('fleet operating', 'all', INK, 'o', 'All plants operating'), ('places of the 1990 fleet', 'all', GREY, 's', 'Sites of the plants of 1990'),
                                             ('opened', 'all', ACCENT, 'D', 'Plants opened in the decade'), ('closed', 'all', CONTRAST, 'v', 'Plants closed in the decade')]):
        d = PG[(PG.group == g_) & (PG.kind == k) & (PG.outcome == out)].set_index('census_year').reindex(CY)
        x = np.arange(4) + (j - 1.5) * 0.09
        a.errorbar(x, d.coef, yerr=1.96 * d.se, fmt=m + ('-' if g_ == 'fleet operating' else '--' if g_.startswith('places') else ''), color=c, ms=3, lw=0.8, capsize=0, label=name)
    zero(a); a.set_xticks(range(4)); a.set_xticklabels(CYL); a.set_xlabel('Census'); a.set_ylabel(lab); letter(a, let, x=-0.22)
fig.legend(*axs[1, 0].get_legend_handles_labels(), fontsize=5.8, ncol=4, loc='upper center', bbox_to_anchor=(0.5, 0.03), frameon=False)   # panels c and d
save(fig, 'fig14_placement')
print('figures written to', FIG)
