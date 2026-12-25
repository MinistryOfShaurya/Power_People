#!/usr/bin/env python3
"""
DOE LEAD data for 2022 by tract: households, income, and spending on electricity and other energy by income band.
The script reads the tract file directly from each state zip file in data_raw/lead.

Output:
    data_processed/lead_tract_cells.parquet   one row for each combination of tract, income band, tenure, electric heating and building type
    data_processed/lead_tract.csv             one row for each tract, for all households and for those at or below 80% of area median income
"""
import glob, os, sys, zipfile
import numpy as np, pandas as pd

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from paths import RAW, PROC
V = ['UNITS', 'HINCP*UNITS', 'ELEP*UNITS', 'GASP*UNITS', 'FULP*UNITS', 'HINCP UNITS', 'ELEP UNITS']
KEY = ['FIP', 'AMI150', 'TEN', 'elec_heat', 'bld']
# Income bands at or below 80% of area median income (AMI).
LOW = ['0-30%', '30-60%', '60-80%']


def bld(s):
    # Sort buildings into single-family homes, mobile homes and multi-unit buildings.
    return np.select([s.str.contains('1 DETACHED|1 ATTACHED'), s.str.contains('MOBILE|BOAT')], ['single', 'mobile'], 'multi')


def cells(f, member=None):
    """Read one tract file in parts and add up households and spending within each cell."""
    use = ['FIP', 'AMI150', 'TEN', 'TEN-BLD', 'TEN-HFL'] + V
    src = zipfile.ZipFile(f).open(member) if member else f
    out = []
    for d in pd.read_csv(src, usecols=use, dtype={'FIP': str}, chunksize=500_000):
        d['elec_heat'] = d['TEN-HFL'].str.endswith('ELECTRICITY'); d['bld'] = bld(d['TEN-BLD'])
        out.append(d.groupby(KEY, observed=True)[V].sum().reset_index())
    return pd.concat(out).groupby(KEY, observed=True)[V].sum().reset_index()


parts = []
for f in sorted(glob.glob(os.path.join(RAW, 'lead', '*-2022-LEAD-data.zip'))):
    with zipfile.ZipFile(f) as z:
        m = [n for n in z.namelist() if n.endswith('AMI Census Tracts 2022.csv')]
    if not m:
        print('no tract file in', os.path.basename(f)); continue
    c = cells(f, m[0]); parts.append(c)
    print(os.path.basename(f)[:2], len(c), 'cells', c.FIP.nunique(), 'tracts', round(c.UNITS.sum()), 'households')
C = pd.concat(parts, ignore_index=True)
C['FIP'] = C.FIP.str.zfill(11)
C.columns = [c.replace('*', '_x_').replace(' ', '_').lower() for c in C.columns]
C = C.rename(columns={'fip': 'geoid', 'ami150': 'ami', 'ten': 'tenure'})
C.to_parquet(os.path.join(PROC, 'lead_tract_cells.parquet'), index=False)


def summary(c, pre=''):
    """Calculate the number of households, mean income, mean electricity bill and energy burden of each tract."""
    s = c.groupby('geoid')[['units', 'hincp_x_units', 'elep_x_units', 'gasp_x_units', 'fulp_x_units', 'hincp_units', 'elep_units']].sum()
    o = pd.DataFrame(index=s.index)
    o[pre + 'households'] = s.units
    # Each mean is taken over the households that have data for that item.
    o[pre + 'income_per_hh'] = s.hincp_x_units / s.hincp_units.where(s.hincp_units > 0)
    o[pre + 'elec_per_hh'] = s.elep_x_units / s.elep_units.where(s.elep_units > 0)           # USD per year
    # Burden is energy spending as a percentage of income. It is left empty where the mean income is not above
    # 1 USD.
    o[pre + 'elec_burden_pct'] = 100 * s.elep_x_units / s.hincp_x_units.where(s.hincp_x_units > s.hincp_units)
    o[pre + 'energy_burden_pct'] = 100 * (s.elep_x_units + s.gasp_x_units + s.fulp_x_units) / s.hincp_x_units.where(s.hincp_x_units > s.hincp_units)
    return o


L = summary(C).join(summary(C[C.ami.isin(LOW)], 'low_'), how='left')
u = C.groupby('geoid').units.sum()
L['low_income_share'] = C[C.ami.isin(LOW)].groupby('geoid').units.sum().reindex(L.index).fillna(0) / u
L['elec_heat_share'] = C[C.elec_heat].groupby('geoid').units.sum().reindex(L.index).fillna(0) / u
L['single_family_share'] = C[C.bld == 'single'].groupby('geoid').units.sum().reindex(L.index).fillna(0) / u
L['renter_share'] = C[C.tenure == 'REN'].groupby('geoid').units.sum().reindex(L.index).fillna(0) / u
L.reset_index().to_csv(os.path.join(PROC, 'lead_tract.csv'), index=False)
w = L.households
print('tracts', len(L), '| households', round(w.sum()), '| mean bill', round(np.average(L.elec_per_hh.fillna(0), weights=w), 1),
      '| burden %', round(100 * (C.elep_x_units.sum() / C.hincp_x_units.sum()), 3))
