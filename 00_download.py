#!/usr/bin/env python3
"""
Download every source file into data_raw/ (files already there are skipped).

Usage: python 00_download.py [group ...]
Groups: pudl eia census acs hist blockgroups blocks lead govfin nyiso isone miso eiawm spp caiso ercot territories climate extra
No group = all. Every file is logged in data_raw/download_log.csv (url, file, bytes, sha256).
"""
import csv, hashlib, json, os, re, sys, time, calendar, threading
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import requests

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from paths import RAW
RAW = Path(RAW)
UA = {'User-Agent': 'Mozilla/5.0 (Macintosh; Intel Mac OS X 10_15_7) AppleWebKit/605.1.15 (KHTML, like Gecko) Version/17.0 Safari/605.1.15'}
LOG = RAW / 'download_log.csv'
YEARS_LMP = [2022, 2023]          # years of hourly day-ahead prices
S = requests.Session(); S.headers.update(UA)
LOCK = threading.Lock()          # the log is written from several threads

STATES = ('AL AK AZ AR CA CO CT DE DC FL GA HI ID IL IN IA KS KY LA ME MD MA MI MN MS MO MT NE NV NH NJ NM NY NC ND OH OK '
          'OR PA RI SC SD TN TX UT VT VA WA WV WI WY').split()

PUDL = 'https://s3.us-west-2.amazonaws.com/pudl.catalyst.coop/v2026.12.0'
PUDL_TABLES = '''core_eia861__yearly_sales core_eia861__yearly_service_territory out_eia861__yearly_utility_service_territory
core_eia861__yearly_operational_data_misc core_eia861__yearly_operational_data_revenue core_eia861__yearly_reliability
core_eia861__yearly_utility_data_misc core_eia861__yearly_utility_data_nerc core_eia861__yearly_utility_data_rto
core_eia861__yearly_short_form core_eia861__assn_utility core_eia861__assn_balancing_authority
core_eia861__yearly_balancing_authority core_eia861__yearly_mergers core_eia861__yearly_dynamic_pricing
core_eia861__yearly_distribution_systems core_eia861__yearly_net_metering_customer_fuel_class
out_eia__yearly_plants out_eia__yearly_generators out_eia__yearly_utilities out_eia860__yearly_ownership
core_eia__entity_plants core_eia__entity_utilities core_eia__codes_balancing_authorities
out_eia923__yearly_generation_fuel_combined out_eia923__yearly_fuel_receipts_costs
out_ferc1__yearly_operating_revenues_sched300 out_ferc1__yearly_operating_expenses_sched320
out_ferc1__yearly_income_statements_sched114 out_ferc1__yearly_detailed_income_statements
out_ferc1__yearly_sales_by_rate_schedules_sched304 out_ferc1__yearly_rate_base
out_ferc1__yearly_purchased_power_and_exchanges_sched326 out_ferc1__yearly_energy_sources_sched401
out_ferc1__yearly_energy_dispositions_sched401 core_pudl__assn_eia_pudl_utilities core_pudl__assn_ferc1_pudl_utilities
core_pudl__assn_utilities_plants out_rus7__yearly_statement_of_operations out_rus12__yearly_statement_of_operations
out_ferc714__respondents_with_fips out_epacems__yearly_operational_characteristics'''.split()

ACS = 'https://www2.census.gov/programs-surveys/acs/summary_file/2023/table-based-SF'
ACS_TABLES = ['b01003', 'b19013', 'b17001', 'b03002', 'b15003', 'b25077',          # people, income, poverty, race, schooling, home value
              'b25132', 'b25133', 'b25040', 'b25024', 'b25003', 'b25034', 'b25010',  # electricity and gas cost, heating fuel, housing
              'b25018', 'b19001', 'b25002']
CEN = 'https://www2.census.gov'
API = 'https://api.census.gov/data'
# tract tables of earlier censuses, all from the Census Bureau's file server (no key needed):
# 1990 long form (STF3A dBase files), segments 01 (P12), 14 (P80A) and 22 (P117);
# 2000 long form (SF3), files 01 (P1-P14), 06 (P51-P67) and 07 (P68-P91), with the variable list that orders their cells;
# ACS 2006-2010 5-year, tract and block group files of the sequences that hold B03002, B17001 and B19013
STF3A_SEGMENTS = ['01', '14', '22']
SF3_FILES = ['geo', '00001', '00006', '00007']
ACS10 = f'{CEN}/acs2010_5yr/summaryfile'
ACS10_TABLES = ['B03002', 'B17001', 'B19013']
FIPS = ('01 02 04 05 06 08 09 10 11 12 13 15 16 17 18 19 20 21 22 23 24 25 26 27 28 29 30 31 32 33 34 35 36 37 38 39 40 41 42 44 45 46 47 '
        '48 49 50 51 53 54 55 56').split()


def sha(p):
    h = hashlib.sha256()
    with open(p, 'rb') as f:
        for b in iter(lambda: f.read(1 << 20), b''): h.update(b)
    return h.hexdigest()


def logged():
    if not LOG.exists(): return set()
    with open(LOG) as f: return {r['file'] for r in csv.DictReader(f)}


def dl(url, dest, tries=3, quiet=False, **kw):
    """Fetch url into data_raw/dest. Returns True if the file is there afterwards."""
    dest = RAW / dest; dest.parent.mkdir(parents=True, exist_ok=True)
    rel = str(dest.relative_to(RAW))
    if dest.exists() and dest.stat().st_size > 0:
        if rel not in logged(): note(url, dest)
        return True
    tmp = dest.with_suffix(dest.suffix + '.part')
    for k in range(tries):
        try:
            have = tmp.stat().st_size if tmp.exists() else 0     # a broken download carries on where it stopped
            with S.get(url, stream=True, timeout=600, headers={'Range': f'bytes={have}-'} if have else {}, **kw) as r:
                if r.status_code == 404:
                    if not quiet: print('  404', url)
                    return False
                if r.status_code == 416 and have:                # the part file was already whole
                    tmp.rename(dest); note(url, dest); return True
                r.raise_for_status()
                if 'text/html' in r.headers.get('Content-Type', '') and dest.suffix not in ('.html', '.htm'):
                    if not quiet: print('  got a web page, not a file:', url, '->', r.url)   # moved or removed files redirect to a page
                    return False
                with open(tmp, 'ab' if r.status_code == 206 else 'wb') as f:
                    for chunk in r.iter_content(1 << 20): f.write(chunk)
                tmp.rename(dest)
            note(url, dest); return True
        except Exception as e:
            print(f'  try {k + 1} failed: {url} ({type(e).__name__}: {e})'); time.sleep(3 * (k + 1))
    return False


def note(url, dest):
    h = sha(dest)
    with LOCK, open(LOG, 'a', newline='') as f:
        new = f.tell() == 0
        w = csv.writer(f)
        if new: w.writerow(['url', 'file', 'bytes', 'sha256'])
        w.writerow([url, str(dest.relative_to(RAW)), dest.stat().st_size, h])


def par(jobs, n=6, **kw):
    # jobs = [(url, dest), ...]; several at once since some servers are slow per connection
    with ThreadPoolExecutor(n) as ex:
        ok = list(ex.map(lambda j: dl(*j, **kw), jobs))
    print(f'  {sum(ok)} of {len(ok)} files there')
    return ok


def pudl():
    for t in PUDL_TABLES: dl(f'{PUDL}/{t}.parquet', f'pudl/{t}.parquet')
    dl(f'{PUDL}/pudl_parquet_datapackage.json', 'pudl/pudl_parquet_datapackage.json')


def eia():
    # raw EIA-861 files, used to check the PUDL tables
    for y in (2020, 2023): dl(f'https://www.eia.gov/electricity/data/eia861/archive/zip/f861{y}.zip', f'eia861/f861{y}.zip')
    dl('https://www.eia.gov/electricity/data/eia861/zip/f8612024.zip', 'eia861/f8612024.zip') or \
        dl('https://www.eia.gov/electricity/data/eia861/archive/zip/f8612024.zip', 'eia861/f8612024.zip')


def census():
    dl(f'{CEN}/geo/docs/reference/cenpop2020/tract/CenPop2020_Mean_TR.txt', 'census/CenPop2020_Mean_TR.txt')
    dl(f'{CEN}/geo/docs/maps-data/data/gazetteer/2023_Gazetteer/2023_Gaz_tracts_national.zip', 'census/2023_Gaz_tracts_national.zip')
    dl(f'{CEN}/geo/docs/maps-data/data/gazetteer/2020_Gazetteer/2020_Gaz_tracts_national.zip', 'census/2020_Gaz_tracts_national.zip')
    dl(f'{CEN}/geo/docs/maps-data/data/gazetteer/2023_Gazetteer/2023_Gaz_counties_national.zip', 'census/2023_Gaz_counties_national.zip')
    for lev in ('tract', 'county', 'state'):
        dl(f'{CEN}/geo/tiger/GENZ2023/shp/cb_2023_us_{lev}_500k.zip', f'census/cb_2023_us_{lev}_500k.zip')
    dl(f'{CEN}/geo/tiger/GENZ2020/shp/cb_2020_us_county_500k.zip', 'census/cb_2020_us_county_500k.zip')
    dl(f'{CEN}/geo/docs/maps-data/data/rel2020/zcta520/tab20_zcta520_tract20_natl.txt', 'census/tab20_zcta520_tract20_natl.txt')


def listing(u, tries=6):
    # a folder listing of www2.census.gov; one folder is refused unless the request asks for gzip or deflate only,
    # and the server refuses requests for a while after many in a row, so a refused listing is asked for again later
    for k in range(tries):
        r = S.get(u, timeout=120, headers={'Accept-Encoding': 'gzip, deflate'})
        if r.status_code == 200 and 'Request Rejected' not in r.text: return r.text
        time.sleep(30 * (k + 1))
    raise RuntimeError(f'listing refused: {u}')


def par_again(jobs, n=4, rounds=4):
    # par() for the file server: files it refused are fetched again after a pause
    for k in range(rounds):
        ok = par(jobs, n=n)
        jobs = [j for j, o in zip(jobs, ok) if not o]
        if not jobs: return
        time.sleep(60 * (k + 1))
    raise RuntimeError(f'{len(jobs)} files still missing, the first {jobs[0][0]}')


def acs10_sequences():
    """Sequence numbers of the ACS 2006-2010 files that hold ACS10_TABLES, from the lookup file."""
    import pandas as pd
    L = pd.read_csv(RAW / 'census_hist/acs2010/Sequence_Number_and_Table_Number_Lookup.txt', dtype=str, encoding='latin-1')
    L.columns = [c.strip() for c in L.columns]
    return sorted({int(L.loc[L['Table ID'] == t, 'Sequence Number'].dropna().iloc[0]) for t in ACS10_TABLES})


def hist():
    # centres of population of 2000 and 2010 tracts, and the 1990-to-2000 tract relationship file (places 1990 tracts)
    dl(f'{CEN}/geo/docs/reference/cenpop2000/tract/tract_pop.txt', 'census_hist/tract_pop_2000.txt')
    dl(f'{CEN}/geo/docs/reference/cenpop2010/tract/CenPop2010_Mean_TR.txt', 'census_hist/CenPop2010_Mean_TR.txt')
    dl(f'{CEN}/geo/relfiles/tract/us/us2kpop.txt', 'census_hist/us2kpop.txt')
    # 1990: one folder per CD of STF3A (some states span several CDs, some CDs hold several states)
    b = f'{CEN}/census_1990'
    cds = sorted(set(re.findall(r'href="(CD90_3A_[0-9A-Z]+)/"', listing(f'{b}/'))) - {'CD90_3A_PR'})
    jobs = [(f'{b}/{cds[0]}/{f}', f'census_hist/stf3a/{cds[0]}/{f}') for f in ('tables.dbf', 'stf3stru.dbf')]
    for cd in cds:
        names = set(re.findall(r'href="(stf3\d\d[a-z]{2}\.dbf)"', listing(f'{b}/{cd}/'), re.I))
        jobs += [(f'{b}/{cd}/{n}', f'census_hist/stf3a/{cd}/{n.lower()}') for n in sorted(names) if n.lower()[4:6] in STF3A_SEGMENTS]
    print(f'  1990: {len(cds)} CDs, {len(jobs)} files'); par_again(jobs)
    # 2000: one folder per state
    b = f'{CEN}/census_2000/datasets/Summary_File_3'
    dl(f'{API}/2000/dec/sf3/variables.json', 'census_hist/variables_2000.json')
    states = [s for s in set(re.findall(r'href="([A-Z][A-Za-z_]+)/"', listing(f'{b}/'))) if s != 'Puerto_Rico']
    jobs = []
    for st in sorted(states):
        names = set(re.findall(r'href="([a-z]{2}(?:' + '|'.join(SF3_FILES) + r')_uf3\.zip)"', listing(f'{b}/{st}/')))
        jobs += [(f'{b}/{st}/{n}', f'census_hist/sf3_2000/{n}') for n in sorted(names)]
    print(f'  2000: {len(states)} states, {len(jobs)} files'); par_again(jobs)
    # ACS 2006-2010: the lookup file, then for each state the geography file and the needed sequences
    par_again([(f'{ACS10}/Sequence_Number_and_Table_Number_Lookup.txt', 'census_hist/acs2010/Sequence_Number_and_Table_Number_Lookup.txt')])
    seqs = acs10_sequences(); b = f'{ACS10}/2006-2010_ACSSF_By_State_By_Sequence_Table_Subset'
    states = [s for s in set(re.findall(r'href="([A-Z][A-Za-z]+)/"', listing(f'{b}/'))) if s not in ('PuertoRico', 'UnitedStates')]
    jobs = []
    for st in sorted(states):
        u = f'{b}/{st}/Tracts_Block_Groups_Only'; names = listing(f'{u}/')
        want = re.findall(r'href="(g20105[a-z]{2}\.txt)"', names) + [n for n in re.findall(r'href="(20105[a-z]{2}(\d{4})000\.zip)"', names) if int(n[1]) in seqs]
        jobs += [(f'{u}/{n if isinstance(n, str) else n[0]}', f'census_hist/acs2010/{n if isinstance(n, str) else n[0]}') for n in want]
    print(f'  2010: {len(states)} states, sequences {seqs}, {len(jobs)} files'); par_again(jobs)


def blockgroups():
    # centres of population of block groups: 2020 and 2010 in one national file each, 2000 in one file per state
    dl(f'{CEN}/geo/docs/reference/cenpop2020/blkgrp/CenPop2020_Mean_BG.txt', 'census/CenPop2020_Mean_BG.txt')
    dl(f'{CEN}/geo/docs/reference/cenpop2010/blkgrp/CenPop2010_Mean_BG.txt', 'census_hist/CenPop2010_Mean_BG.txt')
    par_again([(f'{CEN}/geo/docs/reference/cenpop2000/blkgrp/bg_{f}_{s.lower()}.txt', f'census_hist/blkgrp_2000/bg_{f}_{s.lower()}.txt')
               for f, s in zip(FIPS, STATES)])


def blocks():
    # 2020 census blocks: the redistricting file of each state, whose geographic header gives each block's population,
    # housing units and internal point
    b = f'{CEN}/programs-surveys/decennial/2020/data/01-Redistricting_File--PL_94-171'
    # the server refuses the plain listing of this folder but serves it sorted, with a query string
    states = [s for s in set(re.findall(r'href="([A-Z][A-Za-z_]+)/"', listing(f'{b}/?C=N;O=A'))) if s not in ('Puerto_Rico', 'National')]
    jobs = []
    for st in sorted(states):
        jobs += [(f'{b}/{st}/{n}', f'census/pl2020/{n}') for n in sorted(set(re.findall(r'href="([a-z]{2}2020\.pl\.zip)"', listing(f'{b}/{st}/'))))]
    print(f'  {len(states)} states, {len(jobs)} files'); par_again(jobs)


def acs():
    for t in ACS_TABLES: dl(f'{ACS}/data/5YRData/acsdt5y2023-{t}.dat', f'acs2023/acsdt5y2023-{t}.dat')
    for f in ('Geos20235YR.txt', 'ACS20235YR_Table_Shells.txt'): dl(f'{ACS}/documentation/{f}', f'acs2023/{f}')


def lead():
    # DOE LEAD tool 2022, one zip per state (tract, county and state files inside)
    par([(f'https://data.openei.org/files/6219/{s}-2022-LEAD-data.zip', f'lead/{s}-2022-LEAD-data.zip') for s in STATES], n=16)


def govfin():
    # 2022 Census of Governments, finance, one row per government and item
    # the zip holds the finance file, the ID file (Fin_PID: name, type, county) and the technical documentation
    dl(f'{CEN}/programs-surveys/gov-finances/tables/2022/2022_Individual_Unit_File.zip', 'govfinance/2022_Individual_Unit_File.zip')
    dl(f'{CEN}/programs-surveys/gov-finances/tables/2022/2022_methodology.pdf', 'govfinance/2022_methodology.pdf')
    # the same file of the 2017 and 2012 Censuses of Governments, to follow counties through plant openings
    dl(f'{CEN}/programs-surveys/gov-finances/tables/2017/2017_Individual_Unit_File.zip', 'govfinance/2017_Individual_Unit_File.zip')
    dl(f'{CEN}/programs-surveys/gov-finances/tables/2012/summary-tables/2012_Individual_Unit_file.zip', 'govfinance/2012_Individual_Unit_File.zip')
    # county population estimates, to put the taxes of 2012, 2017 and 2022 per resident
    dl(f'{CEN}/programs-surveys/popest/datasets/2010-2019/counties/totals/co-est2019-alldata.csv', 'govfinance/co-est2019-alldata.csv')
    dl(f'{CEN}/programs-surveys/popest/datasets/2020-2024/counties/totals/co-est2024-alldata.csv', 'govfinance/co-est2024-alldata.csv')
    # list of every government unit with FIPS codes (Census of Governments, organization)
    dl(f'{CEN}/programs-surveys/gus/datasets/2022/govt_units_2022.ZIP', 'govfinance/govt_units_2022.zip')
    dl(f'{CEN}/programs-surveys/gus/datasets/2022/2022_gov_org_meth_tech_doc.pdf', 'govfinance/2022_gov_org_meth_tech_doc.pdf')
    # item codes
    m = f'{CEN}/programs-surveys/gov-finances/technical-documentation/classification-manual'
    for f in ('2006_classification_manual.pdf', 'Finance_Aggregate_Lines_2021.xlsx', 'methodology_for_summary_tabulations_2020-Present.xls'):
        dl(f'{m}/{f}', f'govfinance/{f}')


def months(y):
    return [(y, m) for m in range(1, 13)]


def days(y):
    return [(y, m, d) for m in range(1, 13) for d in range(1, calendar.monthrange(y, m)[1] + 1)]


def nyiso():
    b = 'http://mis.nyiso.com/public/csv'
    dl(f'{b}/generator/generator.csv', 'wholesale/nyiso/generator.csv')
    par([(f'{b}/damlbmp/{y}{m:02d}01damlbmp_{k}_csv.zip', f'wholesale/nyiso/{y}{m:02d}01damlbmp_{k}_csv.zip')
         for y0 in YEARS_LMP for y, m in months(y0) for k in ('gen', 'zone')], n=4)


def isone():
    S.get('https://www.iso-ne.com/isoexpress/web/reports/pricing/-/tree/lmps-da-hourly', timeout=60)   # sets the cookies
    # hourly zonal load and prices, one workbook a year (the EIA files have no ISO-NE load)
    for y, f in ((2022, '2022/02'), (2023, '2023/02')):
        dl(f'https://www.iso-ne.com/static-assets/documents/{f}/{y}_smd_hourly.xlsx', f'wholesale/isone/{y}_smd_hourly.xlsx')
    # day-ahead LMP at every node, zone and hub, one file a day (the address redirects once)
    par([(f'https://www.iso-ne.com/static-transform/csv/histRpts/da-lmp/WW_DALMP_ISO_{y}{m:02d}{d:02d}.csv',
          f'wholesale/isone/WW_DALMP_ISO_{y}{m:02d}{d:02d}.csv') for y0 in YEARS_LMP for y, m, d in days(y0)], n=4, quiet=True)


def miso():
    # older months are kept as one zip per month; recent ones only as daily files
    b = 'https://docs.misoenergy.org/marketreports'
    for y0 in YEARS_LMP:
        for y, m in months(y0):
            if dl(f'{b}/{y}{m:02d}_da_expost_lmp_csv.zip', f'wholesale/miso/{y}{m:02d}_da_expost_lmp_csv.zip', quiet=True): continue
            n = calendar.monthrange(y, m)[1]
            par([(f'{b}/{y}{m:02d}{d:02d}_da_expost_lmp.csv', f'wholesale/miso/{y}{m:02d}{d:02d}_da_expost_lmp.csv')
                 for d in range(1, n + 1)], n=4, quiet=True)


def eiawm():
    # EIA wholesale electricity market data: hourly day-ahead prices at zones and hubs, and hourly load
    # EIA keeps zones or hubs, not both, for most markets; ISO-NE load is not there (taken from ISO-NE below)
    b = 'https://www.eia.gov/electricity/wholesalemarkets/csv'
    KINDS = dict(caiso=('lmp_da_hr_zones', 'load_act_hr'), ercot=('lmp_da_hr_hubs', 'load_act_hr'),
                 isone=('lmp_da_hr_zones', 'lmp_da_hr_hubs'), miso=('lmp_da_hr_hubs', 'load_act_hr'),
                 nyiso=('lmp_da_hr_zones', 'load_act_hr'), pjm=('lmp_da_hr_zones', 'lmp_da_hr_hubs', 'load_act_hr'),
                 spp=('lmp_da_hr_hubs', 'load_act_hr'))
    par([(f'{b}/{iso}_{k}_{y}.csv', f'wholesale/eia/{iso}_{k}_{y}.csv') for iso, ks in KINDS.items() for k in ks for y in YEARS_LMP], n=4)


def territories():
    # HIFLD "Electric Retail Service Territories" (ORNL; one polygon per utility, ID = EIA utility ID). HIFLD Open closed,
    # so this reads the last HIFLD release (YEAR 2022) from a public copy kept by the National Broadband Availability Map
    import json
    b = 'https://services3.arcgis.com/OYP7N6mAJJCyH6hd/arcgis/rest/services/Electric_Retail_Service_Territories_HIFLD/FeatureServer/0'
    dest = RAW / 'service_territories' / 'Electric_Retail_Service_Territories.geojson'
    if dest.exists():
        note_once(b, dest); return
    dest.parent.mkdir(parents=True, exist_ok=True)
    meta = S.get(b, params={'f': 'json'}, timeout=120).json()
    (dest.parent / 'Electric_Retail_Service_Territories_layer.json').write_text(json.dumps(meta, indent=1))
    n = S.get(f'{b}/query', params={'where': '1=1', 'returnCountOnly': 'true', 'f': 'json'}, timeout=120).json()['count']
    feats, k = [], 100
    for off in range(0, n, k):
        for t in range(4):
            try:
                r = S.get(f'{b}/query', params={'where': '1=1', 'outFields': '*', 'outSR': 4326, 'orderByFields': 'OBJECTID',
                                                'resultOffset': off, 'resultRecordCount': k, 'f': 'geojson'}, timeout=600)
                feats += r.json()['features']; break
            except Exception as e:
                print('  retry', off, type(e).__name__); time.sleep(5 * (t + 1))
        else:
            raise RuntimeError(f'page at {off} failed')
        print(f'  territories {len(feats)} / {n}')
    assert len(feats) == n, (len(feats), n)
    tmp = dest.with_suffix('.part')
    tmp.write_text(json.dumps({'type': 'FeatureCollection', 'features': feats}))
    tmp.rename(dest); note(b, dest)


def spp():
    # SPP day-ahead LMP by settlement location (resource nodes, hubs, zones); one zip per past year, public file browser
    b = 'https://portal.spp.org/file-browser-api'
    for y in YEARS_LMP:
        L = S.get(f'{b}/', params={'fsName': 'da-lmp-by-settlement-location', 'path': f'/{y}', 'type': 'folder'},
                  headers={'Accept': 'application/json'}, timeout=120).json()
        for f in L:
            if f['type'] == 'file':
                dl(f"{b}/download/da-lmp-by-settlement-location?path={requests.utils.quote(f['path'], safe='')}", f"wholesale/spp/{f['name']}")


def caiso():
    # CAISO OASIS day-ahead LMP at every pricing node, one request per day; OASIS keeps only about 39 months,
    # so walk back from the last day until a day comes back empty
    import zipfile, io
    for y, m, d in reversed([t for y0 in YEARS_LMP for t in days(y0)]):
        dest = f'wholesale/caiso/{y}{m:02d}{d:02d}_PRC_LMP_DAM.zip'
        if (RAW / dest).exists(): continue
        a = f'{y}{m:02d}{d:02d}'; e = time.strftime('%Y%m%d', time.gmtime(calendar.timegm((y, m, d, 12, 0, 0)) + 86400))
        u = ('https://oasis.caiso.com/oasisapi/SingleZip?queryname=PRC_LMP&version=12&market_run_id=DAM&grp_type=ALL_APNODES'
             f'&resultformat=6&startdatetime={a}T08:00-0000&enddatetime={e}T08:00-0000')
        # fixed 08:00 UTC windows: in summer a file starts at 01:00 local time; rows carry OPR_DT and OPR_HR
        for t in range(4):
            time.sleep(6 + 30 * t)                          # OASIS refuses requests closer than 5 s apart
            r = S.get(u, timeout=600)
            z = zipfile.ZipFile(io.BytesIO(r.content))
            if any(n.endswith('.csv') for n in z.namelist()): break
            err = z.read(z.namelist()[0]).decode('utf-8', 'ignore')
            if '<m:ERR_CODE>1000<' in err: break              # 1000 = no data for this day; other codes: wait and ask again
        if not any(n.endswith('.csv') for n in z.namelist()):
            print('  CAISO: no data before', a); break
        (RAW / dest).parent.mkdir(parents=True, exist_ok=True); (RAW / dest).write_bytes(r.content); note(u, RAW / dest)


def ercot():
    # ERCOT day-ahead prices at load zones and hubs, one workbook a year (resource-node prices are kept only a month)
    L = S.get('https://www.ercot.com/misapp/servlets/IceDocListJsonWS', params={'reportTypeId': 13060}, timeout=120).json()
    for x in L['ListDocsByRptTypeRes']['DocumentList']:
        x = x['Document']
        if any(x['FriendlyName'] == f'DAMLZHBSPP_{y}' for y in YEARS_LMP):
            dl(f"https://www.ercot.com/misdownload/servlets/mirDownload?doclookupId={x['DocID']}", f"wholesale/ercot/{x['FriendlyName']}.zip")


def climate():
    # NOAA nClimDiv county degree days and temperature; the file names carry the processing date, so read the folder first
    import re
    b = 'https://www.ncei.noaa.gov/monitoring-content/data/us/climdiv/monthly/current/'
    names = set(re.findall(r'href="([^"?/][^"]*)"', S.get(b, timeout=120).text))
    keep = [n for n in names if re.match(r'climdiv-(norm-)?(hdd|cdd|tmp)ccy-v', n)]
    keep += [n for n in ('county-readme.txt', 'normals-readme.txt', 'county-to-climdivs.txt', 'procdate.txt') if n in names]
    for n in sorted(keep): dl(b + n, f'climate/{n}')


def note_once(url, dest):
    if str(dest.relative_to(RAW)) not in logged(): note(url, dest)


def extra():
    # files whose address had to be looked up by hand; see data_raw/README.md
    for url, dest in EXTRA: dl(url, dest)


EXTRA = [
    # (url, path under data_raw)
    # NREL / OpenEI average residential, commercial and industrial rates by utility and zip code, from EIA-861
    ('https://data.openei.org/files/8563/iou_zipcodes_2024.csv', 'openei_zip/iou_zipcodes_2024.csv'),
    ('https://data.openei.org/files/8563/non_iou_zipcodes_2024.csv', 'openei_zip/non_iou_zipcodes_2024.csv'),
    ('https://data.openei.org/files/6225/iou_zipcodes_2023.csv', 'openei_zip/iou_zipcodes_2023.csv'),
    ('https://data.openei.org/files/6225/non_iou_zipcodes_2023.csv', 'openei_zip/non_iou_zipcodes_2023.csv'),
    # EPA eGRID2023 (2023 data), revision 2, and its technical guide
    ('https://www.epa.gov/system/files/documents/2025-06/egrid2023_data_rev2.xlsx', 'egrid/egrid2023_data_rev2.xlsx'),
    ('https://www.epa.gov/system/files/documents/2025-01/egrid2023_technical_guide.pdf', 'egrid/egrid2023_technical_guide.pdf'),
    # EJScreen 2024 (version 2.32) by census tract; EPA took it down, these are the Internet Archive copies of the EPA files
    ('https://web.archive.org/web/20240928023813id_/https://gaftp.epa.gov/ejscreen/2024/2.32_August_UseMe/EJScreen_2024_Tract_with_AS_CNMI_GU_VI.csv.zip',
     'ejscreen/EJScreen_2024_Tract_with_AS_CNMI_GU_VI.csv.zip'),
    ('https://web.archive.org/web/20240928184950id_/https://gaftp.epa.gov/ejscreen/2024/2.32_August_UseMe/EJScreen_2024_Tract_Percentiles_Columns.xlsx',
     'ejscreen/EJScreen_2024_Tract_Percentiles_Columns.xlsx'),
    ('https://www.epa.gov/system/files/documents/2024-07/ejscreen-tech-doc-version-2-3.pdf', 'ejscreen/ejscreen-tech-doc-version-2-3.pdf'),
    # LBNL Utility-Scale Solar 2025 data update: wholesale energy and capacity value of each solar project, from nodal prices
    ('https://data.openei.org/files/8541/Project-level%20annual%20energy%20and%20capacity%20value%20estimates%20through%202024.xlsx',
     'lbnl/Project-level annual energy and capacity value estimates through 2024.xlsx'),
    ('https://data.openei.org/files/8541/User%20guide%20for%20Utility-Scale%20Solar%20Generation%20and%20Market%20Value%20Data%20File%202025.pdf',
     'lbnl/User guide for Utility-Scale Solar Generation and Market Value Data File 2025.pdf'),
    ('https://data.openei.org/files/8541/2025%20Utility-Scale%20Solar%20Data%20Update%20%281%29.xlsx', 'lbnl/2025 Utility-Scale Solar Data Update.xlsx'),
]

GROUPS = dict(pudl=pudl, eia=eia, census=census, acs=acs, hist=hist, blockgroups=blockgroups, blocks=blocks, lead=lead, govfin=govfin, nyiso=nyiso, isone=isone, miso=miso,
              eiawm=eiawm, spp=spp, caiso=caiso, ercot=ercot, territories=territories, climate=climate, extra=extra)

if __name__ == '__main__':
    todo = sys.argv[1:] or list(GROUPS)
    for g in todo:
        print('==', g); GROUPS[g]()
    n = sum(1 for _ in open(LOG)) - 1 if LOG.exists() else 0
    print('files logged:', n)
