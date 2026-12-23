# Power plant siting, socioeconomic disparities and residential electricity prices: a tract-level analysis of the United States

<p align="center">
  <a href="LICENSE"><img src="https://img.shields.io/badge/license-MIT-2b6cb0?style=for-the-badge" alt="MIT License"></a>
  <a href="https://www.python.org/downloads/"><img src="https://img.shields.io/badge/Python-3.13-3776AB?style=for-the-badge&logo=python&logoColor=white" alt="Python 3.13"></a>
</p>

<p align="center">
  <img src="assets/poster.png" alt="Drawing of a coal plant with small worn houses next to it, and a county courthouse with larger houses farther away. On each side a balance weighs the same electricity price against coins: two coins by the plant, seven in the county." width="900">
</p>

<p align="center"><em>Replication code and data for measuring poverty and electricity prices near US power plants.</em></p>

---

## Main Findings

Plants = 25 MW or more, operating at the end of 2022 unless the row says otherwise. Price = average residential revenue per kWh of the utility. Log points = 100 x the log difference.

| | Value | File |
|---|---|---|
| Share of US residents in the counties that hold 40% of capacity, 1990 and 2024 | 2.3% and 3.0% | `results/host_concentration.csv` |
| New capacity opened in counties poorer than their state, 1985-1994 and 2015-2024 | 42% and 57% | `results/host_dynamics.csv` |
| Poverty rate within 5 km of operating plants minus the rest of the state, 1990 census and ACS 2019-2023 | 5.7 (s.e. 0.5) and 4.4 (s.e. 0.5) points | `results/siting_gaps.csv` |
| Same, plants opened 2015-2024 | 1.0 (s.e. 0.5) points | `results/siting_gaps.csv` |
| Residential price within 2 km and beyond 25 km of a plant | 20.1 and 14.4 cents/kWh | `results/band_profile.csv` |
| Share of the price difference that lies between states | 95% | `results/gap_decomposition.csv` |
| Price within 2 km minus beyond 25 km, same state, density and income, 2022 | +0.1 (s.e. 2.7) log points | `results/price_gradient.csv` |
| Same, without New York | -3.0 (s.e. 1.3) log points | `results/loso_price_gradient.csv` |
| Same within counties, 2022 | -3.8 (s.e. 1.3) log points | `results/price_gradient.csv` |
| Same within counties, public power and investor-owned utilities | -5.3 (s.e. 1.7) and -0.6 (s.e. 0.6) log points | `results/loso_price_gradient.csv` |
| Public power within counties, each county left out in turn | -5.6 to -3.9 log points | `results/public_power_loco.csv` |
| Public power within counties, posted tariff and average price on the same tracts | -1.2 (s.e. 1.8) and -3.2 (s.e. 1.6) log points | `results/urdb_gradients.csv` |
| Residential rate records in force in 2022, and those with a price or credit set by distance to a plant | 6,013 and none | `results/urdb_counts.csv`, `results/urdb_host_terms.csv`, `results/urdb_distance_terms.csv` |
| Zone price within 5 km minus beyond 5 km, six utilities with price zones | -0.8% to +0.4% | `results/zone_near_far.csv` |
| Reported bill within 2 km minus beyond 25 km, same state, housing and climate | +0.4 (s.e. 1.1) log points | `results/bill_gradient.csv` |
| Host utility price after a plant of 100 MW or more opens | +0.1 (s.e. 0.7) log points | `results/event_study_pooled.csv` |
| Credit of 25% of the bill within 2 km: households reached (paying their own bill), cost a year at reported and at utility bills, added to other bills | 4.0 (3.6) million, 1.6 and 1.4 billion USD, 0.7% | `results/credit_flat.csv` |

## 1. System Requirements

### Software Dependencies

Python 3.13 with the packages in [`requirements.txt`](requirements.txt): numpy, pandas, pyarrow, scipy, scikit-learn, geopandas, shapely, pyproj, pyogrio, matplotlib, statsmodels, openpyxl, xlrd and requests.

### Tested On

| System | Python | Result |
|---|---|---|
| macOS (Apple silicon) | 3.13 | full run from raw data |

### Hardware

A laptop with 16 GB of memory. The raw files take about 20 GB of disk.

## 2. Installation Guide

```bash
# 1. Create an environment
python3.13 -m venv ~/.venvs/pp && source ~/.venvs/pp/bin/activate

# 2. Install the packages, from this folder
pip install -r requirements.txt
```

## 3. Demo

Nothing to run for a quick look: the tables are in `results/` and the figures in `figures/`. To rerun one step on the stored tables:

```bash
python 12_credit.py        # a few seconds, reads data_processed/tracts.parquet, tract_block_bands.parquet and plants.csv (all in the repository)
```

The levy step of `12_credit.py` also needs the 2020 census blocks (`python 00_download.py blocks`, about 1.5 GB). Without them the script skips that step, says so and writes the other tables.

## 4. Instructions for Use

### Full Reproduction

```bash
bash run_all.sh                       # downloads the raw files first (about 20 GB)
PP_SKIP_DOWNLOAD=1 bash run_all.sh    # when data_raw/ is already filled
```

Scripts are numbered in run order. Each starts with a short header listing its outputs.

#### Pipeline 1: Utilities, plants and tracts

| Script | What it does | Writes |
|---|---|---|
| `00_download.py` | gets every raw file, log with size and SHA-256 | `data_raw/`, `data_raw/download_log.csv` |
| `01_utilities.py` | price, bill and use by utility, state and year (EIA-861), bundled-only price, retail choice states | `data_processed/utility_year.csv`, `utility_county.parquet`, `county_price.csv`, `state_choice.csv` |
| `02_plants.py` | plants operating in each year, openings and retirements | `data_processed/plants.csv`, `plant_year.parquet`, `plant_events.csv` |
| `03_tracts_acs.py` | ACS tract table: people, income, housing, reported electricity cost | `data_processed/tract_acs.csv` |
| `03c_tracts_hist.py` | tracts of the 1990 and 2000 censuses and ACS 2006-2010: people, poverty, income, race, centre of population | `data_processed/tracts_hist.parquet` |
| `04_tracts_lead.py` | LEAD tract table: spending and income by income band | `data_processed/lead_tract.csv`, `lead_tract_cells.parquet` |
| `05_territories.py` | which utility serves each tract (county lists + mapped territories), plus runs with other costs and ties reversed | `data_processed/tract_utility.csv`, `tract_utility_shares.parquet`, `tract_utility_shares_alt.parquet`, `plant_utility.csv`, `results/territory_check.csv` |
| `06_tracts.py` | tract table: distances to plants, prices, bills | `data_processed/tracts.parquet` |
| `06b_territory_check.py` | allocation of tracts to utilities vs the utilities listed for each ZIP code (NREL) | `results/allocation_validation.csv`, `data_processed/tract_price_zip.csv` |
| `06c_block_bands.py` | share of each tract's residents in each distance band, from 2020 census blocks | `data_processed/tract_block_bands.parquet`, `plant_blocks.csv` |

#### Pipeline 2: Results

| Script | What it does | Writes (in `results/`) |
|---|---|---|
| `07_gradients.py` | prices, bills and burden by distance band, by ownership type and by year | `band_profile`, `band_profile_centres`, `price_gradient`, `price_inference`, `bill_gradient`, `bill_decomposition`, `burden_gradient`, `burden_by_income`, `gap_decomposition`, `choice_variance`, `state_gradient`, `own_utility_gradient`, `gradient_by_year`, `gradient_by_year_groups`, `gradient_periods`, `county_price_spread`, `poverty_near_plants`, `poverty_by_state`, `band_share_distribution` |
| `07d_leave_one_out.py` | price near plants with each state left out, by operator of the nearest plant, yearly series without New York, prices of public utilities in host areas, New York households near plants by utility | `loso_price_gradient`, `price_own_plant`, `gradient_periods_ny`, `host_utility_prices`, `new_york_near_plants` |
| `07e_rate_schedules.py` | standard residential bill of each utility from its rate schedules (URDB), tariff price by distance band, schedules that name a host, plant or credit, and the rule of that search | `urdb_counts`, `urdb_host_terms`, `urdb_standard_bill_2022`, `urdb_coverage`, `urdb_vs_eia861`, `urdb_gradients`, `urdb_composition`, `urdb_loso`, `urdb_zone_schedules`, `urdb_search_rule` |
| `07f_rate_zones.py` | price zones inside six utilities: zone price near plants vs farther | `zone_prices`, `zone_near_far`, `zone_gradients` |
| `07g_bill_check.py` | July-2022 bills from tariff documents vs URDB and EIA-861, inventory of host-benefit programmes by kind of payment and who receives it | `bill_check`, `bill_check_summary`, `host_programs`, `host_programs_by_form` |
| `07h_public_power.py` | public power near plants: each allocation with the sample fixed and with it redefined, each county left out, owner type x distance, tracts served by one utility, tracts where the mapped territory and the ZIP list agree; p-values also from a wild cluster bootstrap with the null imposed | `public_power_checks`, `public_power_loco` |
| `07i_price_checks.py` | equivalence margins and p values from the wild cluster bootstrap with and without New York, short-form utilities left out, public power in counties with residents at both distances against the other counties; start years of the rate records, the host terms over the records of every year and on the text of the host-benefit programmes, standard schedules that name a place, words for a distance and the comment fields of the 2022 records | `price_checks`, `public_power_interaction`, `urdb_dates`, `urdb_term_checks`, `urdb_place_rates`, `urdb_distance_terms` |
| `08_hosting.py` | price and bill of utilities that host generation | `hosting_utilities`, `hosting_groups`, `hosting_cross_section`, `hosting_cross_section_25mw`, `hosting_panel` |
| `09_event_study.py` | utility price around plant openings and retirements, p adjusted over the subgroups, hosts with a single opening or retirement in six years | `event_study_paths`, `event_study_pooled`, `event_study_sample` |
| `10_wholesale.py` | day-ahead price at plant nodes vs load zone, matched vs unmatched plants | `node_basis_plants`, `node_basis_summary`, `node_basis_households`, `node_match` |
| `11_returns_costs.py` | property tax of host counties (2022 and 2012-2022 panel), air quality, emissions and SAIDI by band | `host_county_taxes`, `host_county_groups`, `host_county_tax_panel`, `costs_by_band`, `costs_gradient` |
| `12_credit.py` | cost of a bill credit by distance and who gets it, levy on generation with credits capped at the bill, credits aimed at low-income households or graded by technology | `credit_flat`, `credit_recipients`, `credit_levy`, `credit_targeted` |
| `12b_siting.py` | poverty, income and people of colour within 5 km of plants operating, opened and closed, 1985-2024 | `siting_gaps`, `siting_sites` |
| `12c_blocks.py` | residents near plants from blocks and block groups vs tract centres | `blocks_bands`, `blocks_plants` |
| `12d_host_counties.py` | concentration of capacity among counties, 1990-2024, the counties where new capacity opened, and the shares of counties, land and residents poorer than their state that the receiving counties are compared with | `host_concentration`, `host_lorenz`, `host_dynamics`, `host_profile` |
| `12e_new_sites.py` | residents within 5 km of sites opened in each decade from 2020 blocks, residents per site and per GW, poverty of blocks near new sites only, older sites only, both or none, storage counted apart | `new_sites_residents`, `new_sites_poverty`, `new_sites_capacity`, `new_sites_storage` |

#### Pipeline 3: Checks and figures

| Script | What it does | Writes |
|---|---|---|
| `13_validation.py` | checks on the data and main results, one row each | `results/validation.csv`, `results/validation_placebo.csv` |
| `14_figures.py` | paper Figures 1-7, S1-S4 and S9 | `figures/fig01` to `fig07`, `figS1` to `figS4`, `figS9` |
| `15_map_layers.py` | layers for the QGIS project: plants, tract centres, counties, states | `qgis/power_people.gpkg` |
| `16_maps.py` | supplement maps: tract price, county capacity and property tax, node prices, bill credit | `figures/figS5` to `figS8` |

`common.py` = shared routines (distances, weighted stats, regression with absorbed fixed effects), `inference.py` = wild cluster bootstrap, equivalence margin and spatial standard errors, `did.py` = event-study estimators, `figstyle.py` = figure style, `paths.py` = folders.

### Expected Run Time (Full Reproduction)

About 30 minutes on a laptop once the raw files are in `data_raw/`, mostly the census blocks (`06c_block_bands.py`, `12c_blocks.py`) and the 1,000 placebo draws (`13_validation.py`). Download time depends on the connection.

### Figures in the paper

| Figure | File | Tables behind it |
|---|---|---|
| 1 | `figures/fig01_capacity_by_county.png` | `host_lorenz` |
| 2 | `figures/fig02_residents_by_distance.png` | `band_profile`; maps from `plants`, `tracts`, `tract_block_bands` |
| 3 | `figures/fig03_siting_since_1985.png` | `siting_sites`, `siting_gaps` |
| 4 | `figures/fig04_price_by_distance.png` | `band_profile`, `price_gradient`, `gradient_by_year`, `gradient_by_year_groups` |
| 5 | `figures/fig05_bills_and_burden.png` | `band_profile`, `bill_gradient`, `burden_by_income` |
| 6 | `figures/fig06_plant_openings.png` | `hosting_groups`, `event_study_paths` |
| 7 | `figures/fig07_bill_credit.png` | `credit_flat`, `credit_levy` |
| S1 | `figures/figS1_state_maps.png` | `state_gradient`, `poverty_by_state` |
| S2 | `figures/figS2_price_by_state_and_year.png` | `state_gradient`, `gradient_by_year` |
| S3 | `figures/figS3_property_tax_and_air.png` | `host_county_groups`, `host_county_taxes`, `costs_gradient` |
| S4 | `figures/figS4_node_prices.png` | `node_basis_summary` |
| S5 | `figures/figS5_price_map.png` | `tracts`, `plants` |
| S6 | `figures/figS6_tax_map.png` | `county_finance` |
| S7 | `figures/figS7_node_map.png` | `node_basis_plants` |
| S8 | `figures/figS8_credit_map.png` | `tracts`, `tract_block_bands` (credit of 25% within 5 km, paid inside each utility) |
| S9 | `figures/figS9_counties_over_time.png` | `host_concentration`, `host_dynamics` |

## Directory Structure

```
Power_People/
├── 00_download.py ... 16_maps.py scripts, in the order they run
├── common.py, inference.py, did.py, figstyle.py, paths.py
├── run_all.sh
├── requirements.txt
├── assets/            poster.png
├── data_raw/           raw files (README.md = sources, download_log.csv = files)
├── data_processed/     tables built by scripts 01-06c and 10-11, and by hand (README.md)
├── results/            result tables
├── figures/            figures as PNG
└── qgis/               power_people.qgz (plants, tract centres by band, counties, states)
```

## Data Sources

All inputs are public. [`data_raw/README.md`](data_raw/README.md) lists each source with publisher, content, folder, address and licence.
**Users are responsible for complying with the terms of use for each data source they access.**

- Utilities, prices and plants: EIA-861, EIA-860 and EIA-923 (PUDL, Catalyst Cooperative), HIFLD retail service territories, NREL utility rates by ZIP code (OpenEI, 2023), Utility Rate Database (OpenEI), eGRID
- Wholesale prices: NYISO, ISO-NE and MISO day-ahead prices at generator nodes and load zones, 2022 and 2023
- Households and places: ACS 2019-2023 tracts, 1990 STF3A, 2000 SF3 and ACS 2006-2010 tracts, DOE LEAD 2022, tract and block-group centres of population, 2020 blocks, ZCTA-tract relationship file, Censuses of Governments 2012, 2017, 2022 + county population estimates, EJScreen 2024, NOAA county degree days

HIFLD Open has closed and EPA has removed EJScreen. `00_download.py` reads the last HIFLD territories from a public ArcGIS copy and EJScreen 2024 from Internet Archive copies of the EPA files. These two inputs and the copy of the Utility Rate Database used (OpenEI updates it) are archived at Zenodo: **DOI to be added**.

Six tables in `data_processed/` were built by hand: price zones of six utilities, July-2022 bills of 14 utilities, a non-exhaustive inventory of 28 host-benefit programmes with the four leads left out of it, and two reviews of the rate records, one of those that name a host, plant or credit and one of those with a word for a distance or a term in a comment field. [`data_processed/README.md`](data_processed/README.md) gives their sources.

`data_processed/generators.csv` (EIA-860 units) is built by `01_build_plants.py` of the companion repository [Locational-dynamics-of-US-electricity-generation](https://github.com/MinistryOfShaurya/Locational-dynamics-of-US-electricity-generation).

`00_download.py` also gets files that no script reads (SPP, CAISO and ERCOT prices, the EIA wholesale market files, LBNL solar values). They are marked in `data_raw/README.md`.

## License

MIT. See [`LICENSE`](LICENSE).
