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

Unless a row says otherwise, "plants" are power plants with a capacity of 25 MW or more that were operating at the end of 2022. The price is the utility's average residential revenue per kWh. A difference in log points is 100 times the difference in logs.

| Finding | Value | File |
|---|---|---|
| Share of US residents who live in the counties that hold 40% of capacity, 1990 and 2024 | 2.3% and 3.0% | `results/host_concentration.csv` |
| Share of new capacity that opened in counties poorer than their state, 1985-1994 and 2015-2024 | 42% and 57% | `results/host_dynamics.csv` |
| Difference in the poverty rate between residents within 5 km of operating plants and the rest of the state, 1990 census and ACS 2019-2023 | 5.7 (standard error 0.5) and 4.4 (standard error 0.5) percentage points | `results/siting_gaps.csv` |
| The same difference for plants opened in 2015-2024 | 1.0 (standard error 0.5) percentage points | `results/siting_gaps.csv` |
| Residential price within 2 km of a plant and beyond 25 km | 20.1 and 14.4 cents/kWh | `results/band_profile.csv` |
| Share of this price difference that lies between states | 95% | `results/gap_decomposition.csv` |
| Price within 2 km compared with the price beyond 25 km in the same state, after controlling for density and income, 2022 | +0.1 (standard error 2.7) log points | `results/price_gradient.csv` |
| The same comparison without New York | -3.0 (standard error 1.3) log points | `results/loso_price_gradient.csv` |
| The same comparison within counties, 2022 | -3.8 (standard error 1.3) log points | `results/price_gradient.csv` |
| The same comparison within counties, for public power and for investor-owned utilities | -5.3 (standard error 1.7) and -0.6 (standard error 0.6) log points | `results/loso_price_gradient.csv` |
| Range of the public power estimate within counties when each county is left out in turn | -5.6 to -3.9 log points | `results/public_power_loco.csv` |
| Public power estimate within counties on the same tracts, using the posted tariff and using the average price | -1.2 (standard error 1.8) and -3.2 (standard error 1.6) log points | `results/urdb_gradients.csv` |
| Number of residential rate records in force in 2022, and number of those that set a price or credit by distance to a plant | 6,013 and none | `results/urdb_counts.csv`, `results/urdb_host_terms.csv`, `results/urdb_distance_terms.csv` |
| Zone price in tracts within 5 km of a plant compared with tracts beyond 5 km, in the six utilities with price zones | -0.8% to +0.4% | `results/zone_near_far.csv` |
| Reported bill within 2 km compared with the bill beyond 25 km in the same state, after controlling for housing and climate | +0.4 (standard error 1.1) log points | `results/bill_gradient.csv` |
| Change in the host utility's price after a plant of 100 MW or more opens | +0.2 (standard error 0.8) log points | `results/event_study_pooled.csv` |
| Bill credit of 25% for households within 2 km of a plant: number of households reached (and number that pay their own bill), yearly cost based on reported bills and on utility bills, and percentage added to other bills | 4.0 (3.6) million, 1.6 and 1.4 billion USD, 0.7% | `results/credit_flat.csv` |

## 1. System Requirements

### Software Dependencies

Python 3.13 with the packages in [`requirements.txt`](requirements.txt): numpy, pandas, pyarrow, scipy, scikit-learn, geopandas, shapely, pyproj, pyogrio, matplotlib, statsmodels, openpyxl, xlrd and requests.

### Tested On

| System | Python | Result |
|---|---|---|
| macOS (Apple silicon) | 3.13 | The full run from the raw data completed. |

### Hardware

A laptop with 16 GB of memory is enough. The raw files need about 20 GB of disk space.

## 2. Installation Guide

```bash
# 1. Create an environment and activate it
python3.13 -m venv ~/.venvs/pp && source ~/.venvs/pp/bin/activate

# 2. Install the packages from this folder
pip install -r requirements.txt
```

## 3. Demo

The result tables are already in `results/` and the figures are in `figures/`, so you can read them without running any code. To run one step again on the stored tables, use:

```bash
python 12_credit.py        # takes a few seconds and reads tracts.parquet, tract_block_bands.parquet and plants.csv from data_processed/ (all three are in the repository)
```

The levy step of `12_credit.py` also needs the 2020 census blocks, which `python 00_download.py blocks` downloads (about 1.5 GB). If the blocks are missing, the script prints a message, skips that step and writes the other tables.

## 4. Instructions for Use

### Full Reproduction

```bash
bash run_all.sh                       # first downloads the raw files (about 20 GB), then runs every script
PP_SKIP_DOWNLOAD=1 bash run_all.sh    # use this when data_raw/ already holds the raw files
```

The scripts are numbered in the order in which they run. Each script starts with a short description that lists its output files.

#### Pipeline 1: Utilities, plants and tracts

| Script | What it does | Writes |
|---|---|---|
| `00_download.py` | Downloads every raw file and records its size and SHA-256 checksum in a log. | `data_raw/`, `data_raw/download_log.csv` |
| `01_utilities.py` | Calculates the price, bill and electricity use of each utility by state and year from EIA-861, and the price paid by customers with bundled service. It also identifies the states with retail choice. | `data_processed/utility_year.csv`, `utility_county.parquet`, `county_price.csv`, `state_choice.csv` |
| `02_plants.py` | Lists the plants operating in each year, and the capacity that opened and retired. | `data_processed/plants.csv`, `plant_year.parquet`, `plant_events.csv` |
| `03_tracts_acs.py` | Builds the ACS tract table with population, income, housing and reported electricity cost. | `data_processed/tract_acs.csv` |
| `03c_tracts_hist.py` | Builds the tract table for the 1990 and 2000 censuses and ACS 2006-2010, with population, poverty, income, race and centre of population. | `data_processed/tracts_hist.parquet` |
| `04_tracts_lead.py` | Builds the LEAD tract table with energy spending and income by income band. | `data_processed/lead_tract.csv`, `lead_tract_cells.parquet` |
| `05_territories.py` | Determines which utility serves each tract from the county lists and the mapped territories. It repeats the allocation with other cost settings and with ties broken in the reverse order. | `data_processed/tract_utility.csv`, `tract_utility_shares.parquet`, `tract_utility_shares_alt.parquet`, `plant_utility.csv`, `results/territory_check.csv` |
| `06_tracts.py` | Builds the main tract table with distances to plants, prices and bills. | `data_processed/tracts.parquet` |
| `06b_territory_check.py` | Compares the utility assigned to each tract with the utilities that NREL lists for its ZIP codes. | `results/allocation_validation.csv`, `data_processed/tract_price_zip.csv` |
| `06c_block_bands.py` | Calculates the share of each tract's residents in each distance band from the 2020 census blocks. | `data_processed/tract_block_bands.parquet`, `plant_blocks.csv` |

#### Pipeline 2: Results

| Script | What it does | Writes (in `results/`) |
|---|---|---|
| `07_gradients.py` | Estimates how prices, bills and energy burden change with distance to a plant, by ownership type and by year. | `band_profile`, `band_profile_centres`, `price_gradient`, `price_inference`, `bill_gradient`, `bill_decomposition`, `burden_gradient`, `burden_by_income`, `gap_decomposition`, `choice_variance`, `state_gradient`, `own_utility_gradient`, `gradient_by_year`, `gradient_by_year_groups`, `gradient_periods`, `county_price_spread`, `poverty_near_plants`, `poverty_by_state`, `band_share_distribution` |
| `07d_leave_one_out.py` | Repeats the price estimates with each state left out in turn and by the operator of the nearest plant. It also writes the yearly series without New York, the prices of public utilities in host areas, and the New York households near plants by utility. | `loso_price_gradient`, `price_own_plant`, `gradient_periods_ny`, `host_utility_prices`, `new_york_near_plants` |
| `07e_rate_schedules.py` | Calculates the standard residential bill of each utility from its rate schedules (URDB) and the tariff price by distance band. It also lists the schedules that name a host, plant or credit, and the rule used in that search. | `urdb_counts`, `urdb_host_terms`, `urdb_standard_bill_2022`, `urdb_coverage`, `urdb_vs_eia861`, `urdb_gradients`, `urdb_composition`, `urdb_loso`, `urdb_zone_schedules`, `urdb_search_rule` |
| `07f_rate_zones.py` | Compares the zone price near plants with the zone price farther away in the six utilities that have price zones. | `zone_prices`, `zone_near_far`, `zone_gradients` |
| `07g_bill_check.py` | Compares the July 2022 bills taken from tariff documents with URDB and EIA-861. It also counts the host-benefit programmes by form of payment and by recipient. | `bill_check`, `bill_check_summary`, `host_programs`, `host_programs_by_form` |
| `07h_public_power.py` | Tests the public power result near plants. It uses each allocation of tracts to utilities with the sample held fixed and with the sample redefined, leaves out each county in turn, interacts owner type with distance, and restricts the sample to tracts served by one utility or to tracts where the mapped territory and the ZIP list agree. It also reports p-values from a wild cluster bootstrap with the null hypothesis imposed. | `public_power_checks`, `public_power_loco`, `public_power_contributions` |
| `07i_price_checks.py` | Runs further checks on the prices: equivalence margins and wild cluster bootstrap p-values with and without New York, estimates without the utilities that file the short form, and public power in counties with residents at both distances compared with the other counties. It also checks the search of the rate records: their start years, the host terms in the records of every year and in the text of the host-benefit programmes, standard schedules that name a place, words for a distance, and the comment fields of the 2022 records. | `price_checks`, `public_power_interaction`, `urdb_dates`, `urdb_term_checks`, `urdb_place_rates`, `urdb_distance_terms` |
| `08_hosting.py` | Compares the prices and bills of utilities that host generation with those of other utilities. | `hosting_utilities`, `hosting_groups`, `hosting_cross_section`, `hosting_cross_section_25mw`, `hosting_panel` |
| `09_event_study.py` | Estimates how utility prices change around plant openings and retirements. It adjusts the p-values across the subgroups and repeats the estimates for hosts with a single opening or retirement in six years and for hosts whose first opening was at a new plant. | `event_study_paths`, `event_study_pooled`, `event_study_sample` |
| `10_wholesale.py` | Compares the day-ahead price at plant nodes with the price of the load zone, and the plants matched to a node with those that are not matched. | `node_basis_plants`, `node_basis_summary`, `node_basis_households`, `node_match` |
| `11_returns_costs.py` | Compares the property tax of host counties in 2022 and in a 2012-2022 panel, and air quality, emissions and outage duration (SAIDI) by distance band. | `host_county_taxes`, `host_county_groups`, `host_county_tax_panel`, `costs_by_band`, `costs_gradient` |
| `12_credit.py` | Calculates the cost of a bill credit that depends on distance and shows who receives it. It also models a levy on generation with credits capped at the bill, and credits that target low-income households or vary by technology. It then shows how few or how many low-income households could live within the radius. | `credit_flat`, `credit_recipients`, `credit_levy`, `credit_targeted`, `credit_income_bounds` |
| `12b_siting.py` | Measures poverty, income and the share of people of colour within 5 km of plants that operated, opened or closed in 1985-2024. New sites are dated by their first unit and, as a check, by the first year with 25 MW or more. | `siting_gaps`, `siting_sites` |
| `12c_blocks.py` | Compares the number of residents near plants counted from blocks and block groups with the number counted from tract centres. | `blocks_bands`, `blocks_plants` |
| `12d_host_counties.py` | Measures how concentrated capacity is among counties in 1990-2024 and in which counties new capacity opened. It compares these counties with the share of all counties, land and residents that are poorer than their state. | `host_concentration`, `host_lorenz`, `host_dynamics`, `host_profile` |
| `12e_new_sites.py` | Counts the residents within 5 km of the sites opened in each decade from the 2020 blocks, per site and per GW. It also compares the poverty of blocks near new sites only, near older sites only, near both and near neither, and counts storage sites separately. | `new_sites_residents`, `new_sites_poverty`, `new_sites_capacity`, `new_sites_storage` |

#### Pipeline 3: Checks and figures

| Script | What it does | Writes |
|---|---|---|
| `13_validation.py` | Checks the data and the main results, with one row for each check. | `results/validation.csv`, `results/validation_placebo.csv` |
| `14_figures.py` | Draws Figures 1-7, S1-S4 and S9 of the paper and supplement. | `figures/fig01` to `fig07`, `figS1` to `figS4`, `figS9` |
| `15_map_layers.py` | Writes the layers of the QGIS project: plants, tract centres, counties and states. | `qgis/power_people.gpkg` |
| `16_maps.py` | Draws the maps of the supplement: tract price, county capacity and property tax, node prices and bill credit. | `figures/figS5` to `figS8` |

Five other files hold code that the scripts share. `common.py` contains the functions for distances, weighted statistics and regressions with absorbed fixed effects. `inference.py` contains the wild cluster bootstrap, the equivalence margin and the spatial standard errors. `did.py` contains the event-study estimators, `figstyle.py` sets the style of the figures, and `paths.py` sets the folders.

### Expected Run Time (Full Reproduction)

The full run takes about 30 minutes on a laptop once the raw files are in `data_raw/`. Most of this time goes to the census blocks (`06c_block_bands.py`, `12c_blocks.py`) and to the 1,000 placebo draws (`13_validation.py`). The download time depends on the connection.

### Figures in the paper

| Figure | File | Source tables |
|---|---|---|
| 1 | `figures/fig01_capacity_by_county.png` | `host_lorenz` |
| 2 | `figures/fig02_residents_by_distance.png` | `band_profile`, and `plants`, `tracts` and `tract_block_bands` for the maps |
| 3 | `figures/fig03_siting_since_1985.png` | `siting_sites`, `siting_gaps` |
| 4 | `figures/fig04_price_by_distance.png` | `band_profile`, `price_gradient`, `gradient_by_year`, `gradient_by_year_groups`, `loso_price_gradient`, `public_power_checks` |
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
| S8 | `figures/figS8_credit_map.png` | `tracts`, `tract_block_bands` (for a credit of 25% within 5 km that is paid for inside each utility) |
| S9 | `figures/figS9_counties_over_time.png` | `host_concentration`, `host_dynamics` |

## Directory Structure

```
Power_People/
├── 00_download.py ... 16_maps.py    scripts, numbered in the order in which they run
├── common.py, inference.py, did.py, figstyle.py, paths.py    code shared by the scripts
├── run_all.sh
├── requirements.txt
├── assets/             image used in this README (poster.png)
├── data_raw/           raw files, with their sources (README.md) and a list of the files (download_log.csv)
├── data_processed/     tables built by scripts 01-06c and 10-11, and tables built by hand (README.md)
├── results/            result tables
├── figures/            figures in PNG format
└── qgis/               QGIS project (power_people.qgz) with plants, tract centres by band, counties and states
```

## Data Sources

All inputs are public. [`data_raw/README.md`](data_raw/README.md) lists the publisher, content, folder, address and licence of each source.
**Users are responsible for complying with the terms of use for each data source they access.**

- Utilities, prices and plants: EIA-861, EIA-860 and EIA-923 (from PUDL, Catalyst Cooperative), HIFLD retail service territories, NREL utility rates by ZIP code (OpenEI, 2023), the Utility Rate Database (OpenEI) and eGRID.
- Wholesale prices: NYISO, ISO-NE and MISO day-ahead prices at generator nodes and load zones for 2022 and 2023.
- Households and places: ACS 2019-2023 tracts; 1990 STF3A, 2000 SF3 and ACS 2006-2010 tracts; DOE LEAD 2022; tract and block-group centres of population; 2020 blocks; the ZCTA-tract relationship file; the Censuses of Governments 2012, 2017 and 2022 and county population estimates; EJScreen 2024; and NOAA county degree days.

HIFLD Open has closed, and EPA has removed EJScreen. `00_download.py` therefore reads the last HIFLD territories from a public ArcGIS copy, and EJScreen 2024 from Internet Archive copies of the EPA files. OpenEI continues to update the Utility Rate Database. The HIFLD territories, the EJScreen files and the version of the Utility Rate Database used here are archived at Zenodo: **DOI to be added**.

Six tables in `data_processed/` were built by hand. They are the price zones of six utilities; the July 2022 bills of 14 utilities; a non-exhaustive inventory of 28 host-benefit programmes; the four leads that were left out of that inventory; and two reviews of the rate records. The first review covers records that name a host, plant or credit. The second covers records with a word for a distance, or with a search term in a comment field. [`data_processed/README.md`](data_processed/README.md) gives the sources of these tables.

`data_processed/generators.csv` lists the generating units in EIA-860. It is built by `01_build_plants.py` in the companion repository [Locational-dynamics-of-US-electricity-generation](https://github.com/MinistryOfShaurya/Locational-dynamics-of-US-electricity-generation).

`00_download.py` also downloads files that no script reads: the SPP, CAISO and ERCOT prices, the EIA wholesale market files and the LBNL solar values. `data_raw/README.md` identifies these files.

## License

This repository is released under the MIT License. See [`LICENSE`](LICENSE).
