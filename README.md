# Power plant siting, socioeconomic disparities and residential electricity prices: a tract-level analysis of the United States, 1990–2024

<p align="center">
  <a href="LICENSE"><img src="https://img.shields.io/badge/license-MIT-2b6cb0?style=for-the-badge" alt="MIT License"></a>
  <a href="https://www.python.org/downloads/"><img src="https://img.shields.io/badge/Python-3.13-3776AB?style=for-the-badge&logo=python&logoColor=white" alt="Python 3.13"></a>
  <img src="https://img.shields.io/badge/census%20tracts-83%2C364-555555?style=for-the-badge" alt="83,364 census tracts">
</p>

<p align="center">
  <img src="assets/poster.png" alt="Drawing of a coal plant with small worn houses next to it, and a county courthouse with larger houses farther away. On each side a balance weighs the same electricity price against coins: two coins by the plant, seven in the county." width="900">
</p>

<p align="center"><em>Replication code and data for measuring poverty and electricity prices near US power plants.</em></p>

---

## Main Findings

Plants = 25 MW or more, operating at the end of 2022 unless the row says otherwise.

| | Value | File |
|---|---|---|
| People within 5 km of a plant | 52.7 million (16%) | `results/band_profile.csv` |
| Poverty rate within 5 km vs rest of the state, 1990 census and ACS 2019-2023 | +5.7 (s.e. 0.50) and +4.4 (s.e. 0.55) points | `results/placement_gaps.csv` |
| Same, plants opened 1995-2004 and 2015-2024 | +5.9 (s.e. 1.37) and +1.0 (s.e. 0.47) points | `results/placement_gaps.csv` |
| Residential price within 2 km and beyond 25 km | 20.2 and 14.4 cents/kWh | `results/band_profile.csv` |
| Share of that gap between states | 95% | `results/gap_decomposition.csv` |
| Price within 2 km vs beyond 25 km, same state, density and income | +0.1% (s.e. 1.8) | `results/price_gradient.csv` |
| Reported bill within 2 km vs beyond 25 km, same state, housing and climate | +0.4% (s.e. 0.9) | `results/bill_gradient.csv` |
| Host utility price after a plant of 100 MW or more opens | +0.2% (s.e. 0.7) | `results/event_study_pooled.csv` |
| Property tax per kW of capacity in the county, 2012-2022 panel | 3.5 USD a year (s.e. 1.3) | `results/host_county_tax_panel.csv` |
| Same, without Texas | 1.6 USD a year (s.e. 1.1) | `results/host_county_tax_panel.csv` |
| NO2 within 2 km vs beyond 25 km, same state, density, income and traffic | +0.96 ppb (s.e. 0.32) | `results/costs_gradient.csv` |
| Credit of 25% of the bill within 5 km: households reached, added to every other bill in the country | 20.3 million, 4.2% | `results/credit_flat.csv` |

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
python 12_credit.py        # a few seconds, needs data_processed/tracts.parquet
```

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
| `06b_territory_check.py` | placement vs the utilities listed for each ZIP code (NREL) | `results/placement_validation.csv`, `data_processed/tract_price_zip.csv` |

#### Pipeline 2: Results

| Script | What it does | Writes (in `results/`) |
|---|---|---|
| `07_gradients.py` | prices, bills and burden by distance band | `band_profile`, `price_gradient`, `bill_gradient`, `burden_gradient`, `burden_by_income`, `gap_decomposition`, `choice_variance`, `state_gradient`, `own_utility_gradient`, `gradient_by_year`, `county_price_spread`, `poverty_near_plants`, `poverty_by_state` |
| `08_hosting.py` | price and bill of utilities that host generation | `hosting_utilities`, `hosting_groups`, `hosting_cross_section`, `hosting_panel` |
| `09_event_study.py` | utility price around plant openings and retirements | `event_study_paths`, `event_study_pooled` |
| `10_wholesale.py` | day-ahead price at plant nodes vs load zone, matched vs unmatched plants | `node_basis_plants`, `node_basis_summary`, `node_basis_households`, `node_match` |
| `11_returns_costs.py` | property tax of host counties (2022 and 2012-2022 panel), air, emissions and outages by band | `host_county_taxes`, `host_county_groups`, `host_county_tax_panel`, `costs_by_band`, `costs_gradient` |
| `12_credit.py` | cost of a bill credit by distance and who gets it | `credit_flat`, `credit_recipients`, `credit_levy` |
| `12b_placement.py` | poverty, income and people of colour within 5 km of plants operating, opened and closed, 1985-2024 | `placement_gaps`, `placement_sites` |
| `12c_blocks.py` | people near plants from blocks and block groups vs tract centres | `blocks_bands`, `blocks_plants` |

#### Pipeline 3: Checks and figures

| Script | What it does | Writes |
|---|---|---|
| `13_validation.py` | checks on the data and main results, one row each | `results/validation.csv`, `results/validation_placebo.csv` |
| `14_figures.py` | paper Figures 1-7, S1, S2 and S7 | `figures/fig01` to `fig09`, `fig14` |
| `15_map_layers.py` | layers for the QGIS project: plants, tract centres, counties, states | `qgis/power_people.gpkg` |
| `16_maps.py` | supplement maps: tract price, county capacity and property tax, node prices, bill credit | `figures/fig10` to `fig13` |

`common.py` = shared routines (distances, weighted stats, regression with absorbed fixed effects), `did.py` = event-study estimators, `figstyle.py` = figure style, `paths.py` = folders.

### Expected Run Time (Full Reproduction)

About 20 minutes on a laptop once the raw files are in `data_raw/`, mostly the block counts (`12c_blocks.py`) and the 1,000 placebo draws (`13_validation.py`). Download time depends on the connection.

### Figures in the paper

| Figure | File | Tables behind it |
|---|---|---|
| 1 | `figures/fig01_who_lives_near.png` | `band_profile`; maps from `plants`, `tracts` |
| 2 | `figures/fig14_placement.png` | `placement_sites`, `placement_gaps` |
| 3 | `figures/fig02_price_by_distance.png` | `band_profile`, `price_gradient`, `state_gradient` |
| 4 | `figures/fig03_bills_and_burden.png` | `band_profile`, `bill_gradient`, `burden_by_income` |
| 5 | `figures/fig04_utilities_and_events.png` | `hosting_groups`, `event_study_paths` |
| 6 | `figures/fig06_returns_and_costs.png` | `host_county_groups`, `host_county_taxes`, `costs_gradient` |
| 7 | `figures/fig07_credit.png` | `credit_flat`, `credit_levy` |
| S1 | `figures/fig08_map.png` | `state_gradient`, `poverty_by_state` |
| S2 | `figures/fig09_by_year.png` | `gradient_by_year` |
| S3 | `figures/fig10_price_map.png` | `tracts`, `plants` |
| S4 | `figures/fig11_tax_map.png` | `county_finance` |
| S5 | `figures/fig12_node_map.png` | `node_basis_plants` |
| S6 | `figures/fig13_credit_map.png` | `tracts` (credit of 25% within 5 km, paid inside each utility) |
| S7 | `figures/fig05_node_prices.png` | `node_basis_summary` |

## Directory Structure

```
Power_People/
├── 00_download.py ... 16_maps.py scripts, in the order they run
├── common.py, did.py, figstyle.py, paths.py
├── run_all.sh
├── requirements.txt
├── assets/            poster.png
├── data_raw/           raw files (README.md = sources, download_log.csv = files)
├── data_processed/     tables built by scripts 01-06 and 10-11 (README.md)
├── results/            result tables
├── figures/            figures as PNG
└── qgis/               power_people.qgz (plants, tract centres by band, counties, states)
```

## Data Sources

All inputs are public. [`data_raw/README.md`](data_raw/README.md) lists each source with publisher, content, folder, address and licence.
**Users are responsible for complying with the terms of use for each data source they access.**

- Utilities, prices and plants: EIA-861, EIA-860 and EIA-923 (PUDL, Catalyst Cooperative), HIFLD retail service territories, NREL utility rates by ZIP code (OpenEI, 2023), eGRID
- Wholesale prices: NYISO, ISO-NE and MISO day-ahead prices at generator nodes and load zones, 2022 and 2023 (SPP, CAISO and ERCOT files downloaded but not used)
- Households and places: ACS 2019-2023 tracts, 1990 STF3A, 2000 SF3 and ACS 2006-2010 tracts, DOE LEAD 2022, tract and block-group centres of population, 2020 blocks, ZCTA-tract relationship file, Censuses of Governments 2012, 2017, 2022 + county population estimates, EJScreen 2024, NOAA county degree days

## License

MIT. See [`LICENSE`](LICENSE).
