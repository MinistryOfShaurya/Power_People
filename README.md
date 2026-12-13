# Who lives near US power plants and what they pay for electricity

<p align="center">
  <a href="LICENSE"><img src="https://img.shields.io/badge/license-MIT-2b6cb0?style=for-the-badge" alt="MIT License"></a>
  <a href="https://www.python.org/downloads/"><img src="https://img.shields.io/badge/Python-3.13-3776AB?style=for-the-badge&logo=python&logoColor=white" alt="Python 3.13"></a>
  <img src="https://img.shields.io/badge/census%20tracts-83%2C364-555555?style=for-the-badge" alt="83,364 census tracts">
</p>

<p align="center">
  <img src="assets/poster.png" alt="Line drawing over a faint outline of the contiguous US. On the left, old blocks of flats and small worn houses with patched roofs and boarded windows are packed beside a coal plant, whose smoke drifts over them. On the right stand the county courthouse and larger detached houses with trees. An arrow labelled Property Tax runs from the plant to the courthouse. On each side a balance weighs the same price tag, marked with a lightning bolt, against money: beside the plant the tag outweighs two coins, and in the county seven coins outweigh it." width="900">
</p>

<p align="center"><em>Replication code and data for measuring what people near US power plants pay for electricity, what their places receive and bear, and who has lived near the plants opened and closed since 1985.</em></p>

---

## Main Findings

Plants are those of 25 MW or more that operated at the end of 2022, unless the row says otherwise. Standard errors are in brackets.

| | Value | File |
|---|---|---|
| People within 5 km of a plant of 25 MW or more | 52.7 million (16%) | `results/band_profile.csv` |
| Residential price within 2 km and beyond 25 km | 20.2 and 14.4 cents/kWh | `results/band_profile.csv` |
| Share of the near/far price gap that lies between states | 95% | `results/gap_decomposition.csv` |
| Price within 2 km against beyond 25 km, same state, equal density and income | +0.1% (s.e. 1.8) | `results/price_gradient.csv` |
| Same, inside counties | -3.1% (s.e. 0.9) | `results/price_gradient.csv` |
| Bill households report within 2 km and beyond 25 km | 1,789 and 2,085 USD a year | `results/band_profile.csv` |
| Reported bill within 2 km against beyond 25 km, same state, with housing and climate | +0.4% (s.e. 0.9) | `results/bill_gradient.csv` |
| Price of the host utility after a plant of 100 MW or more opens | +0.2% (s.e. 0.7) | `results/event_study_pooled.csv` |
| Same, when the host utility runs the plant | +2.0% (s.e. 1.7) | `results/event_study_pooled.csv` |
| Same, utilities weighted by their customers | +2.0% (s.e. 0.9) | `results/event_study_pooled.csv` |
| Day-ahead price at plant nodes minus the load zone (NYISO, ISO-NE, MISO) | -1.49 USD/MWh | `results/node_basis_summary.csv` |
| Property tax per resident for each kW of capacity per resident in the county | 4.9 USD (s.e. 1.0) | `results/host_county_taxes.csv` |
| Same, counties outside Texas | 4.0 USD (s.e. 0.9) | `results/host_county_taxes.csv` |
| Nitrogen dioxide within 2 km against beyond 25 km, same state, equal density and income | +1.21 ppb (s.e. 0.31) | `results/costs_gradient.csv` |
| Poverty rate within 5 km of operating plants against the rest of the state, 1990 census and ACS 2019-2023 | 5.7 (s.e. 0.50) and 4.4 (s.e. 0.55) points | `results/placement_gaps.csv` |
| Same, plants opened in 1995-2004 and in 2015-2024 | 5.9 (s.e. 1.37) and 1.0 (s.e. 0.47) points | `results/placement_gaps.csv` |
| Share of new plants with anyone living within 5 km, opened in 1985-1994 and in 2015-2024 | 68% and 37% | `results/placement_sites.csv` |
| Credit of 25% of the bill within 5 km: households reached (of them paying their own bill), added to all other bills in the country | 20.3 million (18.8 million), 4.2% | `results/credit_flat.csv` |

## 1. System Requirements

### Software Dependencies

Python 3.13 with the packages in [`requirements.txt`](requirements.txt): numpy, pandas, pyarrow, scipy, scikit-learn, geopandas, shapely, pyproj, pyogrio, matplotlib, openpyxl, xlrd and requests.

### Tested On

| System | Python | Result |
|---|---|---|
| macOS (Apple silicon) | 3.13 | full run from raw data |
| Linux (x86-64) | 3.13 | scripts 01, 02 and 05-13 (not 12b) on the same inputs, result tables equal to the macOS run |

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

The result tables in `results/` and the figures in `figures/` are stored, so the numbers above can be read without running anything. To rebuild one part, run its script on the stored tables, for example:

```bash
python 12_credit.py        # a few seconds, needs data_processed/tracts.parquet
```

## 4. Instructions for Use

### Full Reproduction

```bash
bash run_all.sh                       # downloads the raw files first (about 20 GB)
PP_SKIP_DOWNLOAD=1 bash run_all.sh    # when data_raw/ is already filled
```

Scripts are numbered in the order they run. Each one starts with a short header that names what it reads and writes.

#### Pipeline 1: Utilities, plants and tracts

| Script | What it does | Writes |
|---|---|---|
| `00_download.py` | fetches every raw file, keeps a log with size and SHA-256 | `data_raw/`, `data_raw/download_log.csv` |
| `01_utilities.py` | price, bill and use of every utility, state and year from EIA-861, the price paid by bundled customers, and the states with retail choice | `data_processed/utility_year.csv`, `utility_county.parquet`, `county_price.csv`, `state_choice.csv` |
| `02_plants.py` | plants operating in each year, openings and retirements | `data_processed/plants.csv`, `plant_year.parquet`, `plant_events.csv` |
| `03_tracts_acs.py` | ACS tract table: people, income, housing, reported electricity cost | `data_processed/tract_acs.csv` |
| `03c_tracts_hist.py` | tract tables of the 1990 and 2000 censuses and ACS 2006-2010: people, poverty, income, race, centre of population | `data_processed/tracts_hist.parquet` |
| `04_tracts_lead.py` | LEAD tract table: spending and income by income band | `data_processed/lead_tract.csv`, `lead_tract_cells.parquet` |
| `05_territories.py` | which utility serves each tract (county lists + mapped territories), and the same under other costs for unmapped utilities and with ties broken the other way | `data_processed/tract_utility.csv`, `tract_utility_shares.parquet`, `tract_utility_shares_alt.parquet`, `plant_utility.csv`, `results/territory_check.csv` |
| `06_tracts.py` | one table of tracts: distances to plants, prices, bills | `data_processed/tracts.parquet` |
| `06b_territory_check.py` | the utility placed in each tract against the utilities that serve its ZIP codes (NREL list) | `results/placement_validation.csv`, `data_processed/tract_price_zip.csv` |

#### Pipeline 2: Results

| Script | What it does | Writes (in `results/`) |
|---|---|---|
| `07_gradients.py` | prices, bills and burden by distance band | `band_profile`, `price_gradient`, `bill_gradient`, `burden_gradient`, `burden_by_income`, `gap_decomposition`, `choice_variance`, `state_gradient`, `own_utility_gradient`, `gradient_by_year`, `county_price_spread`, `poverty_near_plants`, `poverty_by_state` |
| `08_hosting.py` | do utilities that host generation charge less | `hosting_utilities`, `hosting_groups`, `hosting_cross_section`, `hosting_panel` |
| `09_event_study.py` | utility price around plant openings and retirements | `event_study_paths`, `event_study_pooled` |
| `10_wholesale.py` | day-ahead price at plant nodes against the load zone, and the plants matched to a node against the rest | `node_basis_plants`, `node_basis_summary`, `node_basis_households`, `node_match` |
| `11_returns_costs.py` | property tax of host counties, all counties and without Texas, and the same counties in 2012, 2017 and 2022; air, emissions and outages by band | `host_county_taxes`, `host_county_groups`, `host_county_tax_panel`, `costs_by_band`, `costs_gradient` |
| `12_credit.py` | what a bill credit by distance would cost and who would get it | `credit_flat`, `credit_recipients`, `credit_levy` |
| `12b_placement.py` | who lived within 5 km of the plants operating, opened and closed, 1985-2024, against the rest of the state | `placement_gaps`, `placement_sites` |
| `12c_blocks.py` | people near plants counted from census blocks and block groups, beside tract centres | `blocks_bands`, `blocks_plants` |

#### Pipeline 3: Checks and figures

| Script | What it does | Writes |
|---|---|---|
| `13_validation.py` | checks on the data and on the main results, one row each | `results/validation.csv`, `results/validation_placebo.csv` |
| `14_figures.py` | figures 1 to 8 of the paper and Figures S1 and S2 | `figures/fig01` to `fig09`, `fig14` |
| `15_map_layers.py` | layers for the QGIS project: plants, tract centres, counties, states | `qgis/power_people.gpkg` |
| `16_maps.py` | maps for the supplement: price of each tract, capacity and property tax of each county, node prices, a bill credit | `figures/fig10` to `fig13` |

`common.py` holds the shared routines (distances, weighted statistics, the regression with absorbed fixed effects), `did.py` the two event-study estimators, `figstyle.py` the figure style and `paths.py` the folders.

### Expected Run Time (Full Reproduction)

About 20 minutes on a laptop once the raw files are in `data_raw/`, most of it in the count by census block (`12c_blocks.py`) and the 1,000 placebo draws of `13_validation.py`. The download depends on the connection.

### Where each figure in the paper comes from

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
| S6 | `figures/fig13_credit_map.png` | `tracts` (the credit of `12_credit.py`, 25% of the bill within 5 km, paid inside each utility) |
| S7 | `figures/fig05_node_prices.png` | `node_basis_summary` |

## Directory Structure

```
Power_People/
├── 00_download.py ... 16_maps.py scripts, in the order they run
├── common.py, did.py, figstyle.py, paths.py
├── run_all.sh
├── requirements.txt
├── assets/            poster.png, the drawing at the top of this page
├── data_raw/           raw files as downloaded (README.md lists every source; download_log.csv every file)
├── data_processed/     tables built by scripts 01-06 and 10-11 (README.md lists them)
├── results/            result tables behind the numbers in the paper
├── figures/            figures as PNG
└── qgis/               power_people.qgz, a map project with the plants, the tract centres by distance band, counties and the state price gap
```

## Data Sources

Every input is public. [`data_raw/README.md`](data_raw/README.md) lists each source with its publisher, content, folder, address and licence.

- Utilities, prices and plants: Form EIA-861, EIA-860 and EIA-923 (through the PUDL release of Catalyst Cooperative), HIFLD electric retail service territories, the NREL list of the utilities that serve each ZIP code (OpenEI, 2023), eGRID.
- Wholesale prices: day-ahead prices of NYISO, ISO-NE and MISO at generator nodes and load zones, 2022 and 2023. Files for SPP, CAISO and ERCOT are stored and not used yet.
- Households and places: ACS 2019-2023 tract tables, tract files of the 1990 census (STF3A), the 2000 census (SF3) and ACS 2006-2010 from the Census Bureau's file server, DOE LEAD Tool 2022, Census tract and block-group centres of population, 2020 census blocks and the ZIP code tabulation area relationship file, Censuses of Governments 2012, 2017 and 2022 with county population estimates, EJScreen 2024, NOAA county degree days.

## License

MIT. See [`LICENSE`](LICENSE).
