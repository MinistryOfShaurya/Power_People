# Processed data

Tables built by the scripts. Large ones are not in the repository, `bash run_all.sh` writes them again.

| File | Content | Built by |
|---|---|---|
| `generators.csv` | One row per generating unit of the US fleet: plant, coordinates, fuel, nameplate capacity, opening and retirement year | `01_build_plants.py` of the companion repository [Locational-dynamics-of-US-electricity-generation](https://github.com/MinistryOfShaurya/Locational-dynamics-of-US-electricity-generation), from EIA-860 |
| `utility_year.csv` | Utility x state x year, 2001-2024: residential price, bill, use, customers, ownership type, own generation, SAIDI, and the price paid by customers with bundled service | `01_utilities.py` |
| `state_choice.csv` | State x year: share of residential sales by retail suppliers and whether the state has retail choice | `01_utilities.py` |
| `utility_county.parquet` | Utility x state x county x year, with the customers allocated to each county | `01_utilities.py` |
| `county_price.csv` | County x year, customer-weighted price | `01_utilities.py` |
| `plants.csv` | One row per plant operating at the end of 2022: place, capacity, fuel group, operator, owner type, price node | `02_plants.py` |
| `plant_year.parquet` | Plant x year from 2001: capacity by fuel group and net generation | `02_plants.py` |
| `plant_events.csv` | Capacity opened and retired by plant and year | `02_plants.py` |
| `tract_acs.csv` | One row per census tract: people, income, housing, reported electricity cost, centre of population | `03_tracts_acs.py` |
| `tracts_hist.parquet` | Census year x tract for 1990, 2000 and 2006-2010: people, poverty rate, median household income, people of colour, centre of population | `03c_tracts_hist.py` |
| `lead_tract.csv` | One row per tract: households, income and energy spending, all households and those at or below 80% of area median income | `04_tracts_lead.py` |
| `lead_tract_cells.parquet` | Tract x income band x tenure x heating x building type | `04_tracts_lead.py` |
| `tract_utility.csv` | Tract: price, bill and use of the utilities that serve it, and the main utility | `05_territories.py` |
| `tract_utility_shares.parquet` | Tract x utility shares of households | `05_territories.py` |
| `tract_utility_shares_alt.parquet` | The same under the other allocation runs (off_map 0.25 and 2, ties reversed) | `05_territories.py` |
| `plant_utility.csv` | Plant: main utility of the nearest tract | `05_territories.py` |
| `tracts.parquet` | Analysis table: one row per tract, distances to plants under each definition, prices, bills, controls | `06_tracts.py` |
| `tract_price_zip.csv` | Tract: price of the utilities NREL lists for the tract's ZIP codes | `06b_territory_check.py` |
| `blocks_2020.parquet` | One row per 2020 census block with people: tract, people, housing units, internal point | `common.py`, on first use |
| `tract_block_bands.parquet` | Tract: share of its people in each distance band under each definition of a plant, from census blocks | `06c_block_bands.py` |
| `plant_blocks.csv` | Plant of 25 MW or more: people and households within 2, 5 and 10 km, from census blocks | `06c_block_bands.py` |
| `node_prices.csv` | Market x node x year: mean day-ahead price and hours | `10_wholesale.py` |
| `county_finance.csv` | County: property tax, all local taxes, people, capacity by technology | `11_returns_costs.py` |
| `tract_costs.csv` | Tract: air measures, traffic and emissions within 10 km | `11_returns_costs.py` |
