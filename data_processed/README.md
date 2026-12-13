# Processed data

Tables built by the scripts. The large ones are not stored in the repository; `bash run_all.sh` writes them again.

| File | Content | Built by |
|---|---|---|
| `generators.csv` | One row per generating unit of the US fleet: plant, coordinates, fuel, nameplate capacity, opening and retirement year | Fleet build of the companion repository on plant location |
| `utility_year.csv` | Utility x state x year, 2001-2024: residential price, bill, use, customers, ownership type, own generation, minutes without power, and the price paid by customers with bundled service | `01_utilities.py` |
| `state_choice.csv` | State x year: share of residential sales by retail suppliers and whether the state has retail choice | `01_utilities.py` |
| `utility_county.parquet` | Utility x state x county x year, with the customers placed in each county | `01_utilities.py` |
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
| `tract_utility_shares_alt.parquet` | The same shares under the other runs of the placement (cost outside mapped territories 0.25 and 2, tie-break reversed) | `05_territories.py` |
| `plant_utility.csv` | Plant: main utility of the nearest tract | `05_territories.py` |
| `tracts.parquet` | The analysis table: one row per tract with distances to plants of each kind, prices, bills and controls | `06_tracts.py` |
| `tract_price_zip.csv` | Tract: price of the utilities that the NREL list names for the ZIP codes of the tract | `06b_territory_check.py` |
| `node_prices.csv` | Market x node x year: mean day-ahead price and hours | `10_wholesale.py` |
| `county_finance.csv` | County: property tax, all local taxes, people, capacity by kind | `11_returns_costs.py` |
| `tract_costs.csv` | Tract: air measures, traffic and emissions within 10 km | `11_returns_costs.py` |
