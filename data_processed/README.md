# Processed data

This folder holds the tables built by the scripts and six tables built by hand. The large tables built by the scripts are not in the repository. To build them again, run `bash run_all.sh`.

| File | Content | Built by |
|---|---|---|
| `generators.csv` | One row for each generating unit of the US fleet, with its plant, coordinates, fuel, nameplate capacity, and opening and retirement year | `01_build_plants.py` of the companion repository [Locational-dynamics-of-US-electricity-generation](https://github.com/MinistryOfShaurya/Locational-dynamics-of-US-electricity-generation), from EIA-860 |
| `utility_year.csv` | One row for each utility, state and year in 2001-2024, with the residential price, bill, electricity use, customers, ownership type, own generation, SAIDI and the price paid by customers with bundled service | `01_utilities.py` |
| `state_choice.csv` | One row for each state and year, with the share of residential sales made by retail suppliers and whether the state has retail choice | `01_utilities.py` |
| `utility_county.parquet` | One row for each utility, state, county and year, with the customers allocated to the county | `01_utilities.py` |
| `county_price.csv` | One row for each county and year, with the customer-weighted price | `01_utilities.py` |
| `plants.csv` | One row for each plant operating at the end of 2022, with its location, capacity, fuel group, operator, owner type and price node | `02_plants.py` |
| `plant_year.parquet` | One row for each plant and year from 2001, with capacity by fuel group and net generation | `02_plants.py` |
| `plant_events.csv` | One row for each plant, year, event and fuel group in 1990-2024, with the capacity opened or retired | `02_plants.py` |
| `tract_acs.csv` | One row for each census tract, with population, income, housing, reported electricity cost and centre of population | `03_tracts_acs.py` |
| `tracts_hist.parquet` | One row for each tract in 1990, 2000 and 2006-2010, with population, poverty rate, median household income, people of colour and centre of population | `03c_tracts_hist.py` |
| `lead_tract.csv` | One row for each tract, with the number, income and energy spending of all households and of households at or below 80% of area median income | `04_tracts_lead.py` |
| `lead_tract_cells.parquet` | One row for each combination of tract, income band, tenure, heating fuel and building type | `04_tracts_lead.py` |
| `tract_utility.csv` | One row for each tract, with its main utility and the price, bill and electricity use of the utilities that serve it | `05_territories.py` |
| `tract_utility_shares.parquet` | Share of each tract's households served by each utility | `05_territories.py` |
| `tract_utility_shares_alt.parquet` | The same shares under the other allocation runs: county lists only, mapped territories taken as exact, an `off_map` cost of 0.25 and of 2, and ties broken in the reverse order | `05_territories.py` |
| `plant_utility.csv` | One row for each plant, with the main utility and the state of the nearest tract (`host_state`). Near a border, this state can differ from the state of the plant | `05_territories.py` |
| `tracts.parquet` | The main analysis table, with one row for each tract: distances to plants under each definition, prices, bills and control variables | `06_tracts.py` |
| `tract_price_zip.csv` | One row for each tract, with the price of the utilities that NREL lists for its ZIP codes, whether its main utility is on those lists, and the ownership type of the utility with the largest share on the ZIP lists | `06b_territory_check.py` |
| `blocks_2020.parquet` | One row for each 2020 census block with residents, with its tract, population, housing units and internal point | `common.py`, the first time a script needs it |
| `tract_block_bands.parquet` | Share of each tract's residents in each distance band under each definition of a plant, from census blocks | `06c_block_bands.py` |
| `plant_blocks.csv` | One row for each plant of 25 MW or more, with the people and households within 2, 5 and 10 km, from census blocks | `06c_block_bands.py` |
| `node_prices.csv` | One row for each market, node and year, with the mean day-ahead price and the number of hours | `10_wholesale.py` |
| `county_finance.csv` | One row for each county, with property tax, all local taxes, population and capacity by technology | `11_returns_costs.py` |
| `tract_costs.csv` | One row for each tract, with air quality measures, traffic, and emissions within 10 km | `11_returns_costs.py` |

## Built by hand

These tables are in the repository. Each row names the documents that were read and gives their addresses.

| File | Content | Sources |
|---|---|---|
| `rate_zones/zone_crosswalk_*.csv` | The price zone of each tract for the six utilities whose standard residential rate differed by zone in 2022 (Niagara Mohawk, Ameren Illinois, PG&E, SDG&E, LADWP and Tacoma Power) | The tariff of each utility (see `rate_zones/README.md`) |
| `bill_check_2022.csv` | The standard residential bill at 900 and 600 kWh a month in July 2022 for 14 utilities. There are 15 rows because Niagara Mohawk appears in two zones. Each row gives the bill with only the customer and energy charges, and the bill with every rider and the default supply price added. `verified` = yes for the 13 rows that were recomputed from the saved documents (12 utilities, with Niagara Mohawk in two zones) | The tariff sheets, rider statements and commission tables of each utility, mostly as archived by the Internet Archive (`source_urls`) |
| `host_benefit_programs.csv` | A non-exhaustive inventory of 28 programmes that return money to places or people near US generating plants. The programmes are of four kinds: (A) a bill credit to households, (B) a payment to a local government or fund, (C) a payment to neighbours or residents, and (D) cheaper power through local ownership or allocation. A programme is listed when two conditions hold. First, a source describes who pays, who receives and on what basis. The source can be a statute, order, tariff, agreement, town record, published study, the WINDExchange database or a news report. Second, the recipients are set by the location of a generating plant or storage facility. They can be households, landowners, governments or funds of the host town, county or surrounding area, or the customers of a utility that owns or is allocated local generation. A programme known only from a database entry or a news report is listed with `verified` = no. General property taxes are left out. Payments in lieu of taxes and production taxes shared with host governments are kept. `payment_form` records how the money arrives (bill credit, electricity-indexed cheque, cash, payment to a government or fund, cheaper power, other). `eligibility` records who receives it (households of the host town, households of the host county, owners or residents near the plant, local governments, all customers of a utility, other). `verified` = yes for the 24 programmes confirmed in a primary source | Statutes, commission orders, utility tariffs, programme pages, town records, published studies, the WINDExchange database and news reports (`primary_source_url`, `other_source_url`) |
| `host_benefit_leads_not_counted.csv` | Four entries that were left out of the inventory under its rule, with the reason for each (`reason_not_counted`). They are two funds of a transmission line, one lead from a news item that identifies no project, and the effect of a supply cable on the electricity cost of an island utility | The same kinds of source as the inventory |
| `urdb_host_term_review.csv` | The 324 residential rate records in force in 2022 that contain one of these terms: host, plant, generating station, nuclear, wind, solar farm, community benefit, credit, discount, PILOT, good neighbour or proximity. Each record was read and given a category | The text of the URDB record and the tariff that it links to |
| `urdb_distance_term_review.csv` | The 446 residential rate records in force in 2022 that contain a word for a distance in the name or description (mile, radius, feet, adjacent, vicinity, dam, power station, kilometre, reservoir), or any search term in a comment field. Each record was read and given a category (`cat`). The table also gives the terms that matched and the passage | The text of the URDB record |
