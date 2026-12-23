# Processed data

Tables built by the scripts, and six built by hand. Large script tables are not in the repository, `bash run_all.sh` writes them again.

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
| `tract_utility_shares_alt.parquet` | The same under the other allocation runs (county lists only, mapped territories taken as exact, off_map 0.25 and 2, ties reversed) | `05_territories.py` |
| `plant_utility.csv` | Plant: main utility of the nearest tract | `05_territories.py` |
| `tracts.parquet` | Analysis table: one row per tract, distances to plants under each definition, prices, bills, controls | `06_tracts.py` |
| `tract_price_zip.csv` | Tract: price of the utilities NREL lists for the tract's ZIP codes, whether the tract's main utility is on those lists, and the ownership type of the utility with the largest ZIP-list share | `06b_territory_check.py` |
| `blocks_2020.parquet` | One row per 2020 census block with people: tract, people, housing units, internal point | `common.py`, on first use |
| `tract_block_bands.parquet` | Tract: share of its people in each distance band under each definition of a plant, from census blocks | `06c_block_bands.py` |
| `plant_blocks.csv` | Plant of 25 MW or more: people and households within 2, 5 and 10 km, from census blocks | `06c_block_bands.py` |
| `node_prices.csv` | Market x node x year: mean day-ahead price and hours | `10_wholesale.py` |
| `county_finance.csv` | County: property tax, all local taxes, people, capacity by technology | `11_returns_costs.py` |
| `tract_costs.csv` | Tract: air measures, traffic and emissions within 10 km | `11_returns_costs.py` |

## Built by hand

In the repository. Each row names the documents read, with their addresses.

| File | Content | Sources |
|---|---|---|
| `rate_zones/zone_crosswalk_*.csv` | Tract to price zone for the six utilities whose standard residential rate differed by zone in 2022 (Niagara Mohawk, Ameren Illinois, PG&E, SDG&E, LADWP, Tacoma Power) | each utility's tariff, see `rate_zones/README.md` |
| `bill_check_2022.csv` | Standard residential bill at 900 and 600 kWh a month in July 2022 for 14 utilities (15 rows, Niagara Mohawk in two zones): customer and energy charges, then with every rider and the default supply price. `verified` = yes for the 13 rows recomputed from the saved documents (12 utilities, Niagara Mohawk in two zones) | tariff sheets, rider statements and commission tables of each utility, mostly as archived by the Internet Archive (`source_urls`) |
| `host_benefit_programs.csv` | A non-exhaustive inventory of 28 programmes that return money to places or people near US generating plants: A bill credit to households, B payment to a local government or fund, C payment to neighbours or residents, D cheaper power through local ownership or allocation. A programme is listed when a source (statute, order, tariff, agreement, town record, published study, the WINDExchange database or a news report) describes who pays, who receives and on what basis, and the recipients are set by the location of a generating plant or storage facility (households, landowners, governments or funds of the host town, county or surrounding area, or the customers of a utility that owns or is allocated local generation). A programme known only from a database entry or a news report is listed with `verified` = no. General property taxes are left out; payments in lieu of taxes and production taxes shared with host governments are kept. `payment_form` (bill credit, electricity-indexed cheque, cash, payment to a government or fund, cheaper power, other) and `eligibility` (households of the host town, households of the host county, owners or residents near the plant, local governments, all customers of a utility, other) sort them by how the money arrives and who gets it. `verified` = yes for the 24 confirmed in a primary source | statutes, commission orders, utility tariffs, programme pages, town records, published studies, the WINDExchange database and news reports (`primary_source_url`, `other_source_url`) |
| `host_benefit_leads_not_counted.csv` | Four entries left out of the inventory under its rule, with the reason (`reason_not_counted`): two funds of a transmission line, one lead from a news item with no project identified, and the effect of a supply cable on the cost of an island utility | as above |
| `urdb_host_term_review.csv` | The 324 residential rate records in force in 2022 that name a host, plant, generating station, nuclear, wind, solar farm, community benefit, credit, discount, PILOT, good neighbour or proximity term, each read and given a category | URDB record text and the tariff it links |
| `urdb_distance_term_review.csv` | The 446 residential rate records in force in 2022 with a word for a distance (mile, radius, feet, adjacent, vicinity, dam, power station, kilometre, reservoir) in the name or description, or with any search term in a comment field, each read and given a category (`cat`), with the terms matched and the passage | URDB record text |
