# Price zones of six utilities

One file per utility: `geoid, utility_id_eia, zone, method, share`. Only tracts whose main utility (`tracts.parquet`) is that utility and that got a zone. Built by hand from the documents below, which were in force in 2022. Read by `07f_rate_zones.py`.

`share` = fraction of the tract's 2020 population in the zone it was given (town, place and ZIP lists; ZIP lists use the land share from the 2020 ZCTA-tract file), or 1 where the zone is taken at the tract's centre of population (polygons, elevation bands, county lists).

| File | Utility (EIA ID) | Zones | Source | Method |
|---|---|---|---|---|
| `zone_crosswalk_nimo.csv` | Niagara Mohawk, National Grid (13573) | SC-1 load zones A-F | PSC No. 220 Electricity, General Information I, *Territory to which schedule applies*, Leaves 5-23 | towns and cities of each zone matched to 2020 county subdivisions; towns listed under two zones left without a zone |
| `zone_crosswalk_ameren_il.csv` | Ameren Illinois (56697) | DS-1 Rate Zones I, II, III | Ill. C.C. No. 1, Sheets 2 to 2.017, *Cities, villages, communities and adjacent areas to which this schedule is applicable* | communities matched to 2020 places and county subdivisions |
| `zone_crosswalk_pge.csv` | Pacific Gas and Electric (14328) | E-1 baseline territories | Electric Preliminary Statement Part A, A.1.b *Baseline territories by county* and A.1.c *Description of baseline territories* | whole counties, and elevation bands (USGS 3DEP) where the tariff splits a county by elevation; territories defined by metes and bounds or division names left out, about two thirds of the tracts placed |
| `zone_crosswalk_sdge.csv` | San Diego Gas and Electric (16609) | baseline climate zones: coastal, inland, mountain, desert | SDG&E *Climate Zones* map layer (ArcGIS Online item 9c7f4ff6255946d7a86d6fca6934db40), linked from its baseline allowance page | zone polygon holding the tract's centre of population |
| `zone_crosswalk_ladwp.csv` | Los Angeles Department of Water and Power (11208) | Schedule R-1 Zone 1 and Zone 2 | Incremental Electric Rate Ordinance No. 184133, *General Provisions, Definitions, "Zones"* (ZIP codes of each zone) | ZIP codes of each zone, land share from the 2020 ZCTA-tract file |
| `zone_crosswalk_tacoma.csv` | Tacoma Power (18429) | Schedule A-1 variants of five cities and the rest | names of the six A-1 schedules in URDB; city limits from 2020 Census places | blocks take their 2020 place, the tract takes the zone with most of its people |
