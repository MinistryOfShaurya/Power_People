#!/usr/bin/env bash
# Run every script in order with:   bash run_all.sh
# The full run takes about 30 minutes once the raw files are in data_raw/.
# 00_download.py first downloads the raw files (about 20 GB) and skips the files that are already there.
# The run stops at the first script that fails.
set -euo pipefail
cd "$(dirname "$0")"

step() { echo; echo "=== $1"; }
run() {   # Run one script and print how long it took. Stop the whole run if the script fails.
  local t0=$SECONDS
  if python "$1.py"; then echo "--- $1 done in $((SECONDS - t0)) s"
  else echo; echo "FAILED: $1.py (tables of later scripts, if any, are from an earlier run)"; exit 1
  fi
}

step "0. Raw files"
if [ "${PP_SKIP_DOWNLOAD:-0}" != 1 ]; then run 00_download; fi

step "1. Utilities, plants and tracts"
run 01_utilities          # price, bill and electricity use of every utility, by state and year
run 02_plants             # plants operating in each year, openings and retirements
run 03_tracts_acs         # tract table from the ACS
run 04_tracts_lead        # tract table from the LEAD data
run 03c_tracts_hist       # tract tables for 1990, 2000 and ACS 2006-2010
run 05_territories        # which utility serves each tract
run 06_tracts             # main tract table with distances, prices and bills
run 06b_territory_check   # compares the utility of each tract with the utilities listed for its ZIP codes
run 06c_block_bands       # share of each tract's residents in each distance band, from census blocks

step "2. Results"
run 07_gradients          # prices, bills and burden by distance band
run 07d_leave_one_out     # price near plants with each state left out, by operator of the nearest plant, and in New York
run 07e_rate_schedules    # bills from the residential rate schedules (URDB), by distance band
run 07f_rate_zones        # price zones inside six utilities
run 07g_bill_check        # July 2022 bills and host-benefit programmes collected by hand
run 07h_public_power      # public power near plants under each allocation, with each county left out, and by owner type
run 07i_price_checks      # bootstrap margins, estimates without New York or short-form utilities, checks on the rate search
run 08_hosting            # prices and bills of utilities that host generation
run 09_event_study        # utility prices around plant openings and retirements
run 10_wholesale          # day-ahead prices at plant nodes compared with load zones
run 11_returns_costs      # property tax of host counties, air quality, emissions and outages
run 12_credit             # cost and recipients of a bill credit that depends on distance
run 12b_siting            # where plants opened and closed, and who lived near them
run 12c_blocks            # people near plants, counted from blocks and block groups
run 12d_host_counties     # concentration of capacity among counties, and the counties where new capacity opened
run 12e_new_sites         # residents and poverty near sites opened in each decade, from 2020 blocks

step "3. Checks and figures"
run 13_validation
run 14_figures

step "4. Maps"
run 15_map_layers         # layers for the QGIS project
run 16_maps               # maps for the supplement

echo; echo "All scripts ran."
