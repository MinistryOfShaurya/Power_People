#!/usr/bin/env bash
# Full run, in order:   bash run_all.sh   (about 30 minutes once the raw files are in data_raw/)
# 00_download.py gets the raw files (about 20 GB), skips what is already there
# Stops at the first script that fails
set -euo pipefail
cd "$(dirname "$0")"

step() { echo; echo "=== $1"; }
run() {   # run one script, print its time, stop if it fails
  local t0=$SECONDS
  if python "$1.py"; then echo "--- $1 done in $((SECONDS - t0)) s"
  else echo; echo "FAILED: $1.py (tables of later scripts, if any, are from an earlier run)"; exit 1
  fi
}

step "0. Raw files"
if [ "${PP_SKIP_DOWNLOAD:-0}" != 1 ]; then run 00_download; fi

step "1. Utilities, plants and tracts"
run 01_utilities          # price, bill and use of every utility, state and year
run 02_plants             # plants, plant-years, openings and retirements
run 03_tracts_acs         # ACS tract table
run 04_tracts_lead        # LEAD tract table
run 03c_tracts_hist       # tracts of 1990, 2000 and ACS 2006-2010
run 05_territories        # which utility serves each tract
run 06_tracts             # tract table: distances, prices, bills
run 06b_territory_check   # allocation of tracts to utilities vs utility ZIP lists
run 06c_block_bands       # share of each tract's residents in each distance band, from census blocks

step "2. Results"
run 07_gradients          # prices, bills and burden by distance band
run 07d_leave_one_out     # price near plants: one state left out, operator of the nearest plant, New York
run 07e_rate_schedules    # residential rate schedules (URDB) by distance band
run 07f_rate_zones        # price zones inside six utilities
run 07g_bill_check        # hand checks: July-2022 bills, host-benefit programmes
run 07h_public_power      # public power near plants: allocations, counties left out, owner x distance
run 07i_price_checks      # bootstrap margins, New York and short-form utilities left out, rate-search checks
run 08_hosting            # utilities that host generation
run 09_event_study        # plant openings and retirements
run 10_wholesale          # node vs load zone prices
run 11_returns_costs      # property tax of host counties, air, emissions, outages
run 12_credit             # a bill credit by distance
run 12b_siting            # where plants opened and closed, and who lived near them
run 12c_blocks            # people near plants from blocks and block groups
run 12d_host_counties     # concentration of capacity among counties, where new capacity went
run 12e_new_sites         # residents and poverty near sites opened in each decade, from 2020 blocks

step "3. Checks and figures"
run 13_validation
run 14_figures

step "4. Maps"
run 15_map_layers         # layers for the QGIS project
run 16_maps               # maps for the supplement

echo; echo "All scripts ran."
