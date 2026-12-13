#!/usr/bin/env bash
# Full reproduction, in order:   bash run_all.sh   (about six minutes on a laptop once the raw files are in data_raw/)
# 00_download.py fetches the raw files (about 20 GB); it skips what is already there.
# Stops at the first script that fails.
set -euo pipefail
cd "$(dirname "$0")"

step() { echo; echo "=== $1"; }
run() {   # run one script, print its time, and stop the whole run if it fails
  local t0=$SECONDS
  if python "$1.py"; then echo "--- $1 done in $((SECONDS - t0)) s"
  else echo; echo "FAILED: $1.py. The run stopped here; tables written by later scripts are from an earlier run, if they exist."; exit 1
  fi
}

step "0. Raw files"
if [ "${PP_SKIP_DOWNLOAD:-0}" != 1 ]; then run 00_download; fi

step "1. Utilities, plants and tracts"
run 01_utilities          # price, bill and use of every utility, state and year
run 02_plants             # plants, plant-years, openings and retirements
run 03_tracts_acs         # ACS tract table
run 04_tracts_lead        # LEAD tract table
run 03c_tracts_hist       # tracts of the 1990 and 2000 censuses and the ACS 2006-2010
run 05_territories        # which utility serves each tract
run 06_tracts             # one table of tracts: distances, prices, bills
run 06b_territory_check   # utility placement against utility ZIP lists

step "2. Results"
run 07_gradients          # prices, bills and burden by distance band
run 08_hosting            # utilities that host generation
run 09_event_study        # plant openings and retirements
run 10_wholesale          # node prices against load-zone prices
run 11_returns_costs      # property tax of host counties; air, emissions, outages
run 12_credit             # a bill credit by distance
run 12b_placement         # where plants opened and closed, and who lived near them
run 12c_blocks            # people near plants counted by census blocks and block groups

step "3. Checks and figures"
run 13_validation
run 14_figures

step "4. Maps"
run 15_map_layers         # layers for the QGIS project in qgis/
run 16_maps               # maps for the supplement

echo; echo "All scripts ran."
