#!/bin/bash

set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_DIR="$(dirname "$SCRIPT_DIR")"
cd "$REPO_DIR"

PYTHON_BIN="${PYTHON_BIN:-python}"
SPECTRUM_DIR="./examples/data/wave_spectrum_nc_2022_demo"
WAVE_NC="./examples/data/environ_forcings/ERA5_2022_wave_fujian_demo.nc"
WIND_NC="./examples/data/environ_forcings/ERA5_2022_wind_fujian_demo.nc"
START_DATE="2022-01-01 00:00:00"
END_DATE="2022-01-02 23:00:00"
PRE_CACHE_PATH=""
FORCE=false

while [[ $# -gt 0 ]]; do
  case $1 in
    --pre-cache-path|--pre-cache) PRE_CACHE_PATH="$2"; shift 2 ;;
    --start-date) START_DATE="$2"; shift 2 ;;
    --end-date) END_DATE="$2"; shift 2 ;;
    --force) FORCE=true; shift ;;
    *) echo "Unknown option: $1"; exit 1 ;;
  esac
done

if [[ -z "$PRE_CACHE_PATH" ]]; then
  PRE_CACHE_PATH="$(SPECTRUM_DIR="$SPECTRUM_DIR" WAVE_NC="$WAVE_NC" WIND_NC="$WIND_NC" START_DATE="$START_DATE" END_DATE="$END_DATE" "$PYTHON_BIN" -c "import os; from dataset_source import resolve_e2e_pre_cache_dir; print(resolve_e2e_pre_cache_dir(spectrum_dir=os.environ['SPECTRUM_DIR'], wave_nc=os.environ['WAVE_NC'], wind_nc=os.environ['WIND_NC'], start_date=os.environ['START_DATE'], end_date=os.environ['END_DATE'], pre_cache_root='./examples/cache/e2e_precache'))")"
fi

ARGS=(
  --spectrum-dir "$SPECTRUM_DIR"
  --wave-nc "$WAVE_NC"
  --wind-nc "$WIND_NC"
  --start-date "$START_DATE"
  --end-date "$END_DATE"
  --pre-cache-path "$PRE_CACHE_PATH"
)
if [[ "$FORCE" == true ]]; then ARGS+=(--force); fi

echo "Building demo E2E pre-cache: $PRE_CACHE_PATH"
"$PYTHON_BIN" scripts/build_e2e_pre_cache.py "${ARGS[@]}"
