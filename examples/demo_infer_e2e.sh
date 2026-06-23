#!/bin/bash

set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_DIR="$(dirname "$SCRIPT_DIR")"
cd "$REPO_DIR"

SPECTRUM_DIR="./examples/data/wave_spectrum_nc_2022_demo"
WAVE_NC="./examples/data/environ_forcings/ERA5_2022_wave_fujian_demo.nc"
WIND_NC="./examples/data/environ_forcings/ERA5_2022_wind_fujian_demo.nc"
START_DATE="2022-01-02 00:00:00"
END_DATE="2022-01-02 12:00:00"

CONFIG_FILE="./model_configs/model_mlp.gin"
MODEL_PATH="./examples/outputs/demo_train/best_model.pth"
RESULTS_DIR="./examples/outputs/demo_infer_e2e"

PYTHON_BIN="${PYTHON_BIN:-python}"
DEVICE="cuda:0"
NUM_WORKERS=1
MAX_OUTSTANDING=2
IWP_SAVE_INTERVAL=3
SAVE_AS="npy"
USE_PRE_CACHE=true
PRE_CACHE_PATH="./examples/cache/e2e_precache"
BUILD_PRE_CACHE=false
FORCE_REBUILD_PRE_CACHE=false
NO_PREFETCH=false
NO_ASYNC=false
EVAL=false

while [[ $# -gt 0 ]]; do
  case $1 in
    --device) DEVICE="$2"; shift 2 ;;
    --model-path) MODEL_PATH="$2"; shift 2 ;;
    --results-dir) RESULTS_DIR="$2"; shift 2 ;;
    --start-date) START_DATE="$2"; shift 2 ;;
    --end-date) END_DATE="$2"; shift 2 ;;
    --num-workers) NUM_WORKERS="$2"; shift 2 ;;
    --max-outstanding) MAX_OUTSTANDING="$2"; shift 2 ;;
    --pre-cache-path|--pre-cache) PRE_CACHE_PATH="$2"; shift 2 ;;
    --no-pre-cache) USE_PRE_CACHE=false; shift ;;
    --build-pre-cache) BUILD_PRE_CACHE=true; shift ;;
    --force-rebuild-pre-cache) FORCE_REBUILD_PRE_CACHE=true; shift ;;
    --no-prefetch) NO_PREFETCH=true; shift ;;
    --no-async) NO_ASYNC=true; shift ;;
    --eval) EVAL=true; shift ;;
    *) echo "Unknown option: $1"; exit 1 ;;
  esac
done

mkdir -p "$RESULTS_DIR"

CACHE_ARGS=()
if [[ "$USE_PRE_CACHE" == true ]]; then
  CACHE_ARGS+=(--pre-cache-path "$PRE_CACHE_PATH")
  if [[ "$BUILD_PRE_CACHE" == true || ! -f "$PRE_CACHE_PATH/manifest.json" ]]; then
    CACHE_ARGS+=(--build-pre-cache)
  fi
  if [[ "$FORCE_REBUILD_PRE_CACHE" == true ]]; then
    CACHE_ARGS+=(--force-rebuild-pre-cache)
  fi
fi

PIPELINE_ARGS=()
if [[ "$NO_PREFETCH" == true ]]; then PIPELINE_ARGS+=(--no-prefetch); fi
if [[ "$NO_ASYNC" == true ]]; then PIPELINE_ARGS+=(--no-async); fi
if [[ "$EVAL" == true ]]; then PIPELINE_ARGS+=(--eval); fi

echo "Running demo E2E inference..."
if [[ "$USE_PRE_CACHE" == true ]]; then
  echo "E2E pre-cache path/root: $PRE_CACHE_PATH"
else
  echo "E2E provider: raw source"
fi

"$PYTHON_BIN" inference_E2E.py \
  --spectrum-dir "$SPECTRUM_DIR" \
  --wave-nc "$WAVE_NC" \
  --wind-nc "$WIND_NC" \
  --start-date "$START_DATE" \
  --end-date "$END_DATE" \
  --config-file "$CONFIG_FILE" \
  --model-path "$MODEL_PATH" \
  --results-dir "$RESULTS_DIR" \
  --device "$DEVICE" \
  --num-workers "$NUM_WORKERS" \
  --max-outstanding "$MAX_OUTSTANDING" \
  --iwp-save-interval "$IWP_SAVE_INTERVAL" \
  --save-as "$SAVE_AS" \
  --output-params "swh,mwd,mwp" \
  "${CACHE_ARGS[@]}" \
  "${PIPELINE_ARGS[@]}"

echo "Done. Results at: $RESULTS_DIR"
