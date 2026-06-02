#!/bin/bash

set -e

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_DIR="$(dirname "$SCRIPT_DIR")"
cd "$REPO_DIR"

SPECTRUM_DIR="./examples/data/wave_spectrum_nc_2022_demo"
WAVE_NC="./examples/data/environ_forcings/ERA5_2022_wave_fujian_demo.nc"
WIND_NC="./examples/data/environ_forcings/ERA5_2022_wind_fujian_demo.nc"
ALTIMETRY_NC="./examples/data/altimetry_no_al_merged_2022_demo.nc"
LON_MIN=118
LON_MAX=126
LAT_MAX=32
LAT_MIN=15
SWH_WEIGHT=0.01

START_DATE="2022-01-01 00:00:00"
END_DATE="2022-01-02 23:00:00"

CONFIG_FILE="./model_configs/model_mlp.gin"
SAVE_DIR="./examples/outputs/demo_train"

PYTHON_BIN="${PYTHON_BIN:-python}"
DEVICE="cuda:0"
LEAD_TIME=3
SAMPLE_INTERVAL=3
BATCH_SIZE=1
EPOCHS=1
LR=5e-4
PATIENCE=2
TRAIN_SPLIT=0.8
NUM_WORKERS=0
SEED=42

while [[ $# -gt 0 ]]; do
  case $1 in
    --device) DEVICE="$2"; shift 2 ;;
    --altimetry-nc) ALTIMETRY_NC="$2"; shift 2 ;;
    --lon) LON_MIN="$2"; LON_MAX="$3"; shift 3 ;;
    --lat) LAT_MAX="$2"; LAT_MIN="$3"; shift 3 ;;
    --swh-weight) SWH_WEIGHT="$2"; shift 2 ;;
    --save-dir) SAVE_DIR="$2"; shift 2 ;;
    --sample-interval) SAMPLE_INTERVAL="$2"; shift 2 ;;
    *) echo "Unknown option: $1"; exit 1 ;;
  esac
done

mkdir -p "$SAVE_DIR"

echo "Running demo training..."
echo "Sample interval: $SAMPLE_INTERVAL"
echo "Altimetry NC: $ALTIMETRY_NC"
echo "Lon subset: $LON_MIN $LON_MAX"
echo "Lat subset: $LAT_MAX $LAT_MIN"
echo "SWH weight: $SWH_WEIGHT"
"$PYTHON_BIN" train_from_source.py \
  --spectrum-dir "$SPECTRUM_DIR" \
  --wave-nc "$WAVE_NC" \
  --wind-nc "$WIND_NC" \
  --altimetry-nc "$ALTIMETRY_NC" \
  --lon "$LON_MIN" "$LON_MAX" \
  --lat "$LAT_MAX" "$LAT_MIN" \
  --swh-weight "$SWH_WEIGHT" \
  --start-date "$START_DATE" \
  --end-date "$END_DATE" \
  --config-file "$CONFIG_FILE" \
  --save-dir "$SAVE_DIR" \
  --device "$DEVICE" \
  --lead-time "$LEAD_TIME" \
  --sample-interval "$SAMPLE_INTERVAL" \
  --batch-size "$BATCH_SIZE" \
  --epochs "$EPOCHS" \
  --learning-rate "$LR" \
  --patience "$PATIENCE" \
  --train-split-ratio "$TRAIN_SPLIT" \
  --num-workers "$NUM_WORKERS" \
  --seed "$SEED" \
  --no-compile
  

echo "Done. Model should be at: $SAVE_DIR/best_model.pth"
