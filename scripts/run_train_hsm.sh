#!/bin/bash
# Neural Wave training launcher — defaults synced with train_from_source.parse_args()
# Usage: bash scripts/run_train_0520.sh [options]
#
# Spyder IPython 一行魔法命令（%runfile 只能运行 .py，等价于本脚本默认参数）:
# 在 Spyder 控制台粘贴，按需修改 --device / --epochs 等参数即可。
#
# %runfile D:/03-WorkingSync/NeuralWave_Lu/train_from_source.py --wdir D:/03-WorkingSync/NeuralWave_Lu --args "--spectrum-dir ../data/RawSpectrum --wave-nc ../data/global/ERA5_2022_wave_global.nc --wind-nc ../data/global/ERA5_2022_wind_global.nc --altimetry-nc ../data/altimetry_no_al_merged_2022.nc --start-date '2022-01-01 00:00:00' --end-date '2022-01-30 23:00:00' --lon 116.0 124.0 --lat 30.0 20.0 --target-dx 0.05 --sample-interval 1 --config-file ./model_configs/model_unetParam_c5.gin --save-dir saved_models/with_pretrain_model_model_unetParam_c5 --checkpoint ./saved_models/pre_trained/pretrained_SCS_Yang_best_model.pth --swh-weight 0.0 --lead-time 3 --batch-size 1 --epochs 50 --learning-rate 5e-4 --patience 10 --train-split-ratio 0.9 --num-workers 8 --device cuda:0 --seed 42 --cache-root ../cache_from_source --spec-norm-path ../data/freq_wise_norm_SouthChinaSea_2022.nc"

set -e
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "$SCRIPT_DIR/.." && pwd)"
cd "$REPO_ROOT"

# ---- Source data (train_from_source.py defaults) ----

SPECTRUM_DIR="../data/RawSpectrum"
WAVE_NC="../data/global/ERA5_2022_wave_global.nc"
WIND_NC="../data/global/ERA5_2022_wind_global.nc"
ALTIMETRY_NC="../data/altimetry_5sat_merged_005deg_2022.nc" #"../data/altimetry_no_al_TWS_2022.nc"
BATHYMETRY_NC="../data/Grid_bathymetry_0.05.nc"  #hsm
BUOY_NC="../data/buoy_swh_grid_005deg_20250101_20260731.nc"  #shc


START_DATE="2022-01-01 00:00:00"
END_DATE="2022-01-02 23:00:00"
SAMPLE_INTERVAL=2
# Passed to train_from_source as: --lon 110.0 140.0  --lat 30.0 0.0
# Cache dir segment (dataloader): lon(110.0, 140.0)_lat(30.0, 0.0)
LON0=116.0
LON1=124.0
LAT0=30.0
LAT1=20.0

# ---- Model / output ----
CONFIG_FILE="./model_configs/Regional_model_mlpParam_c5_sdnEmb2_NNTend.gin"
SAVE_DIR="saved_models/Regional_case1"
CHECKPOINT="saved_models/model_mlpParam_c5_sdnEmb2_NNTend_0720/best_model.pth"
SWH_WEIGHT=0.01
BUOY_WEIGHT=0.01  #SHC

# ---- Training hyperparameters ----
LEAD_TIME=1
TARGET_DX=0.05
BATCH_SIZE=1
EPOCHS=50
LEARNING_RATE=5e-4
PATIENCE=20
TRAIN_SPLIT_RATIO=0.9
NUM_WORKERS=0
DEVICE="cuda:0"

# ---- Data processing ----
RESCALE_FORCINGS=false
NORM_STATS_PATH=""
SPEC_NORM_PATH="../data/freq_wise_norm_SouthChinaSea_2022.nc" # per-frequency spectrum normalization NetCDF (freq_mean/freq_std)
SPARSE_MASK_PATH=""
INPUT_NORM_PATH=""
CACHE_ROOT="../cache_from_source"

# ---- Freeze / reproducibility / compile ----
FREEZE_CLASSES=""
FREEZE_ATTR=""
SEED=42
DETERMINISTIC=false
COMPILE=false

print_help() {
    echo "Neural Wave Model Training (train_from_source.py) — run_train_0520.sh"
    echo "Usage: $0 [options]"
    echo ""
    echo "Options:"
    echo "  --spectrum-dir PATH        Spectrum root dir (GRIB/NC)"
    echo "  --wave-nc PATH             ERA5 wave NetCDF"
    echo "  --wind-nc PATH             ERA5 wind NetCDF"
    echo "  --altimetry-nc PATH        Altimetry NetCDF for SWH loss"
    echo "  --bathymetry-nc PATH       Optional depth NetCDF (requires --target-dx)"  #hsm
    echo "  --buoy-nc PATH             Buoy NetCDF for SWH loss"  #shc
    echo "  --buoy-weight FLOAT        buoy loss weight (default: 0.01)"  #SHC
    echo "  --start-date STRING        Start datetime"
    echo "  --end-date STRING          End datetime"
    echo "  --lon MIN MAX              Longitude floats (default: 110.0 140.0)"
    echo "  --lat MAX MIN              Latitude floats, max first (default: 30.0 0.0)"
    echo "  --config-file PATH         Gin configuration file"
    echo "  --save-dir PATH            Model save directory"
    echo "  --checkpoint PATH          Pretrained checkpoint to resume"
    echo "  --swh-weight FLOAT         SWH loss weight (default: 0.01)"
    echo "  --lead-time N              Lead time (default: 3)"
    echo "  --sample-interval N        Hours between sample start times (default: 1)"
    echo "  --target-dx FLOAT          Dense-grid spacing in degrees (default: 0.05; empty to disable)"
    echo "  --batch-size N             Batch size (default: 1)"
    echo "  --epochs N                 Epochs (default: 50)"
    echo "  --learning-rate FLOAT      Learning rate (default: 5e-4)"
    echo "  --patience N               Early stopping patience (default: 10)"
    echo "  --train-split-ratio FLOAT  Train/val split (default: 0.9)"
    echo "  --num-workers N            DataLoader workers (default: 8)"
    echo "  --device DEVICE            Device (default: cuda:1)"
    echo "  --rescale-forcings         Enable forcing normalization"
    echo "  --no-rescale-forcings      Disable forcing normalization"
    echo "  --norm-stats-path PATH     Normalization stats JSON"
    echo "  --spec-norm-path PATH      Per-frequency spectrum norm NetCDF"
    echo "  --sparse-mask-path PATH    Sparse mask .nc"
    echo "  --input-norm-path PATH     Parameterization input norm JSON"
    echo "  --cache-root PATH          Cache root directory"
    echo "  --freeze-classes LIST      Comma-separated classes to freeze"
    echo "  --freeze-attr NAME         Submodule attr to freeze"
    echo "  --seed N                   Global seed (default: 42)"
    echo "  --deterministic            Deterministic algorithms"
    echo "  --compile                  Enable torch.compile"
    echo "  -h, --help                 Show this help"
}

while [[ $# -gt 0 ]]; do
    case $1 in
        --spectrum-dir) SPECTRUM_DIR="$2"; shift 2 ;;
        --wave-nc) WAVE_NC="$2"; shift 2 ;;
        --wind-nc) WIND_NC="$2"; shift 2 ;;
        --altimetry-nc) ALTIMETRY_NC="$2"; shift 2 ;;
        --bathymetry-nc) BATHYMETRY_NC="$2"; shift 2 ;;  #hsm
        --buoy-nc) BUOY_NC="$2"; shift 2 ;;  #shc
        --buoy-weight) BUOY_WEIGHT="$2"; shift 2 ;;  #SHC
        --start-date) START_DATE="$2"; shift 2 ;;
        --end-date) END_DATE="$2"; shift 2 ;;
        --lon) LON0="$2"; LON1="$3"; shift 3 ;;
        --lat) LAT0="$2"; LAT1="$3"; shift 3 ;;
        --config-file) CONFIG_FILE="$2"; shift 2 ;;
        --save-dir) SAVE_DIR="$2"; shift 2 ;;
        --checkpoint) CHECKPOINT="$2"; shift 2 ;;
        --swh-weight) SWH_WEIGHT="$2"; shift 2 ;;
        --lead-time) LEAD_TIME="$2"; shift 2 ;;
        --sample-interval) SAMPLE_INTERVAL="$2"; shift 2 ;;
        --target-dx) TARGET_DX="$2"; shift 2 ;;
        --batch-size) BATCH_SIZE="$2"; shift 2 ;;
        --epochs) EPOCHS="$2"; shift 2 ;;
        --learning-rate) LEARNING_RATE="$2"; shift 2 ;;
        --patience) PATIENCE="$2"; shift 2 ;;
        --train-split-ratio) TRAIN_SPLIT_RATIO="$2"; shift 2 ;;
        --num-workers) NUM_WORKERS="$2"; shift 2 ;;
        --device) DEVICE="$2"; shift 2 ;;
        --rescale-forcings) RESCALE_FORCINGS=true; shift ;;
        --no-rescale-forcings) RESCALE_FORCINGS=false; shift ;;
        --norm-stats-path) NORM_STATS_PATH="$2"; shift 2 ;;
        --spec-norm-path) SPEC_NORM_PATH="$2"; shift 2 ;;
        --sparse-mask-path) SPARSE_MASK_PATH="$2"; shift 2 ;;
        --input-norm-path) INPUT_NORM_PATH="$2"; shift 2 ;;
        --cache-root) CACHE_ROOT="$2"; shift 2 ;;
        --freeze-classes) FREEZE_CLASSES="$2"; shift 2 ;;
        --freeze-attr) FREEZE_ATTR="$2"; shift 2 ;;
        --seed) SEED="$2"; shift 2 ;;
        --deterministic) DETERMINISTIC=true; shift ;;
        --compile) COMPILE=true; shift ;;
        -h|--help) print_help; exit 0 ;;
        *)
            echo "Unknown option: $1"
            echo "Use --help for usage information"
            exit 1
            ;;
    esac
done

CMD=(python train_from_source.py
    --spectrum-dir "$SPECTRUM_DIR"
    --wave-nc "$WAVE_NC"
    --wind-nc "$WIND_NC"
    --altimetry-nc "$ALTIMETRY_NC"
    --start-date "$START_DATE"
    --end-date "$END_DATE"
    --lon "$LON0" "$LON1"
    --lat "$LAT0" "$LAT1"
    --config-file "$CONFIG_FILE"
    --save-dir "$SAVE_DIR"
    --swh-weight "$SWH_WEIGHT"
    --lead-time "$LEAD_TIME"
    --sample-interval "$SAMPLE_INTERVAL"
    --batch-size "$BATCH_SIZE"
    --epochs "$EPOCHS"
    --learning-rate "$LEARNING_RATE"
    --patience "$PATIENCE"
    --train-split-ratio "$TRAIN_SPLIT_RATIO"
    --num-workers "$NUM_WORKERS"
    --device "$DEVICE"
    --seed "$SEED"
    --cache-root "$CACHE_ROOT"
)

if [[ -n "$TARGET_DX" ]]; then
    CMD+=(--target-dx "$TARGET_DX")
fi
if [[ -n "$BATHYMETRY_NC" ]]; then  #hsm
    CMD+=(--bathymetry-nc "$BATHYMETRY_NC")  #hsm
fi
if [[ -n "$BUOY_NC" ]]; then  #shc
    CMD+=(--buoy-nc "$BUOY_NC" --buoy-weight "$BUOY_WEIGHT")  #shc
fi
if [[ "$RESCALE_FORCINGS" == true ]]; then
    CMD+=(--rescale-forcings)
fi
if [[ -n "$NORM_STATS_PATH" ]]; then
    CMD+=(--norm-stats-path "$NORM_STATS_PATH")
fi
if [[ -n "$SPEC_NORM_PATH" ]]; then
    CMD+=(--spec-norm-path "$SPEC_NORM_PATH")
fi
if [[ -n "$SPARSE_MASK_PATH" ]]; then
    CMD+=(--sparse-mask-path "$SPARSE_MASK_PATH")
fi
if [[ -n "$CHECKPOINT" ]]; then
    CMD+=(--checkpoint "$CHECKPOINT")
fi
if [[ -n "$INPUT_NORM_PATH" ]]; then
    CMD+=(--input-norm-path "$INPUT_NORM_PATH")
fi
if [[ -n "$FREEZE_CLASSES" ]]; then
    CMD+=(--freeze-classes "$FREEZE_CLASSES")
fi
if [[ -n "$FREEZE_ATTR" ]]; then
    CMD+=(--freeze-attr "$FREEZE_ATTR")
fi
if [[ "$DETERMINISTIC" == true ]]; then
    CMD+=(--deterministic)
fi
if [[ "$COMPILE" == true ]]; then
    CMD+=(--compile)
fi

REPO_ROOT_WIN="$REPO_ROOT"
if [[ "$REPO_ROOT" =~ ^/mnt/([a-zA-Z])/(.*)$ ]]; then
    REPO_ROOT_WIN="${BASH_REMATCH[1]^}:/${BASH_REMATCH[2]}"
fi
PY_FILE_WIN="$REPO_ROOT_WIN/train_from_source.py"
MAGIC_ARGS="$(printf '%q ' "${CMD[@]:2}")"

echo "=========================================="
echo "train_from_source (run_train_0520.sh)"
echo "=========================================="
echo "Repo: $REPO_ROOT"
echo "Spectrum Dir: $SPECTRUM_DIR"
echo "Wave NC: $WAVE_NC"
echo "Wind NC: $WIND_NC"
echo "Altimetry NC: $ALTIMETRY_NC"
echo "Start / End: $START_DATE → $END_DATE"
echo "Lon / Lat: ($LON0, $LON1) / ($LAT0, $LAT1)"
echo "Config: $CONFIG_FILE"
echo "Save Dir: $SAVE_DIR"
echo "Checkpoint: ${CHECKPOINT:-<none>}"
echo "SWH weight: $SWH_WEIGHT"
echo "Lead / Sample interval / Target dx: $LEAD_TIME / $SAMPLE_INTERVAL / ${TARGET_DX:-<none>}"
echo "Batch / Epochs: $BATCH_SIZE / $EPOCHS"
echo "LR / Patience: $LEARNING_RATE / $PATIENCE"
echo "Train split / Workers: $TRAIN_SPLIT_RATIO / $NUM_WORKERS"
echo "Device: $DEVICE"
echo "Rescale forcings: $RESCALE_FORCINGS"
echo "Norm stats: ${NORM_STATS_PATH:-<none>}"
echo "Spec norm: ${SPEC_NORM_PATH:-<none>}"
echo "Sparse mask: ${SPARSE_MASK_PATH:-<none>}"
echo "Input norm: ${INPUT_NORM_PATH:-<none>}"
echo "Cache root: $CACHE_ROOT"
echo "Freeze: ${FREEZE_CLASSES:-<none>} attr=${FREEZE_ATTR:-<none>}"
echo "Seed / Deterministic / Compile: $SEED / $DETERMINISTIC / $COMPILE"
echo "=========================================="
echo "Spyder Magic:"
echo "%runfile $PY_FILE_WIN --wdir $REPO_ROOT_WIN --args \"$MAGIC_ARGS\""
echo "=========================================="
printf 'Command: %q ' "${CMD[@]}"
echo ""
echo "=========================================="

exec "${CMD[@]}"
