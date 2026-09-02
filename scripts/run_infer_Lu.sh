#!/bin/bash
# Neural Wave test/inference launcher — style aligned with run_train_0520.sh
# Usage: bash scripts/run_test.sh [options]
#
# Spyder IPython 一行魔法命令（%runfile 只能运行 .py）:
# %runfile D:/03-WorkingSync/NeuralWave_Lu/inference_from_source.py --wdir D:/03-WorkingSync/NeuralWave_Lu --args "--spectrum-dir ../data/RawSpectrum --wave-nc ../data/global/ERA5_2022_wave_global.nc --wind-nc ../data/global/ERA5_2022_wind_global.nc --altimetry-nc ../data/altimetry_no_al_merged_2022.nc --start-date '2022-02-03 00:00:00' --end-date '2022-02-07 23:00:00' --lon 110.0 140.0 --lat 30.0 0.0 --model-path ./saved_models/pre_trained/pretrained_SCS_Yang_best_model.pth --config-file ./model_configs/model_unetParam_c5.gin --results-dir ./saved_models/pre_trained --batch-size 1 --lead-time 24 --num-workers 16 --device cuda:0 --sample-indices '0:120:24' --viz-samples '0,12,24,36,48,60,72,84'
set -e
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "$SCRIPT_DIR/.." && pwd)"
cd "$REPO_ROOT"

# ---- Source data ----
SPECTRUM_DIR="../data/RawSpectrum"
WAVE_NC="../data/global/ERA5_2024_wave_global.nc"
WIND_NC="../data/global/ERA5_2024_wind_global.nc"
ALTIMETRY_NC="../data/altimetry_no_al_merged_2024.nc"
START_DATE="2024-01-07 00:00:00"
END_DATE="2024-01-09 23:00:00"
LON0=110.0
LON1=140.0
LAT0=30.0
LAT1=0.0

CONFIG_FILE="./model_configs/model_unetParam_c5.gin"
# ---- Model / output ----
RESULTS_DIR="./saved_models/with_pretrain_model_model_unetParam_c5"
MODEL_PATH="${RESULTS_DIR}/best_model.pth"

RESULTS_DIR="./saved_models/pre_trained_SCS"
MODEL_PATH="${RESULTS_DIR}/pretrained_SCS_best_model.pth"

#RESULTS_DIR="./saved_models/with_pretrain_SCS_unetParam_c5_Jan"
#MODEL_PATH="${RESULTS_DIR}/best_model.pth"

#RESULTS_DIR="./saved_models/test/Joint-Trained"
#RESULTS_DIR="./saved_models/SCS_Trained"
#MODEL_PATH="${RESULTS_DIR}/best_model.pth"

#完整半年sk=13训练
#RESULTS_DIR="./saved_models/with_pretrain_model_model_unetParam_c5_FULL_skip13"
#MODEL_PATH="${RESULTS_DIR}/best_model.pth"

#2024年
RESULTS_DIR="./saved_models/with_pretrain_model_model_unetParam_c5_learnW" #优化参数
MODEL_PATH="${RESULTS_DIR}/best_model.pth"

#RESULTS_DIR="./saved_models/pre_trained"
#MODEL_PATH="${RESULTS_DIR}/pretrained_SCS_Yang_best_model.pth"


# ---- Inference hyperparameters ----
LEAD_TIME=24
BATCH_SIZE=1
NUM_WORKERS=0
DEVICE="cuda:0"

# ---- Data processing / options ----
COMPILE=false
SAVE_SAMPLE_NC=true
RESCALE_FORCINGS=false
NORM_STATS_PATH=""
INPUT_NORM_PATH=""
CACHED_LOADER=true

# ---- Optional sample controls ----
SAMPLE_INDICES="" #0:95:6
VIZ_SAMPLES="0:15:5" #注意这里是相对下标
SAVE_SPECTRA_SAMPLES=""
OUTPUT_PARAMS="swh,mwd,mwp,swh_alt" #swh,mwd,mwp,stokes,swh_alt, 不提供则解析预测的积分量，因此无高度计swh

print_help() {
    echo "Neural Wave Test/Inference (inference_from_source.py) — run_test.sh"
    echo "Usage: $0 [options]"
    echo ""
    echo "Options:"
    echo "  --spectrum-dir PATH         Spectrum root dir (GRIB/NC)"
    echo "  --wave-nc PATH              ERA5 wave NetCDF"
    echo "  --wind-nc PATH              ERA5 wind NetCDF"
    echo "  --altimetry-nc PATH         Altimetry NetCDF (empty string to skip)"
    echo "  --start-date STRING         Start datetime"
    echo "  --end-date STRING           End datetime"
    echo "  --lon MIN MAX               Longitude floats"
    echo "  --lat MAX MIN               Latitude floats, max first"
    echo "  --model-path PATH           Trained model .pth"
    echo "  --config-file PATH          Gin configuration file"
    echo "  --results-dir PATH          Output directory"
    echo "  --lead-time N               Lead time (default: 3)"
    echo "  --batch-size N              Batch size (default: 1)"
    echo "  --num-workers N             DataLoader workers (default: 8)"
    echo "  --device DEVICE             Device (default: cuda:0)"
    echo "  --compile                   Enable torch.compile"
    echo "  --no-compile                Disable torch.compile"
    echo "  --save-sample-nc            Save wave_parameters.nc"
    echo "  --rescale-forcings          Enable forcing normalization mode"
    echo "  --norm-stats-path PATH      Normalization stats JSON"
    echo "  --input-norm-path PATH      Parameterization input norm JSON"
    echo "  --sample-indices STR        e.g. '0:100:2' or '0,5,10'"
    echo "  --viz-samples STR           Samples for detailed visualization"
    echo "  --save-spectra-samples STR  Samples to save full spectra"
    echo "  --output-params STR         e.g. 'swh,mwd,mwp,stokes'"
    echo "  -h, --help                  Show this help"
}

while [[ $# -gt 0 ]]; do
    case $1 in
        --spectrum-dir) SPECTRUM_DIR="$2"; shift 2 ;;
        --wave-nc) WAVE_NC="$2"; shift 2 ;;
        --wind-nc) WIND_NC="$2"; shift 2 ;;
        --altimetry-nc) ALTIMETRY_NC="$2"; shift 2 ;;
        --start-date) START_DATE="$2"; shift 2 ;;
        --end-date) END_DATE="$2"; shift 2 ;;
        --lon) LON0="$2"; LON1="$3"; shift 3 ;;
        --lat) LAT0="$2"; LAT1="$3"; shift 3 ;;
        --model-path) MODEL_PATH="$2"; shift 2 ;;
        --config-file) CONFIG_FILE="$2"; shift 2 ;;
        --results-dir) RESULTS_DIR="$2"; shift 2 ;;
        --lead-time) LEAD_TIME="$2"; shift 2 ;;
        --batch-size) BATCH_SIZE="$2"; shift 2 ;;
        --num-workers) NUM_WORKERS="$2"; shift 2 ;;
        --device) DEVICE="$2"; shift 2 ;;
        --compile) COMPILE=true; shift ;;
        --no-compile) COMPILE=false; shift ;;
        --save-sample-nc) SAVE_SAMPLE_NC=true; shift ;;
        --rescale-forcings) RESCALE_FORCINGS=true; shift ;;
        --norm-stats-path) NORM_STATS_PATH="$2"; shift 2 ;;
        --input-norm-path) INPUT_NORM_PATH="$2"; shift 2 ;;
        --sample-indices) SAMPLE_INDICES="$2"; shift 2 ;;
        --viz-samples) VIZ_SAMPLES="$2"; shift 2 ;;
        --save-spectra-samples) SAVE_SPECTRA_SAMPLES="$2"; shift 2 ;;
        --output-params) OUTPUT_PARAMS="$2"; shift 2 ;;
        -h|--help) print_help; exit 0 ;;
        *)
            echo "Unknown option: $1"
            echo "Use --help for usage information"
            exit 1
            ;;
    esac
done

CMD=(python inference_from_source.py
    --spectrum-dir "$SPECTRUM_DIR"
    --wave-nc "$WAVE_NC"
    --wind-nc "$WIND_NC"
    --start-date "$START_DATE"
    --end-date "$END_DATE"
    --lon "$LON0" "$LON1"
    --lat "$LAT0" "$LAT1"
    --model-path "$MODEL_PATH"
    --config-file "$CONFIG_FILE"
    --results-dir "$RESULTS_DIR"
    --lead-time "$LEAD_TIME"
    --batch-size "$BATCH_SIZE"
    --num-workers "$NUM_WORKERS"
    --device "$DEVICE"
)

if [[ -n "$ALTIMETRY_NC" ]]; then
    CMD+=(--altimetry-nc "$ALTIMETRY_NC")
fi
if [[ "$COMPILE" == false ]]; then
    CMD+=(--no-compile)
fi
if [[ "$SAVE_SAMPLE_NC" == true ]]; then
    CMD+=(--save-sample-nc)
fi
if [[ "$RESCALE_FORCINGS" == true ]]; then
    CMD+=(--rescale-forcings)
fi
if [[ -n "$NORM_STATS_PATH" ]]; then
    CMD+=(--norm-stats-path "$NORM_STATS_PATH")
fi
if [[ -n "$INPUT_NORM_PATH" ]]; then
    CMD+=(--input-norm-path "$INPUT_NORM_PATH")
fi
if [[ -n "$SAMPLE_INDICES" ]]; then
    CMD+=(--sample-indices "$SAMPLE_INDICES")
fi
if [[ -n "$VIZ_SAMPLES" ]]; then
    CMD+=(--viz-samples "$VIZ_SAMPLES")
fi
if [[ -n "$SAVE_SPECTRA_SAMPLES" ]]; then
    CMD+=(--save-spectra-samples "$SAVE_SPECTRA_SAMPLES")
fi
if [[ -n "$OUTPUT_PARAMS" ]]; then
    CMD+=(--output-params "$OUTPUT_PARAMS")
fi

REPO_ROOT_WIN="$REPO_ROOT"
if [[ "$REPO_ROOT" =~ ^/mnt/([a-zA-Z])/(.*)$ ]]; then
    REPO_ROOT_WIN="${BASH_REMATCH[1]^}:/${BASH_REMATCH[2]}"
fi
PY_FILE_WIN="$REPO_ROOT_WIN/inference_from_source.py"
MAGIC_ARGS="$(printf '%q ' "${CMD[@]:2}")"

echo "=========================================="
echo "inference_from_source (run_test.sh)"
echo "=========================================="
echo "Repo: $REPO_ROOT"
echo "Spectrum Dir: $SPECTRUM_DIR"
echo "Wave NC: $WAVE_NC"
echo "Wind NC: $WIND_NC"
echo "Altimetry NC: ${ALTIMETRY_NC:-<none>}"
echo "Start / End: $START_DATE → $END_DATE"
echo "Lon / Lat: ($LON0, $LON1) / ($LAT0, $LAT1)"
echo "Model Path: $MODEL_PATH"
echo "Config: $CONFIG_FILE"
echo "Results Dir: $RESULTS_DIR"
echo "Lead / Batch: $LEAD_TIME / $BATCH_SIZE"
echo "Workers / Device: $NUM_WORKERS / $DEVICE"
echo "Compile: $COMPILE"
echo "Save Sample NC: $SAVE_SAMPLE_NC"
echo "Rescale forcings: $RESCALE_FORCINGS"
echo "Norm stats: ${NORM_STATS_PATH:-<none>}"
echo "Sample indices: ${SAMPLE_INDICES:-<none>}"
echo "Viz samples: ${VIZ_SAMPLES:-<none>}"
echo "Save spectra samples: ${SAVE_SPECTRA_SAMPLES:-<none>}"
echo "Output params: ${OUTPUT_PARAMS:-<none>}"
echo "=========================================="
echo "Spyder Magic:"
echo "%runfile $PY_FILE_WIN --wdir $REPO_ROOT_WIN --args \"$MAGIC_ARGS\""
echo "=========================================="
#printf 'Command: %q ' "${CMD[@]}"
#echo ""
#echo "=========================================="

exec "${CMD[@]}"
