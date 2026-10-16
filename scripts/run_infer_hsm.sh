#!/bin/bash

# Neural Wave Inference From Source Script
# Usage: bash scripts/run_infer_from_source.sh [options]

# Spyder IPython 一行魔法命令（%runfile 只能运行 .py）:
# %runfile D:/03-WorkingSync/NeuralWave_Lu/inference_from_source.py --wdir D:/03-WorkingSync/NeuralWave_Lu --args "--spectrum-dir ../data/RawSpectrum --wave-nc ../data/global/ERA5_2022_wave_global.nc --wind-nc ../data/global/ERA5_2022_wind_global.nc --altimetry-nc ../data/altimetry_no_al_merged_2022.nc --start-date '2022-02-03 00:00:00' --end-date '2022-02-07 23:00:00' --lon 110.0 140.0 --lat 30.0 0.0 --model-path ./saved_models/pre_trained/pretrained_SCS_Yang_best_model.pth --config-file ./model_configs/model_unetParam_c5.gin --results-dir ./saved_models/pre_trained --batch-size 1 --lead-time 24 --num-workers 16 --device cuda:0 --cached-loader --sample-indices '0:120:24' --viz-samples '0,12,24,36,48,60,72,84'
set -e
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "$SCRIPT_DIR/.." && pwd)"
cd "$REPO_ROOT"

# Defaults (adjust to your environment)
SPECTRUM_DIR="../data/RawSpectrum"
WAVE_NC="../data/global/ERA5_2023_wave_global.nc"
WIND_NC="../data/global/ERA5_2023_wind_global.nc"
ALTIMETRY_NC="../data/altimetry_8sat_merged_005deg_2023.nc"
BATHYMETRY_NC="../data/Grid_bathymetry_0.05.nc"  #hsm regional_bathymetry_0.05.nc最小水深为1m，疑似容易溢出
BUOY_NC="../data/buoy_swh_grid_005deg_2010-2024.nc"  #LWF
START_DATE='2023-01-01 00:00:00'
END_DATE='2023-01-07 23:00:00'
LON0=116.0
LON1=124.0
LAT0=30.0
LAT1=20.0
TARGET_DX=0.05

#CONFIG_FILE="./model_configs/model_unetParam_c5.gin"
#SAVE_DIR="./saved_models/pre_trained_SCS/pretrained_SCS_best_model.pth"
#case 0, 即粗分辨率上调好的
CONFIG_FILE="./model_configs/model_mlpParam_c5_sdnEmb2_NNTend_0720.gin"
SAVE_DIR="saved_models/model_mlpParam_c5_sdnEmb2_NNTend_0720"
MODEL_PATH="saved_models/model_mlpParam_c5_sdnEmb2_NNTend_0720/best_model.pth"
RESULTS_DIR="./saved_models/model_mlpParam_c5_sdnEmb2_NNTend_0720"

CONFIG_FILE="./model_configs/Regional_model_mlpParam_c5_sdnEmb2_NNTend.gin"
SAVE_DIR="saved_models/Regional_model_mlpParam_c5_sdnEmb2_NNTend_0720"
MODEL_PATH="saved_models/model_mlpParam_c5_sdnEmb2_NNTend_0720/best_model.pth"
RESULTS_DIR="./saved_models/Regional_model_mlpParam_c5_sdnEmb2_NNTend_0720"

#case 4, 多任务
CONFIG_FILE="./model_configs/Regional_model_mlpParam_c5_sdnEmb2_NNTend.gin"
SAVE_DIR="saved_models/Regional_case4_diff"
MODEL_PATH="saved_models/Regional_case4_diff/best_model.pth"
RESULTS_DIR="./saved_models/Regional_case4_diff"

#case 0, 即粗分辨率上调好的
CONFIG_FILE="./model_configs/Regional_model_mlpParam_c5_sdnEmb2_NNTend.gin" #Gin要换成小时间步
SAVE_DIR="saved_models/model_mlpParam_c5_sdnEmb2_NNTend_0720"
MODEL_PATH="saved_models/model_mlpParam_c5_sdnEmb2_NNTend_0720/best_model.pth"
RESULTS_DIR="./saved_models/model_mlpParam_c5_sdnEmb2_NNTend_0720"

#case 2, 调整了mask之后，进行了完整的50步训练
CONFIG_FILE="./model_configs/Regional_model_mlpParam_c5_sdnEmb2_NNTend.gin"
SAVE_DIR="saved_models/Regional_case2_mask"
MODEL_PATH="saved_models/Regional_case2_mask/best_model.pth"
RESULTS_DIR="./saved_models/Regional_case2_mask"

#case 3,调整了mask之后，用22年一整年的数据进行训练，且改正了buoy时间
CONFIG_FILE="./model_configs/Regional_model_mlpParam_c5_sdnEmb2_NNTend.gin"
SAVE_DIR="saved_models/Regional_case3_weight_correctBuoy"
MODEL_PATH="saved_models/Regional_case3_weight_correctBuoy/best_model.pth"
RESULTS_DIR="./saved_models/Regional_case3_weight_correctBuoy"

BATCH_SIZE=1
LEAD_TIME=24
NUM_WORKERS=0
CACHED_LOADER=true
DEVICE="cuda:0"
COMPILE=false
SAVE_SAMPLE_NC=true
RESCALE_FORCINGS=false
NORM_STATS_PATH="./data/data_validate_norm_stats.json"
INPUT_NORM_PATH=""

SAMPLE_INDICES="0:9" # e.g. '0:100:2' or '0,5,10'
VIZ_SAMPLES=""
SAVE_SPECTRA_SAMPLES=""
OUTPUT_PARAMS="swh,mwd,mwp,swh_alt,swh_buoy,mwd_buoy,mwp_buoy" #LWF: swh_alt←高度计; *_buoy←浮标位置积分量

# Parse CLI args
print_help() {
    echo "Neural Wave Test/Inference (inference_from_source.py) — run_test.sh"
    echo "Usage: $0 [options]"
    echo ""
    echo "Options:"
    echo "  --spectrum-dir PATH         Spectrum root dir (GRIB/NC)"
    echo "  --wave-nc PATH              ERA5 wave NetCDF"
    echo "  --wind-nc PATH              ERA5 wind NetCDF"
    echo "  --altimetry-nc PATH         Altimetry NetCDF (empty string to skip)"
    echo "  --bathymetry-nc PATH        Bathymetry NetCDF (requires --target-dx)"  #hsm
    echo "  --buoy-nc PATH              Buoy NetCDF for swh_buoy/mwd_buoy/mwp_buoy"  #LWF
    echo "  --start-date STRING         Start datetime"
    echo "  --end-date STRING           End datetime"
    echo "  --lon MIN MAX               Longitude floats"
    echo "  --lat MAX MIN               Latitude floats, max first"
    echo "  --target-dx FLOAT           Dense-grid spacing in degrees (default: 0.05; empty to disable)"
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
    echo "  --cached-loader             Use cached loader"
    echo "  --sample-indices STR        e.g. '0:100:2' or '0,5,10'"
    echo "  --viz-samples STR           Samples for detailed visualization"
    echo "  --save-spectra-samples STR  Samples to save full spectra"
    echo "  --output-params STR         e.g. 'swh,mwd,mwp,stokes,swh_alt,swh_buoy'"  #LWF
    echo "  -h, --help                  Show this help"
}

while [[ $# -gt 0 ]]; do
    case $1 in
        --spectrum-dir) SPECTRUM_DIR="$2"; shift 2 ;;
        --wave-nc) WAVE_NC="$2"; shift 2 ;;
        --wind-nc) WIND_NC="$2"; shift 2 ;;
        --altimetry-nc) ALTIMETRY_NC="$2"; shift 2 ;;
        --bathymetry-nc) BATHYMETRY_NC="$2"; shift 2 ;;  #hsm
        --buoy-nc) BUOY_NC="$2"; shift 2 ;;  #LWF
        --start-date) START_DATE="$2"; shift 2 ;;
        --end-date) END_DATE="$2"; shift 2 ;;
        --lon) LON0="$2"; LON1="$3"; shift 3 ;;
        --lat) LAT0="$2"; LAT1="$3"; shift 3 ;;
        --target-dx) TARGET_DX="$2"; shift 2 ;;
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
        --cached-loader) CACHED_LOADER=true; shift ;;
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

if [[ -n "$TARGET_DX" ]]; then
    CMD+=(--target-dx "$TARGET_DX")
fi
if [[ -n "$ALTIMETRY_NC" ]]; then
    CMD+=(--altimetry-nc "$ALTIMETRY_NC")
fi
if [[ -n "$BATHYMETRY_NC" ]]; then  #hsm
    CMD+=(--bathymetry-nc "$BATHYMETRY_NC")  #hsm
fi
if [[ -n "$BUOY_NC" ]]; then  #LWF
    CMD+=(--buoy-nc "$BUOY_NC")  #LWF
fi
if [[ "$COMPILE" == true ]]; then
    CMD+=(--compile)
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
if [[ "$CACHED_LOADER" == true ]]; then
    CMD+=(--cached-loader)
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
echo "Bathymetry NC: ${BATHYMETRY_NC:-<none>}"  #hsm
echo "Buoy NC: ${BUOY_NC:-<none>}"  #LWF
echo "Start / End: $START_DATE → $END_DATE"
echo "Lon / Lat: ($LON0, $LON1) / ($LAT0, $LAT1)"
echo "Target dx: ${TARGET_DX:-<none>}"
echo "Model Path: $MODEL_PATH"
echo "Config: $CONFIG_FILE"
echo "Results Dir: $RESULTS_DIR"
echo "Lead / Batch: $LEAD_TIME / $BATCH_SIZE"
echo "Workers / Device: $NUM_WORKERS / $DEVICE"
echo "Compile: $COMPILE"
echo "Save Sample NC: $SAVE_SAMPLE_NC"
echo "Rescale forcings: $RESCALE_FORCINGS"
echo "Norm stats: ${NORM_STATS_PATH:-<none>}"
echo "Cached loader: ${CACHED_LOADER:-<none>}"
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
