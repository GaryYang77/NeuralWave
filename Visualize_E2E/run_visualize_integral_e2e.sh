#!/bin/bash
# ==============================================================================
# run_visualize_integral_e2e.sh
# Batch runner for the end-to-end integral wave parameter visualization pipeline.
#
# This script calls three Python visualization scripts:
#   Code A: visualize_e2e_timeseries.py  — Station time-series + station map
#   Code B: visualize_e2e_snapshots.py   — Spatial field snapshots (6 times × 2 cols)
#   Code C: visualize_e2e_overall.py     — Scatter + spatial error metrics
#
# Usage:
#   bash run_visualize_integral_e2e.sh
# ==============================================================================

# ===================== USER CONFIGURATION =====================

# Path to integral_parameters/ folder (contains label/ and prediction/ subfolders)
results_path="../infer_results/model_unetParam_c5_e2e_global_periodic/integral_parameters"

# Time range (format: "YYYYMMDD HH:MM:SS")
start_time="20230101 00:00:00"
end_time="20230110 23:00:00"

# Output directory for all visualizations
save_path="../visualizations_e2e"

# Variables to visualize (comma-separated, no spaces around commas)
# Options: swh, mwd, mwp, stokes_u, stokes_v
# Default (all): "swh,mwd,mwp,stokes_u,stokes_v"
vis_params="swh,mwd,mwp"

# Input file format: auto | nc | npz
# auto: prefer npz when both exist for same timestamp
input_format="auto"

# Station list for time-series (Code A)
# Format: "lon1:lat1,lon2:lat2,..."
# Leave empty "" to use 19 default global stations
station_list=""

# ===================== END CONFIGURATION =====================

echo "============================================================"
echo " End-to-End Integral Parameter Visualization Pipeline"
echo "============================================================"
echo " results_path : ${results_path}"
echo " time range   : ${start_time} ~ ${end_time}"
echo " save_path    : ${save_path}"
echo " vis_params   : ${vis_params}"
echo " input_format : ${input_format}"
echo " station_list : ${station_list:-'(default 19 stations)'}"
echo "============================================================"

mkdir -p "${save_path}"

# --- Code A: Station Time-Series ---
echo ""
echo ">>> [1/3] Running Code A: Station Time-Series ..."
python visualize_e2e_timeseries.py \
    --results_path "${results_path}" \
    --start_time "${start_time}" \
    --end_time "${end_time}" \
    --save_path "${save_path}" \
    --vis_params "${vis_params}" \
    --station_list "${station_list}" \
    --input_format "${input_format}"

if [ $? -ne 0 ]; then
    echo "ERROR: Code A failed!"
    exit 1
fi
echo ">>> Code A done."

# --- Code B: Spatial Snapshots ---
echo ""
echo ">>> [2/3] Running Code B: Spatial Snapshots ..."
python visualize_e2e_snapshots.py \
    --results_path "${results_path}" \
    --start_time "${start_time}" \
    --end_time "${end_time}" \
    --save_path "${save_path}" \
    --vis_params "${vis_params}" \
    --input_format "${input_format}"

if [ $? -ne 0 ]; then
    echo "ERROR: Code B failed!"
    exit 1
fi
echo ">>> Code B done."

# --- Code C: Overall Comparison ---
echo ""
echo ">>> [3/3] Running Code C: Overall Comparison ..."
python visualize_e2e_overall.py \
    --results_path "${results_path}" \
    --start_time "${start_time}" \
    --end_time "${end_time}" \
    --save_path "${save_path}" \
    --vis_params "${vis_params}" \
    --input_format "${input_format}"

if [ $? -ne 0 ]; then
    echo "ERROR: Code C failed!"
    exit 1
fi
echo ">>> Code C done."

echo ""
echo "============================================================"
echo " All done! Results saved to: ${save_path}"
echo "   timeseries/  — Station time-series & station map"
echo "   snapshots/   — Spatial field snapshots"
echo "   overall/     — Scatter + spatial error metrics"
echo "============================================================"
