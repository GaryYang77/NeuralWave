# -*- coding: utf-8 -*-
"""
visualize_e2e_timeseries.py  (Code A)
Time-series comparison of label vs prediction at selected stations,
plus a station location map.

Usage:
  python visualize_e2e_timeseries.py \
      --results_path ./infer_results/model_xxx/integral_parameters \
      --start_time "20230101 00:00:00" --end_time "20230110 12:00:00" \
      --save_path ./visualizations_e2e \
      --vis_params swh,mwd,mwp \
      --station_list "180:45,210:45,180:30"
"""

import os
import sys
import argparse
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import matplotlib.patheffects as pe
from datetime import datetime
from tqdm import tqdm

try:
    import cartopy.crs as ccrs
    import cartopy.feature as cfeature
    from cartopy.mpl.gridliner import LONGITUDE_FORMATTER, LATITUDE_FORMATTER
    HAS_CARTOPY = True
except ImportError:
    HAS_CARTOPY = False

from utils_e2e_data import (
    get_file_list, find_nearest_index,
    set_publish_style, get_var_config,
    load_iwp_file, close_iwp_file, get_iwp_array
)

# =============================================================================
# Default Station List (19 stations)
# =============================================================================
DEFAULT_STATIONS = [
    (180, 45), (210, 45), (330, 45), (150, 30), (180, 30), (270, 25),
    (115, 15), (180, 15), (210, 15), (330, 15), (60, 0), (240, 5),
    (180, -15), (265, -15), (90, -30), (240, -30), (75, -45),
    (165, -45), (240, -45),
]


# =============================================================================
# Argument Parsing
# =============================================================================
def parse_args():
    parser = argparse.ArgumentParser(description="Code A: Station time-series comparison")
    parser.add_argument('--results_path', type=str, default="../infer_results/model_unetParam_c5_e2e_global_periodic/integral_parameters",
                        help='Path to integral_parameters/ folder')
    parser.add_argument('--start_time', type=str, default="20230101 00:00:00",
                        help='Start time, e.g. "20230101 00:00:00"')
    parser.add_argument('--end_time', type=str, default="20230131 23:00:00",
                        help='End time, e.g. "20230110 12:00:00"')
    parser.add_argument('--save_path', type=str, default="../visualizations_e2e",
                        help='Root save directory')
    parser.add_argument('--vis_params', type=str, default='swh,mwd,mwp,stokes_u,stokes_v',
                        help='Comma-separated variable names')
    parser.add_argument('--station_list', type=str, default='',
                        help='Comma-separated lon:lat pairs, e.g. "180:45,210:45"')
    parser.add_argument('--input_format', type=str, default='auto', choices=['auto', 'nc', 'npz'],
                        help='Input format: auto|nc|npz')
    return parser.parse_args()


def parse_station_list(station_str: str):
    """Parse station string like '180:45,210:45' into list of (lon, lat) tuples."""
    if not station_str.strip():
        return DEFAULT_STATIONS
    stations = []
    for pair in station_str.split(','):
        pair = pair.strip()
        if ':' in pair:
            lon_str, lat_str = pair.split(':')
            stations.append((float(lon_str), float(lat_str)))
    return stations if stations else DEFAULT_STATIONS


# =============================================================================
# Extract Station Time Series
# =============================================================================
def extract_station_timeseries(file_list, station_coords, vis_params):
    """
    Read NC files one-by-one and extract time series for each station.
    
    Args:
        file_list: list of (datetime, filepath)
        station_coords: list of (lon, lat) tuples
        vis_params: list of variable names
    
    Returns:
        times: list of datetime
        data: dict[var_name] -> np.ndarray of shape (n_times, n_stations)
        station_info: list of dict with 'lon', 'lat', 'lon_idx', 'lat_idx', 'is_ocean'
    """
    if len(file_list) == 0:
        return [], {}, []
    
    # Determine grid indices from first file
    ds0, _ = load_iwp_file(file_list[0][1])
    lon_arr = get_iwp_array(ds0, 'lon')
    lat_arr = get_iwp_array(ds0, 'lat')
    mask_arr = get_iwp_array(ds0, 'mask')  # (lon, lat)
    
    station_info = []
    for (lon_t, lat_t) in station_coords:
        # =======================================================
        # [FIX] Normalize target longitude to [0, 360) range
        # This handles cases like -150 -> 210 automatically
        # =======================================================
        lon_t_norm = lon_t % 360.0
        
        lon_idx = find_nearest_index(lon_arr, lon_t_norm)
        lat_idx = find_nearest_index(lat_arr, lat_t)
        
        # Check boundary/mask
        is_ocean = bool(mask_arr[lon_idx, lat_idx] == 1)
        
        station_info.append({
            'lon': float(lon_arr[lon_idx]), 
            'lat': float(lat_arr[lat_idx]),
            'lon_target': lon_t,          # Keep original for display
            'lat_target': lat_t,
            'lon_idx': lon_idx, 
            'lat_idx': lat_idx,
            'is_ocean': is_ocean,
        })
    close_iwp_file(ds0)
    
    n_times = len(file_list)
    n_stations = len(station_coords)
    
    # Initialize data arrays
    data = {}
    for var in vis_params:
        data[var] = np.full((n_times, n_stations), np.nan)
    
    times = []
    for t_idx, (t, fpath) in enumerate(tqdm(file_list, desc="Reading station data")):
        times.append(t)
        ds, _ = load_iwp_file(fpath)
        for s_idx, sinfo in enumerate(station_info):
            li, la = sinfo['lon_idx'], sinfo['lat_idx']
            if not sinfo['is_ocean']:
                continue  # leave as NaN
            for var in vis_params:
                try:
                    vals = get_iwp_array(ds, var)
                except Exception:
                    continue
                data[var][t_idx, s_idx] = float(vals[li, la])
        close_iwp_file(ds)
    
    return times, data, station_info


# =============================================================================
# Smart X-axis Ticks
# =============================================================================
def compute_xticks(times, n_inner=6):
    """
    Compute tick indices ensuring first and last are included,
    with n_inner equally spaced ticks in between (total = n_inner + 2).
    """
    N = len(times)
    if N <= 2:
        return list(range(N))
    total = n_inner + 2
    if total >= N:
        return list(range(N))
    indices = np.round(np.linspace(0, N - 1, total)).astype(int)
    return list(indices)


# =============================================================================
# Plot Time Series for One Station
# =============================================================================
def plot_station_timeseries(times, label_data, pred_data, station_info, station_idx,
                            vis_params, save_dir):
    """
    Plot a len(vis_params)-row x 1-col figure for one station.
    """
    set_publish_style()
    
    sinfo = station_info[station_idx]
    n_vars = len(vis_params)
    fig, axes = plt.subplots(n_vars, 1, figsize=(12, 3.0 * n_vars), dpi=300)
    if n_vars == 1:
        axes = [axes]
    
    # Compute tick positions
    tick_indices = compute_xticks(times, n_inner=6)
    tick_labels = [pd.to_datetime(times[i]).strftime('%m-%d %Hh') for i in tick_indices]
    
    label_handle = None
    pred_handle = None
    
    for row, var in enumerate(vis_params):
        ax = axes[row]
        vcfg = get_var_config(var)
        
        label_series = label_data[var][:, station_idx]
        pred_series = pred_data[var][:, station_idx]
        
        x = np.arange(len(times))
        
        l1, = ax.plot(x, label_series, '-', color='#7c3a00', linewidth=3.0,
                      alpha=1.0, label='Ground Truth')
        l2, = ax.plot(x, pred_series, '-', color='#1f77b4', linewidth=3.0,
                      alpha=1.0, label='Prediction')
        
        if row == 0:
            label_handle, pred_handle = l1, l2
        
        ax.set_ylabel(f"{vcfg['label']} ({vcfg['unit']})", fontsize=16)
        
        # -------------------------------------------------------------------------
        # [NEW] 强制设置 Y 轴标签的位置，实现“左对齐”
        # 坐标系是 Axes Coordinate: (0,0)是轴左下角, (1,1)是轴右上角
        # x=-0.08 表示在轴左侧 8% 的位置，y=0.5 表示垂直居中
        # 你可以根据实际标签长度微调 -0.08 这个数值（例如 -0.10 或 -0.12）
        # -------------------------------------------------------------------------
        ax.yaxis.set_label_coords(-0.062, 0.5)

        ax.grid(True, linestyle=':', color='gray', alpha=0.6)
        ax.spines['top'].set_visible(False)
        ax.spines['right'].set_visible(False)
        ax.spines['left'].set_linewidth(1.2)
        ax.spines['bottom'].set_linewidth(1.2)
        
        ax.set_xticks([x[i] for i in tick_indices])
        if row == n_vars - 1:
            ax.set_xticklabels(tick_labels, rotation=25, ha='right', fontsize=16)
        else:
            ax.set_xticklabels([])
        ax.tick_params(axis='y', labelsize=14)
    
    # Station title
    lon_str = f"{sinfo['lon']:.1f}°E" if sinfo['lon'] <= 180 else f"{360 - sinfo['lon']:.1f}°W"
    lat_str = f"{abs(sinfo['lat']):.1f}°{'N' if sinfo['lat'] >= 0 else 'S'}"
    land_tag = " [LAND]" if not sinfo['is_ocean'] else ""
    fig.suptitle(f"Station {station_idx + 1}: ({lon_str}, {lat_str}){land_tag}",
                 fontsize=16, fontweight='bold', y=0.98)
    
    # Shared legend at bottom
    if label_handle is not None:
        fig.legend([label_handle, pred_handle], ['Ground Truth', 'Prediction'],
                   loc='lower center', ncol=2, frameon=False, fontsize=16,
                   bbox_to_anchor=(0.5, 0.005))
    
    # -------------------------------------------------------------------------
    # [NEW] 调整 left 参数
    # 原来是 0.08，稍微增加到 0.12 以便容纳刚才强制向左对齐的标签，避免被切掉
    # -------------------------------------------------------------------------
    plt.subplots_adjust(top=0.93, bottom=0.10, left=0.12, right=0.96, hspace=0.15)
    
    os.makedirs(save_dir, exist_ok=True)
    fname = f"timeseries_station_{station_idx + 1:02d}.png"
    save_path = os.path.join(save_dir, fname)
    plt.savefig(save_path, dpi=300, bbox_inches='tight')
    plt.close(fig)
    print(f"  Saved: {save_path}")


# =============================================================================
# Plot Station Location Map
# =============================================================================
def plot_station_map(station_info, save_dir):
    """
    Plot station locations on a global map with labeled gridlines.
    """
    set_publish_style()
    
    if not HAS_CARTOPY:
        print("  WARNING: cartopy not available, skipping station map.")
        return
    
    # Use normalized coordinates for plotting
    xs = [s['lon'] for s in station_info]
    ys = [s['lat'] for s in station_info]
    labels = [str(i+1) for i in range(len(station_info))]
    
    # [FIX] Use PlateCarree for clearer lat/lon visualization
    proj = ccrs.PlateCarree(central_longitude=180)
    
    fig = plt.figure(figsize=(12, 7), dpi=300)
    ax = fig.add_subplot(111, projection=proj)
    ax.set_global()
    
    # Features
    land = cfeature.NaturalEarthFeature('physical', 'land', '50m',
                                        edgecolor='#7a7a7a', facecolor='#f2efe9', linewidth=0.5)
    ocean = cfeature.NaturalEarthFeature('physical', 'ocean', '50m',
                                         edgecolor='none', facecolor='#e6f2ff')
    ax.add_feature(ocean, zorder=0)
    ax.add_feature(land, zorder=1)
    ax.coastlines(resolution='50m', linewidth=0.6, color='#444444', zorder=2)
    
    # [FIX] Add Gridlines with Labels
    # draw_labels=True enables the text labels
    gl = ax.gridlines(crs=ccrs.PlateCarree(), draw_labels=True,
                      linewidth=0.5, color='gray', alpha=0.5, linestyle='--')
    
    gl.top_labels = False   # Turn off top labels if desired
    gl.right_labels = False # Turn off right labels if desired
    gl.xformatter = LONGITUDE_FORMATTER
    gl.yformatter = LATITUDE_FORMATTER
    gl.xlabel_style = {'size': 10, 'color': 'black'}
    gl.ylabel_style = {'size': 10, 'color': 'black'}
    
    # Scatter plot
    # Note: transform=ccrs.PlateCarree() expects 0-360 or -180-180, 
    # but points must match the central_longitude logic or be wrapped.
    ax.scatter(xs, ys, s=80, marker='o', facecolor='#ffcc33', edgecolor='black',
               linewidth=1.0, zorder=5, transform=ccrs.PlateCarree())
    
    for x, y, lab in zip(xs, ys, labels):
        # Shift text slightly
        ax.text(x, y, lab, fontsize=9, fontweight='bold',
                ha='center', va='center', color='black', zorder=6,
                transform=ccrs.PlateCarree(),
                path_effects=[pe.withStroke(linewidth=2, foreground="white")])
    
    ax.set_title("Station Locations & Coordinates", fontsize=15, fontweight='bold', pad=15)
    
    os.makedirs(save_dir, exist_ok=True)
    save_path = os.path.join(save_dir, "station_map.png")
    plt.savefig(save_path, dpi=300, bbox_inches='tight')
    plt.close(fig)
    print(f"  Saved: {save_path}")

# =============================================================================
# Main
# =============================================================================
def main():
    args = parse_args()
    
    start_dt = datetime.strptime(args.start_time, "%Y%m%d %H:%M:%S")
    end_dt = datetime.strptime(args.end_time, "%Y%m%d %H:%M:%S")
    vis_params = [v.strip() for v in args.vis_params.split(',') if v.strip()]
    station_list = parse_station_list(args.station_list)
    save_dir = os.path.join(args.save_path, "timeseries")
    
    print("=" * 70)
    print("Code A: Station Time-Series Visualization")
    print(f"  results_path : {args.results_path}")
    print(f"  time range   : {start_dt} ~ {end_dt}")
    print(f"  vis_params   : {vis_params}")
    print(f"  input_format : {args.input_format}")
    print(f"  n_stations   : {len(station_list)}")
    print(f"  save_dir     : {save_dir}")
    print("=" * 70)
    
    # 1. Get file lists
    label_files = get_file_list(args.results_path, 'label', start_dt, end_dt, args.input_format)
    pred_files = get_file_list(args.results_path, 'prediction', start_dt, end_dt, args.input_format)
    print(f"  Label files: {len(label_files)}, Prediction files: {len(pred_files)}")
    
    if len(label_files) == 0 or len(pred_files) == 0:
        print("  ERROR: No files found in the given time range. Exiting.")
        return
    
    # 2. Extract time series for label and prediction
    print("\n--- Extracting Label time series ---")
    times_l, data_label, station_info = extract_station_timeseries(
        label_files, station_list, vis_params)
    
    print("\n--- Extracting Prediction time series ---")
    times_p, data_pred, _ = extract_station_timeseries(
        pred_files, station_list, vis_params)
    
    # Verify time alignment
    if len(times_l) != len(times_p):
        print(f"  WARNING: Label ({len(times_l)}) and Pred ({len(times_p)}) have different time counts.")
        # Use common times
        set_l = set(times_l)
        set_p = set(times_p)
        common = sorted(set_l & set_p)
        print(f"  Using {len(common)} common time steps.")
        idx_l = [times_l.index(t) for t in common]
        idx_p = [times_p.index(t) for t in common]
        times = common
        for var in vis_params:
            data_label[var] = data_label[var][idx_l, :]
            data_pred[var] = data_pred[var][idx_p, :]
    else:
        times = times_l
    
    # 3. Plot time series for each station
    print("\n--- Plotting time series ---")
    for s_idx in range(len(station_list)):
        plot_station_timeseries(times, data_label, data_pred, station_info, s_idx,
                                vis_params, save_dir)
    
    # 4. Plot station map
    print("\n--- Plotting station map ---")
    plot_station_map(station_info, save_dir)
    
    print(f"\nCode A complete. Results saved to: {save_dir}")


if __name__ == '__main__':
    main()
