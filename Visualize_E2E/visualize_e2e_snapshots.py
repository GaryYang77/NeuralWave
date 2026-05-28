# -*- coding: utf-8 -*-
"""
visualize_e2e_snapshots.py  (Code B)
Spatial field snapshots: 6 time steps × 2 columns (Label / Prediction)
with a shared colorbar on the right. One figure per vis_param.

Usage:
  python visualize_e2e_snapshots.py \
      --results_path ./infer_results/model_xxx/integral_parameters \
      --start_time "20230101 00:00:00" --end_time "20230110 12:00:00" \
      --save_path ./visualizations_e2e \
      --vis_params swh,mwd,mwp
"""

import os
import sys
import argparse
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import matplotlib.path as mpath
import cartopy.crs as ccrs
import cartopy.feature as cfeature
from datetime import datetime
from tqdm import tqdm
from cartopy.mpl.ticker import LongitudeFormatter, LatitudeFormatter

from utils_e2e_data import (
    get_file_list, set_publish_style, get_var_config,
    load_iwp_file, close_iwp_file, get_iwp_array
)

N_SNAPSHOTS = 6  # number of time steps to visualize


# =============================================================================
# Argument Parsing
# =============================================================================
def parse_args():
    parser = argparse.ArgumentParser(description="Code B: Spatial field snapshots")
    parser.add_argument('--results_path', type=str, default="../infer_results/model_unetParam_c5_e2e_global_periodic/integral_parameters",)
    parser.add_argument('--start_time', type=str, default="20230101 00:00:00")
    parser.add_argument('--end_time', type=str, default="20230131 23:00:00")
    parser.add_argument('--save_path', type=str, default="../visualizations_e2e")
    parser.add_argument('--vis_params', type=str, default='swh,mwd,mwp,stokes_u,stokes_v')  # swh,mwd,mwp,stokes_u,stokes_v
    parser.add_argument('--input_format', type=str, default='auto', choices=['auto', 'nc', 'npz'])
    return parser.parse_args()


# =============================================================================
# Robinson Projection Boundary Helper
# =============================================================================
def set_robinson_boundary(ax, lon_range, lat_range):
    """Set a clipped Robinson projection boundary."""
    n_steps = 200
    lons_b = np.linspace(lon_range[0], lon_range[1], n_steps)
    lats_b = np.full(n_steps, lat_range[0])
    lats_r = np.linspace(lat_range[0], lat_range[1], n_steps)
    lons_r = np.full(n_steps, lon_range[1])
    lons_t = np.linspace(lon_range[1], lon_range[0], n_steps)
    lats_t = np.full(n_steps, lat_range[1])
    lats_l = np.linspace(lat_range[1], lat_range[0], n_steps)
    lons_l = np.full(n_steps, lon_range[0])
    
    bnd_lons = np.concatenate([lons_b, lons_r, lons_t, lons_l])
    bnd_lats = np.concatenate([lats_b, lats_r, lats_t, lats_l])
    vertices = np.column_stack([bnd_lons, bnd_lats])
    boundary_path = mpath.Path(vertices)
    
    ax.set_boundary(boundary_path, transform=ccrs.PlateCarree())
    ax.set_extent([lon_range[0], lon_range[1], lat_range[0], lat_range[1]],
                  crs=ccrs.PlateCarree())


# =============================================================================
# Determine vmin/vmax for a variable across selected time steps
# =============================================================================
def compute_vrange(label_files_sel, pred_files_sel, var_name, vcfg):
    """
    Determine colorbar range.
    For fixed-range vars (mwd), use config values.
    For symmetric vars (stokes), compute symmetric range.
    Otherwise, compute from data min/max.
    """
    if vcfg['vmin'] is not None and vcfg['vmax'] is not None:
        return vcfg['vmin'], vcfg['vmax']
    
    all_min, all_max = np.inf, -np.inf
    for _, fpath in label_files_sel + pred_files_sel:
        ds, _ = load_iwp_file(fpath)
        vals = get_iwp_array(ds, var_name)
        mask = get_iwp_array(ds, 'mask')
        vals_ocean = vals[mask == 1]
        if len(vals_ocean) > 0:
            all_min = min(all_min, np.nanmin(vals_ocean))
            all_max = max(all_max, np.nanmax(vals_ocean))
        close_iwp_file(ds)
    
    if vcfg.get('symmetric', False):
        vabs = max(abs(all_min), abs(all_max))
        return -vabs, vabs
    return all_min, all_max


# =============================================================================
# Plot Snapshots for One Variable
# =============================================================================
def plot_snapshots(label_files_sel, pred_files_sel, var_name, save_dir):
    """
    Plot 6-row x 2-col (Label | Prediction) snapshots for one variable.
    """
    set_publish_style()
    vcfg = get_var_config(var_name)
    n_rows = len(label_files_sel)
    
    # Determine colorbar range
    vmin, vmax = compute_vrange(label_files_sel, pred_files_sel, var_name, vcfg)
    if var_name == 'swh':
        vmax = min(vmax, 10.0)  # Set a reasonable upper limit for SWH
    if var_name == 'mwp':
        vmax = min(vmax, 15.0)  # Set a reasonable upper limit for MWP
    cmap = plt.get_cmap(vcfg['cmap'], vcfg['n_levels'])
    
    # Projection
    proj = ccrs.Robinson(central_longitude=180)
    
    fig, axes = plt.subplots(n_rows, 2, figsize=(11, 1.5 * n_rows), dpi=300,
                             subplot_kw={'projection': proj})
    if n_rows == 1:
        axes = axes.reshape(1, 2)
    
    plt.subplots_adjust(wspace=0.005, hspace=0.08, left=0.12, right=0.88, top=0.95, bottom=0.03)
    
    # Read grid coordinates from first file
    ds0, _ = load_iwp_file(label_files_sel[0][1])
    lon_arr = get_iwp_array(ds0, 'lon')
    lat_arr = get_iwp_array(ds0, 'lat')
    lon_range = [lon_arr.min(), lon_arr.max()]
    lat_range = [lat_arr.min(), lat_arr.max()]
    close_iwp_file(ds0)
    
    img_handle = None
    
    for row_idx in range(n_rows):
        # Load label
        t_label, fpath_label = label_files_sel[row_idx]
        ds_l, _ = load_iwp_file(fpath_label)
        label_2d = get_iwp_array(ds_l, var_name).T  # (lon, lat) -> (lat, lon) for pcolormesh
        mask_2d = get_iwp_array(ds_l, 'mask').T
        close_iwp_file(ds_l)
        
        # Load prediction
        t_pred, fpath_pred = pred_files_sel[row_idx]
        ds_p, _ = load_iwp_file(fpath_pred)
        pred_2d = get_iwp_array(ds_p, var_name).T  # (lon, lat) -> (lat, lon)
        close_iwp_file(ds_p)
        
        # Apply mask: set land to NaN
        label_2d = np.where(mask_2d == 1, label_2d, np.nan)
        pred_2d = np.where(mask_2d == 1, pred_2d, np.nan)
        
        time_str = pd.to_datetime(t_label).strftime('%Y-%m-%d %H:%M')
        
        for col_idx, (data_2d, col_title) in enumerate(
                [(label_2d, 'Ground Truth'), (pred_2d, 'Prediction')]):
            ax = axes[row_idx, col_idx]
            
            set_robinson_boundary(ax, lon_range, lat_range)
            
            ax.add_feature(cfeature.LAND, facecolor='#7A7A73', edgecolor='none', zorder=1)
            ax.add_feature(cfeature.COASTLINE, linewidth=0.3, color='#404040', zorder=2)
            
            mesh = ax.pcolormesh(lon_arr, lat_arr, data_2d, 
                                 transform=ccrs.PlateCarree(),
                                 cmap=cmap, vmin=vmin, vmax=vmax, zorder=1)
            if img_handle is None:
                img_handle = mesh
            
            # Row label (time) on left column
            if col_idx == 0:
                ax.text(-0.1, 0.5, time_str, transform=ax.transAxes, fontweight='bold',
                        fontsize=11, va='center', ha='right', rotation=90)
            
            # Column title on first row
            if row_idx == 0:
                ax.set_title(col_title, fontsize=13, fontweight='bold', pad=8)

            # --- Gridlines and Ticks Labels (参考 Figure_1_SpatialMetric_v2.py) ---
            grid_color = 'gray'
            grid_alpha = 0.5
            grid_style = ':'
            grid_lw = 0.8

            # Define tick positions based on lon_range and lat_range
            lon_ticks = [45, 90, 135, 180, 225, 270, 315]
            lon_tick_labels = [f"{lon}°E" if lon <= 180 else f"{360 - lon}°W" for lon in lon_ticks]
            lat_ticks = [-40, -20, 0, 20, 40]

            # Manual gridlines (longitude lines)
            lat_grid_points = np.linspace(lat_range[0], lat_range[1], 100)
            for lon_val in lon_ticks:
                lon_grid_points = np.full_like(lat_grid_points, lon_val)
                ax.plot(lon_grid_points, lat_grid_points,
                        transform=ccrs.PlateCarree(),
                        color=grid_color, alpha=grid_alpha, linestyle=grid_style, linewidth=grid_lw,
                        zorder=3)

            # Manual gridlines (latitude lines)
            lon_grid_points = np.linspace(lon_range[0], lon_range[1], 100)
            for lat_val in lat_ticks:
                lat_grid_points = np.full_like(lon_grid_points, lat_val)
                ax.plot(lon_grid_points, lat_grid_points,
                        transform=ccrs.PlateCarree(),
                        color=grid_color, alpha=grid_alpha, linestyle=grid_style, linewidth=grid_lw,
                        zorder=3)

            # Gridlines labels setup
            gl = ax.gridlines(draw_labels=True, linewidth=0, color='none')
            gl.xlines = False
            gl.ylines = False
            gl.top_labels = False
            gl.right_labels = False
            gl.bottom_labels = False
            gl.left_labels = False

            # Show left labels only in first column
            if col_idx == 0:
                gl.left_labels = True

            gl.ylabel_style = {'size': 9, 'color': 'black'}

            # Manual bottom longitude labels (only in bottom row)
            if row_idx == n_rows - 1:
                for lon_val, lon_label in zip(lon_ticks, lon_tick_labels):
                    label_lat = lat_range[0] - 2
                    ax.text(lon_val, label_lat, lon_label,
                            transform=ccrs.PlateCarree(),
                            ha='center', va='top', fontsize=9, color='black', clip_on=False)
    
    # Shared colorbar on the right
    unit_str = f" ({vcfg['unit']})" if vcfg['unit'] else ""
    cbar_ax = fig.add_axes([0.90, 0.10, 0.015, 0.80])
    cb = plt.colorbar(img_handle, cax=cbar_ax, orientation='vertical')
    cb.set_label(f"{vcfg['label']}{unit_str}", fontsize=12)
    cb.ax.tick_params(labelsize=10)
    
    fig.suptitle(f"{vcfg['label']} Spatial Comparison", fontsize=15, fontweight='bold', y=0.98)
    
    os.makedirs(save_dir, exist_ok=True)
    fname = f"snapshots_{var_name}.png"
    save_path = os.path.join(save_dir, fname)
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
    save_dir = os.path.join(args.save_path, "snapshots")
    
    print("=" * 70)
    print("Code B: Spatial Field Snapshots")
    print(f"  results_path : {args.results_path}")
    print(f"  time range   : {start_dt} ~ {end_dt}")
    print(f"  vis_params   : {vis_params}")
    print(f"  input_format : {args.input_format}")
    print(f"  save_dir     : {save_dir}")
    print("=" * 70)
    
    # 1. Get file lists
    label_files = get_file_list(args.results_path, 'label', start_dt, end_dt, args.input_format)
    pred_files = get_file_list(args.results_path, 'prediction', start_dt, end_dt, args.input_format)
    print(f"  Label files: {len(label_files)}, Prediction files: {len(pred_files)}")
    
    if len(label_files) == 0 or len(pred_files) == 0:
        print("  ERROR: No files found. Exiting.")
        return
    
    # 2. Match label and prediction by time
    pred_dict = {t: f for t, f in pred_files}
    matched = [(t, lf, pred_dict[t]) for t, lf in label_files if t in pred_dict]
    print(f"  Matched time steps: {len(matched)}")
    
    if len(matched) == 0:
        print("  ERROR: No matching time steps. Exiting.")
        return
    
    # 3. Select N_SNAPSHOTS equally spaced time steps
    n_total = len(matched)
    n_sel = min(N_SNAPSHOTS, n_total)
    sel_indices = np.round(np.linspace(0, n_total - 1, n_sel)).astype(int)
    
    label_sel = [(matched[i][0], matched[i][1]) for i in sel_indices]
    pred_sel = [(matched[i][0], matched[i][2]) for i in sel_indices]
    
    selected_times = [matched[i][0] for i in sel_indices]
    print(f"  Selected {n_sel} snapshots: {[t.strftime('%Y-%m-%d %H:%M') for t in selected_times]}")
    
    # 4. Plot for each variable
    for var in vis_params:
        print(f"\n--- Plotting snapshots for {var} ---")
        plot_snapshots(label_sel, pred_sel, var, save_dir)
    
    print(f"\nCode B complete. Results saved to: {save_dir}")


if __name__ == '__main__':
    main()
