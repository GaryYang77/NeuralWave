# -*- coding: utf-8 -*-
"""
visualize_e2e_overall.py  (Code C - Fixed Alignment)
Comprehensive evaluation: scatter plots (top) + spatial error maps (bottom).
Fixed: Scatter plots are now perfectly aligned with spatial maps.

Usage:
  python visualize_e2e_overall.py \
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
import matplotlib.ticker as mticker
import cartopy.crs as ccrs
import cartopy.feature as cfeature
from matplotlib.colors import LogNorm
from matplotlib.gridspec import GridSpec
from datetime import datetime
from tqdm import tqdm

from utils_e2e_data import (
    get_file_list, compute_metrics, compute_spatial_metrics_incremental,
    set_publish_style, get_var_config, get_metric_config,
    load_iwp_file, close_iwp_file, get_iwp_array
)

# Maximum number of scatter points to accumulate (subsample if exceeded)
MAX_SCATTER_POINTS = 5_000_000
# MAX_SCATTER_POINTS = None  # Set to None to disable subsampling (use all points)


# =============================================================================
# Argument Parsing
# =============================================================================
def parse_args():
    parser = argparse.ArgumentParser(description="Code C: Overall scatter + spatial metrics")
    parser.add_argument('--results_path', type=str, default="../infer_results/model_unetParam_c5_e2e_global_periodic/integral_parameters",)
    parser.add_argument('--start_time', type=str, default="20230101 00:00:00")
    parser.add_argument('--end_time', type=str, default="20230131 23:00:00")
    parser.add_argument('--save_path', type=str, default="../visualizations_e2e")
    parser.add_argument('--vis_params', type=str, default='swh,mwd,mwp,stokes_u,stokes_v')
    parser.add_argument('--input_format', type=str, default='auto', choices=['auto', 'nc', 'npz'])
    return parser.parse_args()


# =============================================================================
# Robinson Projection Boundary
# =============================================================================
def set_robinson_boundary(ax, lon_range, lat_range):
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
# Collect Scatter Data
# =============================================================================
def collect_scatter_data(label_files, pred_files, vis_params):
    pred_dict = {t: f for t, f in pred_files}
    scatter = {var: {'label': [], 'pred': []} for var in vis_params}
    total_points = 0
    
    for t, label_path in tqdm(label_files, desc="Collecting scatter data"):
        if t not in pred_dict:
            continue
        pred_path = pred_dict[t]
        
        ds_l, _ = load_iwp_file(label_path)
        ds_p, _ = load_iwp_file(pred_path)
        mask = get_iwp_array(ds_l, 'mask').flatten() == 1  # ocean
        
        for var in vis_params:
            try:
                lv = get_iwp_array(ds_l, var).flatten()[mask]
                pv = get_iwp_array(ds_p, var).flatten()[mask]
            except Exception:
                continue
            valid = ~np.isnan(lv) & ~np.isnan(pv)
            scatter[var]['label'].append(lv[valid].astype(np.float32))
            scatter[var]['pred'].append(pv[valid].astype(np.float32))
        
        total_points += mask.sum()
        close_iwp_file(ds_l)
        close_iwp_file(ds_p)
    
    for var in vis_params:
        if scatter[var]['label']:
            scatter[var]['label'] = np.concatenate(scatter[var]['label'])
            scatter[var]['pred'] = np.concatenate(scatter[var]['pred'])
            n = len(scatter[var]['label'])
            if MAX_SCATTER_POINTS is not None and n > MAX_SCATTER_POINTS:
                idx = np.random.choice(n, MAX_SCATTER_POINTS, replace=False)
                scatter[var]['label'] = scatter[var]['label'][idx]
                scatter[var]['pred'] = scatter[var]['pred'][idx]
                print(f"  {var}: subsampled {n} -> {MAX_SCATTER_POINTS}")
        else:
            scatter[var]['label'] = np.array([])
            scatter[var]['pred'] = np.array([])
    
    return scatter


# =============================================================================
# Plot the Combined Figure (Fixed Alignment)
# =============================================================================
def plot_overall(scatter_data, spatial_metrics, lon_arr, lat_arr,
                 vis_params, save_dir):
    """
    Create the combined figure: scatter (top) + spatial metric maps (bottom).
    """
    set_publish_style()
    
    n_vars = len(vis_params)
    metric_cfgs_by_var = {var: get_metric_config(var) for var in vis_params}
    metric_cfgs_ref = metric_cfgs_by_var[vis_params[0]]  # keep row layout reference
    for var in vis_params[1:]:
        if len(metric_cfgs_by_var[var]) != len(metric_cfgs_ref):
            raise ValueError(
                f"Metric config length mismatch: {var} has {len(metric_cfgs_by_var[var])}, "
                f"expected {len(metric_cfgs_ref)}"
            )
    n_metrics = len(metric_cfgs_ref)
    
    # --- Figure Layout ---
    # Adjusted height ratios and spacing
    fig = plt.figure(figsize=(5.5 * n_vars + 5, 20.0 + 2.2 * n_metrics), dpi=100)
    
    gs = GridSpec(
        1 + n_metrics,
        n_vars + 1,  # 最右一列给空间图色标
        figure=fig,
        width_ratios=[1.0] * n_vars + [0.06],
        height_ratios=[1.5] + [1.0] * n_metrics,
        hspace=0.15,
        wspace=0.15,
    )
    
    proj = ccrs.Robinson(central_longitude=180)
    lon_range = [lon_arr.min(), lon_arr.max()]
    lat_range = [lat_arr.min(), lat_arr.max()]
    
    # ---- ROW 0: Scatter Plots ----
    for col, var in enumerate(vis_params):
        ax = fig.add_subplot(gs[0, col])
        vcfg = get_var_config(var)
        is_angle = (var == 'mwd')
        
        label_vals = scatter_data[var]['label']
        pred_vals = scatter_data[var]['pred']
        
        if len(label_vals) == 0:
            ax.text(0.5, 0.5, "No Data", transform=ax.transAxes, ha='center')
            continue
        
        # Compute statistics
        stats = compute_metrics(pred_vals, label_vals, is_angle=is_angle)
        
        # Range
        if is_angle:
            vmin_s, vmax_s = 0, 360
        elif vcfg.get('symmetric', False):
            vabs = max(abs(np.nanmin(label_vals)), abs(np.nanmax(label_vals)),
                       abs(np.nanmin(pred_vals)), abs(np.nanmax(pred_vals)))
            vmin_s, vmax_s = -vabs, vabs
        else:
            vmin_s = min(np.nanmin(label_vals), np.nanmin(pred_vals))
            vmax_s = max(np.nanmax(label_vals), np.nanmax(pred_vals))
            margin = (vmax_s - vmin_s) * 0.02
            vmin_s -= margin
            vmax_s += margin
        
        # Hexbin
        hb = ax.hexbin(label_vals, pred_vals, gridsize=300, cmap='viridis',
                        mincnt=1, norm=LogNorm(), linewidths=0)
        
        # 1:1 line
        ax.plot([vmin_s, vmax_s], [vmin_s, vmax_s], 'k--', linewidth=1.2, alpha=0.7)
        
        # [FIX] Use adjustable='box' to keep aspect ratio square, but do NOT 
        # let standard colorbar resize the axis.
        ax.set_aspect('equal', adjustable='box')
        ax.set_xlim(vmin_s, vmax_s)
        ax.set_ylim(vmin_s, vmax_s)
        
        # Labels
        unit = f" ({vcfg['unit']})" if vcfg['unit'] else ""
        ax.set_xlabel(f"Ground Truth{unit}", fontsize=12)
        ax.set_ylabel(f"Prediction{unit}", fontsize=12)
        ax.set_title(f"({chr(97 + col)}) {vcfg['label']}", fontsize=14,
                     fontweight='bold', loc='left')
        
        # Statistics box
        unit_short = f" {vcfg['unit']}" if vcfg['unit'] else ""
        text_str = '\n'.join([
            f"$N = {stats['N']}$",
            f"$SI = {stats['SI']:.3f}$" if not np.isnan(stats['SI']) else "$SI = N/A$",
            f"$CC = {stats['CC']:.3f}$" if not np.isnan(stats['CC']) else "$CC = N/A$",
            f"$Bias = {stats['Bias']:.3f}${unit_short}",
            f"$RMSE = {stats['RMSE']:.3f}${unit_short}",
        ])
        props = dict(boxstyle='square', facecolor='white', alpha=0.9, edgecolor='gray')
        ax.text(0.04, 0.96, text_str, transform=ax.transAxes, fontsize=10,
                verticalalignment='top', bbox=props)
        
        ax.grid(True, linestyle='--', alpha=0.5)
        
        # [FIX] Use inset_axes for colorbar to prevent resizing of the main plot axis
        # [x, y, width, height] in axes coordinates
        cax = ax.inset_axes([1.03, 0.0, 0.04, 1.0]) 
        cb = plt.colorbar(hb, cax=cax, orientation='vertical')
        cb.set_label("Density", fontsize=10)
        cb.ax.tick_params(labelsize=9)
    # 顶部散点图这一行的最右一列留空
    ax_empty = fig.add_subplot(gs[0, n_vars])
    ax_empty.axis("off")
    
    #---- ROWS 1-4: Spatial Metric Maps ----
    for m_idx, mcfg_ref in enumerate(metric_cfgs_ref):
        row_last_mesh = None
        row_last_extend = 'neither'
        for col, var in enumerate(vis_params):
            ax = fig.add_subplot(gs[1 + m_idx, col], projection=proj)
            metric_cfgs_var = metric_cfgs_by_var[var]
            mcfg = metric_cfgs_var[m_idx]
            
            metrics = spatial_metrics[var]
            data = metrics[mcfg['key']]
            
            # Transpose for pcolormesh
            data_plot = data.T
            
            #set_robinson_boundary(ax, lon_range, lat_range)
            
            ax.add_feature(cfeature.LAND, facecolor='#7A7A73', edgecolor='none', zorder=1)
            ax.add_feature(cfeature.COASTLINE, linewidth=0.3, color='#404040', zorder=2)
            
            mesh = ax.pcolormesh(lon_arr, lat_arr, data_plot,
                                 transform=ccrs.PlateCarree(),
                                 cmap=mcfg['cmap'],
                                 vmin=mcfg['vmin'], vmax=mcfg['vmax'],
                                 zorder=1)
            row_last_mesh = mesh
            row_last_extend = mcfg['extend']
            
            # Gridlines
            grid_color = 'gray'
            grid_alpha = 0.4
            # Simplified grid drawing
            ax.gridlines(draw_labels=False, linewidth=0.5, color=grid_color, 
                         alpha=grid_alpha, linestyle=':', zorder=3)
            
            # Titles
            if col == 0:
                ax.text(-0.02, 0.5, mcfg_ref['label'], transform=ax.transAxes,
                        fontsize=12, va='center', ha='right', rotation=90,
                        fontweight='bold')
            if m_idx == 0:
                vcfg = get_var_config(var)
                # Ensure titles are aligned with scatter plot titles visually
                # (handled by grid spec)
            
        # 每一行只在最右一列放一个色标，避免遮挡
        if row_last_mesh is not None:
            cbar_ax = fig.add_subplot(gs[1 + m_idx, n_vars])
            cb = plt.colorbar(
                row_last_mesh,
                cax=cbar_ax,
                orientation='vertical',
                extend=row_last_extend,
            )
            cb.set_label(mcfg_ref['label'], fontsize=9)
            cb.ax.tick_params(labelsize=8)
    
    os.makedirs(save_dir, exist_ok=True)
    save_path = os.path.join(save_dir, "overall_comparison.png")
    #plt.show()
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
    save_dir = os.path.join(args.save_path, "overall")
    
    print("=" * 70)
    print("Code C: Overall Scatter + Spatial Metrics")
    print(f"  results_path : {args.results_path}")
    print(f"  time range   : {start_dt} ~ {end_dt}")
    print(f"  vis_params   : {vis_params}")
    print(f"  input_format : {args.input_format}")
    print(f"  save_dir     : {save_dir}")
    print("=" * 70)
    
    # 1. Get file lists
    label_files = get_file_list(args.results_path, 'label', start_dt, end_dt, args.input_format)
    pred_files = get_file_list(args.results_path, 'prediction', start_dt, end_dt, args.input_format)
    
    if len(label_files) == 0:
        print("  ERROR: No files found.")
        return
    
    # 2. Collect scatter data
    print("\n--- Collecting scatter data ---")
    scatter_data = collect_scatter_data(label_files, pred_files, vis_params)
    
    # 3. Compute spatial metrics
    print("\n--- Computing spatial metrics (incremental) ---")
    spatial_metrics = {}
    for var in vis_params:
        print(f"  Variable: {var}")
        spatial_metrics[var] = compute_spatial_metrics_incremental(
            label_files, pred_files, var)
    
    # 4. Get coords
    ds0, _ = load_iwp_file(label_files[0][1])
    lon_arr = get_iwp_array(ds0, 'lon')
    lat_arr = get_iwp_array(ds0, 'lat')
    close_iwp_file(ds0)
    
    # 5. Plot
    print("\n--- Generating aligned overall figure ---")
    plot_overall(scatter_data, spatial_metrics, lon_arr, lat_arr,
                 vis_params, save_dir)
    
    print(f"\nCode C complete. Results saved to: {save_dir}")


if __name__ == '__main__':
    main()