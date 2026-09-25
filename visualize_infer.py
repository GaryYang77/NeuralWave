#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
Created on Wed Jun 25 15:24:47 2026

@author: Lu
"""

import argparse
import os
import sys
from pathlib import Path

import matplotlib
import matplotlib.pyplot as plt
import numpy as np
import xarray as xr
from matplotlib.colors import LogNorm

# Minimal path fix: make Visualize_E2E local utils importable
_THIS_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(_THIS_DIR / "Visualize_E2E"))
#matplotlib.use("Agg")

from Visualize_E2E.utils_e2e_data import compute_metrics, get_var_config, set_publish_style


MAX_SCATTER_POINTS = 5_000_000


def parse_args():
    parser = argparse.ArgumentParser(
        description="Visualize inference wave_parameters.nc using plot_overall."
    )
    parser.add_argument(
        "--nc-path",
        type=str,
        default=r"./saved_models/model_mlpParam_c5_sdnEmb2/integral_parameters/wave_parameters.nc",
        help="Path to wave_parameters.nc",
    )
    parser.add_argument(
        "--save-dir",
        type=str,
        default=r"./saved_models/model_mlpParam_c5_sdnEmb2/integral_parameters",
        help="Directory to save overall figure",
    )
    parser.add_argument(
        "--vis-params",
        type=str,
        default="swh,mwd,mwp",
        help="Comma-separated params to visualize",
    )
    parser.add_argument(
        "--max-scatter-points",
        type=int,
        default=MAX_SCATTER_POINTS,
        help="Max scatter points per variable (0 means no subsampling)",
    )
    return parser.parse_args()


def _build_full_mask(mask_data: np.ndarray, sample_n: int, lead_time: int):
    if mask_data.ndim == 4:
        # [sample, 1, lon, lat] or [sample, time_step, lon, lat]
        if mask_data.shape[1] == 1:
            mask_data = np.broadcast_to(mask_data[:, 0:1, :, :], (sample_n, lead_time, mask_data.shape[2], mask_data.shape[3]))
        elif mask_data.shape[1] == lead_time:
            pass
        else:
            raise ValueError(f"Unsupported mask shape: {mask_data.shape}")
    elif mask_data.ndim == 3:
        # [sample, lon, lat]
        mask_data = np.broadcast_to(mask_data[:, None, :, :], (sample_n, lead_time, mask_data.shape[1], mask_data.shape[2]))
    elif mask_data.ndim == 2:
        # [lon, lat]
        mask_data = np.broadcast_to(mask_data[None, None, :, :], (sample_n, lead_time, mask_data.shape[0], mask_data.shape[1]))
    else:
        raise ValueError(f"Unsupported mask ndim: {mask_data.ndim}")
    return mask_data == 1


def _collect_scatter(pred_data: np.ndarray, true_data: np.ndarray, valid_mask: np.ndarray, max_points: int):
    valid = valid_mask & (~np.isnan(pred_data)) & (~np.isnan(true_data))
    label_vals = true_data[valid].astype(np.float32)
    pred_vals = pred_data[valid].astype(np.float32)

    if max_points > 0 and label_vals.size > max_points:
        idx = np.random.choice(label_vals.size, size=max_points, replace=False)
        label_vals = label_vals[idx]
        pred_vals = pred_vals[idx]
    return {"label": label_vals, "pred": pred_vals}


def _compute_spatial_metrics(pred_data: np.ndarray, true_data: np.ndarray, valid_mask: np.ndarray, is_angle: bool):
    # pred/true/valid: [sample, time_step, lon, lat]
    s, t, nlon, nlat = pred_data.shape
    shape = (nlon, nlat)

    if is_angle:
        sum_cos_p = np.zeros(shape, dtype=np.float64)
        sum_sin_p = np.zeros(shape, dtype=np.float64)
        sum_cos_l = np.zeros(shape, dtype=np.float64)
        sum_sin_l = np.zeros(shape, dtype=np.float64)
        sum_cos_p2 = np.zeros(shape, dtype=np.float64)
        sum_sin_p2 = np.zeros(shape, dtype=np.float64)
        sum_cos_l2 = np.zeros(shape, dtype=np.float64)
        sum_sin_l2 = np.zeros(shape, dtype=np.float64)
        sum_cpcl = np.zeros(shape, dtype=np.float64)
        sum_spsl = np.zeros(shape, dtype=np.float64)
        sum_diff = np.zeros(shape, dtype=np.float64)
        sum_diff2 = np.zeros(shape, dtype=np.float64)
        n = np.zeros(shape, dtype=np.float64)

        for i in range(s):
            for j in range(t):
                p = pred_data[i, j].astype(np.float64)
                l = true_data[i, j].astype(np.float64)
                m = valid_mask[i, j] & (~np.isnan(p)) & (~np.isnan(l))
                n[m] += 1

                cp = np.cos(np.deg2rad(p))
                sp = np.sin(np.deg2rad(p))
                cl = np.cos(np.deg2rad(l))
                sl = np.sin(np.deg2rad(l))
                diff = (p - l + 180.0) % 360.0 - 180.0

                sum_cos_p[m] += cp[m]
                sum_sin_p[m] += sp[m]
                sum_cos_l[m] += cl[m]
                sum_sin_l[m] += sl[m]
                sum_cos_p2[m] += cp[m] ** 2
                sum_sin_p2[m] += sp[m] ** 2
                sum_cos_l2[m] += cl[m] ** 2
                sum_sin_l2[m] += sl[m] ** 2
                sum_cpcl[m] += cp[m] * cl[m]
                sum_spsl[m] += sp[m] * sl[m]
                sum_diff[m] += diff[m]
                sum_diff2[m] += diff[m] ** 2

        valid = n >= 2
        n_safe = n.copy()
        n_safe[~valid] = 1

        bias = np.full(shape, np.nan, dtype=np.float64)
        rmse = np.full(shape, np.nan, dtype=np.float64)
        si = np.full(shape, np.nan, dtype=np.float64)
        cc = np.full(shape, np.nan, dtype=np.float64)

        bias[valid] = sum_diff[valid] / n_safe[valid]
        rmse[valid] = np.sqrt(sum_diff2[valid] / n_safe[valid])
        si[valid] = rmse[valid] / 180.0

        mean_cp = sum_cos_p / n_safe
        mean_sp = sum_sin_p / n_safe
        mean_cl = sum_cos_l / n_safe
        mean_sl = sum_sin_l / n_safe
        var_p = (sum_cos_p2 / n_safe - mean_cp ** 2) + (sum_sin_p2 / n_safe - mean_sp ** 2)
        var_l = (sum_cos_l2 / n_safe - mean_cl ** 2) + (sum_sin_l2 / n_safe - mean_sl ** 2)
        cov = (sum_cpcl / n_safe - mean_cp * mean_cl) + (sum_spsl / n_safe - mean_sp * mean_sl)
        den = np.sqrt(var_p) * np.sqrt(var_l)
        den_valid = valid & (den > 1e-12)
        cc[den_valid] = cov[den_valid] / den[den_valid]

        return {"CC": cc, "Bias": bias, "RMSE": rmse, "SI": si}

    sum_p = np.zeros(shape, dtype=np.float64)
    sum_l = np.zeros(shape, dtype=np.float64)
    sum_pp = np.zeros(shape, dtype=np.float64)
    sum_ll = np.zeros(shape, dtype=np.float64)
    sum_pl = np.zeros(shape, dtype=np.float64)
    sum_diff = np.zeros(shape, dtype=np.float64)
    sum_diff2 = np.zeros(shape, dtype=np.float64)
    n = np.zeros(shape, dtype=np.float64)

    for i in range(s):
        for j in range(t):
            p = pred_data[i, j].astype(np.float64)
            l = true_data[i, j].astype(np.float64)
            m = valid_mask[i, j] & (~np.isnan(p)) & (~np.isnan(l))
            n[m] += 1
            sum_p[m] += p[m]
            sum_l[m] += l[m]
            sum_pp[m] += p[m] ** 2
            sum_ll[m] += l[m] ** 2
            sum_pl[m] += p[m] * l[m]
            diff = p - l
            sum_diff[m] += diff[m]
            sum_diff2[m] += diff[m] ** 2

    valid = n >= 2
    n_safe = n.copy()
    n_safe[~valid] = 1

    mean_p = sum_p / n_safe
    mean_l = sum_l / n_safe
    var_p = sum_pp / n_safe - mean_p ** 2
    var_l = sum_ll / n_safe - mean_l ** 2
    cov = sum_pl / n_safe - mean_p * mean_l
    den = np.sqrt(np.maximum(var_p, 0)) * np.sqrt(np.maximum(var_l, 0))

    bias = np.full(shape, np.nan, dtype=np.float64)
    rmse = np.full(shape, np.nan, dtype=np.float64)
    si = np.full(shape, np.nan, dtype=np.float64)
    cc = np.full(shape, np.nan, dtype=np.float64)

    bias[valid] = sum_diff[valid] / n_safe[valid]
    rmse[valid] = np.sqrt(sum_diff2[valid] / n_safe[valid])

    mean_l_safe = mean_l.copy()
    mean_l_safe[np.abs(mean_l_safe) < 1e-5] = np.nan
    si[valid] = rmse[valid] / np.abs(mean_l_safe[valid])

    den_valid = valid & (den > 1e-12)
    cc[den_valid] = cov[den_valid] / den[den_valid]

    return {"CC": cc, "Bias": bias, "RMSE": rmse, "SI": si}


def plot_scatter_3x2(scatter_data: dict, save_dir: str):  #LWF
    """Scatter 3x2: swh/mwd/mwp/swh_alt/swh_buoy, last panel empty."""  #LWF
    set_publish_style()
    fig, axes = plt.subplots(3, 2, figsize=(12, 18), dpi=300)  #LWF

    panels = [  #LWF
        ("swh", "SWH"),
        ("mwd", "MWD"),
        ("mwp", "MWP"),
        ("swh_alt", "SWH-Altimetry"),
        ("swh_buoy", "SWH-Buoy"),  #LWF
        (None, None),  #LWF last empty
    ]

    for i, (key, title_name) in enumerate(panels):
        ax = axes[i // 2, i % 2]
        if key is None:  #LWF
            ax.axis("off")  #LWF
            continue  #LWF
        is_angle = (key == "mwd")
        base_var = "swh" if key in ("swh_alt", "swh_buoy") else key  #LWF
        vcfg = get_var_config(base_var)
        unit = f" ({vcfg['unit']})" if vcfg.get("unit") else ""
        unit_short = f" {vcfg['unit']}" if vcfg.get("unit") else ""

        label_vals = scatter_data.get(key, {}).get("label", np.array([]))
        pred_vals = scatter_data.get(key, {}).get("pred", np.array([]))
        if len(label_vals) == 0:
            ax.text(0.5, 0.5, "No Data", transform=ax.transAxes, ha="center", va="center")
            ax.set_title(f"({chr(97 + i)}) {title_name}", fontsize=14, fontweight="bold", loc="left")
            continue

        stats = compute_metrics(pred_vals, label_vals, is_angle=is_angle)

        if is_angle:
            vmin_s, vmax_s = 0, 360
        elif vcfg.get("symmetric", False):
            vabs = max(
                abs(np.nanmin(label_vals)),
                abs(np.nanmax(label_vals)),
                abs(np.nanmin(pred_vals)),
                abs(np.nanmax(pred_vals)),
            )
            vmin_s, vmax_s = -vabs, vabs
        else:
            vmin_s = min(np.nanmin(label_vals), np.nanmin(pred_vals))
            vmax_s = max(np.nanmax(label_vals), np.nanmax(pred_vals))
            margin = (vmax_s - vmin_s) * 0.02
            vmin_s -= margin
            vmax_s += margin

        hb = ax.hexbin(label_vals, pred_vals, gridsize=300, cmap="viridis", mincnt=1, norm=LogNorm(), linewidths=0)
        ax.plot([vmin_s, vmax_s], [vmin_s, vmax_s], "k--", linewidth=1.2, alpha=0.7)
        ax.set_aspect("equal", adjustable="box")
        ax.set_xlim(vmin_s, vmax_s)
        ax.set_ylim(vmin_s, vmax_s)
        ax.set_xlabel(f"Ground Truth{unit}", fontsize=12)
        ax.set_ylabel(f"Prediction{unit}", fontsize=12)
        ax.set_title(f"({chr(97 + i)}) {title_name}", fontsize=14, fontweight="bold", loc="left")

        text_str = "\n".join(
            [
                f"$N = {stats['N']}$",
                f"$SI = {stats['SI']:.3f}$" if not np.isnan(stats["SI"]) else "$SI = N/A$",
                f"$CC = {stats['CC']:.3f}$" if not np.isnan(stats["CC"]) else "$CC = N/A$",
                f"$Bias = {stats['Bias']:.3f}${unit_short}",
                f"$RMSE = {stats['RMSE']:.3f}${unit_short}",
            ]
        )
        props = dict(boxstyle="square", facecolor="white", alpha=0.9, edgecolor="gray")
        ax.text(0.04, 0.96, text_str, transform=ax.transAxes, fontsize=10, verticalalignment="top", bbox=props)
        ax.grid(True, linestyle="--", alpha=0.5)

        cax = ax.inset_axes([1.03, 0.0, 0.04, 1.0])
        cb = plt.colorbar(hb, cax=cax, orientation="vertical")
        cb.set_label("Density", fontsize=10)
        cb.ax.tick_params(labelsize=9)

    os.makedirs(save_dir, exist_ok=True)
    save_path = os.path.join(save_dir, "scatter_3x2_comparison.png")  #LWF
    plt.tight_layout()
    plt.savefig(save_path, dpi=300, bbox_inches="tight")
    plt.close(fig)
    print(f"Saved scatter figure: {save_path}")


if __name__ == "__main__":
    args = parse_args()
    vis_params = [p.strip().lower() for p in args.vis_params.split(",") if p.strip()]

    nc_path = Path(args.nc_path)
    save_dir = Path(args.save_dir)
    save_dir.mkdir(parents=True, exist_ok=True)

    print(f"Loading: {nc_path}")
    with xr.open_dataset(nc_path) as ds:
        if "lon" not in ds.coords or "lat" not in ds.coords:
            raise ValueError("wave_parameters.nc must contain lon/lat coordinates")
        if "mask" not in ds.variables:
            raise ValueError("wave_parameters.nc must contain 'mask'")

        sample_n = int(ds.dims["sample"])
        lead_time = int(ds.dims["time_step"])
        full_mask = _build_full_mask(ds["mask"].values, sample_n, lead_time)

        scatter_data = {}

        for var in vis_params:
            pred_name = f"{var}_pred"
            true_name = f"{var}_true"
            if pred_name not in ds.variables or true_name not in ds.variables:
                raise ValueError(f"Missing variable pair in nc: {pred_name}, {true_name}")

            pred_data = ds[pred_name].values
            true_data = ds[true_name].values

            scatter_data[var] = _collect_scatter(
                pred_data=pred_data,
                true_data=true_data,
                valid_mask=full_mask,
                max_points=args.max_scatter_points,
            )
            print(f"Prepared metrics for {var}")

        if "swh_pred" in ds.variables and "swh_alt_true" in ds.variables:
            alt_true = ds["swh_alt_true"].values
            alt_mask = full_mask & np.isfinite(alt_true) & (alt_true != 0)
            scatter_data["swh_alt"] = _collect_scatter(
                pred_data=ds["swh_pred"].values,
                true_data=alt_true,
                valid_mask=alt_mask,
                max_points=args.max_scatter_points,
            )
            print("Prepared metrics for swh_alt")
        else:
            scatter_data["swh_alt"] = {"label": np.array([]), "pred": np.array([])}

        # 浮标 SWH vs 预测 SWH（优先 swh_buoy_pred，否则用全场 swh_pred）  #LWF
        if "swh_buoy_true" in ds.variables:  #LWF
            buoy_true = ds["swh_buoy_true"].values  #LWF
            buoy_pred = ds["swh_buoy_pred"].values if "swh_buoy_pred" in ds.variables else ds["swh_pred"].values  #LWF
            buoy_mask = full_mask & np.isfinite(buoy_true) & (buoy_true != 0)  #LWF
            scatter_data["swh_buoy"] = _collect_scatter(  #LWF
                pred_data=buoy_pred,  #LWF
                true_data=buoy_true,  #LWF
                valid_mask=buoy_mask,  #LWF
                max_points=args.max_scatter_points,  #LWF
            )  #LWF
            print("Prepared metrics for swh_buoy")  #LWF
        else:  #LWF
            scatter_data["swh_buoy"] = {"label": np.array([]), "pred": np.array([])}  #LWF

    plot_scatter_3x2(scatter_data=scatter_data, save_dir=str(save_dir))  #LWF
    print(f"Done. Figure saved under: {save_dir}")

