# -*- coding: utf-8 -*-
"""
utils_e2e_data.py
Utility module for loading and processing the new per-hour integral wave parameter NC files.
Storage format: IWP_YYYYMMDD_HH.nc, one file per hour, separate label/ and prediction/ folders.

Each NC file contains:
  Dimensions: (lon: 720, lat: 201)
  Variables:  swh, mwd, mwp, stokes_u, stokes_v, mask
  Attributes: timestamp (e.g. '2023-01-01 01:00:00')
"""

import os
import re
import glob
import numpy as np
import xarray as xr
from datetime import datetime
from typing import List, Tuple, Dict, Optional


# =============================================================================
# 1. File Discovery & Time Parsing
# =============================================================================

def parse_filename_time(filename: str) -> datetime:
    """
    Parse datetime from filename like 'IWP_20230101_01.nc' or 'IWP_20230101_01.npz'.
    Returns a datetime object.
    """
    basename = os.path.basename(filename)
    match = re.match(r'IWP_(\d{8})_(\d{2})\.(nc|npz)$', basename)
    if match is None:
        raise ValueError(f"Cannot parse time from filename: {basename}")
    date_str = match.group(1)
    hour_str = match.group(2)
    return datetime.strptime(f"{date_str}{hour_str}", "%Y%m%d%H")


def get_file_list(base_path: str,
                  sub_folder: str,
                  start_time: datetime,
                  end_time: datetime,
                  input_format: str = 'auto') -> List[Tuple[datetime, str]]:
    """
    Scan base_path/sub_folder/ for IWP files within [start_time, end_time].

    Args:
        input_format: 'auto' | 'nc' | 'npz'
            - auto: prefer npz when both exist for the same timestamp
            - nc: only use .nc
            - npz: only use .npz

    Returns a sorted list of (datetime, filepath) tuples.
    """
    folder = os.path.join(base_path, sub_folder)
    if not os.path.isdir(folder):
        raise FileNotFoundError(f"Directory not found: {folder}")
    
    fmt = input_format.lower().strip()
    if fmt not in ('auto', 'nc', 'npz'):
        raise ValueError(f"input_format must be one of auto/nc/npz, got: {input_format}")

    if fmt == 'nc':
        candidates = sorted(glob.glob(os.path.join(folder, "IWP_*.nc")))
    elif fmt == 'npz':
        candidates = sorted(glob.glob(os.path.join(folder, "IWP_*.npz")))
    else:
        candidates = sorted(glob.glob(os.path.join(folder, "IWP_*.nc"))) + \
                     sorted(glob.glob(os.path.join(folder, "IWP_*.npz")))

    # Build one-file-per-time list
    # auto mode preference: npz > nc
    per_time: Dict[datetime, str] = {}
    for fpath in candidates:
        try:
            t = parse_filename_time(fpath)
        except ValueError:
            continue

        if not (start_time <= t <= end_time):
            continue

        if fmt in ('nc', 'npz'):
            per_time[t] = fpath
        else:
            if t not in per_time:
                per_time[t] = fpath
            else:
                old_ext = os.path.splitext(per_time[t])[1].lower()
                new_ext = os.path.splitext(fpath)[1].lower()
                if old_ext == '.nc' and new_ext == '.npz':
                    per_time[t] = fpath
    
    result = sorted([(t, p) for t, p in per_time.items()], key=lambda x: x[0])
    return result


def detect_file_format(file_path: str) -> str:
    ext = os.path.splitext(file_path)[1].lower()
    if ext == '.nc':
        return 'nc'
    if ext == '.npz':
        return 'npz'
    raise ValueError(f"Unsupported file extension: {file_path}")


def load_iwp_file(file_path: str):
    """
    Load an IWP file (.nc or .npz).

    Returns:
        container, fmt
        - fmt='nc'  -> container is xarray.Dataset
        - fmt='npz' -> container is numpy.lib.npyio.NpzFile
    """
    fmt = detect_file_format(file_path)
    if fmt == 'nc':
        return xr.open_dataset(file_path), fmt
    return np.load(file_path, allow_pickle=False), fmt


def close_iwp_file(container):
    """Close file handle if needed (.nc or .npz container)."""
    close_fn = getattr(container, 'close', None)
    if callable(close_fn):
        close_fn()


def get_iwp_array(container, key: str) -> np.ndarray:
    """Fetch variable/coordinate array from loaded nc/npz container."""
    if isinstance(container, xr.Dataset):
        return container[key].values
    return container[key]


# =============================================================================
# 2. Grid Utilities
# =============================================================================

def find_nearest_index(coord_array: np.ndarray, target: float) -> int:
    """Find index of nearest value in a coordinate array."""
    return int(np.abs(coord_array - target).argmin())


def find_nearest_grid(lon_target: float, lat_target: float, ds: xr.Dataset) -> Tuple[int, int, bool]:
    """
    Map (lon, lat) to nearest grid index. Returns (lon_idx, lat_idx, is_ocean).
    is_ocean=True when mask==1 at that grid point.
    """
    lon_arr = ds['lon'].values
    lat_arr = ds['lat'].values
    lon_idx = find_nearest_index(lon_arr, lon_target)
    lat_idx = find_nearest_index(lat_arr, lat_target)
    is_ocean = bool(ds['mask'].values[lon_idx, lat_idx] == 1)
    return lon_idx, lat_idx, is_ocean


# =============================================================================
# 3. Metric Calculation (scalar, supporting angle variables)
# =============================================================================

def _angular_diff(pred: np.ndarray, label: np.ndarray) -> np.ndarray:
    """Compute angular difference in [-180, 180] for MWD."""
    diff = pred - label
    return (diff + 180.0) % 360.0 - 180.0


def compute_metrics(pred: np.ndarray, label: np.ndarray, is_angle: bool = False) -> Dict[str, float]:
    """
    Compute N, CC, RMSE, Bias, SI from 1D pred/label arrays.
    When is_angle=True (MWD), Bias/RMSE/SI use angular difference,
    and CC uses vector decomposition (cos/sin).
    """
    mask = ~np.isnan(pred) & ~np.isnan(label)
    p = pred[mask].astype(np.float64)
    l = label[mask].astype(np.float64)
    N = len(p)
    if N < 2:
        return {'N': N, 'CC': np.nan, 'RMSE': np.nan, 'Bias': np.nan, 'SI': np.nan}

    if is_angle:
        # Angular difference for Bias / RMSE / SI
        diff = _angular_diff(p, l)
        bias = np.mean(diff)
        rmse = np.sqrt(np.mean(diff ** 2))
        mean_obs_abs = np.mean(np.abs(l))
        si = rmse / mean_obs_abs if mean_obs_abs > 1e-5 else np.nan

        # Vector-based CC for angle
        cos_p, sin_p = np.cos(np.deg2rad(p)), np.sin(np.deg2rad(p))
        cos_l, sin_l = np.cos(np.deg2rad(l)), np.sin(np.deg2rad(l))
        # CC = mean of cos(p - l)  (circular correlation)
        # More robust: correlation of (cos, sin) vectors
        cos_p_anom = cos_p - np.mean(cos_p)
        sin_p_anom = sin_p - np.mean(sin_p)
        cos_l_anom = cos_l - np.mean(cos_l)
        sin_l_anom = sin_l - np.mean(sin_l)
        num = np.mean(cos_p_anom * cos_l_anom + sin_p_anom * sin_l_anom)
        den = np.sqrt(np.mean(cos_p_anom ** 2 + sin_p_anom ** 2)) * \
              np.sqrt(np.mean(cos_l_anom ** 2 + sin_l_anom ** 2))
        cc = num / den if den > 1e-12 else np.nan
    else:
        diff = p - l
        bias = np.mean(diff)
        rmse = np.sqrt(np.mean(diff ** 2))
        mean_obs = np.mean(l)
        si = rmse / mean_obs if abs(mean_obs) > 1e-5 else np.nan
        # Pearson CC
        p_anom = p - np.mean(p)
        l_anom = l - np.mean(l)
        num = np.mean(p_anom * l_anom)
        den = np.sqrt(np.mean(p_anom ** 2)) * np.sqrt(np.mean(l_anom ** 2))
        cc = num / den if den > 1e-12 else np.nan

    return {'N': N, 'CC': cc, 'RMSE': rmse, 'Bias': bias, 'SI': si}


# =============================================================================
# 4. Incremental Spatial Metrics (avoids loading all data into memory)
# =============================================================================

class IncrementalSpatialMetrics:
    """
    Incrementally computes per-grid-cell CC, RMSE, Bias, SI by accumulating
    sufficient statistics from one file at a time.
    
    For non-angle variables:
        Tracks: n, sum_p, sum_l, sum_pp, sum_ll, sum_pl, sum_diff, sum_diff2
    For angle variables (MWD):
        Tracks: n, sum_cos_p, sum_sin_p, sum_cos_l, sum_sin_l,
                sum_cos_p2, sum_sin_p2, sum_cos_l2, sum_sin_l2,
                sum_cpcl, sum_spsl, sum_angdiff, sum_angdiff2
    """

    def __init__(self, shape: Tuple[int, int], is_angle: bool = False):
        """
        Args:
            shape: (n_lon, n_lat) spatial dimensions
            is_angle: True for MWD
        """
        self.shape = shape
        self.is_angle = is_angle
        self.n = np.zeros(shape, dtype=np.float64)

        if is_angle:
            self.sum_cos_p = np.zeros(shape, dtype=np.float64)
            self.sum_sin_p = np.zeros(shape, dtype=np.float64)
            self.sum_cos_l = np.zeros(shape, dtype=np.float64)
            self.sum_sin_l = np.zeros(shape, dtype=np.float64)
            self.sum_cos_p2 = np.zeros(shape, dtype=np.float64)
            self.sum_sin_p2 = np.zeros(shape, dtype=np.float64)
            self.sum_cos_l2 = np.zeros(shape, dtype=np.float64)
            self.sum_sin_l2 = np.zeros(shape, dtype=np.float64)
            self.sum_cpcl = np.zeros(shape, dtype=np.float64)
            self.sum_spsl = np.zeros(shape, dtype=np.float64)
            self.sum_angdiff = np.zeros(shape, dtype=np.float64)
            self.sum_angdiff2 = np.zeros(shape, dtype=np.float64)
        else:
            self.sum_p = np.zeros(shape, dtype=np.float64)
            self.sum_l = np.zeros(shape, dtype=np.float64)
            self.sum_pp = np.zeros(shape, dtype=np.float64)
            self.sum_ll = np.zeros(shape, dtype=np.float64)
            self.sum_pl = np.zeros(shape, dtype=np.float64)
            self.sum_diff = np.zeros(shape, dtype=np.float64)
            self.sum_diff2 = np.zeros(shape, dtype=np.float64)

    def update(self, pred_2d: np.ndarray, label_2d: np.ndarray, mask_2d: np.ndarray):
        """
        Update statistics with one time step of data.
        pred_2d, label_2d: (n_lon, n_lat) arrays
        mask_2d: (n_lon, n_lat) boolean/uint8, 1=ocean
        """
        valid = (mask_2d == 1) & ~np.isnan(pred_2d) & ~np.isnan(label_2d)
        self.n[valid] += 1

        p = pred_2d.astype(np.float64)
        l = label_2d.astype(np.float64)

        if self.is_angle:
            cos_p = np.cos(np.deg2rad(p))
            sin_p = np.sin(np.deg2rad(p))
            cos_l = np.cos(np.deg2rad(l))
            sin_l = np.sin(np.deg2rad(l))
            angdiff = _angular_diff(p, l)

            self.sum_cos_p[valid] += cos_p[valid]
            self.sum_sin_p[valid] += sin_p[valid]
            self.sum_cos_l[valid] += cos_l[valid]
            self.sum_sin_l[valid] += sin_l[valid]
            self.sum_cos_p2[valid] += (cos_p[valid]) ** 2
            self.sum_sin_p2[valid] += (sin_p[valid]) ** 2
            self.sum_cos_l2[valid] += (cos_l[valid]) ** 2
            self.sum_sin_l2[valid] += (sin_l[valid]) ** 2
            self.sum_cpcl[valid] += cos_p[valid] * cos_l[valid]
            self.sum_spsl[valid] += sin_p[valid] * sin_l[valid]
            self.sum_angdiff[valid] += angdiff[valid]
            self.sum_angdiff2[valid] += angdiff[valid] ** 2
        else:
            self.sum_p[valid] += p[valid]
            self.sum_l[valid] += l[valid]
            self.sum_pp[valid] += p[valid] ** 2
            self.sum_ll[valid] += l[valid] ** 2
            self.sum_pl[valid] += p[valid] * l[valid]
            diff = p - l
            self.sum_diff[valid] += diff[valid]
            self.sum_diff2[valid] += diff[valid] ** 2

    def finalize(self) -> Dict[str, np.ndarray]:
        """
        Compute final metrics. Returns dict with 'CC', 'RMSE', 'Bias', 'SI',
        each of shape (n_lon, n_lat). NaN where n < 2.
        """
        result = {}
        valid = self.n >= 2
        n = self.n.copy()
        n[~valid] = 1  # avoid division by zero

        if self.is_angle:
            # Bias = mean angular diff
            bias = np.full(self.shape, np.nan)
            bias[valid] = self.sum_angdiff[valid] / n[valid]

            # RMSE = sqrt(mean angular diff^2)
            rmse = np.full(self.shape, np.nan)
            rmse[valid] = np.sqrt(self.sum_angdiff2[valid] / n[valid])

            # SI = RMSE / mean(|label|) — for angles, use 180 as normalization (or mean)
            # More standard: SI = RMSE / mean_abs_obs  
            # For angles, mean_obs_abs makes less physical sense; use 180 as scale
            si = np.full(self.shape, np.nan)
            si[valid] = rmse[valid] / 180.0

            # CC via vector correlation
            mean_cos_p = self.sum_cos_p / n
            mean_sin_p = self.sum_sin_p / n
            mean_cos_l = self.sum_cos_l / n
            mean_sin_l = self.sum_sin_l / n

            # variance of pred vector
            var_p = (self.sum_cos_p2 / n - mean_cos_p ** 2) + \
                    (self.sum_sin_p2 / n - mean_sin_p ** 2)
            # variance of label vector
            var_l = (self.sum_cos_l2 / n - mean_cos_l ** 2) + \
                    (self.sum_sin_l2 / n - mean_sin_l ** 2)
            # covariance
            cov = (self.sum_cpcl / n - mean_cos_p * mean_cos_l) + \
                  (self.sum_spsl / n - mean_sin_p * mean_sin_l)
            den = np.sqrt(var_p) * np.sqrt(var_l)
            cc = np.full(self.shape, np.nan)
            den_valid = valid & (den > 1e-12)
            cc[den_valid] = cov[den_valid] / den[den_valid]
        else:
            mean_p = self.sum_p / n
            mean_l = self.sum_l / n

            bias = np.full(self.shape, np.nan)
            bias[valid] = self.sum_diff[valid] / n[valid]

            rmse = np.full(self.shape, np.nan)
            rmse[valid] = np.sqrt(self.sum_diff2[valid] / n[valid])

            si = np.full(self.shape, np.nan)
            mean_l_safe = mean_l.copy()
            mean_l_safe[np.abs(mean_l_safe) < 1e-5] = np.nan
            si[valid] = rmse[valid] / np.abs(mean_l_safe[valid])

            # CC = cov / (std_p * std_l)
            var_p = self.sum_pp / n - mean_p ** 2
            var_l = self.sum_ll / n - mean_l ** 2
            cov = self.sum_pl / n - mean_p * mean_l
            den = np.sqrt(np.maximum(var_p, 0)) * np.sqrt(np.maximum(var_l, 0))
            cc = np.full(self.shape, np.nan)
            den_valid = valid & (den > 1e-12)
            cc[den_valid] = cov[den_valid] / den[den_valid]

        result['CC'] = cc
        result['RMSE'] = rmse
        result['Bias'] = bias
        result['SI'] = si
        return result


def compute_spatial_metrics_incremental(
        label_files: List[Tuple[datetime, str]],
        pred_files: List[Tuple[datetime, str]],
        var_name: str) -> Dict[str, np.ndarray]:
    """
    Compute per-grid-cell CC/RMSE/Bias/SI incrementally (file by file).
    
    Args:
        label_files: sorted list of (datetime, filepath) for label
        pred_files: sorted list of (datetime, filepath) for prediction
        var_name: variable name, e.g. 'swh', 'mwd', etc.
        
    Returns:
        Dict with 'CC', 'RMSE', 'Bias', 'SI' as (n_lon, n_lat) arrays.
    """
    is_angle = (var_name == 'mwd')
    
    # Build a time -> filepath dict for quick lookup
    pred_dict = {t: f for t, f in pred_files}
    
    # Get spatial shape from the first file
    ds0, _ = load_iwp_file(label_files[0][1])
    shape = (len(get_iwp_array(ds0, 'lon')), len(get_iwp_array(ds0, 'lat')))
    close_iwp_file(ds0)
    
    accum = IncrementalSpatialMetrics(shape, is_angle=is_angle)
    
    matched = 0
    for t, label_path in label_files:
        if t not in pred_dict:
            continue
        pred_path = pred_dict[t]
        
        ds_l, _ = load_iwp_file(label_path)
        ds_p, _ = load_iwp_file(pred_path)

        label_2d = get_iwp_array(ds_l, var_name)  # (lon, lat)
        pred_2d = get_iwp_array(ds_p, var_name)   # (lon, lat)
        mask_2d = get_iwp_array(ds_l, 'mask')     # (lon, lat)
        
        accum.update(pred_2d, label_2d, mask_2d)
        matched += 1
        
        close_iwp_file(ds_l)
        close_iwp_file(ds_p)
    
    print(f"  [spatial metrics] var={var_name}, matched files={matched}")
    return accum.finalize()


# =============================================================================
# 5. Colormap Configuration
# =============================================================================

def get_var_config(var_name: str) -> Dict:
    """
    Return plotting configuration for each variable.
    Keys: 'label', 'cmap', 'vmin', 'vmax', 'unit', 'symmetric'
    """
    configs = {
        'swh': {
            'label': 'SWH', 'unit': 'm', 'cmap': 'viridis', 'n_levels': 20,
            'vmin': None, 'vmax': None, 'symmetric': False,
        },
        'mwd': {
            'label': 'MWD', 'unit': '°', 'cmap': 'twilight', 'n_levels': 20,
            'vmin': 0, 'vmax': 360, 'symmetric': False,
        },
        'mwp': {
            'label': 'MWP', 'unit': 's', 'cmap': 'inferno', 'n_levels': 20,
            'vmin': None, 'vmax': None, 'symmetric': False,
        },
        'stokes_u': {
            'label': 'Stokes U', 'unit': 'm/s', 'cmap': 'RdBu_r', 'n_levels': 20,
            'vmin': None, 'vmax': None, 'symmetric': True,
        },
        'stokes_v': {
            'label': 'Stokes V', 'unit': 'm/s', 'cmap': 'RdBu_r', 'n_levels': 20,
            'vmin': None, 'vmax': None, 'symmetric': True,
        },
    }
    return configs.get(var_name, {
        'label': var_name, 'unit': '', 'cmap': 'viridis', 'n_levels': 20,
        'vmin': None, 'vmax': None, 'symmetric': False,
    })


def get_metric_config(var_name: Optional[str] = None) -> List[Dict]:
    """Return metric plotting configuration (for spatial error maps).

    Args:
        var_name: Variable name, e.g. 'swh', 'mwd', 'mwp', 'stokes_u', 'stokes_v'.
                  If None, returns the default metric config.
    """
    default_cfg = [
        {'key': 'CC',   'label': 'Correlation Coefficient', 'cmap': 'viridis', 'vmin': 0.6, 'vmax': 1.0, 'extend': 'min'},
        {'key': 'Bias', 'label': 'Bias',                    'cmap': 'RdBu_r',  'vmin': -0.4, 'vmax': 0.4, 'extend': 'both'},
        {'key': 'RMSE', 'label': 'RMSE',                    'cmap': 'viridis', 'vmin': 0.0, 'vmax': 0.8, 'extend': 'max'},
        {'key': 'SI',   'label': 'Scatter Index',           'cmap': 'viridis', 'vmin': 0.0, 'vmax': 0.3, 'extend': 'max'},
    ]

    mwp_cfg = [
        {'key': 'CC',   'label': 'Correlation Coefficient', 'cmap': 'viridis', 'vmin': 0.6, 'vmax': 1.0, 'extend': 'min'},
        {'key': 'Bias', 'label': 'Bias (s)',                'cmap': 'RdBu_r',  'vmin': -1.0, 'vmax': 1.0, 'extend': 'both'},
        {'key': 'RMSE', 'label': 'RMSE (s)',                'cmap': 'viridis', 'vmin': 0.0, 'vmax': 1.0, 'extend': 'max'},
        {'key': 'SI',   'label': 'Scatter Index',           'cmap': 'viridis', 'vmin': 0.0, 'vmax': 0.5, 'extend': 'max'},
    ]

    stokes_cfg = [
        {'key': 'CC',   'label': 'Correlation Coefficient', 'cmap': 'viridis', 'vmin': 0.6, 'vmax': 1.0, 'extend': 'min'},
        {'key': 'Bias', 'label': 'Bias (m/s)',              'cmap': 'RdBu_r',  'vmin': -0.02, 'vmax': 0.02, 'extend': 'both'},
        {'key': 'RMSE', 'label': 'RMSE (m/s)',              'cmap': 'viridis', 'vmin': 0.0, 'vmax': 0.02, 'extend': 'max'},
        {'key': 'SI',   'label': 'Scatter Index',           'cmap': 'viridis', 'vmin': 0.0, 'vmax': 0.5, 'extend': 'max'},
    ]

    mwd_cfg = [
        {'key': 'CC',   'label': 'Correlation Coefficient', 'cmap': 'viridis', 'vmin': 0.6, 'vmax': 1.0, 'extend': 'min'},
        {'key': 'Bias', 'label': 'Bias (°)',               'cmap': 'RdBu_r',  'vmin': -20, 'vmax': 20, 'extend': 'both'},
        {'key': 'RMSE', 'label': 'RMSE (°)',               'cmap': 'viridis', 'vmin': 0.0, 'vmax': 20, 'extend': 'max'},
        {'key': 'SI',   'label': 'Scatter Index',           'cmap': 'viridis', 'vmin': 0.0, 'vmax': 0.5, 'extend': 'max'},
    ]

    metric_cfg_by_var = {
        'swh': default_cfg,
        'mwd': mwd_cfg,
        'mwp': mwp_cfg,
        'stokes_u': stokes_cfg,
        'stokes_v': stokes_cfg,
    }

    if var_name is None:
        return default_cfg
    return metric_cfg_by_var.get(var_name, default_cfg)


# =============================================================================
# 6. Common Matplotlib Style
# =============================================================================

def set_publish_style():
    """Set matplotlib rcParams for publication-quality figures."""
    import matplotlib.pyplot as plt
    plt.rcParams['font.family'] = 'serif'
    plt.rcParams['font.serif'] = ['Times New Roman']
    plt.rcParams['mathtext.fontset'] = 'stix'
    plt.rcParams['font.size'] = 12
    plt.rcParams['axes.linewidth'] = 1.0
    plt.rcParams['xtick.direction'] = 'in'
    plt.rcParams['ytick.direction'] = 'in'
