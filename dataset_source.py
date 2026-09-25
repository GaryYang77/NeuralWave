import os
import json
import re
import shutil
import time
from pathlib import Path
import numpy as np
import pandas as pd
import xarray as xr
import torch
from torch.utils.data import Dataset
from tqdm import tqdm
import warnings
# 忽略非关键警告
warnings.filterwarnings("ignore")


E2E_PRECACHE_FORMAT_VERSION = 1


def _canonical_path(path):
    return os.path.abspath(os.path.expanduser(str(path)))


def _sanitize_cache_tag(value):
    text = re.sub(r"[^0-9A-Za-z]+", "_", str(value).strip())
    return re.sub(r"_+", "_", text).strip("_").lower() or "unknown"


def _timestamp_tag(timestamp):
    return pd.Timestamp(timestamp).strftime("%Y%m%d%H")


def _hourly_cache_filename(timestamp):
    return f"cache_{pd.Timestamp(timestamp).strftime('%Y_%m_%d_%H')}.npz"


def _infer_region_tag(spectrum_dir):
    path = Path(str(spectrum_dir)).resolve()
    name = path.name
    if name.startswith("wave_spectrum_nc_") and path.parent.name:
        name = path.parent.name
    return _sanitize_cache_tag(name)


def _infer_nc_source_tag(path, kind):
    stem = Path(str(path)).stem
    if "era5" in stem.lower():
        return f"ERA5{kind}"
    return _sanitize_cache_tag(stem)


def make_e2e_pre_cache_name(spectrum_dir, wave_nc, wind_nc, start_date, end_date):
    region_tag = _infer_region_tag(spectrum_dir)
    wave_tag = _infer_nc_source_tag(wave_nc, "wave")
    wind_tag = _infer_nc_source_tag(wind_nc, "wind")
    return f"{region_tag}_{wave_tag}_{wind_tag}_{_timestamp_tag(start_date)}-{_timestamp_tag(end_date)}"


def resolve_e2e_pre_cache_root(pre_cache_root=None):
    if pre_cache_root:
        return _canonical_path(pre_cache_root)
    return _canonical_path(Path(__file__).resolve().parent.parent / "e2e_cache")


def resolve_e2e_pre_cache_dir(
    *,
    spectrum_dir,
    wave_nc,
    wind_nc,
    start_date,
    end_date,
    pre_cache_root=None,
    pre_cache_name=None,
):
    root = resolve_e2e_pre_cache_root(pre_cache_root)
    name = pre_cache_name or make_e2e_pre_cache_name(
        spectrum_dir, wave_nc, wind_nc, start_date, end_date
    )
    return os.path.join(root, name)


def _file_fingerprint(path):
    full = _canonical_path(path)
    stat = os.stat(full)
    return {
        "path": full,
        "size": int(stat.st_size),
        "mtime": float(stat.st_mtime),
    }


def _spectrum_dir_fingerprint(path):
    full = _canonical_path(path)
    file_count = 0
    total_size = 0
    latest_mtime = 0.0
    for root, _dirs, files in os.walk(full):
        for name in files:
            if not name.endswith((".nc", ".grib")):
                continue
            file_count += 1
            stat = os.stat(os.path.join(root, name))
            total_size += int(stat.st_size)
            latest_mtime = max(latest_mtime, float(stat.st_mtime))
    return {
        "path": full,
        "file_count": int(file_count),
        "total_size": int(total_size),
        "latest_mtime": float(latest_mtime),
    }


def _build_e2e_source_manifest(spectrum_dir, wave_nc, wind_nc, norm_stats_path=None):
    return {
        "spectrum_dir": _spectrum_dir_fingerprint(spectrum_dir),
        "wave_nc": _file_fingerprint(wave_nc),
        "wind_nc": _file_fingerprint(wind_nc),
        "norm_stats_path": _file_fingerprint(norm_stats_path) if norm_stats_path else None,
    }


def _write_json(path, payload):
    with open(path, "w", encoding="utf-8") as file:
        json.dump(payload, file, indent=2, sort_keys=True)


def _read_json(path):
    with open(path, "r", encoding="utf-8") as file:
        return json.load(file)


def _manifest_matches_request(
    manifest,
    *,
    sources,
    rescale_forcings,
    norm_stats_path,
    lon=None,
    lat=None,
    target_dx=None,#HSM
    bathymetry_nc=None,  #hsm
):
    return (
        manifest.get("format_version") == E2E_PRECACHE_FORMAT_VERSION
        and manifest.get("status") == "complete"
        and manifest.get("sources") == sources
        and _manifest_preprocessing_matches_request(
            manifest,
            rescale_forcings=rescale_forcings,
            norm_stats_path=norm_stats_path,
            lon=lon,
            lat=lat,
            target_dx=target_dx,
            bathymetry_nc=bathymetry_nc,  #hsm
        )
    )


def _spatial_precache_payload(lon=None, lat=None, target_dx=None, bathymetry_nc=None):#HSM
    payload = {
        "lon": [float(lon[0]), float(lon[1])] if lon is not None else None,
        "lat": [float(lat[0]), float(lat[1])] if lat is not None else None,
        "target_dx": float(target_dx) if target_dx is not None else None,
    }
    if bathymetry_nc:  #hsm
        payload["bathymetry_nc"] = _canonical_path(bathymetry_nc)  #hsm
    return payload


def _manifest_preprocessing_matches_request(
    manifest,
    *,
    rescale_forcings,
    norm_stats_path,
    lon=None,
    lat=None,
    target_dx=None,#HSM
    bathymetry_nc=None,  #hsm
):
    preprocessing = manifest.get("preprocessing", {})
    expected_norm_path = _canonical_path(norm_stats_path) if norm_stats_path else None
    return (
        bool(preprocessing.get("rescale_forcings")) == bool(rescale_forcings)
        and preprocessing.get("norm_stats_path") == expected_norm_path
        and preprocessing.get("spatial", _spatial_precache_payload())
        == _spatial_precache_payload(lon, lat, target_dx, bathymetry_nc)  #hsm
    )


def find_e2e_pre_cache_dir(
    *,
    spectrum_dir,
    wave_nc,
    wind_nc,
    start_date,
    end_date,
    pre_cache_root=None,
    rescale_forcings=False,
    norm_stats_path=None,
    require_start_coverage=True,
    lon=None,
    lat=None,
    target_dx=None,#HSM
    bathymetry_nc=None,  #hsm
):
    root = resolve_e2e_pre_cache_root(pre_cache_root)
    if not os.path.isdir(root):
        raise FileNotFoundError(f"E2E pre-cache root does not exist: {root}")

    requested_start = pd.Timestamp(start_date)
    requested_end = pd.Timestamp(end_date)
    sources = _build_e2e_source_manifest(
        spectrum_dir,
        wave_nc,
        wind_nc,
        norm_stats_path=norm_stats_path if rescale_forcings else None,
    )
    candidates = []
    for name in sorted(os.listdir(root)):
        cache_dir = os.path.join(root, name)
        manifest_path = os.path.join(cache_dir, "manifest.json")
        if not os.path.isdir(cache_dir) or not os.path.isfile(manifest_path):
            continue
        try:
            manifest = _read_json(manifest_path)
            if not _manifest_matches_request(
                manifest,
                sources=sources,
                rescale_forcings=rescale_forcings,
                norm_stats_path=norm_stats_path if rescale_forcings else None,
                lon=lon,
                lat=lat,
                target_dx=target_dx,
                bathymetry_nc=bathymetry_nc,  #hsm
            ):
                continue
            coverage = manifest.get("coverage", {})
            cache_start = pd.Timestamp(coverage["start"])
            cache_end = pd.Timestamp(coverage["end"])
            if requested_end > cache_end:
                continue
            if require_start_coverage and requested_start < cache_start:
                continue
            candidates.append((int(coverage.get("time_count", 0)), str(cache_start), cache_dir))
        except (KeyError, OSError, TypeError, ValueError):
            continue

    if not candidates:
        raise FileNotFoundError(
            "No compatible E2E pre-cache found under "
            f"{root} for requested coverage [{requested_start}, {requested_end}]"
        )
    candidates.sort(key=lambda item: (item[0], item[1], item[2]))
    return candidates[0][2]


class WaveSequenceDataset(Dataset):
    def __init__(self,
                 spectrum_root_dir,       # 谱数据根目录（可为 GRIB 月度结构或 NC 日/小时结构）
                 wave_nc_path,            # 原始 ERA5 Wave NC (0.5deg)
                 wind_nc_path,            # 原始 ERA5 Wind NC (0.25deg)
                 indices,                 # 时间索引
                 time_index,              # Pandas 时间轴
                 lead_time=1,
                 altimetry_nc_path=None,  # 高度计数据， LWF
                 lon=None, lat=None,      # 经纬度, by LWF
                 rescale_forcings=False,
                 norm_stats_path=None,
                 sparse_mask_path=None,
                 bathymetry_nc_path=None, # 0.05° 水深数据 #hsm
                 buoy_nc_path=None,  #shc
                 target_dx=None):#HSM

        super().__init__()
        self.spectrum_root_dir = spectrum_root_dir
        self.indices = indices
        self.time_index = time_index
        self.lead_time = lead_time
        self.rescale_forcings = rescale_forcings
        self.sparse_mask_path = sparse_mask_path
        self.target_dx = float(target_dx) if target_dx is not None else None#HSM
        self.target_lon = None
        self.target_lat = None

        # 1. 打开原始 ERA5 文件 (Lazy Loading)
        # 对应 process_source_data: wave_ds = nc.Dataset(wave_ncdata), wind_ds = ...
        self.ds_wave = xr.open_dataset(wave_nc_path)
        self.ds_wind = xr.open_dataset(wind_nc_path)
        self.altimetry_nc_path = altimetry_nc_path
        self.bathymetry_nc_path = bathymetry_nc_path  #hsm
        self.buoy_nc_path = buoy_nc_path  #shc
        self.ds_alt = xr.open_dataset(altimetry_nc_path) if altimetry_nc_path else None
        self.ds_bathy = xr.open_dataset(bathymetry_nc_path) if bathymetry_nc_path else None  #hsm
        self.ds_buoy = xr.open_dataset(buoy_nc_path) if buoy_nc_path else None  #shc
        self._spatial_subset = lon is not None and lat is not None
        if self._spatial_subset:
            self.lon = slice(lon[0], lon[1])
            self.lat = slice(lat[0], lat[1]) #Max-> Min
            # 可选：插值到规则加密网格（如 0.05°）
            if self.target_dx is not None:#HSM
                dx = self.target_dx
                self.target_lon = np.linspace(lon[0], lon[1], int((lon[1] - lon[0]) / dx + 1))
                self.target_lat = np.linspace(lat[0], lat[1], int((lat[0] - lat[1]) / dx + 1)) #Max->Min, by LWF&HSM
                print(
                    f"Dataset: Densifying onto regular {dx}° grid "
                    f"({len(self.target_lon)} lon x {len(self.target_lat)} lat)"
                )
        if self.ds_bathy is not None and self.target_lon is None:  #shc
            raise ValueError("bathymetry_nc_path requires lon, lat and target_dx to define the target grid")  #shc
        if self.ds_bathy is not None and "depth" not in self.ds_bathy:  #shc
            raise KeyError("bathymetry_nc_path must contain a 'depth' variable")  #shc
        # 2. 建立谱目录索引（自动识别 GRIB 或 NC 结构）
        self.spec_mode, self.grib_dir_map, self.nc_year_dirs = self._detect_and_build_spec_map()

        # 3. 加载归一化统计 (可选)
        self.norm_factors = None
        if self.rescale_forcings and norm_stats_path:
            with open(norm_stats_path, 'r') as f:
                self.norm_factors = json.load(f)
            print(f"Dataset: Loaded norm stats from {norm_stats_path}")

        # 4. === 核心：计算空间对齐与切片 ===
        # 这里的逻辑必须处理 0.25度 vs 0.5度 的差异
        self._align_spatial_grids()

        # 5. Sparse Mask
        self.sparse_mask_ds = None
        if self.sparse_mask_path:
            self.sparse_mask_ds = xr.open_dataset(self.sparse_mask_path)
            print(f"Dataset: Using sparse mask from {self.sparse_mask_path}")

    def _detect_and_build_spec_map(self):
        """检测谱数据结构并构建索引。
        返回 (spec_mode, grib_dir_map, nc_year_dirs)
        spec_mode: 'grib' 或 'nc'
        grib_dir_map: YYYY-MM -> 路径（仅 grib）
        nc_year_dirs: 可用年度根目录列表（可为当前传入的年度目录或其下级年度目录）
        """
        root = self.spectrum_root_dir
        base = os.path.basename(os.path.normpath(root))

        # 1) 直接传入年度目录: wave_spectrum_nc_YYYY
        if base.startswith('wave_spectrum_nc_'):
            return 'nc', {}, [root]

        # 2) 传入的是包含天目录(yyyymmdd)的年度目录
        try:
            day_dirs = [d for d in os.listdir(root) if os.path.isdir(os.path.join(root, d)) and len(d) == 8 and d.isdigit()]
            for d in day_dirs:
                day_path = os.path.join(root, d)
                if any(fn.endswith('.nc') for fn in os.listdir(day_path)):
                    return 'nc', {}, [root]
        except Exception:
            pass

        # 3) 传入的是更上层目录，内部包含多个年度目录 wave_spectrum_nc_YYYY
        nc_year_dirs = []
        try:
            for name in os.listdir(root):
                if name.startswith('wave_spectrum_nc_') and os.path.isdir(os.path.join(root, name)):
                    nc_year_dirs.append(os.path.join(root, name))
        except Exception:
            pass
        if nc_year_dirs:
            return 'nc', {}, sorted(nc_year_dirs)

        # 4) 回退为 GRIB 月度目录结构（包含 wave_spectrum_YYYY_MM 子目录），或直接是月目录（含 .grib 文件）
        dir_map = {}
        found_grib_dir = False
        for r, dirs, files in os.walk(root):
            # 如果当前目录直接有 .grib 文件，则把其作为该月的目录
            grib_files = [f for f in files if f.endswith('.grib')]
            if grib_files:
                # 从文件名提取年月 era5_wave_spectra_YYYY_MM_DD.grib
                for f in grib_files:
                    parts = f.split('_')
                    if len(parts) >= 5:
                        try:
                            y = int(parts[3])
                            m = int(parts[4])
                            key = f"{y}-{m:02d}"
                            dir_map[key] = r
                            found_grib_dir = True
                        except Exception:
                            continue
                if found_grib_dir:
                    break
            for d in dirs:
                if d.startswith('wave_spectrum_') and not d.startswith('wave_spectrum_nc_'):
                    try:
                        ps = d.split('_')
                        y = int(ps[-2]); m = int(ps[-1])
                        key = f"{y}-{m:02d}"
                        dir_map[key] = os.path.join(r, d)
                        found_grib_dir = True
                    except Exception:
                        continue
            if found_grib_dir:
                break
        return 'grib', dir_map, []

    def _align_spatial_grids(self):
        """
        计算 GRIB(谱) 与 ERA5(Wave 0.5deg) 的交集，并推导 Wind(0.25deg) 的切片。
        """
        print("Dataset: Aligning spatial grids (ERA5 Raw vs GRIB)...")

        # --- A. 获取 ERA5 Wave 的坐标 (0.5度基准) ---
        # 对应 ERA5_2022_wave_global.nc
        raw_lat = self.ds_wave['latitude'].values
        raw_lon = self.ds_wave['longitude'].values

        # --- B. 获取 Spectrum 的坐标（GRIB 或 NC） ---
        # 读取一个样本文件
        if self.spec_mode == 'grib':
            sample_file = None
            for key in sorted(self.grib_dir_map.keys()):
                files = [f for f in os.listdir(self.grib_dir_map[key]) if f.endswith('.grib')]
                if files:
                    sample_file = os.path.join(self.grib_dir_map[key], files[0])
                    break
            if not sample_file:
                raise FileNotFoundError("No GRIB files found.")
            with xr.open_dataset(sample_file, engine='cfgrib', backend_kwargs={'filter_by_keys': {'stepType': 'instant'}}) as ds_spec:
                if 'longitude' in ds_spec.coords: ds_spec = ds_spec.rename({'longitude': 'lon'})
                if 'latitude' in ds_spec.coords: ds_spec = ds_spec.rename({'latitude': 'lat'})

                if self._spatial_subset:
                    ds_spec = ds_spec.sel(lon=self.lon, lat=self.lat) #by LWF，关键点，这里选择范围即可，注意lat是上下翻转的
                s_lon = ds_spec['lon'].values
                s_lat = ds_spec['lat'].values
                self.target_spec_shape = (len(s_lon), len(s_lat))
        else:
            # NC: 找到任意一个小时文件取 lon/lat
            sample_file = None
            # 遍历年度目录，找第一天目录下的第一个 nc
            for ydir in sorted(self.nc_year_dirs):
                day_dirs = [d for d in os.listdir(ydir) if os.path.isdir(os.path.join(ydir, d))]
                day_dirs.sort()
                for d in day_dirs:
                    files = [f for f in os.listdir(os.path.join(ydir, d)) if f.endswith('.nc')]
                    files.sort()
                    if files:
                        sample_file = os.path.join(ydir, d, files[0])
                        break
                if sample_file:
                    break
            if not sample_file:
                raise FileNotFoundError("No NC spectrum files found.")
            with xr.open_dataset(sample_file) as ds_spec:
                if 'longitude' in ds_spec.coords: ds_spec = ds_spec.rename({'longitude': 'lon'})
                if 'latitude' in ds_spec.coords: ds_spec = ds_spec.rename({'latitude': 'lat'})
                if self._spatial_subset:
                    ds_spec = ds_spec.sel(lon=self.lon, lat=self.lat)
                s_lon = ds_spec['lon'].values
                s_lat = ds_spec['lat'].values
                self.target_spec_shape = (len(s_lon), len(s_lat))

        # Persist spectrum coords for downstream use
        self.spec_lon_full = s_lon
        self.spec_lat_full = s_lat

        # --- C. 【补全的逻辑】经度约定检查与转换 ---
        # 逻辑完全复刻 merge_ForcingsAndSpectra.py
        spec_lon_vals = s_lon
        forc_lon_vals = raw_lon

        target_is_360 = np.nanmax(spec_lon_vals) > 180.0
        forc_is_360 = np.nanmax(forc_lon_vals) > 180.0

        if forc_is_360 != target_is_360:
            print(f"  - Logic Mismatch detected: Spec(>180? {target_is_360}) vs Forcing(>180? {forc_is_360})")
            print("  - Converting Forcings Longitude to match Spectrum...")

            def convert_and_sort(ds):
                lon_key = 'lon' if 'lon' in ds.coords else 'longitude' if 'longitude' in ds.coords else None
                if lon_key is None:
                    raise KeyError("Dataset missing longitude coordinate")
                if target_is_360:
                    new_lon = np.mod(ds[lon_key], 360.0)
                else:
                    new_lon = ((ds[lon_key] + 180.0) % 360.0) - 180.0
                return ds.assign_coords({lon_key: new_lon}).sortby(lon_key)

            # 对 Wave 和 Wind 同时应用转换
            self.ds_wave = convert_and_sort(self.ds_wave)
            self.ds_wind = convert_and_sort(self.ds_wind)

            # 更新 raw_lon 用于后续计算
            lon_key_wave = 'lon' if 'lon' in self.ds_wave.coords else 'longitude'
            raw_lon = self.ds_wave[lon_key_wave].values
            print("  - Conversion complete.")
        else:
            print("  - Longitude conventions match.")

        # --- D. 计算交集 (基于 Wave 0.5度) ---
        lon_min = max(np.nanmin(raw_lon), np.nanmin(s_lon))
        lon_max = min(np.nanmax(raw_lon), np.nanmax(s_lon))
        lat_min = max(np.nanmin(raw_lat), np.nanmin(s_lat))
        lat_max = min(np.nanmax(raw_lat), np.nanmax(s_lat))

        if not (lon_min < lon_max and lat_min < lat_max):
            raise ValueError("Spatial grids do not overlap!")

        print(f"  - Overlap: Lon [{lon_min}, {lon_max}], Lat [{lat_min}, {lat_max}]")

        # Cache intersection bounds and aligned spectrum coordinates
        self.lon_min = lon_min
        self.lon_max = lon_max
        self.lat_min = lat_min
        self.lat_max = lat_max
        self.spec_lon_aligned = self.spec_lon_full[(self.spec_lon_full >= lon_min) & (self.spec_lon_full <= lon_max)]
        self.spec_lat_aligned = self.spec_lat_full[(self.spec_lat_full >= lat_min) & (self.spec_lat_full <= lat_max)]
        if self.spec_lon_aligned.size == 0:
            self.spec_lon_aligned = self.spec_lon_full
        if self.spec_lat_aligned.size == 0:
            self.spec_lat_aligned = self.spec_lat_full
        # Expose aligned coords for downstream (e.g., training env setup)
        self.spec_lon = self.spec_lon_aligned
        self.spec_lat = self.spec_lat_aligned
        if self.target_lon is not None:#HSM
            self.spec_lon = np.asarray(self.target_lon)
            self.spec_lat = np.asarray(self.target_lat)
            self.target_spec_shape = (len(self.spec_lon), len(self.spec_lat))

        # --- D. 生成切片 ---

        # 1. 针对 Spectrum GRIB
        self.s_lon_slice = self._make_slice(s_lon, lon_min, lon_max)
        self.s_lat_slice = self._make_slice(s_lat, lat_min, lat_max)

        # 2. 针对 ERA5 Wave (0.5度)
        self.w_lon_slice = self._make_slice(raw_lon, lon_min, lon_max)
        self.w_lat_slice = self._make_slice(raw_lat, lat_min, lat_max)

        # 3. 针对 ERA5 Wind (0.25度) - 关键步骤
        # Wind 的分辨率是 Wave 的2倍。
        # 我们利用 xarray 的 .sel(slice) 这里的数值选择特性，直接传数值范围即可！
        # xarray 会自动找到对应的 0.25度网格的索引范围。
        # 只要我们传入相同的 lat_min/max, lon_min/max，xarray 会选出大约 2倍数量的点。
        self.u_lon_slice = self._make_slice(self.ds_wind['longitude'].values, lon_min, lon_max)
        self.u_lat_slice = self._make_slice(self.ds_wind['latitude'].values, lat_min, lat_max)

    def _make_slice(self, coords, vmin, vmax):
        if coords.size >= 2 and coords[1] < coords[0]: # Descending
            return slice(vmax, vmin)
        return slice(vmin, vmax)

    def _get_spec_path(self, timestamp):
        """根据时间戳返回谱数据文件路径（支持 GRIB 与 NC）。"""
        if self.spec_mode == 'grib':
            key = timestamp.strftime('%Y-%m')
            if key not in self.grib_dir_map:
                return None
            day_str = str(timestamp.day)
            filename = f"era5_wave_spectra_{timestamp.year}_{timestamp.month:02d}_{day_str}.grib"
            return os.path.join(self.grib_dir_map[key], filename)
        else:
            # NC 结构：<nc_year_root>/<yyyymmdd>/wave_spectrum_{YYYY_MM_DD}_{HH}.nc
            year_dir = self._get_nc_year_root(timestamp.year)
            day_dir = os.path.join(year_dir, timestamp.strftime('%Y%m%d'))
            filename = f"wave_spectrum_{timestamp.strftime('%Y_%m_%d')}_{timestamp.strftime('%H')}.nc"
            path = os.path.join(day_dir, filename)
            return path if os.path.exists(path) else None

    def _get_nc_year_root(self, year):
        """从 nc 年度根目录列表中选出对应年份的根目录，或回退第一个。"""
        if not self.nc_year_dirs:
            return self.spectrum_root_dir
        if len(self.nc_year_dirs) == 1:
            return self.nc_year_dirs[0]
        target = f"wave_spectrum_nc_{year}"
        for ydir in self.nc_year_dirs:
            if os.path.basename(os.path.normpath(ydir)) == target:
                return ydir
        return self.nc_year_dirs[0]

    def _normalize_var(self, data, var_name):
        if not self.norm_factors: return data
        stats = self.norm_factors[var_name]
        return (data - stats['norm_mean']) / (stats['norm_std'] + 1e-6)

    def __getitem__(self, idx):
        global_idx = self.indices[idx]

        # =======================================================
        # Part 1: 读取 Spectrum (GRIB)
        # =======================================================
        spec_frames = []
        for i in range(self.lead_time + 1):
            ts = self.time_index[global_idx + i]
            path = self._get_spec_path(ts)

            # 默认填充 (防止文件缺失)
            # 假设 shape 是 (Lat, Lon, Dir, Freq)，稍后转置
            # 这里的 shape 最好在 init 里存一下，这里简化处理
            frame_val = None

            if path and os.path.exists(path):
                try:
                    if self.spec_mode == 'grib':
                        with xr.open_dataset(path, engine='cfgrib', backend_kwargs={'filter_by_keys': {'stepType': 'instant'}}) as ds:
                            if 'longitude' in ds.coords: ds = ds.rename({'longitude': 'lon'})
                            if 'latitude' in ds.coords: ds = ds.rename({'latitude': 'lat'})
                            ds_crop = ds.sel(lon=self.s_lon_slice, lat=self.s_lat_slice)
                            slice_data = ds_crop.sel(time=ts, method='nearest')
                            if self.target_lon is not None:#HSM
                                slice_data = 10.0 ** slice_data['d2fd']
                                slice_data = slice_data.interp(lon=self.target_lon, lat=self.target_lat, method="linear")
                                frame_val = slice_data.values
                            else:
                                frame_val = 10 ** slice_data['d2fd'].values
                    else:
                        with xr.open_dataset(path) as ds:
                            if 'longitude' in ds.coords: ds = ds.rename({'longitude': 'lon'})
                            if 'latitude' in ds.coords: ds = ds.rename({'latitude': 'lat'})
                            ds_crop = ds.sel(lon=self.s_lon_slice, lat=self.s_lat_slice)
                            # 单小时 nc 文件不含 time 维，直接取值
                            if self.target_lon is not None:#HSM
                                slice_data = 10.0 ** ds_crop['d2fd']
                                slice_data = slice_data.interp(lon=self.target_lon, lat=self.target_lat, method="linear")
                                frame_val = slice_data.values
                            else:
                                frame_val = 10 ** ds_crop['d2fd'].values
                except:
                    pass

            if frame_val is None:
                raise RuntimeError(f"Missing spectrum data for {ts}")
            spec_frames.append(frame_val)

        spec_seq = np.stack(spec_frames, axis=0) # [T, Lat, Lon, D, F]
        # Transpose: [T, Lat, Lon, D, F] -> [T, Lon, Lat, D, F]
        spec_seq = spec_seq.transpose(0,4,3,1,2)

        spec_input = spec_seq[0]    # [Lon, Lat, D, F]
        spec_label = spec_seq[1:]   # [Lead, Lon, Lat, D, F]

        # =======================================================
        # Part 2: 读取原始 ERA5 并复刻 process_source_data.py
        # =======================================================
        start_time = self.time_index[global_idx]
        end_time = self.time_index[global_idx + self.lead_time - 1]

        # A. 读取 Wave (0.5deg) -> Bathy
        # 对应 process_source_data: wmb = wave_ds.variables['wmb'][:]
        time_var = 'time' if 'time' in self.ds_wave.coords else 'valid_time'

        # A. 读取 Wave (0.5deg) -> Bathy
        # 使用动态的 time_var (也就是 'time')
        if self.ds_bathy is not None:  #shc
            bathy_lon_name = "longitude" if "longitude" in self.ds_bathy.coords else "lon"  #hsm
            bathy_lat_name = "latitude" if "latitude" in self.ds_bathy.coords else "lat"  #hsm
            bathy_2d = self.ds_bathy["depth"].sel(  #hsm
                **{bathy_lon_name: self.target_lon, bathy_lat_name: self.target_lat},  #shc
                method="nearest", tolerance=0.0250001,  #hsm
            ).transpose(bathy_lat_name, bathy_lon_name).values  #hsm
            bathy_raw = np.broadcast_to(bathy_2d, (self.lead_time,) + bathy_2d.shape).copy()  #hsm
        else:
            wave_subset = self.ds_wave['wmb'].sel(
                **{time_var: slice(start_time, end_time)}, # 动态参数解包
                longitude=self.w_lon_slice,
                latitude=self.w_lat_slice
            )
            if self.target_lon is not None:#HSM
                wave_subset = wave_subset.interp(longitude=self.target_lon, latitude=self.target_lat, method="linear")
            bathy_raw = wave_subset.values

        # B. 读取 Wind (0.25deg)
        # 风场文件大概率也是 'time'，这里同样使用 time_var
        wind_subset_u = self.ds_wind['u10'].sel(
            **{time_var: slice(start_time, end_time)},
            longitude=self.u_lon_slice,
            latitude=self.u_lat_slice
        )
        wind_subset_v = self.ds_wind['v10'].sel(
            **{time_var: slice(start_time, end_time)},
            longitude=self.u_lon_slice,
            latitude=self.u_lat_slice
        )
        if self.target_lon is not None:#HSM
            wind_subset_u = wind_subset_u.interp(longitude=self.target_lon, latitude=self.target_lat, method="linear")
            wind_subset_v = wind_subset_v.interp(longitude=self.target_lon, latitude=self.target_lat, method="linear")
        u_raw = wind_subset_u.values # [Time, Lat, Lon] (0.25deg)
        v_raw = wind_subset_v.values

        # === 复刻 process_source_data.py 的核心逻辑 ===

        # 1. 下采样 (Downsample)
        # "self.u_wind = self.u_wind[:, 0::2, 0::2]"
        # 注意：这里我们是在切片后的数据上操作。
        # 由于我们通过 .sel 切出的范围是基于地理坐标的，
        # 如果切片起始点对齐，那么 0::2 就是正确的。
        # 维度通常是 [Time, Lat, Lon]
        # 加密网格上 wave/wind 已插到同一分辨率，不再做 0.25→0.5 抽点
        if self.target_lon is not None:#HSM
            u_down = u_raw
            v_down = v_raw
        else:
            u_down = u_raw[:, ::2, ::2]
            v_down = v_raw[:, ::2, ::2]

        # 2. 检查维度一致性 (由于切片边界可能导致 shape 差 1)
        # 强行对齐到 bathy 的形状
        t_dim, lat_dim, lon_dim = bathy_raw.shape
        u_down = u_down[:, :lat_dim, :lon_dim]
        v_down = v_down[:, :lat_dim, :lon_dim]

        # 3. 转置 (Transpose)
        # process_source_data: .transpose(0, 2, 1) -> (Time, Lon, Lat)
        # 目前是 (Time, Lat, Lon)，所以执行转置
        bathy_trans = bathy_raw.transpose(0, 2, 1) # [Time, Lon, Lat]
        u_trans = u_down.transpose(0, 2, 1)
        v_trans = v_down.transpose(0, 2, 1)

        # 4. 生成 Mask & 填充 NaN
        # "mask_wmb = np.isnan(self.bathymetry)"
        # "mask_wind = np.isnan(self.u_wind)"
        # "self.mask = (mask_wmb | mask_wind)"
        mask_wmb = np.isnan(bathy_trans)
        mask_wind = np.isnan(u_trans)
        if self.ds_bathy is not None:  #shc
            mask_invalid = mask_wmb  # 0.05° 海陆掩膜由水深有效值推导 #hsm
        else:
            mask_invalid = (mask_wmb | mask_wind) # 1 = Invalid/Land

        # "self.bathymetry[self.mask] = 0"
        bathy_final = bathy_trans.copy()
        u_final = u_trans.copy()
        v_final = v_trans.copy()

        bathy_final[mask_invalid] = 0
        u_final[mask_invalid] = 0
        v_final[mask_invalid] = 0

        # 准备输出 Mask (Model 需要 1=Ocean, 0=Land)
        # mask_invalid: 1=Land
        mask_out = (~mask_invalid).astype(bool) # 1=Ocean
        mask_out_static = mask_out[0] # [Lon, Lat]

        # =======================================================
        # Part 3: 空间对齐检查 (Resize if necessary)
        # =======================================================
        # 检查 Spectrum [Lon, Lat] 和 Forcing [Lon, Lat] 是否完全一致
        if bathy_final.shape[1:] != spec_input.shape[0:2]:
            # 如果不一致（通常因为 Spectrum 和 ERA5 网格中心微小偏移导致切片 size 差一点）
            # 执行最近邻插值
            import scipy.ndimage
            target_shape = spec_input.shape[0:2] # (Lon, Lat)

            def resize_t(arr):
                zoom = (1, target_shape[0]/arr.shape[1], target_shape[1]/arr.shape[2])
                return scipy.ndimage.zoom(arr, zoom, order=0)

            bathy_final = resize_t(bathy_final)
            u_final = resize_t(u_final)
            v_final = resize_t(v_final)

            # Mask Resize
            zoom_mask = (target_shape[0]/mask_out_static.shape[0], target_shape[1]/mask_out_static.shape[1])
            mask_out_static = scipy.ndimage.zoom(mask_out_static.astype(float), zoom_mask, order=0).astype(bool)

        # =======================================================
        # Part 4: 归一化与输出
        # =======================================================
        if self.rescale_forcings:
            u_final = self._normalize_var(u_final, 'u_wind')
            v_final = self._normalize_var(v_final, 'v_wind')
            # bathy 通常保持物理量

        forcings = np.stack([bathy_final, u_final, v_final], axis=-1) # [T, Lon, Lat, 3]

        # Expand dims
        spec_input = np.expand_dims(spec_input, axis=0) # [1, Lon, Lat, D, F]
        mask_final = np.expand_dims(mask_out_static, axis=0)
        mask_final = np.expand_dims(mask_final, axis=-1) # [1, Lon, Lat, 1]

        # Sparse Mask
        if self.sparse_mask_ds:
            # 需要对齐读取 sparse mask，这里简略
            s_mask = mask_final.copy()
        else:
            s_mask = mask_final.copy()

        # =======================================================
        # Part 5: 获取时间戳 (Time Info) - 新增部分
        # =======================================================
        # 我们返回 t1 到 t_lead 的时间 (对应 spec_label)
        # 范围: [global_idx + 1, global_idx + lead_time + 1)
        ts_slice = self.time_index[global_idx + 1 : global_idx + self.lead_time + 1]
        # 转为字符串格式
        time_strs = [t.strftime('%Y-%m-%d %H:%M:%S') for t in ts_slice]

        swh_label = None
        if self.ds_alt is not None:
            lon_name = "longitude" if "longitude" in self.ds_alt.coords else "lon"
            lat_name = "latitude" if "latitude" in self.ds_alt.coords else "lat"
            time_name = "time" if "time" in self.ds_alt.coords else "valid_time"
            lat_coord = self.ds_alt[lat_name]
            lat_slice = slice(self.u_lat_slice.stop, self.u_lat_slice.start) if lat_coord.values[-1] > lat_coord.values[0] else self.u_lat_slice
            swh_label = (
                self.ds_alt["swh"]
                .sel(**{time_name: slice(start_time, end_time), lon_name: self.u_lon_slice, lat_name: lat_slice})
                .values
            )
            swh_label = swh_label.transpose(0, 2, 1)  # [Time, Lon, Lat]
            if swh_label.shape[1:] != spec_input.shape[1:3]:
                import scipy.ndimage
                target_shape = spec_input.shape[1:3]
                zoom = (1, target_shape[0] / swh_label.shape[1], target_shape[1] / swh_label.shape[2])
                swh_label = scipy.ndimage.zoom(swh_label, zoom, order=0)

        buoy_swh = None  #shc
        buoy_mask = None  #shc
        if self.ds_buoy is not None:  #shc
            buoy_lon_name = "longitude" if "longitude" in self.ds_buoy.coords else "lon"  #shc
            buoy_lat_name = "latitude" if "latitude" in self.ds_buoy.coords else "lat"  #shc
            buoy_time_name = "time" if "time" in self.ds_buoy.coords else "valid_time"  #shc
            buoy_times = pd.DatetimeIndex(ts_slice) + pd.DateOffset(years=3)  #shc!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!
            buoy_lons = np.mod(np.asarray(self.spec_lon), 360.0)  #shc
            buoy_lats = np.asarray(self.spec_lat)  #shc
            buoy_indexers = {  #shc
                buoy_time_name: buoy_times,  #shc
                buoy_lon_name: buoy_lons,  #shc
                buoy_lat_name: buoy_lats,  #shc
            }  #shc
            buoy_swh = self.ds_buoy["swh"].reindex(  #shc
                buoy_indexers  #shc
            ).transpose(buoy_time_name, buoy_lon_name, buoy_lat_name).values  #shc
            buoy_mask = self.ds_buoy["buoy_mask"].reindex(  #shc
                buoy_indexers, fill_value=0  #shc
            ).transpose(buoy_time_name, buoy_lon_name, buoy_lat_name).values.astype(bool)  #shc

        result = (
            torch.from_numpy(spec_input).float(),
            torch.from_numpy(forcings).float(),
            torch.from_numpy(bathy_final).float(),
            torch.from_numpy(spec_label).float(),
        )
        if swh_label is not None:
            result += (torch.from_numpy(swh_label).float(),)
        if buoy_swh is not None and buoy_mask is not None:  #shc
            result += (torch.from_numpy(buoy_swh).float(), torch.from_numpy(buoy_mask).bool())  #shc
        result += (
            torch.from_numpy(mask_final).bool(),
            torch.from_numpy(s_mask).bool(),
            time_strs,
        )
        return result



    def __len__(self):
        return len(self.indices)


class WaveInferDataset(Dataset):
    def __init__(
        self,
        spectrum_root_dir,
        wave_nc_path,
        wind_nc_path,
        indices,
        time_index,
        lead_time=1,
        rescale_forcings=False,
        norm_stats_path=None,
        sparse_mask_path=None,
        lon=None,
        lat=None,
        altimetry_nc_path=None,
        bathymetry_nc_path=None,  #hsm
        buoy_nc_path=None,  #shc
        target_dx=None,#HSM
    ):
        super().__init__()
        self.spectrum_root_dir = spectrum_root_dir
        self.indices = indices
        self.time_index = time_index
        self.lead_time = lead_time
        self.rescale_forcings = rescale_forcings
        self.sparse_mask_path = sparse_mask_path
        self.altimetry_nc_path = altimetry_nc_path
        self.bathymetry_nc_path = bathymetry_nc_path  #hsm
        self.buoy_nc_path = buoy_nc_path  #shc
        self.target_dx = float(target_dx) if target_dx is not None else None#HSM
        self.target_lon = None
        self.target_lat = None

        self._spatial_subset = lon is not None and lat is not None
        if self._spatial_subset:
            self.lon = slice(lon[0], lon[1])
            self.lat = slice(lat[0], lat[1])
            if self.target_dx is not None:#HSM
                dx = self.target_dx
                self.target_lon = np.linspace(lon[0], lon[1], int((lon[1] - lon[0]) / dx + 1))
                self.target_lat = np.linspace(lat[0], lat[1], int((lat[0] - lat[1]) / dx + 1)) #Max->Min, by LWF&HSM
        if bathymetry_nc_path and self.target_lon is None:  #shc
            raise ValueError("bathymetry_nc_path requires lon, lat and target_dx to define the target grid")  #shc

        # Lazy load ERA5 sources
        self.ds_wave = xr.open_dataset(wave_nc_path)
        self.ds_wind = xr.open_dataset(wind_nc_path)
        self.ds_bathy = xr.open_dataset(bathymetry_nc_path) if bathymetry_nc_path else None  #hsm
        if self.ds_bathy is not None and "depth" not in self.ds_bathy:  #shc
            raise KeyError("bathymetry_nc_path must contain a 'depth' variable")  #shc

        # Build spectrum dir map (auto-detect GRIB or NC)
        self.spec_mode, self.grib_dir_map, self.nc_year_dirs = self._detect_and_build_spec_map()

        # Normalization
        self.norm_factors = None
        if self.rescale_forcings and norm_stats_path:
            with open(norm_stats_path, 'r') as f:
                self.norm_factors = json.load(f)

        # Align grids
        self._align_spatial_grids()

        # Sparse mask optional
        self.sparse_mask_ds = None
        if self.sparse_mask_path:
            self.sparse_mask_ds = xr.open_dataset(self.sparse_mask_path)

        self.ds_alt = None
        if self.altimetry_nc_path:
            self.ds_alt = xr.open_dataset(self.altimetry_nc_path)
        self.ds_buoy = xr.open_dataset(buoy_nc_path) if buoy_nc_path else None  #shc

    def _detect_and_build_spec_map(self):
        root = self.spectrum_root_dir
        base = os.path.basename(os.path.normpath(root))
        # Direct NC year dir
        if base.startswith('wave_spectrum_nc_'):
            return 'nc', {}, [root]
        # Year dir with day folders
        try:
            day_dirs = [d for d in os.listdir(root) if os.path.isdir(os.path.join(root, d)) and len(d) == 8 and d.isdigit()]
            for d in day_dirs:
                p = os.path.join(root, d)
                if any(fn.endswith('.nc') for fn in os.listdir(p)):
                    return 'nc', {}, [root]
        except Exception:
            pass
        # Upper dir containing year dirs
        nc_year_dirs = []
        try:
            for name in os.listdir(root):
                if name.startswith('wave_spectrum_nc_') and os.path.isdir(os.path.join(root, name)):
                    nc_year_dirs.append(os.path.join(root, name))
        except Exception:
            pass
        if nc_year_dirs:
            return 'nc', {}, sorted(nc_year_dirs)
        # Fallback to GRIB monthly dir map (or direct monthly dir with .grib files)
        dir_map = {}
        found_grib_dir = False
        for r, dirs, files in os.walk(root):
            grib_files = [f for f in files if f.endswith('.grib')]
            if grib_files:
                for f in grib_files:
                    parts = f.split('_')
                    if len(parts) >= 5:
                        try:
                            y = int(parts[3]); m = int(parts[4])
                            key = f"{y}-{m:02d}"
                            dir_map[key] = r
                            found_grib_dir = True
                        except Exception:
                            continue
                if found_grib_dir:
                    break
            for d in dirs:
                if d.startswith('wave_spectrum_') and not d.startswith('wave_spectrum_nc_'):
                    try:
                        ps = d.split('_')
                        y = int(ps[-2]); m = int(ps[-1])
                        key = f"{y}-{m:02d}"
                        dir_map[key] = os.path.join(r, d)
                        found_grib_dir = True
                    except Exception:
                        continue
            if found_grib_dir:
                break
        return 'grib', dir_map, []

    def _align_spatial_grids(self):
        raw_lat = self.ds_wave['latitude'].values
        raw_lon = self.ds_wave['longitude'].values

        if self._spatial_subset:
            self._align_spatial_grids_with_subset(raw_lat, raw_lon)
            return

        # Probe one sample to get spectrum lon/lat (full overlap, no user bbox)
        if self.spec_mode == 'grib':
            sample_file = None
            for key in sorted(self.grib_dir_map.keys()):
                files = [f for f in os.listdir(self.grib_dir_map[key]) if f.endswith('.grib')]
                if files:
                    sample_file = os.path.join(self.grib_dir_map[key], files[0])
                    break
            if not sample_file:
                raise FileNotFoundError("No GRIB files found.")
            with xr.open_dataset(sample_file, engine='cfgrib', backend_kwargs={'filter_by_keys': {'stepType': 'instant'}}) as ds_spec:
                if 'longitude' in ds_spec.coords:
                    ds_spec = ds_spec.rename({'longitude': 'lon'})
                if 'latitude' in ds_spec.coords:
                    ds_spec = ds_spec.rename({'latitude': 'lat'})
                s_lon = ds_spec['lon'].values
                s_lat = ds_spec['lat'].values
                self.target_spec_shape = (len(s_lon), len(s_lat))
        else:
            sample_file = None
            for ydir in sorted(self.nc_year_dirs):
                day_dirs = [d for d in os.listdir(ydir) if os.path.isdir(os.path.join(ydir, d))]
                day_dirs.sort()
                for d in day_dirs:
                    files = [f for f in os.listdir(os.path.join(ydir, d)) if f.endswith('.nc')]
                    files.sort()
                    if files:
                        sample_file = os.path.join(ydir, d, files[0])
                        break
                if sample_file:
                    break
            if not sample_file:
                raise FileNotFoundError("No NC spectrum files found.")
            with xr.open_dataset(sample_file) as ds_spec:
                if 'longitude' in ds_spec.coords:
                    ds_spec = ds_spec.rename({'longitude': 'lon'})
                if 'latitude' in ds_spec.coords:
                    ds_spec = ds_spec.rename({'latitude': 'lat'})
                s_lon = ds_spec['lon'].values
                s_lat = ds_spec['lat'].values
                self.target_spec_shape = (len(s_lon), len(s_lat))
        self.spec_lon = s_lon
        self.spec_lat = s_lat

        lon_min = max(np.nanmin(raw_lon), np.nanmin(s_lon))
        lon_max = min(np.nanmax(raw_lon), np.nanmax(s_lon))
        lat_min = max(np.nanmin(raw_lat), np.nanmin(s_lat))
        lat_max = min(np.nanmax(raw_lat), np.nanmax(s_lat))
        if not (lon_min < lon_max and lat_min < lat_max):
            raise ValueError("Spatial grids do not overlap!")

        self.s_lon_slice = self._make_slice(s_lon, lon_min, lon_max)
        self.s_lat_slice = self._make_slice(s_lat, lat_min, lat_max)
        self.w_lon_slice = self._make_slice(raw_lon, lon_min, lon_max)
        self.w_lat_slice = self._make_slice(raw_lat, lat_min, lat_max)
        self.u_lon_slice = self._make_slice(self.ds_wind['longitude'].values, lon_min, lon_max)
        self.u_lat_slice = self._make_slice(self.ds_wind['latitude'].values, lat_min, lat_max)
        if self.target_lon is not None:#HSM
            self.spec_lon = np.asarray(self.target_lon)
            self.spec_lat = np.asarray(self.target_lat)
            self.target_spec_shape = (len(self.spec_lon), len(self.spec_lat))

    def _align_spatial_grids_with_subset(self, raw_lat, raw_lon):
        """Match WaveSequenceDataset: user lon/lat slices + ERA5/spectrum overlap + aligned spec_lon/spec_lat."""
        if self.spec_mode == 'grib':
            sample_file = None
            for key in sorted(self.grib_dir_map.keys()):
                files = [f for f in os.listdir(self.grib_dir_map[key]) if f.endswith('.grib')]
                if files:
                    sample_file = os.path.join(self.grib_dir_map[key], files[0])
                    break
            if not sample_file:
                raise FileNotFoundError("No GRIB files found.")
            with xr.open_dataset(sample_file, engine='cfgrib', backend_kwargs={'filter_by_keys': {'stepType': 'instant'}}) as ds_spec:
                if 'longitude' in ds_spec.coords:
                    ds_spec = ds_spec.rename({'longitude': 'lon'})
                if 'latitude' in ds_spec.coords:
                    ds_spec = ds_spec.rename({'latitude': 'lat'})
                ds_spec = ds_spec.sel(lon=self.lon, lat=self.lat)
                s_lon = ds_spec['lon'].values
                s_lat = ds_spec['lat'].values
                self.target_spec_shape = (len(s_lon), len(s_lat))
        else:
            sample_file = None
            for ydir in sorted(self.nc_year_dirs):
                day_dirs = [d for d in os.listdir(ydir) if os.path.isdir(os.path.join(ydir, d))]
                day_dirs.sort()
                for d in day_dirs:
                    files = [f for f in os.listdir(os.path.join(ydir, d)) if f.endswith('.nc')]
                    files.sort()
                    if files:
                        sample_file = os.path.join(ydir, d, files[0])
                        break
                if sample_file:
                    break
            if not sample_file:
                raise FileNotFoundError("No NC spectrum files found.")
            with xr.open_dataset(sample_file) as ds_spec:
                if 'longitude' in ds_spec.coords:
                    ds_spec = ds_spec.rename({'longitude': 'lon'})
                if 'latitude' in ds_spec.coords:
                    ds_spec = ds_spec.rename({'latitude': 'lat'})
                s_lon = ds_spec['lon'].values
                s_lat = ds_spec['lat'].values
                self.target_spec_shape = (len(s_lon), len(s_lat))

        self.spec_lon_full = s_lon
        self.spec_lat_full = s_lat

        spec_lon_vals = s_lon
        forc_lon_vals = raw_lon
        target_is_360 = np.nanmax(spec_lon_vals) > 180.0
        forc_is_360 = np.nanmax(forc_lon_vals) > 180.0

        if forc_is_360 != target_is_360:

            def convert_and_sort(ds):
                lon_key = 'lon' if 'lon' in ds.coords else 'longitude' if 'longitude' in ds.coords else None
                if lon_key is None:
                    raise KeyError("Dataset missing longitude coordinate")
                if target_is_360:
                    new_lon = np.mod(ds[lon_key], 360.0)
                else:
                    new_lon = ((ds[lon_key] + 180.0) % 360.0) - 180.0
                return ds.assign_coords({lon_key: new_lon}).sortby(lon_key)

            self.ds_wave = convert_and_sort(self.ds_wave)
            self.ds_wind = convert_and_sort(self.ds_wind)
            lon_key_wave = 'lon' if 'lon' in self.ds_wave.coords else 'longitude'
            raw_lon = self.ds_wave[lon_key_wave].values

        lon_min = max(np.nanmin(raw_lon), np.nanmin(s_lon))
        lon_max = min(np.nanmax(raw_lon), np.nanmax(s_lon))
        lat_min = max(np.nanmin(raw_lat), np.nanmin(s_lat))
        lat_max = min(np.nanmax(raw_lat), np.nanmax(s_lat))
        if not (lon_min < lon_max and lat_min < lat_max):
            raise ValueError("Spatial grids do not overlap!")

        self.spec_lon_aligned = self.spec_lon_full[(self.spec_lon_full >= lon_min) & (self.spec_lon_full <= lon_max)]
        self.spec_lat_aligned = self.spec_lat_full[(self.spec_lat_full >= lat_min) & (self.spec_lat_full <= lat_max)]
        if self.spec_lon_aligned.size == 0:
            self.spec_lon_aligned = self.spec_lon_full
        if self.spec_lat_aligned.size == 0:
            self.spec_lat_aligned = self.spec_lat_full
        self.spec_lon = self.spec_lon_aligned
        self.spec_lat = self.spec_lat_aligned

        self.s_lon_slice = self._make_slice(s_lon, lon_min, lon_max)
        self.s_lat_slice = self._make_slice(s_lat, lat_min, lat_max)
        self.w_lon_slice = self._make_slice(raw_lon, lon_min, lon_max)
        self.w_lat_slice = self._make_slice(raw_lat, lat_min, lat_max)
        self.u_lon_slice = self._make_slice(self.ds_wind['longitude'].values, lon_min, lon_max)
        self.u_lat_slice = self._make_slice(self.ds_wind['latitude'].values, lat_min, lat_max)
        if self.target_lon is not None:#HSM
            self.spec_lon = np.asarray(self.target_lon)
            self.spec_lat = np.asarray(self.target_lat)
            self.target_spec_shape = (len(self.spec_lon), len(self.spec_lat))

    def _make_slice(self, coords, vmin, vmax):
        if coords.size >= 2 and coords[1] < coords[0]:
            return slice(vmax, vmin)
        return slice(vmin, vmax)

    def _get_spec_path(self, timestamp):
        if self.spec_mode == 'grib':
            key = timestamp.strftime('%Y-%m')
            if key not in self.grib_dir_map:
                return None
            day_str = str(timestamp.day)
            filename = f"era5_wave_spectra_{timestamp.year}_{timestamp.month:02d}_{day_str}.grib"
            return os.path.join(self.grib_dir_map[key], filename)
        else:
            year_dir = self._get_nc_year_root(timestamp.year)
            day_dir = os.path.join(year_dir, timestamp.strftime('%Y%m%d'))
            filename = f"wave_spectrum_{timestamp.strftime('%Y_%m_%d')}_{timestamp.strftime('%H')}.nc"
            path = os.path.join(day_dir, filename)
            return path if os.path.exists(path) else None

    def _get_nc_year_root(self, year):
        if not self.nc_year_dirs:
            return self.spectrum_root_dir
        if len(self.nc_year_dirs) == 1:
            return self.nc_year_dirs[0]
        target = f"wave_spectrum_nc_{year}"
        for ydir in self.nc_year_dirs:
            if os.path.basename(os.path.normpath(ydir)) == target:
                return ydir
        return self.nc_year_dirs[0]

    def _normalize_var(self, data, var_name):
        if not self.norm_factors:
            return data
        stats = self.norm_factors[var_name]
        return (data - stats['norm_mean']) / (stats['norm_std'] + 1e-6)

    def __getitem__(self, idx):
        global_idx = self.indices[idx]

        # Spectrum sequence from GRIB
        spec_frames = []
        for i in range(self.lead_time + 1):
            ts = self.time_index[global_idx + i]
            path = self._get_spec_path(ts)
            frame_val = None
            if path and os.path.exists(path):
                try:
                    if self.spec_mode == 'grib':
                        with xr.open_dataset(path, engine='cfgrib', backend_kwargs={'filter_by_keys': {'stepType': 'instant'}}) as ds:
                            if 'longitude' in ds.coords:
                                ds = ds.rename({'longitude': 'lon'})
                            if 'latitude' in ds.coords:
                                ds = ds.rename({'latitude': 'lat'})
                            ds_crop = ds.sel(lon=self.s_lon_slice, lat=self.s_lat_slice)
                            slice_data = ds_crop.sel(time=ts, method='nearest')
                            if self.target_lon is not None:#HSM
                                slice_data = 10.0 ** slice_data['d2fd']
                                slice_data = slice_data.interp(lon=self.target_lon, lat=self.target_lat, method="linear")
                                frame_val = slice_data.values
                            else:
                                frame_val = 10 ** slice_data['d2fd'].values
                    else:
                        with xr.open_dataset(path) as ds:
                            if 'longitude' in ds.coords:
                                ds = ds.rename({'longitude': 'lon'})
                            if 'latitude' in ds.coords:
                                ds = ds.rename({'latitude': 'lat'})
                            ds_crop = ds.sel(lon=self.s_lon_slice, lat=self.s_lat_slice)
                            if self.target_lon is not None:#HSM
                                slice_data = 10.0 ** ds_crop['d2fd']
                                slice_data = slice_data.interp(lon=self.target_lon, lat=self.target_lat, method="linear")
                                frame_val = slice_data.values
                            else:
                                frame_val = 10 ** ds_crop['d2fd'].values
                except Exception as e:
                    raise RuntimeError(f"Error reading spectrum data for {ts} from {path}: {e}")
            if frame_val is None:
                raise RuntimeError(f"Missing spectrum data for {ts}")
            spec_frames.append(frame_val)

        spec_seq = np.stack(spec_frames, axis=0)
        spec_seq = spec_seq.transpose(0, 4, 3, 1, 2)  # [T, Lon, Lat, D, F]
        spec_input = spec_seq[0]
        spec_label = spec_seq[1:]

        # ERA5 forcings
        start_time = self.time_index[global_idx]
        end_time = self.time_index[global_idx + self.lead_time - 1]
        time_var = 'time' if 'time' in self.ds_wave.coords else 'valid_time'
        if self.ds_bathy is not None:  #shc
            bathy_lon_name = "longitude" if "longitude" in self.ds_bathy.coords else "lon"  #hsm
            bathy_lat_name = "latitude" if "latitude" in self.ds_bathy.coords else "lat"  #hsm
            bathy_2d = self.ds_bathy["depth"].sel(  #hsm
                **{bathy_lon_name: self.target_lon, bathy_lat_name: self.target_lat},  #shc
                method="nearest", tolerance=0.0250001,  #hsm
            ).transpose(bathy_lat_name, bathy_lon_name).values  #hsm
            bathy_raw = np.broadcast_to(bathy_2d, (self.lead_time,) + bathy_2d.shape).copy()  #hsm
        else:
            wave_subset = self.ds_wave['wmb'].sel(
                **{time_var: slice(start_time, end_time)},
                longitude=self.w_lon_slice,
                latitude=self.w_lat_slice,
            )
            if self.target_lon is not None:#HSM
                wave_subset = wave_subset.interp(longitude=self.target_lon, latitude=self.target_lat, method="linear")
            bathy_raw = wave_subset.values
        wind_subset_u = self.ds_wind['u10'].sel(
            **{time_var: slice(start_time, end_time)},
            longitude=self.u_lon_slice,
            latitude=self.u_lat_slice,
        )
        wind_subset_v = self.ds_wind['v10'].sel(
            **{time_var: slice(start_time, end_time)},
            longitude=self.u_lon_slice,
            latitude=self.u_lat_slice,
        )
        if self.target_lon is not None:#HSM
            wind_subset_u = wind_subset_u.interp(longitude=self.target_lon, latitude=self.target_lat, method="linear")
            wind_subset_v = wind_subset_v.interp(longitude=self.target_lon, latitude=self.target_lat, method="linear")
        u_raw = wind_subset_u.values
        v_raw = wind_subset_v.values

        # Downsample wind to 0.5 deg grid and align (skipped on dense target grid)
        if self.target_lon is not None:#HSM
            u_down = u_raw
            v_down = v_raw
        else:
            u_down = u_raw[:, ::2, ::2]
            v_down = v_raw[:, ::2, ::2]
        t_dim, lat_dim, lon_dim = bathy_raw.shape
        u_down = u_down[:, :lat_dim, :lon_dim]
        v_down = v_down[:, :lat_dim, :lon_dim]
        bathy_trans = bathy_raw.transpose(0, 2, 1)
        u_trans = u_down.transpose(0, 2, 1)
        v_trans = v_down.transpose(0, 2, 1)

        # Mask invalid and fill
        mask_wmb = np.isnan(bathy_trans)
        mask_wind = np.isnan(u_trans)
        if self.ds_bathy is not None:  #shc
            mask_invalid = mask_wmb  # 0.05° 海陆掩膜由水深有效值推导 #hsm
        else:
            mask_invalid = (mask_wmb | mask_wind)
        bathy_final = bathy_trans.copy()
        u_final = u_trans.copy()
        v_final = v_trans.copy()
        bathy_final[mask_invalid] = 0
        u_final[mask_invalid] = 0
        v_final[mask_invalid] = 0
        mask_out = (~mask_invalid).astype(bool)
        mask_out_static = mask_out[0]

        # Resize to spectrum grid if needed
        if bathy_final.shape[1:] != spec_input.shape[0:2]:
            import scipy.ndimage
            target_shape = spec_input.shape[0:2]
            def resize_t(arr):
                zoom = (1, target_shape[0]/arr.shape[1], target_shape[1]/arr.shape[2])
                return scipy.ndimage.zoom(arr, zoom, order=0)
            bathy_final = resize_t(bathy_final)
            u_final = resize_t(u_final)
            v_final = resize_t(v_final)
            zoom_mask = (target_shape[0]/mask_out_static.shape[0], target_shape[1]/mask_out_static.shape[1])
            mask_out_static = scipy.ndimage.zoom(mask_out_static.astype(float), zoom_mask, order=0).astype(bool)

        # Normalize winds optionally
        if self.rescale_forcings:
            u_final = self._normalize_var(u_final, 'u_wind')
            v_final = self._normalize_var(v_final, 'v_wind')

        forcings = np.stack([bathy_final, u_final, v_final], axis=-1)  # [T, Lon, Lat, 3]

        # Expand dims for inference compatibility
        spec_input = np.expand_dims(spec_input, axis=0)  # [1, Lon, Lat, D, F]
        mask_final = np.expand_dims(mask_out_static, axis=0)
        mask_final = np.expand_dims(mask_final, axis=-1)  # [1, Lon, Lat, 1]

        # Sparse mask placeholder
        if self.sparse_mask_ds:
            s_mask = mask_final.copy()
        else:
            s_mask = mask_final.copy()

        # Time strings for t1..tL
        ts_slice = self.time_index[global_idx + 1 : global_idx + self.lead_time + 1]
        time_strs = [t.strftime('%Y-%m-%d %H:%M:%S') for t in ts_slice]

        swh_alt = None
        if self.ds_alt is not None:
            lat_coord = self.ds_alt["latitude"] if "latitude" in self.ds_alt.coords else self.ds_alt["lat"]
            if lat_coord.values[-1] > lat_coord.values[0]:
                lat_slice = slice(self.u_lat_slice.stop, self.u_lat_slice.start)
            else:
                lat_slice = self.u_lat_slice
            lon_nm = "longitude" if "longitude" in self.ds_alt.coords else "lon"
            lat_nm = "latitude" if "latitude" in self.ds_alt.coords else "lat"
            tv = "time" if "time" in self.ds_alt.coords else "valid_time"
            swh_alt = (
                self.ds_alt["swh"]
                .sel(
                    **{
                        tv: slice(start_time, end_time),
                        lon_nm: self.u_lon_slice,
                        lat_nm: lat_slice,
                    }
                )
                .values
            )
            swh_alt = swh_alt.transpose(0, 2, 1)
            if swh_alt.shape[1:] != spec_input.shape[1:3]:
                import scipy.ndimage
                target_shape = spec_input.shape[1:3]
                zoom = (1, target_shape[0] / swh_alt.shape[1], target_shape[1] / swh_alt.shape[2])
                swh_alt = scipy.ndimage.zoom(swh_alt, zoom, order=0)

        buoy_swh = None  #shc
        buoy_mask = None  #shc
        if self.ds_buoy is not None:  #shc
            buoy_lon_name = "longitude" if "longitude" in self.ds_buoy.coords else "lon"  #shc
            buoy_lat_name = "latitude" if "latitude" in self.ds_buoy.coords else "lat"  #shc
            buoy_time_name = "time" if "time" in self.ds_buoy.coords else "valid_time"  #shc
            buoy_times = pd.DatetimeIndex(ts_slice) + pd.DateOffset(years=3)  #shc
            buoy_lons = np.mod(np.asarray(self.spec_lon), 360.0)  #shc
            buoy_lats = np.asarray(self.spec_lat)  #shc
            buoy_indexers = {  #shc
                buoy_time_name: buoy_times,  #shc
                buoy_lon_name: buoy_lons,  #shc
                buoy_lat_name: buoy_lats,  #shc
            }  #shc
            buoy_swh = self.ds_buoy["swh"].reindex(  #shc
                buoy_indexers  #shc
            ).transpose(buoy_time_name, buoy_lon_name, buoy_lat_name).values  #shc
            buoy_mask = self.ds_buoy["buoy_mask"].reindex(  #shc
                buoy_indexers, fill_value=0  #shc
            ).transpose(buoy_time_name, buoy_lon_name, buoy_lat_name).values.astype(bool)  #shc

        core = (
            torch.from_numpy(np.nan_to_num(spec_input)).float(),
            torch.from_numpy(forcings[0:self.lead_time]).float(),
            torch.from_numpy(bathy_final).float(),
            torch.from_numpy(np.nan_to_num(spec_label)).float(),
        )
        if swh_alt is not None:
            core += (torch.from_numpy(swh_alt).float(),)
        if buoy_swh is not None and buoy_mask is not None:  #shc
            core += (torch.from_numpy(buoy_swh).float(), torch.from_numpy(buoy_mask).bool())  #shc
        core += (
            torch.from_numpy(mask_final).bool(),
            torch.from_numpy(s_mask).bool(),
            time_strs,
        )
        return core

    def __len__(self):
        return len(self.indices)


class MultiRegionWaveSequenceDataset(Dataset):
    """Wrap multiple regions and expose a unified, shuffled view.

    Allows heterogeneous lon/lat grids; callers must handle per-region shells.
    """

    def __init__(
        self,
        spectrum_root_dirs: dict,
        wave_nc_path: str,
        wind_nc_path: str,
        indices,
        time_index,
        lead_time: int = 1,
        rescale_forcings: bool = False,
        norm_stats_path: str | None = None,
        sparse_mask_path: str | None = None,
        region_order: list[str] | None = None,
        target_dx=None,#HSM
    ) -> None:
        super().__init__()
        if not spectrum_root_dirs:
            raise ValueError("spectrum_root_dirs must be a non-empty dict: region -> path")

        self.region_names = list(region_order) if region_order else sorted(spectrum_root_dirs.keys())
        self.region_to_idx = {name: i for i, name in enumerate(self.region_names)}

        self.datasets: dict[str, WaveSequenceDataset] = {}
        self.region_lon_map: dict[str, np.ndarray] = {}
        self.region_lat_map: dict[str, np.ndarray] = {}
        for name in self.region_names:
            if name not in spectrum_root_dirs:
                raise ValueError(f"Region '{name}' missing in spectrum_root_dirs")
            ds = WaveSequenceDataset(
                spectrum_root_dir=spectrum_root_dirs[name],
                wave_nc_path=wave_nc_path,
                wind_nc_path=wind_nc_path,
                indices=indices,
                time_index=time_index,
                lead_time=lead_time,
                rescale_forcings=rescale_forcings,
                norm_stats_path=norm_stats_path,
                sparse_mask_path=sparse_mask_path,
                target_dx=target_dx,
            )
            self.datasets[name] = ds
            self.region_lon_map[name] = np.asarray(ds.spec_lon)
            self.region_lat_map[name] = np.asarray(ds.spec_lat)

        # Flatten (region, local_idx) pairs for a unified sampler
        self.samples: list[tuple[str, int]] = []
        for name in self.region_names:
            region_len = len(self.datasets[name])
            self.samples.extend([(name, i) for i in range(region_len)])

        # Expose first-region coords for backward compatibility
        first_region = self.region_names[0]
        self.spec_lon = self.region_lon_map[first_region]
        self.spec_lat = self.region_lat_map[first_region]

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, idx):
        region_name, local_idx = self.samples[idx]
        ds = self.datasets[region_name]
        sample = ds[local_idx]
        region_id = self.region_to_idx[region_name]
        return (
            sample[0],  # spec_input
            sample[1],  # forcings
            sample[2],  # bathy
            sample[3],  # spec_label
            sample[4],  # mask
            sample[5],  # sparse_mask
            region_id,
            sample[6],  # time_strs
        )


# ===========================================================================
# StepWiseDataProvider — 逐时间步数据供给器（用于 E2E 流式推理）
# ===========================================================================

class StepWiseDataProvider:
    """为 E2E 逐时间步推理提供单步数据。

    复用 WaveInferDataset 中已验证的空间对齐、谱文件读取和 ERA5 强迫场
    处理逻辑，但不继承 torch Dataset——仅暴露两个高层方法：
      * load_initial_spectrum(timestamp) → Tensor [1, W, H, D, F]
      * load_step_data(timestamp)        → dict  (forcings / bathy / spec_label / mask)

    Parameters
    ----------
    spectrum_root_dir : str
        谱数据根目录（GRIB 月度结构 或 NC 日/小时结构）。
    wave_nc_path : str
        ERA5 Wave NC (0.5 deg) 路径。
    wind_nc_path : str
        ERA5 Wind NC (0.25 deg) 路径。
    rescale_forcings : bool
        是否对风场做归一化。
    norm_stats_path : str | None
        归一化统计文件路径。
    """

    def __init__(
        self,
        spectrum_root_dir: str,
        wave_nc_path: str,
        wind_nc_path: str,
        rescale_forcings: bool = False,
        norm_stats_path: str | None = None,
        lon=None,
        lat=None,
        target_dx=None,#HSM
        bathymetry_nc_path=None,  #hsm
    ):
        self.spectrum_root_dir = spectrum_root_dir
        self.rescale_forcings = rescale_forcings
        self.bathymetry_nc_path = bathymetry_nc_path  #hsm
        self.target_dx = float(target_dx) if target_dx is not None else None#HSM
        self.target_lon = None
        self.target_lat = None
        self._spatial_subset = lon is not None and lat is not None
        if self._spatial_subset:
            self.lon = slice(lon[0], lon[1])
            self.lat = slice(lat[0], lat[1])
            if self.target_dx is not None:#HSM
                dx = self.target_dx
                self.target_lon = np.linspace(lon[0], lon[1], int((lon[1] - lon[0]) / dx + 1))
                self.target_lat = np.linspace(lat[1], lat[0], int((lat[0] - lat[1]) / dx + 1))
        if bathymetry_nc_path and self.target_lon is None:  #shc
            raise ValueError("bathymetry_nc_path requires lon, lat and target_dx to define the target grid")  #shc

        # Lazy-open ERA5 sources
        self.ds_wave = xr.open_dataset(wave_nc_path)
        self.ds_wind = xr.open_dataset(wind_nc_path)
        self.ds_bathy = xr.open_dataset(bathymetry_nc_path) if bathymetry_nc_path else None  #hsm
        if self.ds_bathy is not None and "depth" not in self.ds_bathy:  #shc
            raise KeyError("bathymetry_nc_path must contain a 'depth' variable")  #shc

        # Build spectrum dir map (auto-detect GRIB / NC)
        self.spec_mode, self.grib_dir_map, self.nc_year_dirs = self._detect_and_build_spec_map()

        # Normalization
        self.norm_factors = None
        if self.rescale_forcings and norm_stats_path:
            with open(norm_stats_path, 'r') as f:
                self.norm_factors = json.load(f)

        # Spatial alignment (sets self.spec_lon, self.spec_lat, slices, etc.)
        self._align_spatial_grids()

        # Determine ERA5 time coordinate name once
        self._time_var = 'time' if 'time' in self.ds_wave.coords else 'valid_time'

    # ------------------------------------------------------------------
    # 以下私有方法直接复用 WaveInferDataset 中的同名逻辑
    # ------------------------------------------------------------------

    def _detect_and_build_spec_map(self):
        root = self.spectrum_root_dir
        base = os.path.basename(os.path.normpath(root))
        if base.startswith('wave_spectrum_nc_'):
            return 'nc', {}, [root]
        try:
            day_dirs = [d for d in os.listdir(root)
                        if os.path.isdir(os.path.join(root, d)) and len(d) == 8 and d.isdigit()]
            for d in day_dirs:
                p = os.path.join(root, d)
                if any(fn.endswith('.nc') for fn in os.listdir(p)):
                    return 'nc', {}, [root]
        except Exception:
            pass
        nc_year_dirs = []
        try:
            for name in os.listdir(root):
                if name.startswith('wave_spectrum_nc_') and os.path.isdir(os.path.join(root, name)):
                    nc_year_dirs.append(os.path.join(root, name))
        except Exception:
            pass
        if nc_year_dirs:
            return 'nc', {}, sorted(nc_year_dirs)
        dir_map = {}
        found_grib_dir = False
        for r, dirs, files in os.walk(root):
            grib_files = [f for f in files if f.endswith('.grib')]
            if grib_files:
                for f in grib_files:
                    parts = f.split('_')
                    if len(parts) >= 5:
                        try:
                            y = int(parts[3]); m = int(parts[4])
                            key = f"{y}-{m:02d}"
                            dir_map[key] = r
                            found_grib_dir = True
                        except Exception:
                            continue
                if found_grib_dir:
                    break
            for d in dirs:
                if d.startswith('wave_spectrum_') and not d.startswith('wave_spectrum_nc_'):
                    try:
                        ps = d.split('_')
                        y = int(ps[-2]); m = int(ps[-1])
                        key = f"{y}-{m:02d}"
                        dir_map[key] = os.path.join(r, d)
                        found_grib_dir = True
                    except Exception:
                        continue
            if found_grib_dir:
                break
        return 'grib', dir_map, []

    def _align_spatial_grids(self):
        raw_lat = self.ds_wave['latitude'].values
        raw_lon = self.ds_wave['longitude'].values

        if self.spec_mode == 'grib':
            sample_file = None
            for key in sorted(self.grib_dir_map.keys()):
                files = [f for f in os.listdir(self.grib_dir_map[key]) if f.endswith('.grib')]
                if files:
                    sample_file = os.path.join(self.grib_dir_map[key], files[0])
                    break
            if not sample_file:
                raise FileNotFoundError("No GRIB files found.")
            with xr.open_dataset(sample_file, engine='cfgrib',
                                 backend_kwargs={'filter_by_keys': {'stepType': 'instant'}}) as ds_spec:
                if 'longitude' in ds_spec.coords:
                    ds_spec = ds_spec.rename({'longitude': 'lon'})
                if 'latitude' in ds_spec.coords:
                    ds_spec = ds_spec.rename({'latitude': 'lat'})
                if self._spatial_subset:
                    ds_spec = ds_spec.sel(lon=self.lon, lat=self.lat)
                s_lon = ds_spec['lon'].values
                s_lat = ds_spec['lat'].values
                self.target_spec_shape = (len(s_lon), len(s_lat))
        else:
            sample_file = None
            for ydir in sorted(self.nc_year_dirs):
                day_dirs = sorted([d for d in os.listdir(ydir) if os.path.isdir(os.path.join(ydir, d))])
                for d in day_dirs:
                    files = sorted([f for f in os.listdir(os.path.join(ydir, d)) if f.endswith('.nc')])
                    if files:
                        sample_file = os.path.join(ydir, d, files[0])
                        break
                if sample_file:
                    break
            if not sample_file:
                raise FileNotFoundError("No NC spectrum files found.")
            with xr.open_dataset(sample_file) as ds_spec:
                if 'longitude' in ds_spec.coords:
                    ds_spec = ds_spec.rename({'longitude': 'lon'})
                if 'latitude' in ds_spec.coords:
                    ds_spec = ds_spec.rename({'latitude': 'lat'})
                if self._spatial_subset:
                    ds_spec = ds_spec.sel(lon=self.lon, lat=self.lat)
                s_lon = ds_spec['lon'].values
                s_lat = ds_spec['lat'].values
                self.target_spec_shape = (len(s_lon), len(s_lat))

        self.spec_lon = s_lon
        self.spec_lat = s_lat

        # Longitude convention check
        spec_lon_vals = s_lon
        forc_lon_vals = raw_lon
        target_is_360 = np.nanmax(spec_lon_vals) > 180.0
        forc_is_360 = np.nanmax(forc_lon_vals) > 180.0
        # (Convention conversion masked — see WaveInferDataset)

        # Intersection
        lon_min = max(np.nanmin(raw_lon), np.nanmin(s_lon))
        lon_max = min(np.nanmax(raw_lon), np.nanmax(s_lon))
        lat_min = max(np.nanmin(raw_lat), np.nanmin(s_lat))
        lat_max = min(np.nanmax(raw_lat), np.nanmax(s_lat))
        if not (lon_min < lon_max and lat_min < lat_max):
            raise ValueError("Spatial grids do not overlap!")

        # Slices
        self.s_lon_slice = self._make_slice(s_lon, lon_min, lon_max)
        self.s_lat_slice = self._make_slice(s_lat, lat_min, lat_max)
        self.w_lon_slice = self._make_slice(raw_lon, lon_min, lon_max)
        self.w_lat_slice = self._make_slice(raw_lat, lat_min, lat_max)
        self.u_lon_slice = self._make_slice(self.ds_wind['longitude'].values, lon_min, lon_max)
        self.u_lat_slice = self._make_slice(self.ds_wind['latitude'].values, lat_min, lat_max)
        if self.target_lon is not None:#HSM
            self.spec_lon = np.asarray(self.target_lon)
            self.spec_lat = np.asarray(self.target_lat)
            self.target_spec_shape = (len(self.spec_lon), len(self.spec_lat))

    def _make_slice(self, coords, vmin, vmax):
        if coords.size >= 2 and coords[1] < coords[0]:
            return slice(vmax, vmin)
        return slice(vmin, vmax)

    def _get_spec_path(self, timestamp):
        if self.spec_mode == 'grib':
            key = timestamp.strftime('%Y-%m')
            if key not in self.grib_dir_map:
                return None
            day_str = str(timestamp.day)
            filename = f"era5_wave_spectra_{timestamp.year}_{timestamp.month:02d}_{day_str}.grib"
            return os.path.join(self.grib_dir_map[key], filename)
        else:
            year_dir = self._get_nc_year_root(timestamp.year)
            day_dir = os.path.join(year_dir, timestamp.strftime('%Y%m%d'))
            filename = f"wave_spectrum_{timestamp.strftime('%Y_%m_%d')}_{timestamp.strftime('%H')}.nc"
            path = os.path.join(day_dir, filename)
            return path if os.path.exists(path) else None

    def _get_nc_year_root(self, year):
        if not self.nc_year_dirs:
            return self.spectrum_root_dir
        if len(self.nc_year_dirs) == 1:
            return self.nc_year_dirs[0]
        target = f"wave_spectrum_nc_{year}"
        for ydir in self.nc_year_dirs:
            if os.path.basename(os.path.normpath(ydir)) == target:
                return ydir
        return self.nc_year_dirs[0]

    def _normalize_var(self, data, var_name):
        if not self.norm_factors:
            return data
        stats = self.norm_factors[var_name]
        return (data - stats['norm_mean']) / (stats['norm_std'] + 1e-6)

    # ------------------------------------------------------------------
    # 读取单帧谱
    # ------------------------------------------------------------------

    def _read_single_spectrum(self, timestamp) -> np.ndarray:
        """读取单个时间戳的谱文件，返回 [W, H, D, F] numpy array。

        逻辑与 WaveInferDataset.__getitem__ 中读取单帧完全一致。
        """
        path = self._get_spec_path(timestamp)
        frame_val = None
        if path and os.path.exists(path):
            try:
                if self.spec_mode == 'grib':
                    with xr.open_dataset(path, engine='cfgrib',
                                         backend_kwargs={'filter_by_keys': {'stepType': 'instant'}}) as ds:
                        if 'longitude' in ds.coords:
                            ds = ds.rename({'longitude': 'lon'})
                        if 'latitude' in ds.coords:
                            ds = ds.rename({'latitude': 'lat'})
                        ds_crop = ds.sel(lon=self.s_lon_slice, lat=self.s_lat_slice)
                        slice_data = ds_crop.sel(time=timestamp, method='nearest')
                        if self.target_lon is not None:#HSM
                            slice_data = 10.0 ** slice_data['d2fd']
                            slice_data = slice_data.interp(lon=self.target_lon, lat=self.target_lat, method="linear")
                            frame_val = slice_data.values
                        else:
                            frame_val = 10 ** slice_data['d2fd'].values
                else:
                    with xr.open_dataset(path) as ds:
                        if 'longitude' in ds.coords:
                            ds = ds.rename({'longitude': 'lon'})
                        if 'latitude' in ds.coords:
                            ds = ds.rename({'latitude': 'lat'})
                        ds_crop = ds.sel(lon=self.s_lon_slice, lat=self.s_lat_slice)
                        if self.target_lon is not None:#HSM
                            slice_data = 10.0 ** ds_crop['d2fd']
                            slice_data = slice_data.interp(lon=self.target_lon, lat=self.target_lat, method="linear")
                            frame_val = slice_data.values
                        else:
                            frame_val = 10 ** ds_crop['d2fd'].values
            except Exception:
                pass
        if frame_val is None:
            raise RuntimeError(f"Missing spectrum data for {timestamp}")
        # frame_val shape from GRIB/NC: [F, D, Lat, Lon] or similar
        # Transpose to [Lon, Lat, D, F] — same as WaveInferDataset
        # spec_seq transpose: (0,4,3,1,2) on [T,...] → here single frame without T dim
        # Original stacking gives [F, D, Lat, Lon], transpose(0,4,3,1,2) on [1,F,D,Lat,Lon]
        # → [1, Lon, Lat, D, F][0] → [Lon, Lat, D, F]
        frame_arr = np.array(frame_val)
        # Add a fake T dim, apply same transpose, then remove T
        frame_arr = frame_arr[np.newaxis]          # [1, F, D, Lat, Lon]
        frame_arr = frame_arr.transpose(0, 4, 3, 1, 2)  # [1, Lon, Lat, D, F]
        return frame_arr[0]                         # [Lon, Lat, D, F]

    # ------------------------------------------------------------------
    # 读取单步强迫场 + mask
    # ------------------------------------------------------------------

    def _read_single_step_forcings(self, timestamp):
        """读取单个时间步的 ERA5 强迫场（bathymetry + wind），返回字典。

        Returns
        -------
        dict with keys:
            forcings : np.ndarray [W, H, 3]
            bathy    : np.ndarray [W, H]
            mask     : np.ndarray [W, H]  (bool, True=ocean)
        """
        ts = pd.Timestamp(timestamp)

        # Wave (0.5 deg) — bathymetry
        if self.ds_bathy is not None:  #shc
            bathy_lon_name = "longitude" if "longitude" in self.ds_bathy.coords else "lon"  #hsm
            bathy_lat_name = "latitude" if "latitude" in self.ds_bathy.coords else "lat"  #hsm
            bathy_raw = self.ds_bathy["depth"].sel(  #hsm
                **{bathy_lon_name: self.target_lon, bathy_lat_name: self.target_lat},  #shc
                method="nearest", tolerance=0.0250001,  #hsm
            ).transpose(bathy_lat_name, bathy_lon_name).values  #hsm
        else:
            wave_subset = self.ds_wave['wmb'].sel(
                **{self._time_var: ts},
                longitude=self.w_lon_slice,
                latitude=self.w_lat_slice,
                # method='nearest',
            )
            if self.target_lon is not None:#HSM
                wave_subset = wave_subset.interp(longitude=self.target_lon, latitude=self.target_lat, method="linear")
            bathy_raw = wave_subset.values  # [Lat, Lon]

        # Wind (0.25 deg)
        u_da = self.ds_wind['u10'].sel(
            **{self._time_var: ts},
            longitude=self.u_lon_slice,
            latitude=self.u_lat_slice,
            # method='nearest',
        )
        v_da = self.ds_wind['v10'].sel(
            **{self._time_var: ts},
            longitude=self.u_lon_slice,
            latitude=self.u_lat_slice,
            # method='nearest',
        )
        if self.target_lon is not None:#HSM
            u_da = u_da.interp(longitude=self.target_lon, latitude=self.target_lat, method="linear")
            v_da = v_da.interp(longitude=self.target_lon, latitude=self.target_lat, method="linear")
        u_raw = u_da.values  # [Lat, Lon]
        v_raw = v_da.values

        # Downsample wind 0.25→0.5 deg (skipped on dense target grid)
        if self.target_lon is not None:#HSM
            u_down = u_raw
            v_down = v_raw
        else:
            u_down = u_raw[::2, ::2]
            v_down = v_raw[::2, ::2]
        lat_dim, lon_dim = bathy_raw.shape
        u_down = u_down[:lat_dim, :lon_dim]
        v_down = v_down[:lat_dim, :lon_dim]

        # Transpose [Lat, Lon] → [Lon, Lat]
        bathy_trans = bathy_raw.T
        u_trans = u_down.T
        v_trans = v_down.T

        # Mask & NaN fill
        if self.ds_bathy is not None:  #shc
            mask_invalid = np.isnan(bathy_trans)  # 0.05° 海陆掩膜由水深有效值推导 #hsm
        else:
            mask_invalid = np.isnan(bathy_trans) | np.isnan(u_trans)
        bathy_final = bathy_trans.copy(); bathy_final[mask_invalid] = 0
        u_final = u_trans.copy();         u_final[mask_invalid] = 0
        v_final = v_trans.copy();         v_final[mask_invalid] = 0
        mask_out = (~mask_invalid).astype(bool)  # True = ocean

        # Resize to spectrum grid if shapes differ
        if bathy_final.shape != self.target_spec_shape:
            import scipy.ndimage
            tw, th = self.target_spec_shape
            zoom_f = (tw / bathy_final.shape[0], th / bathy_final.shape[1])
            bathy_final = scipy.ndimage.zoom(bathy_final, zoom_f, order=0)
            u_final = scipy.ndimage.zoom(u_final, zoom_f, order=0)
            v_final = scipy.ndimage.zoom(v_final, zoom_f, order=0)
            mask_out = scipy.ndimage.zoom(mask_out.astype(float), zoom_f, order=0).astype(bool)

        # Optional wind normalization
        if self.rescale_forcings:
            u_final = self._normalize_var(u_final, 'u_wind')
            v_final = self._normalize_var(v_final, 'v_wind')

        forcings = np.stack([bathy_final, u_final, v_final], axis=-1)  # [W, H, 3]
        return {
            'forcings': forcings,
            'bathy': bathy_final,
            'mask': mask_out,
        }

    # ==================================================================
    # Public API
    # ==================================================================

    def load_initial_spectrum(self, timestamp) -> torch.Tensor:
        """从谱文件读取初始场。

        Parameters
        ----------
        timestamp : datetime-like
            初始时间戳（必须能在谱目录中找到对应文件）。

        Returns
        -------
        torch.Tensor  shape [1, W, H, D, F]  (float32, CPU)
        """
        ts = pd.Timestamp(timestamp)
        spec = self._read_single_spectrum(ts)              # [W, H, D, F]
        spec = np.nan_to_num(spec, nan=0.0)
        return torch.from_numpy(spec).float().unsqueeze(0)  # [1, W, H, D, F]

    def load_step_data(self, timestamp) -> dict:
        """为单个推理时间步加载全部所需数据。

        Parameters
        ----------
        timestamp : datetime-like
            当前推理步对应的目标时间点。

        Returns
        -------
        dict with keys:
            spec_label : torch.Tensor [1, 1, W, H, D, F]   (用于边界条件 & label 对比)
            forcings   : torch.Tensor [1, 1, W, H, 3]
            bathy      : torch.Tensor [1, 1, W, H]
            mask       : torch.Tensor [1, 1, W, H, 1]       (bool)
        """
        ts = pd.Timestamp(timestamp)

        # 1. 读取该时间点的 spectrum（作为 boundary / label）
        spec = self._read_single_spectrum(ts)       # [W, H, D, F]
        spec = np.nan_to_num(spec, nan=0.0)

        # 2. 读取 ERA5 强迫场
        era5 = self._read_single_step_forcings(ts)  # dict

        # 3. 组装为带 batch=1, time=1 维度的 Tensor
        spec_label = torch.from_numpy(spec).float().unsqueeze(0).unsqueeze(0)  # [1,1,W,H,D,F]
        forcings = torch.from_numpy(era5['forcings']).float().unsqueeze(0).unsqueeze(0)  # [1,1,W,H,3]
        bathy = torch.from_numpy(era5['bathy']).float().unsqueeze(0).unsqueeze(0)        # [1,1,W,H]
        mask = torch.from_numpy(era5['mask']).bool()
        mask = mask.unsqueeze(0).unsqueeze(0).unsqueeze(-1)  # [1,1,W,H,1]

        return {
            'spec_label': spec_label,
            'forcings': forcings,
            'bathy': bathy,
            'mask': mask,
        }

    def close(self) -> None:
        if getattr(self, "ds_wave", None) is not None:
            self.ds_wave.close()
            self.ds_wave = None
        if getattr(self, "ds_wind", None) is not None:
            self.ds_wind.close()
            self.ds_wind = None
        if getattr(self, "ds_bathy", None) is not None:  #hsm
            self.ds_bathy.close()  #hsm
            self.ds_bathy = None  #hsm


class CachedStepWiseDataProvider:
    """Step-wise Torch provider backed by backend-neutral hourly NPZ files."""

    def __init__(
        self,
        cache_dir,
        *,
        spectrum_root_dir=None,
        wave_nc_path=None,
        wind_nc_path=None,
        start_date=None,
        end_date=None,
        rescale_forcings=False,
        norm_stats_path=None,
        validate_sources=True,
        lon=None,
        lat=None,
        target_dx=None,#HSM
        bathymetry_nc_path=None,  #hsm
    ):
        self.cache_dir = _canonical_path(cache_dir)
        self.hourly_dir = os.path.join(self.cache_dir, "hourly")
        self.manifest_path = os.path.join(self.cache_dir, "manifest.json")
        self.coords_path = os.path.join(self.cache_dir, "coords.npz")

        if not os.path.isfile(self.manifest_path):
            raise FileNotFoundError(f"Missing E2E pre-cache manifest: {self.manifest_path}")
        self.manifest = _read_json(self.manifest_path)
        if self.manifest.get("format_version") != E2E_PRECACHE_FORMAT_VERSION:
            raise RuntimeError(
                "Unsupported E2E pre-cache format_version "
                f"{self.manifest.get('format_version')}; expected {E2E_PRECACHE_FORMAT_VERSION}"
            )
        if self.manifest.get("status") != "complete":
            raise RuntimeError(f"E2E pre-cache is not complete: {self.cache_dir}")
        if not os.path.isdir(self.hourly_dir):
            raise FileNotFoundError(f"Missing E2E pre-cache hourly directory: {self.hourly_dir}")

        if not _manifest_preprocessing_matches_request(
            self.manifest,
            rescale_forcings=rescale_forcings,
            norm_stats_path=norm_stats_path if rescale_forcings else None,
            lon=lon,
            lat=lat,
            target_dx=target_dx,
            bathymetry_nc=bathymetry_nc_path,  #hsm
        ):
            raise RuntimeError(
                "E2E pre-cache preprocessing mismatch. "
                "Rebuild the cache for the requested normalization settings."
            )

        if validate_sources and spectrum_root_dir and wave_nc_path and wind_nc_path:
            sources = _build_e2e_source_manifest(
                spectrum_root_dir,
                wave_nc_path,
                wind_nc_path,
                norm_stats_path=norm_stats_path if rescale_forcings else None,
            )
            if self.manifest.get("sources") != sources:
                raise RuntimeError(
                    "E2E pre-cache source mismatch. "
                    "Rebuild the cache for the requested inputs."
                )

        if os.path.isfile(self.coords_path):
            with np.load(self.coords_path, allow_pickle=False) as coords:
                if set(coords.files) != {"lon", "lat"}:
                    raise RuntimeError(
                        f"Invalid E2E pre-cache coordinates in {self.coords_path}: "
                        f"expected lon/lat, got {sorted(coords.files)}"
                    )
                self.spec_lon = np.asarray(coords["lon"], dtype=np.float32)
                self.spec_lat = np.asarray(coords["lat"], dtype=np.float32)
        else:
            grid = self.manifest.get("grid", {})
            self.spec_lon = np.asarray(grid.get("lon", []), dtype=np.float32)
            self.spec_lat = np.asarray(grid.get("lat", []), dtype=np.float32)

        grid = self.manifest.get("grid", {})
        self.target_spec_shape = tuple(grid.get("shape", [len(self.spec_lon), len(self.spec_lat)]))
        if (
            len(self.target_spec_shape) != 2
            or self.target_spec_shape != (len(self.spec_lon), len(self.spec_lat))
        ):
            raise RuntimeError(
                "Invalid E2E pre-cache grid: coordinate lengths do not match manifest shape"
            )
        arrays = self.manifest.get("arrays", {})
        self.bathy_mode = arrays.get("bathy_mode", "static")
        self.mask_mode = arrays.get("mask_mode", "static")
        self.static_bathy = None
        self.static_mask = None
        if self.bathy_mode == "static":
            self.static_bathy = np.load(
                os.path.join(self.cache_dir, "static_bathy.npy"), allow_pickle=False
            )
            self._validate_array(
                self.static_bathy, "static_bathy", np.float32, self.target_spec_shape
            )
        if self.mask_mode == "static":
            self.static_mask = np.load(
                os.path.join(self.cache_dir, "static_mask.npy"), allow_pickle=False
            )
            self._validate_array(
                self.static_mask, "static_mask", np.bool_, self.target_spec_shape
            )

        if start_date is not None and end_date is not None:
            self.validate_time_range(start_date, end_date)

    def _hourly_path(self, timestamp):
        return os.path.join(self.hourly_dir, _hourly_cache_filename(timestamp))

    @staticmethod
    def _validate_array(array, name, dtype, shape):
        if array.dtype != np.dtype(dtype):
            raise RuntimeError(
                f"Invalid E2E pre-cache array {name}: dtype={array.dtype}, "
                f"expected {np.dtype(dtype)}"
            )
        if tuple(array.shape) != tuple(shape):
            raise RuntimeError(
                f"Invalid E2E pre-cache array {name}: shape={array.shape}, expected {shape}"
            )

    def validate_time_range(self, start_date, end_date):
        start_ts = pd.Timestamp(start_date)
        end_ts = pd.Timestamp(end_date)
        coverage = self.manifest.get("coverage", {})
        cache_start = pd.Timestamp(coverage.get("start"))
        cache_end = pd.Timestamp(coverage.get("end"))
        if start_ts < cache_start or end_ts > cache_end:
            raise RuntimeError(
                "E2E pre-cache coverage mismatch: "
                f"requested [{start_ts}, {end_ts}] but cache covers [{cache_start}, {cache_end}]"
            )
        for timestamp in pd.date_range(start=start_ts, end=end_ts, freq="h"):
            path = self._hourly_path(timestamp)
            if not os.path.isfile(path):
                raise FileNotFoundError(
                    f"Missing hourly E2E pre-cache file for {timestamp}: {path}"
                )

    def _read_hourly(self, timestamp):
        path = self._hourly_path(timestamp)
        if not os.path.isfile(path):
            raise FileNotFoundError(f"Missing hourly E2E pre-cache file for {timestamp}: {path}")
        with np.load(path, allow_pickle=False) as data:
            expected_keys = {"spectrum", "forcing"}
            if self.bathy_mode != "static":
                expected_keys.add("bathy")
            if self.mask_mode != "static":
                expected_keys.add("mask")
            if set(data.files) != expected_keys:
                raise RuntimeError(
                    f"Invalid E2E pre-cache file {path}: expected keys "
                    f"{sorted(expected_keys)}, got {sorted(data.files)}"
                )
            spectrum = np.asarray(data["spectrum"])
            forcing = np.asarray(data["forcing"])
            self._validate_array(
                spectrum,
                "spectrum",
                np.float32,
                (*self.target_spec_shape, *spectrum.shape[2:]),
            )
            if spectrum.ndim != 4:
                raise RuntimeError(
                    f"Invalid E2E pre-cache spectrum shape in {path}: {spectrum.shape}"
                )
            self._validate_array(
                forcing, "forcing", np.float32, (*self.target_spec_shape, 3)
            )
            result = {
                "spectrum": spectrum,
                "forcing": forcing,
            }
            if "bathy" in data:
                bathy = np.asarray(data["bathy"])
                self._validate_array(
                    bathy, "bathy", np.float32, self.target_spec_shape
                )
                result["bathy"] = bathy
            if "mask" in data:
                mask = np.asarray(data["mask"])
                self._validate_array(mask, "mask", np.bool_, self.target_spec_shape)
                result["mask"] = mask
        return result

    def load_initial_spectrum(self, timestamp) -> torch.Tensor:
        hourly = self._read_hourly(pd.Timestamp(timestamp))
        spectrum = np.nan_to_num(hourly["spectrum"], nan=0.0)
        return torch.from_numpy(spectrum).float().unsqueeze(0)

    def load_step_data(self, timestamp) -> dict:
        hourly = self._read_hourly(pd.Timestamp(timestamp))
        spectrum = np.nan_to_num(hourly["spectrum"], nan=0.0)
        bathy = self.static_bathy if self.bathy_mode == "static" else hourly["bathy"]
        mask = self.static_mask if self.mask_mode == "static" else hourly["mask"]
        return {
            "spec_label": torch.from_numpy(spectrum).float().unsqueeze(0).unsqueeze(0),
            "forcings": torch.from_numpy(hourly["forcing"]).float().unsqueeze(0).unsqueeze(0),
            "bathy": torch.from_numpy(bathy).float().unsqueeze(0).unsqueeze(0),
            "mask": torch.from_numpy(mask).bool().unsqueeze(0).unsqueeze(0).unsqueeze(-1),
        }

    def close(self) -> None:
        self.static_bathy = None
        self.static_mask = None


class E2EPrecacheBuilder:
    """Build a backend-neutral hourly E2E pre-cache from ``StepWiseDataProvider``."""

    def __init__(
        self,
        *,
        spectrum_dir,
        wave_nc,
        wind_nc,
        start_date,
        end_date,
        pre_cache_root=None,
        pre_cache_name=None,
        force=False,
        rescale_forcings=False,
        norm_stats_path=None,
        validate_samples=3,
        lon=None,
        lat=None,
        target_dx=None,#HSM
        bathymetry_nc=None,  #hsm
    ):
        self.spectrum_dir = spectrum_dir
        self.wave_nc = wave_nc
        self.wind_nc = wind_nc
        self.start_date = pd.Timestamp(start_date)
        self.end_date = pd.Timestamp(end_date)
        self.lon = lon
        self.lat = lat
        self.target_dx = target_dx#HSM
        self.bathymetry_nc = bathymetry_nc  #hsm
        self.pre_cache_root = resolve_e2e_pre_cache_root(pre_cache_root)
        self.pre_cache_name = pre_cache_name or make_e2e_pre_cache_name(
            spectrum_dir, wave_nc, wind_nc, self.start_date, self.end_date
        )
        self.cache_dir = os.path.join(self.pre_cache_root, self.pre_cache_name)
        self.force = bool(force)
        self.rescale_forcings = bool(rescale_forcings)
        self.norm_stats_path = norm_stats_path
        self.validate_samples = int(validate_samples)

    @staticmethod
    def _tensor_array(tensor, dtype):
        return np.asarray(tensor.detach().cpu().numpy(), dtype=dtype)

    @staticmethod
    def _write_hourly_npz(path, **arrays):
        tmp_path = path + ".tmp"
        with open(tmp_path, "wb") as file:
            np.savez(file, **arrays)
        os.replace(tmp_path, path)

    def build(self):
        if self.end_date < self.start_date:
            raise ValueError("end_date must be >= start_date")
        if os.path.exists(self.cache_dir):
            if not self.force:
                raise FileExistsError(f"E2E pre-cache already exists: {self.cache_dir}")
            shutil.rmtree(self.cache_dir)

        os.makedirs(self.pre_cache_root, exist_ok=True)
        tmp_dir = self.cache_dir + ".building"
        if os.path.exists(tmp_dir):
            if not self.force:
                raise FileExistsError(f"Stale E2E pre-cache build directory exists: {tmp_dir}")
            shutil.rmtree(tmp_dir)
        hourly_dir = os.path.join(tmp_dir, "hourly")
        os.makedirs(hourly_dir, exist_ok=False)

        provider = StepWiseDataProvider(
            spectrum_root_dir=self.spectrum_dir,
            wave_nc_path=self.wave_nc,
            wind_nc_path=self.wind_nc,
            rescale_forcings=self.rescale_forcings,
            norm_stats_path=self.norm_stats_path,
            lon=self.lon,
            lat=self.lat,
            target_dx=self.target_dx,
            bathymetry_nc_path=self.bathymetry_nc,  #hsm
        )
        times = pd.date_range(start=self.start_date, end=self.end_date, freq="h")
        first_bathy = None
        first_mask = None
        bathy_static = True
        mask_static = True

        try:
            for index, timestamp in enumerate(
                tqdm(times, desc="Building E2E pre-cache", unit="hour")
            ):
                step_data = provider.load_step_data(timestamp)
                spectrum = self._tensor_array(step_data["spec_label"][0, 0], np.float32)
                forcing = self._tensor_array(step_data["forcings"][0, 0], np.float32)
                bathy = self._tensor_array(step_data["bathy"][0, 0], np.float32)
                mask = self._tensor_array(step_data["mask"][0, 0, :, :, 0], bool)

                if index == 0:
                    first_bathy = np.array(bathy, copy=True)
                    first_mask = np.array(mask, copy=True)
                else:
                    bathy_static = bathy_static and np.array_equal(first_bathy, bathy)
                    mask_static = mask_static and np.array_equal(first_mask, mask)

                self._write_hourly_npz(
                    os.path.join(hourly_dir, _hourly_cache_filename(timestamp)),
                    spectrum=spectrum,
                    forcing=forcing,
                )

            if bathy_static:
                np.save(os.path.join(tmp_dir, "static_bathy.npy"), first_bathy)
            if mask_static:
                np.save(os.path.join(tmp_dir, "static_mask.npy"), first_mask)

            if not bathy_static or not mask_static:
                for timestamp in tqdm(
                    times, desc="Rewriting time-varying E2E fields", unit="hour"
                ):
                    step_data = provider.load_step_data(timestamp)
                    arrays = {
                        "spectrum": self._tensor_array(
                            step_data["spec_label"][0, 0], np.float32
                        ),
                        "forcing": self._tensor_array(
                            step_data["forcings"][0, 0], np.float32
                        ),
                    }
                    if not bathy_static:
                        arrays["bathy"] = self._tensor_array(
                            step_data["bathy"][0, 0], np.float32
                        )
                    if not mask_static:
                        arrays["mask"] = self._tensor_array(
                            step_data["mask"][0, 0, :, :, 0], bool
                        )
                    self._write_hourly_npz(
                        os.path.join(hourly_dir, _hourly_cache_filename(timestamp)),
                        **arrays,
                    )

            np.savez(
                os.path.join(tmp_dir, "coords.npz"),
                lon=np.asarray(provider.spec_lon, dtype=np.float32),
                lat=np.asarray(provider.spec_lat, dtype=np.float32),
            )
            _write_json(
                os.path.join(tmp_dir, "manifest.json"),
                self._make_manifest(provider, times, bathy_static, mask_static),
            )
        except Exception:
            shutil.rmtree(tmp_dir, ignore_errors=True)
            raise
        finally:
            provider.close()

        if self.validate_samples > 0:
            try:
                self.validate_cache(tmp_dir)
            except Exception:
                shutil.rmtree(tmp_dir, ignore_errors=True)
                raise

        os.rename(tmp_dir, self.cache_dir)
        return self.cache_dir

    def _make_manifest(self, provider, times, bathy_static, mask_static):
        norm_stats_path = self.norm_stats_path if self.rescale_forcings else None
        return {
            "format_version": E2E_PRECACHE_FORMAT_VERSION,
            "status": "complete",
            "cache_name": self.pre_cache_name,
            "created_at": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
            "coverage": {
                "start": str(self.start_date),
                "end": str(self.end_date),
                "freq": "h",
                "time_count": int(len(times)),
            },
            "sources": _build_e2e_source_manifest(
                self.spectrum_dir,
                self.wave_nc,
                self.wind_nc,
                norm_stats_path=norm_stats_path,
            ),
            "preprocessing": {
                "rescale_forcings": self.rescale_forcings,
                "norm_stats_path": _canonical_path(norm_stats_path) if norm_stats_path else None,
                "spatial": _spatial_precache_payload(self.lon, self.lat, self.target_dx, self.bathymetry_nc),  #hsm
            },
            "grid": {
                "lon": np.asarray(provider.spec_lon, dtype=float).tolist(),
                "lat": np.asarray(provider.spec_lat, dtype=float).tolist(),
                "shape": [int(value) for value in provider.target_spec_shape],
            },
            "arrays": {
                "hourly_dir": "hourly",
                "hourly_pattern": "cache_YYYY_MM_DD_HH.npz",
                "spectrum_key": "spectrum",
                "forcing_key": "forcing",
                "bathy_mode": "static" if bathy_static else "time_varying",
                "mask_mode": "static" if mask_static else "time_varying",
            },
        }

    def _sample_times(self):
        times = list(pd.date_range(start=self.start_date, end=self.end_date, freq="h"))
        if self.validate_samples <= 0 or not times:
            return []
        if len(times) <= self.validate_samples:
            return times
        positions = np.linspace(0, len(times) - 1, self.validate_samples, dtype=int)
        return [times[int(position)] for position in positions]

    def validate_cache(self, cache_dir=None):
        cache_dir = cache_dir or self.cache_dir
        raw = StepWiseDataProvider(
            spectrum_root_dir=self.spectrum_dir,
            wave_nc_path=self.wave_nc,
            wind_nc_path=self.wind_nc,
            rescale_forcings=self.rescale_forcings,
            norm_stats_path=self.norm_stats_path,
            lon=self.lon,
            lat=self.lat,
            target_dx=self.target_dx,
            bathymetry_nc_path=self.bathymetry_nc,  #hsm
        )
        cached = CachedStepWiseDataProvider(
            cache_dir,
            spectrum_root_dir=self.spectrum_dir,
            wave_nc_path=self.wave_nc,
            wind_nc_path=self.wind_nc,
            rescale_forcings=self.rescale_forcings,
            norm_stats_path=self.norm_stats_path,
            lon=self.lon,
            lat=self.lat,
            target_dx=self.target_dx,
            bathymetry_nc_path=self.bathymetry_nc,  #hsm
        )
        try:
            for timestamp in self._sample_times():
                raw_step = raw.load_step_data(timestamp)
                cached_step = cached.load_step_data(timestamp)
                for key in ("spec_label", "forcings", "bathy", "mask"):
                    if not torch.equal(raw_step[key], cached_step[key]):
                        raise RuntimeError(
                            f"Cache validation failed for {timestamp}: {key} differs"
                        )
        finally:
            raw.close()
            cached.close()


#以下是用于调试的主程序
if __name__ == "__main__":
    import argparse
    import time

    # 默认参数与 train_from_source.py 当前调试配置一致
    parser = argparse.ArgumentParser(description="Debug WaveSequenceDataset")
    parser.add_argument("--spectrum-dir", default="../data/RawSpectrum")
    parser.add_argument("--wave-nc", default="../data/global/ERA5_2023_wave_global.nc")
    parser.add_argument("--wind-nc", default="../data/global/ERA5_2023_wind_global.nc")
    parser.add_argument("--altimetry-nc", default="../data/altimetry_no_al_merged_2023.nc")
    parser.add_argument("--start-date", default="2023-06-01 00:00:00")
    parser.add_argument("--end-date", default="2023-12-29 23:00:00")
    parser.add_argument("--lon", type=float, nargs=2, default=[116.0, 124.0])
    parser.add_argument("--lat", type=float, nargs=2, default=[30.0, 20.0])
    parser.add_argument("--lead-time", type=int, default=24)
    parser.add_argument("--train-split-ratio", type=float, default=0.9)
    parser.add_argument("--index", type=int, default=0, help="Dataset local index to fetch")
    args = parser.parse_args()

    lon = tuple(args.lon)
    lat = tuple(args.lat)
    time_index = pd.date_range(start=args.start_date, end=args.end_date, freq="H")
    total_samples = len(time_index) - args.lead_time
    split_idx = int(total_samples * args.train_split_ratio)
    train_idx = np.arange(split_idx)

    print("=" * 50)
    print("Debug WaveSequenceDataset")
    print("=" * 50)
    print(f"time_index: {len(time_index)} steps, train samples: {len(train_idx)}, fetch index: {args.index}")
    print(f"lon={lon}, lat={lat}, lead_time={args.lead_time}")

    t0 = time.time()
    ds = WaveSequenceDataset(
        spectrum_root_dir=args.spectrum_dir,
        wave_nc_path=args.wave_nc,
        wind_nc_path=args.wind_nc,
        altimetry_nc_path=args.altimetry_nc,
        lon=lon,
        lat=lat,
        indices=train_idx,
        time_index=time_index,
        lead_time=args.lead_time,
        target_dx=0.05, #HSM
    )

    print(f"Dataset init done in {time.time() - t0:.2f}s, len={len(ds)}")

    # 在此行设断点，逐步调试 __getitem__
    sample = ds[args.index]
    if len(sample) == 8:
        spec_ini, forcings, bathy, spec_label, swh_alt, mask, sparse_mask, time_strs = sample
    else:
        spec_ini, forcings, bathy, spec_label, mask, sparse_mask, time_strs = sample
        swh_alt = None

    print("-" * 30)
    print(f"spec_ini:    {tuple(spec_ini.shape)}")
    print(f"forcings:    {tuple(forcings.shape)}")
    print(f"bathy:       {tuple(bathy.shape)}")
    print(f"spec_label:  {tuple(spec_label.shape)}")
    if swh_alt is not None:
        print(f"swh_alt:     {tuple(swh_alt.shape)}")
    print(f"mask:        {tuple(mask.shape)}")
    print(f"sparse_mask: {tuple(sparse_mask.shape)}")
    print(f"time_strs:   {time_strs}")
    print("=" * 50)

    
