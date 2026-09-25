from torch.utils.data import DataLoader
from torch.utils.data import BatchSampler
import pandas as pd
import numpy as np
import xarray as xr
from dataset_source import (
    WaveSequenceDataset,
    WaveInferDataset,
    MultiRegionWaveSequenceDataset,
)
from dataset import WaveSequenceDataset as ProcessedWaveSequenceDataset, WaveSequenceMemmapDataset
from utils.logger import create_logger
import os
import torch
import random
import json
import hashlib
import glob
from pathlib import Path


def _seed_worker(worker_id: int):
    """Seed numpy/random for each worker to keep shuffling deterministic when a generator is set."""
    worker_seed = torch.initial_seed() % 2**32
    np.random.seed(worker_seed)
    random.seed(worker_seed)


logger = create_logger()


class CachedBatchDataset(torch.utils.data.Dataset):
    """Dataset wrapper for cached batch-wise NPZ files."""

    def __init__(self, cache_dir: str):
        meta_path = os.path.join(cache_dir, "meta.json")
        if not os.path.exists(meta_path):
            raise FileNotFoundError(f"Missing cache metadata at {meta_path}")
        with open(meta_path, "r") as f:
            meta = json.load(f)
        self.spec_lon = np.array(meta.get("spec_lon", []))
        self.spec_lat = np.array(meta.get("spec_lat", []))
        self.target_lon = self.spec_lon#hsm
        self.target_lat = self.spec_lat#hsm
        # Per-region coord maps (for heterogeneous grids)
        self.region_lon_map = {k: np.array(v) for k, v in meta.get("region_lons", {}).items()}
        self.region_lat_map = {k: np.array(v) for k, v in meta.get("region_lats", {}).items()}
        self.num_batches = int(meta.get("num_batches", 0))
        self.has_region = bool(meta.get("has_region", False))
        self.has_altimetry = bool(meta.get("has_altimetry", False))
        self.has_buoy = bool(meta.get("has_buoy", False))  #SHC
        self.region_names = meta.get("region_names", []) if self.has_region else []

        self.batch_files = sorted(glob.glob(os.path.join(cache_dir, "batch_*.npz")), key=lambda x: int(os.path.basename(x).split("_")[-1].split(".")[0]))#hsm
        if len(self.batch_files) != self.num_batches:
            raise RuntimeError("Cached batch files count mismatch or incomplete")

    def __len__(self):
        return self.num_batches

    def __getitem__(self, idx):
        data = np.load(self.batch_files[idx], allow_pickle=True)
        spec_b = data["spec"]
        forc_b = data["forcings"]
        bathy_b = data["bathy"]
        label_b = data["label"]
        mask_b = data["mask"]
        sparse_b = data["sparse"]
        alt_b = data["altimetry"] if "altimetry" in data.files else None
        buoy_swh_b = data["buoy_swh"] if "buoy_swh" in data.files else None  #SHC
        buoy_mask_b = data["buoy_mask"] if "buoy_mask" in data.files else None  #SHC
        region_b = data["region"] if self.has_region and "region" in data.files else None
        time_strs = data["time_strs"].tolist() if "time_strs" in data.files else None

        result = (
            torch.from_numpy(spec_b).float(),
            torch.from_numpy(forc_b).float(),
            torch.from_numpy(bathy_b).float(),
            torch.from_numpy(label_b).float(),
        )
        if self.has_altimetry and alt_b is not None:
            result += (torch.from_numpy(alt_b).float(),)
        if self.has_buoy and buoy_swh_b is not None and buoy_mask_b is not None:  #SHC
            result += (torch.from_numpy(buoy_swh_b).float(), torch.from_numpy(buoy_mask_b).bool())  #SHC
        result += (
            torch.from_numpy(mask_b).bool(),
            torch.from_numpy(sparse_b).bool(),
        )
        if self.has_region:
            region_tensor = torch.from_numpy(region_b).long() if region_b is not None else None
            return result + (region_tensor, time_strs)
        return result + (time_strs,)


class RegionBatchSampler(BatchSampler):
    """Yield batches where all samples come from the same region.

    Supports a global batch size or a per-region mapping to avoid OOM on
    large grids. Assumes dataset exposes:
      - samples: list of (region_name, local_idx)
      - region_names: list of region names
    """

    def __init__(
        self,
        dataset,
        batch_size: int,
        drop_last: bool,
        generator: torch.Generator | None = None,
        region_batch_sizes: dict[str, int] | None = None,
    ):
        if batch_size <= 0:
            raise ValueError("batch_size must be positive")
        self.dataset = dataset
        self.default_batch_size = int(batch_size)
        self.drop_last = drop_last
        self.generator = generator

        region_names = list(dataset.region_names)
        self.region_batch_sizes: dict[str, int] = {}
        if region_batch_sizes:
            if not isinstance(region_batch_sizes, dict):
                raise ValueError("region_batch_sizes must be a dict of region -> batch_size")
            unknown = set(region_batch_sizes.keys()) - set(region_names)
            if unknown:
                raise ValueError(f"region_batch_sizes contains unknown regions: {unknown}")
            for rname, bs in region_batch_sizes.items():
                if not isinstance(bs, (int, float)):
                    raise ValueError("batch sizes must be numeric")
                if int(bs) <= 0:
                    raise ValueError("batch sizes must be positive")
                self.region_batch_sizes[rname] = int(bs)

        # Build region -> list of global indices
        region_to_indices = {name: [] for name in region_names}
        for global_idx, (rname, _) in enumerate(dataset.samples):
            region_to_indices[rname].append(global_idx)
        self.region_to_indices = region_to_indices

    def _batch_size_for(self, region_name: str) -> int:
        return self.region_batch_sizes.get(region_name, self.default_batch_size)

    def __iter__(self):
        rng = self.generator if self.generator is not None else torch.Generator(device="cpu")
        # collect per-region shuffled batches
        region_batches = []
        for rname, idx_list in self.region_to_indices.items():
            if not idx_list:
                continue
            local_batch_size = self._batch_size_for(rname)
            perm = torch.randperm(len(idx_list), generator=rng).tolist()
            shuffled = [idx_list[i] for i in perm]
            for i in range(0, len(shuffled), local_batch_size):
                batch = shuffled[i : i + local_batch_size]
                if len(batch) < local_batch_size and self.drop_last:
                    continue
                region_batches.append(batch)
        if not region_batches:
            return
        perm_batches = torch.randperm(len(region_batches), generator=rng).tolist()
        for j in perm_batches:
            yield region_batches[j]

    def __len__(self):
        total = 0
        for rname, idx_list in self.region_to_indices.items():
            local_batch_size = self._batch_size_for(rname)
            if self.drop_last:
                total += len(idx_list) // local_batch_size
            else:
                total += (len(idx_list) + local_batch_size - 1) // local_batch_size
        return total

def create_raw_dataloaders(
    spectrum_dir,
    wave_nc,
    wind_nc,
    start_date, end_date,
    lead_time,
    batch_size,
    num_workers,
    rescale_forcings=False,
    norm_stats_path=None
):
    # 时间轴
    time_index = pd.date_range(start=start_date, end=end_date, freq='H')
    total_samples = len(time_index) - lead_time

    # TODO: 这里加一个可以batch之间按顺序的时候进行跳步的选项，或者新开一个dataset和loader。

    # 索引
    indices = np.arange(total_samples)
    # np.random.shuffle(indices)

    split = int(len(indices) * 0.9)
    train_idx = indices[:split]
    val_idx = indices[split:]

    # Dataset
    train_ds = WaveSequenceDataset(
        spectrum_root_dir=spectrum_dir,
        wave_nc_path=wave_nc,
        wind_nc_path=wind_nc,
        indices=train_idx,
        time_index=time_index,
        lead_time=lead_time,
        rescale_forcings=rescale_forcings,
        norm_stats_path=norm_stats_path
    )

    val_ds = WaveSequenceDataset(
        spectrum_root_dir=spectrum_dir,
        wave_nc_path=wave_nc,
        wind_nc_path=wind_nc,
        indices=val_idx,
        time_index=time_index,
        lead_time=lead_time,
        rescale_forcings=rescale_forcings,
        norm_stats_path=norm_stats_path
    )

    train_loader = DataLoader(train_ds, batch_size=batch_size, shuffle=True, num_workers=num_workers, pin_memory=True)
    val_loader = DataLoader(val_ds, batch_size=batch_size, shuffle=False, num_workers=num_workers, pin_memory=True)

    return train_loader, val_loader


def create_dataloaders(
    processed_data_path,
    lead_time,
    batch_size,
    train_split_ratio,
    num_workers,
    rescale_forcings=True,
    norm_stats_path="./data/data_validate_norm_stats.json",
    sparse_mask_path=None,
    seed: int | None = None,
):
    """Create train/val loaders for preprocessed NetCDF dataset (lazy loading)."""
    logger.info("Creating DataLoaders with Lazy Loading")
    with xr.open_dataset(processed_data_path) as ds:
        total_samples = ds.dims["batch"]
    num_sequences = total_samples - lead_time
    all_indices = np.arange(num_sequences)
    np.random.shuffle(all_indices)
    split_idx = int(num_sequences * train_split_ratio)
    train_indices = all_indices[:split_idx]
    val_indices = all_indices[split_idx:]
    logger.info(f"Total sequences: {num_sequences}")
    logger.info(f"Train set size: {len(train_indices)}, Validation set size: {len(val_indices)}")

    train_dataset = ProcessedWaveSequenceDataset(
        processed_data_path,
        train_indices,
        lead_time,
        rescale_forcings=rescale_forcings,
        norm_stats_path=norm_stats_path,
        sparse_mask_path=sparse_mask_path,
    )
    val_dataset = ProcessedWaveSequenceDataset(
        processed_data_path,
        val_indices,
        lead_time,
        rescale_forcings=rescale_forcings,
        norm_stats_path=norm_stats_path,
        sparse_mask_path=sparse_mask_path,
    )

    generator = torch.Generator(device="cpu")
    if seed is not None:
        generator.manual_seed(seed)

    train_loader = DataLoader(
        train_dataset,
        batch_size=batch_size,
        shuffle=True,
        num_workers=num_workers,
        pin_memory=True,
        worker_init_fn=_seed_worker,
        generator=generator,
    )
    val_loader = DataLoader(
        val_dataset,
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers,
        pin_memory=True,
        worker_init_fn=_seed_worker,
        generator=generator,
    )
    logger.info("DataLoaders created successfully!")
    return train_loader, val_loader


def create_npy_dataloaders(
    processed_data_path,
    lead_time,
    batch_size,
    train_split_ratio,
    num_workers,
    seed: int | None = None,
):
    """Create train/val loaders for memmap .npy dataset."""
    logger.info("Creating DataLoaders with Memory-Mapped (.npy) Dataset")
    spec_shape = np.load(os.path.join(processed_data_path, "wave_spectrum.npy"), mmap_mode="r").shape
    total_samples = spec_shape[0]
    num_sequences = total_samples - lead_time
    all_indices = np.arange(num_sequences)
    np.random.shuffle(all_indices)
    split_idx = int(num_sequences * train_split_ratio)
    train_indices = all_indices[:split_idx]
    val_indices = all_indices[split_idx:]
    logger.info(f"Total sequences: {num_sequences}")
    logger.info(f"Train set size: {len(train_indices)}, Validation set size: {len(val_indices)}")

    train_dataset = WaveSequenceMemmapDataset(processed_data_path, train_indices, lead_time)
    val_dataset = WaveSequenceMemmapDataset(processed_data_path, val_indices, lead_time)

    generator = torch.Generator(device="cpu")
    if seed is not None:
        generator.manual_seed(seed)

    train_loader = DataLoader(
        train_dataset,
        batch_size=batch_size,
        shuffle=True,
        num_workers=num_workers,
        pin_memory=True,
        worker_init_fn=_seed_worker,
        generator=generator,
    )
    val_loader = DataLoader(
        val_dataset,
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers,
        pin_memory=True,
        worker_init_fn=_seed_worker,
        generator=generator,
    )
    logger.info("DataLoaders created successfully!")
    return train_loader, val_loader


def _sample_source_indices(total_samples: int, sample_interval: int = 1) -> np.ndarray:
    """Return source-sequence start indices while keeping each rollout hourly-continuous."""
    if sample_interval <= 0:
        raise ValueError("sample_interval must be a positive integer")
    indices = np.arange(0, total_samples, sample_interval, dtype=np.int64)
    logger.info(
        f"Sample interval={sample_interval}: {total_samples} hourly slots -> {len(indices)} sampled slots"
    )
    return indices


def create_train_val_dataloaders_from_source(
    spectrum_dir,
    wave_nc,
    wind_nc,
    start_date,
    end_date,
    lead_time,
    batch_size,
    train_split_ratio,
    num_workers,
    rescale_forcings=False,
    norm_stats_path=None,
    sparse_mask_path=None,
    seed: int | None = None,
    altimetry_nc=None,  #LWF
    lon=None,          #by LWF
    lat=None,          #by LWF
    sample_interval: int = 1,
    target_dx=None,#HSM
    bathymetry_nc=None, # 0.05° 水深数据 #hsm
    buoy_nc=None,      #shc: preprocessed buoy NetCDF path
):
    """Create train/val loaders directly from source spectra and ERA5 wave/wind.

    Splits temporal indices by ratio, keeps ordering (no shuffling of indices across split),
    but enables shuffling within train loader. Deterministic seeding optional.
    """
    time_index = pd.date_range(start=start_date, end=end_date, freq='H')
    total_samples = len(time_index) - lead_time
    if total_samples <= 0:
        raise ValueError("time range too short for given lead_time")

    all_indices = _sample_source_indices(total_samples, sample_interval)
    split_idx = int(len(all_indices) * train_split_ratio)
    train_idx = all_indices[:split_idx]; #print('Skip by 20, LWF')
    val_idx = all_indices[split_idx:]

    train_ds = WaveSequenceDataset(
        spectrum_root_dir=spectrum_dir,
        wave_nc_path=wave_nc,
        wind_nc_path=wind_nc,
        altimetry_nc_path=altimetry_nc,  #LWF
        lon=lon, lat=lat,         #by LWF
        indices=train_idx,
        time_index=time_index,
        lead_time=lead_time,
        rescale_forcings=rescale_forcings,
        norm_stats_path=norm_stats_path,
        sparse_mask_path=sparse_mask_path,
        bathymetry_nc_path=bathymetry_nc,  #hsm
        buoy_nc_path=buoy_nc,  #shc
        target_dx=target_dx,
    )
    val_ds = WaveSequenceDataset(
        spectrum_root_dir=spectrum_dir,
        wave_nc_path=wave_nc,
        wind_nc_path=wind_nc,
        altimetry_nc_path=altimetry_nc,  #LWF
        lon=lon, lat=lat,         #by LWF
        indices=val_idx,
        time_index=time_index,
        lead_time=lead_time,
        rescale_forcings=rescale_forcings,
        norm_stats_path=norm_stats_path,
        sparse_mask_path=sparse_mask_path,
        bathymetry_nc_path=bathymetry_nc,  #hsm
        buoy_nc_path=buoy_nc,  #shc
        target_dx=target_dx,
    )
    #train_ds.__getitem__(0)
    generator = torch.Generator(device="cpu")
    if seed is not None:
        generator.manual_seed(seed)

    train_loader = DataLoader(
        train_ds,
        batch_size=batch_size,
        shuffle=True,
        num_workers=num_workers,
        pin_memory=True,
        worker_init_fn=_seed_worker,
        generator=generator,
    )
    val_loader = DataLoader(
        val_ds,
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers,
        pin_memory=True,
        worker_init_fn=_seed_worker,
        generator=generator,
    )
    return train_loader, val_loader


def create_train_val_dataloaders_from_multisource(
    spectrum_dirs: dict,
    wave_nc,
    wind_nc,
    start_date,
    end_date,
    lead_time,
    batch_size,
    train_split_ratio,
    num_workers,
    rescale_forcings=False,
    norm_stats_path=None,
    sparse_mask_path=None,
    seed: int | None = None,
    region_order: list[str] | None = None,
    region_batch_sizes: dict[str, int] | None = None,
):
    """Create train/val loaders from multiple spectrum regions (shared time window).

    All regions must share identical lon/lat grids; otherwise an error is raised.
    """
    if not isinstance(spectrum_dirs, dict) or not spectrum_dirs:
        raise ValueError("spectrum_dirs must be a non-empty dict: region -> spectrum_root_dir")

    time_index = pd.date_range(start=start_date, end=end_date, freq='H')
    total_samples = len(time_index) - lead_time
    if total_samples <= 0:
        raise ValueError("time range too short for given lead_time")

    all_indices = np.arange(total_samples)
    split_idx = int(total_samples * train_split_ratio)
    train_idx = all_indices[:split_idx]
    val_idx = all_indices[split_idx:]

    train_ds = MultiRegionWaveSequenceDataset(
        spectrum_root_dirs=spectrum_dirs,
        wave_nc_path=wave_nc,
        wind_nc_path=wind_nc,
        indices=train_idx,
        time_index=time_index,
        lead_time=lead_time,
        rescale_forcings=rescale_forcings,
        norm_stats_path=norm_stats_path,
        sparse_mask_path=sparse_mask_path,
        region_order=region_order,
    )
    val_ds = MultiRegionWaveSequenceDataset(
        spectrum_root_dirs=spectrum_dirs,
        wave_nc_path=wave_nc,
        wind_nc_path=wind_nc,
        indices=val_idx,
        time_index=time_index,
        lead_time=lead_time,
        rescale_forcings=rescale_forcings,
        norm_stats_path=norm_stats_path,
        sparse_mask_path=sparse_mask_path,
        region_order=region_order,
    )

    generator = torch.Generator(device="cpu")
    if seed is not None:
        generator.manual_seed(seed)

    if region_batch_sizes is not None:
        if not isinstance(region_batch_sizes, dict) or not region_batch_sizes:
            raise ValueError("region_batch_sizes must be a non-empty dict when provided")
        unknown_regions = set(region_batch_sizes.keys()) - set(train_ds.region_names)
        if unknown_regions:
            raise ValueError(f"region_batch_sizes contains unknown regions: {unknown_regions}")
        for rname, bs in region_batch_sizes.items():
            if not isinstance(bs, (int, float)) or int(bs) <= 0:
                raise ValueError("region_batch_sizes values must be positive integers")
            region_batch_sizes[rname] = int(bs)

    train_sampler = RegionBatchSampler(
        train_ds,
        batch_size=batch_size,
        drop_last=False,
        generator=generator,
        region_batch_sizes=region_batch_sizes,
    )
    val_sampler = RegionBatchSampler(
        val_ds,
        batch_size=batch_size,
        drop_last=False,
        generator=generator,
        region_batch_sizes=region_batch_sizes,
    )

    train_loader = DataLoader(
        train_ds,
        batch_sampler=train_sampler,
        num_workers=num_workers,
        pin_memory=True,
        worker_init_fn=_seed_worker,
        generator=generator,
    )
    val_loader = DataLoader(
        val_ds,
        batch_sampler=val_sampler,
        num_workers=num_workers,
        pin_memory=True,
        worker_init_fn=_seed_worker,
        generator=generator,
    )
    return train_loader, val_loader


def _resolve_cache_root(cache_root: str | None) -> str:
    """Resolve cache root to an absolute path; default to repo parent/cache_from_source."""
    if cache_root:
        return os.path.abspath(cache_root)
    script_dir = Path(__file__).resolve().parent
    return str((script_dir.parent / "cache_from_source").resolve())


def _make_cache_dir(args) -> str:
    """Build cache dir under absolute cache root (default: repo parent/cache_from_source)."""
    spectrum_part = getattr(args, "spectrum_dir", None)
    if spectrum_part is None and hasattr(args, "spectrum_dirs"):
        # Serialize dict in a stable order
        spectrum_part = "-".join(f"{k}:{args.spectrum_dirs[k]}" for k in sorted(args.spectrum_dirs.keys()))
    alt_part = getattr(args, "altimetry_nc", None)  #LWF
    key = f"{args.start_date[:13]}-{args.end_date[:13]}_lead{args.lead_time}_lon{args.lon}_lat{args.lat}"  #LWF, 不再需要文件名
    sample_interval = getattr(args, "sample_interval", 1)
    if sample_interval > 1:
        key += f"_si{sample_interval}"
    target_dx = getattr(args, "target_dx", None)#HSM
    if target_dx is not None:
        key += f"_dx{target_dx}"
    buoy_part = getattr(args, "buoy_nc", None)  #shc
    if buoy_part:  #shc
        buoy_abs = os.path.abspath(os.path.expanduser(str(buoy_part)))  #shc
        buoy_name = os.path.basename(buoy_abs)  #shc
        key += f"_buoy_{buoy_name}"  #shc
    region_batch_sizes = getattr(args, "region_batch_sizes", None)
    if region_batch_sizes:
        mapping_str = "-".join(f"{k}:{region_batch_sizes[k]}" for k in sorted(region_batch_sizes.keys()))
        key += f"_rbs[{mapping_str}]"
    key_hash = hashlib.md5(key.encode("utf-8")).hexdigest()[:10]
    cache_root_arg = getattr(args, "cache_root", None)
    if cache_root_arg:
        base_root = os.path.abspath(cache_root_arg)
    else:
        script_dir = Path(__file__).resolve().parent
        base_root = str((script_dir.parent / "cache_from_source").resolve())
    return os.path.join(base_root, key) #直接用key作为缓存目录名, LWF


def _split_source_batch(batch):
    """Normalize raw/cached source batches to named pieces for cache writing."""
    spec_b, forc_b, bathy_b, spec_label_b = batch[0], batch[1], batch[2], batch[3]
    alt_b = None
    buoy_swh_b = None  #SHC
    buoy_mask_b = None  #SHC
    region_b = None
    time_strs = None
    if len(batch) == 7:
        mask_b, sparse_b, time_strs = batch[4], batch[5], batch[6]
    elif len(batch) == 8:
        if torch.is_tensor(batch[4]) and batch[4].dtype == torch.bool:  #SHC
            mask_b, sparse_b, region_b, time_strs = batch[4], batch[5], batch[6], batch[7]
        else:
            alt_b, mask_b, sparse_b, time_strs = batch[4], batch[5], batch[6], batch[7]
    elif len(batch) == 9:
        if torch.is_tensor(batch[7]) and batch[7].dtype == torch.bool:  #SHC
            buoy_swh_b, buoy_mask_b, mask_b, sparse_b, time_strs = batch[4], batch[5], batch[6], batch[7], batch[8]  #SHC
        else:
            alt_b, mask_b, sparse_b, region_b, time_strs = batch[4], batch[5], batch[6], batch[7], batch[8]
    elif len(batch) == 10:
        if torch.is_tensor(batch[5]) and batch[5].dtype == torch.bool and torch.is_tensor(batch[6]) and batch[6].dtype == torch.bool and torch.is_tensor(batch[7]) and batch[7].dtype == torch.bool:  #SHC
            buoy_swh_b, buoy_mask_b, mask_b, sparse_b, region_b, time_strs = batch[4], batch[5], batch[6], batch[7], batch[8], batch[9]  #SHC
        else:
            alt_b, buoy_swh_b, buoy_mask_b, mask_b, sparse_b, time_strs = batch[4], batch[5], batch[6], batch[7], batch[8], batch[9]  #SHC
    elif len(batch) == 11:
        alt_b, buoy_swh_b, buoy_mask_b, mask_b, sparse_b, region_b, time_strs = batch[4], batch[5], batch[6], batch[7], batch[8], batch[9], batch[10]  #SHC
    else:
        raise ValueError(f"Unexpected source batch length: {len(batch)}")
    return spec_b, forc_b, bathy_b, spec_label_b, alt_b, buoy_swh_b, buoy_mask_b, mask_b, sparse_b, region_b, time_strs  #SHC


def _write_cache_batchwise(split_name: str, loader: DataLoader, cache_root: str) -> int:
    """Persist one full epoch of a loader into batch-wise NPZ files."""
    split_dir = os.path.join(cache_root, split_name)
    os.makedirs(split_dir, exist_ok=True)
    count = 0
    for batch_idx, batch in enumerate(loader):
        spec_b, forc_b, bathy_b, spec_label_b, alt_b, buoy_swh_b, buoy_mask_b, mask_b, sparse_b, region_b, time_strs = _split_source_batch(batch)  #SHC
        save_kwargs = {
            "spec": spec_b.numpy(),
            "forcings": forc_b.numpy(),
            "bathy": bathy_b.numpy(),
            "label": spec_label_b.numpy(),
            "mask": mask_b.numpy(),
            "sparse": sparse_b.numpy(),
        }
        if alt_b is not None:
            save_kwargs["altimetry"] = alt_b.numpy()
        if buoy_swh_b is not None and buoy_mask_b is not None:  #SHC
            save_kwargs["buoy_swh"] = buoy_swh_b.numpy()  #SHC
            save_kwargs["buoy_mask"] = buoy_mask_b.numpy()  #SHC
        if region_b is not None:
            save_kwargs["region"] = region_b.cpu().numpy() if torch.is_tensor(region_b) else np.asarray(region_b, dtype=np.int64)
        if time_strs is not None:
            save_kwargs["time_strs"] = np.asarray(time_strs)
        np.savez(os.path.join(split_dir, f"batch_{batch_idx}.npz"), **save_kwargs)
        count += 1
    return count

def write_cache_metadata(ds_obj, split_dir, num_batches: int):
    """Write metadata needed to reconstruct cached source batches."""
    has_region = hasattr(ds_obj, "region_names")
    region_lons = {}
    region_lats = {}
    if has_region:
        region_lons = {name: np.asarray(getattr(ds_obj, "region_lon_map", {}).get(name, []), dtype=float).tolist() for name in getattr(ds_obj, "region_names", [])}
        region_lats = {name: np.asarray(getattr(ds_obj, "region_lat_map", {}).get(name, []), dtype=float).tolist() for name in getattr(ds_obj, "region_names", [])}
    meta = {
        "spec_lon": np.asarray(getattr(ds_obj, "spec_lon", []), dtype=float).tolist(),
        "spec_lat": np.asarray(getattr(ds_obj, "spec_lat", []), dtype=float).tolist(),
        "num_batches": num_batches,
        "has_region": has_region,
        "has_altimetry": bool(getattr(ds_obj, "altimetry_nc_path", None)),
        "bathymetry_nc_path": getattr(ds_obj, "bathymetry_nc_path", None),  #hsm
        "has_buoy": bool(getattr(ds_obj, "buoy_nc_path", None)),  #shc
        "buoy_nc_path": getattr(ds_obj, "buoy_nc_path", None),  #shc
        "region_names": getattr(ds_obj, "region_names", []) if has_region else [],
        "region_lons": region_lons,
        "region_lats": region_lats,
    }
    with open(os.path.join(split_dir, "meta.json"), "w") as f:
        json.dump(meta, f)

def maybe_prepare_cache(args, train_loader, val_loader):
    """Load cached datasets if present; otherwise build cache once and return cached loaders."""
    cache_root = _make_cache_dir(args)
    print(f"Cached to {cache_root}")
    train_meta = os.path.join(cache_root, "train", "meta.json")
    val_meta = os.path.join(cache_root, "val", "meta.json")

    if os.path.exists(train_meta) and os.path.exists(val_meta):
        train_ds = CachedBatchDataset(os.path.join(cache_root, "train"))
        val_ds = CachedBatchDataset(os.path.join(cache_root, "val"))
        #train_ds.__getitem__(0)
        train_loader_cached = DataLoader(
            train_ds,
            batch_size=None,
            shuffle=True,
            num_workers=train_loader.num_workers,
            pin_memory=True,
            worker_init_fn=_seed_worker,
        )
        val_loader_cached = DataLoader(
            val_ds,
            batch_size=None,
            shuffle=False,
            num_workers=val_loader.num_workers,
            pin_memory=True,
            worker_init_fn=_seed_worker,
        )
        return train_loader_cached, val_loader_cached, train_ds
    #if not exist, prepare cache, LWF
    os.makedirs(cache_root, exist_ok=True)
    train_batches = _write_cache_batchwise("train", train_loader, cache_root)
    val_batches = _write_cache_batchwise("val", val_loader, cache_root)
    write_cache_metadata(train_loader.dataset, os.path.join(cache_root, "train"), train_batches)
    write_cache_metadata(val_loader.dataset, os.path.join(cache_root, "val"), val_batches)

    train_ds = CachedBatchDataset(os.path.join(cache_root, "train"))
    #train_ds.__getitem__(0)
    val_ds = CachedBatchDataset(os.path.join(cache_root, "val"))
    train_loader_cached = DataLoader(
        train_ds,
        batch_size=None,
        shuffle=True,
        num_workers=train_loader.num_workers,
        pin_memory=True,
        worker_init_fn=_seed_worker,
    )
    val_loader_cached = DataLoader(
        val_ds,
        batch_size=None,
        shuffle=False,
        num_workers=val_loader.num_workers,
        pin_memory=True,
        worker_init_fn=_seed_worker,
    )
    return train_loader_cached, val_loader_cached, train_ds

def create_infer_dataloader(
    spectrum_dir,wave_nc, wind_nc,
    sample_indices,
    time_index,
    lead_time,
    batch_size,
    num_workers,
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
    """Create an inference DataLoader using WaveInferDataset with non-contiguous indices."""

    ds = WaveInferDataset(
        spectrum_root_dir=spectrum_dir,
        wave_nc_path=wave_nc,
        wind_nc_path=wind_nc,
        indices=sample_indices,
        time_index=time_index,
        lead_time=lead_time,
        rescale_forcings=rescale_forcings,
        norm_stats_path=norm_stats_path,
        sparse_mask_path=sparse_mask_path,
        lon=lon,
        lat=lat,
        altimetry_nc_path=altimetry_nc_path,
        bathymetry_nc_path=bathymetry_nc_path,  #hsm
        buoy_nc_path=buoy_nc_path,  #shc
        target_dx=target_dx,
    )

    loader = DataLoader(ds, batch_size=batch_size, shuffle=False, num_workers=num_workers, pin_memory=True)
    return loader

def create_cached_infer_dataloader(
    spectrum_dir, wave_nc, wind_nc,
    start_date, end_date,
    sample_indices,
    time_index,
    lead_time,
    batch_size,
    num_workers,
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
    """Create an inference DataLoader using WaveInferDataset with non-contiguous indices."""
    import argparse
    args = argparse.Namespace(
        spectrum_dir=spectrum_dir,
        wave_nc=wave_nc,
        wind_nc=wind_nc,
        start_date=start_date, end_date=end_date,
        sample_indices=sample_indices,
        time_index=time_index,
        lead_time=lead_time,
        batch_size=batch_size,
    )
    args.norm_stats_path = norm_stats_path
    args.sparse_mask_path = sparse_mask_path
    args.lon = lon
    args.lat = lat
    args.altimetry_nc = altimetry_nc_path
    args.altimetry_nc_path = altimetry_nc_path
    args.bathymetry_nc = bathymetry_nc_path  #hsm
    args.bathymetry_nc_path = bathymetry_nc_path  #hsm
    args.buoy_nc = buoy_nc_path  #shc
    args.cache_root = None
    args.target_dx = target_dx
    cache_root = _make_cache_dir(args)
    print(f"Cached to {cache_root}")
    os.makedirs(cache_root, exist_ok=True)
    test_meta = os.path.join(cache_root,"test","meta.json")
    if not os.path.exists(test_meta): # LWF: 逻辑：不存在则创建，然后用一致的返回
        print('Create Cache files, can take time!!!!')
        test_ds = WaveSequenceDataset(
            spectrum_root_dir=spectrum_dir,
            wave_nc_path=wave_nc,
            wind_nc_path=wind_nc,
            altimetry_nc_path=altimetry_nc_path,  #LWF
            lon=lon, lat=lat,         #by LWF
            indices= sample_indices,
            time_index=time_index,
            lead_time=lead_time,
            bathymetry_nc_path=bathymetry_nc_path,  #hsm
            buoy_nc_path=buoy_nc_path,  #shc
            target_dx=target_dx)
        test_loader = DataLoader(test_ds, batch_size=None,
            shuffle=False, num_workers=num_workers,pin_memory=True)

        test_batches = _write_cache_batchwise("test", test_loader, cache_root)  # write Cache files
        write_cache_metadata(test_loader.dataset, os.path.join(cache_root, "test"), test_batches)

    test_ds_cache = CachedBatchDataset(os.path.join(cache_root, "test"))  # get cached dataset
    #out = test_ds.__getitem__(0)

    test_loader_cached = DataLoader(
        test_ds_cache,
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers,
        pin_memory=True,
        sampler = sample_indices # TODO: may get some issues.
    )
    return test_loader_cached

if __name__ == "__main__":
    # 与当前 inference_from_source.py 调试命令一致；直接构造 WaveSequenceDataset 便于断点
    spectrum_dir = "../data/RawSpectrum"
    wave_nc = "../data/global/ERA5_2023_wave_global.nc"
    wind_nc = "../data/global/ERA5_2023_wind_global.nc"
    altimetry_nc = "../data/altimetry_no_al_TWS_2023.nc"
    start_date = "2023-06-01 00:00:00"
    end_date = "2023-12-29 23:00:00"
    lon = (116.0, 124.0)
    lat = (30.0, 20.0)
    lead_time = 24
    sample_indices = [0, 3000, 6000]
    target_dx = 0.05

    time_index = pd.date_range(start=start_date, end=end_date, freq="H")

    print("=" * 50)
    print("Debug WaveSequenceDataset")
    print("=" * 50)
    print(f"time_index={len(time_index)}, indices={sample_indices}")
    print(f"lon={lon}, lat={lat}, lead_time={lead_time}, target_dx={target_dx}")

    ds = WaveSequenceDataset(
        spectrum_root_dir=spectrum_dir,
        wave_nc_path=wave_nc,
        wind_nc_path=wind_nc,
        altimetry_nc_path=altimetry_nc,
        lon=lon,
        lat=lat,
        indices=sample_indices,
        time_index=time_index,
        lead_time=lead_time,
        target_dx=target_dx,
    )
    print(f"len(ds)={len(ds)}")

    # 在此行设断点，逐步调试 __getitem__
    sample = ds[0]
    names = ["spec_ini", "forcings", "bathy", "spec_label"]
    if len(sample) == 8:
        names.append("swh_alt")
    names += ["mask", "sparse_mask", "time_strs"]
    print("-" * 30)
    for name, item in zip(names, sample):
        if hasattr(item, "shape"):
            print(f"{name}: {tuple(item.shape)}")
        else:
            print(f"{name}: {item}")
    print("=" * 50)
