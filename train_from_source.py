# -*- coding: utf-8 -*-
"""
Created on Wed Jun 25 15:24:47 2025

@author: Yang
"""
import os
import numpy as np
import xarray as xr
import torch
import torch.nn as nn
import torch.optim as optim
from tqdm import tqdm
from dataloader_source import create_train_val_dataloaders_from_source, maybe_prepare_cache
import gin
gin.enter_interactive_mode()
import argparse
import random  # added
from utils.norm_utils import load_input_norm, save_input_norm
from utils.utils import calculate_wave_parameters

from HPC import Prefetcher, Profiler
from utils.logger import create_logger
from neuralwave import NeuralWave
from visualization import create_training_summary_report

from matplotlib.pyplot import plot,pcolor,colorbar,show
# Global reproducibility helpers (added)
def set_global_seed(seed: int, deterministic: bool = False):
    os.environ.setdefault("PYTHONHASHSEED", str(seed))
    # For deterministic cuBLAS (must be set before certain CUDA ops)
    os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    if deterministic:
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False
        # Warn-only avoids hard errors if an op lacks a deterministic impl
        torch.use_deterministic_algorithms(True, warn_only=True)

logger = create_logger()

# =========================
# Freeze/unfreeze helpers
# =========================
def _set_module_trainable(module: nn.Module, requires_grad: bool, set_eval: bool | None = None):
    for p in module.parameters(recurse=True):
        p.requires_grad = requires_grad
    if set_eval is None:
        set_eval = not requires_grad
    module.eval() if set_eval else module.train()

def set_trainable_by_class(
    model: nn.Module,
    class_names: list[str],
    requires_grad: bool,
    attr: str | None = None,
    set_eval: bool | None = None,
) -> tuple[int, int]:
    """
    按类名批量设置 requires_grad；如果提供 attr，则仅对该子模块生效。
    返回 (受影响的参数数量, 命中的模块数量)。
    """
    affected_params = 0
    hit_modules = 0
    class_set = set(class_names)
    for m in model.modules():
        if m.__class__.__name__ in class_set:
            target = m
            if attr is not None:
                if hasattr(m, attr) and isinstance(getattr(m, attr), nn.Module):
                    target = getattr(m, attr)
                else:
                    logger.warning(f"Module {m.__class__.__name__} has no submodule attr '{attr}', skip its attr freeze.")
                    continue
            _set_module_trainable(target, requires_grad, set_eval)
            affected_params += sum(p.numel() for p in target.parameters())
            hit_modules += 1
    return affected_params, hit_modules


def load_spec_norm_params(path: str | None, device: torch.device):
    """Load per-frequency spectrum normalization params (mean/std) from NetCDF."""
    if path is None:
        return None
    if not os.path.exists(path):
        raise FileNotFoundError(f"Spectrum normalization file not found: {path}")
    with xr.open_dataset(path) as ds:
        if "freq_mean" not in ds or "freq_std" not in ds:
            raise ValueError("Spectrum normalization file missing 'freq_mean' or 'freq_std'")
        freq_mean = ds["freq_mean"].values.astype(np.float32)
        freq_std = ds["freq_std"].values.astype(np.float32)
    # avoid divide-by-zero; fallback std to 1.0 where needed
    freq_std = np.where(freq_std == 0, 1.0, freq_std)
    return {
        "mean": torch.tensor(freq_mean, dtype=torch.float32, device=device),
        "std": torch.tensor(freq_std, dtype=torch.float32, device=device),
    }



def _unpack_source_train_batch(batch):
    """Return source-training batch fields with optional altimetry SWH."""
    spec_ini, forcings, bathy, spec_label = batch[0], batch[1], batch[2], batch[3]
    swh_label = None  #SHC
    buoy_swh = None  #SHC
    buoy_mask = None  #SHC
    if len(batch) == 10:  #SHC
        swh_label, buoy_swh, buoy_mask, mask, sparse_mask, time_strs = batch[4], batch[5], batch[6], batch[7], batch[8], batch[9]  #SHC
    elif len(batch) == 9:  #SHC
        buoy_swh, buoy_mask, mask, sparse_mask, time_strs = batch[4], batch[5], batch[6], batch[7], batch[8]  #SHC
    elif len(batch) == 8 and not (torch.is_tensor(batch[4]) and batch[4].dtype == torch.bool):  #SHC
        swh_label, mask, sparse_mask, time_strs = batch[4], batch[5], batch[6], batch[7]
    elif len(batch) == 7:
        mask, sparse_mask, time_strs = batch[4], batch[5], batch[6]
    else:
        raise ValueError(f"Unexpected source training batch length: {len(batch)}")
    return spec_ini, forcings, bathy, spec_label, swh_label, buoy_swh, buoy_mask, mask, sparse_mask, time_strs  #SHC


def _spectra_to_swh(spectra: torch.Tensor, model: nn.Module) -> torch.Tensor:
    """Integrate directional spectra into significant wave height."""
    df = model.metadata["DFreq"]
    dtheta = model.metadata["DTH"]
    energy = torch.sum(spectra * df * dtheta, dim=(-1, -2))
    return 4.0 * torch.sqrt(torch.clamp(energy, min=0.0))

def train_model(train_loader, val_loader, model, lead_time, epochs, lr, patience, save_dir, device, spec_norm=None, input_norm=None, swh_weight=0.0, buoy_weight=0.0):  #SHC
    logger.info("Starting Model Training with Performance Profiling")
    model.to(device)
    loss_func = nn.MSELoss(reduction='none')
    optimizer = optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-5, betas=(0.9, 0.99))
    scheduler = optim.lr_scheduler.StepLR(optimizer, step_size=20, gamma=0.5)

    best_val_loss = float('inf')
    early_stop_counter = 0
    train_losses, val_losses, learning_rates = [], [], []
    train_s1,train_s2,train_s3 = [],[],[] #for weighting LWF

    profiler = Profiler(device=device)
    norm_mean = None
    norm_std = None
    if spec_norm is not None:
        norm_mean = spec_norm["mean"].view(1, 1, 1, 1, 1, -1)
        norm_std = torch.clamp(spec_norm["std"], min=1e-8).view(1, 1, 1, 1, 1, -1)

    for epoch in range(epochs):
        model.train()
        train_loss_sum = 0.0
        train_swh_loss_sum = 0.0
        train_swh_batches = 0
        train_buoy_loss_sum = 0.0  #SHC
        train_buoy_batches = 0  #SHC

        prefetcher = Prefetcher(train_loader, device) if device.type == 'cuda' else train_loader
        pbar = tqdm(prefetcher, desc=f"Epoch {epoch+1}/{epochs} [Train]", total=len(train_loader))

        for batch in pbar:
            spec_ini, forcings, bathy, spec_label, swh_label, buoy_swh, buoy_mask, mask, sparse_mask, time_str = _unpack_source_train_batch(batch)  #SHC
            with profiler.profile("1. Data Loading"):
                spec_ini[torch.isnan(spec_ini)] = 0.0
                spec_label[torch.isnan(spec_label)] = 0.0
                spec_ini = spec_ini.squeeze(1)

            optimizer.zero_grad()

            with profiler.profile("2. Forward Pass"):
                spec_output_rollout = torch.zeros_like(spec_label, device=device)
                spec_next = spec_ini
                for step in range(lead_time):
                    environments = {
                        'depth': bathy[:, step].squeeze(-1),
                        'bathymetry': forcings[:, step, :, :, 0],
                        'wind_u': forcings[:, step, :, :, 1],
                        'wind_v': forcings[:, step, :, :, 2],
                        'input_norm': input_norm,
                    }
                    boundary_condition = spec_label[:, step].clone()
                    boundary_condition[:, 1:-1, 1:-1] = 0
                    step_mask = mask.squeeze(-1).squeeze(1).clone()
                    step_mask[boundary_condition.sum(dim=(-2, -1)) > 0] = 0
                    spec_next = model(
                        spectra=spec_next,
                        environments=environments,
                        mask=step_mask,
                        boundary_condition=boundary_condition,
                    )
                    spec_output_rollout[:, step] = spec_next

            with profiler.profile("3. Loss Calculation"):
                fine_mask = (torch.mean(spec_label[0,0],axis=(2,3)) != 0)
                fine_mask = fine_mask[None,None,:,:,None,None]
                loss_mask = sparse_mask.unsqueeze(-1) & fine_mask #loss_mask是细分辨率的mask
                #pcolor(lon,lat,torch.mean(spec_label[0,0],axis=(2,3)).detach().cpu().numpy().transpose());colorbar()
                spec_output_for_loss = spec_output_rollout
                spec_label_for_loss = spec_label
                if norm_mean is not None and norm_std is not None:
                    spec_output_for_loss = (spec_output_for_loss - norm_mean) / norm_std
                    spec_label_for_loss = (spec_label_for_loss - norm_mean) / norm_std
                spectrum_loss = loss_func(
                    torch.masked_select(spec_output_for_loss, loss_mask),
                    torch.masked_select(spec_label_for_loss, loss_mask),
                ).mean()

                swh_loss = torch.tensor(0.0, device=device);swh_mask = torch.tensor([False])
                if swh_label is not None and swh_weight > 0:
                    #swh_label = swh_label.flip(-1) #孙浩辰版本的代码不能开这个
                    swh_mask = torch.isfinite(swh_label)
                    if swh_mask.any():
                        swh_pred = _spectra_to_swh(spec_output_rollout, model)
                        #pcolor(lon,lat,swh_pred[0,-1,:,:].detach().cpu().numpy().transpose());colorbar();show()
                        #pcolor(lon,lat,swh_label[0,-1,:,:].detach().cpu().numpy().transpose());colorbar();show()
                        swh_loss = loss_func(
                            torch.masked_select(swh_pred, swh_mask),
                            torch.masked_select(swh_label, swh_mask),
                        ).mean()
                        if torch.isnan(swh_loss):
                            swh_loss = torch.tensor(0.0, device=device)
                        train_swh_loss_sum += swh_loss.item()
                        train_swh_batches += 1

                buoy_loss = torch.tensor(0.0, device=device);buoy_valid = torch.tensor([False])  #SHC
                if buoy_swh is not None and buoy_mask is not None and buoy_weight > 0:  #SHC
                    buoy_valid = buoy_mask.bool() & torch.isfinite(buoy_swh) & (buoy_swh != 0)  #SHC
                    if buoy_valid.any():  #SHC
                        buoy_pred = _spectra_to_swh(spec_output_rollout, model)  #SHC
                        #print(f'Buoy values {torch.masked_select(buoy_pred, buoy_valid)}')
                        #pcolor(lon,lat,buoy_pred[0,0,:,:].detach().cpu().numpy().transpose());colorbar();show()
                        buoy_loss = loss_func(  #SHC
                            torch.masked_select(buoy_pred, buoy_valid),  #SHC
                            torch.masked_select(buoy_swh, buoy_valid),  #SHC
                        ).mean()  #SHC
                        if torch.isnan(buoy_loss):  #SHC
                            buoy_loss = torch.tensor(0.0, device=device)  #SHC
                        train_buoy_loss_sum += buoy_loss.item()  #SHC
                        train_buoy_batches += 1  #SHC

                #loss = spectrum_loss + swh_weight * swh_loss + buoy_weight * buoy_loss  #SHC
                s1 = torch.log(torch.std(torch.masked_select(spec_output_for_loss, loss_mask)- torch.masked_select(spec_label_for_loss, loss_mask))**2); train_s1.append(s1.item())
                s2 = torch.log(torch.std(torch.masked_select(swh_pred, swh_mask)- torch.masked_select(swh_label, swh_mask))**2) if swh_mask.any() else torch.tensor(0.0, device=device); train_s2.append(s2.item())
                s3 = torch.log(torch.std(torch.masked_select(buoy_pred, buoy_valid)- torch.masked_select(buoy_swh, buoy_valid))**2) if buoy_valid.any() else torch.tensor(0.0, device=device); train_s3.append(s3.item())
                loss = spectrum_loss*torch.exp(-s1) + swh_loss*torch.exp(-s2) + buoy_loss*torch.exp(-s3) + s1 + s2 + s3     #LWF, multiple-task
                

            train_loss_sum += loss.item()
            with profiler.profile("4. Backward Pass"):
                loss.backward()
            with profiler.profile("5. Optimizer Step"):
                torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
                optimizer.step()
            pbar.set_postfix(loss=f"{loss.item():.2e}", swh=f"{swh_loss.item():.2e}", buoy=f"{buoy_loss.item():.2e}")  #LWF
            pbar.set_postfix(s1=f"{s1.item():.2e}", s2=f"{s2.item():.2e}", s3=f"{s3.item():.2e}")  #LWF

        profiler.report()
        epoch_train_loss = train_loss_sum / len(train_loader)
        epoch_train_swh_loss = train_swh_loss_sum / max(train_swh_batches, 1)
        epoch_train_buoy_loss = train_buoy_loss_sum / max(train_buoy_batches, 1)  #SHC

        model.eval()
        val_loss_sum = 0.0
        val_swh_loss_sum = 0.0
        val_swh_batches = 0
        val_buoy_loss_sum = 0.0  #SHC
        val_buoy_batches = 0  #SHC
        with torch.no_grad():
            val_prefetcher = Prefetcher(val_loader, device) if device.type == 'cuda' else val_loader
            for batch_v in val_prefetcher:
                spec_ini_v, forcings_v, bathy_v, spec_label_v, swh_label_v, buoy_swh_v, buoy_mask_v, mask_v, sparse_mask_v, _ = _unpack_source_train_batch(batch_v)  #SHC
                spec_ini_v[torch.isnan(spec_ini_v)] = 0.0
                spec_label_v[torch.isnan(spec_label_v)] = 0.0
                spec_ini_v = spec_ini_v.squeeze(1)

                spec_output_rollout_v = torch.zeros_like(spec_label_v, device=device)
                spec_next_v = spec_ini_v
                for step in range(lead_time):
                    environments_v = {
                        'depth': bathy_v[:, step].squeeze(-1),
                        'bathymetry': forcings_v[:, step, :, :, 0],
                        'wind_u': forcings_v[:, step, :, :, 1],
                        'wind_v': forcings_v[:, step, :, :, 2],
                        'input_norm': input_norm,
                    }
                    boundary_condition_v = spec_label_v[:, step].clone()
                    boundary_condition_v[:, 1:-1, 1:-1] = 0
                    step_mask_v = mask_v.squeeze(-1).squeeze(1).clone()
                    step_mask_v[boundary_condition_v.sum(dim=(-2, -1)) > 0] = 0
                    spec_next_v = model(
                        spectra=spec_next_v,
                        environments=environments_v,
                        mask=step_mask_v,
                        boundary_condition=boundary_condition_v,
                    )
                    spec_output_rollout_v[:, step] = spec_next_v

                fine_mask_v = (torch.mean(spec_label_v[0,0],axis=(2,3)) != 0)
                fine_mask_v = fine_mask_v[None,None,:,:,None,None]
                loss_mask_v = sparse_mask_v.unsqueeze(-1) & fine_mask_v #loss_mask是细分辨率的mask
                #loss_mask_v = sparse_mask_v.unsqueeze(-1)
                
                loss_v = loss_func(
                    torch.masked_select(spec_output_rollout_v, loss_mask_v),
                    torch.masked_select(spec_label_v, loss_mask_v),
                ).mean()
                #val_loss_sum += loss_v.item() #原来val_loss_sum在这里汇总，移到后面

                epoch_val_swh_loss = 0.0;swh_mask_v = torch.tensor([False]) #weighting LWF
                if swh_label_v is not None and swh_weight > 0:
                    #swh_label_v = swh_label_v.flip(-1)
                    swh_mask_v = torch.isfinite(swh_label_v)
                    if swh_mask_v.any():
                        swh_pred_v = _spectra_to_swh(spec_output_rollout_v, model)
                        loss_swh_v = loss_func(
                            torch.masked_select(swh_pred_v, swh_mask_v),
                            torch.masked_select(swh_label_v, swh_mask_v),
                        ).mean()
                        if torch.isnan(loss_swh_v):
                            loss_swh_v = torch.tensor(0.0, device=device)
                        val_swh_loss_sum += loss_swh_v.item()
                        val_swh_batches += 1

                epoch_val_buoy_loss = 0.0; buoy_valid_v = torch.tensor([False]) #weighting LWF
                if buoy_swh_v is not None and buoy_mask_v is not None and buoy_weight > 0:  #SHC
                    buoy_valid_v = buoy_mask_v.bool() & torch.isfinite(buoy_swh_v) & (buoy_swh_v != 0)  #SHC
                    if buoy_valid_v.any():  #SHC
                        buoy_pred_v = _spectra_to_swh(spec_output_rollout_v, model)  #SHC
                        loss_buoy_v = loss_func(  #SHC
                            torch.masked_select(buoy_pred_v, buoy_valid_v),  #SHC
                            torch.masked_select(buoy_swh_v, buoy_valid_v),  #SHC
                        ).mean()  #SHC
                        if torch.isnan(loss_buoy_v):  #SHC
                            loss_buoy_v = torch.tensor(0.0, device=device)  #SHC
                        val_buoy_loss_sum += loss_buoy_v.item()  #SHC
                        val_buoy_batches += 1  #SHC

                s1 = torch.log(torch.std(torch.masked_select(spec_output_rollout_v, loss_mask_v)- torch.masked_select(spec_label_v, loss_mask_v))**2)
                s2 = torch.log(torch.std(torch.masked_select(swh_pred_v, swh_mask_v)- torch.masked_select(swh_label_v, swh_mask_v))**2) if swh_mask_v.any() else torch.tensor(0.0, device=device)
                s3 = torch.log(torch.std(torch.masked_select(buoy_pred_v, buoy_valid_v)- torch.masked_select(buoy_swh_v, buoy_valid_v))**2) if buoy_valid_v.any() else torch.tensor(0.0, device=device)
                total_val_loss = loss_v*torch.exp(-s1) + epoch_val_swh_loss*torch.exp(-s2) + epoch_val_buoy_loss*torch.exp(-s3) + s1 + s2 + s3     #LWF, multiple-task
                val_loss_sum += total_val_loss.item() #新的val_loss_sum在这里汇总
        
        epoch_val_loss = val_loss_sum / len(val_loader)
        epoch_val_swh_loss = val_swh_loss_sum / max(val_swh_batches, 1)
        epoch_val_buoy_loss = val_buoy_loss_sum / max(val_buoy_batches, 1)  #SHC

        train_losses.append(epoch_train_loss)
        val_losses.append(epoch_val_loss)
        learning_rates.append(scheduler.get_last_lr()[0])
        logger.info(
            f"Epoch {epoch+1} Summary: Train Loss: {epoch_train_loss:.2e}, Val Loss: {epoch_val_loss:.2e}"
            f"Val s1: {s1.item():.2e}, Val s2: {s2.item():.2e}, Val s3: {s3.item():.2e}"
        )

        if total_val_loss < best_val_loss:
            best_val_loss = total_val_loss
            model_path = os.path.join(save_dir, 'best_model.pth')
            torch.save(model.state_dict(), model_path)
            logger.info(f"Validation loss improved to {best_val_loss:.6f}. Model saved to {model_path}")
            early_stop_counter = 0
        else:
            early_stop_counter += 1
            logger.info(f"Validation loss did not improve. Early stopping counter: {early_stop_counter}/{patience}")
        if early_stop_counter >= patience:
            logger.info("Early stopping triggered.")
            break
        scheduler.step()

    logger.info(f"Training Finished! Best validation loss: {best_val_loss:.6f}")
    logger.info("Creating training visualization report...")
    visualization_dir = os.path.join(save_dir, "training_visualization")
    create_training_summary_report(
        train_losses=train_losses, val_losses=val_losses, learning_rates=learning_rates,
        save_dir=visualization_dir, logger=logger,
    )
    return train_losses, val_losses, learning_rates

def parse_args():
    """Parse command line arguments for source-data training."""
    parser = argparse.ArgumentParser(description='Neural Wave Model Training')
    parser.add_argument('--spectrum-dir', type=str, required=True, help='Directory of spectrum NetCDF/GRIB files')
    parser.add_argument('--wave-nc', type=str, required=True, help='Path to ERA5 wave NetCDF')
    parser.add_argument('--wind-nc', type=str, required=True, help='Path to ERA5 wind NetCDF')
    parser.add_argument('--altimetry-nc', type=str, default=None, help='Optional altimetry NetCDF with SWH observations')
    parser.add_argument('--bathymetry-nc', type=str, default=None, help='Optional 0.05-degree bathymetry NetCDF with a depth variable')  #hsm
    parser.add_argument('--buoy-nc', type=str, default=None, help='Path to preprocessed buoy NetCDF with SWH observations')  #shc
    parser.add_argument('--lon', type=float, nargs=2, default=None, metavar=('MIN', 'MAX'), help='Optional longitude subset')
    parser.add_argument('--lat', type=float, nargs=2, default=None, metavar=('MAX', 'MIN'), help='Optional latitude subset')  #TODO
    parser.add_argument('--swh-weight', type=float, default=0.01, help='Weight for optional altimetry SWH loss')
    parser.add_argument('--buoy-weight', type=float, default=0.01, help='Weight for optional buoy SWH loss')  #SHC
    parser.add_argument('--start-date', type=str, required=True, help="Start datetime, e.g., '2022-01-03 00:00:00'")
    parser.add_argument('--end-date', type=str, required=True, help="End datetime, e.g., '2022-01-07 23:00:00'")
    parser.add_argument('--config-file', type=str, default="./model_configs/model_cnnfusion.gin", help='Path to gin configuration file')
    parser.add_argument('--save-dir', type=str, default=None, help='Directory to save model (auto-generated if not specified)')
    parser.add_argument('--lead-time', type=int, default=3, help='Lead time for prediction')
    parser.add_argument(
        '--sample-interval',
        type=int,
        default=1,
        help='Interval in hours between sample start times; each rollout remains hourly-continuous',
    )
    parser.add_argument(
        '--target-dx',#HSM
        type=float,
        default=None,
        help='Optional dense-grid spacing in degrees (e.g. 0.05). Requires --lon/--lat; interpolates spectrum and forcings onto a regular grid.',
    )
    parser.add_argument('--batch-size', type=int, default=8, help='Batch size for training')
    parser.add_argument('--epochs', type=int, default=50, help='Number of training epochs')
    parser.add_argument('--learning-rate', type=float, default=5e-4, help='Learning rate for optimizer')
    parser.add_argument('--patience', type=int, default=10, help='Early stopping patience')
    parser.add_argument('--train-split-ratio', type=float, default=0.9, help='Train/validation split ratio')
    parser.add_argument('--num-workers', type=int, default=8, help='Number of workers for data loading')
    parser.add_argument('--device', type=str, default="cuda:1", help='Device to use for training (e.g., cuda:0, cpu)')
    parser.add_argument('--rescale-forcings', action='store_true', help='Use raw normalized forcing values')
    parser.add_argument('--norm-stats-path', type=str, default="./data/data_train_norm_stats.json", help='Path to normalization statistics JSON file')
    parser.add_argument('--spec-norm-path', type=str, default=None, help='Path to per-frequency spectrum normalization NetCDF')
    parser.add_argument('--sparse-mask-path', type=str, default=None, help='Path to sparse mask file (.nc) for training')
    parser.add_argument('--input-norm-path', type=str, default=None, help='Path to parameterization input normalization stats JSON')
    parser.add_argument('--seed', type=int, default=42, help='Global random seed for reproducibility')
    parser.add_argument('--deterministic', action='store_true', help='Enable deterministic algorithms (may impact performance)')
    parser.add_argument('--checkpoint', type=str, default=None, help='Checkpoint of pretrained network if continuing training')
    parser.add_argument('--freeze-classes', type=str, default="", help='Comma-separated class names to freeze')
    parser.add_argument('--freeze-attr', type=str, default=None, help='Optional submodule attribute name to freeze within matched classes')
    parser.add_argument('--compile', dest='compile', action='store_true', default=True, help='Enable torch.compile for model (default: enabled)')
    parser.add_argument('--no-compile', dest='compile', action='store_false', help='Disable torch.compile (fallback to eager)')
    parser.add_argument('--cache-root', type=str, default=None, help='Cache root directory; default: <repo parent>/cache_from_source')
    return parser.parse_args()

if __name__ == '__main__':
    args = parse_args()
    # Set seeds before any randomness (added)
    set_global_seed(args.seed, deterministic=args.deterministic)

    lon = tuple(args.lon) if args.lon is not None else None
    lat = tuple(args.lat) if args.lat is not None else None
    args.lon = lon
    args.lat = lat

    # Set up save directory
    if args.save_dir is None:
        config_name = os.path.splitext(os.path.basename(args.config_file))[0]
        args.save_dir = os.path.join("./saved_models", config_name)
    os.makedirs(args.save_dir, exist_ok=True)
    #在这里补充：创建文件夹后，把train_from_source.py文件复制到文件夹中
    import shutil
    shutil.copy("train_from_source.py", args.save_dir)

    device = torch.device(args.device if torch.cuda.is_available() else "cpu")
    logger = create_logger()
    logger.info(f"Using device: {device}")
    logger.info(f"Training configuration: {vars(args)}")
    logger.info(f"Seeding with seed={args.seed}, deterministic={args.deterministic}")  # added
    logger.info(f"Spatial subset: lon={lon}, lat={lat}")

    logger.info(f"Loading gin config from {args.config_file}")
    gin.clear_config()
    if args.config_file and os.path.exists(args.config_file):
        gin.parse_config_file(args.config_file)
        logger.info("Gin config loaded successfully")
    else:
        logger.warning(f"Gin config file not found: {args.config_file}")

    spec_norm = load_spec_norm_params(args.spec_norm_path, device) if args.spec_norm_path else None
    if spec_norm is not None:
        logger.info(f"Loaded spectrum normalization params from {args.spec_norm_path}")

    # Source-data loaders (from raw spectrum + ERA5 wave/wind)
    train_loader, val_loader = create_train_val_dataloaders_from_source(
        spectrum_dir=args.spectrum_dir,
        wave_nc=args.wave_nc,
        wind_nc=args.wind_nc,
        altimetry_nc=args.altimetry_nc,  #by LWF
        bathymetry_nc=args.bathymetry_nc,  #hsm
        buoy_nc=args.buoy_nc,  #shc
        lon=lon,
        lat=lat,
        start_date=args.start_date,
        end_date=args.end_date,
        lead_time=args.lead_time,
        sample_interval=args.sample_interval,
        batch_size=args.batch_size,
        train_split_ratio=args.train_split_ratio,
        num_workers=args.num_workers,
        rescale_forcings=args.rescale_forcings,
        norm_stats_path=args.norm_stats_path,
        sparse_mask_path=args.sparse_mask_path,
        seed=args.seed,
        target_dx=args.target_dx, #by HSM
    )

    # Build cache once then switch loaders to cached npy-backed dataset for subsequent epochs
    train_loader, val_loader, ds_obj_cached = maybe_prepare_cache(args, train_loader, val_loader)
    ds_obj = ds_obj_cached if ds_obj_cached is not None else train_loader.dataset

    # Use dataset-exposed coordinates for environment setup
    lon = getattr(ds_obj, 'spec_lon', None)
    lat = getattr(ds_obj, 'spec_lat', None)
    if lon is None or lat is None:
        raise ValueError("spec_lon/spec_lat not available from training dataset")
    if args.target_dx is not None:#HSM
        logger.info(
            f"Dense-grid interpolation enabled: target_dx={args.target_dx}°, "
            f"model grid lon={len(lon)} lat={len(lat)}"
        )
    theta = np.arange(7.5, 352.5 + 15, 15)
    freq = np.full(30, 0.03453) * (1.1 ** np.arange(0, 30))

    logger.info(f"Dataset dimensions - Lon: {len(lon)}, Lat: {len(lat)}, Theta: {len(theta)}, Freq: {len(freq)}")

    logger.info("Initializing NeuralWave model...")
    model = NeuralWave()

    logger.info("Setting wave environment parameters...")
    model.set_wave_environment(
        lon=torch.tensor(lon, dtype=torch.float32, device=device),
        lat=torch.tensor(lat, dtype=torch.float32, device=device),
        theta=torch.tensor(((180 - theta) % 360) * torch.pi / 180.0, dtype=torch.float32, device=device),
        freq=torch.tensor(freq, dtype=torch.float32, device=device)
    )

    input_norm = None
    if args.input_norm_path is not None:
        norm_path = os.path.abspath(args.input_norm_path)
        param = getattr(model, "parameterization", None)
        if param is None or not hasattr(param, "compute_input_norm"):
            logger.info("当前参数化不支持输入归一化，跳过 input_norm")
        else:
            if os.path.exists(norm_path):
                input_norm = load_input_norm(norm_path, device)
                logger.info(f"加载已有输入归一化参数: {norm_path}, mode={input_norm.get('mode', 'scale')}")
            else:
                logger.info(f"未找到归一化参数，将基于缓存数据计算并保存到: {norm_path}")
                stats = param.compute_input_norm(train_loader, model, device)
                if stats is NotImplemented:
                    logger.info("当前参数化未实现 compute_input_norm，跳过输入归一化")
                else:
                    # Handle both MLP (min, scale, mode) and UNet (min, scale, mode, features) returns
                    if len(stats) == 3:
                        # MLP: (min_vals, scale, mode)
                        min_vals, scale, mode = stats
                        features = None
                    else:
                        # UNet: (min_vals, scale, mode, features)
                        min_vals, scale, mode, features = stats

                    save_input_norm(norm_path, scale, min_vals=min_vals, mode=mode, features=features)
                    input_norm = {"mode": mode, "scale": scale.to(device), "min": min_vals.to(device)}
                    if features is not None:
                        input_norm["features"] = features
                    logger.info(f"已计算并保存输入归一化参数: mode={mode}, features={features}")
    if args.compile:
        model = torch.compile(model.to(device))
    else:
        model = model.to(device)

    if args.checkpoint is not None:
        state_dict = torch.load(args.checkpoint, map_location=device)
        if not args.compile:
            prefix = "_orig_mod." #去除前缀
            state_dict = {k[len(prefix):]: v for k, v in state_dict.items() if k.startswith(prefix)} or state_dict
        model.load_state_dict(state_dict)
        logger.info(f"Loaded checkpoint from {args.checkpoint} to continue training.")
    logger.info("Wave environment parameters set successfully")

    if args.freeze_classes:
        # parse list
        classes = [c.strip() for c in args.freeze_classes.split(',') if c.strip()]
        if classes:
            n_params, n_mods = set_trainable_by_class(
                model=model,
                class_names=classes,
                requires_grad=False,
                attr=args.freeze_attr,
                set_eval=True,
            )
            logger.info(f"[Freeze] Frozen {n_params} params in {n_mods} modules. Classes={classes}, attr={args.freeze_attr}")
        else:
            logger.info("[Freeze] freeze-classes provided but empty after parsing; skip freezing.")
    train_model(
        train_loader=train_loader,
        val_loader=val_loader,
        model=model,
        lead_time=args.lead_time,
        epochs=args.epochs,
        lr=args.learning_rate,
        patience=args.patience,
        save_dir=args.save_dir,
        device=device,
        spec_norm=spec_norm,
        input_norm=input_norm,
        swh_weight=args.swh_weight,
        buoy_weight=args.buoy_weight,  #SHC
    )

