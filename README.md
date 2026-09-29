# NeuralWave

**NeuralWave** is a hybrid physics-AI framework for ocean wave modeling. It couples a differentiable numerical wave propagation physics core with deep neural networks to simulate the spatiotemporal evolution of full directional wave spectra. 

By embedding physical constraints—such as dispersion-governed propagation and energy conservation—into the training loop, NeuralWave preserves the fidelity of swell transport while leveraging the efficiency of deep learning for complex source-term parameterization (e.g., wind input, nonlinear interactions, and dissipation).

## 🌟 Key Features

- **Physics-AI Hybrid Architecture**: Seamlessly integrates the [WADEN](https://github.com/GaryYang77/waden.git) differentiable wave propagation engine with neural network parameterizations.
- **Full Spectral Evolution**: Predicts and evolves complete directional wave spectra, not just integrated bulk wave parameters.
- **End-to-End Online Training**: Neural source terms are trained directly through the solver's forward integration for optimal physical consistency.
- **High Performance**: Hardware-accelerated with GPU support, CUDA prefetching, TF32, and advanced model compilation.
- **Multiple Architectures**: Supports flexible model architectures including MLP, CNN, and U-Net.

## 🚀 Quick Start

### 1. Installation

Clone the repository and install the required dependencies:

```bash
git clone https://github.com/GaryYang77/NeuralWave.git
cd NeuralWave
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

### 2. Running Examples

We provide out-of-the-box shell scripts in the `examples/` directory utilizing demo data to help you get started immediately.

**Train a model from source data:**
```bash
bash examples/demo_train_from_source.sh
```

**Run standard inference:**
```bash
bash examples/demo_infer_from_source.sh
```

**Run end-to-end streaming inference:**
```bash
bash examples/demo_infer_e2e.sh
```

*Sample outputs will be generated in `examples/outputs/`.*

### Regional dense-grid (加密) training

Native ERA5 spectra are typically 0.5°. To interpolate a regional box onto a regular finer grid (HSM-style, e.g. 0.05°), pass `--lon/--lat` together with `--target-dx`. Spectrum, bathymetry, and wind are linearly interpolated onto that grid; wind is no longer downsampled from 0.25° to 0.5°. The model then uses the dense coordinates exposed by the dataset (`spec_lon` / `spec_lat`).

```bash
python train_from_source.py \
  --spectrum-dir ./data/RawSpectrum \
  --wave-nc ./data/global/ERA5_2022_wave_global.nc \
  --wind-nc ./data/global/ERA5_2022_wind_global.nc \
  --start-date '2022-01-01 00:00:00' \
  --end-date '2022-01-07 23:00:00' \
  --lon 116 124 --lat 30 20 \
  --target-dx 0.05 \
  --config-file ./model_configs/model_unetParam_c5.gin
```

`--target-dx` is optional. Omitting it keeps the previous native-grid crop behavior. Inference (`inference_from_source.py`, `inference_E2E.py`) must use the same `--lon/--lat/--target-dx` as training.

Optional external bathymetry: `--bathymetry-nc PATH` reads a NetCDF `depth` field and nearest-selects it onto the dense grid. It requires `--lon`, `--lat`, and `--target-dx`. With this file, the land/sea mask comes from depth NaNs. Without it, bathymetry stays the interpolated ERA5 `wmb` field. Pass the same path to training, source inference, and E2E (`inference_E2E.py`, `scripts/build_e2e_pre_cache.py`).

Optional buoy SWH: `--buoy-nc PATH` and `--buoy-weight` (default `0.01`) add a masked MSE between spectra-derived SWH and buoy `swh`. Training uses this as an extra loss. Source inference (`inference_from_source.py`) can also load the same NetCDF and, when `--output-params` includes `swh_buoy,mwd_buoy,mwp_buoy` (same pattern as `swh_alt`), write buoy-location integral parameters into `wave_parameters.nc`. E2E does not read buoys. `visualize_infer.py` plots a 3×2 scatter (swh / mwd / mwp / swh_alt / swh_buoy / empty) to `scatter_3x2_comparison.png`.

```bash
python train_from_source.py \
  --lon 116 124 --lat 30 20 --target-dx 0.05 \
  --bathymetry-nc ./data/bathy_0p05.nc \
  --buoy-nc ./data/buoy_swh.nc --buoy-weight 0.01 \
  ...
```

Regional dense-grid launchers:
- train: `bash scripts/run_train_hsm.sh` (defaults `--target-dx 0.05` and `--sample-interval 1`)
- infer: `bash scripts/run_infer_hsm.sh` (defaults `--target-dx 0.05`)

Debug `WaveSequenceDataset` with the current regional infer config (no cache, fetch sample 0):

```text
%runfile D:/03-WorkingSync/NeuralWave_Regional/dataloader_source.py --wdir D:/03-WorkingSync/NeuralWave_Regional
```

## Update since `Regional` (`17f6811`, 2026-09-02)

Uncommitted work on top of that snapshot. Omitting the new flags keeps the native ERA5 grid.

- **Dense grid**: `--target-dx` with `--lon` / `--lat` linearly interpolates spectra and ERA5 forcings onto a regular grid. Training, source inference, and E2E share that spacing.
- **Bathymetry**: `--bathymetry-nc` nearest-selects `depth` onto that grid. The land/sea mask then comes from depth NaNs. Wired in training, source inference, and `inference_E2E.py`. `scripts/build_e2e_pre_cache.py` accepts `--lon` / `--lat` / `--target-dx` only.
- **Buoy SWH**: `--buoy-nc` and `--buoy-weight` (default `0.01`) add a masked SWH MSE in training. Source inference can write `swh_buoy`, `mwd_buoy`, and `mwp_buoy`. E2E does not read buoys.
- **Plots**: `visualize_infer.py` writes a 3×2 scatter to `scatter_3x2_comparison.png`.
- **Launchers**: `scripts/run_train_hsm.sh`, `scripts/run_infer_hsm.sh`, and `model_configs/Regional_model_mlpParam_c5_sdnEmb2_NNTend.gin`.

Training cache directory names include `_dx{target_dx}` and `_buoy_{filename}`. The bathymetry path is stored in cache metadata and does not change the directory name.

## 📁 Repository Structure

- `neuralwave/`: Core neural network modules and architectures.
- `waden/` & `waden_hpc/`: Differentiable wave physics and HPC-optimized propagation cores.
- `model_configs/`: Gin configuration files defining model architectures and training hyper-parameters.
- `examples/`: Ready-to-use demo scripts and sample data for quick testing.

## Contact

- **Author**: Gary Yang
- **Email**: yanggy25@mail2.sysu.edu.cn
- **GitHub**: [@GaryYang77](https://github.com/GaryYang77)
