# Frequency-wise spectrum normalization parameters

Example normalization files used by the training launchers:

- `freq_wise_norm_SouthChinaSea_2022.nc`
- `freq_wise_norm_EastPacificSpec_2022.nc`
- `freq_wise_norm_SouthIndianOceanSpec_2022.nc`

Each file contains the per-frequency `freq_mean` and `freq_std` used during
training. They are provided as examples so that the training pipeline can be
run end-to-end. The files were generated with
[`compute_spectrum_normalization.py`](../../../compute_spectrum_normalization.py).
