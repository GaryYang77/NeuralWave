# AgentRecord

## 2026-08-30：将 `_hsm` 加密网格插值整合进新版 source 训练/推理

### 背景
`dataset_source_hsm.py` / `train_from_source_hsm.py` 基于略早期代码，实现了区域 **加密模拟**（把 ERA5 0.5°/0.25° 谱与强迫场插到规则 0.05° 网格）。其余代码已是新版。本次把该能力并入新代码，而不是继续维护 `_hsm` 副本。

项目原先没有 `AgentRecord.md`，因此没有可对照的重复工作记录。

### `_hsm` 相对当时主线的实质改动
1. 给定 `--lon/--lat` 后，用 `dx=0.05` 生成规则 `target_lon` / `target_lat`（经度西→东，纬度南→北）。
2. 谱（GRIB）以及 ERA5 `wmb` / `u10` / `v10` 线性插值到该网格。
3. 插值后不再做风场 `0.25→0.5` 的 `::2` 抽点。
4. `train_from_source_hsm.py` 用同一套 `linspace` 覆盖 `ds_obj.spec_lon/spec_lat`，保证模型网格与张量一致。

未并入的部分（属于旧稿调试或与加密无关）：
- 训练循环里大段 matplotlib 可视化注释
- `swh_weight > 0` 时即使没有高度计也算 SWH 的写法
- HSM 里 `WaveInferDataset` 实际未做插值（且 `__getitem__` 缩进有问题）
- HSM 的 `spec_lon` 在 `_align_spatial_grids` 后又被原生谱坐标覆盖，训练脚本只好再算一遍网格

### 整合方式（新代码）
新增可选参数 `--target-dx`（默认 `None`，行为与整合前完全一致）。传入例如 `0.05` 且同时给 `--lon/--lat` 时启用加密网格。

- `dataset_source.py`：按 `_hsm` 范例在 `__init__` / `__getitem__` 内联 `linspace` + `.interp`，不另抽短函数；`WaveSequenceDataset`、`WaveInferDataset`、`StepWiseDataProvider`、`E2EPrecacheBuilder` 均支持 `target_dx`；对齐后把 `spec_lon` / `spec_lat` 设为加密网格
- `dataloader_source.py`：训练/推理 loader 与 cache key 带上 `target_dx`
- `train_from_source.py` / `inference_from_source.py` / `inference_E2E.py` / `scripts/build_e2e_pre_cache.py`：增加 `--target-dx`（E2E 同时补了 `--lon/--lat`）

### 后续修正（同日）
去掉 `build_regular_target_grid` / `_spectrum_values` / `_interp_forcing_to_target` 等过短辅助函数，改为与 `_hsm` 一致的内联写法。

### 使用
```bash
python train_from_source.py \
  --lon 116 124 --lat 30 20 \
  --target-dx 0.05 \
  ...
```

推理/E2E 必须使用与训练相同的 `--lon/--lat/--target-dx`。

### 2026-08-30：`run_train_hsm.sh` 接入 `--target-dx` / `--sample-interval`
- 默认 `TARGET_DX=0.05`、`SAMPLE_INTERVAL=1`
- 支持 CLI 覆盖；`TARGET_DX` 为空字符串时不向 `train_from_source.py` 传 `--target-dx`

### 2026-08-30：推理侧对齐训练的区域网格用法
`inference_from_source.py` 早先已接 `--target-dx`。本次与 `train_from_source.py` 对齐：加载 dataset 后用 `spec_lon` / `spec_lat` 建模型网格，并在 `target_dx` 非空时打 `#HSM` 日志。

`scripts/run_infer_hsm.sh`：默认 `TARGET_DX=0.05`，支持 `--target-dx`；为空则不传，走原生网格。

## 2026-09-01：`dataloader_source.py` 调试入口对齐当前推理配置

`dataset_source.py` 末尾已有 `WaveSequenceDataset` 调试 `__main__`（日期/高度计路径更旧）。本次按当前 `inference_from_source.py` 命令改写 `dataloader_source.py` 的 `__main__`：直接构造 `WaveSequenceDataset`（不走 cache / DataLoader），便于 Spyder 在 `__getitem__` 下断点。

硬编码配置：`--spectrum-dir ../data/RawSpectrum`，`2022-02-03~02-04`，`--lon 116 124 --lat 30 20 --target-dx 0.05`，`--altimetry-nc ../data/altimetry_no_al_TWS_2022.nc`，`--sample-indices 0,3`，`--lead-time 3`。

Spyder：`%runfile D:/03-WorkingSync/NeuralWave_Regional/dataloader_source.py --wdir D:/03-WorkingSync/NeuralWave_Regional`

## 2026-09-23：并入 shc 的水深 NetCDF 与浮标 SWH

与 2026-08-30 的 `--target-dx` 加密网格、2026-09-01 的 dataloader 调试入口不是同一项工作。本次只把 shc 的两块数据处理接进现有 Regional 算法，不改加密网格、`--sample-interval`、E2E 预缓存、GSE、谱轴转置和 `torch.compile` 默认行为。

### 水深（`#hsm` / 未标注行补 `#shc`）
- 新参数 `--bathymetry-nc`。文件需含 `depth`。在已有 `target_lon` / `target_lat`（即同时给了 `--lon/--lat/--target-dx`）上做 nearest 选取，容差 `0.0250001`，再沿预报时效广播。
- 未给目标网格时直接报错。不再采用 shc「只要给了 lon/lat 就强制 0.05°」的写法。
- 使用外部水深时，海陆掩膜只由水深 NaN 决定；否则仍是 ERA5 `wmb` 与风场 NaN 的并集。
- 训练、source 推理、E2E（`StepWiseDataProvider` / `E2EPrecacheBuilder` / `scripts/build_e2e_pre_cache.py`）都接了该参数。预缓存空间签名仅在路径非空时写入 `bathymetry_nc`，旧缓存在不传水深时仍能匹配。
- `scripts/run_infer_e2e.sh` 未接线。E2E 请直接用 `inference_E2E.py --bathymetry-nc`。

### 浮标（`#shc` / `#SHC`）
- 新参数 `--buoy-nc`、`--buoy-weight`（默认 0.01）。对 `swh` 与 `buoy_mask` 做 reindex；时间轴保持 shc 的 `+ DateOffset(years=3)`。
- 有效点为 `buoy_mask` 为真、有限且非 0。损失是谱转 SWH 与浮标 SWH 的 MSE，按 `buoy_weight` 加到总损失和早停指标上。
- 只进训练与 source 推理的 batch / cache。推理指标仍丢弃浮标张量。E2E 不读浮标。
- cache key 在路径非空时追加 `_bathy_{文件名}`、`_buoy_{文件名}`，不写入 shc 的固定 `_res0.05`。

### 启动脚本
`scripts/run_train_hsm.sh`、`scripts/run_infer_hsm.sh` 增加上述可选参数，默认空字符串，不传则行为与合并前一致。`scripts/run_train_from_source.sh` 未改。

## 2026-09-24：推理输出浮标位置积分量（仿 swh_alt）

与 2026-09-23 的 `--buoy-nc` 训练接入相关，但补的是当时明确未做的推理侧：此前 unpack 后丢弃 `buoy_swh`/`buoy_mask`。

### 改动（`#LWF`）
- `inference_from_source.py`：保留浮标张量；有浮标数据时写入 `swh_buoy` / `mwd_buoy` / `mwp_buoy`（pred 为浮标掩膜下的谱积分量；`swh_buoy_true` 为浮标观测，`mwd/mwp_buoy_true` 为 ERA5 谱在浮标格点的积分量）；进度条与汇总日志增加 `swh_buoy` RMSE。
- `scripts/run_infer_hsm.sh`：默认 `BUOY_NC`、`TARGET_DX=0.05`，接线 `--buoy-nc` / `--bathymetry-nc`；`OUTPUT_PARAMS` 含 `swh_buoy,mwd_buoy,mwp_buoy`。

用法：`--buoy-nc PATH` 且 `--output-params` 含对应名（与 `swh_alt` 需 `--altimetry-nc` 同理）。

### 2026-09-24：`visualize_infer.py` 改为 3×2 散点图
在高度计面板后增加 `swh_buoy`（浮标观测 vs 预测 SWH），布局为 swh / mwd / mwp / swh_alt / swh_buoy / 空。输出文件改为 `scatter_3x2_comparison.png`。

## 2026-09-25：相对 `17f6811`（Regional）的 git 描述与摘要

上文 2026-08-30 至 2026-09-24 已按次记录加密网格、水深、浮标和散点图。本次只把**尚未提交的工作区**相对 `17f6811`（2026-09-02，说明仅为 `Regional`）收成一条可提交描述。核对代码后，有两处与 2026-09-23 记录不一致，摘要以代码为准：

- 训练 cache 目录名只追加 `_dx{target_dx}` 和 `_buoy_{文件名}`。水深路径写在 cache 元数据里，**不**进入目录名。只换水深文件时可能命中旧缓存。
- `scripts/build_e2e_pre_cache.py` 只接了 `--lon/--lat/--target-dx`，**没有** `--bathymetry-nc`。水深在 `inference_E2E.py` 和 `E2EPrecacheBuilder` 上。

建议提交说明：

```text
feat(regional): add dense-grid source training with bathymetry and buoy SWH

相对 17f6811（Regional，2026-09-02），把区域加密网格、外部水深和浮标 SWH
接进 source 训练与推理。不传这些参数时仍走原生 ERA5 网格。

- --target-dx 与 --lon/--lat 同时给出时，谱和 ERA5 强迫场线性插值到规则网格；
  模型使用插值后的 spec_lon/spec_lat。训练、source 推理、E2E 与预缓存签名都带上该间距。
- --bathymetry-nc 在该网格上 nearest 选取 depth（容差 0.0250001），并沿预报时效广播。
  给出水深后，海陆掩膜只由水深 NaN 决定。训练、source 推理和 inference_E2E.py 已接线。
  独立脚本 scripts/build_e2e_pre_cache.py 尚未接该参数。
- --buoy-nc 与 --buoy-weight（默认 0.01）把谱积分 SWH 与浮标 swh 的掩膜 MSE
  加进训练损失和早停指标。source 推理在 --output-params 含
  swh_buoy,mwd_buoy,mwp_buoy 时写出浮标位置积分量，并记录 swh_buoy RMSE。
  E2E 不读浮标。
- visualize_infer.py 改为 3×2 散点（swh / mwd / mwp / swh_alt / swh_buoy / 空），
  输出 scatter_3x2_comparison.png。
- 区域启动脚本 scripts/run_train_hsm.sh、scripts/run_infer_hsm.sh，
  以及 model_configs/Regional_model_mlpParam_c5_sdnEmb2_NNTend.gin
  （MLP 源汇项，SdnEmbeddings2，NeuralTheta / NeuralK tendency）。

dataset_source_hsm.py 与 train_from_source_hsm.py 是整合前的对照稿，不是运行入口。
scripts/run_infer_from_source.sh 只改了本机默认数据路径和 demo 模型，不属于上述功能。
```
