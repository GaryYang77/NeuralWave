# -*- coding: utf-8 -*-
"""
Created on 2026-01-08

@author: Yang

频段级海浪谱归一化参数计算工具

本脚本实现 FreqWiseSpecNorm 类，用于对海浪谱数据按频段（frequencyNumber）
进行归一化参数计算。采用两遍扫描法：
  - 第一遍：计算各频段的均值 (mean)
  - 第二遍：基于均值计算各频段的标准差 (std)

支持多个数据集目录联合计算，排除陆地 NaN 值，输出包含 mean/std/sample_count/frequency_hz 的 NetCDF 文件。
"""

import os
from datetime import datetime
from typing import List, Dict, Tuple

import numpy as np
import xarray as xr
from tqdm import tqdm


class FreqWiseSpecNorm:
    """
    频段级海浪谱归一化器

    针对海浪谱数据的 30 个频段分别计算归一化参数（mean, std）。
    采用两遍扫描法，逐文件处理以避免内存溢出。

    Attributes:
        nc_dirs (List[str]): 包含 wave_spectrum_nc_YYYY 格式的目录列表
        n_freq (int): 频段数量，默认 30
        freq_base (float): 基础频率，默认 0.03453 Hz
        freq_ratio (float): 频率递增比例，默认 1.1
    """

    def __init__(self, nc_dirs: List[str], n_freq: int = 30):
        """
        初始化归一化器

        Args:
            nc_dirs: 数据目录路径列表，每个目录应包含日期子文件夹（如 20220101/）
            n_freq: 频段数量，默认 30
        """
        self.nc_dirs = nc_dirs
        self.n_freq = n_freq
        self.freq_base = 0.03453  # Hz
        self.freq_ratio = 1.1

        # 计算原始频率值
        self.frequency_hz = self.freq_base * (self.freq_ratio ** np.arange(self.n_freq))

        # 缓存收集到的文件列表
        self._nc_files: List[str] = []

    def collect_all_nc_files(self) -> List[str]:
        """
        遍历所有输入目录，递归收集 wave_spectrum_*.nc 文件

        Returns:
            所有 nc 文件的绝对路径列表
        """
        nc_files = []

        for nc_dir in self.nc_dirs:
            if not os.path.isdir(nc_dir):
                print(f"警告: 目录不存在，跳过 - {nc_dir}")
                continue

            # 遍历日期子文件夹（如 20220101, 20220102, ...）
            for entry in sorted(os.listdir(nc_dir)):
                day_dir = os.path.join(nc_dir, entry)
                if not os.path.isdir(day_dir):
                    continue

                # 收集该日期文件夹下的所有 nc 文件
                for fname in sorted(os.listdir(day_dir)):
                    if fname.startswith("wave_spectrum_") and fname.endswith(".nc"):
                        nc_files.append(os.path.join(day_dir, fname))

        self._nc_files = nc_files
        print(f"共收集到 {len(nc_files)} 个 NC 文件")
        return nc_files

    def _load_spectrum_data(self, nc_path: str) -> np.ndarray:
        """
        加载单个 nc 文件的海浪谱数据

        Args:
            nc_path: nc 文件路径

        Returns:
            d2fd 数据数组，维度 [directionNumber, frequencyNumber, lat, lon]
            注意：ERA5存储的是log10值，此处已转换为真实谱能值
        """
        ds = xr.open_dataset(nc_path)

        # 获取主数据变量（d2fd 或其他可能的名称）
        data_var = None
        for v in ds.data_vars:
            vl = v.lower()
            if vl in ("d2fd", "2dfd", "2d_wave_spectra_single_msl"):
                data_var = v
                break
        if data_var is None:
            data_var = list(ds.data_vars.keys())[0]

        data_log = ds[data_var].values  # [directionNumber, frequencyNumber, lat, lon]
        ds.close()

        # ERA5海浪谱存储的是log10值，转换为真实谱能值
        # 注意：NaN值在10**运算后仍为NaN，无需特殊处理
        data = np.power(10.0, data_log)

        return data

    def _compute_freq_mean(self) -> np.ndarray:
        """
        第一遍扫描：计算各频段的均值

        Returns:
            各频段均值数组，shape = (n_freq,)
        """
        # 累加器：各频段的总和与有效样本计数
        freq_sum = np.zeros(self.n_freq, dtype=np.float64)
        freq_count = np.zeros(self.n_freq, dtype=np.int64)

        print("\n[第一遍扫描] 计算各频段均值...")
        for nc_path in tqdm(self._nc_files, desc="计算均值", unit="file"):
            try:
                data = self._load_spectrum_data(nc_path)
                # data shape: [directionNumber, frequencyNumber, lat, lon]
                n_dir, n_freq, n_lat, n_lon = data.shape

                # 1. 创建陆地掩码：整个谱(24*30)都是NaN的点为陆地
                # 检查每个空间点是否所有方向和频段都是NaN
                land_mask = np.all(np.isnan(data), axis=(0, 1))  # shape: (n_lat, n_lon)

                # 2. 创建海洋掩码
                ocean_mask = ~land_mask  # shape: (n_lat, n_lon)

                # 3. 对整个数据的NaN填充为0（向量化操作，无需循环）
                data_filled = np.nan_to_num(data, nan=0.0)

                # 4. 对每个频段，只统计海洋点的数据
                for i in range(self.n_freq):
                    # 提取第 i 个频段的所有方向数据
                    freq_data = data_filled[:, i, :, :]  # shape: (n_dir, n_lat, n_lon)

                    # 只提取海洋点的数据
                    ocean_data = freq_data[:, ocean_mask]  # shape: (n_dir, n_ocean_points)

                    # 累加海洋点的总和和计数
                    freq_sum[i] += np.sum(ocean_data)
                    freq_count[i] += ocean_data.size

            except Exception as e:
                tqdm.write(f"警告: 读取文件失败 {nc_path}: {e}")
                continue

        # 计算均值
        freq_mean = np.where(freq_count > 0, freq_sum / freq_count, 0.0)
        return freq_mean

    def _compute_freq_std(self, freq_mean: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
        """
        第二遍扫描：基于已知均值计算各频段的标准差

        Args:
            freq_mean: 第一遍计算得到的各频段均值

        Returns:
            (freq_std, sample_count) 元组
            - freq_std: 各频段标准差数组，shape = (n_freq,)
            - sample_count: 各频段有效样本数，shape = (n_freq,)
        """
        # 累加器：平方差总和与计数
        freq_sq_sum = np.zeros(self.n_freq, dtype=np.float64)
        freq_count = np.zeros(self.n_freq, dtype=np.int64)

        print("\n[第二遍扫描] 计算各频段标准差...")
        for nc_path in tqdm(self._nc_files, desc="计算标准差", unit="file"):
            try:
                data = self._load_spectrum_data(nc_path)
                # data shape: [directionNumber, frequencyNumber, lat, lon]
                n_dir, n_freq, n_lat, n_lon = data.shape

                # 1. 创建陆地掩码：整个谱(24*30)都是NaN的点为陆地
                land_mask = np.all(np.isnan(data), axis=(0, 1))  # shape: (n_lat, n_lon)

                # 2. 创建海洋掩码
                ocean_mask = ~land_mask  # shape: (n_lat, n_lon)

                # 3. 对整个数据的NaN填充为0（向量化操作，无需循环）
                data_filled = np.nan_to_num(data, nan=0.0)

                # 4. 对每个频段，只统计海洋点的数据
                for i in range(self.n_freq):
                    # 提取第 i 个频段的所有方向数据
                    freq_data = data_filled[:, i, :, :]  # shape: (n_dir, n_lat, n_lon)

                    # 只提取海洋点的数据
                    ocean_data = freq_data[:, ocean_mask]  # shape: (n_dir, n_ocean_points)

                    # 累加 (x - mean)^2
                    diff = ocean_data - freq_mean[i]
                    freq_sq_sum[i] += np.sum(diff ** 2)
                    freq_count[i] += ocean_data.size

            except Exception as e:
                tqdm.write(f"警告: 读取文件失败 {nc_path}: {e}")
                continue

        # 计算标准差
        freq_std = np.where(freq_count > 0, np.sqrt(freq_sq_sum / freq_count), 0.0)
        return freq_std, freq_count

    def compute_stats(self) -> Dict[str, np.ndarray]:
        """
        执行两遍扫描，计算所有频段的归一化参数

        Returns:
            包含以下键的字典:
            - freq_mean: 各频段均值 (n_freq,)
            - freq_std: 各频段标准差 (n_freq,)
            - sample_count: 各频段有效样本数 (n_freq,)
            - frequency_hz: 原始频率值 (n_freq,)
        """
        # 收集文件
        if not self._nc_files:
            self.collect_all_nc_files()

        if not self._nc_files:
            raise ValueError("未找到任何 NC 文件，请检查输入目录路径")

        # 第一遍：计算均值
        freq_mean = self._compute_freq_mean()

        # 第二遍：计算标准差
        freq_std, sample_count = self._compute_freq_std(freq_mean)

        stats = {
            "freq_mean": freq_mean,
            "freq_std": freq_std,
            "sample_count": sample_count,
            "frequency_hz": self.frequency_hz,
        }

        # 打印摘要
        self._print_summary(stats)

        return stats

    def _print_summary(self, stats: Dict[str, np.ndarray]):
        """打印各频段统计摘要"""
        print("\n" + "=" * 70)
        print("频段级归一化参数摘要")
        print("=" * 70)
        print(f"{'频段':<6} {'频率(Hz)':<12} {'均值':<18} {'标准差':<18} {'样本数':<15}")
        print("-" * 70)

        for i in range(self.n_freq):
            print(
                f"{i:<6} {stats['frequency_hz'][i]:<12.6f} "
                f"{stats['freq_mean'][i]:<18.10e} "
                f"{stats['freq_std'][i]:<18.10e} "
                f"{stats['sample_count'][i]:<15,}"
            )

        print("=" * 70)
        print(f"总文件数: {len(self._nc_files)}")
        print(f"数据源目录: {self.nc_dirs}")
        print("=" * 70)

    def save_to_nc(self, stats: Dict[str, np.ndarray], output_path: str):
        """
        将归一化参数保存为 NetCDF 文件

        Args:
            stats: compute_stats() 返回的统计字典
            output_path: 输出文件路径
        """
        # 确保输出目录存在
        output_dir = os.path.dirname(output_path)
        if output_dir and not os.path.exists(output_dir):
            os.makedirs(output_dir, exist_ok=True)

        # 创建 xarray Dataset
        ds = xr.Dataset(
            data_vars={
                "freq_mean": (
                    ["frequencyNumber"],
                    stats["freq_mean"],
                    {
                        "long_name": "Per-frequency mean of wave spectra",
                        "units": "m**2 s radian**-1",
                        "description": "Mean value for each frequency bin, computed over all directions, locations, and time steps",
                    },
                ),
                "freq_std": (
                    ["frequencyNumber"],
                    stats["freq_std"],
                    {
                        "long_name": "Per-frequency standard deviation of wave spectra",
                        "units": "m**2 s radian**-1",
                        "description": "Standard deviation for each frequency bin, computed over all directions, locations, and time steps",
                    },
                ),
                "sample_count": (
                    ["frequencyNumber"],
                    stats["sample_count"],
                    {
                        "long_name": "Number of valid samples per frequency bin",
                        "units": "1",
                        "description": "Count of non-NaN samples used for computing mean and std",
                    },
                ),
                "frequency_hz": (
                    ["frequencyNumber"],
                    stats["frequency_hz"],
                    {
                        "long_name": "Wave frequency",
                        "units": "Hz",
                        "description": "Center frequency of each bin, computed as 0.03453 * 1.1^i",
                    },
                ),
            },
            coords={
                "frequencyNumber": (
                    ["frequencyNumber"],
                    np.arange(1, self.n_freq + 1),
                    {
                        "long_name": "Frequency bin index",
                        "units": "1",
                    },
                ),
            },
            attrs={
                "Conventions": "CF-1.6",
                "title": "Frequency-wise normalization parameters for wave spectra",
                "institution": "DataCollectionAndPreprocess",
                "source_dirs": str(self.nc_dirs),
                "total_files": len(self._nc_files),
                "creation_time": datetime.now().isoformat(),
                "description": (
                    "Normalization parameters (mean, std) computed per frequency bin. "
                    "Use these to normalize wave spectra: normalized = (x - mean) / std"
                ),
                "freq_formula": "frequency_hz[i] = 0.03453 * 1.1^i, i = 0..29",
            },
        )

        # 设置编码
        encoding = {
            "freq_mean": {"dtype": "float64", "zlib": True, "complevel": 4},
            "freq_std": {"dtype": "float64", "zlib": True, "complevel": 4},
            "sample_count": {"dtype": "int64", "zlib": True, "complevel": 4},
            "frequency_hz": {"dtype": "float64", "zlib": True, "complevel": 4},
        }

        ds.to_netcdf(output_path, format="NETCDF4", encoding=encoding)
        print(f"\n归一化参数已保存至: {output_path}")


def run_freq_wise_normalization(nc_dirs: List[str], output_path: str):
    """
    执行频段级归一化参数计算的便捷函数

    Args:
        nc_dirs: 数据目录路径列表
        output_path: 输出 nc 文件路径
    """
    normalizer = FreqWiseSpecNorm(nc_dirs)
    stats = normalizer.compute_stats()
    normalizer.save_to_nc(stats, output_path)


if __name__ == "__main__":
    # ==================== 配置区 ====================
    # 输入目录列表：可以包含多个 wave_spectrum_nc_YYYY 格式的目录
    # 这些目录下应包含日期子文件夹（如 20220101/），每个子文件夹包含 wave_spectrum_*.nc 文件
    NC_DIRS = [
        "./data/SouthChinaSea/wave_spectrum_nc_2022",
        # 可以添加更多目录，例如：
        # "./data/EastPacificSpec/wave_spectrum_nc_2022",
        # "./data/SouthIndianOceanSpec_clipped/wave_spectrum_nc_2022",
    ]

    # 输出文件路径
    OUTPUT_PATH = "./normalization_params/freq_wise_norm_SouthChinaSea_2022.nc"
    # ================================================

    print("=" * 70)
    print("频段级海浪谱归一化参数计算")
    print("=" * 70)
    print(f"输入目录: {NC_DIRS}")
    print(f"输出文件: {OUTPUT_PATH}")
    print("=" * 70)

    run_freq_wise_normalization(NC_DIRS, OUTPUT_PATH)

    print("\n完成!")
