#!/usr/bin/env python
"""Build an hourly NPZ pre-cache for NeuralWave E2E inference."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path


REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from dataset_source import E2EPrecacheBuilder, make_e2e_pre_cache_name, resolve_e2e_pre_cache_dir


def _parse_args():
    parser = argparse.ArgumentParser(description="Build NeuralWave E2E hourly NPZ pre-cache")
    parser.add_argument("--spectrum-dir", required=True)
    parser.add_argument("--wave-nc", required=True)
    parser.add_argument("--wind-nc", required=True)
    parser.add_argument("--start-date", required=True)
    parser.add_argument("--end-date", required=True)
    parser.add_argument(
        "--pre-cache-path",
        default=None,
        help="Exact output cache directory; otherwise a named directory is created under ../e2e_cache.",
    )
    parser.add_argument("--rescale-forcings", action="store_true")
    parser.add_argument("--norm-stats-path", default=None)
    parser.add_argument("--force", action="store_true")
    parser.add_argument("--validate-samples", type=int, default=3)
    parser.add_argument("--no-validate-cache", action="store_true")
    parser.add_argument("--lon", type=float, nargs=2, default=None, metavar=("MIN", "MAX"))
    parser.add_argument("--lat", type=float, nargs=2, default=None, metavar=("MAX", "MIN"))
    parser.add_argument("--target-dx", type=float, default=None)#HSM
    return parser.parse_args()


def main():
    args = _parse_args()
    if args.rescale_forcings and not args.norm_stats_path:
        raise ValueError("--norm-stats-path is required with --rescale-forcings")

    if args.pre_cache_path:
        cache_dir = Path(args.pre_cache_path).resolve()
        cache_name = cache_dir.name
        cache_root = str(cache_dir.parent)
    else:
        cache_name = make_e2e_pre_cache_name(
            args.spectrum_dir,
            args.wave_nc,
            args.wind_nc,
            args.start_date,
            args.end_date,
        )
        cache_dir = Path(
            resolve_e2e_pre_cache_dir(
                spectrum_dir=args.spectrum_dir,
                wave_nc=args.wave_nc,
                wind_nc=args.wind_nc,
                start_date=args.start_date,
                end_date=args.end_date,
                pre_cache_name=cache_name,
            )
        )
        cache_root = str(cache_dir.parent)

    print(f"E2E pre-cache name: {cache_name}")
    print(f"E2E pre-cache dir : {cache_dir}")
    builder = E2EPrecacheBuilder(
        spectrum_dir=args.spectrum_dir,
        wave_nc=args.wave_nc,
        wind_nc=args.wind_nc,
        start_date=args.start_date,
        end_date=args.end_date,
        pre_cache_root=cache_root,
        pre_cache_name=cache_name,
        force=args.force,
        rescale_forcings=args.rescale_forcings,
        norm_stats_path=args.norm_stats_path,
        validate_samples=0 if args.no_validate_cache else args.validate_samples,
        lon=tuple(args.lon) if args.lon is not None else None,
        lat=tuple(args.lat) if args.lat is not None else None,
        target_dx=args.target_dx,
    )
    print(f"E2E pre-cache built: {builder.build()}")


if __name__ == "__main__":
    main()
