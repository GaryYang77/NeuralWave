# -*- coding: utf-8 -*-
"""Gin-configurable GSE spatial averaging for the WADEN-HPC integrator."""

from __future__ import annotations

from typing import Dict, Tuple

import gin
import torch
import torch.nn as nn

from . import wavetypings


def _as_tensor(value: torch.Tensor | float, ref: torch.Tensor) -> torch.Tensor:
    if isinstance(value, torch.Tensor):
        return value.to(device=ref.device, dtype=ref.dtype)
    return torch.tensor(value, device=ref.device, dtype=ref.dtype)


def _is_torch_compiling() -> bool:
    compiler = getattr(torch, "compiler", None)
    if compiler is not None and hasattr(compiler, "is_compiling"):
        return torch.compiler.is_compiling()
    dynamo = getattr(torch, "_dynamo", None)
    return bool(dynamo is not None and hasattr(dynamo, "is_compiling") and dynamo.is_compiling())


def _add_constant_offset(
    weights: torch.Tensor,
    offset_x: int,
    offset_y: int,
    value: torch.Tensor,
) -> None:
    weights[..., offset_x + 1, offset_y + 1] = weights[..., offset_x + 1, offset_y + 1] + value


def _axis_source_target_slices(
    size: int,
    offset: int,
    periodic: bool,
) -> Tuple[slice, slice]:
    if periodic:
        return slice(None), slice(None)
    return (
        slice(max(0, -offset), size - max(0, offset)),
        slice(max(0, offset), size - max(0, -offset)),
    )


def _target_valid_mask_for_source(
    valid_mask: torch.Tensor,
    offset_x: int,
    offset_y: int,
    periodic_x: bool = False,
    periodic_y: bool = False,
) -> torch.Tensor:
    _, nx, ny = valid_mask.shape
    src_x, tgt_x = _axis_source_target_slices(nx, offset_x, periodic_x)
    src_y, tgt_y = _axis_source_target_slices(ny, offset_y, periodic_y)
    target_lookup = valid_mask
    if periodic_x and offset_x != 0:
        target_lookup = torch.roll(target_lookup, shifts=-offset_x, dims=1)
    if periodic_y and offset_y != 0:
        target_lookup = torch.roll(target_lookup, shifts=-offset_y, dims=2)
    out = torch.zeros_like(valid_mask, dtype=torch.bool)
    out[:, src_x, src_y] = target_lookup[:, tgt_x, tgt_y]
    return out


@gin.register
class GSESpatialAveraging(nn.Module):
    """Tolman-style conservative nine-point GSE alleviation.

    The module is a no-op unless ``enabled`` is true.  It redistributes each
    source cell to a local 3x3 stencil while preserving the spatial integral of
    every active direction-frequency bin over valid sea cells.
    """

    def __init__(
        self,
        enabled: bool = False,
        alpha_s: float = 1.5,
        alpha_n: float = 1.5,
        renormalize_land_blocked: bool = True,
        preserve_spectral_totals: bool = True,
        periodic_x: bool = False,
        periodic_y: bool = False,
        eps: float = 1e-8,
        max_corner_extent: float = 1.0,
    ):
        super().__init__()
        self.enabled = enabled
        self.alpha_s = alpha_s
        self.alpha_n = alpha_n
        self.renormalize_land_blocked = renormalize_land_blocked
        self.preserve_spectral_totals = preserve_spectral_totals
        self.periodic_x = periodic_x
        self.periodic_y = periodic_y
        self.eps = eps
        self.max_corner_extent = max_corner_extent

    def forward(
        self,
        spectra: wavetypings.FieldSpectra,
        metadata: wavetypings.MetadataDict,
        mask: wavetypings.ValidMask,
        dt: float,
    ) -> wavetypings.FieldSpectra:
        if not self.enabled:
            return spectra
        if spectra.ndim != 5:
            raise ValueError(f"spectra must have shape [B, H, W, D, F], got {tuple(spectra.shape)}")
        if dt <= 0:
            return spectra

        valid_mask = self._normalize_mask(mask, spectra)
        Cg = self._expand_to_spectra(_as_tensor(metadata["Cg"], spectra), spectra)
        Cg = torch.nan_to_num(Cg, nan=0.0, posinf=0.0, neginf=0.0)

        weights = self.compute_average_weights(Cg, metadata, dt=dt)
        effective_weights = self.prepare_valid_scatter_weights(weights, valid_mask)
        averaged = self.scatter_by_weights(spectra, effective_weights, valid_mask)
        if self.preserve_spectral_totals:
            averaged = self.match_spectral_totals(spectra, averaged, valid_mask)
        return averaged

    def _normalize_mask(self, mask: torch.Tensor, spectra: torch.Tensor) -> torch.Tensor:
        if mask.ndim == 5:
            mask = mask[..., 0, 0]
        elif mask.ndim == 4 and mask.shape[-1] == 1:
            mask = mask[..., 0]
        if mask.ndim != 3:
            raise ValueError(f"mask must have shape [B, H, W], got {tuple(mask.shape)}")
        return mask.to(device=spectra.device, dtype=torch.bool)

    def _expand_to_spectra(self, value: torch.Tensor, spectra: torch.Tensor) -> torch.Tensor:
        if value.shape == spectra.shape:
            return value
        try:
            return value.expand_as(spectra)
        except RuntimeError as exc:
            raise ValueError(
                f"metadata tensor with shape {tuple(value.shape)} cannot broadcast to spectra {tuple(spectra.shape)}"
            ) from exc

    def _frequency_ratio(self, metadata: Dict[str, torch.Tensor], ref: torch.Tensor) -> torch.Tensor:
        if "freq_ratio" in metadata:
            return torch.clamp(_as_tensor(metadata["freq_ratio"], ref), min=self.eps)

        freq = _as_tensor(metadata["freq"], ref).reshape(-1)
        if freq.numel() < 2:
            return ref.new_tensor(1.1)
        ratios = freq[1:] / torch.clamp(freq[:-1], min=self.eps)
        ratios = torch.where(torch.isfinite(ratios) & (ratios > self.eps), ratios, torch.ones_like(ratios))
        return torch.median(ratios)

    def _physical_grid_steps(
        self,
        metadata: Dict[str, torch.Tensor],
        ref: torch.Tensor,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        dx = _as_tensor(metadata["Dlon"], ref)
        dy = _as_tensor(metadata["Dlat"], ref)
        if metadata.get("coordinate_type", "Cartesian") == "Spherical":
            r_earth = _as_tensor(metadata.get("r_earth", 6366197.7236758135), ref)
            cos_lat = torch.abs(_as_tensor(metadata["cosLAT"], ref))
            dx = dx * r_earth * torch.clamp(cos_lat, min=self.eps)
            dy = dy * r_earth
        return torch.clamp(dx, min=self.eps), torch.clamp(dy, min=self.eps)

    def compute_average_weights(
        self,
        Cg: torch.Tensor,
        metadata: wavetypings.MetadataDict,
        dt: float,
    ) -> torch.Tensor:
        theta = self._expand_to_spectra(_as_tensor(metadata["theta"], Cg), Cg)
        dtheta = _as_tensor(metadata["DTH"], Cg)
        dx, dy = self._physical_grid_steps(metadata, Cg)
        freq_ratio = self._frequency_ratio(metadata, Cg)

        sin_t = torch.sin(theta)
        cos_t = torch.cos(theta)
        stream_scale = 0.5 * self.alpha_s * (freq_ratio - 1.0 / torch.clamp(freq_ratio, min=self.eps)) * Cg * dt
        normal_scale = self.alpha_n * dtheta * Cg * dt

        sx = stream_scale * sin_t / dx
        sy = stream_scale * cos_t / dy
        nx = -normal_scale * cos_t / dx
        ny = normal_scale * sin_t / dy

        corners = (
            (sx + nx, sy + ny),
            (-sx + nx, -sy + ny),
            (-sx - nx, -sy - ny),
            (sx - nx, sy - ny),
        )
        extent = torch.stack([torch.maximum(rx.abs(), ry.abs()).amax() for rx, ry in corners]).amax()
        extent_limit = self.max_corner_extent + 1e-6
        if not _is_torch_compiling():
            extent_value = float(extent.detach().cpu().item())
            if extent_value > extent_limit:
                raise ValueError(
                    "GSE averaging rectangle exceeds the nine-point stencil: "
                    f"max normalized corner extent={extent_value:.4f}. "
                    "Reduce dt_gse/alpha or increase grid spacing."
                )

        weights = Cg.new_zeros((*Cg.shape, 3, 3))
        _add_constant_offset(weights, 0, 0, Cg.new_full(Cg.shape, 1.0 / 3.0))

        for rx, ry in corners:
            abs_x = rx.abs()
            abs_y = ry.abs()
            max_abs = torch.maximum(abs_x, abs_y)
            min_abs = torch.minimum(abs_x, abs_y)

            center_w = (1.0 - max_abs) / 6.0
            axis_w = (max_abs - min_abs) / 6.0
            diag_w = min_abs / 6.0
            _add_constant_offset(weights, 0, 0, center_w)

            sign_x = torch.sign(rx).to(torch.int8)
            sign_y = torch.sign(ry).to(torch.int8)
            x_major = abs_x >= abs_y
            y_major = ~x_major

            for ox in (-1, 1):
                mask_x = (x_major & (sign_x == ox)).to(Cg.dtype)
                _add_constant_offset(weights, ox, 0, axis_w * mask_x)
            for oy in (-1, 1):
                mask_y = (y_major & (sign_y == oy)).to(Cg.dtype)
                _add_constant_offset(weights, 0, oy, axis_w * mask_y)
            for ox in (-1, 1):
                for oy in (-1, 1):
                    mask_xy = ((sign_x == ox) & (sign_y == oy)).to(Cg.dtype)
                    _add_constant_offset(weights, ox, oy, diag_w * mask_xy)

        min_weight = weights.amin()
        if not _is_torch_compiling():
            min_weight_value = float(min_weight.detach().cpu().item())
            if min_weight_value < -1e-6:
                raise RuntimeError(f"Negative GSE averaging weight found: {min_weight_value:.3e}")

        sum_error = (weights.sum(dim=(-1, -2)) - 1.0).abs().amax()
        if not _is_torch_compiling():
            sum_error_value = float(sum_error.detach().cpu().item())
            if sum_error_value > 2e-5:
                raise RuntimeError(f"GSE weights are not normalized; max error={sum_error_value:.3e}")
        return weights

    def prepare_valid_scatter_weights(
        self,
        weights: torch.Tensor,
        valid_mask: torch.Tensor,
    ) -> torch.Tensor:
        effective = torch.zeros_like(weights)
        availability = torch.zeros_like(weights[..., 0, 0])

        for ix, ox in enumerate((-1, 0, 1)):
            for iy, oy in enumerate((-1, 0, 1)):
                target_mask = _target_valid_mask_for_source(
                    valid_mask,
                    ox,
                    oy,
                    periodic_x=self.periodic_x,
                    periodic_y=self.periodic_y,
                ).unsqueeze(-1).unsqueeze(-1)
                target_mask_f = target_mask.to(dtype=weights.dtype)
                effective[..., ix, iy] = weights[..., ix, iy] * target_mask_f
                availability = availability + effective[..., ix, iy]

        if self.renormalize_land_blocked:
            normalizer = torch.clamp(availability, min=self.eps)
            effective = torch.where(
                availability.unsqueeze(-1).unsqueeze(-1) > self.eps,
                effective / normalizer.unsqueeze(-1).unsqueeze(-1),
                torch.zeros_like(effective),
            )
        return effective

    def scatter_by_weights(
        self,
        spectra: torch.Tensor,
        effective_weights: torch.Tensor,
        valid_mask: torch.Tensor,
    ) -> torch.Tensor:
        if effective_weights.shape != (*spectra.shape, 3, 3):
            raise ValueError(
                "effective_weights must have shape [*spectra.shape, 3, 3], "
                f"got {tuple(effective_weights.shape)} for spectra {tuple(spectra.shape)}"
            )

        sea_source = valid_mask.unsqueeze(-1).unsqueeze(-1)
        source = torch.where(sea_source, spectra, torch.zeros_like(spectra))
        _, nx, ny, _, _ = spectra.shape
        out = torch.zeros_like(spectra)

        for ix, ox in enumerate((-1, 0, 1)):
            for iy, oy in enumerate((-1, 0, 1)):
                contribution = source * effective_weights[..., ix, iy]
                if self.periodic_x and ox != 0:
                    contribution = torch.roll(contribution, shifts=ox, dims=1)
                if self.periodic_y and oy != 0:
                    contribution = torch.roll(contribution, shifts=oy, dims=2)
                src_x, tgt_x = _axis_source_target_slices(nx, ox, self.periodic_x)
                src_y, tgt_y = _axis_source_target_slices(ny, oy, self.periodic_y)
                out[:, tgt_x, tgt_y, :, :] = out[:, tgt_x, tgt_y, :, :] + contribution[:, src_x, src_y, :, :]

        return torch.where(sea_source, out, torch.zeros_like(out))

    def match_spectral_totals(
        self,
        reference: torch.Tensor,
        candidate: torch.Tensor,
        valid_mask: torch.Tensor,
    ) -> torch.Tensor:
        sea = valid_mask.unsqueeze(-1).unsqueeze(-1).to(device=candidate.device, dtype=candidate.dtype)
        reference_total = torch.sum(reference * sea, dim=(1, 2), keepdim=True)
        candidate_total = torch.sum(candidate * sea, dim=(1, 2), keepdim=True)
        scale = torch.where(
            candidate_total.abs() > self.eps,
            reference_total / torch.clamp(candidate_total, min=self.eps),
            torch.ones_like(candidate_total),
        )
        corrected = candidate * scale
        return torch.where(sea.to(dtype=torch.bool), corrected, torch.zeros_like(corrected))
