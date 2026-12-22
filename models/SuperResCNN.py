"""Residual CNN with learned PixelShuffle upsampling for flow super-resolution.

Input:  coarse velocity [N, in_channels, H, W]            (e.g. [N, 2, 32, 32])
Output: [N, out_channels, scale*H, scale*W]                (e.g. [N, 1, 128, 128])

out_channels=1 predicts the streamfunction psi (divergence-free by construction
once the loss differentiates it). out_channels=2 predicts u, v directly; that is
the plain data-driven baseline used for comparison.

Structure (all convolutions 3x3):
    x / input_scale
    -> head conv (in_channels -> channels)                     coarse grid
    -> num_blocks residual blocks: y = y + conv(GELU(conv(y)))  coarse grid
    -> + head output (long skip over all residual blocks)
    -> log2(scale) stages: conv (channels -> 4*channels), PixelShuffle(2), GELU
    -> tail conv (channels -> out_channels)                    fine grid
    -> * output_scale
    -> + baseline (global skip)

Global skip: the network only learns a CORRECTION to a classical upsampling of
the input, so psi and u, v models start from the same place:
    baseline="fourier"  band-limited (spectral) interpolation; smooth, so its
                        4th derivatives stay small. Best for PERIODIC data.
    baseline="bicubic"  bicubic interpolation; for walled domains.
    baseline="none"     no skip; the network predicts the whole field.
For out_channels=2 the baseline is the upsampled u, v. For out_channels=1 it is
the streamfunction of that field, psi_hat = omega_hat / |k|^2 from an FFT
Poisson solve (exact for periodic data, a starting guess otherwise).
grid_spacing (the OUTPUT dx = dy) converts that psi to physical units.
Inputs are assumed to be block averages (average pooling), so the coarse value
of block j sits at fine position scale*j + (scale-1)/2; both baselines use that.

input_scale and output_scale are stored as buffers, so they travel with the
checkpoint: the network works on O(1) numbers while the loss sees physical
units. The upsampling convolutions use ICNR initialisation, so training starts
from the equivalent of nearest-neighbour upsampling (no checkerboard).
"""

from __future__ import annotations

from typing import Any

import math

import torch
from torch import nn
from torch.nn import functional as F


def streamfunction_from_velocity(velocity: torch.Tensor, grid_spacing: float) -> torch.Tensor:
    """[N,2,H,W] (u, v; H = y, W = x) -> psi [N,1,H,W] with u = psi_y, v = -psi_x
    for the divergence-free part, by solving -lap(psi) = v_x - u_y with FFTs."""
    height, width = velocity.shape[-2:]
    work = velocity.double() if velocity.dtype != torch.float64 else velocity
    ky = 2 * math.pi * torch.fft.fftfreq(height, device=velocity.device, dtype=work.dtype)[:, None]
    kx = 2 * math.pi * torch.fft.rfftfreq(width, device=velocity.device, dtype=work.dtype)[None, :]
    k2 = kx ** 2 + ky ** 2
    spectrum = torch.fft.rfft2(work)
    omega_hat = 1j * kx * spectrum[:, 1] - 1j * ky * spectrum[:, 0]
    psi_hat = torch.where(k2 > 0, omega_hat / torch.where(k2 > 0, k2, torch.ones_like(k2)), 0)
    psi = torch.fft.irfft2(psi_hat, s=(height, width)) * grid_spacing
    return psi[:, None].to(velocity.dtype)


def fourier_upsample(coarse: torch.Tensor, scale: int) -> torch.Tensor:
    """Band-limited interpolation of block-averaged data [N,C,h,w] -> [N,C,s*h,s*w].

    Copies the coarse Fourier modes (Nyquist dropped) into a larger spectrum and
    shifts by (scale-1)/2 fine cells, the centre of each averaging block.
    Periodic by construction.
    """
    n, c, h, w = coarse.shape
    height, width = h * scale, w * scale
    work = coarse.double() if coarse.dtype != torch.float64 else coarse
    spectrum = torch.fft.fft2(work)
    fine = torch.zeros(n, c, height, width, dtype=spectrum.dtype, device=coarse.device)
    hy, hx = (h + 1) // 2, (w + 1) // 2  # nonnegative modes 0..hy-1 (Nyquist excluded)
    ny, nx = h // 2 - 1 + (h % 2), w // 2 - 1 + (w % 2)  # negative modes kept
    fine[..., :hy, :hx] = spectrum[..., :hy, :hx]
    if ny:
        fine[..., -ny:, :hx] = spectrum[..., -ny:, :hx]
    if nx:
        fine[..., :hy, -nx:] = spectrum[..., :hy, -nx:]
    if ny and nx:
        fine[..., -ny:, -nx:] = spectrum[..., -ny:, -nx:]
    offset = (scale - 1) / 2
    ky = 2 * math.pi * torch.fft.fftfreq(height, device=coarse.device, dtype=work.dtype)[:, None]
    kx = 2 * math.pi * torch.fft.fftfreq(width, device=coarse.device, dtype=work.dtype)[None, :]
    fine = fine * torch.exp(-1j * (ky + kx) * offset)
    return (torch.fft.ifft2(fine).real * scale * scale).to(coarse.dtype)


def _conv3x3(in_channels: int, out_channels: int, padding_mode: str) -> nn.Conv2d:
    return nn.Conv2d(in_channels, out_channels, kernel_size=3, padding=1,
                     padding_mode=padding_mode)


class ResidualBlock(nn.Module):
    """y + conv2(GELU(conv1(y))); input and output both [N, C, H, W]."""

    def __init__(self, channels: int, padding_mode: str) -> None:
        super().__init__()
        self.conv1 = _conv3x3(channels, channels, padding_mode)
        self.activation = nn.GELU()
        self.conv2 = _conv3x3(channels, channels, padding_mode)

    def forward(self, features: torch.Tensor) -> torch.Tensor:
        return features + self.conv2(self.activation(self.conv1(features)))


class PixelShuffleUpsample(nn.Module):
    """conv (C -> 4C) -> PixelShuffle(2) -> GELU: [N,C,H,W] -> [N,C,2H,2W]."""

    def __init__(self, channels: int, padding_mode: str) -> None:
        super().__init__()
        self.conv = _conv3x3(channels, 4 * channels, padding_mode)
        self.shuffle = nn.PixelShuffle(2)
        self.activation = nn.GELU()
        self._icnr_init()

    @torch.no_grad()
    def _icnr_init(self) -> None:
        # PixelShuffle sends input channel 4c + s to sub-pixel s of output
        # channel c. Giving all four sub-pixels of each c the same kernel makes
        # the stage start as conv followed by nearest-neighbour upsampling.
        out_channels = self.conv.out_channels // 4
        sub_kernel = torch.empty(out_channels, *self.conv.weight.shape[1:])
        nn.init.kaiming_uniform_(sub_kernel, a=5 ** 0.5)  # PyTorch's default conv init
        self.conv.weight.copy_(sub_kernel.repeat_interleave(4, dim=0))
        sub_bias = self.conv.bias[:out_channels].clone()
        self.conv.bias.copy_(sub_bias.repeat_interleave(4))

    def forward(self, features: torch.Tensor) -> torch.Tensor:
        return self.activation(self.shuffle(self.conv(features)))


class SuperResCNN(nn.Module):
    def __init__(
        self,
        in_channels: int = 2,
        out_channels: int = 1,
        *,
        channels: int = 64,
        num_blocks: int = 8,
        scale: int = 4,
        padding_mode: str = "replicate",
        input_scale: float = 1.0,
        output_scale: float = 1.0,
        baseline: str = "bicubic",
        grid_spacing: float = 1.0,
    ) -> None:
        super().__init__()
        if in_channels < 1 or out_channels not in (1, 2) or channels < 1 or num_blocks < 0:
            raise ValueError("Use in_channels >= 1, out_channels 1 (psi) or 2 (u, v), "
                             "channels >= 1 and num_blocks >= 0.")
        if scale < 1 or scale & (scale - 1):
            raise ValueError("scale must be a power of two (1, 2, 4, 8, ...).")
        if not (input_scale > 0 and output_scale > 0):
            raise ValueError("input_scale and output_scale must be positive.")
        if baseline not in ("fourier", "bicubic", "none"):
            raise ValueError("baseline must be 'fourier', 'bicubic' or 'none'.")
        if baseline != "none" and in_channels != 2:
            raise ValueError("A baseline needs velocity inputs (in_channels=2).")
        self.in_channels, self.out_channels, self.scale = in_channels, out_channels, scale
        self.baseline, self.grid_spacing = baseline, float(grid_spacing)
        self.register_buffer("input_scale", torch.tensor(float(input_scale)))
        self.register_buffer("output_scale", torch.tensor(float(output_scale)))

        self.head = _conv3x3(in_channels, channels, padding_mode)
        self.body = nn.Sequential(*(ResidualBlock(channels, padding_mode) for _ in range(num_blocks)))
        self.upsample = nn.Sequential(*(
            PixelShuffleUpsample(channels, padding_mode) for _ in range(scale.bit_length() - 1)
        ))
        self.tail = _conv3x3(channels, out_channels, padding_mode)

    def forward(self, inputs: torch.Tensor) -> torch.Tensor:
        if inputs.ndim != 4 or inputs.shape[1] != self.in_channels:
            raise ValueError(f"Expected [N, {self.in_channels}, H, W], got {tuple(inputs.shape)}.")
        features = self.head(inputs / self.input_scale)
        features = features + self.body(features)
        output = self.tail(self.upsample(features)) * self.output_scale
        if self.baseline == "none":
            return output
        if self.baseline == "fourier":
            baseline = fourier_upsample(inputs, self.scale)
        else:
            baseline = F.interpolate(inputs, scale_factor=self.scale, mode="bicubic", align_corners=False)
        if self.out_channels == 1:
            baseline = streamfunction_from_velocity(baseline, self.grid_spacing)
        return output + baseline


def build_model(model_config: dict[str, Any]) -> nn.Module:
    """Rebuild a model from the plain settings stored in a checkpoint.

    model_config["type"] == "superres" builds SuperResCNN. Older checkpoints
    without "type" rebuild the original StreamfunctionCNN from models/CNN2D.py.
    """
    if model_config.get("type") == "superres":
        return SuperResCNN(
            in_channels=model_config["in_channels"],
            out_channels=model_config["out_channels"],
            channels=model_config["channels"],
            num_blocks=model_config["num_blocks"],
            scale=model_config["scale"],
            padding_mode=model_config["padding_mode"],
            input_scale=model_config["input_scale"],
            output_scale=model_config["output_scale"],
            baseline=model_config.get("baseline", "none"),
            grid_spacing=model_config.get("grid_spacing", 1.0),
        )
    from functools import partial

    from models.CNN2D import ConvBlockConfig, StreamfunctionCNN

    output_size = model_config.get("upsample_size")
    upsample = None if output_size is None else partial(
        nn.Upsample, size=tuple(output_size), mode="bilinear", align_corners=False,
    )
    return StreamfunctionCNN(
        in_channels=model_config["in_channels"],
        blocks=[ConvBlockConfig(out_channels=c, kernel_size=k) for c, k in model_config["blocks"]],
        upsample=upsample,
        output_conv_kwargs={"kernel_size": 1, "padding": 0, "bias": True},
    )


def count_parameters(model: nn.Module) -> int:
    return sum(p.numel() for p in model.parameters())


if __name__ == "__main__":
    # Shape and size check with random numbers; the model is untrained.
    model = SuperResCNN(in_channels=2, out_channels=1, baseline="fourier")
    psi = model(torch.randn(2, 2, 32, 32))
    print("Output shape:", tuple(psi.shape))          # (2, 1, 128, 128)
    print("Weights:", f"{count_parameters(model):,}")  # 888,065
