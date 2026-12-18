#!/usr/bin/env python3
# /// script
# requires-python = ">=3.12,<3.13"
# dependencies = [
#   "coremltools==9.0",
#   "torch==2.7.0",
#   "safetensors==0.8.0",
#   "numpy==2.5.5",
# ]
# ///
"""Export Parakeet TDT 0.6B v3 FastConformer Audio Encoder to Core ML (Neural Engine) and verify MLX parity.

Prior-Art & License Check (ENG-601a, verified 2026-12-18):
  - FluidInference/FluidAudio (https://github.com/FluidInference/FluidAudio): Apache-2.0 (compatible).
  - FluidInference/mobius (https://github.com/FluidInference/mobius): Apache-2.0 (compatible).
  - FluidInference/parakeet-tdt-0.6b-v3-coreml
    (https://huggingface.co/FluidInference/parakeet-tdt-0.6b-v3-coreml): CC-BY-4.0
    (inherited from base NVIDIA model nvidia/parakeet-tdt-0.6b-v3; commercial use permitted
    with attribution).
  - Clean-room implementation: This script rebuilds the FastConformer Audio Encoder directly
    from yooz-engine's Swift MLX implementation (`YoozEngine/STT/Models/Parakeet/Layers/`)
    and loads weights from the local cached `mlx-community/parakeet-tdt-0.6b-v3` safetensors
    snapshot. No GPL, AGPL, or non-commercial code is copied or derived.

Two-step gate-eligible invocation:
  Step 1 — Build `STTModuleTests` and dump eval-mode (`model.train(false)`, see
           yooz-labs/yooz-engine#339) Swift MLX BFloat16 reference mel and encoder tensors
           via the env-gated `ParakeetCoreMLParityProbeTests` probe:
    xcodebuild -project YoozEngine.xcodeproj -target STTModuleTests \\
        -configuration Debug -skipMacroValidation ARCHS=arm64 \\
        COMPILER_INDEX_STORE_ENABLE=NO \\
        CONFIGURATION_BUILD_DIR=build/Build/Products/Debug \\
        SYMROOT=build/Build/Products OBJROOT=build/Build/Intermediates.noindex build
    DYLD_FRAMEWORK_PATH=build/Build/Products/Debug \\
    YOOZ_PARAKEET_PARITY_DUMP_DIR=/Volumes/S1/yooz/benchmarks/v07-product-ane/ENG-601a/mlx_reference \\
    YOOZ_PARAKEET_MANIFEST=/Volumes/S1/yooz/stt-test-data/context-bench-v1/manifest.jsonl \\
    YOOZ_PARAKEET_CLIPS=20 \\
    xcrun xctest -XCTest STTModuleTests.ParakeetCoreMLParityProbeTests/testDumpMLXReferenceTensorsForParity \\
        build/Build/Products/Debug/STTModuleTests.xctest

  Step 2 — Export FP16 & INT8 Core ML MLPrograms, compile `.mlmodelc`, inspect `MLComputePlan`,
           and verify parity against the Step 1 Swift MLX reference dump (dependencies pinned
           via PEP 723 inline metadata above):
    uv run scripts/export_parakeet_coreml.py \\
        --out-dir /Volumes/S1/yooz/benchmarks/v07-product-ane/ENG-601a \\
        --manifest /Volumes/S1/yooz/stt-test-data/context-bench-v1/manifest.jsonl \\
        --clips 20

  Diagnostic-only fallback (NOT gate-eligible; writes `gate_eligible: false` and exits non-zero):
    uv run scripts/export_parakeet_coreml.py --allow-python-reference ...
"""

from __future__ import annotations

import argparse
import glob
import json
import math
import os
import shutil
import statistics
import subprocess
import sys
import time
import wave
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import coremltools as ct
import coremltools.optimize as cto
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from coremltools.converters.mil import Builder as mb
from coremltools.converters.mil.frontend.torch.ops import _get_inputs, promote_input_dtypes
from coremltools.converters.mil.frontend.torch.torch_op_registry import register_torch_op
from coremltools.models.compute_plan import MLComputePlan
from safetensors import safe_open


@register_torch_op(override=True)
def floordiv(context, node):
    """Preserve integer dtype on Python `//` (SymInt Conv2d output shapes in torch.export).

    coremltools 9.0 aliases `floordiv` to `floor_divide` which unconditionally casts to fp32,
    breaking downstream `slice_by_index` ops whose `begin` is int32.
    """
    inputs = _get_inputs(context, node, expected=2)
    inputs = promote_input_dtypes(inputs)
    res = mb.floor_div(x=inputs[0], y=inputs[1], name=node.name)
    context.add(res)

PRIOR_ART_LICENSE_CHECK: dict[str, Any] = {
    "checked_at": "2026-12-18",
    "compatible": True,
    "repositories": [
        {
            "name": "FluidInference/FluidAudio",
            "url": "https://github.com/FluidInference/FluidAudio",
            "license": "Apache-2.0",
            "compatible": True,
        },
        {
            "name": "FluidInference/mobius",
            "url": "https://github.com/FluidInference/mobius",
            "license": "Apache-2.0",
            "compatible": True,
        },
        {
            "name": "FluidInference/parakeet-tdt-0.6b-v3-coreml",
            "url": "https://huggingface.co/FluidInference/parakeet-tdt-0.6b-v3-coreml",
            "license": "CC-BY-4.0 (inherited from nvidia/parakeet-tdt-0.6b-v3)",
            "compatible": True,
        },
    ],
    "implementation_provenance": (
        "Clean-room PyTorch FastConformer encoder rebuilt directly from yooz-engine "
        "YoozEngine/STT/Models/Parakeet/Layers/ and local mlx-community/parakeet-tdt-0.6b-v3 "
        "safetensors weights. Zero GPL/AGPL/non-commercial code copied or derived."
    ),
}

BUCKETS_MEL_FRAMES: tuple[int, ...] = (504, 1008, 1512)
SUBSAMPLING_FACTOR: int = 8
HOP_LENGTH: int = 160
MAX_BUCKET_MEL_FRAMES: int = 1512
MAX_ENC_FRAMES_PE: int = 256
FP16_MASK_VALUE: float = -1e4


# ---------------------------------------------------------------------------
# FastConformer Audio Encoder (matching YoozEngine/STT/Models/Parakeet/Layers/)
# ---------------------------------------------------------------------------


@dataclass
class EncoderConfig:
    feat_in: int = 128
    n_layers: int = 24
    d_model: int = 1024
    n_heads: int = 8
    ff_expansion_factor: int = 4
    subsampling_factor: int = 8
    subsampling_conv_channels: int = 256
    conv_kernel_size: int = 9
    use_bias: bool = False
    xscaling: bool = False
    pos_emb_max_len: int = 5000

    @classmethod
    def from_config_json(cls, path: Path) -> "EncoderConfig":
        raw = json.loads(path.read_text(encoding="utf-8"))
        enc = raw["encoder"]
        return cls(
            feat_in=int(enc.get("feat_in", 128)),
            n_layers=int(enc.get("n_layers", 24)),
            d_model=int(enc.get("d_model", 1024)),
            n_heads=int(enc.get("n_heads", 8)),
            ff_expansion_factor=int(enc.get("ff_expansion_factor", 4)),
            subsampling_factor=int(enc.get("subsampling_factor", 8)),
            subsampling_conv_channels=int(enc.get("subsampling_conv_channels", 256)),
            conv_kernel_size=int(enc.get("conv_kernel_size", 9)),
            use_bias=bool(enc.get("use_bias", False)),
            xscaling=bool(enc.get("xscaling", False)),
            pos_emb_max_len=int(enc.get("pos_emb_max_len", 5000)),
        )


def subsampled_length_int(mel_frames: int, sampling_num: int = 3) -> int:
    length = mel_frames
    for _ in range(sampling_num):
        length = (length - 1) // 2 + 1
    return length


def select_bucket(mel_frames: int) -> int:
    for bucket in BUCKETS_MEL_FRAMES:
        if mel_frames <= bucket:
            return bucket
    raise ValueError(f"mel_frames={mel_frames} exceeds max bucket {BUCKETS_MEL_FRAMES[-1]}")


class DwStridingSubsampling(nn.Module):
    """Depthwise striding subsampling matching `Layers/Subsampling.swift`."""

    def __init__(self, cfg: EncoderConfig) -> None:
        super().__init__()
        assert cfg.subsampling_factor == 8, f"Expected subsampling_factor=8, got {cfg.subsampling_factor}"
        self.sampling_num = 3
        c = cfg.subsampling_conv_channels

        # Keys in safetensors: conv.0, conv.2, conv.3, conv.5, conv.6
        self.conv0 = nn.Conv2d(1, c, kernel_size=3, stride=2, padding=1, bias=True)
        self.conv2 = nn.Conv2d(c, c, kernel_size=3, stride=2, padding=1, groups=c, bias=True)
        self.conv3 = nn.Conv2d(c, c, kernel_size=1, stride=1, padding=0, bias=True)
        self.conv5 = nn.Conv2d(c, c, kernel_size=3, stride=2, padding=1, groups=c, bias=True)
        self.conv6 = nn.Conv2d(c, c, kernel_size=1, stride=1, padding=0, bias=True)

        final_freq = cfg.feat_in
        for _ in range(self.sampling_num):
            final_freq = (final_freq - 1) // 2 + 1
        self.out = nn.Linear(c * final_freq, cfg.d_model, bias=True)

        self.register_buffer("pos_idx", torch.arange(MAX_BUCKET_MEL_FRAMES, dtype=torch.float32), persistent=False)

    def _time_mask_4d(self, t_len: int, valid_len: torch.Tensor, dtype: torch.dtype) -> torch.Tensor:
        idx = self.pos_idx[:t_len]
        return (idx < valid_len.to(torch.float32)).to(dtype).view(1, 1, t_len, 1)

    def forward(
        self, x: torch.Tensor, mel_length: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        # Compute valid lengths after each stride-2 3x3 pad-1 stage
        t1_valid = torch.div(mel_length - 1, 2, rounding_mode="floor") + 1
        t2_valid = torch.div(t1_valid - 1, 2, rounding_mode="floor") + 1
        t3_valid = torch.div(t2_valid - 1, 2, rounding_mode="floor") + 1

        # x: [1, T_mel, 128] -> [1, 1, T_mel, 128]
        h = x.unsqueeze(1)
        h = F.relu(self.conv0(h))
        h = h * self._time_mask_4d(h.shape[2], t1_valid, h.dtype)

        h = self.conv2(h)
        h = F.relu(self.conv3(h))
        h = h * self._time_mask_4d(h.shape[2], t2_valid, h.dtype)

        h = self.conv5(h)
        h = F.relu(self.conv6(h))
        t_enc = h.shape[2]
        mask_enc_1d = (self.pos_idx[:t_enc] < t3_valid.to(torch.float32)).to(h.dtype)
        h = h * mask_enc_1d.view(1, 1, t_enc, 1)

        # [1, C, T_enc, F_out] -> [1, T_enc, C * F_out]
        h = h.permute(0, 2, 1, 3).reshape(1, t_enc, -1)
        h = self.out(h)
        return h, t3_valid.to(torch.int32), mask_enc_1d


class RelPositionalEncoding(nn.Module):
    """Relative sinusoidal positional encoding matching `Layers/Attention.swift`."""

    def __init__(self, d_model: int, max_len: int = MAX_ENC_FRAMES_PE, scale_input: bool = False) -> None:
        super().__init__()
        self.d_model = d_model
        self.max_len = max_len
        self.scale = math.sqrt(d_model) if scale_input else 1.0

        positions = torch.arange(max_len - 1, -(max_len - 1) - 1, -1, dtype=torch.float32).unsqueeze(1)
        div_term = torch.exp(torch.arange(0, d_model, 2, dtype=torch.float32) * (-math.log(10000.0) / d_model))
        pe = torch.zeros(1, 2 * max_len - 1, d_model, dtype=torch.float32)
        pe[0, :, 0::2] = torch.sin(positions * div_term)
        pe[0, :, 1::2] = torch.cos(positions * div_term)
        self.register_buffer("pe", pe, persistent=False)

    def forward(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        t_enc = x.shape[1]
        if self.scale != 1.0:
            x = x * self.scale
        start = self.max_len - t_enc
        end = self.max_len - 1 + t_enc
        pos_emb = self.pe[:, start:end, :].to(x.dtype)
        return x, pos_emb


class RelPositionMultiHeadAttention(nn.Module):
    """Relative-position multi-head attention matching `Layers/Attention.swift`."""

    def __init__(self, n_heads: int, d_model: int, use_bias: bool = False) -> None:
        super().__init__()
        self.n_heads = n_heads
        self.head_dim = d_model // n_heads
        self.scale = self.head_dim ** -0.5

        self.linear_q = nn.Linear(d_model, d_model, bias=use_bias)
        self.linear_k = nn.Linear(d_model, d_model, bias=use_bias)
        self.linear_v = nn.Linear(d_model, d_model, bias=use_bias)
        self.linear_out = nn.Linear(d_model, d_model, bias=use_bias)
        self.linear_pos = nn.Linear(d_model, d_model, bias=False)

        self.pos_bias_u = nn.Parameter(torch.zeros(n_heads, self.head_dim))
        self.pos_bias_v = nn.Parameter(torch.zeros(n_heads, self.head_dim))

    def _rel_shift(self, x: torch.Tensor) -> torch.Tensor:
        # x: [1, H, T, 2*T - 1]
        # Use F.pad rather than torch.zeros((1, H, T, 1)) + cat: dynamic-shape fill ops
        # prevent Core ML's Neural Engine compiler from specializing EnumeratedShapes.
        t_len = x.shape[2]
        pos_len = x.shape[3]
        padded = F.pad(x, (1, 0))  # [1, H, T, 2*T]
        padded = padded.reshape(1, self.n_heads, pos_len + 1, t_len)
        padded = padded[:, :, 1:, :]  # [1, H, 2*T - 1, T]
        padded = padded.reshape(1, self.n_heads, t_len, pos_len)
        return padded[:, :, :, :t_len]  # [1, H, T, T]

    def forward(self, x: torch.Tensor, pos_emb: torch.Tensor, attn_bias: torch.Tensor) -> torch.Tensor:
        t_enc = x.shape[1]
        pos_len = pos_emb.shape[1]

        q_proj = self.linear_q(x).reshape(1, t_enc, self.n_heads, self.head_dim)
        # Pre-scale q_u and q_v before matmul to prevent Neural Engine FP16 accumulator saturation
        # (unscaled q_v @ p^T peaks above 2,000 in deep layers).
        q_u = ((q_proj + self.pos_bias_u) * self.scale).permute(0, 2, 1, 3)  # [1, H, T, D]
        q_v = ((q_proj + self.pos_bias_v) * self.scale).permute(0, 2, 1, 3)  # [1, H, T, D]

        k = self.linear_k(x).reshape(1, t_enc, self.n_heads, self.head_dim).permute(0, 2, 1, 3)
        v = self.linear_v(x).reshape(1, t_enc, self.n_heads, self.head_dim).permute(0, 2, 1, 3)
        p = self.linear_pos(pos_emb).reshape(1, pos_len, self.n_heads, self.head_dim).permute(0, 2, 1, 3)

        matrix_ac = torch.matmul(q_u, k.transpose(-2, -1))
        matrix_bd = torch.matmul(q_v, p.transpose(-2, -1))
        matrix_bd = self._rel_shift(matrix_bd)

        scores = (matrix_ac + matrix_bd) + attn_bias
        attn = torch.softmax(scores, dim=-1)
        out = torch.matmul(attn, v)
        out = out.permute(0, 2, 1, 3).reshape(1, t_enc, self.n_heads * self.head_dim)
        return self.linear_out(out)


def exact_sigmoid(x: torch.Tensor) -> torch.Tensor:
    """High-accuracy FP16 sigmoid via exp + reciprocal (avoids coarse Neural Engine LUT)."""
    return torch.reciprocal(1.0 + torch.exp((-x).clamp(max=10.0)))


def exact_silu(x: torch.Tensor) -> torch.Tensor:
    """High-accuracy FP16 SiLU via exp + reciprocal (avoids coarse Neural Engine LUT)."""
    return x * exact_sigmoid(x)


class FeedForward(nn.Module):
    def __init__(self, d_model: int, d_ff: int, use_bias: bool = False) -> None:
        super().__init__()
        self.linear1 = nn.Linear(d_model, d_ff, bias=use_bias)
        self.linear2 = nn.Linear(d_ff, d_model, bias=use_bias)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.linear2(exact_silu(self.linear1(x)))


class ConformerConvolution(nn.Module):
    """Conformer convolution block matching `Layers/Convolution.swift`."""

    def __init__(self, d_model: int, conv_kernel_size: int, use_bias: bool = False) -> None:
        super().__init__()
        assert (conv_kernel_size - 1) % 2 == 0
        padding = (conv_kernel_size - 1) // 2

        self.pointwise_conv1 = nn.Conv1d(d_model, d_model * 2, kernel_size=1, stride=1, padding=0, bias=use_bias)
        self.depthwise_conv = nn.Conv1d(
            d_model, d_model, kernel_size=conv_kernel_size, stride=1, padding=padding, groups=d_model, bias=use_bias
        )
        self.batch_norm = nn.BatchNorm1d(d_model, eps=1e-5)
        self.pointwise_conv2 = nn.Conv1d(d_model, d_model, kernel_size=1, stride=1, padding=0, bias=use_bias)

    def forward(self, x: torch.Tensor, pad_mask_b1t: torch.Tensor) -> torch.Tensor:
        # x: [1, T, C] -> [1, C, T]
        out = self.pointwise_conv1(x.transpose(1, 2))
        a, b = out.chunk(2, dim=1)
        out = a * exact_sigmoid(b)
        out = out * pad_mask_b1t
        out = self.depthwise_conv(out)
        out = self.batch_norm(out)
        out = exact_silu(out)
        out = self.pointwise_conv2(out)
        return out.transpose(1, 2)


class ConformerBlock(nn.Module):
    """Conformer block matching `Layers/ConformerBlock.swift`."""

    def __init__(self, cfg: EncoderConfig) -> None:
        super().__init__()
        d_ff = cfg.d_model * cfg.ff_expansion_factor

        self.norm_feed_forward1 = nn.LayerNorm(cfg.d_model, eps=1e-5)
        self.feed_forward1 = FeedForward(cfg.d_model, d_ff, use_bias=cfg.use_bias)

        self.norm_self_att = nn.LayerNorm(cfg.d_model, eps=1e-5)
        self.self_attn = RelPositionMultiHeadAttention(cfg.n_heads, cfg.d_model, use_bias=cfg.use_bias)

        self.norm_conv = nn.LayerNorm(cfg.d_model, eps=1e-5)
        self.conv = ConformerConvolution(cfg.d_model, cfg.conv_kernel_size, use_bias=cfg.use_bias)

        self.norm_feed_forward2 = nn.LayerNorm(cfg.d_model, eps=1e-5)
        self.feed_forward2 = FeedForward(cfg.d_model, d_ff, use_bias=cfg.use_bias)

        self.norm_out = nn.LayerNorm(cfg.d_model, eps=1e-5)

    def forward(
        self, x: torch.Tensor, pos_emb: torch.Tensor, attn_bias: torch.Tensor, pad_mask_b1t: torch.Tensor
    ) -> torch.Tensor:
        out = x + 0.5 * self.feed_forward1(self.norm_feed_forward1(x))
        x_norm = self.norm_self_att(out)
        out = out + self.self_attn(x_norm, pos_emb, attn_bias)
        out = out + self.conv(self.norm_conv(out), pad_mask_b1t)
        out = out + 0.5 * self.feed_forward2(self.norm_feed_forward2(out))
        return self.norm_out(out)


class ParakeetFastConformerEncoder(nn.Module):
    """Full Parakeet TDT 0.6B v3 FastConformer Audio Encoder."""

    def __init__(self, cfg: EncoderConfig) -> None:
        super().__init__()
        self.cfg = cfg
        self.pre_encode = DwStridingSubsampling(cfg)
        self.pos_enc = RelPositionalEncoding(cfg.d_model, max_len=MAX_ENC_FRAMES_PE, scale_input=cfg.xscaling)
        self.layers = nn.ModuleList([ConformerBlock(cfg) for _ in range(cfg.n_layers)])

    def forward(self, mel: torch.Tensor, mel_length: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        out, enc_length, mask_enc_1d = self.pre_encode(mel, mel_length)
        out, pos_emb = self.pos_enc(out)

        # Masks derived once per utterance and shared across all 24 blocks
        pad_mask_b1t = mask_enc_1d.view(1, 1, -1)
        attn_bias = (1.0 - mask_enc_1d).view(1, 1, 1, -1) * FP16_MASK_VALUE

        for layer in self.layers:
            out = layer(out, pos_emb, attn_bias, pad_mask_b1t)
        return out, enc_length

    def load_mlx_safetensors(self, safetensors_path: Path) -> None:
        """Load MLX safetensors weights with Conv2d/Conv1d layout transposes."""
        state: dict[str, torch.Tensor] = {}
        conv2d_map = {
            "encoder.pre_encode.conv.0.": "pre_encode.conv0.",
            "encoder.pre_encode.conv.2.": "pre_encode.conv2.",
            "encoder.pre_encode.conv.3.": "pre_encode.conv3.",
            "encoder.pre_encode.conv.5.": "pre_encode.conv5.",
            "encoder.pre_encode.conv.6.": "pre_encode.conv6.",
        }

        with safe_open(str(safetensors_path), framework="pt", device="cpu") as f:
            for key in f.keys():
                if not key.startswith("encoder."):
                    continue
                tensor = f.get_tensor(key).to(torch.float32)

                # Subsampling Conv2d: MLX [O, Kh, Kw, I] -> PyTorch [O, I, Kh, Kw]
                mapped = False
                for mlx_prefix, pt_prefix in conv2d_map.items():
                    if key.startswith(mlx_prefix):
                        suffix = key[len(mlx_prefix):]
                        if suffix == "weight":
                            tensor = tensor.permute(0, 3, 1, 2).contiguous()
                        state[pt_prefix + suffix] = tensor
                        mapped = True
                        break
                if mapped:
                    continue

                pt_key = key[len("encoder."):]
                # Conformer Conv1d: MLX [O, K, I] -> PyTorch [O, I, K]
                if (
                    ".conv.pointwise_conv1.weight" in pt_key
                    or ".conv.depthwise_conv.weight" in pt_key
                    or ".conv.pointwise_conv2.weight" in pt_key
                ):
                    tensor = tensor.permute(0, 2, 1).contiguous()
                state[pt_key] = tensor

        missing, unexpected = self.load_state_dict(state, strict=False)
        # Only non-persistent buffers (pos_idx, pe, num_batches_tracked) may be absent
        real_missing = [k for k in missing if not k.endswith("num_batches_tracked")]
        if real_missing or unexpected:
            raise RuntimeError(
                f"Weight mismatch loading {safetensors_path}: missing={real_missing}, unexpected={unexpected}"
            )

    def optimize_weights_for_fp16_neural_engine(self) -> None:
        """Apply near-exact weight conditioning for FP16 Neural Engine stability.

        1. Fuse eval-mode BatchNorm1d into depthwise_conv in float64 before FP16 export so
           channel-wise mean/variance scaling (running_var up to ~1,161) never saturates FP16.
        2. Rescale each Conformer block's residual stream (1/64 in layer 0 where activations
           peak at ~9,556; 1/8 in layers 1..23 where residuals peak at ~1,323). Because every
           sub-branch begins with LayerNorm and every block ends with norm_out (LayerNorm),
           the final encoder_output is preserved near-exact (only LayerNorm's small `eps`
           breaks exact scale invariance, ~1e-4 relative) while keeping all FP16 MAC
           accumulations and norms well inside [-200, 200]. Requires `cfg.use_bias == False`.
        """
        cfg = self.cfg
        assert not cfg.use_bias, (
            "Residual stream rescaling assumes cfg.use_bias is False "
            "(linear2, linear_out, and pointwise_conv2 biases are unscaled)."
        )
        with torch.no_grad():
            for idx, layer in enumerate(self.layers):
                # 1. FP64 BatchNorm1d -> depthwise_conv fusion
                if isinstance(layer.conv.batch_norm, nn.BatchNorm1d):
                    bn = layer.conv.batch_norm
                    dw = layer.conv.depthwise_conv
                    inv_std = bn.weight.double() / torch.sqrt(bn.running_var.double() + bn.eps)
                    fused_w = (dw.weight.double() * inv_std.view(-1, 1, 1)).float()
                    fused_b = (bn.bias.double() - bn.running_mean.double() * inv_std).float()
                    if dw.bias is not None:
                        fused_b = fused_b + (dw.bias.double() * inv_std).float()
                    dw.weight.copy_(fused_w)
                    dw.bias = nn.Parameter(fused_b)
                    layer.conv.batch_norm = nn.Identity()

                # 2. Scale-invariant residual stream conditioning
                scale = 64.0 if idx == 0 else 8.0
                if idx == 0:
                    self.pre_encode.out.weight.div_(scale)
                    self.pre_encode.out.bias.div_(scale)
                else:
                    prev_norm = self.layers[idx - 1].norm_out
                    prev_norm.weight.div_(scale)
                    prev_norm.bias.div_(scale)
                layer.feed_forward1.linear2.weight.div_(scale)
                layer.self_attn.linear_out.weight.div_(scale)
                layer.conv.pointwise_conv2.weight.div_(scale)
                layer.feed_forward2.linear2.weight.div_(scale)


# ---------------------------------------------------------------------------
# Pure-Python AudioPreprocessor fallback (matches AudioPreprocessor.swift)
# ---------------------------------------------------------------------------


def _mel_filterbank_htk(sample_rate: int, n_fft: int, n_mels: int) -> np.ndarray:
    f_min = 0.0
    f_max = float(sample_rate) / 2.0

    def hz_to_mel(f: float) -> float:
        return 2595.0 * math.log10(1.0 + f / 700.0)

    def mel_to_hz(m: float) -> float:
        return 700.0 * (10.0 ** (m / 2595.0) - 1.0)

    n_freqs = n_fft // 2 + 1
    all_freqs = np.arange(n_freqs, dtype=np.float32) * (float(sample_rate) / float(n_fft))
    m_min, m_max = hz_to_mel(f_min), hz_to_mel(f_max)
    mel_points = np.array(
        [mel_to_hz(m_min + i * (m_max - m_min) / (n_mels + 1)) for i in range(n_mels + 2)],
        dtype=np.float32,
    )
    fb = np.zeros((n_mels, n_freqs), dtype=np.float32)
    for m in range(n_mels):
        f_left, f_center, f_right = mel_points[m], mel_points[m + 1], mel_points[m + 2]
        rise = (all_freqs >= f_left) & (all_freqs <= f_center)
        fall = (all_freqs > f_center) & (all_freqs <= f_right)
        fb[m, rise] = (all_freqs[rise] - f_left) / (f_center - f_left)
        fb[m, fall] = (f_right - all_freqs[fall]) / (f_right - f_center)
    return fb


def compute_log_mel_matching_swift(audio: np.ndarray, preproc_cfg: dict[str, Any]) -> np.ndarray:
    """Bitwise-aligned numpy port of `YoozEngine/STT/Audio/AudioPreprocessor.swift`."""
    sr = int(preproc_cfg.get("sample_rate", 16000))
    n_fft = int(preproc_cfg.get("n_fft", 512))
    n_mels = int(preproc_cfg.get("features", 128))
    win_len = int(float(preproc_cfg.get("window_size", 0.025)) * sr)
    hop_len = int(float(preproc_cfg.get("window_stride", 0.01)) * sr)
    preemph = float(preproc_cfg.get("preemph", 0.97))

    x = audio.astype(np.float32, copy=True)
    if preemph > 0.0 and len(x) > 1:
        x_pre = np.empty_like(x)
        x_pre[0] = x[0]
        x_pre[1:] = x[1:] - np.float32(preemph) * x[:-1]
        x = x_pre

    pad = n_fft // 2
    sig = np.concatenate([np.zeros(pad, dtype=np.float32), x, np.zeros(pad, dtype=np.float32)])
    n_idx = np.arange(win_len, dtype=np.float32)
    win = (0.5 * (1.0 - np.cos(2.0 * math.pi * n_idx / float(win_len - 1)))).astype(np.float32)
    if win_len < n_fft:
        win = np.concatenate([win, np.zeros(n_fft - win_len, dtype=np.float32)])

    num_frames = 1 + (len(sig) - n_fft) // hop_len
    strides = (sig.strides[0] * hop_len, sig.strides[0])
    frames = np.lib.stride_tricks.as_strided(sig, shape=(num_frames, n_fft), strides=strides)
    spec = np.fft.rfft(frames * win[None, :], axis=-1)
    power = (spec.real.astype(np.float32) ** 2 + spec.imag.astype(np.float32) ** 2)

    fb = _mel_filterbank_htk(sr, n_fft, n_mels)
    mel_spec = fb @ power.T  # [n_mels, num_frames]
    log_mel = np.log(mel_spec + np.float32(1e-5))
    mean = log_mel.mean(axis=1, keepdims=True)
    std = np.sqrt(((log_mel - mean) ** 2).mean(axis=1, keepdims=True))
    norm_mel = (log_mel - mean) / (std + np.float32(1e-5))
    return norm_mel.T.astype(np.float32)  # [num_frames, n_mels]


def load_wav_16k_mono(path: Path) -> np.ndarray:
    with wave.open(str(path), "rb") as wf:
        ch = wf.getnchannels()
        sw = wf.getsampwidth()
        raw = wf.readframes(wf.getnframes())
    if sw == 2:
        data = np.frombuffer(raw, dtype=np.int16).astype(np.float32) / 32768.0
    elif sw == 4:
        data = np.frombuffer(raw, dtype=np.int32).astype(np.float32) / 2147483648.0
    else:
        raise ValueError(f"Unsupported sample width {sw} in {path}")
    if ch > 1:
        data = data.reshape(-1, ch)[:, 0]
    return data


def select_stratified_clips(manifest_path: Path, count: int) -> list[dict[str, Any]]:
    b504, b1008, b1512 = [], [], []
    with manifest_path.open("r", encoding="utf-8") as fh:
        for line in fh:
            line = line.strip()
            if not line:
                continue
            row = json.loads(line)
            if row.get("is_empty_audio"):
                continue
            ap = Path(row["audio_path"])
            if not ap.exists():
                continue
            with wave.open(str(ap), "rb") as wf:
                nframes = wf.getnframes()
            mel_frames = 1 + nframes // HOP_LENGTH
            if mel_frames < 16 or mel_frames > MAX_BUCKET_MEL_FRAMES:
                continue
            bucket = select_bucket(mel_frames)
            item = {
                "utterance_id": row["utterance_id"],
                "audio_path": str(ap),
                "language": row.get("language", "en"),
                "duration_seconds": float(row.get("duration_seconds", nframes / 16000.0)),
                "mel_frames": mel_frames,
                "bucket_mel_frames": bucket,
            }
            if bucket == 504:
                b504.append(item)
            elif bucket == 1008:
                b1008.append(item)
            else:
                b1512.append(item)

    q504 = (count + 2) // 3
    q1008 = (count + 1) // 3
    q1512 = count - q504 - q1008
    picked = b504[:q504] + b1008[:q1008] + b1512[:q1512]
    if len(picked) < count:
        used = {c["utterance_id"] for c in picked}
        for pool in (b504, b1008, b1512):
            for c in pool:
                if c["utterance_id"] not in used and len(picked) < count:
                    picked.append(c)
                    used.add(c["utterance_id"])
    return picked[:count]


def resolve_cached_parakeet_dir(explicit: str | None) -> Path:
    if explicit:
        p = Path(explicit).expanduser()
        if not (p / "model.safetensors").exists():
            raise FileNotFoundError(f"model.safetensors not found in {p}")
        return p
    pattern = os.path.expanduser(
        "~/.cache/huggingface/hub/models--mlx-community--parakeet-tdt-0.6b-v3/snapshots/*"
    )
    matches = sorted(glob.glob(pattern))
    for m in reversed(matches):
        p = Path(m)
        if (p / "model.safetensors").exists() and (p / "config.json").exists():
            return p
    raise FileNotFoundError("Could not locate cached mlx-community/parakeet-tdt-0.6b-v3 snapshot")


# ---------------------------------------------------------------------------
# Export, compilation, MLComputePlan & parity evaluation
# ---------------------------------------------------------------------------


def export_coreml_fp16(encoder: ParakeetFastConformerEncoder, out_pkg: Path) -> float:
    """Export PyTorch FastConformer encoder to FP16 Core ML MLProgram with EnumeratedShapes."""
    t0 = time.perf_counter()
    encoder.eval()

    example_mel = torch.randn(1, 504, encoder.cfg.feat_in, dtype=torch.float32)
    example_len = torch.tensor([504], dtype=torch.int32)

    t_enc_dim = torch.export.Dim("t_enc", min=63, max=189)
    t_mel_dim = SUBSAMPLING_FACTOR * t_enc_dim

    with torch.no_grad():
        exported = torch.export.export(
            encoder,
            (example_mel, example_len),
            dynamic_shapes={"mel": {1: t_mel_dim}, "mel_length": None},
        )
        exported = exported.run_decompositions({})

    mel_input = ct.TensorType(
        name="mel",
        shape=ct.EnumeratedShapes(
            shapes=[[1, b, encoder.cfg.feat_in] for b in BUCKETS_MEL_FRAMES],
            default=[1, BUCKETS_MEL_FRAMES[0], encoder.cfg.feat_in],
        ),
        dtype=np.float32,
    )
    len_input = ct.TensorType(name="mel_length", shape=(1,), dtype=np.int32)

    # Keep the final L23 tail (norm_feed_forward2 -> feed_forward2 -> residual add -> norm_out)
    # in FP32 to prevent FP16 cancellation right before L23.norm_out suppresses the 4 residual
    # outlier channels by ~100x. Leaves >99% ops on Neural Engine with 0 GPU ops.
    fx_call_ops = [n.name for n in exported.graph.nodes if n.op == "call_function"]
    ln_indices = [i for i, n in enumerate(fx_call_ops) if n.startswith("layer_norm")]
    assert len(ln_indices) >= 2, (
        f"Expected >= 2 layer_norm FX nodes for FP32 tail selection, found {len(ln_indices)}"
    )
    tail_fp32_ops = set(fx_call_ops[ln_indices[-2]:])
    assert tail_fp32_ops, "Expected non-empty tail_fp32_ops set"

    matched_fp32_ops: set[str] = set()

    def _fp16_op_selector(op: Any) -> bool:
        if op.name in tail_fp32_ops:
            matched_fp32_ops.add(op.name)
            return False
        return True

    mlmodel = ct.convert(
        exported,
        inputs=[mel_input, len_input],
        outputs=[
            ct.TensorType(name="encoder_output", dtype=np.float32),
            ct.TensorType(name="encoder_length", dtype=np.int32),
        ],
        minimum_deployment_target=ct.target.macOS15,
        compute_precision=ct.transform.FP16ComputePrecision(op_selector=_fp16_op_selector),
        compute_units=ct.ComputeUnit.CPU_AND_NE,
        convert_to="mlprogram",
        skip_model_load=True,
    )
    assert matched_fp32_ops, (
        f"FP32 tail op_selector matched 0 MIL ops (expected at least 1 op from {sorted(tail_fp32_ops)}); "
        "check whether coremltools renamed FX node names during MIL conversion."
    )

    if out_pkg.exists():
        shutil.rmtree(out_pkg)
    mlmodel.save(str(out_pkg))
    return (time.perf_counter() - t0) * 1000.0


def quantize_coreml_int8(fp16_pkg: Path, int8_pkg: Path) -> float:
    """Apply coremltools.optimize.coreml linear INT8 weight quantization."""
    t0 = time.perf_counter()
    mlmodel_fp16 = ct.models.MLModel(str(fp16_pkg), skip_model_load=True)
    op_config = cto.coreml.OpLinearQuantizerConfig(
        mode="linear_symmetric",
        dtype="int8",
        granularity="per_channel",
        weight_threshold=512,
    )
    opt_config = cto.coreml.OptimizationConfig(global_config=op_config)
    mlmodel_int8 = cto.coreml.linear_quantize_weights(mlmodel_fp16, config=opt_config)
    if int8_pkg.exists():
        shutil.rmtree(int8_pkg)
    mlmodel_int8.save(str(int8_pkg))
    return (time.perf_counter() - t0) * 1000.0


def compile_mlpackage(pkg_path: Path, out_dir: Path) -> tuple[Path, float]:
    """Compile .mlpackage -> .mlmodelc via xcrun coremlcompiler compile."""
    mlmodelc_path = out_dir / (pkg_path.stem + ".mlmodelc")
    if mlmodelc_path.exists():
        shutil.rmtree(mlmodelc_path)
    t0 = time.perf_counter()
    subprocess.run(
        ["xcrun", "coremlcompiler", "compile", str(pkg_path), str(out_dir)],
        check=True,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
    )
    elapsed_ms = (time.perf_counter() - t0) * 1000.0
    if not mlmodelc_path.exists():
        raise FileNotFoundError(f"Expected compiled model at {mlmodelc_path}")
    return mlmodelc_path, elapsed_ms


def inspect_compute_plan(mlmodelc_path: Path) -> dict[str, Any]:
    """Inspect MLComputePlan op placement under CPU_AND_NE."""
    plan = MLComputePlan.load_from_path(str(mlmodelc_path), compute_units=ct.ComputeUnit.CPU_AND_NE)
    ops = plan.model_structure.program.functions["main"].block.operations

    const_ops = 0
    neural_engine_ops = 0
    cpu_ops = 0
    gpu_ops = 0
    unknown_ops = 0
    neural_engine_breakdown: dict[str, int] = {}
    cpu_breakdown: dict[str, int] = {}
    gpu_breakdown: dict[str, int] = {}

    for op in ops:
        name = op.operator_name
        if name == "const" or "constexpr_" in name:
            const_ops += 1
            continue
        usage = plan.get_compute_device_usage_for_mlprogram_operation(op)
        if usage is None:
            unknown_ops += 1
            continue
        dev_name = type(usage.preferred_compute_device).__name__
        if "NeuralEngine" in dev_name:
            neural_engine_ops += 1
            neural_engine_breakdown[name] = neural_engine_breakdown.get(name, 0) + 1
        elif "CPU" in dev_name:
            cpu_ops += 1
            cpu_breakdown[name] = cpu_breakdown.get(name, 0) + 1
        elif "GPU" in dev_name:
            gpu_ops += 1
            gpu_breakdown[name] = gpu_breakdown.get(name, 0) + 1
        else:
            unknown_ops += 1

    compute_ops = neural_engine_ops + cpu_ops + gpu_ops + unknown_ops
    neural_engine_pct = (100.0 * neural_engine_ops / compute_ops) if compute_ops > 0 else 0.0
    return {
        "model_path": str(mlmodelc_path),
        "compute_units": "CPU_AND_NE",
        "total_ops_including_const": compute_ops + const_ops,
        "const_ops": const_ops,
        "compute_ops": compute_ops,
        "neural_engine_ops": neural_engine_ops,
        "cpu_ops": cpu_ops,
        "gpu_ops": gpu_ops,
        "unknown_ops": unknown_ops,
        "neural_engine_coverage_pct": round(neural_engine_pct, 4),
        "passes_neural_engine_gate": neural_engine_pct >= 85.0 and gpu_ops == 0,
        "gpu_ops_caveat": (
            "Inspected under compute_units=CPU_AND_NE, which disallows GPU placement by configuration; "
            "gpu_ops == 0 verifies CPU_AND_NE compliance rather than unconstrained .all scheduling."
        ),
        "neural_engine_op_breakdown": dict(sorted(neural_engine_breakdown.items(), key=lambda kv: (-kv[1], kv[0]))),
        "cpu_op_breakdown": dict(sorted(cpu_breakdown.items(), key=lambda kv: (-kv[1], kv[0]))),
        "gpu_op_breakdown": dict(sorted(gpu_breakdown.items(), key=lambda kv: (-kv[1], kv[0]))),
    }


def benchmark_buckets(mlmodelc_path: Path, feat_in: int, warm_iters: int = 5) -> dict[str, Any]:
    """Measure model load + per-bucket cold and warm prediction latencies on CPU_AND_NE."""
    t_load0 = time.perf_counter()
    compiled = ct.models.CompiledMLModel(str(mlmodelc_path), compute_units=ct.ComputeUnit.CPU_AND_NE)
    load_ms = (time.perf_counter() - t_load0) * 1000.0

    bucket_stats: dict[str, Any] = {}
    for bucket in BUCKETS_MEL_FRAMES:
        mel = np.zeros((1, bucket, feat_in), dtype=np.float32)
        mel_len = np.array([bucket], dtype=np.int32)
        inputs = {"mel": mel, "mel_length": mel_len}

        t0 = time.perf_counter()
        out = compiled.predict(inputs)
        cold_ms = (time.perf_counter() - t0) * 1000.0

        out_shape = list(out["encoder_output"].shape)
        warm_times = []
        for _ in range(warm_iters):
            tw0 = time.perf_counter()
            compiled.predict(inputs)
            warm_times.append((time.perf_counter() - tw0) * 1000.0)

        bucket_stats[str(bucket)] = {
            "mel_frames": bucket,
            "encoder_frames": subsampled_length_int(bucket),
            "output_shape": out_shape,
            "cold_predict_ms": round(cold_ms, 3),
            "warm_predict_median_ms": round(statistics.median(warm_times), 3),
            "warm_predict_mean_ms": round(statistics.mean(warm_times), 3),
            "warm_predict_min_ms": round(min(warm_times), 3),
            "warm_iters": warm_iters,
        }
    return {
        "model_load_ms": round(load_ms, 3),
        "buckets": bucket_stats,
        "compiled_model": compiled,
    }


def load_reference_clips(
    ref_dir: Path | None,
    manifest_path: Path,
    clip_count: int,
    model_dir: Path,
    encoder_pt: ParakeetFastConformerEncoder,
    allow_python_reference: bool = False,
) -> tuple[str, list[dict[str, Any]]]:
    """Load Swift MLX BFloat16 reference tensors; require explicit opt-in for PyTorch BF16 fallback."""
    manifest_file = (ref_dir / "reference_manifest.json") if ref_dir is not None else None
    missing_reason: str | None = None
    if manifest_file is not None and manifest_file.exists():
        meta = json.loads(manifest_file.read_text(encoding="utf-8"))
        raw_clips = meta.get("clips", [])[:clip_count]
        if len(raw_clips) == clip_count:
            clips = []
            for rc in raw_clips:
                mel = np.fromfile(ref_dir / rc["mel_file"], dtype=np.float32).reshape(
                    rc["mel_frames"], rc["feat_in"]
                )
                enc = np.fromfile(ref_dir / rc["enc_file"], dtype=np.float32).reshape(
                    rc["encoder_frames"], rc["d_model"]
                )
                clips.append(
                    {
                        "utterance_id": rc["utterance_id"],
                        "language": rc["language"],
                        "duration_seconds": rc["duration_seconds"],
                        "mel_frames": rc["mel_frames"],
                        "bucket_mel_frames": rc["bucket_mel_frames"],
                        "encoder_frames": rc["encoder_frames"],
                        "mlx_encode_ms": rc["mlx_encode_ms"],
                        "mel": mel,
                        "ref_enc": enc,
                    }
                )
            return str(meta.get("reference_source", "unknown")), clips
        missing_reason = (
            f"{manifest_file} contains {len(raw_clips)} clips, fewer than --clips={clip_count}"
        )
    else:
        missing_reason = f"Swift MLX reference manifest not found at {manifest_file}"

    if not allow_python_reference:
        raise SystemExit(
            f"FAIL: {missing_reason}. Run Step 1 first to dump Swift MLX BFloat16 reference tensors "
            "(build `-target STTModuleTests`, then run `xcrun xctest "
            "-XCTest STTModuleTests.ParakeetCoreMLParityProbeTests/testDumpMLXReferenceTensorsForParity` "
            "with YOOZ_PARAKEET_PARITY_DUMP_DIR=<out-dir>/mlx_reference), or pass "
            "--allow-python-reference for a non-gate-eligible diagnostic run."
        )

    # Diagnostic-only fallback (marks receipt gate_eligible=False and exits non-zero at gate check)
    cfg_json = json.loads((model_dir / "config.json").read_text(encoding="utf-8"))
    preproc_cfg = cfg_json.get("preprocessor", {})
    selected = select_stratified_clips(manifest_path, clip_count)

    encoder_bf16 = ParakeetFastConformerEncoder(encoder_pt.cfg)
    encoder_bf16.load_state_dict(encoder_pt.state_dict())
    encoder_bf16.to(torch.bfloat16).eval()

    clips = []
    with torch.no_grad():
        for item in selected:
            pcm = load_wav_16k_mono(Path(item["audio_path"]))
            mel = compute_log_mel_matching_swift(pcm, preproc_cfg)
            mel_t = torch.from_numpy(mel).unsqueeze(0).to(torch.bfloat16)
            len_t = torch.tensor([mel.shape[0]], dtype=torch.int32)
            t0 = time.perf_counter()
            enc_t, enc_len_t = encoder_bf16(mel_t, len_t)
            enc_ms = (time.perf_counter() - t0) * 1000.0
            valid_enc = int(enc_len_t.item())
            enc_np = enc_t[0, :valid_enc, :].to(torch.float32).cpu().numpy()
            clips.append(
                {
                    "utterance_id": item["utterance_id"],
                    "language": item["language"],
                    "duration_seconds": item["duration_seconds"],
                    "mel_frames": int(mel.shape[0]),
                    "bucket_mel_frames": select_bucket(int(mel.shape[0])),
                    "encoder_frames": valid_enc,
                    "mlx_encode_ms": round(enc_ms, 3),
                    "mel": mel,
                    "ref_enc": enc_np,
                }
            )
    return "python_torch_bfloat16_fallback", clips


def evaluate_parity(
    compiled: ct.models.CompiledMLModel,
    clips: list[dict[str, Any]],
    feat_in: int,
    gate_eligible: bool = True,
) -> dict[str, Any]:
    """Compare compiled Core ML encoder outputs against MLX BFloat16 across all clips."""
    all_frame_cosines: list[float] = []
    clip_cosines: list[float] = []
    max_abs_overall = 0.0
    abs_err_sum = 0.0
    abs_err_count = 0
    per_clip: list[dict[str, Any]] = []

    for clip in clips:
        mel = clip["mel"]  # [T_valid, feat_in]
        t_valid = int(mel.shape[0])
        bucket = int(clip["bucket_mel_frames"])
        valid_enc = int(clip["encoder_frames"])

        padded_mel = np.zeros((1, bucket, feat_in), dtype=np.float32)
        padded_mel[0, :t_valid, :] = mel
        mel_len = np.array([t_valid], dtype=np.int32)

        t0 = time.perf_counter()
        out = compiled.predict({"mel": padded_mel, "mel_length": mel_len})
        pred_ms = (time.perf_counter() - t0) * 1000.0

        got_len = int(out["encoder_length"][0])
        if got_len != valid_enc:
            raise AssertionError(
                f"Clip {clip['utterance_id']}: encoder_length mismatch {got_len} != {valid_enc}"
            )

        cand = out["encoder_output"][0, :valid_enc, :].astype(np.float64)
        ref = clip["ref_enc"][:valid_enc, :].astype(np.float64)

        dot = np.sum(ref * cand, axis=-1)
        denom = np.linalg.norm(ref, axis=-1) * np.linalg.norm(cand, axis=-1) + 1e-12
        frame_cos = dot / denom

        diff = np.abs(ref - cand)
        clip_max_abs = float(diff.max())
        clip_mean_abs = float(diff.mean())
        clip_mean_cos = float(frame_cos.mean())
        clip_min_frame_cos = float(frame_cos.min())

        all_frame_cosines.extend(frame_cos.tolist())
        clip_cosines.append(clip_mean_cos)
        max_abs_overall = max(max_abs_overall, clip_max_abs)
        abs_err_sum += float(diff.sum())
        abs_err_count += int(diff.size)

        per_clip.append(
            {
                "utterance_id": clip["utterance_id"],
                "language": clip["language"],
                "duration_seconds": round(float(clip["duration_seconds"]), 3),
                "mel_frames": t_valid,
                "bucket_mel_frames": bucket,
                "valid_encoder_frames": valid_enc,
                "mean_frame_cosine": round(clip_mean_cos, 6),
                "min_frame_cosine": round(clip_min_frame_cos, 6),
                "max_abs_error": round(clip_max_abs, 6),
                "mean_abs_error": round(clip_mean_abs, 6),
                "coreml_predict_ms": round(pred_ms, 3),
                "mlx_encode_ms": round(float(clip["mlx_encode_ms"]), 3),
            }
        )

    mean_framewise_cos = float(np.mean(all_frame_cosines))
    mean_clip_cos = float(np.mean(clip_cosines))
    min_clip_cos = float(np.min(clip_cosines))
    min_frame_cos = float(np.min(all_frame_cosines))

    return {
        "clip_count": len(clips),
        "total_valid_encoder_frames": len(all_frame_cosines),
        "mean_framewise_cosine": round(mean_framewise_cos, 6),
        "mean_clip_cosine": round(mean_clip_cos, 6),
        "min_clip_cosine": round(min_clip_cos, 6),
        "min_frame_cosine": round(min_frame_cos, 6),
        "max_abs_error": round(max_abs_overall, 6),
        "mean_abs_error": round(abs_err_sum / max(1, abs_err_count), 6),
        "passes_parity_gate": gate_eligible and mean_framewise_cos >= 0.999 and min_clip_cos >= 0.998,
        "per_clip": per_clip,
    }


def dir_size_mb(path: Path) -> float:
    total = sum(p.stat().st_size for p in path.rglob("*") if p.is_file())
    return round(total / (1024.0 * 1024.0), 2)


def main() -> None:
    parser = argparse.ArgumentParser(description="Export Parakeet FastConformer Encoder to Core ML (Neural Engine)")
    parser.add_argument("--out-dir", type=Path, required=True, help="Output directory for .mlmodelc and receipt JSON")
    parser.add_argument(
        "--manifest",
        type=Path,
        default=Path("/Volumes/S1/yooz/stt-test-data/context-bench-v1/manifest.jsonl"),
        help="Path to context-bench-v1 manifest.jsonl",
    )
    parser.add_argument("--clips", type=int, default=20, help="Number of deterministic <=15s clips")
    parser.add_argument("--model-dir", type=str, default=None, help="Cached mlx-community/parakeet-tdt-0.6b-v3 dir")
    parser.add_argument(
        "--precision",
        choices=("both", "fp16", "int8"),
        default="both",
        help="Precision(s) to export and evaluate (default: both)",
    )
    parser.add_argument(
        "--mlx-ref-dir",
        type=Path,
        default=None,
        help="Optional directory with Swift MLX reference dump (defaults to <out-dir>/mlx_reference)",
    )
    parser.add_argument(
        "--allow-python-reference",
        action="store_true",
        help=(
            "Allow pure-Python PyTorch BFloat16 reference fallback when Swift MLX reference dump "
            "is missing/incomplete (sets gate_eligible=False and exits non-zero at gate verification)"
        ),
    )
    parser.add_argument("--warm-iters", type=int, default=5, help="Warmup benchmark iterations per bucket")
    args = parser.parse_args()

    out_dir: Path = args.out_dir.expanduser().resolve()
    out_dir.mkdir(parents=True, exist_ok=True)

    model_dir = resolve_cached_parakeet_dir(args.model_dir)
    enc_cfg = EncoderConfig.from_config_json(model_dir / "config.json")
    print(f"[ENG-601a] Loading Parakeet FastConformer encoder from {model_dir}", flush=True)

    encoder = ParakeetFastConformerEncoder(enc_cfg).eval()
    encoder.load_mlx_safetensors(model_dir / "model.safetensors")

    ref_dir = args.mlx_ref_dir if args.mlx_ref_dir is not None else (out_dir / "mlx_reference")
    ref_source, clips = load_reference_clips(
        ref_dir,
        args.manifest,
        args.clips,
        model_dir,
        encoder,
        allow_python_reference=args.allow_python_reference,
    )
    gate_eligible = ref_source == "swift_mlx_bfloat16"
    print(
        f"[ENG-601a] Loaded {len(clips)} parity clips "
        f"(reference_source={ref_source}, gate_eligible={gate_eligible})",
        flush=True,
    )

    encoder.optimize_weights_for_fp16_neural_engine()

    fp16_pkg = out_dir / "ParakeetEncoder.mlpackage"
    int8_pkg = out_dir / "ParakeetEncoderINT8.mlpackage"

    variants: dict[str, Any] = {}

    # Always export FP16 first (INT8 linear quantization derives from the FP16 mlpackage)
    print("[ENG-601a] Exporting FP16 Core ML MLProgram (EnumeratedShapes 504/1008/1512)...", flush=True)
    fp16_export_ms = export_coreml_fp16(encoder, fp16_pkg)

    if args.precision in ("both", "fp16"):
        print("[ENG-601a] Compiling ParakeetEncoder.mlpackage -> ParakeetEncoder.mlmodelc...", flush=True)
        fp16_mlmodelc, fp16_compile_ms = compile_mlpackage(fp16_pkg, out_dir)
        print("[ENG-601a] Inspecting FP16 MLComputePlan (CPU_AND_NE)...", flush=True)
        fp16_plan = inspect_compute_plan(fp16_mlmodelc)
        print(
            f"[ENG-601a] FP16 MLComputePlan: NeuralEngine={fp16_plan['neural_engine_ops']}/{fp16_plan['compute_ops']} "
            f"({fp16_plan['neural_engine_coverage_pct']:.2f}%), CPU={fp16_plan['cpu_ops']}, "
            f"GPU={fp16_plan['gpu_ops']}",
            flush=True,
        )
        print("[ENG-601a] Benchmarking FP16 504/1008/1512 buckets & running 20-clip parity...", flush=True)
        fp16_bench = benchmark_buckets(fp16_mlmodelc, enc_cfg.feat_in, warm_iters=args.warm_iters)
        fp16_parity = evaluate_parity(
            fp16_bench["compiled_model"], clips, enc_cfg.feat_in, gate_eligible=gate_eligible
        )
        print(
            f"[ENG-601a] FP16 Parity: mean_framewise_cosine={fp16_parity['mean_framewise_cosine']:.6f}, "
            f"min_clip_cosine={fp16_parity['min_clip_cosine']:.6f}, "
            f"max_abs_err={fp16_parity['max_abs_error']:.6f}",
            flush=True,
        )
        variants["fp16"] = {
            "mlpackage_path": str(fp16_pkg),
            "mlmodelc_path": str(fp16_mlmodelc),
            "mlmodelc_size_mb": dir_size_mb(fp16_mlmodelc),
            "export_ms": round(fp16_export_ms, 2),
            "compile_ms": round(fp16_compile_ms, 2),
            "model_load_ms": fp16_bench["model_load_ms"],
            "buckets": fp16_bench["buckets"],
            "compute_plan": fp16_plan,
            "parity": fp16_parity,
        }

    if args.precision in ("both", "int8"):
        print("[ENG-601a] Quantizing FP16 -> INT8 (linear_symmetric, per_channel)...", flush=True)
        int8_quant_ms = quantize_coreml_int8(fp16_pkg, int8_pkg)
        print("[ENG-601a] Compiling ParakeetEncoderINT8.mlpackage -> ParakeetEncoderINT8.mlmodelc...", flush=True)
        int8_mlmodelc, int8_compile_ms = compile_mlpackage(int8_pkg, out_dir)
        print("[ENG-601a] Inspecting INT8 MLComputePlan (CPU_AND_NE)...", flush=True)
        int8_plan = inspect_compute_plan(int8_mlmodelc)
        print(
            f"[ENG-601a] INT8 MLComputePlan: NeuralEngine={int8_plan['neural_engine_ops']}/{int8_plan['compute_ops']} "
            f"({int8_plan['neural_engine_coverage_pct']:.2f}%), CPU={int8_plan['cpu_ops']}, "
            f"GPU={int8_plan['gpu_ops']}",
            flush=True,
        )
        print("[ENG-601a] Benchmarking INT8 504/1008/1512 buckets & running 20-clip parity...", flush=True)
        int8_bench = benchmark_buckets(int8_mlmodelc, enc_cfg.feat_in, warm_iters=args.warm_iters)
        int8_parity = evaluate_parity(
            int8_bench["compiled_model"], clips, enc_cfg.feat_in, gate_eligible=gate_eligible
        )
        print(
            f"[ENG-601a] INT8 Parity: mean_framewise_cosine={int8_parity['mean_framewise_cosine']:.6f}, "
            f"min_clip_cosine={int8_parity['min_clip_cosine']:.6f}, "
            f"max_abs_err={int8_parity['max_abs_error']:.6f}",
            flush=True,
        )
        variants["int8"] = {
            "mlpackage_path": str(int8_pkg),
            "mlmodelc_path": str(int8_mlmodelc),
            "mlmodelc_size_mb": dir_size_mb(int8_mlmodelc),
            "quantize_ms": round(int8_quant_ms, 2),
            "compile_ms": round(int8_compile_ms, 2),
            "model_load_ms": int8_bench["model_load_ms"],
            "buckets": int8_bench["buckets"],
            "compute_plan": int8_plan,
            "parity": int8_parity,
        }

    # Include Swift MLComputePlan cross-check if already dumped in out_dir
    swift_plan_fp16_path = out_dir / "swift_compute_plan_fp16.json"
    swift_plan_int8_path = out_dir / "swift_compute_plan_int8.json"
    swift_plans: dict[str, Any] = {}
    if swift_plan_fp16_path.exists():
        swift_plans["fp16"] = json.loads(swift_plan_fp16_path.read_text(encoding="utf-8"))
    if swift_plan_int8_path.exists():
        swift_plans["int8"] = json.loads(swift_plan_int8_path.read_text(encoding="utf-8"))

    receipt: dict[str, Any] = {
        "card": "ENG-601a",
        "model_source": str(model_dir),
        "manifest_path": str(args.manifest),
        "reference_source": ref_source,
        "gate_eligible": gate_eligible,
        "python_version": sys.version.split()[0],
        "torch_version": torch.__version__,
        "coremltools_version": ct.__version__,
        "deployment_target": "macOS15",
        "compute_units": "CPU_AND_NE",
        "enumerated_buckets_mel_frames": list(BUCKETS_MEL_FRAMES),
        "enumerated_buckets_encoder_frames": [subsampled_length_int(b) for b in BUCKETS_MEL_FRAMES],
        "input_contract": {
            "mel": {"dtype": "float32", "shape": "EnumeratedShapes([1, 504|1008|1512, 128])"},
            "mel_length": {"dtype": "int32", "shape": [1]},
        },
        "output_contract": {
            "encoder_output": {"dtype": "float32", "shape": "[1, 63|126|189, 1024]"},
            "encoder_length": {"dtype": "int32", "shape": [1]},
        },
        "prior_art_license_check": PRIOR_ART_LICENSE_CHECK,
        "mlx_batch_norm_eval_note": (
            "ParakeetModel.fromDirectory in yooz-engine currently invokes MLX.eval(model) "
            "(array materialization) without model.train(false), leaving MLXNN.BatchNorm in "
            "training mode (per-utterance batch stats + mutating running_mean/running_var). "
            "Core ML ParakeetEncoder.mlmodelc exports true inference BatchNorm (eval mode using "
            "the checkpoint's trained running_mean/running_var), matching ParakeetModel with "
            "model.train(false) enabled and dramatically improving WER (e.g. dev_cf_en_008: "
            "8 word errors -> 0 word errors). Tracked in yooz-labs/yooz-engine#339."
        ),
        "variants": variants,
    }
    if swift_plans:
        receipt["swift_compute_plan_verification"] = swift_plans

    receipt_path = out_dir / "gb1a-export-parity.json"
    receipt_path.write_text(json.dumps(receipt, indent=2) + "\n", encoding="utf-8")
    print(f"[ENG-601a] Wrote receipt to {receipt_path}", flush=True)

    # Mechanical gate assertions (fail closed)
    if not gate_eligible:
        raise SystemExit(
            f"FAIL: Parity gate requires reference_source=='swift_mlx_bfloat16' "
            f"(got {ref_source!r}; gate_eligible=False in {receipt_path})."
        )
    if "fp16" in variants:
        p = variants["fp16"]["parity"]
        cp = variants["fp16"]["compute_plan"]
        if not p["passes_parity_gate"]:
            raise SystemExit(
                f"FAIL: FP16 parity gate failed (mean_framewise_cosine={p['mean_framewise_cosine']}, "
                f"min_clip_cosine={p['min_clip_cosine']})"
            )
        if not cp["passes_neural_engine_gate"]:
            raise SystemExit(
                f"FAIL: FP16 MLComputePlan gate failed (NeuralEngine={cp['neural_engine_coverage_pct']}%, "
                f"GPU={cp['gpu_ops']})"
            )


if __name__ == "__main__":
    main()
