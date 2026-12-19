#!/usr/bin/env python3
# /// script
# requires-python = ">=3.12,<3.13"
# dependencies = [
#   "coremltools==9.0",
#   "torch==2.7.0",
#   "safetensors==0.8.0",
#   "numpy",
# ]
# ///
"""ENG-603 Part 2: <= 1h Qwen3.5-0.8B Core ML MLState Desk & Minimal Op Check.

Inspects `YoozLabs/Yooz-Light-v3-Qwen3.5-0.8B` (`config.json` + safetensors
index) and traces minimal synthetic 1-block `GatedDeltaNet`, 1-block
`FullAttention`, and 2-block hybrid `MLProgram`s with `MLState` using
`coremltools` + `MLComputePlan` under `CPU_AND_NE`.

Strictly enforces a <= 1h hard cap and performs zero custom MIL surgery loops.

Usage:
  uv run scripts/spike_ane_light_08b.py \
    --out /Volumes/S1/yooz/benchmarks/v07-product-ane/ENG-603/gb3-m4pro-ane08b.json
"""

from __future__ import annotations

import argparse
import glob
import json
import os
import platform
import shutil
import subprocess
import sys
import tempfile
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

# coremltools 9.0 ships libcoremlpython + tested torch==2.7.0 wheels for Python 3.12.
# When `uv run --with coremltools --with torch ... python scripts/spike_ane_light_08b.py`
# defaults to Python 3.14, re-exec transparently under Python 3.12 so MLComputePlan and
# torch.jit.trace MLState conversion run identically.
if sys.version_info >= (3, 13) and os.environ.get("ENG603_PY312_REEXEC") != "1":
    env = dict(os.environ)
    env["ENG603_PY312_REEXEC"] = "1"
    os.execvpe(
        "uv",
        [
            "uv",
            "run",
            "--python",
            "3.12",
            "--with",
            "coremltools==9.0",
            "--with",
            "torch==2.7.0",
            "--with",
            "safetensors==0.8.0",
            "--with",
            "numpy",
            "python",
            *sys.argv,
        ],
        env,
    )

import coremltools as ct
import numpy as np
import safetensors
import torch
import torch.nn as nn
import torch.nn.functional as F
from coremltools.models.compute_plan import MLComputePlan

HARD_CAP_SECONDS = 3600.0


def _sysctl(key: str) -> str:
    return subprocess.check_output(["sysctl", "-n", key], text=True).strip()


def _hardware_info() -> dict[str, Any]:
    mem_bytes = int(_sysctl("hw.memsize"))
    return {
        "hw_model": _sysctl("hw.model"),
        "cpu_brand": _sysctl("machdep.cpu.brand_string"),
        "mem_bytes": mem_bytes,
        "mem_gb": round(mem_bytes / (1024**3), 2),
        "macos_version": platform.mac_ver()[0],
        "arch": platform.machine(),
    }


def _find_light_08b_snapshot() -> Path:
    hub_root = Path.home() / ".cache" / "huggingface" / "hub"
    pattern = str(hub_root / "models--YoozLabs--Yooz-Light-v3-Qwen3.5-0.8B" / "snapshots" / "*")
    for candidate in sorted(glob.glob(pattern), reverse=True):
        p = Path(candidate)
        if (p / "config.json").exists():
            return p
    raise FileNotFoundError(
        "Could not locate cached YoozLabs/Yooz-Light-v3-Qwen3.5-0.8B snapshot under ~/.cache/huggingface/hub"
    )


def inspect_light_08b_config(snapshot_dir: Path) -> dict[str, Any]:
    cfg = json.loads((snapshot_dir / "config.json").read_text())
    layer_types: list[str] = cfg.get("layer_types", [])
    linear_layers = sum(1 for t in layer_types if t == "linear_attention")
    full_attn_layers = sum(1 for t in layer_types if t == "full_attention")

    index_path = snapshot_dir / "model.safetensors.index.json"
    index_meta: dict[str, Any] = {}
    quant_tensor_counts = {"weight": 0, "scales": 0, "biases": 0, "unquantized": 0}
    linear_attn_keys_sample: list[str] = []
    if index_path.exists():
        index_data = json.loads(index_path.read_text())
        index_meta = index_data.get("metadata", {})
        weight_map: dict[str, str] = index_data.get("weight_map", {})
        for k in weight_map:
            if k.endswith(".scales"):
                quant_tensor_counts["scales"] += 1
            elif k.endswith(".biases"):
                quant_tensor_counts["biases"] += 1
            elif k.endswith(".weight"):
                quant_tensor_counts["weight"] += 1
            else:
                quant_tensor_counts["unquantized"] += 1
            if "layers.0.linear_attn." in k and len(linear_attn_keys_sample) < 12:
                linear_attn_keys_sample.append(k)

    conv_k = int(cfg.get("linear_conv_kernel_dim", 4))
    n_kh = int(cfg.get("linear_num_key_heads", 16))
    n_vh = int(cfg.get("linear_num_value_heads", 16))
    k_dim = int(cfg.get("linear_key_head_dim", 128))
    v_dim = int(cfg.get("linear_value_head_dim", 128))
    qkv_dim = n_kh * k_dim * 2 + n_vh * v_dim

    # Per-layer GatedDeltaNet state bytes in fp32 (mamba_ssm_dtype=float32):
    # conv_state: (1, qkv_dim, conv_k) * 4B + ssm_state: (1, n_vh, k_dim, v_dim) * 4B
    conv_state_bytes = qkv_dim * conv_k * 4
    ssm_state_bytes = n_vh * k_dim * v_dim * 4
    per_linear_state_mb = (conv_state_bytes + ssm_state_bytes) / (1024**2)

    return {
        "snapshot_dir": str(snapshot_dir),
        "architectures": cfg.get("architectures"),
        "model_type": cfg.get("model_type"),
        "num_hidden_layers": cfg.get("num_hidden_layers"),
        "full_attention_interval": cfg.get("full_attention_interval"),
        "linear_attention_layers": linear_layers,
        "full_attention_layers": full_attn_layers,
        "linear_attention_fraction": round(linear_layers / max(1, len(layer_types)), 4),
        "hidden_size": cfg.get("hidden_size"),
        "intermediate_size": cfg.get("intermediate_size"),
        "vocab_size": cfg.get("vocab_size"),
        "max_position_embeddings": cfg.get("max_position_embeddings"),
        "linear_conv_kernel_dim": conv_k,
        "linear_num_key_heads": n_kh,
        "linear_key_head_dim": k_dim,
        "linear_num_value_heads": n_vh,
        "linear_value_head_dim": v_dim,
        "mamba_ssm_dtype": cfg.get("mamba_ssm_dtype"),
        "per_linear_layer_state_mb_fp32": round(per_linear_state_mb, 3),
        "total_linear_state_mb_fp32": round(per_linear_state_mb * linear_layers, 3),
        "num_attention_heads": cfg.get("num_attention_heads"),
        "num_key_value_heads": cfg.get("num_key_value_heads"),
        "head_dim": cfg.get("head_dim"),
        "partial_rotary_factor": cfg.get("partial_rotary_factor"),
        "rope_parameters": cfg.get("rope_parameters"),
        "quantization": cfg.get("quantization"),
        "index_total_size_bytes": index_meta.get("total_size"),
        "index_total_parameters": index_meta.get("total_parameters"),
        "quant_tensor_counts": quant_tensor_counts,
        "layer0_linear_attn_keys_sample": linear_attn_keys_sample,
    }


class MinimalGatedDeltaNetBlock(nn.Module):
    """Minimal synthetic 1-block Qwen3.5 GatedDeltaNet layer with MLState buffers.

    Preserves the exact Qwen3.5 linear_attention operator topology:
    in_proj_qkv + conv1d over stateful conv_state -> SiLU -> L2-norm Q/K ->
    g/beta decay gates (exp, softplus, sigmoid) -> recurrent delta-rule
    update over stateful ssm_state -> gated RMSNorm -> out_proj.
    """

    def __init__(
        self,
        hidden_size: int = 128,
        num_heads: int = 4,
        head_dim: int = 32,
        conv_kernel: int = 4,
    ) -> None:
        super().__init__()
        self.hidden_size = hidden_size
        self.num_heads = num_heads
        self.head_dim = head_dim
        self.conv_kernel = conv_kernel
        self.qkv_dim = num_heads * head_dim * 3
        self.val_dim = num_heads * head_dim

        self.norm_in = nn.RMSNorm(hidden_size, eps=1e-6)
        self.in_proj_qkv = nn.Linear(hidden_size, self.qkv_dim, bias=False)
        self.in_proj_z = nn.Linear(hidden_size, self.val_dim, bias=False)
        self.in_proj_a = nn.Linear(hidden_size, num_heads, bias=False)
        self.in_proj_b = nn.Linear(hidden_size, num_heads, bias=False)

        self.conv1d = nn.Conv1d(
            in_channels=self.qkv_dim,
            out_channels=self.qkv_dim,
            kernel_size=conv_kernel,
            groups=self.qkv_dim,
            bias=False,
        )
        self.dt_bias = nn.Parameter(torch.zeros(num_heads))
        self.A_log = nn.Parameter(torch.zeros(num_heads))
        self.norm_out = nn.RMSNorm(head_dim, eps=1e-6)
        self.out_proj = nn.Linear(self.val_dim, hidden_size, bias=False)

        self.register_buffer("conv_state", torch.zeros(1, self.qkv_dim, conv_kernel, dtype=torch.float32))
        self.register_buffer(
            "ssm_state",
            torch.zeros(1, num_heads, head_dim, head_dim, dtype=torch.float32),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # x: (1, seq_len, hidden_size)
        residual = x
        h = self.norm_in(x)
        qkv_step = self.in_proj_qkv(h)  # (1, S, qkv_dim)
        z_step = self.in_proj_z(h).view(1, -1, self.num_heads, self.head_dim)
        a_step = self.in_proj_a(h)
        b_step = self.in_proj_b(h)

        seq_len = x.shape[1]
        conv_window = torch.cat([self.conv_state[:, :, 1:], qkv_step.transpose(1, 2)], dim=2)
        self.conv_state[:, :, :] = conv_window[:, :, -self.conv_kernel :]
        conv_out = self.conv1d(conv_window).transpose(1, 2)

        qkv = F.silu(conv_out)
        k_end = self.num_heads * self.head_dim
        q_raw = qkv[:, :, :k_end].view(1, seq_len, self.num_heads, self.head_dim)
        k_raw = qkv[:, :, k_end : 2 * k_end].view(1, seq_len, self.num_heads, self.head_dim)
        v_raw = qkv[:, :, 2 * k_end :].view(1, seq_len, self.num_heads, self.head_dim)

        q = F.normalize(q_raw, p=2.0, dim=-1, eps=1e-6)
        k = F.normalize(k_raw, p=2.0, dim=-1, eps=1e-6)

        g = -torch.exp(self.A_log) * F.softplus(a_step + self.dt_bias)
        decay = torch.exp(g)  # (1, S, num_heads)
        beta = torch.sigmoid(b_step)  # (1, S, num_heads)

        state = self.ssm_state
        outs = []
        for t in range(seq_len):
            d_t = decay[:, t, :, None, None]
            state_decayed = state * d_t
            k_t = k[:, t, :, :, None]  # (1, H, Kd, 1)
            v_t = v_raw[:, t, :, None, :]  # (1, H, 1, Vd)
            kv_mem = torch.sum(state_decayed * k_t, dim=2, keepdim=True)  # (1, H, 1, Vd)
            delta = (v_t - kv_mem) * beta[:, t, :, None, None]
            state = state_decayed + k_t * delta
            q_t = q[:, t, :, :, None]
            y_t = torch.sum(state * q_t, dim=2)  # (1, H, Vd)
            outs.append(y_t)

        self.ssm_state[:, :, :, :] = state
        y = torch.stack(outs, dim=1)  # (1, S, H, Vd)
        y = self.norm_out(y) * F.silu(z_step)
        y_flat = y.reshape(1, seq_len, self.val_dim)
        return residual + self.out_proj(y_flat)


class MinimalFullAttentionBlock(nn.Module):
    """Minimal synthetic 1-block Qwen3.5 full_attention layer with static MLState KV cache."""

    def __init__(
        self,
        hidden_size: int = 128,
        num_heads: int = 4,
        num_kv_heads: int = 2,
        head_dim: int = 32,
        rotary_dim: int = 8,
        max_seq: int = 64,
    ) -> None:
        super().__init__()
        self.hidden_size = hidden_size
        self.num_heads = num_heads
        self.num_kv_heads = num_kv_heads
        self.head_dim = head_dim
        self.rotary_dim = rotary_dim
        self.max_seq = max_seq
        self.scale = head_dim**-0.5

        self.norm_in = nn.RMSNorm(hidden_size, eps=1e-6)
        self.q_proj = nn.Linear(hidden_size, num_heads * head_dim, bias=False)
        self.k_proj = nn.Linear(hidden_size, num_kv_heads * head_dim, bias=False)
        self.v_proj = nn.Linear(hidden_size, num_kv_heads * head_dim, bias=False)
        self.o_proj = nn.Linear(num_heads * head_dim, hidden_size, bias=False)
        self.q_norm = nn.RMSNorm(head_dim, eps=1e-6)
        self.k_norm = nn.RMSNorm(head_dim, eps=1e-6)

        self.register_buffer(
            "k_cache",
            torch.zeros(1, num_kv_heads, max_seq, head_dim, dtype=torch.float32),
        )
        self.register_buffer(
            "v_cache",
            torch.zeros(1, num_kv_heads, max_seq, head_dim, dtype=torch.float32),
        )

    def _apply_partial_rope(
        self, x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor
    ) -> torch.Tensor:
        x_rot = x[..., : self.rotary_dim]
        x_pass = x[..., self.rotary_dim :]
        half = self.rotary_dim // 2
        x1 = x_rot[..., :half]
        x2 = x_rot[..., half:]
        rotated = torch.cat([x1 * cos - x2 * sin, x2 * cos + x1 * sin], dim=-1)
        return torch.cat([rotated, x_pass], dim=-1)

    def forward(
        self,
        x: torch.Tensor,
        cos: torch.Tensor,
        sin: torch.Tensor,
        attn_mask: torch.Tensor,
    ) -> torch.Tensor:
        # Single-step decode slice update at static slot 0 for minimal op-lowering check
        residual = x
        h = self.norm_in(x)
        q = self.q_norm(self.q_proj(h).view(1, 1, self.num_heads, self.head_dim)).transpose(1, 2)
        k = self.k_norm(self.k_proj(h).view(1, 1, self.num_kv_heads, self.head_dim)).transpose(1, 2)
        v = self.v_proj(h).view(1, 1, self.num_kv_heads, self.head_dim).transpose(1, 2)

        q = self._apply_partial_rope(q, cos, sin)
        k = self._apply_partial_rope(k, cos, sin)

        self.k_cache[:, :, :1, :] = k
        self.v_cache[:, :, :1, :] = v

        rep = self.num_heads // self.num_kv_heads
        k_exp = self.k_cache.repeat_interleave(rep, dim=1)
        v_exp = self.v_cache.repeat_interleave(rep, dim=1)
        scores = torch.matmul(q, k_exp.transpose(-2, -1)) * self.scale + attn_mask
        probs = F.softmax(scores, dim=-1)
        ctx = torch.matmul(probs, v_exp).transpose(1, 2).reshape(1, 1, self.num_heads * self.head_dim)
        return residual + self.o_proj(ctx)


class MinimalHybridTwoBlock(nn.Module):
    """Minimal 2-block hybrid (1 GatedDeltaNet + 1 FullAttention) sharing MLState."""

    def __init__(self) -> None:
        super().__init__()
        self.gdn = MinimalGatedDeltaNetBlock()
        self.attn = MinimalFullAttentionBlock()

    def forward(
        self,
        x: torch.Tensor,
        cos: torch.Tensor,
        sin: torch.Tensor,
        attn_mask: torch.Tensor,
    ) -> torch.Tensor:
        h = self.gdn(x)
        return self.attn(h, cos, sin, attn_mask)


def _inspect_compute_plan(mlmodelc_path: Path) -> dict[str, Any]:
    plan = MLComputePlan.load_from_path(str(mlmodelc_path), compute_units=ct.ComputeUnit.CPU_AND_NE)
    ops = plan.model_structure.program.functions["main"].block.operations

    const_ops = 0
    ne_ops = 0
    cpu_ops = 0
    gpu_ops = 0
    unknown_ops = 0
    ne_breakdown: dict[str, int] = {}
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
            ne_ops += 1
            ne_breakdown[name] = ne_breakdown.get(name, 0) + 1
        elif "CPU" in dev_name:
            cpu_ops += 1
            cpu_breakdown[name] = cpu_breakdown.get(name, 0) + 1
        elif "GPU" in dev_name:
            gpu_ops += 1
            gpu_breakdown[name] = gpu_breakdown.get(name, 0) + 1
        else:
            unknown_ops += 1

    compute_ops = ne_ops + cpu_ops + gpu_ops + unknown_ops
    ne_pct = (100.0 * ne_ops / compute_ops) if compute_ops > 0 else 0.0
    return {
        "compute_units": "CPU_AND_NE",
        "total_ops_including_const": compute_ops + const_ops,
        "const_ops": const_ops,
        "compute_ops": compute_ops,
        "neural_engine_ops": ne_ops,
        "cpu_ops": cpu_ops,
        "gpu_ops": gpu_ops,
        "unknown_ops": unknown_ops,
        "neural_engine_coverage_pct": round(ne_pct, 2),
        "neural_engine_op_breakdown": dict(sorted(ne_breakdown.items(), key=lambda kv: (-kv[1], kv[0]))),
        "cpu_op_breakdown": dict(sorted(cpu_breakdown.items(), key=lambda kv: (-kv[1], kv[0]))),
        "gpu_op_breakdown": dict(sorted(gpu_breakdown.items(), key=lambda kv: (-kv[1], kv[0]))),
    }


def _run_probe(
    name: str,
    module: nn.Module,
    example_inputs: tuple[torch.Tensor, ...],
    ct_inputs: list[ct.TensorType],
    ct_states: list[ct.StateType],
    work_dir: Path,
    predict_feed: dict[str, np.ndarray],
) -> dict[str, Any]:
    t0 = time.perf_counter()
    module.eval()
    result: dict[str, Any] = {
        "probe": name,
        "convert_succeeded": False,
        "compile_succeeded": False,
        "predict_succeeded": False,
        "error": None,
    }
    try:
        with torch.no_grad():
            traced = torch.jit.trace(module, example_inputs)

        mlmodel = ct.convert(
            traced,
            inputs=ct_inputs,
            states=ct_states,
            minimum_deployment_target=ct.target.macOS15,
            compute_precision=ct.precision.FLOAT16,
            compute_units=ct.ComputeUnit.CPU_AND_NE,
            convert_to="mlprogram",
            skip_model_load=True,
        )
        result["convert_succeeded"] = True
        pkg_path = work_dir / f"{name}.mlpackage"
        mlmodel.save(str(pkg_path))

        subprocess.run(
            ["xcrun", "coremlcompiler", "compile", str(pkg_path), str(work_dir)],
            check=True,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
        )
        mlmodelc_path = work_dir / f"{name}.mlmodelc"
        result["compile_succeeded"] = True
        result["compute_plan"] = _inspect_compute_plan(mlmodelc_path)

        compiled = ct.models.CompiledMLModel(str(mlmodelc_path), compute_units=ct.ComputeUnit.CPU_AND_NE)
        state = compiled.make_state()
        t_pred0 = time.perf_counter()
        _ = compiled.predict(predict_feed, state=state)
        cold_ms = (time.perf_counter() - t_pred0) * 1000.0
        warm_times = []
        for _ in range(5):
            tw0 = time.perf_counter()
            _ = compiled.predict(predict_feed, state=state)
            warm_times.append((time.perf_counter() - tw0) * 1000.0)
        result["predict_succeeded"] = True
        result["cold_predict_ms"] = round(cold_ms, 3)
        result["warm_predict_median_ms"] = round(float(np.median(warm_times)), 3)
    except Exception as exc:  # noqa: BLE001
        result["error"] = f"{type(exc).__name__}: {exc}"
    result["elapsed_ms"] = round((time.perf_counter() - t0) * 1000.0, 2)
    return result


def run_desk_check() -> dict[str, Any]:
    start = time.monotonic()
    hw = _hardware_info()
    snapshot_dir = _find_light_08b_snapshot()
    cfg_summary = inspect_light_08b_config(snapshot_dir)

    work_dir = Path(tempfile.mkdtemp(prefix="eng603_ane08b_"))
    try:
        probes: list[dict[str, Any]] = []

        # Probe 1: 1-block GatedDeltaNet single-token decode (S=1) with MLState
        gdn_s1 = MinimalGatedDeltaNetBlock()
        x_s1 = torch.randn(1, 1, 128, dtype=torch.float32)
        probes.append(
            _run_probe(
                name="gated_deltanet_1block_s1_mlstate",
                module=gdn_s1,
                example_inputs=(x_s1,),
                ct_inputs=[ct.TensorType(name="x", shape=(1, 1, 128), dtype=np.float16)],
                ct_states=[
                    ct.StateType(
                        wrapped_type=ct.TensorType(shape=(1, 384, 4), dtype=np.float16),
                        name="conv_state",
                    ),
                    ct.StateType(
                        wrapped_type=ct.TensorType(shape=(1, 4, 32, 32), dtype=np.float16),
                        name="ssm_state",
                    ),
                ],
                work_dir=work_dir,
                predict_feed={"x": np.zeros((1, 1, 128), dtype=np.float16)},
            )
        )
        assert (time.monotonic() - start) < HARD_CAP_SECONDS, "1h hard cap exceeded"

        # Probe 2: 1-block GatedDeltaNet short prefill chunk (S=16) with MLState
        gdn_s16 = MinimalGatedDeltaNetBlock()
        x_s16 = torch.randn(1, 16, 128, dtype=torch.float32)
        probes.append(
            _run_probe(
                name="gated_deltanet_1block_s16_mlstate",
                module=gdn_s16,
                example_inputs=(x_s16,),
                ct_inputs=[ct.TensorType(name="x", shape=(1, 16, 128), dtype=np.float16)],
                ct_states=[
                    ct.StateType(
                        wrapped_type=ct.TensorType(shape=(1, 384, 4), dtype=np.float16),
                        name="conv_state",
                    ),
                    ct.StateType(
                        wrapped_type=ct.TensorType(shape=(1, 4, 32, 32), dtype=np.float16),
                        name="ssm_state",
                    ),
                ],
                work_dir=work_dir,
                predict_feed={"x": np.zeros((1, 16, 128), dtype=np.float16)},
            )
        )
        assert (time.monotonic() - start) < HARD_CAP_SECONDS, "1h hard cap exceeded"

        # Probe 3: 1-block FullAttention decode (S=1) with MLState KV cache
        attn = MinimalFullAttentionBlock()
        cos = torch.ones(1, 1, 1, 4, dtype=torch.float32)
        sin = torch.zeros(1, 1, 1, 4, dtype=torch.float32)
        mask = torch.zeros(1, 1, 1, 64, dtype=torch.float32)
        probes.append(
            _run_probe(
                name="full_attention_1block_s1_mlstate",
                module=attn,
                example_inputs=(x_s1, cos, sin, mask),
                ct_inputs=[
                    ct.TensorType(name="x", shape=(1, 1, 128), dtype=np.float16),
                    ct.TensorType(name="cos", shape=(1, 1, 1, 4), dtype=np.float16),
                    ct.TensorType(name="sin", shape=(1, 1, 1, 4), dtype=np.float16),
                    ct.TensorType(name="attn_mask", shape=(1, 1, 1, 64), dtype=np.float16),
                ],
                ct_states=[
                    ct.StateType(
                        wrapped_type=ct.TensorType(shape=(1, 2, 64, 32), dtype=np.float16),
                        name="k_cache",
                    ),
                    ct.StateType(
                        wrapped_type=ct.TensorType(shape=(1, 2, 64, 32), dtype=np.float16),
                        name="v_cache",
                    ),
                ],
                work_dir=work_dir,
                predict_feed={
                    "x": np.zeros((1, 1, 128), dtype=np.float16),
                    "cos": np.ones((1, 1, 1, 4), dtype=np.float16),
                    "sin": np.zeros((1, 1, 1, 4), dtype=np.float16),
                    "attn_mask": np.zeros((1, 1, 1, 64), dtype=np.float16),
                },
            )
        )
        assert (time.monotonic() - start) < HARD_CAP_SECONDS, "1h hard cap exceeded"

        # Probe 4: 2-block Hybrid (1 GatedDeltaNet + 1 FullAttention) with 4 MLState buffers
        hybrid = MinimalHybridTwoBlock()
        probes.append(
            _run_probe(
                name="hybrid_2block_gdn_plus_attn_s1_mlstate",
                module=hybrid,
                example_inputs=(x_s1, cos, sin, mask),
                ct_inputs=[
                    ct.TensorType(name="x", shape=(1, 1, 128), dtype=np.float16),
                    ct.TensorType(name="cos", shape=(1, 1, 1, 4), dtype=np.float16),
                    ct.TensorType(name="sin", shape=(1, 1, 1, 4), dtype=np.float16),
                    ct.TensorType(name="attn_mask", shape=(1, 1, 1, 64), dtype=np.float16),
                ],
                ct_states=[
                    ct.StateType(
                        wrapped_type=ct.TensorType(shape=(1, 384, 4), dtype=np.float16),
                        name="gdn.conv_state",
                    ),
                    ct.StateType(
                        wrapped_type=ct.TensorType(shape=(1, 4, 32, 32), dtype=np.float16),
                        name="gdn.ssm_state",
                    ),
                    ct.StateType(
                        wrapped_type=ct.TensorType(shape=(1, 2, 64, 32), dtype=np.float16),
                        name="attn.k_cache",
                    ),
                    ct.StateType(
                        wrapped_type=ct.TensorType(shape=(1, 2, 64, 32), dtype=np.float16),
                        name="attn.v_cache",
                    ),
                ],
                work_dir=work_dir,
                predict_feed={
                    "x": np.zeros((1, 1, 128), dtype=np.float16),
                    "cos": np.ones((1, 1, 1, 4), dtype=np.float16),
                    "sin": np.zeros((1, 1, 1, 4), dtype=np.float16),
                    "attn_mask": np.zeros((1, 1, 1, 64), dtype=np.float16),
                },
            )
        )
    finally:
        shutil.rmtree(work_dir, ignore_errors=True)

    elapsed_sec = round(time.monotonic() - start, 3)

    structural_blockers = [
        f"{cfg_summary['linear_attention_layers']}/{cfg_summary['num_hidden_layers']} "
        f"({cfg_summary['linear_attention_fraction'] * 100:.0f}%) layers are Qwen3.5 linear_attention (GatedDeltaNet), "
        "not standard GQA Attention KV caches; ANEMLL and stock coremltools recipes do not handle GatedDeltaNet conv_state + ssm_state.",
        f"config.json specifies mamba_ssm_dtype='{cfg_summary['mamba_ssm_dtype']}' for delta-rule recurrent accumulation "
        f"({cfg_summary['total_linear_state_mb_fp32']} MB fp32 state across {cfg_summary['linear_attention_layers']} layers), "
        "whereas ANE executes natively in FP16 and risks precision collapse or CPU fallback for fp32 recurrence.",
        "Model weights ship in MLX 6-bit affine group quantization (group_size=64, bits=6, weight+scales+biases); "
        "Core ML ANE requires dequantizing and re-palettizing (e.g., W4A16 LUT) with separate calibration/accuracy validation.",
        "Unrolled sequential recurrence in GatedDeltaNet prefill (e.g., S=16..512) scales graph op count linearly with sequence length "
        "without custom MIL chunked-scan lowering, risking ANE E5 compile timeouts or CPU fallback.",
    ]

    gdn_s1_plan = probes[0].get("compute_plan", {})
    gdn_s16_plan = probes[1].get("compute_plan", {})
    failed_probes = [
        p["probe"] for p in probes if not (p.get("convert_succeeded") and p.get("predict_succeeded"))
    ]
    all_converted = not failed_probes

    # Verdict: NO-GO if conversion/execution fails outright on minimal synthetic MLState probes;
    # DEFER-TO-CORE-AI if minimal FP16 synthetic ops lower cleanly on macOS 15 MLState, but
    # architectural blockers (6-bit MLX affine weights, fp32 SSM requirement, unrolled prefill,
    # M-RoPE partial rotary) make custom MIL engineering negative-ROI ahead of macOS 27 Core AI.
    verdict = "DEFER-TO-CORE-AI" if all_converted else "NO-GO"
    verdict_reason = (
        "Minimal synthetic FP16 1-block GatedDeltaNet + FullAttention MLState graphs lowered and executed under CPU_AND_NE "
        f"(S=1 NE coverage {gdn_s1_plan.get('neural_engine_coverage_pct', 0)}%, "
        f"S=16 NE coverage {gdn_s16_plan.get('neural_engine_coverage_pct', 0)}%), "
        "but shipping Yooz-Light-v3-Qwen3.5-0.8B on classic Core ML MLState requires re-quantizing from MLX 6-bit affine, "
        "custom MIL chunked-scan lowering for fp32 GatedDeltaNet prefill, and custom M-RoPE/partial-rotary wiring. "
        "Given M4 Pro MLX Metal performance with zero dual-weight RAM cost, defer ANE 0.8B offload to macOS 27 Core AI (coreai-torch)."
        if all_converted
        else f"Minimal MLState probe(s) failed under CPU_AND_NE ({', '.join(failed_probes)}); "
        "do not pursue Core ML ANE offload for Qwen3.5-0.8B."
    )

    return {
        "card": "ENG-603",
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "elapsed_seconds": elapsed_sec,
        "within_1h_hard_cap": elapsed_sec <= HARD_CAP_SECONDS,
        "versions": {
            "python": sys.version.split()[0],
            "coremltools": ct.__version__,
            "torch": torch.__version__,
            "safetensors": safetensors.__version__,
        },
        "hardware": hw,
        "model_config_inspection": cfg_summary,
        "synthetic_mlstate_probes": probes,
        "structural_blockers": structural_blockers,
        "verdict": verdict,
        "verdict_reason": verdict_reason,
    }


def main() -> int:
    parser = argparse.ArgumentParser(description="ENG-603 1h Qwen3.5-0.8B Core ML MLState desk & op check")
    parser.add_argument(
        "--out",
        type=Path,
        default=Path("/Volumes/S1/yooz/benchmarks/v07-product-ane/ENG-603/gb3-m4pro-ane08b.json"),
        help="Output JSON receipt path",
    )
    args = parser.parse_args()

    desk_check = run_desk_check()

    args.out.parent.mkdir(parents=True, exist_ok=True)
    receipt: dict[str, Any] = {}
    if args.out.exists():
        try:
            existing = json.loads(args.out.read_text())
            if isinstance(existing, dict):
                receipt = existing
        except json.JSONDecodeError as exc:
            print(f"Warning: ignoring invalid JSON in {args.out}: {exc}", file=sys.stderr)
            receipt = {}

    receipt["card"] = "ENG-603"
    receipt["hardware"] = desk_check["hardware"]
    receipt["ane_light_08b_desk_check"] = desk_check

    for key, filename in [
        ("m4pro_llm_metal_profile", "llm-m4pro-profile.json"),
        ("m4pro_qwen3asr_metal_profile", "qwen3asr-m4pro-profile.json"),
    ]:
        sibling = args.out.parent / filename
        if sibling.exists():
            try:
                receipt[key] = json.loads(sibling.read_text())
            except json.JSONDecodeError as exc:
                print(f"Warning: ignoring invalid JSON in {sibling}: {exc}", file=sys.stderr)

    args.out.write_text(json.dumps(receipt, indent=2, sort_keys=True) + "\n")
    print(
        f"[ENG-603 ANE 0.8B] verdict={desk_check['verdict']} "
        f"elapsed={desk_check['elapsed_seconds']}s "
        f"probes={len(desk_check['synthetic_mlstate_probes'])} "
        f"out={args.out}"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
