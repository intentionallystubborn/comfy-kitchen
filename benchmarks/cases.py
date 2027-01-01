"""Benchmark case definitions for comfy-kitchen core ops and dispatch.

Imports torch and comfy_kitchen lazily inside setup() so ``--list`` works in
environments without torch installed.
"""

from __future__ import annotations

import re
from collections.abc import Callable
from dataclasses import dataclass
from typing import Any


@dataclass(frozen=True)
class Case:
    name: str
    group: str
    device_req: str  # "any" or "cuda"
    setup: Callable[[Any], tuple[Callable[[], Any], int, int]]
    description: str


# ---------------------------------------------------------------------------
# dispatch (works on CPU and CUDA)
# ---------------------------------------------------------------------------


def _setup_registry_hit_int8(device):
    import torch
    from comfy_kitchen.registry import registry

    dtype = torch.bfloat16 if device.type == "cuda" else torch.float32
    kw = {
        "x": torch.zeros((16, 64), dtype=dtype, device=device),
        "weight": torch.zeros((64, 64), dtype=torch.int8, device=device),
        "weight_scale": torch.ones((1,), dtype=torch.float32, device=device),
        "bias": None,
        "out_dtype": dtype,
        "convrot": False,
        "convrot_groupsize": 256,
        "input_act": None,
        "input_act_weight": None,
        "input_act_eps": 0.0,
        "residual": None,
        "residual_scale": None,
    }
    registry.get_implementation("int8_linear", kwargs=kw)
    return (lambda: registry.get_implementation("int8_linear", kwargs=kw)), 0, 0


def _setup_registry_hit_adaln(device):
    import torch
    from comfy_kitchen.registry import registry

    dtype = torch.bfloat16 if device.type == "cuda" else torch.float32
    kw = {
        "x": torch.zeros((1, 16, 64), dtype=dtype, device=device),
        "scale": torch.zeros((1, 1, 64), dtype=dtype, device=device),
        "shift": torch.zeros((1, 1, 64), dtype=dtype, device=device),
        "eps": 1e-6,
    }
    registry.get_implementation("adaln", kwargs=kw)
    return (lambda: registry.get_implementation("adaln", kwargs=kw)), 0, 0


def _setup_registry_list_na3d(device):
    import torch
    from comfy_kitchen.registry import registry

    dtype = torch.bfloat16 if device.type == "cuda" else torch.float32
    q = torch.zeros((1, 2, 4, 4, 2, 32), dtype=dtype, device=device)
    kw = {
        "q": q,
        "k": q,
        "v": q,
        "kernel_size": [3, 7, 7],
        "is_causal": [False, False, False],
        "scale": None,
    }
    registry.get_implementation("na3d", kwargs=kw)
    return (lambda: registry.get_implementation("na3d", kwargs=kw)), 0, 0


def _setup_registry_list_sol_attn(device):
    import torch
    from comfy_kitchen.registry import registry

    dtype = torch.bfloat16 if device.type == "cuda" else torch.float32
    q = torch.zeros((1, 64, 2, 128), dtype=dtype, device=device)
    kw = {
        "q": q,
        "k": q,
        "v": q,
        "tau": 1.0,
        "scale": None,
        "sink_blocks": [0, 0],
        "sink_q": [0, 0],
        "key_bias": None,
        "topk_ratio": 0.0,
        "tail": True,
        "block_len": None,
        "coarse_gate": None,
        "token_aug": 0,
        "q_offset": 0,
        "key_order_from": None,
    }
    registry.get_implementation("sol_attn", kwargs=kw)
    return (lambda: registry.get_implementation("sol_attn", kwargs=kw)), 0, 0


def _setup_op_adaln_tiny(device):
    import torch
    import comfy_kitchen as ck

    dtype = torch.bfloat16 if device.type == "cuda" else torch.float32
    x = torch.randn((1, 1, 64), dtype=dtype, device=device)
    s = torch.randn((1, 1, 64), dtype=dtype, device=device)
    sh = torch.randn((1, 1, 64), dtype=dtype, device=device)
    return (lambda: ck.adaln(x, s, sh, 1e-6)), 0, 0


def _setup_op_fp8_quant_tiny(device):
    import torch
    import comfy_kitchen as ck

    dtype = torch.bfloat16 if device.type == "cuda" else torch.float32
    x = torch.randn((1, 64), dtype=dtype, device=device)
    scale = torch.tensor([1.0], dtype=torch.float32, device=device)
    return (lambda: ck.quantize_per_tensor_fp8(x, scale)), 0, 0


def _setup_op_rope_tiny(device):
    import torch
    import comfy_kitchen as ck

    dtype = torch.bfloat16 if device.type == "cuda" else torch.float32
    q = torch.randn((1, 4, 8, 64), dtype=dtype, device=device)
    k = torch.randn((1, 4, 8, 64), dtype=dtype, device=device)
    freqs = torch.randn((1, 1, 8, 32, 2, 2), dtype=torch.float32, device=device)
    return (lambda: ck.apply_rope(q, k, freqs)), 0, 0


# ---------------------------------------------------------------------------
# norm (CUDA)
# ---------------------------------------------------------------------------


def _make_adaln_setup(tokens: int, dim: int, rms: bool = False):
    def _setup(device):
        import torch
        import comfy_kitchen as ck

        x = torch.randn((1, tokens, dim), dtype=torch.bfloat16, device=device)
        s = torch.randn((1, 1, dim), dtype=torch.bfloat16, device=device)
        sh = torch.randn((1, 1, dim), dtype=torch.bfloat16, device=device)
        op = ck.rms_adaln if rms else ck.adaln
        bytes_moved = 2 * x.nbytes + s.nbytes + sh.nbytes
        return (lambda: op(x, s, sh, 1e-6)), bytes_moved, 0

    return _setup


# ---------------------------------------------------------------------------
# quant (CUDA)
# ---------------------------------------------------------------------------


def _setup_fp8_quant(device):
    import torch
    import comfy_kitchen as ck

    x = torch.randn((4096, 3072), dtype=torch.bfloat16, device=device)
    scale = torch.tensor([1.0], dtype=torch.float32, device=device)
    bytes_moved = x.nbytes + x.numel() * 1
    return (lambda: ck.quantize_per_tensor_fp8(x, scale)), bytes_moved, 0


def _setup_fp8_dequant(device):
    import torch
    import comfy_kitchen as ck

    x = torch.randn((4096, 3072), dtype=torch.bfloat16, device=device)
    scale = torch.tensor([1.0], dtype=torch.float32, device=device)
    qx = ck.quantize_per_tensor_fp8(x, scale)
    bytes_moved = qx.nbytes + x.numel() * 2
    return (lambda: ck.dequantize_per_tensor_fp8(qx, scale, output_type=torch.bfloat16)), bytes_moved, 0


def _setup_nvfp4_quant(device):
    import torch
    import comfy_kitchen as ck

    x = torch.randn((4096, 3072), dtype=torch.bfloat16, device=device)
    scale = torch.tensor([1.0], dtype=torch.float32, device=device)
    bytes_moved = x.nbytes + (x.numel() // 2) + (4096 * (3072 // 16))
    return (lambda: ck.quantize_nvfp4(x, scale, pad_16x=False)), bytes_moved, 0


def _setup_nvfp4_dequant(device):
    import torch
    import comfy_kitchen as ck

    x = torch.randn((4096, 3072), dtype=torch.bfloat16, device=device)
    scale = torch.tensor([1.0], dtype=torch.float32, device=device)
    qx, sx = ck.quantize_nvfp4(x, scale, pad_16x=False)
    bytes_moved = qx.nbytes + sx.nbytes + x.numel() * 2
    return (lambda: ck.dequantize_nvfp4(qx, scale, sx, output_type=torch.bfloat16)), bytes_moved, 0


def _setup_mxfp8_quant(device):
    import torch
    import comfy_kitchen as ck

    x = torch.randn((4096, 3072), dtype=torch.bfloat16, device=device)
    bytes_moved = x.nbytes + x.numel() + (4096 * (3072 // 32))
    return (lambda: ck.quantize_mxfp8(x, pad_32x=False)), bytes_moved, 0


def _setup_int8_rowwise_quant(device):
    import torch
    import comfy_kitchen as ck

    x = torch.randn((4096, 3072), dtype=torch.bfloat16, device=device)
    bytes_moved = x.nbytes + x.numel() + 4096 * 4
    return (lambda: ck.quantize_int8_rowwise(x)), bytes_moved, 0


# ---------------------------------------------------------------------------
# rope (CUDA)
# ---------------------------------------------------------------------------


def _setup_apply_rope_flux(device):
    import torch
    import comfy_kitchen as ck

    q = torch.randn((1, 24, 4352, 128), dtype=torch.bfloat16, device=device)
    k = torch.randn((1, 24, 4352, 128), dtype=torch.bfloat16, device=device)
    freqs = torch.randn((1, 1, 4352, 64, 2, 2), dtype=torch.float32, device=device)
    bytes_moved = 2 * (q.nbytes + k.nbytes) + freqs.nbytes
    return (lambda: ck.apply_rope(q, k, freqs)), bytes_moved, 0


def _setup_rms_rope_flux(device):
    import torch
    import comfy_kitchen as ck

    q = torch.randn((1, 24, 4352, 128), dtype=torch.bfloat16, device=device)
    k = torch.randn((1, 24, 4352, 128), dtype=torch.bfloat16, device=device)
    freqs = torch.randn((1, 1, 4352, 64, 2, 2), dtype=torch.float32, device=device)
    qs = torch.ones((128,), dtype=torch.bfloat16, device=device)
    ks = torch.ones((128,), dtype=torch.bfloat16, device=device)
    bytes_moved = 2 * (q.nbytes + k.nbytes) + freqs.nbytes + qs.nbytes + ks.nbytes
    return (lambda: ck.rms_rope(q, k, freqs, qs, ks, 1e-6)), bytes_moved, 0


def _setup_rms_rope_split_half_wan(device):
    import torch
    import comfy_kitchen as ck

    q = torch.randn((1, 4096, 16, 128), dtype=torch.bfloat16, device=device)
    k = torch.randn((1, 4096, 16, 128), dtype=torch.bfloat16, device=device)
    freqs = torch.randn((1, 4096, 1, 64, 2, 2), dtype=torch.float32, device=device)
    qs = torch.ones((128,), dtype=torch.bfloat16, device=device)
    ks = torch.ones((128,), dtype=torch.bfloat16, device=device)
    bytes_moved = 2 * (q.nbytes + k.nbytes) + freqs.nbytes + qs.nbytes + ks.nbytes
    return (lambda: ck.rms_rope_split_half(q, k, freqs, qs, ks, 1e-6)), bytes_moved, 0


# ---------------------------------------------------------------------------
# gemm (CUDA)
# ---------------------------------------------------------------------------


def _setup_int8_linear_m1(device):
    import torch
    import comfy_kitchen as ck

    m, n, k = 1, 3072, 3072
    x = torch.randn((m, k), dtype=torch.bfloat16, device=device)
    w = torch.randint(-127, 127, (n, k), dtype=torch.int8, device=device)
    ws = torch.tensor([0.01], dtype=torch.float32, device=device)
    bias = torch.randn((n,), dtype=torch.bfloat16, device=device)
    bytes_moved = x.nbytes + w.nbytes + bias.nbytes + m * n * 2
    flops = 2 * m * n * k
    return (
        lambda: ck.int8_linear(x, w, ws, bias=bias, out_dtype=torch.bfloat16),
        bytes_moved,
        flops,
    )


def _setup_int8_linear_m4096(device):
    import torch
    import comfy_kitchen as ck

    m, n, k = 4096, 3072, 3072
    x = torch.randn((m, k), dtype=torch.bfloat16, device=device)
    w = torch.randint(-127, 127, (n, k), dtype=torch.int8, device=device)
    ws = torch.tensor([0.01], dtype=torch.float32, device=device)
    flops = 2 * m * n * k
    return (
        lambda: ck.int8_linear(x, w, ws, out_dtype=torch.bfloat16),
        0,
        flops,
    )


def _setup_int8_linear_convrot_m4096(device):
    import torch
    import comfy_kitchen as ck

    m, n, k = 4096, 3072, 3072
    x = torch.randn((m, k), dtype=torch.bfloat16, device=device)
    w = torch.randint(-127, 127, (n, k), dtype=torch.int8, device=device)
    ws = torch.full((n,), 0.01, dtype=torch.float32, device=device)
    flops = 2 * m * n * k
    return (
        lambda: ck.int8_linear(
            x, w, ws, out_dtype=torch.bfloat16, convrot=True, convrot_groupsize=256
        ),
        0,
        flops,
    )


def _setup_fp16_linear_m4096(device):
    import torch
    import comfy_kitchen as ck

    m, n, k = 4096, 3072, 3072
    x = torch.randn((m, k), dtype=torch.float16, device=device)
    w = torch.randn((n, k), dtype=torch.float16, device=device)
    bias = torch.randn((n,), dtype=torch.float16, device=device)
    flops = 2 * m * n * k
    return (lambda: ck.fp16_linear(x, w, bias)), 0, flops


def _setup_scaled_mm_nvfp4_m4096(device):
    import torch
    import comfy_kitchen as ck

    m, n, k = 4096, 3072, 3072
    a_f = torch.randn((m, k), dtype=torch.bfloat16, device=device)
    b_f = torch.randn((n, k), dtype=torch.bfloat16, device=device)
    sa = torch.tensor([1.0], dtype=torch.float32, device=device)
    sb = torch.tensor([1.0], dtype=torch.float32, device=device)
    qa, ba = ck.quantize_nvfp4(a_f, sa, pad_16x=False)
    qb, bb = ck.quantize_nvfp4(b_f, sb, pad_16x=False)
    flops = 2 * m * n * k
    return (
        lambda: ck.scaled_mm_nvfp4(qa, qb, sa, sb, ba, bb, out_dtype=torch.bfloat16),
        0,
        flops,
    )


# ---------------------------------------------------------------------------
# attn (CUDA)
# ---------------------------------------------------------------------------


def _setup_sol_attn(device):
    import torch
    import comfy_kitchen as ck

    if not ck.sol_attn_is_available(device, 128):
        raise RuntimeError("sol_attn compiled backend unavailable for head_dim=128")
    b, t, h, d = 1, 16384, 24, 128
    q = torch.randn((b, t, h, d), dtype=torch.bfloat16, device=device)
    k = torch.randn((b, t, h, d), dtype=torch.bfloat16, device=device)
    v = torch.randn((b, t, h, d), dtype=torch.bfloat16, device=device)
    return (lambda: ck.sol_attn(q, k, v)), 0, 0


def _setup_na3d(device):
    import torch
    import comfy_kitchen as ck

    q = torch.randn((1, 8, 16, 16, 8, 64), dtype=torch.bfloat16, device=device)
    k = torch.randn((1, 8, 16, 16, 8, 64), dtype=torch.bfloat16, device=device)
    v = torch.randn((1, 8, 16, 16, 8, 64), dtype=torch.bfloat16, device=device)
    return (lambda: ck.na3d(q, k, v, kernel_size=[3, 7, 7])), 0, 0


ALL_CASES: list[Case] = [
    # dispatch
    Case("dispatch/registry_hit_int8", "dispatch", "any", _setup_registry_hit_int8, "Cached registry lookup for int8_linear"),
    Case("dispatch/registry_hit_adaln", "dispatch", "any", _setup_registry_hit_adaln, "Cached registry lookup for adaln"),
    Case("dispatch/registry_list_na3d", "dispatch", "any", _setup_registry_list_na3d, "Registry lookup with list kwargs (na3d)"),
    Case("dispatch/registry_list_sol_attn", "dispatch", "any", _setup_registry_list_sol_attn, "Registry lookup with list kwargs (sol_attn)"),
    Case("dispatch/op_adaln_tiny", "dispatch", "any", _setup_op_adaln_tiny, "Tiny adaln call overhead"),
    Case("dispatch/op_fp8_quant_tiny", "dispatch", "any", _setup_op_fp8_quant_tiny, "Tiny fp8 quantize call overhead"),
    Case("dispatch/op_rope_tiny", "dispatch", "any", _setup_op_rope_tiny, "Tiny apply_rope call overhead"),
    # norm
    Case("norm/adaln_128x3072_bf16", "norm", "cuda", _make_adaln_setup(128, 3072, rms=False), "AdaLN (1, 128, 3072) bf16"),
    Case("norm/adaln_4096x3072_bf16", "norm", "cuda", _make_adaln_setup(4096, 3072, rms=False), "AdaLN (1, 4096, 3072) bf16"),
    Case("norm/rms_adaln_4096x3072_bf16", "norm", "cuda", _make_adaln_setup(4096, 3072, rms=True), "RMS-AdaLN (1, 4096, 3072) bf16"),
    Case("norm/adaln_16384x3072_bf16", "norm", "cuda", _make_adaln_setup(16384, 3072, rms=False), "AdaLN (1, 16384, 3072) bf16"),
    # quant
    Case("quant/fp8_quant_4096x3072_bf16", "quant", "cuda", _setup_fp8_quant, "Per-tensor FP8 quantize 4096x3072 bf16"),
    Case("quant/fp8_dequant_4096x3072_bf16", "quant", "cuda", _setup_fp8_dequant, "Per-tensor FP8 dequantize 4096x3072 -> bf16"),
    Case("quant/nvfp4_quant_4096x3072_bf16", "quant", "cuda", _setup_nvfp4_quant, "NVFP4 block quantize 4096x3072 bf16"),
    Case("quant/nvfp4_dequant_4096x3072_bf16", "quant", "cuda", _setup_nvfp4_dequant, "NVFP4 block dequantize 4096x3072 -> bf16"),
    Case("quant/mxfp8_quant_4096x3072_bf16", "quant", "cuda", _setup_mxfp8_quant, "MXFP8 block quantize 4096x3072 bf16"),
    Case("quant/int8_rowwise_4096x3072_bf16", "quant", "cuda", _setup_int8_rowwise_quant, "INT8 rowwise quantize 4096x3072 bf16"),
    # rope
    Case("rope/apply_rope_flux_bf16", "rope", "cuda", _setup_apply_rope_flux, "Interleaved RoPE FLUX (1,24,4352,128) bf16"),
    Case("rope/rms_rope_flux_bf16", "rope", "cuda", _setup_rms_rope_flux, "Fused RMSNorm+RoPE FLUX (1,24,4352,128) bf16"),
    Case("rope/rms_rope_split_half_wan_bf16", "rope", "cuda", _setup_rms_rope_split_half_wan, "Split-half RMSNorm+RoPE WAN (1,4096,16,128) bf16"),
    # gemm
    Case("gemm/int8_linear_m1_3072x3072_bf16", "gemm", "cuda", _setup_int8_linear_m1, "INT8 linear M=1 GEMV 3072x3072 bf16"),
    Case("gemm/int8_linear_m4096_3072x3072_bf16", "gemm", "cuda", _setup_int8_linear_m4096, "INT8 linear M=4096 3072x3072 bf16"),
    Case("gemm/int8_linear_convrot_m4096_3072x3072_bf16", "gemm", "cuda", _setup_int8_linear_convrot_m4096, "INT8 ConvRot linear M=4096 3072x3072 bf16"),
    Case("gemm/fp16_linear_m4096_3072x3072_fp16", "gemm", "cuda", _setup_fp16_linear_m4096, "FP16 linear M=4096 3072x3072 fp16"),
    Case("gemm/scaled_mm_nvfp4_m4096_3072x3072_bf16", "gemm", "cuda", _setup_scaled_mm_nvfp4_m4096, "NVFP4 scaled_mm M=4096 3072x3072 bf16"),
    # attn
    Case("attn/sol_attn_1x16384x24x128_bf16", "attn", "cuda", _setup_sol_attn, "Sol-Attn (1,16384,24,128) bf16"),
    Case("attn/na3d_1x8x16x16x8x64_bf16", "attn", "cuda", _setup_na3d, "NA3D (1,8,16,16,8,64) k=(3,7,7) bf16"),
]


def select_cases(
    groups: list[str] | None = None,
    pattern: str | None = None,
) -> list[Case]:
    """Filter ALL_CASES by comma-separated/repeated group names and regex/substring pattern."""
    selected = ALL_CASES
    if groups:
        wanted: set[str] = set()
        for entry in groups:
            for item in entry.split(","):
                item = item.strip()
                if item:
                    wanted.add(item)
        if wanted:
            selected = [c for c in selected if c.group in wanted]

    if pattern:
        try:
            rx = re.compile(pattern, re.IGNORECASE)
            selected = [c for c in selected if rx.search(c.name) or rx.search(c.description)]
        except re.error:
            low = pattern.lower()
            selected = [c for c in selected if low in c.name.lower() or low in c.description.lower()]

    return selected
