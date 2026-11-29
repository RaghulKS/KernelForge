"""Triton scaled dot-product attention, forward only.

Tiled online-softmax attention following the tiling of Dao et al. 2022 (not the official FlashAttention
implementation): each program owns BLOCK_M query rows of one (batch, head), streams BLOCK_N key/value tiles,
and keeps a running row max ``m_i``, denominator ``l_i`` and output accumulator in fp32; when the max grows the
accumulator and denominator are rescaled by exp(m_old - m_new). The N x N score matrix is never materialized.

* causal: key tiles entirely above the diagonal are skipped (loop bound), tiles strictly below it run without
  masks, and only the tiles overlapping the diagonal apply the causal mask.
* arbitrary N: query rows / key columns beyond N are masked (q rows loaded as 0, keys scored -inf, v as 0).
* softmax is evaluated with exp2 and scale * log2(e) folded into one multiply.
* fp32 inputs use ``input_precision="ieee"`` (true fp32, not TF32); P is cast to V's dtype for the PV product
  (the standard fp16/bf16 choice), kept fp32 for fp32 inputs.
* D must be one of {32, 64, 128} (constexpr tile width).
"""

import math

import torch
import triton.language as tl

import triton

from ..._validate import check
from ._common import validate

SUPPORTED_D = (32, 64, 128)
LOG2E = 1.4426950408889634
NEG_INF = tl.constexpr(float("-inf"))
# (BLOCK_M, BLOCK_N, num_warps, num_stages). The search space is picked per call from (dtype, D) by
# ``_prune_configs``; the autotune key is bucketed N, D, causal (+ dtype, added by the autotuner).
# fp16/bf16: Tensor Core (mma.sync) path, big tiles are fine.
_TC_CONFIGS = ((128, 64, 4, 3), (128, 64, 8, 2), (64, 64, 4, 3), (64, 64, 4, 2), (128, 32, 4, 3), (64, 32, 4, 3),
               (32, 32, 2, 3))
# fp32 ("ieee" dots lower to FFMA). Triton's FMA dot keeps both operands of a dot (K = D for Q K^T) in per-thread
# registers, so for D >= 64 the large tiles above either overflow shared memory (fp32 tiles are 2x wider; at D=128
# six of the seven did not fit sm_89's 99 KB) or compile to a local-memory frame of thousands of words
# (thousands of LDL/STL, ~1 TFLOPS). These small-BLOCK_N tiles are the spill-free (n_spills == 0, < 99 KB smem for
# D in {64, 128}) members of the L40S sweep in scripts/profiling/triton_attention_configs.py: ~13-15 TFLOPS.
_FP32_CONFIGS = ((64, 32, 8, 2), (64, 16, 4, 3), (64, 16, 4, 2), (32, 64, 8, 2), (32, 32, 4, 3), (32, 32, 4, 2),
                 (16, 32, 2, 2), (128, 16, 8, 2))
# fp32 at D=32 (K=32 operands fit in registers): the wide tiles are best again (~19-20 TFLOPS vs ~13 for the
# small ones); these are the spill-free ones of the sweep (the old (128,64,4,3) here spills 1288 words, 0.7 TFLOPS).
_FP32_D32_CONFIGS = ((64, 64, 4, 1), (64, 64, 4, 2), (128, 64, 8, 2), (128, 64, 8, 3), (32, 64, 2, 1),
                     (64, 16, 2, 1))
# tests/triton_kernels/test_triton_attention.py re-checks "spill-free" for every fp32 config, so a Triton upgrade
# that changes the FMA lowering cannot silently bring the pathology back.


def attention_configs(dtype: torch.dtype, d: int) -> tuple:
    """The (BLOCK_M, BLOCK_N, num_warps, num_stages) search space for ``dtype`` and head dim ``d``."""
    if dtype != torch.float32:
        return _TC_CONFIGS
    return _FP32_D32_CONFIGS if d <= 32 else _FP32_CONFIGS


def _prune_configs(configs, named_args, **kwargs):
    allowed = attention_configs(named_args["q_ptr"].dtype, kwargs["D"])
    return [c for c in configs if (c.kwargs["BLOCK_M"], c.kwargs["BLOCK_N"], c.num_warps, c.num_stages) in allowed]


@triton.jit
def _attn_inner(acc, l_i, m_i, q, k_base, v_base, offs_m, offs_d, lo, hi, N, qk_scale, D: tl.constexpr,
                BLOCK_N: tl.constexpr, MASK: tl.constexpr, CAUSAL: tl.constexpr):
    for start_n in range(lo, hi, BLOCK_N):
        offs_n = start_n + tl.arange(0, BLOCK_N)
        if MASK:
            n_mask = offs_n < N
            k = tl.load(k_base + offs_n[:, None] * D + offs_d[None, :], mask=n_mask[:, None], other=0.0)
            v = tl.load(v_base + offs_n[:, None] * D + offs_d[None, :], mask=n_mask[:, None], other=0.0)
        else:
            k = tl.load(k_base + offs_n[:, None] * D + offs_d[None, :])
            v = tl.load(v_base + offs_n[:, None] * D + offs_d[None, :])
        s = tl.dot(q, tl.trans(k), input_precision="ieee") * qk_scale  # log2-domain scores [BLOCK_M, BLOCK_N]
        if MASK:
            valid = n_mask[None, :]
            if CAUSAL:
                valid = valid & (offs_m[:, None] >= offs_n[None, :])
            s = tl.where(valid, s, NEG_INF)
        m_new = tl.maximum(m_i, tl.max(s, axis=1))  # finite after the first tile: key 0 is valid for every row
        alpha = tl.exp2(m_i - m_new)  # exp2(-inf) = 0 on the first tile
        p = tl.exp2(s - m_new[:, None])
        l_i = l_i * alpha + tl.sum(p, axis=1)
        acc = acc * alpha[:, None]
        acc = tl.dot(p.to(v.dtype), v, acc, input_precision="ieee")
        m_i = m_new
    return acc, l_i, m_i


@triton.autotune(
    configs=[triton.Config({"BLOCK_M": bm, "BLOCK_N": bn}, num_warps=w, num_stages=s)
             for bm, bn, w, s in dict.fromkeys(_TC_CONFIGS + _FP32_CONFIGS + _FP32_D32_CONFIGS)],
    key=["N_B", "D", "CAUSAL"],
    prune_configs_by={"early_config_prune": _prune_configs},
)
@triton.jit(do_not_specialize=["N"])  # N only feeds loop bounds / masks: one binary for every length
def _attn_fwd(q_ptr, k_ptr, v_ptr, o_ptr, N, N_B, qk_scale, D: tl.constexpr, CAUSAL: tl.constexpr,
              BLOCK_M: tl.constexpr, BLOCK_N: tl.constexpr):
    pid_m = tl.program_id(0)
    base = tl.program_id(1).to(tl.int64) * N * D  # (b, h) slab; tensors are contiguous (B, H, N, D)
    offs_m = pid_m * BLOCK_M + tl.arange(0, BLOCK_M)
    offs_d = tl.arange(0, D)
    q = tl.load(q_ptr + base + offs_m[:, None] * D + offs_d[None, :], mask=offs_m[:, None] < N, other=0.0)
    k_base = k_ptr + base
    v_base = v_ptr + base
    m_i = tl.full([BLOCK_M], float("-inf"), dtype=tl.float32)
    l_i = tl.zeros([BLOCK_M], dtype=tl.float32)
    acc = tl.zeros([BLOCK_M, D], dtype=tl.float32)
    if CAUSAL:
        diag = (pid_m * BLOCK_M // BLOCK_N) * BLOCK_N  # first key tile touching the diagonal
        acc, l_i, m_i = _attn_inner(acc, l_i, m_i, q, k_base, v_base, offs_m, offs_d, 0, diag, N, qk_scale, D,
                                    BLOCK_N, False, True)
        hi = min((pid_m + 1) * BLOCK_M, N)  # tiles starting at or beyond the last query row are fully masked
        acc, l_i, m_i = _attn_inner(acc, l_i, m_i, q, k_base, v_base, offs_m, offs_d, diag, hi, N, qk_scale, D,
                                    BLOCK_N, True, True)
    else:
        acc, l_i, m_i = _attn_inner(acc, l_i, m_i, q, k_base, v_base, offs_m, offs_d, 0, N, N, qk_scale, D,
                                    BLOCK_N, True, False)
    acc = acc / l_i[:, None]
    tl.store(o_ptr + base + offs_m[:, None] * D + offs_d[None, :], acc.to(o_ptr.dtype.element_ty),
             mask=offs_m[:, None] < N)


def _bucket(x: int) -> int:
    return 64 if x <= 64 else 256 if x <= 256 else 1024 if x <= 1024 else 4096


def attention(q: torch.Tensor, k: torch.Tensor, v: torch.Tensor, causal: bool = False, scale: float | None = None):
    validate("attention", forward_only=True, q=q, k=k, v=v)
    check(q.dim() == 4 and k.shape == q.shape and v.shape == q.shape,
          f"attention expects equal (B,H,N,D) q/k/v, got {tuple(q.shape)} {tuple(k.shape)} {tuple(v.shape)}")
    B, H, N, D = q.shape
    check(D in SUPPORTED_D, f"attention head dim D={D} unsupported (supported: {SUPPORTED_D})")
    check(B * H <= 65535, f"attention B*H={B * H} exceeds the grid limit 65535")
    o = torch.empty_like(q)
    if o.numel() == 0:
        return o
    qk_scale = (1.0 / math.sqrt(D) if scale is None else float(scale)) * LOG2E
    grid = lambda meta: (triton.cdiv(N, meta["BLOCK_M"]), B * H)  # noqa: E731
    with torch.cuda.device(q.device):
        _attn_fwd[grid](q, k, v, o, N, _bucket(N), qk_scale, D=D, CAUSAL=bool(causal))
    return o
