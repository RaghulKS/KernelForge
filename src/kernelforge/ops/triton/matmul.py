"""Triton matmul: C = A @ B for (M,K)@(K,N) or batched (B,M,K)@(B,K,N).

Program mapping: grid = (cdiv(M,BLOCK_M) * cdiv(N,BLOCK_N), batch). Program ids along axis 0 are remapped
in "super-groups" of GROUP_M row-tiles so that consecutive programs reuse the same B panel from L2.
Every tile is loaded/stored with masks, so any M, N, K works. Accumulation is fp32; output dtype == input dtype.

fp32 inputs use ``tl.dot(..., input_precision="ieee")``: a true fp32 FMA product, NOT TF32 (PyTorch's and
Triton's default for fp32 matmul on Ampere+). It is therefore much slower than the fp16/bf16 Tensor Core path
but matches the fp32 reference to ~1e-4. fp16/bf16 inputs use Tensor Core MMA (``input_precision`` is ignored).

Two launch paths share one device-side tile function:
  * default: ``_matmul_autotuned`` (``@triton.autotune`` over <= 8 configs, keyed on bucketed M, N, K + dtype);
  * ``config=dict(...)``: ``_matmul_fixed``, a plain jit kernel, so benchmarks can sweep configurations.
"""

import torch
import triton.language as tl
from triton.runtime.errors import OutOfResources

import triton

from ..._validate import UnsupportedError, check
from ._common import validate

_KEYS = ("BLOCK_M", "BLOCK_N", "BLOCK_K", "GROUP_M", "num_warps", "num_stages")
# (BLOCK_M, BLOCK_N, BLOCK_K, GROUP_M, num_warps, num_stages). Sized for L40S (sm_89, ~99 KB smem/block);
# configs that do not fit for a dtype (e.g. fp32) are skipped by the autotuner (OutOfResources -> inf time).
_CONFIGS = (
    (128, 256, 32, 8, 8, 3),
    (128, 128, 32, 8, 4, 3),
    (128, 128, 64, 8, 8, 2),
    (128, 64, 32, 8, 4, 4),
    (64, 128, 32, 8, 4, 4),
    (64, 64, 32, 8, 4, 4),
    (128, 128, 16, 8, 4, 4),
    (32, 64, 32, 8, 2, 4),
)
MAX_BATCH = 65535  # grid axis-1 limit
MAX_ELEMS = 2**31 - 1  # per-matrix element offsets are int32 inside the kernel (batch offset is int64)


def matmul_configs() -> list[dict]:
    """The explicit configuration sweep list (also the autotuner's search space)."""
    return [dict(zip(_KEYS, c, strict=True)) for c in _CONFIGS]


@triton.jit
def _matmul_tile(a_ptr, b_ptr, c_ptr, M, N, K, stride_ab, stride_am, stride_ak, stride_bb, stride_bk, stride_bn,
                 stride_cb, stride_cm, stride_cn, BLOCK_M: tl.constexpr, BLOCK_N: tl.constexpr,
                 BLOCK_K: tl.constexpr, GROUP_M: tl.constexpr):
    pid = tl.program_id(0)
    pid_b = tl.program_id(1).to(tl.int64)
    # grouped ordering: walk GROUP_M row-tiles down each column-tile before moving right (L2 reuse of B)
    num_pid_m = tl.cdiv(M, BLOCK_M)
    num_pid_n = tl.cdiv(N, BLOCK_N)
    num_pid_in_group = GROUP_M * num_pid_n
    group_id = pid // num_pid_in_group
    first_pid_m = group_id * GROUP_M
    group_size_m = min(num_pid_m - first_pid_m, GROUP_M)
    pid_m = first_pid_m + (pid % group_size_m)
    pid_n = (pid % num_pid_in_group) // group_size_m

    offs_m = pid_m * BLOCK_M + tl.arange(0, BLOCK_M)
    offs_n = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)
    offs_k = tl.arange(0, BLOCK_K)
    a_ptrs = a_ptr + pid_b * stride_ab + offs_m[:, None] * stride_am + offs_k[None, :] * stride_ak
    b_ptrs = b_ptr + pid_b * stride_bb + offs_k[:, None] * stride_bk + offs_n[None, :] * stride_bn

    acc = tl.zeros((BLOCK_M, BLOCK_N), dtype=tl.float32)
    for k in range(0, tl.cdiv(K, BLOCK_K)):
        k_left = K - k * BLOCK_K
        a = tl.load(a_ptrs, mask=(offs_m[:, None] < M) & (offs_k[None, :] < k_left), other=0.0)
        b = tl.load(b_ptrs, mask=(offs_k[:, None] < k_left) & (offs_n[None, :] < N), other=0.0)
        acc = tl.dot(a, b, acc, input_precision="ieee")  # "ieee" only affects fp32 operands
        a_ptrs += BLOCK_K * stride_ak
        b_ptrs += BLOCK_K * stride_bk

    c_ptrs = c_ptr + pid_b * stride_cb + offs_m[:, None] * stride_cm + offs_n[None, :] * stride_cn
    tl.store(c_ptrs, acc.to(c_ptr.dtype.element_ty), mask=(offs_m[:, None] < M) & (offs_n[None, :] < N))


@triton.autotune(
    configs=[triton.Config({"BLOCK_M": bm, "BLOCK_N": bn, "BLOCK_K": bk, "GROUP_M": g}, num_warps=w, num_stages=s)
             for bm, bn, bk, g, w, s in _CONFIGS],
    key=["M_B", "N_B", "K_B"],  # bucketed problem size; operand dtypes are added to the key by the autotuner
)
@triton.jit
def _matmul_autotuned(a_ptr, b_ptr, c_ptr, M, N, K, M_B, N_B, K_B, stride_ab, stride_am, stride_ak, stride_bb,
                      stride_bk, stride_bn, stride_cb, stride_cm, stride_cn, BLOCK_M: tl.constexpr,
                      BLOCK_N: tl.constexpr, BLOCK_K: tl.constexpr, GROUP_M: tl.constexpr):
    _matmul_tile(a_ptr, b_ptr, c_ptr, M, N, K, stride_ab, stride_am, stride_ak, stride_bb, stride_bk, stride_bn,
                 stride_cb, stride_cm, stride_cn, BLOCK_M, BLOCK_N, BLOCK_K, GROUP_M)


@triton.jit
def _matmul_fixed(a_ptr, b_ptr, c_ptr, M, N, K, stride_ab, stride_am, stride_ak, stride_bb, stride_bk, stride_bn,
                  stride_cb, stride_cm, stride_cn, BLOCK_M: tl.constexpr, BLOCK_N: tl.constexpr,
                  BLOCK_K: tl.constexpr, GROUP_M: tl.constexpr):
    _matmul_tile(a_ptr, b_ptr, c_ptr, M, N, K, stride_ab, stride_am, stride_ak, stride_bb, stride_bk, stride_bn,
                 stride_cb, stride_cm, stride_cn, BLOCK_M, BLOCK_N, BLOCK_K, GROUP_M)


def _bucket(x: int) -> int:
    return 64 if x <= 64 else 256 if x <= 256 else 1024 if x <= 1024 else 4096


def _check_config(cfg) -> dict:
    check(isinstance(cfg, dict), "matmul config must be a dict")
    check(set(cfg) == set(_KEYS), f"matmul config keys must be exactly {_KEYS}, got {sorted(cfg)}")
    for k in _KEYS:
        check(isinstance(cfg[k], int) and not isinstance(cfg[k], bool) and cfg[k] >= 1,
              f"config {k} must be a positive int")
    for k in ("BLOCK_M", "BLOCK_N", "BLOCK_K"):
        check(cfg[k] >= 16 and cfg[k] & (cfg[k] - 1) == 0, f"config {k}={cfg[k]} must be a power of two >= 16 (tl.dot)")
    check(cfg["num_warps"] in (1, 2, 4, 8, 16), f"config num_warps={cfg['num_warps']} must be in (1, 2, 4, 8, 16)")
    return dict(cfg)


def _launch(a: torch.Tensor, b: torch.Tensor, config) -> torch.Tensor:
    """Launch on a (possibly strided / transposed-view) pair; used by the forward and by the backward."""
    batched = a.dim() == 3
    bsz = a.shape[0] if batched else 1
    M, K = a.shape[-2:]
    N = b.shape[-1]
    c = torch.empty((bsz, M, N) if batched else (M, N), device=a.device, dtype=a.dtype)
    if c.numel() == 0 or K == 0:
        return c.zero_()
    check(bsz <= MAX_BATCH, f"matmul batch {bsz} exceeds the grid limit {MAX_BATCH}")
    check(max(M * K, K * N, M * N) <= MAX_ELEMS, "matmul: per-matrix size exceeds 2^31 elements (int32 offsets)")
    sab, sbb = (a.stride(0), b.stride(0)) if batched else (0, 0)
    strides = (sab, a.stride(-2), a.stride(-1), sbb, b.stride(-2), b.stride(-1), M * N if batched else 0, N, 1)
    with torch.cuda.device(a.device):
        if config is None:
            grid = lambda meta: (triton.cdiv(M, meta["BLOCK_M"]) * triton.cdiv(N, meta["BLOCK_N"]), bsz)  # noqa: E731
            _matmul_autotuned[grid](a, b, c, M, N, K, _bucket(M), _bucket(N), _bucket(K), *strides)
        else:
            grid = (triton.cdiv(M, config["BLOCK_M"]) * triton.cdiv(N, config["BLOCK_N"]), bsz)
            try:
                _matmul_fixed[grid](a, b, c, M, N, K, *strides, BLOCK_M=config["BLOCK_M"], BLOCK_N=config["BLOCK_N"],
                                    BLOCK_K=config["BLOCK_K"], GROUP_M=config["GROUP_M"],
                                    num_warps=config["num_warps"], num_stages=config["num_stages"])
            except OutOfResources as e:
                raise UnsupportedError(f"matmul config {config} needs more shared memory/registers than "
                                       f"this device provides for dtype {a.dtype}: {e}") from e
    return c


class _Matmul(torch.autograd.Function):
    @staticmethod
    def forward(ctx, a, b, config):
        ctx.save_for_backward(a, b)
        ctx.config = config
        return _launch(a, b, config)

    @staticmethod
    def backward(ctx, dc):
        a, b = ctx.saved_tensors
        dc = dc.contiguous()
        # dA = dC @ B^T, dB = A^T @ dC: the same kernel on zero-copy transposed views (it is stride-generic)
        da = _launch(dc, b.transpose(-1, -2), ctx.config) if ctx.needs_input_grad[0] else None
        db = _launch(a.transpose(-1, -2), dc, ctx.config) if ctx.needs_input_grad[1] else None
        return da, db, None


def matmul(a: torch.Tensor, b: torch.Tensor, config: dict | None = None) -> torch.Tensor:
    """A @ B on GPU. ``config`` (keys of :func:`matmul_configs`) bypasses autotuning."""
    validate("matmul", a=a, b=b)
    check(a.dim() in (2, 3) and b.dim() == a.dim(), f"matmul expects 2D or 3D inputs, got {a.dim()}D/{b.dim()}D")
    check(a.shape[-1] == b.shape[-2], f"matmul inner dims differ: {tuple(a.shape)} @ {tuple(b.shape)}")
    check(a.dim() == 2 or a.shape[0] == b.shape[0], f"matmul batch dims differ: {a.shape[0]} vs {b.shape[0]}")
    cfg = None if config is None else _check_config(config)
    if torch.is_grad_enabled() and (a.requires_grad or b.requires_grad):
        return _Matmul.apply(a, b, cfg)
    return _launch(a, b, cfg)
