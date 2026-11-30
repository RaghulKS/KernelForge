# Optimization log: Triton attention, fp32 head_dim=128

All numbers are measured on one NVIDIA L40S (sm_89, 99 KB max shared memory per block), triton 3.6.0, torch 2.11.0+cu128,
via Amarel jobs; the job id is given next to each result. Nsight Compute counters are blocked on this cluster, so the
evidence is the compiled kernel's own metadata (`n_regs`, `n_spills`, shared bytes), the SASS (`cuobjdump -sass`, `LDL`/`STL`
= local-memory loads/stores) and CUDA-event latency (`triton.testing.do_bench`, median). `n_spills` is what Triton reports for
the loaded kernel: the per-thread local-memory frame in 4-byte words (`CU_FUNC_ATTRIBUTE_LOCAL_SIZE_BYTES / 4`); it does not say
whether those words are register spills or stack arrays, only that the kernel executes `LDL`/`STL`.

## Problem

Full benchmark campaign (job 64917371, `benchmarks/results/attention/l40s-20261207T072211Z.jsonl`), Triton attention, fp32:

| shape (B,H,N,D) | D=64 | D=128 | D=128 / D=64 per FLOP |
|---|---|---|---|
| 2,8,4096, non-causal | 5.27 ms | 145.9 ms | 14x slower (2x the FLOPs) |
| 1,8,16384, non-causal | 40.3 ms | 1163.9 ms (~1 TFLOPS) | 14x slower |
| 1,8,16384, causal | 20.3 ms | 84.0 ms | |

For reference `cuda:tiled` (CUDA-core fp32) does the 1,8,16384,128 case in 69.9 ms. fp16/bf16 D=128 is fine (5.8 ms there, Tensor Cores).

## Evidence

`scripts/profiling/triton_attention_configs.py` compiles every candidate `(BLOCK_M, BLOCK_N, num_warps, num_stages)` through the raw
jit function (no autotuner), records regs / spills / smem / SASS local-memory ops / latency (B=2, H=8, N=2048, non-causal), then
asks the production path which config it settled on. Raw data: `benchmarks/traces/triton_attention_configs.json` (job 64919257; the first
sweep, job 64918676, gave identical status / n_regs / n_spills / LDL / STL / smem for all 223 configs of its three cases, timings median ratio 1.00, range 0.94-1.02).

**The autotune space was effectively one config at D=128.** The original 7 configs, fp32, D=128 vs D=64:

| config (BM x BN / warps / stages) | D=128: regs / spill words / LDL+STL / smem / ms / TFLOPS | D=64: regs / spill words / LDL+STL / smem / ms / TFLOPS |
|---|---|---|
| 128x64 / w4 / s3 | out of resources (229,888 B > 101,376 B) | out of resources (131,072 B) |
| 128x64 / w8 / s2 | out of resources (164,352 B) | 255 / 216 / 308+297 / 98,304 / 1.45 / 11.9 |
| 64x64 / w4 / s3 | out of resources (180,480 B) | 255 / 224 / 329+313 / 98,304 / 1.52 / 11.3 |
| 64x64 / w4 / s2 | out of resources (114,944 B) | 255 / 214 / 313+305 / 65,536 / 1.52 / 11.3 |
| 128x32 / w4 / s3 | out of resources (147,968 B) | 255 / 182 / 319+405 / 82,432 / 1.43 / 12.0 |
| 64x32 / w4 / s3 | out of resources (106,752 B) | 255 / 60 / 92+128 / 57,600 / 1.38 / 12.5 |
| 32x32 / w2 / s3 | **40 / 1294 / 4595+2700 / 86,144 / 37.7 / 0.9** | 255 / 66 / 97+131 / 45,184 / 1.34 / 12.9 |

At D=128 six of seven configs do not fit in shared memory (fp32 K/V tiles are twice as wide and `num_stages` multiplies them); the
autotuner skips them (`OutOfResources` -> inf) and is left with `32x32/w2/s3`, whose kernel has a 1294-word (~5 KB) local-memory frame
and 7295 static `LDL`/`STL`: 0.9 TFLOPS. The autotuner is not mis-ranking anything; the space has nothing else to pick (autotuner timings
for that key: six `inf`, one 37.9 ms; stored per case in the JSON).

**Not every config spills; the cost is not monotone in spill count.** Wide sweep, 108 configs per head dim (BM 16..128, BN 16..64,
warps 2/4/8, stages 1..3), `fp32`:

| head dim | launchable | smem-overflow | spill-free | 1-256 spill words (TFLOPS median / max) | >256 spill words (TFLOPS median / max) | best spill-free | best overall |
|---|---|---|---|---|---|---|---|
| 128 | 75 | 33 | 34 | 15 (9.5 / 12.8) | 26 (0.78 / 4.9) | 64x32/w8/s2: 14.0 TFLOPS, 122 regs | same |
| 64 | 105 | 3 | 57 | 30 (12.7 / 16.4) | 18 (1.7 / 8.7) | 32x64/w4/s2: 14.3 TFLOPS | 128x16/w4/s1: 16.4 (100 spill words) |
| 32 | 108 | 0 | 83 | 13 (20.4 / 23.4) | 12 (0.9 / 10.8) | 64x64/w4/s1: 20.4 TFLOPS | 128x16/w2/s3: 23.4 (4 spill words) |

The collapse (0.3-5 TFLOPS) always comes with a multi-thousand-word local frame and `n_regs` pinned at 40 (the compiler stopped
allocating registers for the operand arrays): Triton's FMA `tl.dot` (the lowering of an fp32 `input_precision="ieee"` dot, no `mma`)
materializes both operands per thread with extent K, and K is D for `Q K^T`. A config such as 64x64/w4 (D=128) or 128x64/w4 (D=32)
therefore falls off a cliff, whereas configs with a few dozen to ~200 spill words (a handful of `LDL`/`STL` per loop body) run at full
speed. The fp16 control (Tensor Core path, D=128, 7 configs, same sweep): none out of resources, 5 spill-free, the picked 128x64/w8/s2 has 225
regs, 0 spills and 174 TFLOPS; the two spilling configs (74 and 10 words) are not picked.

## Change

`src/kernelforge/ops/triton/attention.py`: one autotuned kernel, but the search space is chosen per call from `(dtype, D)` via
`prune_configs_by={"early_config_prune": ...}` (`attention_configs(dtype, d)`):

* fp16 / bf16: the original 7 configs, untouched (kernel body unchanged, so Tensor Core codegen is identical).
* fp32, D in {64, 128}: 8 small-`BLOCK_N` tiles `(64,32,8,2) (64,16,4,3) (64,16,4,2) (32,64,8,2) (32,32,4,3) (32,32,4,2) (16,32,2,2) (128,16,8,2)`.
* fp32, D=32: 6 spill-free wide tiles `(64,64,4,1) (64,64,4,2) (128,64,8,2) (128,64,8,3) (32,64,2,1) (64,16,2,1)`
  (a single list for all fp32 D regressed D=32 by 50%: 1.64 -> 2.48 ms, caught in job 64919116, hence the split).

Selection rule: every config in an fp32 list is spill-free (`n_spills == 0`, enforced by a test for both causal modes), fits in 99 KB smem,
and is a good spill-free config of the L40S sweep (D=128: 11.6-14.0 TFLOPS; the slowest, BM=16, is kept for short sequences / small grids, where it wins: N=128-256). No kernel-body change was needed.

## Correctness

* `tests/triton_kernels/test_triton_attention.py` gains `test_attention_every_config_matches_reference` (every config of the dtype's space,
  fp32 and fp16, D in {32,64,128}, causal and not, N=257 = multiple of no tile size, B=1, H=2, against the float64 CPU reference through
  `assert_close`, no tolerance touched; for fp32 also `kern.n_spills == 0`) and `test_attention_autotune_space_follows_dtype`
  (the autotuner's pick lies in the dtype's space). The BM < BN and BN=16 tiles are new to the causal tile loop; they pass.
* Attention file alone: 130 passed (job 64919240). Full `python -m pytest -q tests/triton_kernels`: **597 passed, 1 skipped** in 3m35s (job 64919576; the skip is the 2-GPU `test_runs_on_non_current_device`, one GPU on the node). Previous full run (job 64916923): 581 passed, 1 skipped.

## Before / after

Same job (64919257), same GPU, same process: `before` is the pre-change `attention.py` (published commit [`765907741497`](https://github.com/RaghulKS/KernelForge/commit/765907741497b3d991b7c2318925376da5c7bcfa), recorded as `9f8aa77`, loaded as a sibling module), `after` the
change; both through the production autotuned op, CUDA-event median (`do_bench`), first call (autotuning) excluded. "pick" = the config the
autotuner settled on.

fp32:

| dtype | B,H,N,D | causal | before ms (pick) | after ms (pick) | speedup | after TFLOPS |
|---|---|---|---|---|---|---|
| fp32 | 2,8,128,128 | no | 0.375 (32x32/w2/s3) | 0.028 (16x32/w2/s2) | 13.29x | 4.8 |
| fp32 | 2,8,256,128 | no | 0.776 (32x32/w2/s3) | 0.058 (16x32/w2/s2) | 13.44x | 9.3 |
| fp32 | 2,8,1024,128 | no | 10.131 (32x32/w2/s3) | 0.631 (64x32/w8/s2) | 16.06x | 13.6 |
| fp32 | 2,8,2048,128 | no | 37.895 (32x32/w2/s3) | 2.485 (64x32/w8/s2) | 15.25x | 13.8 |
| fp32 | 2,8,4096,128 | no | 145.810 (32x32/w2/s3) | 9.734 (64x32/w8/s2) | 14.98x | 14.1 |
| fp32 | 2,8,4096,128 | yes | 11.436 (32x32/w2/s3) | 4.765 (32x32/w4/s3) | 2.40x | 14.4 |
| fp32 | 1,8,8192,128 | no | 291.170 (32x32/w2/s3) | 19.276 (64x32/w8/s2) | 15.11x | 14.3 |
| fp32 | 1,8,16384,128 | no | 1142.991 (32x32/w2/s3) | 71.969 (64x32/w8/s2) | 15.88x | 15.3 |
| fp32 | 1,8,16384,128 | yes | 84.118 (32x32/w2/s3) | 35.947 (32x32/w4/s3) | 2.34x | 15.3 |
| fp32 | 2,8,2048,64 | no | 1.340 (32x32/w2/s3) | 1.226 (32x32/w4/s3) | 1.09x | 14.0 |
| fp32 | 2,8,4096,64 | no | 5.268 (32x32/w2/s3) | 4.862 (32x32/w4/s3) | 1.08x | 14.1 |
| fp32 | 2,8,4096,64 | yes | 2.588 (128x64/w8/s2) | 2.502 (16x32/w2/s2) | 1.03x | 13.7 |
| fp32 | 1,8,16384,64 | no | 39.329 (32x32/w2/s3) | 36.374 (32x32/w4/s3) | 1.08x | 15.1 |
| fp32 | 1,8,16384,64 | yes | 17.031 (128x64/w8/s2) | 18.765 (16x32/w2/s2) | 0.91x | 14.6 |
| fp32 | 2,8,2048,32 | no | 0.422 (128x32/w4/s3) | 0.425 (64x64/w4/s1) | 0.99x | 20.2 |
| fp32 | 2,8,4096,32 | no | 1.631 (128x32/w4/s3) | 1.646 (64x64/w4/s1) | 0.99x | 20.9 |
| fp32 | 2,8,4096,32 | yes | 0.935 (64x64/w4/s3) | 0.933 (64x64/w4/s2) | 1.00x | 18.4 |

fp16 / bf16 (space and kernel unchanged; any difference is autotuner tie-breaking between near-equal configs):

| dtype | B,H,N,D | causal | before ms (pick) | after ms (pick) | speedup | after TFLOPS |
|---|---|---|---|---|---|---|
| fp16 | 2,8,2048,128 | no | 0.200 (128x64/w8/s2) | 0.199 (128x64/w8/s2) | 1.00x | 172.6 |
| fp16 | 2,8,4096,64 | no | 0.378 (128x64/w4/s3) | 0.379 (128x64/w4/s3) | 1.00x | 181.2 |
| fp16 | 2,8,4096,64 | yes | 0.248 (128x64/w4/s3) | 0.249 (64x64/w4/s2) | 1.00x | 138.1 |
| fp16 | 2,8,4096,128 | no | 0.726 (128x64/w8/s2) | 0.729 (128x64/w8/s2) | 1.00x | 188.5 |
| fp16 | 2,8,4096,128 | yes | 0.426 (128x64/w8/s2) | 0.427 (128x64/w8/s2) | 1.00x | 161.1 |
| fp16 | 1,8,8192,64 | no | 0.721 (128x64/w4/s3) | 0.717 (128x64/w4/s3) | 1.00x | 191.6 |
| fp16 | 1,8,8192,64 | yes | 0.450 (128x64/w4/s3) | 0.476 (64x64/w4/s2) | 0.95x | 144.5 |
| fp16 | 1,8,8192,128 | no | 1.378 (128x64/w8/s2) | 1.380 (128x64/w8/s2) | 1.00x | 199.2 |
| fp16 | 1,8,8192,128 | yes | 0.795 (128x64/w8/s2) | 0.801 (128x64/w8/s2) | 0.99x | 171.6 |
| bf16 | 2,8,4096,64 | no | 0.368 (128x64/w4/s3) | 0.367 (128x64/w4/s3) | 1.00x | 187.5 |
| bf16 | 2,8,4096,64 | yes | 0.243 (64x64/w4/s2) | 0.244 (64x64/w4/s2) | 1.00x | 140.9 |
| bf16 | 2,8,4096,128 | no | 0.712 (128x64/w8/s2) | 0.711 (128x64/w8/s2) | 1.00x | 193.2 |
| bf16 | 2,8,4096,128 | yes | 0.415 (128x64/w8/s2) | 0.414 (128x64/w8/s2) | 1.00x | 166.1 |
| bf16 | 1,8,8192,64 | no | 0.694 (128x64/w4/s3) | 0.690 (128x64/w4/s3) | 1.01x | 199.2 |
| bf16 | 1,8,8192,64 | yes | 0.451 (64x64/w4/s2) | 0.462 (64x64/w4/s2) | 0.98x | 148.9 |
| bf16 | 1,8,8192,128 | no | 1.356 (128x64/w8/s2) | 1.357 (128x64/w8/s2) | 1.00x | 202.5 |
| bf16 | 1,8,8192,128 | yes | 0.771 (128x64/w8/s2) | 0.777 (128x64/w8/s2) | 0.99x | 176.8 |

Reading it:
* fp32 D=128 is 13-16x faster for non-causal and 2.3-2.4x for causal (the causal kernel skips half the tiles, so the one surviving old
  config was less bad there). 1,8,16384,128: 1143 -> 72.0 ms (15.3 TFLOPS), now at parity with `cuda:tiled` (69.9 ms in job 64917371).
* D=128 now runs at the same FLOP rate as D=64: 14.1 vs 14.1 TFLOPS at 2,8,4096 and 15.3 vs 15.1 at 1,8,16384 (non-causal), 14.4 vs 13.7 and
  15.3 vs 14.6 causal. Before: 0.9-1.0 vs 12.8-14.
* fp32 D=64 improves 8-9% non-causal.
* fp16/bf16: ratios 0.95-1.01x, no systematic change (same configs and kernel body; the differences are run-to-run noise or a different
  near-tie pick from an independent tuning run, e.g. fp16 1,8,8192,64 causal 128x64/w4/s3 vs 64x64/w4/s2).
* fp32 D=32 unchanged (0.99-1.00x), fp32 D=64 causal 1,8,16384: **0.91x** (17.0 -> 18.8 ms). The tuning key buckets every N > 1024 together and the pick is made at the first shape seen
  (here B=2, N=4096), so this is a tune-at-one-shape/run-at-another effect of the old and new spaces (old picked 128x64/w8/s2, new 16x32/w2/s2), not a new defect.

## Trade-offs and limitations

* fp32 spill-free policy gives up the occasional fastest-but-spilling config (D=64: 128x16/w4/s1 16.4 vs 14.3 TFLOPS in the sweep; D=32: 23.4 vs 20.4 TFLOPS).
  Reintroducing them would need a looser test (a few dozen spill words are harmless; thousands are not).
* The spaces are tuned on L40S (99 KB smem, 255 regs/thread, sm_89). On another GPU an fp32 config may not fit or may spill; the autotuner
  skips `OutOfResources` configs, but nothing prunes spilling ones at run time (the test only guards the L40S). A100 was not run.
* fp32 attention is still FFMA-bound at ~14-15 TFLOPS (L40S fp32 peak ~91 TFLOPS); true-fp32 `tl.dot(..., "ieee")` has no Tensor Core path. The same dot with `tf32` does lower to `mma...tf32` (IR dump, job 64916916), but that is not true fp32 and is not
  offered silently.
* First call per (N-bucket, D, causal, dtype) now benchmarks 8 (fp32) instead of 7 configs; fp32 compiles are the slow part (seconds each, cached on disk afterwards).
* Not changed (checked, no pathology): Triton matmul fp32 (38.8 TFLOPS vs cuBLAS 41.2 in the campaign) and Triton softmax/norm at small hidden
  sizes (campaign file `benchmarks/results/normalization/l40s-20261207T072212Z.jsonl`: 8192x768 bf16 softmax is Triton 41.9 us vs
  torch-native 55.4 us and `cuda` 55.3 us, i.e. already ahead; no GPU time spent on it here).

## Reproduce

```
scripts/amarel/remote.sh gpu "python scripts/profiling/triton_attention_configs.py \
    --no-sweep --baseline <old attention.py> --compare fp32:1:8:16384:128,fp16:2:8:4096:128:c"       # before/after
scripts/amarel/remote.sh gpu "python scripts/profiling/triton_attention_configs.py --merge --cases fp32:128,fp32:64,fp32:32,fp16:128"  # sweep
```
