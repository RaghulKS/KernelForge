# Profiling workflows

**Profiling runs are not latency benchmarks.** nsys, ncu and the PyTorch profiler add overhead; ncu serializes and replays kernels.
Use them to explain *why* a benchmark number is what it is, never to quote latency. Code: `src/kernelforge/profiling/`,
`scripts/profiling/`. Outputs: `benchmarks/traces/{nsys,ncu,torch}` (small CSV/JSON/TXT committed; `.nsys-rep`, `.ncu-rep`, `.sqlite`,
gzipped chrome traces and `traces/raw/` are gitignored).

## Nsight Systems
```
kernelforge profile --suite transfers --tool nsight-systems            # C++ pipeline binary, one profile per mode
kernelforge profile --suite transfers --tool nsight-systems --target torch
kernelforge profile --operator matmul --backend cuda --variant naive --tool nsight-systems
```
Runs `nsys profile --trace=cuda,nvtx,osrt --cuda-memory-usage=true`, then
`nsys stats --report cuda_gpu_kern_sum,cuda_gpu_mem_time_sum,cuda_api_sum --format csv` and `cuda_gpu_trace`.
`nsys.py:overlap_stats` turns the GPU-trace CSV into **timeline evidence**: union of kernel intervals vs union of copy intervals, their
intersection (`overlap_ms`), and the fraction of copy / kernel time that overlaps (`<name>_overlap.json`). NVTX ranges
(`h2d`, `kernel`, `d2h`, `pipeline:<mode>`) appear in the timeline. PyTorch workload target: `scripts/profiling/workload.py`
(transformer-block-like, NVTX ranges per op).

## Nsight Compute
```
kernelforge profile --operator matmul --backend cuda --variant naive --tool nsight-compute --shape 1024 \
    --kernel-regex matmul --launch-skip 1 --launch-count 1
```
`ncu.discover()` runs `ncu --list-sections` / `--query-metrics` at runtime and the command requests the standard sections
(SpeedOfLight, Occupancy, LaunchStats, MemoryWorkloadAnalysis, ComputeWorkloadAnalysis, SchedulerStats, WarpStateStats, InstructionStats)
plus explicit metrics (DRAM bytes, shared-memory bank conflicts, tensor-pipe utilization) that exist on the installed ncu.
`ncu --import X.ncu-rep --csv --page raw` is parsed into `<name>.json`: achieved/theoretical occupancy, registers/thread,
static/dynamic shared memory, DRAM and SM throughput %, L1/L2 hit rate, bank conflicts, tensor-pipe %, `dram_bytes_*`
(absent metrics are `null`). The DRAM bytes feed the roofline's **hardware-counter** AI (`docs/roofline-analysis.md`).
**Limitation:** if the node restricts GPU performance counters, ncu fails with `ERR_NVGPUCTRPERM`; the wrapper records
`status: permission_denied` in the JSON instead of crashing.

## PyTorch profiler
`python scripts/profiling/torch_profile.py [--backends reference,torch,cuda,triton]` profiles a transformer block
(rms_norm -> QKV -> attention -> out-proj -> add_rms_norm -> MLP) with CPU+CUDA activities, `record_shapes`, `profile_memory`,
`with_stack`, `record_function` regions (`kf:*`). Per backend: gzipped chrome trace (`chrome://tracing`/Perfetto), `key_averages`
table by CUDA time, and `torch-profile.json` with per-region CUDA time. A backend that cannot run an op is recorded as a failure with
the message; nothing is substituted. `kernelforge profile --operator X --tool torch` does the same for a single op.

## compute-sanitizer
`scripts/slurm/sanitizer.sbatch` runs memcheck/racecheck/synccheck on the pipeline binary and a CUDA op (`--error-exitcode 99`).
