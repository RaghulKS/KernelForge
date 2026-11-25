# Host<->device memory and streams

All numbers: NVIDIA L40S (Gen4 x16 PCIe, 2 copy engines), Amarel job **64917109** (`--quick` sweeps, published commit [`59d7dcc32a37`](https://github.com/RaghulKS/KernelForge/commit/59d7dcc32a373d43dfa53cf9ab64385cf674182d), recorded as `282b32c`), from
`benchmarks/results/{microbench,transfers}` and `benchmarks/traces/nsys`. Single runs on one node, so treat them as indicative, not tight
confidence intervals (per-rep CV is in each row).

## Pageable vs pinned
Pageable memory is staged by the driver through an internal pinned buffer (extra host copy, and the call blocks); pinned
(page-locked) memory is DMA'd directly and can be used with truly asynchronous `cudaMemcpyAsync` / `copy_(..., non_blocking=True)`.
Pinned allocation is expensive (`alloc_ms` = 20.9 ms for 64 MiB in the PyTorch run), so allocate once and reuse.

| 256 MiB copy (CUDA C++, `transfers`) | GB/s |
|---|---|
| pageable H2D / D2H | 9.8 / 10.1 |
| pinned H2D / D2H | 25.3 / 26.2 |
Pageable `async` is no faster than `sync` (the driver stages it synchronously). Small transfers are latency bound; see the size sweep in
`microbench/*-transfers.jsonl` and the `h2d` plot. The PyTorch sweep (`kernelforge benchmark --suite transfers`) shows the same ordering;
`non_blocking=True` on pinned memory returns in 0.015 ms (`call_median_ms`) versus 2.67 ms for the blocking copy of 64 MiB (both then complete in ~2.7 ms of wall time at ~25 GB/s).

## Pipeline: H2D -> compute -> D2H over chunks
`pipeline.cu` (CUDA C++) and `benchmarking/transfers.py` (PyTorch) run the same experiment: 8 chunks of 8 MiB, compute = k FMA
iterations per element (C++: k=4096; PyTorch: k=8 two-kernel iterations), output verified against a CPU reference in every mode.
Overlap = (sum of phase times - wall) / sum of phase times.

| mode | C++ wall ms | C++ overlap | C++ GB/s | PyTorch wall ms | PyTorch overlap | PyTorch GB/s |
|---|---|---|---|---|---|---|
| sync pageable | 16.24 | -0.002 | 4.1 | 15.27 | -0.001 | 4.4 |
| sync pinned | 7.37 | -0.005 | 9.1 | 6.32 | -0.001 | 10.6 |
| async single stream | 7.38 | -0.006 | 9.1 | 6.10 | -0.012 | 11.0 |
| multi-stream, ring depth 2 | 3.54 | 0.545 | 18.9 | 3.68 | 0.430 | 18.2 |
| multi-stream, ring depth 3 | - | - | - | 3.45 | 0.472 | 19.5 |
| CUDA graph (C++ only) | 3.48 | 0.553 | 19.3 | - | - | - |

Why: a single stream serializes H2D, kernel and D2H however asynchronous the host is, so "async single stream" only removes host
blocking. Overlap needs (1) pinned memory, (2) independent streams for copy-in, compute and copy-out, and (3) enough chunks. With 2 copy
engines H2D and D2H also run concurrently with each other. The ring of device buffers is protected by events: the H2D stream
waits (`cudaStreamWaitEvent` / `stream.wait_event`) on the event recorded after the D2H of the chunk that last used the buffer, compute
waits on the H2D event, D2H waits on the compute event. The CUDA graph captures the same dependency DAG once and replays it, trimming
launch overhead (per-launch: 4.75 us synchronous, 1.83 us back-to-back, 0.57 us graph, N=1000 empty kernels).
Bound: wall time cannot beat the busiest engine. In the PyTorch run the summed phase times were H2D 2.89 ms, kernel 0.68 ms, D2H 2.89 ms,
so ~2.9 ms is the floor; measured wall was 3.68 ms (ring depth 2) and 3.45 ms (depth 3), the remainder being pipeline fill/drain.

## Timeline evidence (Nsight Systems, `nsys stats --report cuda_gpu_trace`, interval intersection)
`kernelforge profile --suite transfers --tool nsight-systems` profiles each mode separately (includes warmup and reps, so absolute
times exceed one pass). Fraction of copy time that overlaps kernel time:
sync pageable 0.00, sync pinned 0.00, async single stream 0.00, multi-stream 0.59 (47.1 ms of 79.8 ms copy busy time overlaps kernels), CUDA
graph 0.59. The NVTX ranges `h2d`/`kernel`/`d2h` appear per chunk in the timeline (`.nsys-rep`, not committed).

## Practical rules
Pin and reuse host buffers; split work into chunks of a few MiB to tens of MiB; one stream per phase with events for hand-off; do not let
Python allocate device tensors inside the loop (caching-allocator cross-stream reuse needs `record_stream`); verify output
after changing the schedule.

## Overlap pattern (double buffering, 2 streams, 2 copy engines)

```mermaid
gantt
  dateFormat X
  axisFormat %s
  section stream 0
  H2D chunk0 :a0, 0, 2
  compute 0  :a1, 2, 4
  D2H chunk0 :a2, 4, 6
  H2D chunk2 :a3, 6, 8
  section stream 1
  H2D chunk1 :b0, 2, 4
  compute 1  :b1, 4, 6
  D2H chunk1 :b2, 6, 8
```
Chunk *i+1*'s upload runs on the H2D copy engine while chunk *i* computes; the D2H engine drains results concurrently.
Buffer reuse is guarded by events (`cudaStreamWaitEvent`) so a host/device buffer is never overwritten while in flight.
