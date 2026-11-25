"""Hardware discovery: GPU properties, tool versions, live clocks/power/temperature, and datasheet peaks.

Everything here is guarded: on a CPU-only machine (or without nvidia-smi) functions return ``None`` / empty
dicts instead of raising. Datasheet peaks are *theoretical* vendor numbers, never measurements.
"""

from __future__ import annotations

import ctypes
import functools
import glob
import json
import os
import platform
import re
import shutil
import subprocess
from dataclasses import asdict, dataclass
from pathlib import Path


@dataclass(frozen=True)
class PeakSpec:
    """Datasheet peaks. Tensor TFLOPS are DENSE (no structured sparsity), FP16/BF16 inputs, FP32 accumulate."""

    name: str
    dram_gbs: float
    fp32_tflops: float  # CUDA-core (non-tensor) FP32
    fp16_tensor_tflops: float
    bf16_tensor_tflops: float | None
    tf32_tensor_tflops: float | None
    source: str

    def to_dict(self) -> dict:
        return asdict(self)


_NV = "https://www.nvidia.com"
_A100 = f"{_NV}/en-us/data-center/a100/"
# Ordered: first regex that matches the normalized GPU name (upper-case, alphanumerics only) wins.
# Rows marked [fetched] were checked against NVIDIA product pages on 2026-12-07; rows marked [recalled]
# are from NVIDIA datasheets but were not re-fetched -- recheck before quoting them in a report.
_PEAKS: list[tuple[str, PeakSpec]] = [
    # [fetched] L40S: 864 GB/s, FP32 91.6, TF32 183|366*, BF16/FP16 tensor 362.05|733* (*with sparsity).
    # The dense figure is the unstarred one; 733 is the sparsity figure (= 2 x 366.5, NOT dense).
    (r"L40S", PeakSpec("L40S", 864, 91.6, 362.05, 362.05, 183, f"{_NV}/en-us/data-center/l40s/")),
    # [recalled] L40 datasheet: FP32 90.5, FP16/BF16 tensor 181.05|362.1*, TF32 90.5|181*, 864 GB/s.
    (r"L40(?!S)", PeakSpec("L40", 864, 90.5, 181.05, 181.05, 90.5, f"{_NV}/en-us/data-center/l40/")),
    # [fetched for 80GB; 40GB recalled] A100: FP32 19.5, BF16/FP16 tensor 312|624*, TF32 156|312*.
    # https://www.nvidia.com/en-us/data-center/a100/  (80GB PCIe 1,935 GB/s; 80GB SXM 2,039 GB/s; 40GB 1,555 GB/s)
    (r"A100(?=.*SXM)(?=.*80GB)", PeakSpec("A100-SXM-80GB", 2039, 19.5, 312, 312, 156, _A100)),
    (r"A100(?=.*PCIE)(?=.*80GB)", PeakSpec("A100-PCIe-80GB", 1935, 19.5, 312, 312, 156, _A100)),
    (r"A100(?=.*SXM)(?=.*40GB)", PeakSpec("A100-SXM-40GB", 1555, 19.5, 312, 312, 156, _A100)),
    (r"A100(?=.*PCIE)(?=.*40GB)", PeakSpec("A100-PCIe-40GB", 1555, 19.5, 312, 312, 156, _A100)),
    # [fetched] V100 (no BF16, no TF32). Tensor figure is FP16 in / FP32 accumulate mixed precision.
    # https://images.nvidia.com/content/technologies/volta/pdf/tesla-volta-v100-datasheet-letter-fnl-web.pdf
    (r"V100S(?!XM)", PeakSpec("V100S-PCIe", 1134, 16.4, 130, None, None, f"{_NV}/en-us/data-center/v100/")),
    (r"V100(?=.*SXM)", PeakSpec("V100-SXM2", 900, 15.7, 125, None, None, f"{_NV}/en-us/data-center/v100/")),
    (r"V100", PeakSpec("V100-PCIe", 900, 14.0, 112, None, None, f"{_NV}/en-us/data-center/v100/")),
    # [fetched: FP32 38.7, 768 GB/s, tensor 309.7 *with sparsity*] dense = 309.7 / 2 = 154.8.
    # https://www.nvidia.com/content/dam/en-zz/Solutions/design-visualization/quadro-product-literature/proviz-print-nvidia-rtx-a6000-datasheet-us-nvidia-1454980-r9-web.pdf
    (r"A6000", PeakSpec("RTX-A6000", 768, 38.7, 154.8, 154.8, 77.4, f"{_NV}/en-us/design-visualization/rtx-a6000/")),
    # [recalled] A40: 696 GB/s, FP32 37.4, tensor 149.7|299.4*, TF32 74.8|149.6*.
    (r"A40(?![0-9])", PeakSpec("A40", 696, 37.4, 149.7, 149.7, 74.8, f"{_NV}/en-us/data-center/a40/")),
    # [recalled] A30: 933 GB/s, FP32 10.3, tensor 165|330*, TF32 82|165*.
    (r"A30(?![0-9])", PeakSpec("A30", 933, 10.3, 165, 165, 82, f"{_NV}/en-us/data-center/products/a30-gpu/")),
    # [recalled] A10: 600 GB/s, FP32 31.2, tensor 125|250*, TF32 62.5|125*.
    (r"A10(?![0-9])", PeakSpec("A10", 600, 31.2, 125, 125, 62.5, f"{_NV}/en-us/data-center/products/a10-gpu/")),
    # [recalled] T4: 320 GB/s, FP32 8.1, FP16 tensor 65 (no BF16/TF32).
    (r"TESLAT4|^T4$", PeakSpec("T4", 320, 8.1, 65, None, None, f"{_NV}/en-us/data-center/tesla-t4/")),
    # [recalled] H100: SXM 3.35 TB/s FP32 67, FP16/BF16 tensor 1979* -> dense 989.4 (TF32 494.7);
    # PCIe 2 TB/s, FP32 51, tensor 1513* -> dense 756 (TF32 378). https://www.nvidia.com/en-us/data-center/h100/
    (r"H100(?=.*PCIE)", PeakSpec("H100-PCIe", 2000, 51, 756, 756, 378, f"{_NV}/en-us/data-center/h100/")),
    (r"H100", PeakSpec("H100-SXM", 3350, 67, 989.4, 989.4, 494.7, f"{_NV}/en-us/data-center/h100/")),
]


def _norm(name: str) -> str:
    return re.sub(r"[^A-Z0-9]", "", name.upper().replace("NVIDIA", "").replace("GEFORCE", ""))


def lookup_peaks(gpu_name: str | None) -> PeakSpec | None:
    """Datasheet peak spec for a GPU name as reported by torch/nvidia-smi; ``None`` if unknown."""
    if not gpu_name:
        return None
    n = _norm(gpu_name)
    for pat, spec in _PEAKS:
        if re.search(pat, n):
            return spec
    return None


def gpu_slug(name: str | None) -> str:
    """'NVIDIA L40S' -> 'l40s'; used in result file names. CPU-only -> 'cpu'."""
    if not name:
        return "cpu"
    s = re.sub(r"(?i)^(nvidia|geforce|tesla)\s+", "", name.strip())
    return re.sub(r"[^a-z0-9]+", "-", s.lower()).strip("-") or "gpu"


# ------------------------------------------------------------------ subprocess helpers
def run(cmd: list[str], timeout: float = 30.0) -> tuple[int, str, str]:
    """Run a command; (returncode, stdout, stderr). Never raises (returncode 127 if missing, 124 timeout)."""
    try:
        p = subprocess.run(cmd, capture_output=True, text=True, timeout=timeout, check=False)
        return p.returncode, p.stdout, p.stderr
    except FileNotFoundError:
        return 127, "", f"{cmd[0]}: not found"
    except subprocess.TimeoutExpired:
        return 124, "", f"{cmd[0]}: timed out after {timeout}s"
    except OSError as e:
        return 126, "", str(e)


def which_version(tool: str, flag: str = "--version") -> dict:
    path = shutil.which(tool)
    if not path:
        return {"path": None, "version": None}
    rc, out, err = run([tool, flag], timeout=20)
    text = (out or err).strip()
    ver = next((ln.strip() for ln in reversed(text.splitlines()) if ln.strip()), None) if rc == 0 else None
    if tool == "nvcc" and out:  # last line looks like 'Build cuda_12.8.r12.8/...'; want 'release 12.8, V12.8.93'
        m = re.search(r"release ([\d.]+), (V[\d.]+)", out)
        ver = f"release {m.group(1)}, {m.group(2)}" if m else ver
    return {"path": path, "version": ver}


def tools() -> dict[str, dict]:
    return {t: which_version(t) for t in ("nvcc", "nsys", "ncu", "compute-sanitizer", "cmake", "nvidia-smi")}


# ------------------------------------------------------------------ nvidia-smi
_STATIC = ["uuid", "driver_version", "pcie.link.gen.max", "pcie.link.width.max", "clocks.max.sm", "clocks.max.mem",
           "power.limit", "memory.total"]
_DYNAMIC = ["clocks.sm", "clocks.mem", "power.draw", "temperature.gpu", "utilization.gpu", "pcie.link.gen.current",
            "pcie.link.width.current", "clocks_throttle_reasons.active"]


def _num(s: str):
    s = s.strip()
    if s in ("", "[N/A]", "N/A", "[Not Supported]"):
        return None
    try:
        return float(s) if "." in s else int(s)
    except ValueError:
        return s


@functools.cache
def _smi_valid_fields() -> tuple[str, ...]:
    """Fields this driver accepts (field names differ across driver versions)."""
    fields = ["index"] + _STATIC + _DYNAMIC
    if run(["nvidia-smi", f"--query-gpu={','.join(fields)}", "--format=csv,noheader,nounits"], 10)[0] == 0:
        return tuple(fields)
    ok = []
    for f in fields:
        if run(["nvidia-smi", f"--query-gpu={f}", "--format=csv,noheader,nounits"], 10)[0] == 0:
            ok.append(f)
    return tuple(ok)


def smi_query() -> list[dict]:
    """One dict per visible GPU (nvidia-smi view; may list GPUs the job cannot use)."""
    if not shutil.which("nvidia-smi"):
        return []
    fields = _smi_valid_fields()
    if not fields:
        return []
    rc, out, _ = run(["nvidia-smi", f"--query-gpu={','.join(fields)}", "--format=csv,noheader,nounits"], 15)
    if rc != 0:
        return []
    rows = []
    for ln in out.strip().splitlines():
        vals = [v for v in ln.split(", ")]
        if len(vals) == len(fields):
            rows.append({f: _num(v) for f, v in zip(fields, vals, strict=True)})
    return rows


def _my_smi_row(rows: list[dict], index: int = 0) -> dict | None:
    """Pick the nvidia-smi row for the torch device `index` (match by UUID; nvidia-smi may list all node GPUs)."""
    if not rows:
        return None
    try:
        import torch

        if torch.cuda.is_available():
            uuid = str(torch.cuda.get_device_properties(index).uuid)
            for r in rows:
                if r.get("uuid") and uuid in str(r["uuid"]):
                    return r
    except Exception:
        pass
    cvd = os.environ.get("CUDA_VISIBLE_DEVICES", "").split(",")[0].strip()
    i = int(cvd) if cvd.isdigit() else index
    return rows[i] if i < len(rows) else rows[0]


def snapshot(index: int = 0) -> dict | None:
    """Live clocks/power/temp/PCIe for one GPU (cheap; call before/after a measurement). None without nvidia-smi."""
    r = _my_smi_row(smi_query(), index)
    if r is None:
        return None
    keys = {"clocks.sm": "sm_clock_mhz", "clocks.mem": "mem_clock_mhz", "power.draw": "power_w",
            "temperature.gpu": "temp_c", "utilization.gpu": "util_pct", "pcie.link.gen.current": "pcie_gen",
            "pcie.link.width.current": "pcie_width", "clocks_throttle_reasons.active": "throttle_reasons"}
    return {v: r.get(k) for k, v in keys.items() if k in r}


# ------------------------------------------------------------------ device properties
def _cudart():
    cands = []
    try:
        import torch

        site = Path(torch.__file__).resolve().parents[1]
        cands += glob.glob(str(site / "nvidia" / "cuda_runtime" / "lib" / "libcudart.so*"))
        cands += glob.glob(str(site / "torch" / "lib" / "libcudart*"))
    except Exception:
        pass
    for home in (os.environ.get("CUDA_HOME"), os.environ.get("CUDA_PATH"), "/usr/local/cuda"):
        if home:
            cands += glob.glob(os.path.join(home, "lib64", "libcudart.so*")) + glob.glob(
                os.path.join(home, "bin", "cudart64_*.dll"))
    cands += ["libcudart.so", "libcudart.so.12"]
    for c in cands:
        try:
            return ctypes.CDLL(c)
        except OSError:
            continue
    return None


_ATTRS = {"clock_khz": 13, "mem_clock_khz": 36, "mem_bus_width": 37, "l2_cache_size": 38, "async_engine_count": 40,
          "concurrent_kernels": 31, "shared_mem_per_sm": 81, "regs_per_sm": 82, "max_blocks_per_sm": 106}


def _ctypes_attrs(index: int) -> dict:
    lib = _cudart()
    out: dict = {}
    if lib is None:
        return out
    for k, a in _ATTRS.items():
        v = ctypes.c_int(0)
        try:
            if lib.cudaDeviceGetAttribute(ctypes.byref(v), ctypes.c_int(a), ctypes.c_int(index)) == 0:
                out[k] = v.value
        except Exception:
            break
    return out


def devinfo_binary(timeout: float = 60.0) -> dict | None:
    """Run the CMake-built ``devinfo`` microbenchmark if present (richest source of device attributes)."""
    root = Path(__file__).resolve().parents[2]
    for p in (root / "build" / "microbench" / "devinfo", root / "build" / "microbench" / "devinfo.exe"):
        if p.exists():
            rc, out, _ = run([str(p)], timeout)
            for ln in out.splitlines():
                try:
                    d = json.loads(ln)
                except ValueError:
                    continue
                if d.get("bench") == "devinfo":
                    return d
    return None


def has_cuda() -> bool:
    try:
        import torch

        return bool(torch.cuda.is_available())
    except Exception:
        return False


def device_info(index: int = 0, use_binary: bool = True) -> dict | None:
    """GPU properties (torch + ctypes/devinfo extras) or None when no CUDA device is usable."""
    if not has_cuda():
        return None
    import torch

    p = torch.cuda.get_device_properties(index)
    g = lambda attr: getattr(p, attr, None)  # noqa: E731
    info = {
        "index": index, "name": p.name, "cc": f"{p.major}.{p.minor}", "sm_count": p.multi_processor_count,
        "total_memory_bytes": p.total_memory, "warp_size": g("warp_size") or 32,
        "l2_cache_bytes": g("L2_cache_size"), "shared_mem_per_block": g("shared_memory_per_block"),
        "shared_mem_per_block_optin": g("shared_memory_per_block_optin"),
        "shared_mem_per_sm": g("shared_memory_per_multiprocessor"), "regs_per_sm": g("regs_per_multiprocessor"),
        "max_threads_per_sm": g("max_threads_per_multi_processor"),
    }
    for k, v in _ctypes_attrs(index).items():
        k = {"l2_cache_size": "l2_cache_bytes"}.get(k, k)
        if info.get(k) is None:
            info[k] = v
    if use_binary and index == 0:
        d = devinfo_binary()
        if d:
            info["devinfo_binary"] = {k: v for k, v in d.items() if k not in ("bench", "variant", "dtype")}
            info.setdefault("async_engine_count", d.get("async_engine_count"))
    return info


def l2_bytes(index: int = 0, default: int = 64 * 2**20) -> int:
    """L2 size in bytes (used to size the cache-flush buffer); `default` if unknown."""
    try:
        return int(device_info(index, use_binary=False).get("l2_cache_bytes") or default)
    except Exception:
        return default


def versions() -> dict:
    v = {"python": platform.python_version(), "platform": platform.system(), "torch": None, "torch_cuda": None,
         "cudnn": None, "triton": None, "numpy": None}
    try:
        import torch

        v.update(torch=torch.__version__, torch_cuda=torch.version.cuda,
                 cudnn=torch.backends.cudnn.version() if torch.backends.cudnn.is_available() else None)
    except Exception:
        pass
    try:
        import triton

        v["triton"] = triton.__version__
    except Exception:
        pass
    try:
        import numpy

        v["numpy"] = numpy.__version__
    except Exception:
        pass
    smi = _my_smi_row(smi_query())
    v["driver"] = smi.get("driver_version") if smi else None
    v["nvcc"] = which_version("nvcc")["version"]
    return v


def describe(index: int = 0) -> dict:
    """Everything the `doctor` command and result metadata need, as plain JSON-able data."""
    dev = device_info(index)
    smi = _my_smi_row(smi_query(), index)
    peaks = lookup_peaks(dev["name"]) if dev else None
    return {
        "cuda_available": dev is not None, "device": dev, "versions": versions(), "tools": tools(),
        "smi": {k: smi[k] for k in smi if k in _STATIC and k != "uuid"} if smi else None,
        "snapshot": snapshot(index), "peaks": peaks.to_dict() if peaks else None,
    }
