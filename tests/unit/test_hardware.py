import pytest

from kernelforge import hardware as hw


def test_l40s_peaks_are_dense_not_sparse():
    p = hw.lookup_peaks("NVIDIA L40S")
    assert p.dram_gbs == 864 and p.fp32_tflops == 91.6
    assert p.fp16_tensor_tflops == 362.05 and p.bf16_tensor_tflops == 362.05  # 733 is the sparsity figure
    assert p.tf32_tensor_tflops == 183 and "nvidia.com" in p.source


@pytest.mark.parametrize("name,expect,bw", [
    ("NVIDIA A100-SXM4-80GB", "A100-SXM-80GB", 2039), ("NVIDIA A100 80GB PCIe", "A100-PCIe-80GB", 1935),
    ("NVIDIA A100-PCIE-40GB", "A100-PCIe-40GB", 1555), ("NVIDIA A100-SXM4-40GB", "A100-SXM-40GB", 1555),
    ("Tesla V100-SXM2-32GB", "V100-SXM2", 900), ("Tesla V100-PCIE-16GB", "V100-PCIe", 900),
    ("Tesla V100S-PCIE-32GB", "V100S-PCIe", 1134), ("NVIDIA RTX A6000", "RTX-A6000", 768),
    ("NVIDIA A10", "A10", 600), ("NVIDIA L40", "L40", 864),
])
def test_lookup_variants(name, expect, bw):
    p = hw.lookup_peaks(name)
    assert p is not None and p.name == expect and p.dram_gbs == bw


def test_unknown_gpu_is_none():
    assert hw.lookup_peaks("NVIDIA GeForce RTX 4090") is None
    assert hw.lookup_peaks("") is None and hw.lookup_peaks(None) is None


def test_gpu_slug():
    assert hw.gpu_slug("NVIDIA L40S") == "l40s"
    assert hw.gpu_slug("NVIDIA A100-SXM4-80GB") == "a100-sxm4-80gb"
    assert hw.gpu_slug(None) == "cpu"


def test_smi_parsing_is_guarded(monkeypatch):
    monkeypatch.setattr(hw.shutil, "which", lambda _: None)
    assert hw.smi_query() == [] and hw.snapshot() is None


def test_smi_query_parses_csv(monkeypatch):
    hw._smi_valid_fields.cache_clear()
    monkeypatch.setattr(hw.shutil, "which", lambda _: "/usr/bin/nvidia-smi")
    fields = ["index"] + hw._STATIC + hw._DYNAMIC
    line = ", ".join(["0", "GPU-abc", "580.1", "4", "16", "3105", "9001", "350.00", "46068", "2520", "9001", "107.0",
                      "42", "0", "4", "16", "0x0000000000000000"])

    def fake_run(cmd, timeout=30.0):
        return 0, line + "\n", ""

    monkeypatch.setattr(hw, "run", fake_run)
    rows = hw.smi_query()
    hw._smi_valid_fields.cache_clear()
    assert rows[0]["clocks.sm"] == 2520 and rows[0]["power.draw"] == 107.0 and len(rows[0]) == len(fields)


def test_describe_on_cpu_machine():
    if hw.has_cuda():
        pytest.skip("GPU present")
    d = hw.describe()
    assert d["cuda_available"] is False and d["device"] is None and d["peaks"] is None
    assert d["versions"]["torch"] and set(d["tools"]) >= {"nvcc", "nsys", "ncu", "compute-sanitizer"}
