import importlib
import sys

import pytest
import torch
from _triton_testutil import rand, ref

import kernelforge as kf
from kernelforge.ops import triton as T
from kernelforge.validation import assert_close

pytestmark = pytest.mark.triton


def test_ops_info_covers_every_public_op():
    ops = {"matmul", "softmax", "layer_norm", "rms_norm", "add_layer_norm", "add_rms_norm", "attention"}
    assert set(T.OPS_INFO) == ops
    for op, info in T.OPS_INFO.items():
        assert callable(getattr(T, op)) and set(info) == {"dtypes", "tuning", "has_backward", "notes"}, op
    assert {op for op, i in T.OPS_INFO.items() if i["has_backward"]} == {"matmul", "rms_norm"}


def test_import_without_triton_is_a_clear_importerror(monkeypatch):
    monkeypatch.setitem(sys.modules, "triton", None)  # makes `import triton` fail
    monkeypatch.delitem(sys.modules, "kernelforge.ops.triton", raising=False)
    with pytest.raises(ImportError, match="requires the 'triton' package"):
        importlib.import_module("kernelforge.ops.triton")


def test_cpu_tensors_raise_unsupported_via_public_api():
    x = torch.randn(4, 8)
    w = torch.randn(8)
    calls = [lambda: kf.matmul(x, w.view(8, 1), backend="triton"), lambda: kf.softmax(x, backend="triton"),
             lambda: kf.layer_norm(x, w, None, backend="triton"), lambda: kf.rms_norm(x, w, backend="triton"),
             lambda: kf.add_layer_norm(x, x, w, None, backend="triton"),
             lambda: kf.add_rms_norm(x, x, w, backend="triton"),
             lambda: kf.attention(torch.randn(1, 1, 4, 32), torch.randn(1, 1, 4, 32), torch.randn(1, 1, 4, 32),
                                  backend="triton")]
    for c in calls:
        with pytest.raises(kf.UnsupportedError, match="CUDA"):
            c()


def test_auto_backend_picks_triton_on_gpu():
    kf.softmax(rand(2, 8), backend="auto")
    assert kf.last_backend() == "triton"


def _qkv_view(x):
    q = x.view(1, 2, 32, 128)  # q = k = v = x, so an early read of x changes the answer
    return q, q, q


# name -> (op for tolerances, args from x, run, reference); x is (64, 128) fp16 and mutated in place by the test
STREAM_OPS = {
    "matmul": ("matmul", lambda x: (x, rand(128, 40, dtype=torch.float16)), lambda x, b: T.matmul(x, b),
               lambda x, b: ref("matmul", x, b)),
    "matmul_config": ("matmul", lambda x: (x, rand(128, 40, dtype=torch.float16)),
                      lambda x, b: T.matmul(x, b, config=T.matmul_configs()[5]), lambda x, b: ref("matmul", x, b)),
    "softmax": ("softmax", lambda x: (x,), T.softmax, lambda x: ref("softmax", x)),
    "rms_norm": ("rms_norm", lambda x: (x,), T.rms_norm, lambda x: ref("rms_norm", x, None, 1e-6)),
    "layer_norm": ("layer_norm", lambda x: (x,), T.layer_norm, lambda x: ref("layer_norm", x, None, None, 1e-5)),
    "attention": ("attention", _qkv_view, lambda q, k, v: T.attention(q, k, v, True, None),
                  lambda q, k, v: ref("attention", q, k, v, True, None)),
}


@pytest.mark.parametrize("name", list(STREAM_OPS))
def test_ops_launch_on_the_current_non_default_stream(name):
    """Queue ``x *= 2`` behind a long sleep on a side stream, then run the op on that stream. A wrapper that
    launched on the default stream instead would read x before the doubling and fail the comparison."""
    op, make, run, reference = STREAM_OPS[name]
    x = rand(64, 128, dtype=torch.float16)
    args = make(x)
    run(*args)  # warm up: compile + autotune on the default stream, outside the sleep
    torch.cuda.synchronize()
    s = torch.cuda.Stream()
    with torch.cuda.stream(s):
        torch.cuda._sleep(300_000_000)  # ~0.1 s
        x.mul_(2)
        out = run(*args)
    s.synchronize()
    assert_close(out, reference(*args), op, "triton", k=128)


@pytest.mark.skipif(torch.cuda.device_count() < 2, reason="needs 2 GPUs")
def test_runs_on_non_current_device():
    a, b = rand(32, 32).to("cuda:1"), rand(32, 32).to("cuda:1")
    assert T.matmul(a, b).device == a.device
