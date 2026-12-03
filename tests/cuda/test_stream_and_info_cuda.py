import pytest
import torch
from kf_cuda_helpers import cpu_ref, rand

import kernelforge as kf
from kernelforge.ops import cuda as C
from kernelforge.ops import reference as R
from kernelforge.validation import assert_close

pytestmark = pytest.mark.cuda

SLEEP_CYCLES = 300_000_000  # ~0.1-0.2 s of device time: far longer than any host-side launch latency


def _on_side_stream(op, inputs):
    """Run op(*inputs) on a non-default stream *after* a long device-side sleep on that stream, where the
    inputs are only filled by a copy queued behind the sleep. If the kernel were launched on the default
    stream (or any stream other than torch's current one) it would read the zero-filled placeholders."""
    torch.cuda.synchronize()
    placeholders = [torch.zeros_like(t) for t in inputs]
    torch.cuda.synchronize()
    s = torch.cuda.Stream()
    with torch.cuda.stream(s):
        torch.cuda._sleep(SLEEP_CYCLES)
        for p, t in zip(placeholders, inputs, strict=True):
            p.copy_(t)  # ordered on `s` behind the sleep
        out = op(*placeholders)
    s.synchronize()
    return out


@pytest.mark.parametrize("variant", C.MATMUL_VARIANTS)
def test_matmul_uses_current_stream(variant):
    a, b = rand(96, 80, dtype=torch.float16), rand(80, 64, dtype=torch.float16)
    out = _on_side_stream(lambda x, y: kf.matmul(x, y, backend="cuda", variant=variant), [a, b])
    assert_close(out, cpu_ref(R.matmul, a, b), "matmul", k=80)


def test_softmax_and_norms_use_current_stream():
    x, res, w, b = rand(64, 300), rand(64, 300), rand(300, offset=1.0), rand(300)
    out = _on_side_stream(lambda t: kf.softmax(t, backend="cuda"), [x])
    assert_close(out, cpu_ref(R.softmax, x), "softmax")
    out = _on_side_stream(lambda t, ww, bb: kf.layer_norm(t, ww, bb, 1e-5, backend="cuda"), [x, w, b])
    assert_close(out, cpu_ref(R.layer_norm, x, w, b, 1e-5), "layer_norm")
    out = _on_side_stream(lambda t, ww: kf.rms_norm(t, ww, 1e-6, backend="cuda"), [x, w])
    assert_close(out, cpu_ref(R.rms_norm, x, w, 1e-6), "rms_norm")
    y, h = _on_side_stream(lambda t, r, ww: kf.add_rms_norm(t, r, ww, 1e-6, backend="cuda"), [x, res, w])
    ry, rh = R.add_rms_norm(x.cpu(), res.cpu(), w.cpu(), 1e-6, upcast=True)
    assert_close(y, ry, "add_rms_norm")
    assert torch.equal(h.cpu(), rh)
    y, h = _on_side_stream(lambda t, r, ww, bb: kf.add_layer_norm(t, r, ww, bb, 1e-5, backend="cuda"), [x, res, w, b])
    ry, rh = R.add_layer_norm(x.cpu(), res.cpu(), w.cpu(), b.cpu(), 1e-5, upcast=True)
    assert_close(y, ry, "add_layer_norm")
    assert torch.equal(h.cpu(), rh)


@pytest.mark.parametrize("variant", C.ATTENTION_VARIANTS)
def test_attention_uses_current_stream(variant):
    q, k, v = (rand(1, 2, 150, 64, dtype=torch.float16) for _ in range(3))
    out = _on_side_stream(lambda a, b, c: kf.attention(a, b, c, causal=True, backend="cuda", variant=variant),
                          [q, k, v])
    assert_close(out, cpu_ref(R.attention, q, k, v, causal=True), "attention")


def test_rms_norm_backward_uses_current_stream():
    x, w, dy = rand(33, 200), rand(200, offset=1.0), rand(33, 200)

    def op(xx, ww, gg):
        xx, ww = xx.requires_grad_(), ww.requires_grad_()
        kf.rms_norm(xx, ww, 1e-6, backend="cuda").backward(gg)
        return xx.grad, ww.grad

    dx, dw = _on_side_stream(op, [x, w, dy])
    x64, w64 = x.cpu().double().requires_grad_(), w.cpu().double().requires_grad_()
    R.rms_norm(x64, w64, 1e-6).backward(dy.cpu().double())
    assert_close(dx, x64.grad, "rms_norm")
    assert_close(dw, w64.grad, "rms_norm")


def test_ops_info_is_consistent():
    assert set(C.OPS_INFO) == {"matmul", "softmax", "layer_norm", "rms_norm", "add_layer_norm", "add_rms_norm",
                               "attention"}
    for op, info in C.OPS_INFO.items():
        assert {"variants", "dtypes", "min_cc", "has_backward", "notes"} <= set(info), op
    assert C.OPS_INFO["matmul"]["variants"] == C.MATMUL_VARIANTS
    assert {op for op, i in C.OPS_INFO.items() if i["has_backward"]} == {"matmul", "rms_norm"}
    assert {"naive", "tiled", "tiled16", "regblock", "wmma", "wmma_pipe", "mma_pipe"} == set(C.MATMUL_VARIANTS)
