import math

import numpy as np
import pytest

from kernelforge.benchmarking.timer import summarize, time_first_call, time_fn


def test_summarize_known_values():
    s = summarize([1.0, 2.0, 3.0, 4.0, 5.0])
    assert s["median_ms"] == 3.0 and s["mean_ms"] == 3.0 and s["min_ms"] == 1.0 and s["max_ms"] == 5.0
    assert s["p95_ms"] == pytest.approx(np.percentile([1, 2, 3, 4, 5], 95))
    assert s["std_ms"] == pytest.approx(math.sqrt(2.5))  # sample std, ddof=1
    assert s["cv"] == pytest.approx(s["std_ms"] / 3.0)
    assert s["reps"] == 5


def test_summarize_single_sample_and_empty():
    s = summarize([2.5])
    assert s["std_ms"] == 0.0 and s["median_ms"] == 2.5
    with pytest.raises(ValueError):
        summarize([])


def test_time_fn_cpu_separates_first_call():
    calls = []

    def fn():
        calls.append(1)

    first_ms, _ = time_first_call(fn, cuda=False)
    assert len(calls) == 1 and first_ms >= 0
    st = time_fn(fn, warmup=2, reps=4, cuda=False)
    assert st["reps"] == 4 and st["warmup"] == 2 and st["flush_l2"] is False
    assert len(calls) == 1 + 2 + 4  # first call is NOT part of the steady-state sample


def test_time_fn_adaptive_reps_bounds():
    st = time_fn(lambda: None, warmup=0, reps=None, cuda=False, min_reps=5, max_reps=9)
    assert 5 <= st["reps"] <= 9


def test_scrub_removes_absolute_paths_from_messages():
    from kernelforge.benchmarking.metadata import scrub

    s = scrub(r"cannot import name 'x' from 'pkg' (/scratch/user/proj/src/pkg/__init__.py); C:\Users\bob\a.py")
    assert "/scratch" not in s and "user" not in s and "bob" not in s and "__init__.py" in s
    assert scrub("4096x4096 and 1/2") == "4096x4096 and 1/2"  # shapes / ratios are untouched
