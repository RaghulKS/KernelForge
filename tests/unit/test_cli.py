import json

import pytest

from kernelforge import cli
from kernelforge import hardware as hw

needs_cpu = pytest.mark.skipif(hw.has_cuda(), reason="asserts CPU-only behaviour")


def test_parser_accepts_every_documented_form():
    p = cli.build_parser()
    assert p.parse_args(["doctor"]).command == "doctor"
    assert p.parse_args(["build", "--ptxas"]).ptxas is True
    a = p.parse_args(["validate", "--operator", "matmul", "--backend", "cuda", "--quick"])
    assert (a.operator, a.backend, a.quick) == ("matmul", "cuda", True)
    for s in ("matmul", "normalization", "attention", "transfers", "microbench", "all"):
        assert p.parse_args(["benchmark", "--suite", s, "--quick"]).suite == s
    a = p.parse_args(["profile", "--operator", "matmul", "--tool", "nsight-compute", "--variant", "naive"])
    assert (a.tool, a.variant) == ("nsight-compute", "naive")
    a = p.parse_args(["profile", "--suite", "transfers", "--tool", "nsight-systems"])
    assert a.suite == "transfers" and a.target == "binary"
    assert p.parse_args(["profile", "--operator", "softmax", "--tool", "torch"]).tool == "torch"
    assert p.parse_args(["report", "--results", "benchmarks/results"]).results == "benchmarks/results"


@pytest.mark.parametrize("argv", [["benchmark", "--suite", "bogus"], ["validate", "--operator", "matmul"],
                                  ["profile", "--tool", "perf"], []])
def test_parser_rejects_bad_input(argv):
    with pytest.raises(SystemExit):
        cli.build_parser().parse_args(argv)


@needs_cpu
def test_doctor_on_cpu_says_cuda_not_validated(capsys):
    assert cli.main(["doctor"]) == 0
    out = capsys.readouterr().out
    assert "NO GPU" in out and "NOT validated" in out and "nvcc" in out


def test_doctor_json(capsys):
    assert cli.main(["doctor", "--json"]) == 0
    d = json.loads(capsys.readouterr().out)
    assert "cuda_available" in d and "versions" in d and "tools" in d


@needs_cpu
@pytest.mark.parametrize("argv", [["build"], ["benchmark", "--suite", "matmul", "--quick"],
                                  ["validate", "--operator", "matmul", "--backend", "cuda"],
                                  ["profile", "--operator", "matmul", "--tool", "torch"]])
def test_gpu_commands_exit_2_on_cpu(argv, capsys):
    assert cli.main(argv) == 2
    assert "requires an NVIDIA GPU" in capsys.readouterr().err


@needs_cpu
def test_validate_reference_runs_on_cpu(tmp_path, capsys):
    rc = cli.main(["validate", "--operator", "softmax", "--backend", "reference", "--quick", "--out", str(tmp_path)])
    assert rc == 0
    files = list((tmp_path / "correctness").glob("*.jsonl"))
    rows = [json.loads(ln) for ln in files[0].read_text().splitlines()]
    assert rows and all(r["passed"] for r in rows) and {"max_abs", "rel_l2", "atol"} <= set(rows[0])


def test_report_command_with_empty_results(tmp_path, capsys):
    (tmp_path / "results").mkdir()
    assert cli.main(["report", "--results", str(tmp_path / "results"), "--out", str(tmp_path / "rep")]) == 0
    assert (tmp_path / "rep" / "index.html").exists()
