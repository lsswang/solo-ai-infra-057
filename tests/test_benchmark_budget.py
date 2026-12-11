"""512x1024 双精度压测预算的子进程实证（默认跳过，验收脚本会跑）。

运行：``COREVEIN_RUN_STRESS=1 pytest -m fullstress``
或直接 ``python run_acceptance.py``（其中以子进程执行同一压测并校验闸门）。
"""

import json
import os
import subprocess
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parent.parent
pytestmark = pytest.mark.fullstress


@pytest.mark.skipif(os.environ.get("COREVEIN_RUN_STRESS") != "1",
                    reason="完整 512x1024 压测较慢；由 run_acceptance.py 执行或设 COREVEIN_RUN_STRESS=1")
def test_stress_subprocess_meets_memory_and_time_budget(tmp_path):
    out = tmp_path / "stress.json"
    env = dict(os.environ)
    env["PYTHONPATH"] = str(ROOT) + os.pathsep + env.get("PYTHONPATH", "")
    env["COREVEIN_TORCH_THREADS"] = "1"
    proc = subprocess.run(
        [sys.executable, "-m", "corevein.benchmark", "stress",
         "--out", str(out), "--repetitions", "2"],
        cwd=str(ROOT), env=env, capture_output=True, text=True, timeout=300)
    assert proc.returncode in (0, 2), proc.stderr[-2000:]
    report = json.loads(out.read_text(encoding="utf-8"))
    assert report["image"]["height"] == 512 and report["image"]["width"] == 1024
    # 以子进程自身镜像的 VmHWM 为准（fork 编排下 ru_maxrss 可能继承父进程高水位）
    peak_mb = report["memory"].get("rss_peak_vmhwm_mb",
                                   report["memory"]["rss_peak_ru_maxrss_mb"])
    assert peak_mb <= 520.0, report["memory"]
    assert report["timing"]["median_wall_ms"] / 1000.0 <= 4.5, report["timing"]
    # 前向/融合必须分开列明
    assert report["timing"]["median_forward_ms"] > 0
    assert report["timing"]["median_fusion_ms"] >= 0
    assert report["passed"] is True


@pytest.mark.skipif(os.environ.get("COREVEIN_RUN_NAIVE") != "1",
                    reason="整图展开对照分配 >1.7GiB；验收脚本默认执行")
def test_naive_expansion_actually_exceeds_1_7gib(tmp_path):
    out = tmp_path / "naive.json"
    env = dict(os.environ)
    env["PYTHONPATH"] = str(ROOT) + os.pathsep + env.get("PYTHONPATH", "")
    proc = subprocess.run(
        [sys.executable, "-m", "corevein.benchmark", "naive", "--out", str(out)],
        cwd=str(ROOT), env=env, capture_output=True, text=True, timeout=300)
    assert proc.returncode == 0, proc.stderr[-2000:]
    report = json.loads(out.read_text(encoding="utf-8"))
    assert report["exceeds_1_7gib"] is True
    peak = report.get("rss_peak_vmhwm_mb", report["rss_peak_ru_maxrss_mb"])
    assert peak >= 1700.0
