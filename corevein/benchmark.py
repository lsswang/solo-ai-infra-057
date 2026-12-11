"""512x1024 float64 整片压测与“整图展开”笨法对照。

用法
----
::

    python -m corevein.benchmark stress [--out artifacts/stress_report.json]
    python -m corevein.benchmark naive  [--out artifacts/naive_report.json]
    python -m corevein.benchmark all

压测在**独立进程**中只跑流式方案（不跑整图直推参照），因此
``ru_maxrss`` 就是“流式重叠边方案”的单核进程内存顶峰，可直接与 520 MiB
预算核对；计时把“前向”和“边界融合”分开列明。
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import time
from pathlib import Path

import numpy as np
import torch

from .config import (
    ARTIFACTS_DIR,
    MEM_BUDGET_MB,
    NAIVE_EXPAND_CHANNELS,
    STRESS_HEIGHT,
    STRESS_OVERLAP,
    STRESS_MICRO_BATCH,
    STRESS_SEED,
    STRESS_TILE,
    STRESS_WIDTH,
    TIME_BUDGET_S,
)
from .metrics import MemorySampler, measure_rss_mb, ms, read_vm_hwm_mb
from .synthetic import generate_thin_section
from .windowing import SlidingWindowInferencer

__all__ = ["run_streaming_stress", "run_naive_expansion", "run_tradeoff_sweep", "main"]


def _set_threads() -> None:
    n = int(os.environ.get("COREVEIN_TORCH_THREADS", "1"))
    torch.set_num_threads(n)
    try:
        torch.set_num_interop_threads(1)
    except RuntimeError:
        pass


def _load_production_model():
    """优先加载随包训练资产；缺失时退化为同架构随机网（性能/内存口径不变）。"""
    from .model import load_trained_model
    try:
        model, normalizer, meta = load_trained_model(dtype=torch.float64)
        return model, normalizer, {"weights_source": "trained_assets", **meta}
    except FileNotFoundError:
        from .model import build_model
        model = build_model(channels=24, blocks=4, dtype=torch.float64).eval()
        return model, None, {"weights_source": "random_init_fallback"}


def build_stress_section():
    """构造验收/压测共用的 512x1024 双精度合成薄片（固定种子，可复现）。"""
    return generate_thin_section(
        seed=STRESS_SEED, height=STRESS_HEIGHT, width=STRESS_WIDTH,
        n_veins=10, target_ratio=0.42)


def run_streaming_stress(repetitions: int = 3,
                         tile: int = STRESS_TILE,
                         overlap: int = STRESS_OVERLAP,
                         micro_batch: int = 1) -> dict:
    """执行 512x1024 float64 流式重叠边压测，返回可 JSON 序列化的报告。"""
    _set_threads()
    ARTIFACTS_DIR.mkdir(parents=True, exist_ok=True)

    def _ru() -> float:
        return round(measure_rss_mb(), 1)

    phase_rss: list[dict] = [{"phase": "entry", "ru_maxrss_mb": _ru()}]

    t_gen0 = time.perf_counter()
    section = build_stress_section()
    generation_s = time.perf_counter() - t_gen0
    phase_rss.append({"phase": "section_generated", "ru_maxrss_mb": _ru()})

    model, normalizer, model_meta = _load_production_model()
    phase_rss.append({"phase": "model_loaded", "ru_maxrss_mb": _ru()})
    inferencer = SlidingWindowInferencer(
        model, tile_size=tile, overlap=overlap, micro_batch=micro_batch,
        normalizer=normalizer, dtype=torch.float64)
    plan = inferencer.build_plan(section.height, section.width)
    phase_rss.append({"phase": "plan_built", "ru_maxrss_mb": _ru()})

    runs: list[dict] = []
    # 采样窗口覆盖预热 + 全部计时轮，捕捉首次前向的运行时初始化尖峰；
    # ru_maxrss 则是进程生命周期保守峰值（含 torch 导入）。
    with MemorySampler(interval_s=0.002) as sampler:
        warm = inferencer.infer(section.image, micro_batch=micro_batch, plan=plan)
        phase_rss.append({"phase": "after_warmup", "ru_maxrss_mb": _ru()})
        for r in range(repetitions):
            res = inferencer.infer(section.image, micro_batch=micro_batch, plan=plan)
            runs.append({
                "run": r + 1,
                "wall_ms": ms(res.wall_seconds),
                "forward_ms": ms(res.forward_seconds),
                "fusion_ms": ms(res.fusion_seconds),
                "tiles": res.n_tiles,
                "micro_batch": res.micro_batch,
                "vein_ratio": float(res.vein_ratio),
            })
    rss_ru = measure_rss_mb()
    rss_sampler = sampler.peak_mb
    vm_hwm = read_vm_hwm_mb() or rss_sampler
    phase_rss.append({"phase": "after_timed_runs", "ru_maxrss_mb": round(rss_ru, 1)})

    walls = sorted(r["wall_ms"] for r in runs)
    forwards = sorted(r["forward_ms"] for r in runs)
    fusions = sorted(r["fusion_ms"] for r in runs)
    median_wall_ms = walls[len(walls) // 2]
    median_forward_ms = forwards[len(forwards) // 2]
    median_fusion_ms = fusions[len(fusions) // 2]

    h, w = section.height, section.width
    # 显式估算流式方案的常驻/瞬时张量字节（画布 + 权重 + 单块 im2col 展开）。
    canvas_bytes = 2 * h * w * 8
    input_bytes = h * w * 8
    weight_bytes = sum(t.weight.numel() * 8 for t in plan.tiles)
    # 最宽的一次 im2col：中间层 C_in=channels=24、3x3、单块 T x T、B=micro_batch
    channels = int(model_meta.get("architecture", {}).get("channels", 24))
    tile_wh = plan.tile_h * plan.tile_w
    tile_unfold_bytes = micro_batch * channels * 9 * tile_wh * 8
    estimated_live_mb = (canvas_bytes + input_bytes + weight_bytes +
                         tile_unfold_bytes) / 1024 / 1024

    report = {
        "scenario": "512x1024 float64 streaming overlap-edge sliding window",
        "hardware": {"cpu_threads": torch.get_num_threads(),
                     "numpy": np.__version__, "torch": torch.__version__},
        "image": {"height": h, "width": w, "dtype": "float64",
                  "seed": STRESS_SEED, "gt_vein_ratio": section.vein_ratio,
                  "hdr_min": section.meta["image_min"], "hdr_max": section.meta["image_max"]},
        "config": {"tile_h": plan.tile_h, "tile_w": plan.tile_w,
                  "overlap_h": plan.overlap_h, "overlap_w": plan.overlap_w,
                  "micro_batch": micro_batch, "context_radius": plan.radius,
                  "feather": plan.feather, "n_tiles": plan.n_tiles,
                  "starts_y": plan.starts_y, "starts_x": plan.starts_x},
        "timing": {
            "generation_ms": ms(generation_s),
            "warmup_wall_ms": ms(warm.wall_seconds),
            "runs": runs,
            "median_wall_ms": median_wall_ms,
            "median_forward_ms": median_forward_ms,
            "median_fusion_ms": median_fusion_ms,
            "gate_time_budget_s": TIME_BUDGET_S,
            "time_passed": median_wall_ms / 1000.0 <= TIME_BUDGET_S,
        },
        "memory": {
            # 闸门以 VmHWM（本进程镜像自身峰值）为准；ru_maxrss 在被重负载
            # 父进程 fork+exec 拉起时会继承父进程高水位，仅作参考。
            "rss_peak_vmhwm_mb": round(vm_hwm, 1),
            "rss_peak_sampler_mb": round(rss_sampler, 1),
            "rss_peak_ru_maxrss_mb": round(rss_ru, 1),
            "ru_maxrss_note": "fork+exec 编排时可能包含父进程 exec 前的 ru_maxrss 高水位",
            "phase_rss_ru_maxrss_mb": phase_rss,
            "gate_memory_budget_mb": MEM_BUDGET_MB,
            "memory_passed": vm_hwm <= MEM_BUDGET_MB,
            "estimated_managed_live_mb": round(estimated_live_mb, 1),
            "tile_im2col_bytes": tile_unfold_bytes,
        },
        "prediction": {"pred_vein_ratio_last_run": runs[-1]["vein_ratio"],
                       "gt_vein_ratio": section.vein_ratio},
        "weights_source": model_meta.get("weights_source", "unknown"),
    }
    report["passed"] = bool(report["timing"]["time_passed"] and report["memory"]["memory_passed"])
    return report


def run_naive_expansion(channels: int = NAIVE_EXPAND_CHANNELS) -> dict:
    """复刻“整图展开”笨法：对 512x1024 全幅特征显式 im2col（F.unfold）。

    C=56、3x3 的展开列矩阵本身约 1.97 GiB（512x1024, float64），叠加随后
    全幅卷积的工作区后进程峰值 RSS 远高于 1.7 GiB，与流式单块展开
    （T=64 时个位数 MiB 级列矩阵）形成对照。
    """
    import torch.nn.functional as F
    _set_threads()
    h, w = STRESS_HEIGHT, STRESS_WIDTH
    t0 = time.perf_counter()
    with MemorySampler(interval_s=0.002) as sampler:
        x = torch.randn(1, channels, h, w, dtype=torch.float64)
        cols = F.unfold(x, kernel_size=3, padding=1)  # (1, C*9, H*W)
        cols_bytes = int(cols.numel() * cols.element_size())
        cols_gib = cols_bytes / (1024 ** 3)
        # 再做一次全幅 3x3 卷积，强制 conv 路径自身的整图展开/工作区也发生
        weight = torch.randn(16, channels, 3, 3, dtype=torch.float64)
        y = F.conv2d(x, weight, padding=1)
        _ = float(y.sum())  # 防止被优化掉
        rss_ru = measure_rss_mb()
        rss_sampler = sampler.peak_mb
        vm_hwm = read_vm_hwm_mb() or rss_sampler
    elapsed = time.perf_counter() - t0
    return {
        "scenario": "naive whole-image im2col expansion (the >1.7 GiB blunt approach)",
        "image": {"height": h, "width": w},
        "channels": channels,
        "unfold_columns_gib": round(cols_gib, 3),
        "unfold_columns_bytes": cols_bytes,
        "rss_peak_vmhwm_mb": round(vm_hwm, 1),
        "rss_peak_ru_maxrss_mb": round(rss_ru, 1),
        "rss_peak_sampler_mb": round(rss_sampler, 1),
        "exceeds_1_7gib": bool(vm_hwm >= 1700.0 or rss_ru >= 1700.0 or cols_gib >= 1.7),
        "elapsed_s": round(elapsed, 3),
        "note": "整图尺度显式展开 + 全幅卷积；流式方案把展开限制在单块 T x T 上。",
    }


def run_tradeoff_sweep(
    configs: list[tuple[int, int, int]] | None = None,
) -> dict:
    """切块尺寸 / 重叠边带 / 微批的拉扯扫描：耗时（前向/融合分列）与采样内存。

    所有配置在同一进程内依次跑（模型只加载一次）；每行内存为该配置一次
    计时推理期间的 VmRSS 采样峰值，用于横向比较“大块窄边 vs 小块宽边”。
    """
    _set_threads()
    ARTIFACTS_DIR.mkdir(parents=True, exist_ok=True)
    section = build_stress_section()
    model, normalizer, _meta = _load_production_model()
    if configs is None:
        configs = [
            (64, 24, 1),    # 小块 + 宽羽化（考核压测配置，最省内存）
            (96, 32, 1),
            (128, 48, 1),   # 通用默认
            (128, 48, 4),   # 多块微批
            (192, 64, 1),
            (256, 64, 1),   # 大块 + 窄边（重复前向少、特征缓存大）
            (256, 96, 4),
        ]
    rows: list[dict] = []
    for tile, overlap, mb in configs:
        inf = SlidingWindowInferencer(
            model, tile_size=tile, overlap=overlap, micro_batch=mb,
            normalizer=normalizer, dtype=torch.float64)
        plan = inf.build_plan(section.height, section.width)
        inf.infer(section.image, micro_batch=mb, plan=plan)  # 预热
        with MemorySampler(interval_s=0.002) as samp:
            r = inf.infer(section.image, micro_batch=mb, plan=plan)
        rows.append({
            "tile": tile, "overlap": overlap, "micro_batch": mb,
            "n_tiles": r.n_tiles,
            "wall_ms": round(ms(r.wall_seconds), 1),
            "forward_ms": round(ms(r.forward_seconds), 1),
            "fusion_ms": round(ms(r.fusion_seconds), 2),
            "sampler_peak_rss_mb": round(samp.peak_mb, 1),
            "vein_ratio": round(r.vein_ratio, 5),
        })
    return {"scenario": "tile/overlap/micro-batch tradeoff sweep @512x1024 fp64",
            "gt_vein_ratio": section.vein_ratio, "rows": rows}


def _write_report(report: dict, out: Path | None) -> Path:
    out = out or (ARTIFACTS_DIR / "stress_report.json")
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")
    return out


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="corevein 512x1024 双精度压测")
    sub = parser.add_subparsers(dest="cmd", required=True)
    p_stress = sub.add_parser("stress", help="流式重叠边方案 520MB/4.5s 压测")
    p_stress.add_argument("--out", type=str, default=None)
    p_stress.add_argument("--repetitions", type=int, default=3)
    p_stress.add_argument("--tile", type=int, default=STRESS_TILE)
    p_stress.add_argument("--overlap", type=int, default=STRESS_OVERLAP)
    p_stress.add_argument("--micro-batch", type=int, default=STRESS_MICRO_BATCH)
    p_naive = sub.add_parser("naive", help="整图展开笨法内存对照")
    p_naive.add_argument("--out", type=str, default=None)
    p_sweep = sub.add_parser("sweep", help="切块/重叠/微批拉扯扫描")
    p_sweep.add_argument("--out", type=str, default=None)
    p_all = sub.add_parser("all", help="依次跑 stress + naive")
    p_all.add_argument("--out-dir", type=str, default=str(ARTIFACTS_DIR))
    args = parser.parse_args(argv)

    if args.cmd == "stress":
        report = run_streaming_stress(
            repetitions=args.repetitions, tile=args.tile,
            overlap=args.overlap, micro_batch=args.micro_batch)
        path = _write_report(report, Path(args.out) if args.out else None)
        t = report["timing"]; m = report["memory"]
        print("=" * 72)
        print("流式重叠边压测 512x1024 float64")
        print(f"  切块 T={report['config']['tile_h']} 重叠 O={report['config']['overlap_h']} "
              f"微批 B={report['config']['micro_batch']} 块数={report['config']['n_tiles']}")
        print(f"  前向中位 {t['median_forward_ms']:.1f} ms | 融合中位 {t['median_fusion_ms']:.1f} ms "
              f"| 整幅中位 {t['median_wall_ms']:.1f} ms (预算 {TIME_BUDGET_S*1000:.0f} ms)")
        print(f"  内存顶峰 VmHWM={m['rss_peak_vmhwm_mb']:.1f} MiB "
              f"(预算 {MEM_BUDGET_MB:.0f} MiB) | 采样峰值 {m['rss_peak_sampler_mb']:.1f} MiB "
              f"| ru_maxrss={m['rss_peak_ru_maxrss_mb']:.1f} MiB")
        print(f"  真值矿脉占比 {report['image']['gt_vein_ratio']:.4f} | "
              f"流式预测 {report['prediction']['pred_vein_ratio_last_run']:.4f}")
        print(f"  判定: {'PASS' if report['passed'] else 'FAIL'} -> {path}")
        print("=" * 72)
        return 0 if report["passed"] else 2

    if args.cmd == "naive":
        report = run_naive_expansion()
        path = _write_report(report, Path(args.out) if args.out else ARTIFACTS_DIR / "naive_report.json")
        print("=" * 72)
        print("整图展开笨法对照")
        print(f"  unfold 列矩阵 {report['unfold_columns_gib']:.3f} GiB "
              f"(C={report['channels']}, 512x1024, fp64)")
        print(f"  进程峰值 VmHWM {report['rss_peak_vmhwm_mb']:.1f} MiB | "
              f"ru_maxrss {report['rss_peak_ru_maxrss_mb']:.1f} MiB | "
              f"超过 1.7 GiB: {report['exceeds_1_7gib']} -> {path}")
        print("=" * 72)
        return 0

    if args.cmd == "sweep":
        report = run_tradeoff_sweep()
        path = _write_report(report, Path(args.out) if args.out else ARTIFACTS_DIR / "tradeoff_report.json")
        print("=" * 72)
        print("切块/重叠/微批拉扯扫描（512x1024 float64）")
        print(f"{'T':>4} {'O':>4} {'B':>2} {'tiles':>5} {'wall ms':>9} "
              f"{'fwd ms':>9} {'fuse ms':>8} {'RSS MiB':>9} {'ratio':>7}")
        for r in report["rows"]:
            print(f"{r['tile']:>4} {r['overlap']:>4} {r['micro_batch']:>2} "
                  f"{r['n_tiles']:>5} {r['wall_ms']:>9.1f} {r['forward_ms']:>9.1f} "
                  f"{r['fusion_ms']:>8.2f} {r['sampler_peak_rss_mb']:>9.1f} "
                  f"{r['vein_ratio']:>7.4f}")
        print(f"-> {path}")
        print("=" * 72)
        return 0

    if args.cmd == "all":
        out_dir = Path(args.out_dir); out_dir.mkdir(parents=True, exist_ok=True)
        s = run_streaming_stress()
        sp = _write_report(s, out_dir / "stress_report.json")
        n = run_naive_expansion()
        np_ = _write_report(n, out_dir / "naive_report.json")
        print(f"stress -> {sp}\nnaive  -> {np_}")
        return 0 if s["passed"] and n["exceeds_1_7gib"] else 2

    return 1


if __name__ == "__main__":
    sys.exit(main())
