"""三处准入的一键验收入口。

运行::

    python run_acceptance.py            # 或 python -m corevein.acceptance

产出（``artifacts/``）：

* ``acceptance_report.json`` / ``acceptance_report.md``：全部指标与闸门判定；
* ``seam_comparison.png``：旧微批直拼(B=1/B=4)、未归一权重、新滑窗(B=4)、
  整图直推的接缝对比面板（红线为计划块边）；
* ``seam_profile.csv``：一条代表性接缝线上各方案的逐像素跨线梯度；
* ``stress_section.npz``：压测双精度薄片与真值掩码；
* ``stress_report.json`` / ``naive_report.json``：子进程压测与笨法对照。

任一硬闸门不过则进程退出码为 1。
"""

from __future__ import annotations

import json
import os
import subprocess
import sys
import time
from dataclasses import asdict
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import torch

from . import config as C
from .benchmark import build_stress_section
from .legacy import LegacyDirectStitcher, UnnormalizedWeightStitcher
from .metrics import (
    max_abs_diff,
    mean_abs_diff,
    seam_metrics,
    seam_cross_gradient_profile,
    seam_jump_residual,
)
from .model import ensure_trained_assets
from .station import Decision, SamplingStation
from .windowing import SlidingWindowInferencer, whole_image_predict
from .viz import (
    compose_rgb_panels,
    gray_to_rgb,
    viridis_like,
    write_seam_profile_csv,
    _overlay_boundaries,
)

WORKSPACE = C.WORKSPACE_DIR
ART = C.ARTIFACTS_DIR

# 验收矩阵：(名称, tile, overlap, micro_batch)
NEW_MATRIX = [
    ("new_t128_o48_b1", 128, 48, 1),
    ("new_t128_o48_b4", 128, 48, 4),
    ("new_t256_o64_b1", 256, 64, 1),
    ("new_t256_o64_b4", 256, 64, 4),
    ("new_t192_o64_b4", 192, 64, 4),
]
LEGACY_MATRIX = [
    ("legacy_b1_lastwrite_bnstat", 128, 48, 1, "legacy"),
    ("legacy_b4_lastwrite_bnstat", 128, 48, 4, "legacy"),
    ("unnorm_weight_b4", 128, 48, 4, "unnorm"),
]


def _now() -> str:
    return datetime.now(timezone.utc).isoformat()


def _seam_bundle(pred, plan):
    return seam_metrics(pred, plan.internal_boundaries_h, plan.internal_boundaries_w)


def run_image_admission(report: dict) -> None:
    """准入一：单块/多块滑窗 vs 整图直推 + 旧法断层实证。"""
    torch.set_num_threads(int(os.environ.get("COREVEIN_TORCH_THREADS", "1")))
    ART.mkdir(parents=True, exist_ok=True)

    section = build_stress_section()
    np.savez_compressed(ART / "stress_section.npz",
                        image=section.image, vein_mask=section.vein_mask,
                        vein_soft=section.vein_soft)
    report["image"] = {
        "height": section.height, "width": section.width,
        "dtype": "float64", "seed": section.seed,
        "gt_vein_ratio": section.vein_ratio,
        "hdr_min": section.meta["image_min"], "hdr_max": section.meta["image_max"],
    }
    print(f"[1/3] 薄片 {section.height}x{section.width} float64 "
          f"GT 矿脉占比={section.vein_ratio:.4f} HDR=[{section.meta['image_min']:.2f},"
          f"{section.meta['image_max']:.1f}]", flush=True)

    model, normalizer, meta = ensure_trained_assets()
    report["model"] = {"code": C.MODEL_CODE, "meta": {
        k: v for k, v in meta.items() if k != "normalizer"},
        "normalizer": meta.get("normalizer")}

    # ---- 整图直推参照（同一模型、eval、固定 BN 统计）----
    t0 = time.perf_counter()
    ref_prob = whole_image_predict(model, section.image, normalizer=normalizer,
                                   dtype=torch.float64)
    ref_wall = time.perf_counter() - t0
    ref_ratio = float((ref_prob >= C.PROB_THRESHOLD).mean())
    np.save(ART / "whole_reference_prob.npy", ref_prob)
    print(f"      整图直推完成 {ref_wall:.2f}s，占比={ref_ratio:.4f}", flush=True)

    # ---- 新滑窗矩阵 ----
    new_rows = []
    new_outputs: dict[str, np.ndarray] = {}
    new_plans = {}
    for name, tile, ov, mb in NEW_MATRIX:
        inf = SlidingWindowInferencer(
            model, tile_size=tile, overlap=ov, micro_batch=mb,
            normalizer=normalizer, dtype=torch.float64)
        res = inf.infer(section.image, micro_batch=mb)
        seam = _seam_bundle(res.prediction, res.plan)
        row = {
            "name": name, "tile": tile, "overlap": ov, "micro_batch": mb,
            "n_tiles": res.n_tiles,
            "max_abs_diff_vs_whole": max_abs_diff(res.prediction, ref_prob),
            "mean_abs_diff_vs_whole": mean_abs_diff(res.prediction, ref_prob),
            "ratio_tiled": float((res.prediction >= C.PROB_THRESHOLD).mean()),
            "ratio_whole": ref_ratio,
            "ratio_gt": section.vein_ratio,
            "ratio_diff_vs_whole": abs(float((res.prediction >= C.PROB_THRESHOLD).mean()) - ref_ratio),
            "ratio_diff_vs_gt": abs(float((res.prediction >= C.PROB_THRESHOLD).mean()) - section.vein_ratio),
            "forward_s": res.forward_seconds, "fusion_s": res.fusion_seconds,
            "wall_s": res.wall_seconds,
            "seam": seam,
            "jump_residual": seam_jump_residual(
                res.prediction, ref_prob,
                res.plan.internal_boundaries_h, res.plan.internal_boundaries_w),
        }
        new_rows.append(row)
        new_outputs[name] = res.prediction
        new_plans[name] = res.plan
        print(f"      {name:24s} maxdiff={row['max_abs_diff_vs_whole']:.2e} "
              f"ratio={row['ratio_tiled']:.4f}(ref {ref_ratio:.4f},gt {section.vein_ratio:.4f}) "
              f"seamR_p99={seam['seam_ratio_p99']:.3f} wall={res.wall_seconds:.2f}s", flush=True)

    # ---- 旧法矩阵（断层实证）----
    legacy_rows = []
    legacy_outputs: dict[str, np.ndarray] = {}
    legacy_bounds = None
    for name, tile, ov, mb, kind in LEGACY_MATRIX:
        if kind == "legacy":
            stitcher = LegacyDirectStitcher(
                model, tile_size=tile, overlap=ov, micro_batch=mb,
                normalizer=normalizer, clone_model=True)
            res = stitcher.infer(section.image, micro_batch=mb)
        else:
            stitcher = UnnormalizedWeightStitcher(
                model, tile_size=tile, overlap=ov, micro_batch=mb,
                normalizer=normalizer, clone_model=True, radius=4, feather=12)
            res = stitcher.infer(section.image, micro_batch=mb)
        seam = seam_metrics(res.prediction, res.boundaries_h, res.boundaries_w)
        ratio = float((res.prediction >= C.PROB_THRESHOLD).mean())
        row = {
            "name": name, "tile": tile, "overlap": ov, "micro_batch": mb,
            "kind": kind, "bn_train_mode": res.bn_train_mode,
            "n_tiles": res.n_tiles,
            "max_abs_diff_vs_whole": max_abs_diff(res.prediction, ref_prob),
            "mean_abs_diff_vs_whole": mean_abs_diff(res.prediction, ref_prob),
            "ratio_legacy": ratio, "ratio_whole": ref_ratio,
            "ratio_gt": section.vein_ratio,
            "ratio_diff_vs_gt": abs(ratio - section.vein_ratio),
            "ratio_underestimate_vs_gt": section.vein_ratio - ratio,
            "forward_s": res.forward_seconds, "stitch_s": res.stitch_seconds,
            "wall_s": res.wall_seconds, "seam": seam,
            "jump_residual": seam_jump_residual(
                res.prediction, ref_prob, res.boundaries_h, res.boundaries_w),
            "boundaries_h": res.boundaries_h, "boundaries_w": res.boundaries_w,
        }
        legacy_rows.append(row)
        legacy_outputs[name] = res.prediction
        legacy_bounds = (res.boundaries_h, res.boundaries_w)
        print(f"      {name:24s} maxdiff={row['max_abs_diff_vs_whole']:.3f} "
              f"ratio={ratio:.4f}(gt {section.vein_ratio:.4f}) "
              f"seamR_p99={seam['seam_ratio_p99']:.2f} seam_p99={seam['seam_p99_grad']:.3f} "
              f"jumpResMax={row['jump_residual']['jump_residual_max']:.3f}",
              flush=True)

    # 微批敏感性：同一旧流水线仅把 B 从 1 调成 4，拼图就应显著不同（病根实证）
    legacy_group_sensitivity = max_abs_diff(
        legacy_outputs["legacy_b1_lastwrite_bnstat"],
        legacy_outputs["legacy_b4_lastwrite_bnstat"])
    new_group_sensitivity = max_abs_diff(
        new_outputs["new_t128_o48_b1"], new_outputs["new_t128_o48_b4"])
    report["legacy_demonstration"] = {
        "legacy_b1_vs_b4_map_maxdiff": legacy_group_sensitivity,
        "new_b1_vs_b4_map_maxdiff": new_group_sensitivity,
        "legacy_b1_jump_residual_max": next(
            r["jump_residual"]["jump_residual_max"]
            for r in legacy_rows if r["name"] == "legacy_b1_lastwrite_bnstat"),
        "legacy_b4_jump_residual_max": next(
            r["jump_residual"]["jump_residual_max"]
            for r in legacy_rows if r["name"] == "legacy_b4_lastwrite_bnstat"),
        "new_b4_jump_residual_max": next(
            r["jump_residual"]["jump_residual_max"]
            for r in new_rows if r["name"] == "new_t128_o48_b4"),
    }
    print(f"      微批敏感性：旧 B1 vs B4 拼图最大差={legacy_group_sensitivity:.3f}；"
          f"新 B1 vs B4={new_group_sensitivity:.2e}", flush=True)

    # ---- 接缝证据图与剖面 CSV ----
    prod_plan = new_plans["new_t128_o48_b4"]
    bh, bw = prod_plan.internal_boundaries_h, prod_plan.internal_boundaries_w
    panels_rgb = [
        _overlay_boundaries(gray_to_rgb(legacy_outputs["legacy_b1_lastwrite_bnstat"]), bh, bw),
        _overlay_boundaries(gray_to_rgb(legacy_outputs["legacy_b4_lastwrite_bnstat"]), bh, bw),
        _overlay_boundaries(gray_to_rgb(legacy_outputs["unnorm_weight_b4"]), bh, bw),
        _overlay_boundaries(gray_to_rgb(new_outputs["new_t128_o48_b4"]), bh, bw),
        _overlay_boundaries(gray_to_rgb(ref_prob), bh, bw),
        _overlay_boundaries(viridis_like(np.clip(np.abs(
            new_outputs["new_t128_o48_b4"] - ref_prob) * 20.0, 0, 1)), bh, bw),
    ]
    compose_rgb_panels(ART / "seam_comparison.png", panels_rgb, cols=3)

    # 选旧法 B4 跨线梯度最强的水平接缝做剖面
    h = section.height
    best_b, best_v = bh[0], -1.0
    for b in bh:
        prof = seam_cross_gradient_profile(legacy_outputs["legacy_b4_lastwrite_bnstat"], b, "h")
        if float(prof.max()) > best_v:
            best_v, best_b = float(prof.max()), b
    write_seam_profile_csv(ART / "seam_profile.csv", best_b, {
        "legacy_b1": seam_cross_gradient_profile(legacy_outputs["legacy_b1_lastwrite_bnstat"], best_b, "h"),
        "legacy_b4": seam_cross_gradient_profile(legacy_outputs["legacy_b4_lastwrite_bnstat"], best_b, "h"),
        "unnorm_weight": seam_cross_gradient_profile(legacy_outputs["unnorm_weight_b4"], best_b, "h"),
        "new_b4": seam_cross_gradient_profile(new_outputs["new_t128_o48_b4"], best_b, "h"),
        "whole_reference": seam_cross_gradient_profile(ref_prob, best_b, "h"),
    })
    print(f"      接缝证据图 -> artifacts/seam_comparison.png；剖面线 row={best_b}", flush=True)

    report["sliding_window_matrix"] = new_rows
    report["legacy_matrix"] = legacy_rows
    report["artifacts"] = ["seam_comparison.png", "seam_profile.csv",
                           "stress_section.npz", "whole_reference_prob.npy"]
    return section, ref_ratio


def run_station_admission(stress_ratio: float, report: dict) -> None:
    """准入二：取样封存台全部动作 + 老凭证只读。"""
    print("[2/3] 取样封存台剧情演练 ...", flush=True)
    checks: list[dict] = []

    def check(name: str, ok: bool, detail: str = "") -> bool:
        checks.append({"name": name, "passed": bool(ok), "detail": detail})
        print(f"      [{'PASS' if ok else 'FAIL'}] {name} {detail}", flush=True)
        return bool(ok)

    station = SamplingStation(threshold=C.VEIN_THRESHOLD)
    station.register_borehole("ZK-01", furnace_capacity=2)
    station.register_borehole("ZK-02", furnace_capacity=2)

    # 1) 低占比 -> 归档；老凭证 C1 定格
    c1 = station.submit_analysis("CORE-057", "ZK-01", 0.12, C.MODEL_CODE)
    check("low_ratio_archived", c1.decision is Decision.ARCHIVED,
          f"decision={c1.decision.value} opinion={c1.opinion}")
    view_archived = station.case_snapshot("CORE-057")
    check("old_view_shows_archived", view_archived.decision is Decision.ARCHIVED,
          f"latest={view_archived.decision.value}")

    # 2) 同一件岩心占比升过送检线 -> 立即准予取样（活动视图不卡壳）
    c2 = station.submit_analysis("CORE-057", "ZK-01", 0.42, C.MODEL_CODE)
    view_live = station.case_snapshot("CORE-057")
    check("ratio_cross_line_approves",
          c2.decision is Decision.APPROVED and view_live.decision is Decision.APPROVED,
          f"c2={c2.decision.value} live_view={view_live.decision.value}")
    check("approval_reserves_furnace_slot",
          station.boreholes["ZK-01"].furnace_used == 1,
          f"ZK-01 used={station.boreholes['ZK-01'].furnace_used}")

    # 3) 旧视图快照仍定格归档（视图对象是当时快照），老凭证内容不变
    check("stale_view_snapshot_frozen", view_archived.decision is Decision.ARCHIVED
          and view_archived.vein_ratio == 0.12,
          f"old_view ratio={view_archived.vein_ratio}")
    check("old_certificate_keeps_historical_ratio",
          c1.vein_ratio == 0.12 and c1.decision is Decision.ARCHIVED
          and "归档" in c1.opinion,
          f"c1 ratio={c1.vein_ratio} decision={c1.decision.value}")
    readonly_ok = True
    try:
        c1.vein_ratio = 9.99  # type: ignore[misc]
        readonly_ok = False
    except AttributeError:
        readonly_ok = True
    check("old_certificate_readonly_assignment_raises", readonly_ok)
    try:
        c1.opinion = "被篡改"  # type: ignore[misc]
        readonly_ok2 = False
    except AttributeError:
        readonly_ok2 = True
    check("old_certificate_opinion_readonly", readonly_ok2)

    # 4) 封条加锁 -> 高占比也暂扣该孔
    station.set_seal_lock("ZK-01", True)
    c3 = station.submit_analysis("CORE-057", "ZK-01", 0.42, C.MODEL_CODE)
    check("seal_locked_holds_borehole", c3.decision is Decision.HELD_SEAL,
          f"c3={c3.decision.value}")
    check("hold_does_not_consume_slot", station.boreholes["ZK-01"].furnace_used == 1,
          f"used={station.boreholes['ZK-01'].furnace_used}")

    # 5) 解封 + 炉位排满 -> 暂扣（炉满）
    station.set_seal_lock("ZK-01", False)
    station.fill_furnace("ZK-01")
    c4 = station.submit_analysis("CORE-057", "ZK-01", 0.42, C.MODEL_CODE)
    check("furnace_full_holds_borehole", c4.decision is Decision.HELD_FURNACE,
          f"c4={c4.decision.value} free={station.boreholes['ZK-01'].furnace_free}")

    # 6) 隔壁未锁有空炉位的钻孔 -> 路由正常获批
    routing = station.submit_with_routing("CORE-057", "ZK-01", 0.42, C.MODEL_CODE)
    check("neighbor_borehole_routed_approved",
          routing.routed and routing.cert.decision is Decision.APPROVED
          and routing.target_borehole_id == "ZK-02"
          and routing.cert.routed_from == "ZK-01",
          f"target={routing.target_borehole_id} routed={routing.routed} "
          f"decision={routing.cert.decision.value}")
    check("neighbor_slot_reserved", station.boreholes["ZK-02"].furnace_used == 1,
          f"ZK-02 used={station.boreholes['ZK-02'].furnace_used}")

    # 7) 哈希链校验 + 凭证总数
    chain_ok = station.verify_ledger()
    check("certificate_hash_chain_verifies", chain_ok,
          f"certificates={len(station.certificates)}")
    check("history_append_only",
          [c.sequence for c in station.certificates] == [1, 2, 3, 4, 5]
          and station.certificates[0].vein_ratio == 0.12
          and station.certificates[1].vein_ratio == 0.42,
          "sequence 1..5，首证 0.12 定格")

    # 8) 端到端联动：把压测薄片真实算出的占比送进封存台
    station.register_borehole("ZK-LINK", furnace_capacity=4)
    linked = station.submit_analysis("CORE-STRESS-057", "ZK-LINK",
                                    float(stress_ratio), C.MODEL_CODE)
    check("pipeline_ratio_linked_to_station",
          0.0 <= linked.vein_ratio <= 1.0 and linked.model_code == C.MODEL_CODE,
          f"stress_ratio={stress_ratio:.4f} -> {linked.decision.value}")
    # 同一真实占比在一个被锁孔上必须暂扣
    station.register_borehole("ZK-LOCKED", seal_locked=True, furnace_capacity=4)
    linked_hold = station.submit_analysis("CORE-STRESS-057", "ZK-LOCKED",
                                          float(stress_ratio), C.MODEL_CODE)
    check("linked_ratio_respects_seal",
          linked_hold.decision is Decision.HELD_SEAL,
          f"ZK-LOCKED -> {linked_hold.decision.value}")

    report["station"] = {
        "threshold": C.VEIN_THRESHOLD,
        "checks": checks,
        "ledger_verified": chain_ok,
        "certificates": [c.to_dict() for c in station.certificates],
        "audit_trail": [asdict(e) for e in station.audit],
        "linked_submission": linked.to_dict(),
        "all_passed": all(c["passed"] for c in checks),
    }
    print(f"      封存台 {sum(c['passed'] for c in checks)}/{len(checks)} 项动作准确",
          flush=True)
    return station


def run_subprocess_benchmarks(report: dict) -> None:
    """准入三的实测：独立子进程跑流式压测与笨法对照，避免参照路径污染 RSS。"""
    print("[3/3] 512x1024 双精度压测（独立子进程，内存口径干净）...", flush=True)
    env = dict(os.environ)
    env["PYTHONPATH"] = str(WORKSPACE) + os.pathsep + env.get("PYTHONPATH", "")
    env.setdefault("COREVEIN_TORCH_THREADS", "1")

    def _run(mod_args: list[str], out_name: str, timeout: int) -> dict:
        cmd = [sys.executable, "-m", "corevein.benchmark", *mod_args,
               "--out", str(ART / out_name)]
        print("      $ " + " ".join(cmd), flush=True)
        proc = subprocess.run(cmd, cwd=str(WORKSPACE), env=env,
                              capture_output=True, text=True, timeout=timeout)
        if proc.returncode not in (0, 2):  # 2 = 预算闸门未过（仍有报告）
            print(proc.stdout[-2000:], flush=True)
            print(proc.stderr[-3000:], flush=True)
            raise RuntimeError(f"压测子进程失败 rc={proc.returncode}")
        return json.loads((ART / out_name).read_text(encoding="utf-8"))

    stress = _run(["stress", "--repetitions", "3"], "stress_report.json", timeout=240)
    naive = _run(["naive"], "naive_report.json", timeout=300)
    report["stress"] = stress
    report["naive_expansion"] = naive
    print(f"      流式中位整幅 {stress['timing']['median_wall_ms']:.0f} ms "
          f"(前向 {stress['timing']['median_forward_ms']:.0f} / "
          f"融合 {stress['timing']['median_fusion_ms']:.0f})；"
          f"VmHWM 内存顶峰 {stress['memory']['rss_peak_vmhwm_mb']:.0f} MiB "
          f"(ru_maxrss {stress['memory']['rss_peak_ru_maxrss_mb']:.0f}，"
          f"含编排父进程继承高水位)", flush=True)
    print(f"      笨法 unfold {naive['unfold_columns_gib']:.2f} GiB / "
          f"VmHWM {naive['rss_peak_vmhwm_mb']:.0f} MiB", flush=True)

    # 切块/重叠/微批拉扯扫描（证据，不作为硬闸门；失败不影响主准入）
    try:
        sweep = _run(["sweep"], "tradeoff_report.json", timeout=300)
        report["tradeoff"] = sweep
        print("      拉扯扫描完成：")
        for r in sweep["rows"]:
            print(f"        T={r['tile']:>3} O={r['overlap']:>2} B={r['micro_batch']} "
                  f"tiles={r['n_tiles']:>3} wall={r['wall_ms']:>7.1f}ms "
                  f"fwd={r['forward_ms']:>7.1f} fuse={r['fusion_ms']:>5.2f}ms "
                  f"RSS={r['sampler_peak_rss_mb']:>6.1f}MiB", flush=True)
    except Exception as exc:  # noqa: BLE001
        report["tradeoff_error"] = repr(exc)
        print(f"      [warn] 拉扯扫描失败（不影响主闸门）: {exc}", flush=True)


def evaluate_gates(report: dict) -> dict:
    """汇总三处准入的硬闸门判定。"""
    nw = report["sliding_window_matrix"]
    lw = report["legacy_matrix"]
    prod = next(r for r in nw if r["name"] == "new_t128_o48_b1")
    multi = next(r for r in nw if r["name"] == "new_t128_o48_b4")
    worst_diff = max(r["max_abs_diff_vs_whole"] for r in nw)
    worst_ratio_diff = max(r["ratio_diff_vs_whole"] for r in nw)
    worst_seam_ratio = max(r["seam"]["seam_ratio_p99"] for r in nw)
    worst_seam_abs = max(r["seam"]["seam_p99_grad"] for r in nw)

    leg_b1 = next(r for r in lw if r["name"] == "legacy_b1_lastwrite_bnstat")
    leg_b4 = next(r for r in lw if r["name"] == "legacy_b4_lastwrite_bnstat")
    unnorm = next(r for r in lw if r["name"] == "unnorm_weight_b4")

    stress = report.get("stress", {})
    naive = report.get("naive_expansion", {})
    station_ok = report.get("station", {}).get("all_passed", False)
    demo = report.get("legacy_demonstration", {})

    gates = {
        "g1_single_microbatch_vs_whole": {
            "passed": prod["max_abs_diff_vs_whole"] <= C.MAX_PIXEL_DIFF_GATE
                      and prod["ratio_diff_vs_whole"] <= C.RATIO_DIFF_GATE,
            "max_pixel_diff": prod["max_abs_diff_vs_whole"],
            "ratio_diff": prod["ratio_diff_vs_whole"],
            "thresholds": {"max_pixel_diff": C.MAX_PIXEL_DIFF_GATE,
                           "ratio_diff": C.RATIO_DIFF_GATE}},
        "g2_multi_microbatch_vs_whole": {
            "passed": multi["max_abs_diff_vs_whole"] <= C.MAX_PIXEL_DIFF_GATE
                      and multi["ratio_diff_vs_whole"] <= C.RATIO_DIFF_GATE
                      and worst_diff <= C.MAX_PIXEL_DIFF_GATE,
            "worst_max_pixel_diff_all_configs": worst_diff,
            "worst_ratio_diff_all_configs": worst_ratio_diff,
            "thresholds": {"max_pixel_diff": C.MAX_PIXEL_DIFF_GATE,
                           "ratio_diff": C.RATIO_DIFF_GATE}},
        "g3_seam_smoothness": {
            "passed": worst_seam_ratio <= C.SEAM_RATIO_P99_GATE
                      and prod["jump_residual"]["jump_residual_max"] <= 1e-6,
            "new_worst_seam_ratio_p99": worst_seam_ratio,
            "new_prod_seam_p99_grad": prod["seam"]["seam_p99_grad"],
            "new_jump_residual_max": prod["jump_residual"]["jump_residual_max"],
            "legacy_b4_seam_ratio_p99": leg_b4["seam"]["seam_ratio_p99"],
            "legacy_b4_seam_p99_grad": leg_b4["seam"]["seam_p99_grad"],
            "legacy_b4_jump_residual_max": leg_b4["jump_residual"]["jump_residual_max"],
            "unnorm_seam_ratio_p99": unnorm["seam"]["seam_ratio_p99"],
            "threshold_seam_ratio_p99": C.SEAM_RATIO_P99_GATE},
        "g4_vein_ratio_accuracy": {
            "passed": prod["ratio_diff_vs_gt"] <= C.GT_RATIO_TOLERANCE
                      and prod["ratio_diff_vs_whole"] <= C.RATIO_DIFF_GATE,
            "pred_ratio": prod["ratio_tiled"], "gt_ratio": prod["ratio_gt"],
            "whole_ratio": prod["ratio_whole"],
            "diff_vs_gt": prod["ratio_diff_vs_gt"],
            "threshold_gt_tolerance": C.GT_RATIO_TOLERANCE},
        "g5_legacy_fault_empirically_demonstrated": {
            # 旧直拼必须在接缝线上留下显著人为台阶、整图级像素背离，且
            # 微批 1->4 会改变拼图；而新方案的接缝跳变残差为 0（舍入级）。
            "passed": (
                demo.get("legacy_b4_jump_residual_max", 0.0) > 0.1
                and demo.get("legacy_b1_jump_residual_max", 0.0) > 0.1
                and leg_b4["max_abs_diff_vs_whole"] > 0.5
                and demo.get("legacy_b1_vs_b4_map_maxdiff", 0.0) > 0.5
                and demo.get("new_b4_jump_residual_max", 1.0) <= 1e-6
                and demo.get("new_b1_vs_b4_map_maxdiff", 1.0) <= 1e-8
            ),
            "legacy_b1_maxdiff": leg_b1["max_abs_diff_vs_whole"],
            "legacy_b4_maxdiff": leg_b4["max_abs_diff_vs_whole"],
            "legacy_b1_ratio": leg_b1["ratio_legacy"],
            "legacy_b4_ratio": leg_b4["ratio_legacy"],
            "gt_ratio": leg_b4["ratio_gt"],
            "legacy_b4_underestimate_vs_gt": leg_b4["ratio_underestimate_vs_gt"],
            "legacy_b1_jump_residual_max": demo.get("legacy_b1_jump_residual_max"),
            "legacy_b4_jump_residual_max": demo.get("legacy_b4_jump_residual_max"),
            "legacy_b1_vs_b4_map_maxdiff": demo.get("legacy_b1_vs_b4_map_maxdiff"),
            "new_b1_vs_b4_map_maxdiff": demo.get("new_b1_vs_b4_map_maxdiff"),
        },
        "g6_station_logic_and_readonly_certs": {
            "passed": station_ok,
            "checks_total": len(report.get("station", {}).get("checks", [])),
            "checks_passed": sum(1 for c in report.get("station", {}).get("checks", []) if c["passed"]),
            "ledger_verified": report.get("station", {}).get("ledger_verified")},
        "g7_stress_memory_520mb": {
            "passed": bool(stress.get("memory", {}).get("memory_passed")),
            "vmhwm_peak_mb": stress.get("memory", {}).get("rss_peak_vmhwm_mb"),
            "sampler_peak_mb": stress.get("memory", {}).get("rss_peak_sampler_mb"),
            "ru_maxrss_mb_inherited_note": stress.get("memory", {}).get("rss_peak_ru_maxrss_mb"),
            "budget_mb": C.MEM_BUDGET_MB},
        "g8_stress_time_4_5s_with_phase_split": {
            "passed": bool(stress.get("timing", {}).get("time_passed")),
            "median_wall_ms": stress.get("timing", {}).get("median_wall_ms"),
            "median_forward_ms": stress.get("timing", {}).get("median_forward_ms"),
            "median_fusion_ms": stress.get("timing", {}).get("median_fusion_ms"),
            "budget_s": C.TIME_BUDGET_S},
        "g9_naive_whole_expansion_contrast": {
            "passed": bool(naive.get("exceeds_1_7gib")),
            "naive_rss_mb": naive.get("rss_peak_ru_maxrss_mb"),
            "naive_unfold_gib": naive.get("unfold_columns_gib")},
    }
    report["gates"] = gates
    report["passed"] = all(g["passed"] for g in gates.values())
    return gates


def write_markdown(report: dict) -> None:
    lines = ["# 岩心薄片无拼缝滑窗推算 —— 准入验收报告", "",
             f"生成时间（UTC）：{report['generated_at']}",
             f"模型代号：`{C.MODEL_CODE}`", "",
             "## 1. 滑窗 vs 整图直推（512×1024 float64）", "",
             "| 方案 | 块/重叠/微批 | 最大像元差 | 预测占比 | 整图占比 | GT占比 | 接缝R(p99) | 前向s | 融合s |",
             "|---|---|---|---|---|---|---|---|---|"]
    for r in report["sliding_window_matrix"]:
        lines.append(
            f"| {r['name']} | {r['tile']}/{r['overlap']}/B{r['micro_batch']} | "
            f"{r['max_abs_diff_vs_whole']:.2e} | {r['ratio_tiled']:.4f} | "
            f"{r['ratio_whole']:.4f} | {r['ratio_gt']:.4f} | "
            f"{r['seam']['seam_ratio_p99']:.3f} | {r['forward_s']:.3f} | {r['fusion_s']:.4f} |")
    lines += ["", "## 2. 旧法断层实证", "",
              "| 旧方案 | 微批 | 最大像元差 | 占比 | GT占比 | 低估量 | 接缝跳变残差Max | 接缝R(p99) | 接缝p99梯度 |",
              "|---|---|---|---|---|---|---|---|---|"]
    for r in report["legacy_matrix"]:
        lines.append(
            f"| {r['name']} | B{r['micro_batch']} | {r['max_abs_diff_vs_whole']:.3f} | "
            f"{r['ratio_legacy']:.4f} | {r['ratio_gt']:.4f} | "
            f"{r['ratio_underestimate_vs_gt']:+.4f} | "
            f"{r['jump_residual']['jump_residual_max']:.3f} | "
            f"{r['seam']['seam_ratio_p99']:.2f} | "
            f"{r['seam']['seam_p99_grad']:.4f} |")
    d = report.get("legacy_demonstration", {})
    lines += ["",
              f"- 微批敏感性：旧流水线 B1 vs B4 回拼最大像元差 "
              f"**{d.get('legacy_b1_vs_b4_map_maxdiff', 0):.3f}**；"
              f"新方案 B1 vs B4 为 {d.get('new_b1_vs_b4_map_maxdiff', 0):.2e}",
              f"- 新方案接缝跳变残差最大 "
              f"{d.get('new_b4_jump_residual_max', 0):.2e}（浮点舍入级，接缝丝滑）。"]
    s = report.get("stress", {})
    t = s.get("timing", {}); m = s.get("memory", {})
    lines += ["", "## 3. 512×1024 双精度流式压测（独立子进程）", "",
              f"- 切块 T={s.get('config',{}).get('tile_h')} 重叠 O={s.get('config',{}).get('overlap_h')} "
              f"微批 B={s.get('config',{}).get('micro_batch')}，块数 {s.get('config',{}).get('n_tiles')}",
              f"- 中位整幅 **{t.get('median_wall_ms',0):.0f} ms** "
              f"（前向 {t.get('median_forward_ms',0):.0f} ms / 边界融合 {t.get('median_fusion_ms',0):.1f} ms），"
              f"预算 {C.TIME_BUDGET_S*1000:.0f} ms",
              f"- 单核内存顶峰 **VmHWM {m.get('rss_peak_vmhwm_mb',0):.0f} MiB**，"
              f"预算 {C.MEM_BUDGET_MB:.0f} MiB；轮询采样峰值 {m.get('rss_peak_sampler_mb',0):.0f} MiB"
              f"（ru_maxrss {m.get('rss_peak_ru_maxrss_mb',0):.0f} MiB 为 fork 编排下继承父进程高水位的参考值）",
              f"- 对照笨法整图展开：unfold {report.get('naive_expansion',{}).get('unfold_columns_gib',0):.2f} GiB、"
              f"VmHWM {report.get('naive_expansion',{}).get('rss_peak_vmhwm_mb',0):.0f} MiB", "",
              "## 4. 取样封存台动作", ""]
    for c in report.get("station", {}).get("checks", []):
        lines.append(f"- [{'x' if c['passed'] else ' '}] {c['name']}：{c['detail']}")
    lines += ["", "## 5. 闸门判定", ""]
    for gid, g in report["gates"].items():
        lines.append(f"- [{'PASS' if g['passed'] else 'FAIL'}] **{gid}**")
    lines += ["", f"**总体：{'PASS ✅' if report['passed'] else 'FAIL ❌'}**", "",
              "证据文件：`artifacts/seam_comparison.png`、`artifacts/seam_profile.csv`、"
              "`artifacts/stress_report.json`、`artifacts/naive_report.json`。"]
    (ART / "acceptance_report.md").write_text("\n".join(lines), encoding="utf-8")


def main(argv: list[str] | None = None) -> int:
    t_start = time.perf_counter()
    ART.mkdir(parents=True, exist_ok=True)
    report: dict = {"generated_at": _now(), "version": "1.0.0",
                    "environment": {"python": sys.version.split()[0],
                                    "torch": torch.__version__,
                                    "numpy": np.__version__,
                                    "torch_threads": torch.get_num_threads()}}
    try:
        _section, ref_ratio = run_image_admission(report)
        stress_ratio = report["sliding_window_matrix"][0]["ratio_tiled"]
        run_station_admission(stress_ratio, report)
        run_subprocess_benchmarks(report)
        gates = evaluate_gates(report)
        report["elapsed_s"] = round(time.perf_counter() - t_start, 1)
        (ART / "acceptance_report.json").write_text(
            json.dumps(report, indent=2, ensure_ascii=False, default=str), encoding="utf-8")
        write_markdown(report)
        print("\n" + "=" * 78)
        print("准入闸门汇总")
        for gid, g in gates.items():
            print(f"  [{'PASS' if g['passed'] else 'FAIL'}] {gid}")
        print("=" * 78)
        print(f"总体结论：{'ALL PASS' if report['passed'] else 'HAS FAILURES'} "
              f"（总耗时 {report['elapsed_s']}s）")
        print(f"报告：{ART / 'acceptance_report.json'}")
        print(f"摘要：{ART / 'acceptance_report.md'}")
        return 0 if report["passed"] else 1
    except Exception as exc:
        import traceback
        traceback.print_exc()
        report["fatal_error"] = repr(exc)
        (ART / "acceptance_report.json").write_text(
            json.dumps(report, indent=2, ensure_ascii=False, default=str), encoding="utf-8")
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
