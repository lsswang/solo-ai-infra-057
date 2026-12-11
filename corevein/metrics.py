"""验收指标：像元差、接缝平滑度、矿脉占比，以及内存/计时仪表。"""

from __future__ import annotations

import os
import threading
import time
from dataclasses import dataclass

import numpy as np

__all__ = [
    "max_abs_diff",
    "mean_abs_diff",
    "vein_ratio",
    "seam_metrics",
    "seam_cross_gradient_profile",
    "seam_jump_residual",
    "MemorySampler",
    "measure_rss_mb",
    "read_rss_mb",
    "read_vm_hwm_mb",
    "ms",
]


def max_abs_diff(a: np.ndarray, b: np.ndarray) -> float:
    a = np.asarray(a, dtype=np.float64)
    b = np.asarray(b, dtype=np.float64)
    if a.shape != b.shape:
        raise ValueError(f"形状不一致: {a.shape} vs {b.shape}")
    return float(np.max(np.abs(a - b))) if a.size else 0.0


def mean_abs_diff(a: np.ndarray, b: np.ndarray) -> float:
    a = np.asarray(a, dtype=np.float64)
    b = np.asarray(b, dtype=np.float64)
    return float(np.mean(np.abs(a - b))) if a.size else 0.0


def vein_ratio(probability: np.ndarray, threshold: float = 0.5) -> float:
    """概率图二值化后的矿脉占比。"""
    p = np.asarray(probability, dtype=np.float64)
    return float(np.mean(p >= threshold))


def _interior_gradient(p: np.ndarray, boundaries_h: list[int],
                       boundaries_w: list[int], exclude: int = 2) -> tuple[np.ndarray, np.ndarray]:
    """收集远离所有接缝线的内部相邻梯度（作为自然纹理基线）。"""
    h, w = p.shape
    bad_rows = np.zeros(h, dtype=bool)
    for b in boundaries_h:
        bad_rows[max(0, b - exclude):min(h, b + exclude + 1)] = True
    bad_cols = np.zeros(w, dtype=bool)
    for b in boundaries_w:
        bad_cols[max(0, b - exclude):min(w, b + exclude + 1)] = True

    # 水平相邻梯度 |p[r+1,c]-p[r,c]|：行对 (r, r+1)，两端行都要远离接缝行
    row_pair_ok = ~(bad_rows[:-1] | bad_rows[1:])
    gv = np.abs(np.diff(p, axis=0))  # (H-1, W)
    gv = gv[row_pair_ok, :]
    # 垂直相邻梯度 |p[r,c+1]-p[r,c]|：列对
    col_pair_ok = ~(bad_cols[:-1] | bad_cols[1:])
    gh = np.abs(np.diff(p, axis=1))  # (H, W-1)
    gh = gh[:, col_pair_ok]
    return gv.ravel(), gh.ravel()


def seam_metrics(prediction: np.ndarray,
                 boundaries_h: list[int],
                 boundaries_w: list[int],
                 eps: float = 1e-12) -> dict:
    """接缝平滑度指标。

    对每条计划块边统计**跨线梯度** ``|p[b]-p[b-1]|``（竖直块边同理），并与
    远离块边的内部相邻梯度分布对比。真正的拼缝台阶会让接缝线处梯度的中位/
    高分位相对内部基线显著抬升；无拼缝方案的比值应接近 1。

    返回的关键字段：
    * ``seam_median_grad`` / ``seam_p99_grad`` / ``seam_max_grad``：接缝跨线梯度；
    * ``interior_median_grad`` / ``interior_p99_grad``：内部基线；
    * ``seam_ratio_median`` / ``seam_ratio_p99``：相对抬升倍数（核心判据）；
    * ``seam_second_diff_max``：接缝线上二阶差分最大值（曲率突变）。
    """
    p = np.asarray(prediction, dtype=np.float64)
    h, w = p.shape
    seam_grads: list[np.ndarray] = []
    seam_second: list[float] = []
    for b in boundaries_h:
        if 1 <= b < h:
            seam_grads.append(np.abs(p[b, :] - p[b - 1, :]))
            if 2 <= b < h - 1:
                seam_second.append(np.abs(p[b + 1, :] - 2.0 * p[b, :] + p[b - 1, :]).max())
    for b in boundaries_w:
        if 1 <= b < w:
            seam_grads.append(np.abs(p[:, b] - p[:, b - 1]))
            if 2 <= b < w - 1:
                seam_second.append(np.abs(p[:, b + 1] - 2.0 * p[:, b] + p[:, b - 1]).max())

    if not seam_grads:
        return {
            "seam_median_grad": 0.0, "seam_p99_grad": 0.0, "seam_max_grad": 0.0,
            "interior_median_grad": 0.0, "interior_p99_grad": 0.0,
            "seam_ratio_median": 1.0, "seam_ratio_p99": 1.0,
            "seam_second_diff_max": 0.0, "n_seam_lines": 0,
        }

    seam_all = np.concatenate(seam_grads)
    gv, gh = _interior_gradient(p, boundaries_h, boundaries_w)
    interior = np.concatenate([gv, gh]) if (gv.size or gh.size) else seam_all

    seam_med = float(np.median(seam_all))
    seam_p99 = float(np.percentile(seam_all, 99.0))
    seam_max = float(seam_all.max())
    int_med = float(np.median(interior))
    int_p99 = float(np.percentile(interior, 99.0))
    return {
        "seam_median_grad": seam_med,
        "seam_p99_grad": seam_p99,
        "seam_max_grad": seam_max,
        "interior_median_grad": int_med,
        "interior_p99_grad": int_p99,
        "seam_ratio_median": float((seam_med + eps) / (int_med + eps)),
        "seam_ratio_p99": float((seam_p99 + eps) / (int_p99 + eps)),
        "seam_second_diff_max": float(max(seam_second)) if seam_second else 0.0,
        "n_seam_lines": len(boundaries_h) + len(boundaries_w),
    }


def seam_cross_gradient_profile(prediction: np.ndarray, boundary: int,
                               axis: str = "h") -> np.ndarray:
    """取一条接缝线的逐像素跨线梯度剖面（供 CSV/可视化实证）。

    axis="h"：水平块边（行边界 ``boundary``，沿列展开）；
    axis="v"：竖直块边（列边界，沿行展开）。
    """
    p = np.asarray(prediction, dtype=np.float64)
    if axis == "h":
        return np.abs(p[boundary, :] - p[boundary - 1, :])
    return np.abs(p[:, boundary] - p[:, boundary - 1])


def seam_jump_residual(prediction: np.ndarray, reference: np.ndarray,
                       boundaries_h: list[int], boundaries_w: list[int]) -> dict:
    """以整图直推为参照，量化接缝线处“人为台阶”的幅度。

    对每条块边计算**有符号跨线跳变** ``Δp = p[b] - p[b-1]``，与参照图同位置
    的 ``Δref`` 相减：正确的无拼缝方案在块边处与整图直推逐像素一致，残差
    仅为浮点舍入（~1e-15）；旧直拼的后写边界会凭空制造亮暗台阶，残差可达
    0.1~1.0。这是比“接缝线梯度绝对值”更干净的断层实证指标（天然剔除了
    矿脉边界恰好落在接缝线上的自然梯度）。
    """
    p = np.asarray(prediction, dtype=np.float64)
    r = np.asarray(reference, dtype=np.float64)
    h, w = p.shape
    residuals: list[np.ndarray] = []
    for b in boundaries_h:
        if 1 <= b < h:
            residuals.append((p[b, :] - p[b - 1, :]) - (r[b, :] - r[b - 1, :]))
    for b in boundaries_w:
        if 1 <= b < w:
            residuals.append((p[:, b] - p[:, b - 1]) - (r[:, b] - r[:, b - 1]))
    if not residuals:
        return {"jump_residual_max": 0.0, "jump_residual_p99": 0.0,
                "jump_residual_mean_abs": 0.0}
    allr = np.concatenate(residuals)
    absr = np.abs(allr)
    return {
        "jump_residual_max": float(absr.max()),
        "jump_residual_p99": float(np.percentile(absr, 99.0)),
        "jump_residual_mean_abs": float(absr.mean()),
    }


def read_rss_mb() -> float:
    """读取当前进程 VmRSS（MiB），Linux /proc 实现；其他平台返回 0。"""
    try:
        with open("/proc/self/status", "r", encoding="ascii") as f:
            for line in f:
                if line.startswith("VmRSS:"):
                    return float(line.split()[1]) / 1024.0
    except OSError:
        pass
    return 0.0


def read_vm_hwm_mb() -> float:
    """读取当前进程镜像的历史峰值常驻内存 VmHWM（MiB）。

    与 ``ru_maxrss`` 不同，``VmHWM`` 来自当前 mm，在 ``execve`` 后重置，
    因此当本进程是被一个跑过重负载的父进程 fork+exec 拉起时（例如验收脚本
    先跑整图直推再以子进程压测），``ru_maxrss`` 会继承父进程 exec 前的
    高水位而虚高，``VmHWM`` 只统计子进程自身镜像 —— 这才是流式方案的
    真实单核内存顶峰。
    """
    try:
        with open("/proc/self/status", "r", encoding="ascii") as f:
            for line in f:
                if line.startswith("VmHWM:"):
                    return float(line.split()[1]) / 1024.0
    except OSError:
        pass
    return 0.0


def measure_rss_mb() -> float:
    """进程历史峰值 RSS（MiB）：优先 ``ru_maxrss``（Linux 单位 KB）。"""
    try:
        import resource
        return float(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss) / 1024.0
    except Exception:  # pragma: no cover - 非 POSIX
        return read_rss_mb()


@dataclass
class MemorySampler:
    """后台线程高频采样 VmRSS，记录运行区间峰值（MiB）。"""

    interval_s: float = 0.002
    peak_mb: float = 0.0
    samples: int = 0
    _stop: threading.Event | None = None
    _thread: threading.Thread | None = None

    def __enter__(self) -> "MemorySampler":
        self._stop = threading.Event()
        self.peak_mb = read_rss_mb()

        def _loop() -> None:
            while not self._stop.is_set():
                rss = read_rss_mb()
                if rss > self.peak_mb:
                    self.peak_mb = rss
                self.samples += 1
                self._stop.wait(self.interval_s)

        self._thread = threading.Thread(target=_loop, name="rss-sampler", daemon=True)
        self._thread.start()
        return self

    def __exit__(self, exc_type, exc, tb) -> None:
        if self._stop is not None:
            self._stop.set()
        if self._thread is not None:
            self._thread.join(timeout=1.0)
        # 退出前再读一次，捕捉线程间隔外的尖峰
        self.peak_mb = max(self.peak_mb, read_rss_mb())


def ms(seconds: float) -> float:
    """秒 -> 毫秒。"""
    return seconds * 1000.0
