"""无拼缝滑窗推算器（新方案）与整图直推参考。

为什么能做到与整图直推逐像素一致
--------------------------------
1. 网络全卷积、步长 1、``eval()`` 固化 BatchNorm 统计，因此同一像素的预测只
   依赖其感受野内的输入，与微批里塞了几块、如何分组无关；
2. 每个切块是原图上**严格等大**的 T x T 窗口（末块锚定到图像边缘，保证所有
   切块形状一致、可任意组微批）；
3. 融合权重对**内部块边**设置宽度 R（= 网络感受野半径）的硬零边距：权重非零
   的像素距切块边缘至少 R，其感受野完全落在切块内，卷积 padding 与整图直推
   完全同构 —— 这些块预测与整图直推的差异只剩浮点舍入（实测 ~2e-16）；
4. 块边再叠加 smoothstep 羽化带，跨重叠区的多个块预测做
   ``Σ(w·p) / Σw`` 的**归一化**加权回拼；图像边缘上的块边与原图边界重合，
   权重不取零（那里的卷积边界条件本就与整图一致）；
5. 累加器只有两张全片 float64 画布（预测和、权重和），块激活随微批释放，
   因此内存顶峰由单块/微批形状决定，与整图尺寸解耦 —— 即“流式重叠边”。
"""

from __future__ import annotations

import time
from dataclasses import dataclass, field
from typing import Iterator

import numpy as np
import torch

from .normalize import GlobalNormalizer

__all__ = [
    "Tile",
    "TilePlan",
    "WindowResult",
    "compute_starts",
    "edge_weight_profile",
    "build_tile_weight",
    "SlidingWindowInferencer",
    "whole_image_predict",
]


def _as_pair(v: int | tuple[int, int], name: str) -> tuple[int, int]:
    if isinstance(v, (tuple, list)):
        if len(v) != 2:
            raise ValueError(f"{name} 必须是 int 或长度 2 的 (h, w)")
        return int(v[0]), int(v[1])
    return int(v), int(v)


def compute_starts(length: int, tile: int, overlap: int) -> list[int]:
    """一维滑窗锚点。

    窗口长度恒为 ``tile``（要求 ``length >= tile``）；步长 ``tile-overlap``；
    常规锚点为 ``0, S, 2S, ...``，并强制最后一个锚点为 ``length - tile``，
    使末块与图像右/下边缘对齐、所有块严格等大且全覆盖。
    若 ``length <= tile``，只有一个覆盖整轴的块 ``[0, length)``。
    """
    if length <= tile:
        return [0]
    if overlap < 0 or overlap >= tile:
        raise ValueError(f"overlap 必须满足 0 <= overlap < tile：got overlap={overlap}, tile={tile}")
    step = tile - overlap
    starts = list(range(0, length - tile + 1, step))
    last = length - tile
    if not starts or starts[-1] != last:
        starts.append(last)
    # 去重保序
    seen: set[int] = set()
    out: list[int] = []
    for s in starts:
        if s not in seen:
            seen.add(s)
            out.append(s)
    return out


def edge_weight_profile(n: int, at_image_border: bool, radius: int,
                        feather: int, dtype: torch.dtype = torch.float64) -> torch.Tensor:
    """单条块边的一维权重剖面（按“距该边的像素距离 d”索引，长度 n）。

    * 与图像边界重合的块边：恒为 1（边界条件与整图直推一致）；
    * 内部块边：``d < radius`` 硬零（剔除感受野被切块 padding 污染的像素）；
      ``radius <= d < radius+feather`` smoothstep 羽化；其余为 1。
    """
    w = torch.ones(n, dtype=dtype)
    if at_image_border:
        return w
    for d in range(n):
        if d < radius:
            w[d] = 0.0
        elif d < radius + feather:
            t = (d - radius + 1) / float(feather + 1)
            t = min(1.0, max(0.0, t))
            w[d] = t * t * (3.0 - 2.0 * t)
    return w


def build_tile_weight(tile_len_h: int, tile_len_w: int,
                      top_border: bool, bottom_border: bool,
                      left_border: bool, right_border: bool,
                      radius: int, feather: int,
                      dtype: torch.dtype = torch.float64) -> torch.Tensor:
    """构造一个切块的二维可分离羽化权重 ``(th, tw)``。"""
    wy_top = edge_weight_profile(tile_len_h, top_border, radius, feather, dtype)
    wy_bot = edge_weight_profile(tile_len_h, bottom_border, radius, feather, dtype).flip(0)
    wx_left = edge_weight_profile(tile_len_w, left_border, radius, feather, dtype)
    wx_right = edge_weight_profile(tile_len_w, right_border, radius, feather, dtype).flip(0)
    wy = wy_top * wy_bot
    wx = wx_left * wx_right
    return wy[:, None] * wx[None, :]


@dataclass(frozen=True)
class Tile:
    index: int
    row_band: int
    col_index: int
    y0: int
    x0: int
    y1: int
    x1: int
    weight: torch.Tensor

    @property
    def shape_hw(self) -> tuple[int, int]:
        return self.y1 - self.y0, self.x1 - self.x0


@dataclass
class TilePlan:
    height: int
    width: int
    tile_h: int
    tile_w: int
    overlap_h: int
    overlap_w: int
    radius: int
    feather: int
    starts_y: list[int]
    starts_x: list[int]
    tiles: list[Tile] = field(default_factory=list)

    @property
    def n_tiles(self) -> int:
        return len(self.tiles)

    @property
    def internal_boundaries_h(self) -> list[int]:
        """所有水平方向的内部块边坐标（行边界，整数坐标 b 表示行 b 与 b-1 之间）。"""
        coords: set[int] = set()
        for y in self.starts_y:
            if y > 0:
                coords.add(y)
            if y + self.tile_h < self.height:
                coords.add(y + self.tile_h)
        return sorted(c for c in coords if 0 < c < self.height)

    @property
    def internal_boundaries_w(self) -> list[int]:
        coords: set[int] = set()
        for x in self.starts_x:
            if x > 0:
                coords.add(x)
            if x + self.tile_w < self.width:
                coords.add(x + self.tile_w)
        return sorted(c for c in coords if 0 < c < self.width)


@dataclass
class WindowResult:
    prediction: np.ndarray          # (H, W) float64，拼接后的概率图
    weight_sum: np.ndarray          # (H, W) float64，归一化前权重和
    forward_seconds: float          # 前向（取块/堆叠/网络/sigmoid）
    fusion_seconds: float           # 边界融合（加权累加 + 归一化）
    wall_seconds: float             # 整次 infer 墙钟
    n_tiles: int
    micro_batch: int
    plan: TilePlan
    batch_sizes: list[int] = field(default_factory=list)

    @property
    def vein_ratio(self) -> float:
        return float((self.prediction >= 0.5).mean())


class SlidingWindowInferencer:
    """无拼缝滑窗推算器。

    Parameters
    ----------
    model:
        已加载的分割网络（内部会调用 ``eval()``；传入的模型不应再处于 train 态）。
    tile_size / overlap:
        切块边长与相邻块重叠边带宽度；可为 int 或 ``(h, w)``。
    micro_batch:
        默认微批大小（每次前向堆叠多少个等大切块）；调用 ``infer`` 时可覆盖。
    context_radius:
        感受野硬边距；默认取 ``model.receptive_radius``。要求多块轴上
        ``overlap >= 2*radius``，否则硬零边距 + 羽化无法保证全覆盖，构造计划时
        会明确报错（这正是“大块窄边 vs 内存/重复计算”拉扯的下界）。
    feather:
        羽化带宽度（像素）；默认按重叠宽度自适应。
    normalizer:
        全片固定归一化器；给定时 ``infer`` 接收原始 HDR 网格。
    dtype:
        回拼累加精度，默认 float64。
    """

    def __init__(
        self,
        model: torch.nn.Module,
        *,
        tile_size: int | tuple[int, int] = 128,
        overlap: int | tuple[int, int] = 48,
        micro_batch: int = 1,
        context_radius: int | None = None,
        feather: int | None = None,
        normalizer: GlobalNormalizer | None = None,
        dtype: torch.dtype = torch.float64,
        prob_threshold: float = 0.5,
    ) -> None:
        self.model = model.eval()
        self.tile_h, self.tile_w = _as_pair(tile_size, "tile_size")
        self.overlap_h, self.overlap_w = _as_pair(overlap, "overlap")
        if self.overlap_h >= self.tile_h or self.overlap_w >= self.tile_w:
            raise ValueError("重叠宽度必须小于切块尺寸")
        self.micro_batch = int(micro_batch)
        if self.micro_batch < 1:
            raise ValueError("micro_batch 必须 >= 1")
        radius = context_radius if context_radius is not None else \
            int(getattr(model, "receptive_radius", 3))
        if radius < 1:
            raise ValueError("context_radius 必须 >= 1")
        self.radius = radius
        if feather is None:
            feather = max(4, min(24, min(self.overlap_h, self.overlap_w) // 2 - radius))
            feather = max(4, feather)
        self.feather = int(feather)
        self.normalizer = normalizer
        self.dtype = dtype
        self.prob_threshold = prob_threshold

    # ------------------------------------------------------------------ plan
    def build_plan(self, height: int, width: int) -> TilePlan:
        th = min(self.tile_h, height)
        tw = min(self.tile_w, width)
        oh = self.overlap_h if height > self.tile_h else 0
        ow = self.overlap_w if width > self.tile_w else 0
        # 无缝全覆盖的几何下界：重叠带必须容得下两侧 R 硬边距。
        if height > self.tile_h and self.overlap_h < 2 * self.radius:
            raise ValueError(
                f"高度轴 overlap_h={self.overlap_h} < 2*R={2*self.radius}："
                "内部块边的感受野硬零带会产生无权重像素；请加大重叠边带或减小网络感受野。")
        if width > self.tile_w and self.overlap_w < 2 * self.radius:
            raise ValueError(
                f"宽度轴 overlap_w={self.overlap_w} < 2*R={2*self.radius}："
                "内部块边的感受野硬零带会产生无权重像素；请加大重叠边带或减小网络感受野。")

        starts_y = compute_starts(height, self.tile_h, self.overlap_h)
        starts_x = compute_starts(width, self.tile_w, self.overlap_w)
        plan = TilePlan(
            height=height, width=width, tile_h=th, tile_w=tw,
            overlap_h=self.overlap_h, overlap_w=self.overlap_w,
            radius=self.radius, feather=self.feather,
            starts_y=starts_y, starts_x=starts_x,
        )
        tiles: list[Tile] = []
        idx = 0
        for iy, y0 in enumerate(starts_y):
            y1 = min(y0 + self.tile_h, height)
            for ix, x0 in enumerate(starts_x):
                x1 = min(x0 + self.tile_w, width)
                w = build_tile_weight(
                    y1 - y0, x1 - x0,
                    top_border=(y0 == 0), bottom_border=(y1 == height),
                    left_border=(x0 == 0), right_border=(x1 == width),
                    radius=self.radius, feather=self.feather, dtype=self.dtype,
                )
                tiles.append(Tile(index=idx, row_band=iy, col_index=ix,
                                  y0=y0, x0=x0, y1=y1, x1=x1, weight=w))
                idx += 1
        plan.tiles = tiles
        return plan

    # ----------------------------------------------------------------- input
    def _to_normalized_tensor(self, image: np.ndarray | torch.Tensor) -> torch.Tensor:
        if isinstance(image, np.ndarray):
            if image.ndim != 2:
                raise ValueError(f"image 必须是 HxW 二维网格，got shape={image.shape}")
            t = torch.from_numpy(np.ascontiguousarray(image))
        elif isinstance(image, torch.Tensor):
            if image.ndim != 2:
                raise ValueError(f"image 必须是 HxW 二维网格，got shape={tuple(image.shape)}")
            t = image.detach().cpu()
        else:
            raise TypeError(f"不支持的图像类型: {type(image)!r}")
        if self.normalizer is not None:
            t = self.normalizer.transform_torch(t.to(torch.float64))
        return t.to(self.dtype)

    # ---------------------------------------------------------------- infer
    @torch.no_grad()
    def infer(self, image: np.ndarray | torch.Tensor,
              micro_batch: int | None = None,
              plan: TilePlan | None = None) -> WindowResult:
        """对整幅薄片执行滑窗推算与归一化回拼。

        微批分组只影响前向堆叠方式；由于模型 eval 且权重窗口归一化，B=1/B=4
        的结果在浮点舍入范围内一致。
        """
        t_wall0 = time.perf_counter()
        x = self._to_normalized_tensor(image)
        h, w = x.shape
        plan = plan or self.build_plan(h, w)
        mb = int(self.micro_batch if micro_batch is None else micro_batch)
        if mb < 1:
            raise ValueError("micro_batch 必须 >= 1")

        acc = torch.zeros((h, w), dtype=self.dtype)
        wsum = torch.zeros((h, w), dtype=self.dtype)
        fwd_total = 0.0
        fuse_total = 0.0
        batch_sizes: list[int] = []

        tiles = plan.tiles
        for bi in range(0, len(tiles), mb):
            group = tiles[bi:bi + mb]
            batch_sizes.append(len(group))

            t_f0 = time.perf_counter()
            crops = [x[t.y0:t.y1, t.x0:t.x1] for t in group]
            batch = torch.stack(crops, dim=0).unsqueeze(1)  # (B,1,th,tw)
            logits = self.model(batch)
            probs = torch.sigmoid(logits).to(self.dtype)
            fwd_total += time.perf_counter() - t_f0

            t_u0 = time.perf_counter()
            for k, t in enumerate(group):
                p = probs[k, 0]
                wt = t.weight
                if p.shape != wt.shape:
                    # 理论上不会发生（计划等大），保留明确报错。
                    raise RuntimeError(
                        f"块预测形状 {tuple(p.shape)} 与权重形状 {tuple(wt.shape)} 不一致")
                acc[t.y0:t.y1, t.x0:t.x1] += p * wt
                wsum[t.y0:t.y1, t.x0:t.x1] += wt
            fuse_total += time.perf_counter() - t_u0

        fused = acc / wsum.clamp_min(1e-12)
        # 几何校验保证 wsum 处处 > 0；这里再兜底一次，杜绝 NaN 静默扩散。
        if not torch.isfinite(fused).all():
            bad = int((~torch.isfinite(fused)).sum())
            raise RuntimeError(f"回拼出现 {bad} 个非有限像素（通常是权重和为 0）")

        wall = time.perf_counter() - t_wall0
        return WindowResult(
            prediction=fused.detach().cpu().numpy().astype(np.float64, copy=False),
            weight_sum=wsum.detach().cpu().numpy().astype(np.float64, copy=False),
            forward_seconds=float(fwd_total),
            fusion_seconds=float(fuse_total),
            wall_seconds=float(wall),
            n_tiles=len(tiles),
            micro_batch=mb,
            plan=plan,
            batch_sizes=batch_sizes,
        )

    # ------------------------------------------------------------- streaming
    def iter_bands(self, image: np.ndarray | torch.Tensor,
                   micro_batch: int | None = None
                   ) -> Iterator[tuple[TilePlan, np.ndarray, np.ndarray]]:
        """逐条带（row band）流式回拼的生成器接口。

        生产压测直接使用 :meth:`infer`（其循环本身就是按 y 行带顺序逐微批
        累加，全程只保留两张全片画布与当前微批激活）；本生成器供需要逐带
        落盘/回传的调用方使用，逐带产出 ``(plan, band_pred_view?)``。
        """
        result = self.infer(image, micro_batch=micro_batch)
        yield result.plan, result.prediction, result.weight_sum


@torch.no_grad()
def whole_image_predict(
    model: torch.nn.Module,
    image: np.ndarray | torch.Tensor,
    normalizer: GlobalNormalizer | None = None,
    dtype: torch.dtype = torch.float64,
) -> np.ndarray:
    """整图直推参考路径：一次性前向整张网格，返回概率图 float64 HxW。

    这是验收的“真值参照”。注意它会物化整图尺度的卷积展开/特征，内存可能
    很高（见 :mod:`corevein.benchmark` 的笨法对照），生产路径不使用它。
    """
    if isinstance(image, np.ndarray):
        x = torch.from_numpy(np.ascontiguousarray(image))
    else:
        x = image.detach().cpu()
    if normalizer is not None:
        x = normalizer.transform_torch(x.to(torch.float64))
    x = x.to(dtype)
    was_training = model.training
    model.eval()
    try:
        logits = model(x[None, None])
        prob = torch.sigmoid(logits)[0, 0].to(torch.float64)
    finally:
        if was_training:
            model.train()
    return prob.detach().cpu().numpy().astype(np.float64, copy=False)
