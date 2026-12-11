"""旧代码故障路径的忠实复刻，用于实证接缝断层与占比低估。

旧流水线的两个病根（与新方案一一对照）：

1. **动态批统计飘移**：卷积网的 BatchNorm 留在 ``train()`` 态，每个微批用
   当前批的均值/方差归一化。微批 B=1 时每块按自身统计归一化（块间亮度/
   对比度各自为政）；B=4 时四块共享批统计，分组一变输出就变 —— 正是
   “微批从一调成四，接缝处冒出亮暗断层”。
2. **重叠区后写盖前写**：切块按行主序逐个写入同一张画布，重叠带没有任何
   权重融合，后写的块边缘（还带着切块 padding 边界效应与 BN 飘移）直接
   覆盖前写内容，块界线上出现亮暗台阶；矿脉占比因此被系统性算低。

另外提供 :class:`UnnormalizedWeightStitcher` 复刻“加了权重却忘记除以权重和”
的第三种典型错法（边带权重未归一），作为对照证据。
"""

from __future__ import annotations

import copy
import time
from dataclasses import dataclass, field

import numpy as np
import torch

from .normalize import GlobalNormalizer
from .windowing import compute_starts, build_tile_weight, _as_pair

__all__ = ["LegacyResult", "LegacyDirectStitcher", "UnnormalizedWeightStitcher"]


@dataclass
class LegacyResult:
    prediction: np.ndarray
    forward_seconds: float
    stitch_seconds: float
    wall_seconds: float
    n_tiles: int
    micro_batch: int
    bn_train_mode: bool
    boundaries_h: list[int] = field(default_factory=list)
    boundaries_w: list[int] = field(default_factory=list)


class _BaseStitcher:
    def __init__(self, model: torch.nn.Module, *,
                 tile_size: int | tuple[int, int] = 128,
                 overlap: int | tuple[int, int] = 48,
                 micro_batch: int = 1,
                 normalizer: GlobalNormalizer | None = None,
                 clone_model: bool = True) -> None:
        self.model = copy.deepcopy(model) if clone_model else model
        self.tile_h, self.tile_w = _as_pair(tile_size, "tile_size")
        self.overlap_h, self.overlap_w = _as_pair(overlap, "overlap")
        self.micro_batch = int(micro_batch)
        self.normalizer = normalizer

    def _prepare(self, image: np.ndarray | torch.Tensor) -> torch.Tensor:
        if isinstance(image, np.ndarray):
            t = torch.from_numpy(np.ascontiguousarray(image))
        else:
            t = image.detach().cpu()
        if self.normalizer is not None:
            t = self.normalizer.transform_torch(t.to(torch.float64))
        return t.to(torch.float64)

    def _grid(self, h: int, w: int):
        th = min(self.tile_h, h)
        tw = min(self.tile_w, w)
        ys = compute_starts(h, self.tile_h, self.overlap_h) if h > self.tile_h else [0]
        xs = compute_starts(w, self.tile_w, self.overlap_w) if w > self.tile_w else [0]
        tiles = [(iy, y0, y1, ix, x0, x1)
                 for iy, y0 in enumerate(ys)
                 for ix, x0 in enumerate(xs)
                 for y1 in [min(y0 + self.tile_h, h)]
                 for x1 in [min(x0 + self.tile_w, w)]]
        bounds_h = sorted({c for y in ys for c in ([y] if y > 0 else []) +
                          ([y + self.tile_h] if y + self.tile_h < h else [])
                          if 0 < c < h})
        bounds_w = sorted({c for x in xs for c in ([x] if x > 0 else []) +
                           ([x + self.tile_w] if x + self.tile_w < w else [])
                           if 0 < c < w})
        return th, tw, ys, xs, tiles, bounds_h, bounds_w


class LegacyDirectStitcher(_BaseStitcher):
    """旧微批直拼：train 态 BN + 重叠区后写盖前写（无权重）。"""

    def infer(self, image: np.ndarray | torch.Tensor,
              micro_batch: int | None = None) -> LegacyResult:
        t_wall = time.perf_counter()
        x = self._prepare(image)
        h, w = x.shape
        _, _, _, _, tiles, bounds_h, bounds_w = self._grid(h, w)
        mb = int(self.micro_batch if micro_batch is None else micro_batch)

        # 关键病根 1：BatchNorm 保持 train 态，批统计随微批构成漂移。
        self.model.train()
        canvas = torch.zeros((h, w), dtype=torch.float64)
        fwd_total = 0.0
        write_total = 0.0

        with torch.no_grad():
            for bi in range(0, len(tiles), mb):
                group = tiles[bi:bi + mb]
                t0 = time.perf_counter()
                batch = torch.stack(
                    [x[y0:y1, x0:x1] for (_, y0, y1, _, x0, x1) in group], dim=0
                ).unsqueeze(1)
                logits = self.model(batch)
                probs = torch.sigmoid(logits).to(torch.float64)
                fwd_total += time.perf_counter() - t0

                t1 = time.perf_counter()
                for k, (_, y0, y1, _, x0, x1) in enumerate(group):
                    # 关键病根 2：直接覆盖，重叠区后写盖前写，无融合归一化。
                    canvas[y0:y1, x0:x1] = probs[k, 0]
                write_total += time.perf_counter() - t1

        return LegacyResult(
            prediction=canvas.numpy().astype(np.float64, copy=False),
            forward_seconds=float(fwd_total),
            stitch_seconds=float(write_total),
            wall_seconds=float(time.perf_counter() - t_wall),
            n_tiles=len(tiles),
            micro_batch=mb,
            bn_train_mode=True,
            boundaries_h=bounds_h,
            boundaries_w=bounds_w,
        )


class UnnormalizedWeightStitcher(_BaseStitcher):
    """对照错法：eval 模型 + 羽化权重，但只做 ``Σ(w·p)``，不除以 ``Σw``。

    权重在块内 <1 的羽化带与重叠区会让回拼亮度随覆盖块数变化，产生与接缝
    同位置的亮暗带；新方案的归一化除法正是根除该错层的关键。
    """

    def __init__(self, *args, radius: int | None = None, feather: int = 12, **kwargs):
        super().__init__(*args, **kwargs)
        self.radius = int(radius or getattr(self.model, "receptive_radius", 3))
        self.feather = int(feather)

    def infer(self, image: np.ndarray | torch.Tensor,
              micro_batch: int | None = None) -> LegacyResult:
        t_wall = time.perf_counter()
        x = self._prepare(image)
        h, w = x.shape
        _, _, ys, xs, tiles, bounds_h, bounds_w = self._grid(h, w)
        mb = int(self.micro_batch if micro_batch is None else micro_batch)
        self.model.eval()  # 这一路没有 BN 漂移，专门隔离“权重未归一”

        acc = torch.zeros((h, w), dtype=torch.float64)
        fwd_total = 0.0
        fuse_total = 0.0
        with torch.no_grad():
            for bi in range(0, len(tiles), mb):
                group = tiles[bi:bi + mb]
                t0 = time.perf_counter()
                batch = torch.stack(
                    [x[y0:y1, x0:x1] for (_, y0, y1, _, x0, x1) in group], dim=0
                ).unsqueeze(1)
                probs = torch.sigmoid(self.model(batch)).to(torch.float64)
                fwd_total += time.perf_counter() - t0
                t1 = time.perf_counter()
                for k, (iy, y0, y1, ix, x0, x1) in enumerate(group):
                    wt = build_tile_weight(
                        y1 - y0, x1 - x0,
                        top_border=(y0 == 0), bottom_border=(y1 == h),
                        left_border=(x0 == 0), right_border=(x1 == w),
                        radius=self.radius, feather=self.feather,
                    )
                    acc[y0:y1, x0:x1] += probs[k, 0] * wt  # 故意不除权重和
                fuse_total += time.perf_counter() - t1
        return LegacyResult(
            prediction=acc.numpy().astype(np.float64, copy=False),
            forward_seconds=float(fwd_total),
            stitch_seconds=float(fuse_total),
            wall_seconds=float(time.perf_counter() - t_wall),
            n_tiles=len(tiles),
            micro_batch=mb,
            bn_train_mode=False,
            boundaries_h=bounds_h,
            boundaries_w=bounds_w,
        )
