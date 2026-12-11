"""全片固定的稳健归一化。

关键纪律：归一化常数只能来自**整幅薄片的一次性标定**，然后对整图直推和每个
滑窗切块使用同一份常数。绝不允许按块/按微批重新统计 —— 那正是旧代码“微批
统计飘移”的同源错误。

对高动态网格先做 ``log1p`` 压缩亮端，再用中位数 + 稳健标准差（IQR/1.349）
标准化，结果以 float64 保持。
"""

from __future__ import annotations

import json
from dataclasses import dataclass, asdict
from pathlib import Path

import numpy as np
import torch

__all__ = ["GlobalNormalizer", "fit_normalizer", "normalizer_from_meta"]


@dataclass(frozen=True)
class GlobalNormalizer:
    """不可变的全局归一化参数。"""

    center: float = 0.0
    scale: float = 1.0
    log_transform: bool = True
    eps: float = 1e-6

    def _pre(self, x: np.ndarray | torch.Tensor) -> np.ndarray | torch.Tensor:
        if self.log_transform:
            return torch.log1p(torch.clamp(x, min=0.0)) if isinstance(x, torch.Tensor) \
                else np.log1p(np.maximum(x, 0.0))
        return x

    def transform_np(self, x: np.ndarray) -> np.ndarray:
        z = self._pre(x)
        return ((z - self.center) / max(self.scale, self.eps)).astype(np.float64)

    def transform_torch(self, x: torch.Tensor) -> torch.Tensor:
        z = self._pre(x)
        return (z - self.center) / max(self.scale, self.eps)

    def to_dict(self) -> dict:
        return asdict(self)

    @classmethod
    def from_dict(cls, d: dict) -> "GlobalNormalizer":
        return cls(**{k: d[k] for k in ("center", "scale", "log_transform", "eps")
                      if k in d})

    def save_json(self, path: str | Path) -> None:
        Path(path).write_text(json.dumps(self.to_dict(), indent=2, ensure_ascii=False))


def fit_normalizer(images, log_transform: bool = True) -> GlobalNormalizer:
    """从一或多张整幅薄片标定全局稳健归一化常数。

    为避免大图全量排序的开销，每张图均匀抽 ~20 万个像素参与统计。
    """
    samples: list[np.ndarray] = []
    for img in images:
        arr = np.asarray(img, dtype=np.float64)
        if log_transform:
            arr = np.log1p(np.maximum(arr, 0.0))
        flat = arr.ravel()
        if flat.size > 200_000:
            idx = np.random.default_rng(0).choice(flat.size, size=200_000, replace=False)
            flat = flat[idx]
        samples.append(flat)
    z = np.concatenate(samples) if samples else np.array([0.0])
    center = float(np.median(z))
    q75, q25 = np.percentile(z, [75.0, 25.0])
    scale = float((q75 - q25) / 1.349)
    if not np.isfinite(scale) or scale < 1e-6:
        scale = float(np.std(z)) or 1.0
    return GlobalNormalizer(center=center, scale=scale, log_transform=log_transform)


def normalizer_from_meta(meta: dict) -> GlobalNormalizer | None:
    """从模型 meta 字典中恢复 normalizer（缺失时返回 None）。"""
    n = meta.get("normalizer")
    return GlobalNormalizer.from_dict(n) if n else None
