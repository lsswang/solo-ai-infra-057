"""零第三方依赖的诊断可视化：手写 PNG 编码器 + 接缝对比面板。

验收环境只保证 numpy/torch/pytest；为了把“旧微批直拼的接缝断层”落成
可直接查看的证据图，这里用 stdlib（zlib/struct）写 8-bit RGB/灰度 PNG，
不引入 Pillow/matplotlib。
"""

from __future__ import annotations

import struct
import zlib
from pathlib import Path

import numpy as np

__all__ = ["write_png", "gray_to_rgb", "viridis_like", "build_seam_panel",
           "write_seam_profile_csv"]


def _png_chunk(tag: bytes, data: bytes) -> bytes:
    return (struct.pack(">I", len(data)) + tag + data +
            struct.pack(">I", zlib.crc32(tag + data) & 0xFFFFFFFF))


def write_png(path: str | Path, rgb: np.ndarray) -> None:
    """把 uint8 RGB 数组 (H, W, 3) 写成 PNG。"""
    rgb = np.asarray(rgb)
    if rgb.dtype != np.uint8:
        rgb = np.clip(rgb, 0, 255).astype(np.uint8)
    if rgb.ndim == 2:
        rgb = np.stack([rgb, rgb, rgb], axis=-1)
    if rgb.shape[2] != 3:
        raise ValueError("仅支持 RGB 或灰度数组")
    h, w, _ = rgb.shape
    # PNG 每条扫描行前加 1 字节 filter type（0=None），RGB 行展开为 w*3 列。
    flat = rgb.reshape(h, w * 3)
    filter_col = np.zeros((h, 1), dtype=np.uint8)
    raw = np.concatenate([filter_col, flat], axis=1).tobytes()
    png = b"\x89PNG\r\n\x1a\n"
    png += _png_chunk(b"IHDR", struct.pack(">IIBBBBB", w, h, 8, 2, 0, 0, 0))
    png += _png_chunk(b"IDAT", zlib.compress(raw, level=6))
    png += _png_chunk(b"IEND", b"")
    Path(path).write_bytes(png)


def gray_to_rgb(p: np.ndarray, vmin: float = 0.0, vmax: float = 1.0) -> np.ndarray:
    """概率/数值图 -> 灰度 RGB（按给定范围归一）。"""
    p = np.asarray(p, dtype=np.float64)
    if vmax <= vmin:
        vmax = vmin + 1e-12
    g = np.clip((p - vmin) / (vmax - vmin), 0.0, 1.0)
    u = (g * 255.0 + 0.5).astype(np.uint8)
    return np.stack([u, u, u], axis=-1)


def viridis_like(x: np.ndarray) -> np.ndarray:
    """近似 viridis 的三通道映射（用于误差放大图），输入 [0,1]。"""
    x = np.clip(np.asarray(x, dtype=np.float64), 0, 1)
    # 分段线性的简化 viridis 锚点
    stops = np.array([
        [68, 1, 84], [59, 82, 139], [33, 145, 140],
        [94, 201, 98], [253, 231, 37],
    ], dtype=np.float64) / 255.0
    pos = x * (len(stops) - 1)
    i = np.floor(pos).astype(np.int64)
    i = np.clip(i, 0, len(stops) - 2)
    t = (pos - i)[..., None]
    c = stops[i] * (1 - t) + stops[i + 1] * t
    return (c * 255 + 0.5).astype(np.uint8)


def _overlay_boundaries(rgb: np.ndarray, boundaries_h: list[int],
                        boundaries_w: list[int], color=(255, 40, 40),
                        thickness: int = 1) -> np.ndarray:
    out = rgb.copy()
    h, w, _ = out.shape
    for b in boundaries_h:
        for d in range(-thickness + 1, thickness):
            r = b + d
            if 0 <= r < h:
                out[r, :, :] = color
    for b in boundaries_w:
        for d in range(-thickness + 1, thickness):
            c = b + d
            if 0 <= c < w:
                out[:, c, :] = color
    return out


def compose_rgb_panels(path: str | Path, panels_rgb: list[np.ndarray],
                       cols: int = 2, cell_gap: int = 6) -> None:
    """把若干已着色的 RGB 面板等大拼接成一张 PNG。"""
    imgs = [np.asarray(p) for p in panels_rgb]
    if not imgs:
        raise ValueError("至少需要一个面板")
    h, w, _ = imgs[0].shape
    n = len(imgs)
    cols = max(1, min(cols, n))
    rows = int(np.ceil(n / cols))
    gap = cell_gap
    canvas = np.full((rows * h + (rows + 1) * gap,
                      cols * w + (cols + 1) * gap, 3), 255, dtype=np.uint8)
    for idx, img in enumerate(imgs):
        r, c = divmod(idx, cols)
        y0 = gap + r * (h + gap)
        x0 = gap + c * (w + gap)
        canvas[y0:y0 + h, x0:x0 + w] = img
    write_png(path, canvas)


def build_seam_panel(path: str | Path, panels: dict[str, np.ndarray],
                     boundaries: tuple[list[int], list[int]] | None = None,
                     cell_gap: int = 6) -> None:
    """把多张概率图拼成 2xN 对比面板并标注计划接缝线，写出 PNG。

    ``panels``: ``{标题键: 概率图 HxW}``（标题不渲染，文件名/报告承载说明）。
    面板统一尺寸（取第一张），按行拼接、白色间隔。
    """
    keys = list(panels.keys())
    imgs = []
    bh, bw = boundaries or ([], [])
    for k in keys:
        rgb = gray_to_rgb(panels[k], 0.0, 1.0)
        if boundaries is not None:
            rgb = _overlay_boundaries(rgb, bh, bw)
        imgs.append(rgb)
    compose_rgb_panels(path, imgs, cols=min(2, len(imgs)), cell_gap=cell_gap)


def write_seam_profile_csv(path: str | Path, boundary: int,
                           profiles: dict[str, np.ndarray]) -> None:
    """把同一条接缝线上各方案的逐像素跨线梯度写成 CSV。"""
    keys = list(profiles.keys())
    n = min(len(v) for v in profiles.values())
    lines = ["position," + ",".join(keys)]
    for i in range(n):
        lines.append(f"{i}," + ",".join(f"{float(profiles[k][i]):.6f}" for k in keys))
    Path(path).write_text("\n".join(lines) + "\n", encoding="utf-8")
