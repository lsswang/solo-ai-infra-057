"""高动态双精度合成岩心薄片网格。

生成的每张薄片是一个 ``float64`` 的 HxW 网格，模拟地质岩心薄片在显微扫描下的
高动态范围（HDR）反射率：低反差矿物基质 + 大量亮矿物晶粒（干扰物，形状不同于
矿脉）+ 数条带分支、宽度缓变的亮矿脉。同时返回逐像素矿脉真值掩码与矿脉占比。

设计要点
--------
* 全部数值以 float64 生成，亮端可达 ~20，暗端 ~0.05，保留高动态；
* 矿脉用“中心线 + 缓变宽度”的有符号距离场光栅化，真值掩码与软目标一致；
* 给定 ``target_ratio`` 时二分缩放脉宽，使真值矿脉占比落在目标附近，便于验收
  中稳定复现“过送检线 / 未过线”的剧情。
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Sequence

import numpy as np

__all__ = ["ThinSection", "generate_thin_section", "generate_dataset"]


@dataclass
class ThinSection:
    """一张合成薄片。

    Attributes
    ----------
    image:
        高动态双精度网格，shape=(H, W)，dtype=float64，非负。
    vein_mask:
        矿脉真值，bool，shape=(H, W)。
    vein_soft:
        矿脉软标签 [0, 1]（脉边平滑），float64。
    vein_ratio:
        真值矿脉占比 = ``vein_mask.mean()``。
    seed / height / width / target_ratio / meta:
        复现信息。
    """

    image: np.ndarray
    vein_mask: np.ndarray
    vein_soft: np.ndarray
    vein_ratio: float
    seed: int
    height: int
    width: int
    target_ratio: float | None = None
    meta: dict = field(default_factory=dict)


def _bilinear_upsample(coarse: np.ndarray, out_h: int, out_w: int) -> np.ndarray:
    """把粗网格双线性放大到 (out_h, out_w)（纯 numpy，边界外推为边缘值）。"""
    ch, cw = coarse.shape
    ys = np.linspace(0.0, ch - 1.0, out_h)
    xs = np.linspace(0.0, cw - 1.0, out_w)
    y0 = np.floor(ys).astype(np.int64)
    x0 = np.floor(xs).astype(np.int64)
    y1 = np.minimum(y0 + 1, ch - 1)
    x1 = np.minimum(x0 + 1, cw - 1)
    wy = (ys - y0)[:, None]
    wx = (xs - x0)[None, :]
    top = coarse[y0][:, x0] * (1.0 - wx) + coarse[y0][:, x1] * wx
    bot = coarse[y1][:, x0] * (1.0 - wx) + coarse[y1][:, x1] * wx
    return top * (1.0 - wy) + bot * wy


def _smooth_field(rng: np.random.Generator, h: int, w: int, coarse: int) -> np.ndarray:
    ch = max(3, h // coarse)
    cw = max(3, w // coarse)
    return _bilinear_upsample(rng.random((ch, cw)), h, w)


def _build_vein_paths(
    rng: np.random.Generator, h: int, w: int, n_veins: int
) -> list[list[tuple[float, float, float]]]:
    """生成矿脉中心线。

    每条中心线是一串 ``(y, x, width)`` 点，主脉大致贯穿整幅，分支较短。
    坐标使用像素的浮点位置，宽度在 [2.0, 5.5] 内缓变。
    """
    paths: list[list[tuple[float, float, float]]] = []

    def _walk(start_y: float, start_x: float, angle: float, length: int,
              step: float, w0: float) -> list[tuple[float, float, float]]:
        pts: list[tuple[float, float, float]] = []
        y, x = start_y, start_x
        ang = angle
        drift = rng.uniform(-0.05, 0.05)
        for i in range(length):
            # 平滑随机转向：角度一阶自回归 + 缓慢漂移
            ang += rng.normal(0.0, 0.10) + drift
            # 限制相对主方向的偏航，保证脉体整体连贯
            ang = np.clip(ang, angle - 1.1, angle + 1.1)
            y += np.sin(ang) * step
            x += np.cos(ang) * step
            y = float(np.clip(y, -20, h + 20))
            x = float(np.clip(x, -20, w + 20))
            width = w0 * (1.0 + 0.28 * np.sin(i * 0.18 + rng.uniform(0, 6.28)))
            pts.append((y, x, float(max(1.6, width))))
        return pts

    for v in range(n_veins):
        # 主脉走向：多数沿宽方向（左右贯穿），少数沿高方向
        horizontal = rng.random() < 0.72
        if horizontal:
            y0 = rng.uniform(0.08 * h, 0.92 * h)
            x0 = rng.uniform(-0.02 * w, 0.05 * w)
            angle = rng.uniform(-0.35, 0.35)  # 相对 +x 轴
            length = int(w / rng.uniform(6.0, 11.0)) + 2
            step = rng.uniform(7.0, 13.0)
        else:
            y0 = rng.uniform(-0.02 * h, 0.05 * h)
            x0 = rng.uniform(0.08 * w, 0.92 * w)
            angle = rng.uniform(0.95, 1.2) * np.pi / 2  # 相对 +x 约 90 度
            length = int(h / rng.uniform(6.0, 11.0)) + 2
            step = rng.uniform(7.0, 13.0)
        w0 = rng.uniform(2.6, 5.2)
        main = _walk(y0, x0, angle, length, step, w0)
        paths.append(main)

        # 1~2 条分支
        n_branch = int(rng.integers(1, 3))
        for _ in range(n_branch):
            if len(main) < 12:
                continue
            anchor_idx = int(rng.integers(len(main) // 4, 3 * len(main) // 4))
            ay, ax, aw = main[anchor_idx]
            base_ang = np.arctan2(
                main[min(anchor_idx + 2, len(main) - 1)][0]
                - main[max(anchor_idx - 2, 0)][0],
                main[min(anchor_idx + 2, len(main) - 1)][1]
                - main[max(anchor_idx - 2, 0)][1],
            )
            branch_ang = base_ang + rng.choice([-1.0, 1.0]) * rng.uniform(0.45, 0.95)
            blen = max(6, int(len(main) * rng.uniform(0.25, 0.5)))
            branch = _walk(ay, ax, branch_ang, blen, step * 0.9, aw * rng.uniform(0.55, 0.85))
            paths.append(branch)
    return paths


def _rasterize_signed(paths: Sequence[Sequence[tuple[float, float, float]]],
                      h: int, w: int, width_scale: float) -> np.ndarray:
    """光栅化所有脉段，返回每个像素到脉边的有符号距离场（脉内 <= 0）。

    对每条线段在其包围盒内做向量化点-段距离；逐段取 ``dist - width`` 的最小值。
    """
    signed = np.full((h, w), 1e6, dtype=np.float64)
    for path in paths:
        for i in range(len(path) - 1):
            yA, xA, wA = path[i]
            yB, xB, wB = path[i + 1]
            wseg = 0.5 * (wA + wB) * width_scale
            pad = wseg + 2.5
            ylo = max(0, int(np.floor(min(yA, yB) - pad)))
            yhi = min(h, int(np.ceil(max(yA, yB) + pad)) + 1)
            xlo = max(0, int(np.floor(min(xA, xB) - pad)))
            xhi = min(w, int(np.ceil(max(xA, xB) + pad)) + 1)
            if ylo >= yhi or xlo >= xhi:
                continue
            yy, xx = np.mgrid[ylo:yhi, xlo:xhi].astype(np.float64)
            vy, vx = yB - yA, xB - xA
            denom = vy * vy + vx * vx
            if denom < 1e-12:
                d = np.sqrt((yy - yA) ** 2 + (xx - xA) ** 2)
            else:
                t = np.clip(((yy - yA) * vy + (xx - xA) * vx) / denom, 0.0, 1.0)
                py, px = yA + t * vy, xA + t * vx
                d = np.sqrt((yy - py) ** 2 + (xx - px) ** 2)
            field = d - wseg
            sub = signed[ylo:yhi, xlo:xhi]
            np.minimum(sub, field, out=sub)
    return signed


def _compose_image(rng: np.random.Generator, h: int, w: int,
                   signed: np.ndarray) -> np.ndarray:
    """合成 HDR 薄片图像：基质 + 亮晶粒干扰 + 矿脉亮充填。"""
    # 1) 矿物基质：大尺度缓变反射率 + 细粒噪声
    broad = _smooth_field(rng, h, w, coarse=96)          # [0,1]
    mid = _smooth_field(rng, h, w, coarse=24)           # [0,1]
    matrix = 0.10 + 0.30 * broad + 0.12 * mid
    matrix += rng.normal(0.0, 0.012, size=(h, w))
    image = matrix

    # 2) 高亮矿物晶粒（形状圆润、与线状矿脉不同，作为主要干扰物）
    n_grains = int(rng.integers(46, 70))
    for _ in range(n_grains):
        cy = rng.uniform(0, h)
        cx = rng.uniform(0, w)
        ry = rng.uniform(5.0, 34.0)
        rx = rng.uniform(5.0, 46.0)
        ang = rng.uniform(0, np.pi)
        val = rng.uniform(1.6, 11.0)                    # HDR 亮端
        soft = rng.uniform(1.2, 3.0)
        ylo = max(0, int(cy - max(ry, rx) - 4)); yhi = min(h, int(cy + max(ry, rx) + 5))
        xlo = max(0, int(cx - max(ry, rx) - 4)); xhi = min(w, int(cx + max(ry, rx) + 5))
        if ylo >= yhi or xlo >= xhi:
            continue
        yy, xx = np.mgrid[ylo:yhi, xlo:xhi].astype(np.float64) - cy
        xr = xx * np.cos(ang) + yy * np.sin(ang)
        yr = -xx * np.sin(ang) + yy * np.cos(ang)
        d = np.sqrt((xr / rx) ** 2 + (yr / ry) ** 2)
        alpha = np.clip((1.0 + soft / max(rx, ry)) - d, 0.0, 1.0)
        alpha = alpha * alpha * (3 - 2 * alpha)        # smoothstep 软边
        patch = image[ylo:yhi, xlo:xhi]
        image[ylo:yhi, xlo:xhi] = patch * (1 - alpha) + val * alpha

    # 3) 矿脉：高反射亮充填（方解石/石英），带内部纹理与软化脉边
    vein_alpha = np.clip(0.5 - signed / 2.2, 0.0, 1.0)  # 脉边约 2 px 过渡
    vein_alpha = vein_alpha * vein_alpha * (3 - 2 * vein_alpha)
    texture = 0.82 + 0.36 * _smooth_field(rng, h, w, coarse=12)
    vein_value = rng.uniform(7.0, 20.0) * texture
    # 脉心更亮的一条核
    core_alpha = np.clip(0.5 - (signed + 1.6) / 1.6, 0.0, 1.0)
    vein_value = vein_value * (1.0 - 0.35 * core_alpha) + rng.uniform(14.0, 26.0) * 0.35 * core_alpha
    image = image * (1.0 - vein_alpha) + vein_value * vein_alpha

    # 4) 少量暗色包裹体与扫描噪声，保持双精度高动态
    for _ in range(24):
        cy = int(rng.integers(0, h)); cx = int(rng.integers(0, w))
        r = int(rng.integers(1, 5))
        y0, y1 = max(0, cy - r), min(h, cy + r + 1)
        x0, x1 = max(0, cx - r), min(w, cx + r + 1)
        image[y0:y1, x0:x1] *= rng.uniform(0.35, 0.7)
    image += rng.normal(0.0, 0.006, size=(h, w))
    return np.maximum(image, 1e-4).astype(np.float64)


def generate_thin_section(
    seed: int = 0,
    height: int = 512,
    width: int = 1024,
    n_veins: int = 9,
    target_ratio: float | None = 0.40,
    width_scale: float = 1.0,
) -> ThinSection:
    """生成一张可复现的合成薄片。

    Parameters
    ----------
    seed:
        随机种子。
    height, width:
        网格尺寸（压测为 512 x 1024）。
    n_veins:
        主脉条数（另随机生成分支）。
    target_ratio:
        期望真值矿脉占比；给定时二分搜索脉宽缩放使 ``vein_mask.mean()`` 贴近它。
        传 ``None`` 则使用 ``width_scale`` 原样生成。
    """
    rng = np.random.default_rng(seed)
    paths = _build_vein_paths(rng, height, width, n_veins)

    def _ratio_at(k: float) -> float:
        signed = _rasterize_signed(paths, height, width, k)
        return float((signed <= 0.0).mean()), signed

    if target_ratio is not None:
        # 宽度缩放的搜索区间放宽：大图上脉网密度低时允许适当加宽脉体来命中目标占比。
        lo, hi = 0.20, 8.0
        best_k, best_err = width_scale, float("inf")
        signed_best = None
        for _ in range(12):
            mid = 0.5 * (lo + hi)
            ratio, signed = _ratio_at(mid)
            err = abs(ratio - target_ratio)
            if err < best_err:
                best_err, best_k, signed_best = err, mid, signed
            if ratio < target_ratio:
                lo = mid
            else:
                hi = mid
        width_scale = best_k
        signed = signed_best  # type: ignore[assignment]
    else:
        signed = _rasterize_signed(paths, height, width, width_scale)

    vein_mask = signed <= 0.0
    vein_soft = np.clip(0.5 - signed / 2.2, 0.0, 1.0)
    vein_soft = vein_soft * vein_soft * (3 - 2 * vein_soft)
    image = _compose_image(rng, height, width, signed)
    ratio = float(vein_mask.mean())
    return ThinSection(
        image=image,
        vein_mask=vein_mask,
        vein_soft=vein_soft.astype(np.float64),
        vein_ratio=ratio,
        seed=seed,
        height=height,
        width=width,
        target_ratio=target_ratio,
        meta={
            "n_veins": n_veins,
            "width_scale": float(width_scale),
            "image_min": float(image.min()),
            "image_max": float(image.max()),
            "image_mean": float(image.mean()),
        },
    )


def generate_dataset(n: int = 12, height: int = 320, width: int = 320,
                     seed_base: int = 1000) -> list[ThinSection]:
    """生成训练/标定用的小薄片数据集（不同种子、不同脉占比）。"""
    out: list[ThinSection] = []
    for i in range(n):
        rng_seed = seed_base + i * 7919
        target = float(0.22 + 0.28 * ((i * 37) % 100) / 100.0)  # 0.22~0.50
        out.append(generate_thin_section(
            seed=rng_seed, height=height, width=width,
            n_veins=5 + (i % 3), target_ratio=target))
    return out
