"""矿脉分割卷积网 ``VeinSegNet`` 与训练/权重存取。

网络是一个**全卷积、步长 1、无池化**的小 FCN：若干 ``Conv3x3 + BatchNorm +
ReLU`` 块 + 一个 ``Conv1x1`` 输出 logits。它有两个对拼缝至关重要的性质：

1. 空间维全卷积，输出像素的感受野半径恒为 ``receptive_radius = blocks``
   （每个 3x3 same 卷积贡献 1 像素半径，1x1 头贡献 0）；
2. 验收/生产路径一律 ``model.eval()``，BatchNorm 使用训练期固化的
   running mean/var —— 与微批大小、块内 tiles 如何分组完全无关。

旧代码的故障路径在 :mod:`corevein.legacy` 中以 ``model.train()`` 复刻：
BatchNorm 改用当前微批的批统计，于是 B=1 / B=4 会产生不同的块间飘移。
"""

from __future__ import annotations

import json
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from .config import (
    MODEL_CODE,
    MODEL_WEIGHTS_PATH,
    MODEL_META_PATH,
    TRAIN_SEED,
    ASSETS_DIR,
)
from .normalize import GlobalNormalizer, fit_normalizer

__all__ = [
    "VeinSegNet",
    "build_model",
    "load_trained_model",
    "ensure_trained_assets",
    "train_vein_model",
    "save_model_assets",
]


class VeinSegNet(nn.Module):
    """小型全卷积矿脉分割网（单通道 HDR 网格 -> 单通道 logits）。"""

    def __init__(self, in_channels: int = 1, channels: int = 24, blocks: int = 4,
                 num_classes: int = 1):
        super().__init__()
        if blocks < 1:
            raise ValueError("blocks 至少为 1")
        layers: list[nn.Module] = []
        c_in = in_channels
        for _ in range(blocks):
            layers.append(nn.Conv2d(c_in, channels, kernel_size=3, padding=1,
                                   bias=False))
            layers.append(nn.BatchNorm2d(channels))
            layers.append(nn.ReLU(inplace=True))
            c_in = channels
        self.body = nn.Sequential(*layers)
        self.head = nn.Conv2d(channels, num_classes, kernel_size=1)
        self.blocks = blocks
        self.channels = channels

    @property
    def receptive_radius(self) -> int:
        """输出像素对输入的依赖半径（像素），等于 3x3 same 卷积层数。"""
        return self.blocks

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.head(self.body(x))


def build_model(channels: int = 24, blocks: int = 4,
                dtype: torch.dtype = torch.float64) -> VeinSegNet:
    """构造一个指定精度的网络（默认 float64，满足双精度压测口径）。"""
    model = VeinSegNet(channels=channels, blocks=blocks)
    return model.to(dtype=dtype)


def save_model_assets(model: nn.Module, normalizer: GlobalNormalizer,
                      meta_extra: dict | None = None,
                      weights_path: str | Path = MODEL_WEIGHTS_PATH,
                      meta_path: str | Path = MODEL_META_PATH) -> dict:
    """保存纯 state_dict 与 meta（架构、归一化常数、模型代号）。"""
    weights_path = Path(weights_path)
    meta_path = Path(meta_path)
    weights_path.parent.mkdir(parents=True, exist_ok=True)
    meta_path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(model.state_dict(), weights_path)
    meta = {
        "model_code": MODEL_CODE,
        "architecture": {
            "in_channels": 1,
            "channels": getattr(model, "channels", 24),
            "blocks": getattr(model, "blocks", 4),
            "num_classes": 1,
        },
        "normalizer": normalizer.to_dict(),
        "weights": weights_path.name,
    }
    if meta_extra:
        meta.update(meta_extra)
    meta_path.write_text(json.dumps(meta, indent=2, ensure_ascii=False))
    return meta


def load_trained_model(
    weights_path: str | Path = MODEL_WEIGHTS_PATH,
    meta_path: str | Path = MODEL_META_PATH,
    dtype: torch.dtype = torch.float64,
) -> tuple[VeinSegNet, GlobalNormalizer, dict]:
    """加载随包发布（或训练生成）的权重与全局归一化器。

    返回 ``(model.eval() 且转到 dtype, normalizer, meta)``。
    """
    weights_path = Path(weights_path)
    meta_path = Path(meta_path)
    if not weights_path.exists() or not meta_path.exists():
        raise FileNotFoundError(
            f"模型资产缺失：{weights_path} / {meta_path}；"
            "请先运行 `python -m corevein.train` 或 "
            "`python scripts/train_model.py` 训练并落盘。")
    meta = json.loads(meta_path.read_text())
    arch = meta["architecture"]
    model = VeinSegNet(
        in_channels=arch.get("in_channels", 1),
        channels=arch.get("channels", 24),
        blocks=arch.get("blocks", 4),
        num_classes=arch.get("num_classes", 1),
    )
    state = torch.load(weights_path, map_location="cpu", weights_only=True)
    model.load_state_dict(state)
    model = model.to(dtype=dtype).eval()
    normalizer = GlobalNormalizer.from_dict(meta["normalizer"])
    return model, normalizer, meta


def ensure_trained_assets(**train_kwargs) -> tuple[VeinSegNet, GlobalNormalizer, dict]:
    """资产存在则直接加载，否则现场训练并保存（验收脚本的自愈入口）。"""
    if MODEL_WEIGHTS_PATH.exists() and MODEL_META_PATH.exists():
        return load_trained_model()
    from .synthetic import generate_dataset
    sections = generate_dataset(n=train_kwargs.pop("n_sections", 12))
    normalizer = fit_normalizer([s.image for s in sections])
    model = train_vein_model(sections, normalizer, **train_kwargs)
    meta = save_model_assets(model, normalizer, meta_extra={"trained": True})
    return load_trained_model()


@torch.no_grad()
def _evaluate_ratio(model: nn.Module, normalizer: GlobalNormalizer,
                    sections, device: str = "cpu") -> tuple[float, float]:
    """在留出切片上评估预测占比与 IoU（float32 推理即可，训练监控用）。"""
    model.eval()
    ious, ratios = [], []
    for sec in sections:
        x = torch.from_numpy(normalizer.transform_np(sec.image)).float()[None, None]
        logits = model(x.to(device))
        prob = torch.sigmoid(logits)[0, 0].cpu().numpy()
        pred = prob >= 0.5
        gt = sec.vein_mask
        inter = int(np.logical_and(pred, gt).sum())
        union = int(np.logical_or(pred, gt).sum())
        ious.append(inter / max(1, union))
        ratios.append(float(pred.mean()))
    return float(np.mean(ious)), float(np.mean(ratios))


def train_vein_model(
    sections,
    normalizer: GlobalNormalizer,
    *,
    steps: int = 500,
    batch_size: int = 8,
    patch: int = 128,
    lr: float = 1.5e-3,
    channels: int = 24,
    blocks: int = 4,
    seed: int = TRAIN_SEED,
    log_every: int = 50,
    verbose: bool = True,
) -> VeinSegNet:
    """在合成薄片上训练小 FCN（float32，CPU 单线程即可在分钟级完成）。

    采用随机裁剪 + 随机翻转增强；损失为软标签 BCE + Dice。返回**训练态**
    float32 模型（调用方负责保存/转换）。
    """
    torch.manual_seed(seed)
    np.random.seed(seed)
    torch.set_num_threads(max(1, int(__import__("os").environ.get("COREVEIN_TORCH_THREADS", "1"))))

    model = VeinSegNet(channels=channels, blocks=blocks).float()
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-5)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=steps)
    bce = nn.BCEWithLogitsLoss()
    rng = np.random.default_rng(seed)

    # 预归一化整张图，训练时只做切片
    norm_imgs = [normalizer.transform_np(s.image).astype(np.float32) for s in sections]
    softs = [s.vein_soft.astype(np.float32) for s in sections]

    def sample_batch():
        xs, ys = [], []
        for _ in range(batch_size):
            i = int(rng.integers(0, len(sections)))
            img, tgt = norm_imgs[i], softs[i]
            h, w = img.shape
            ph = min(patch, h); pw = min(patch, w)
            y0 = int(rng.integers(0, h - ph + 1))
            x0 = int(rng.integers(0, w - pw + 1))
            xp = img[y0:y0 + ph, x0:x0 + pw]
            yp = tgt[y0:y0 + ph, x0:x0 + pw]
            if rng.random() < 0.5:
                xp = xp[:, ::-1].copy(); yp = yp[:, ::-1].copy()
            if rng.random() < 0.5:
                xp = xp[::-1, :].copy(); yp = yp[::-1, :].copy()
            if rng.random() < 0.5:
                xp = np.rot90(xp).copy(); yp = np.rot90(yp).copy()
            xs.append(xp); ys.append(yp)
        # patch 可能因图更小而尺寸不一；统一到 patch（零填充，目标同填 0）
        ph = max(a.shape[0] for a in xs); pw = max(a.shape[1] for a in xs)
        xb = np.zeros((batch_size, 1, ph, pw), dtype=np.float32)
        yb = np.zeros((batch_size, 1, ph, pw), dtype=np.float32)
        for k, (a, b) in enumerate(zip(xs, ys)):
            xb[k, 0, :a.shape[0], :a.shape[1]] = a
            yb[k, 0, :b.shape[0], :b.shape[1]] = b
        return torch.from_numpy(xb), torch.from_numpy(yb)

    model.train()
    t_start = time.perf_counter()
    for step in range(1, steps + 1):
        xb, yb = sample_batch()
        logits = model(xb)
        bce_loss = bce(logits, yb)
        prob = torch.sigmoid(logits)
        dims = (1, 2, 3)
        inter = (prob * yb).sum(dim=dims)
        denom = prob.sum(dim=dims) + yb.sum(dim=dims)
        dice = ((2 * inter + 1e-6) / (denom + 1e-6)).mean()
        loss = bce_loss + (1.0 - dice)
        opt.zero_grad(set_to_none=True)
        loss.backward()
        opt.step()
        sched.step()
        if verbose and (step % log_every == 0 or step == 1):
            print(f"[train] step {step:4d}/{steps} loss={loss.item():.4f} "
                  f"bce={bce_loss.item():.4f} dice={dice.item():.4f} "
                  f"elapsed={time.perf_counter()-t_start:6.1f}s", flush=True)

    # 训练后在训练集切片上做一次 eval 监控（BN running stats 已随训练更新）
    iou, ratio = _evaluate_ratio(model, normalizer, sections[:4])
    if verbose:
        print(f"[train] done in {time.perf_counter()-t_start:.1f}s "
              f"train-slice IoU={iou:.4f} mean_pred_ratio={ratio:.4f}", flush=True)
    return model
