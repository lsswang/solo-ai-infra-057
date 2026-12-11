"""训练并落盘随包发布的矿脉分割权重（一次性资产生成）。

用法::

    python -m corevein.train [--steps 500] [--sections 12]

产物：``corevein/assets/veinnet_state.pt`` 与 ``veinnet_meta.json``。
训练用 float32 + 合成数据集；验收/压测加载后转 float64 做双精度滑窗。
"""

from __future__ import annotations

import argparse
import json
import time

import torch

from .config import MODEL_META_PATH, MODEL_WEIGHTS_PATH, TRAIN_SEED
from .model import train_vein_model, save_model_assets, load_trained_model
from .normalize import fit_normalizer
from .synthetic import generate_dataset


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="训练 corevein 矿脉分割网")
    parser.add_argument("--steps", type=int, default=500)
    parser.add_argument("--sections", type=int, default=12)
    parser.add_argument("--size", type=int, default=320)
    parser.add_argument("--channels", type=int, default=24)
    parser.add_argument("--blocks", type=int, default=4)
    parser.add_argument("--seed", type=int, default=TRAIN_SEED)
    args = parser.parse_args(argv)

    torch.set_num_threads(max(1, int(__import__("os").environ.get("COREVEIN_TORCH_THREADS", "1"))))
    t0 = time.perf_counter()
    print(f"[train] 生成 {args.sections} 张 {args.size}x{args.size} 合成薄片 ...", flush=True)
    sections = generate_dataset(n=args.sections, height=args.size, width=args.size,
                                seed_base=args.seed)
    for s in sections[:3]:
        print(f"  seed={s.seed} ratio_gt={s.vein_ratio:.3f} "
              f"HDR=[{s.meta['image_min']:.3f},{s.meta['image_max']:.2f}]", flush=True)

    print("[train] 标定全局稳健归一化常数 ...", flush=True)
    normalizer = fit_normalizer([s.image for s in sections])
    print(f"  normalizer center={normalizer.center:.4f} scale={normalizer.scale:.4f} "
          f"log={normalizer.log_transform}", flush=True)

    model = train_vein_model(
        sections, normalizer, steps=args.steps, channels=args.channels,
        blocks=args.blocks, seed=args.seed)
    meta = save_model_assets(
        model, normalizer,
        meta_extra={"trained": True, "train_steps": args.steps,
                    "train_sections": args.sections, "train_size": args.size,
                    "train_seconds": round(time.perf_counter() - t0, 1)},
        weights_path=MODEL_WEIGHTS_PATH, meta_path=MODEL_META_PATH)
    print(f"[train] 已保存 {MODEL_WEIGHTS_PATH} / {MODEL_META_PATH}", flush=True)

    # 回载验证（float64）
    m64, nz, loaded_meta = load_trained_model(dtype=torch.float64)
    print(f"[train] 回载成功 model_code={loaded_meta['model_code']} "
          f"arch={loaded_meta['architecture']} dtype={next(m64.parameters()).dtype}", flush=True)
    print(json.dumps({"ok": True, "train_seconds": meta["train_seconds"]}, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
