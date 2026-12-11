"""全局常量与路径配置（验收阈值、压测预算、模型代号）。"""

from __future__ import annotations

import os
from pathlib import Path

#: 模型代号 —— 取样封存台凭证上记录的模型标识。
MODEL_CODE = "corevein-veinfcn-v1"

#: 矿脉占比送检线（矿脉像素占比，取值 [0, 1]；>= 该线即视为“升过送检线”）。
VEIN_THRESHOLD = 0.30

#: 分割概率二值化阈值。
PROB_THRESHOLD = 0.50

#: 512x1024 双精度整片流式压测的单核内存顶峰预算（MiB）。
MEM_BUDGET_MB = 520.0

#: 512x1024 双精度整片流式推整理幅耗时预算（秒，含前向+边界融合）。
TIME_BUDGET_S = 4.5

#: 压测整片尺寸（高 x 宽）。
STRESS_HEIGHT = 512
STRESS_WIDTH = 1024

#: 生产流式方案默认切块 / 重叠边带 / 微批（库 API 的通用默认）。
#: T=128、O=48、B=1 在本机单线程 float64 下约 1.1 s、进程峰值 RSS 约 310 MiB。
DEFAULT_TILE = 128
DEFAULT_OVERLAP = 48
DEFAULT_MICRO_BATCH = 1

#: 512x1024 双精度整片**考核压测**采用的“小块 + 宽羽化边带 + 逐条带流式”
#: 配置：T=64、O=24（O >= 2R=8 的无缝下界，羽化 8 px）、B=1。
#: 实测中位整幅 ~1.15 s、进程 ru_maxrss 稳定在 ~310-340 MiB，对 520 MiB
#: 预算留有 ~180 MiB 余量；代价是块数增多（325 块）与边界重复计算上升，
#: 但总前向耗时仍远低于 4.5 s。T=128/256 等大块配置在验收矩阵中做正确性
#: 与耗时对照（见 artifacts/acceptance_report.json 的 sliding_window_matrix）。
STRESS_TILE = 64
STRESS_OVERLAP = 24
STRESS_MICRO_BATCH = 1

#: 接缝验收阈值（见 metrics.seam_metrics / acceptance）。
MAX_PIXEL_DIFF_GATE = 1e-5        # 滑窗 vs 整图直推的最大像元概率差
RATIO_DIFF_GATE = 1e-4            # 滑窗矿脉占比 vs 整图直推占比
GT_RATIO_TOLERANCE = 0.06         # 预测占比 vs 合成真值占比（绝对）
SEAM_RATIO_P99_GATE = 2.5         # 接缝线梯度 p99 / 内部梯度 p99

#: 固定随机种子（合成数据 / 训练 / 验收均可复现）。
STRESS_SEED = 20261210
TRAIN_SEED = 20261211

PACKAGE_DIR = Path(__file__).resolve().parent
ASSETS_DIR = PACKAGE_DIR / "assets"
WORKSPACE_DIR = PACKAGE_DIR.parent
ARTIFACTS_DIR = Path(os.environ.get("COREVEIN_ARTIFACTS", WORKSPACE_DIR / "artifacts"))

MODEL_WEIGHTS_PATH = ASSETS_DIR / "veinnet_state.pt"
MODEL_META_PATH = ASSETS_DIR / "veinnet_meta.json"

#: 旧笨法“整图展开”对照所用的通道宽度（显式 unfold 列矩阵，>1.7 GiB）。
#: C=56 时 3x3 unfold 列矩阵本身约 1.97 GiB（512x1024, float64）。
NAIVE_EXPAND_CHANNELS = 56
