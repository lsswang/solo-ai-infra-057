# corevein —— 岩心薄片无拼缝滑窗推算器 × 取样封存台

面向「高动态双精度地质岩心薄片 → 矿脉占比 → 实验室取样审批」的完整交付。
解决旧流水线两个致命病根：

1. **微批统计飘移**：带 BatchNorm 的卷积网留在 `train()` 态，微批 B=1 按单块
   统计归一化、B=4 按四块批统计归一化，分组一改块间亮度/对比度就漂移；
2. **边带未归一权重 + 后写盖前写**：重叠区直接覆盖，块界线上横七竖八全是
   亮暗台阶，矿脉占比被带偏。

新方案用 **感受野硬边距 + 边感知 smoothstep 羽化 + 权重和归一化回拼 + 全片
固定归一化 + `eval()` 固化 BN 统计**，使任意切块尺寸/重叠/微批分组下的逐像素
预测与整图直推只差浮点舍入（实测最大像元差 **≤ 5.6e-16**），接缝跳变残差
**~3e-16**。

> 一键验收：`python run_acceptance.py`（约 45 s，退出码 0 表示 9 项闸门全过，
> 报告写入 `artifacts/acceptance_report.json` / `.md`，证据图
> `artifacts/seam_comparison.png`）。

## 实测结论（本机：1 CPU 线程，torch 2.7.1+cpu，numpy 2.2.6，Python 3.11）

### 准入一：滑窗 vs 整图直推（512×1024 float64，固定种子合成薄片，GT 占比 0.4200）

| 方案 | 块 T/重叠 O/微批 B | 最大像元差 vs 整图直推 | 预测矿脉占比 | 接缝跳变残差 Max |
|---|---|---|---|---|
| 新 `new_t128_o48_b1` | 128/48/B1 | **5.55e-16** | 0.4190 | 3.3e-16 |
| 新 `new_t128_o48_b4` | 128/48/B4 | **5.55e-16** | 0.4190 | ~0 |
| 新 `new_t256_o64_b1` | 256/64/B1 | 4.44e-16 | 0.4190 | ~0 |
| 新 `new_t256_o64_b4` | 256/64/B4 | 4.44e-16 | 0.4190 | ~0 |
| 新 `new_t192_o64_b4` | 192/64/B4 | 4.44e-16 | 0.4190 | ~0 |
| 旧 `legacy_b1`（train-BN + 后写覆盖） | 128/48/B1 | 0.992 | 0.4115 | **0.992** |
| 旧 `legacy_b4`（train-BN + 后写覆盖） | 128/48/B4 | 0.989 | 0.4072 | **0.938** |
| 旧 `unnorm_weight_b4`（有权重不除权和） | 128/48/B4 | 4.940（值越界） | 0.4224 | 2.203 |

- 微批敏感性实证：旧流水线 **B1 vs B4 回拼图最大差 0.992**；新方案 B1 vs B4
  为 **0**（位级一致）。
- 预测占比 0.4190 对真值 0.4200，误差 0.001；整图直推占比同为 0.4190。
- 证据：`artifacts/seam_comparison.png`（旧 B1/B4、未归一、新 B4、整图、
  ×20 误差图六联面板，红线为计划块边）、`artifacts/seam_profile.csv`（代表性
  接缝线逐像素跨线梯度）。

### 准入三：512×1024 双精度整片流式压测（独立子进程）

考核配置取权衡区间的内存端：**T=64、O=24、B=1、325 块**（小块 + 宽羽化 +
逐条带流式回拼）：

| 指标 | 实测 | 预算 | 判定 |
|---|---|---|---|
| 整幅中位耗时 | **1082 ms**（前向 1071 ms / 边界融合 7.4 ms） | ≤ 4500 ms | ✅ |
| 单核内存顶峰 `VmHWM` | **290 MiB**（轮询采样峰值 290 MiB） | ≤ 520 MiB | ✅ |
| 对照笨法整图展开（C=56, 3×3 im2col） | unfold 列矩阵 **1.97 GiB**，进程 `VmHWM` **4531 MiB** | > 1.7 GiB 对照 | ✅ |

> 内存计量说明：验收在父进程（已先跑整图直推，自身 `ru_maxrss` 约 1.3 GB）
> 中以 fork+exec 拉起压测子进程。Linux 上 `getrusage(RUSAGE_SELF).ru_maxrss`
> 会跨 `execve` 保留任务级高水位，导致子进程读到继承来的 1328 MiB 虚高值；
> `/proc/self/status` 的 **`VmHWM` 属于当前 mm，exec 后重置**，才是流式方案
> 自身镜像的真实顶峰（290 MiB）。报告同时保留两个口径并加注。直接在 shell
> 运行 `python -m corevein.benchmark stress` 时 `ru_maxrss` 自身即 ~310 MiB。

切块/重叠/微批拉扯扫描（`python -m corevein.benchmark sweep`，完整数据见
`artifacts/tradeoff_report.json`）：

| T | O | B | 块数 | 整幅 ms | 前向 ms | 融合 ms | 采样 RSS MiB | 占比 |
|---|---|---|---|---|---|---|---|---|
| 64 | 24 | 1 | 325 | 1105 | 1092 | 9.9 | 274 | 0.4190 |
| 96 | 32 | 1 | 128 | 972 | 963 | 5.8 | 303 | 0.4190 |
| 128 | 48 | 1 | 78 | 1079 | 1071 | 5.5 | 321 | 0.4190 |
| 128 | 48 | 4 | 78 | 1922 | 1916 | 3.0 | 494 | 0.4190 |
| 192 | 64 | 1 | 32 | 1831 | 1824 | 3.9 | 429 | 0.4190 |
| 256 | 64 | 1 | 15 | 1538 | 1533 | 2.1 | 476 | 0.4190 |
| 256 | 96 | 4 | 18 | 2055 | 2051 | 1.6 | 895 | 0.4190 |

规律与任务描述一致：大块窄边减少重复前向但抬高特征缓存（T256/B4 逼近/越过
520 MB）；小块宽边 + B=1 最省内存，代价是块数与边界融合开销上升，但融合
本身仅个位数毫秒，前向重复在单线程下仍远低于 4.5 s。多块微批在 **1 线程
CPU** 上不加速反而因批展开增加工作区与耗时，因此考核压测固定 B=1；B=4 的
等价性在正确性矩阵中证明。

### 准入二：取样封存台（17/17 动作检查通过）

`corevein.station.SamplingStation` 接收 `(矿脉占比, 模型代号)`，按
`送检线 0.30 → 封条锁 → 化验炉空槽` 顺序裁决，并完整演练：

- 同一件 `CORE-057`：0.12 → `归档`（凭证 CERT-…-0001 定格）；重算 0.42
  升过线 → 活动视图立即 `准予取样` 并预留 1 个炉槽（无“旧视图卡壳”）；
- ZK-01 封条加锁后 0.42 → `暂扣-封条锁`（不占炉槽）；解封并把炉位补满 →
  `暂扣-炉位排满`；
- 目标孔受阻时 `submit_with_routing` 自动路由到登记邻居 ZK-02（未锁、2 槽
  全空）→ `准予取样`，凭证记录 `routed_from=ZK-01`；
- 老凭证为 `frozen=True` 哈希链凭证：改 `vein_ratio`/`opinion` 抛
  `FrozenInstanceError`（AttributeError），台账 SHA-256 链可验篡改；
- 端到端联动：压测真实占比 0.4190 + 模型代号 `corevein-veinfcn-v1` 送入
  封存台，健康孔获批、加锁孔暂扣。

## 快速开始

```bash
# 依赖：numpy、torch（CPU 即可）、pytest（测试）
pip install -r requirements.txt

# 1) 全部单元/集成测试（31 passed；完整 512 压测用环境变量开启）
python -m pytest -q
COREVEIN_RUN_STRESS=1 python -m pytest tests/test_benchmark_budget.py -q

# 2) 一键三准入验收（生成 artifacts/ 下全部证据，9 闸门全过则退出码 0）
python run_acceptance.py
# 或 bash scripts/run_acceptance.sh / make acceptance

# 3) 单独跑压测 / 笨法对照 / 权衡扫描
python -m corevein.benchmark stress
python -m corevein.benchmark naive
python -m corevein.benchmark sweep

# 4) 重新训练随包权重（可选；资产已随仓库提供 corevein/assets/veinnet_state.pt）
python -m corevein.train --steps 500 --sections 12 --size 320
```

## 库 API 速览

```python
import numpy as np, torch
from corevein.synthetic import generate_thin_section
from corevein.model import load_trained_model
from corevein.windowing import SlidingWindowInferencer, whole_image_predict
from corevein.station import SamplingStation, Decision

sec = generate_thin_section(seed=20261210, height=512, width=1024, target_ratio=0.42)
model, normalizer, meta = load_trained_model(dtype=torch.float64)  # eval + 冻结 BN

inf = SlidingWindowInferencer(
    model, tile_size=64, overlap=24, micro_batch=1,
    normalizer=normalizer, context_radius=4, feather=8)
res = inf.infer(sec.image, micro_batch=1)          # res.prediction: HxW float64 概率
print(res.vein_ratio, res.forward_seconds, res.fusion_seconds)

ref = whole_image_predict(model, sec.image, normalizer=normalizer)  # 整图直推参照
np.max(np.abs(res.prediction - ref))                # ~5e-16

# 旧法对照（实证断层）
from corevein.legacy import LegacyDirectStitcher
old = LegacyDirectStitcher(model, tile_size=128, overlap=48, micro_batch=4,
                          normalizer=normalizer).infer(sec.image)

# 取样封存台
st = SamplingStation(threshold=0.30)
st.register_borehole("ZK-01", furnace_capacity=2, neighbors=["ZK-02"])
st.register_borehole("ZK-02", furnace_capacity=2)
cert = st.submit_analysis("CORE-057", "ZK-01", res.vein_ratio, meta["model_code"])
cert.decision                  # Decision.APPROVED
st.set_seal_lock("ZK-01", True)
st.submit_analysis("CORE-057", "ZK-01", res.vein_ratio, meta["model_code"]).decision
# -> Decision.HELD_SEAL
route = st.submit_with_routing("CORE-057", "ZK-01", res.vein_ratio, meta["model_code"])
route.cert.borehole_id          # "ZK-02"（隔壁可用孔）
```

### 无缝拼接的数学保证（实现要点）

1. 网络全卷积、步长 1、无池化；`VeinSegNet.receptive_radius = blocks`
   （4 个 3×3 same 卷积 → R=4）。生产路径 `model.eval()`，BN 用训练期固化
   running stats，与微批构成无关。
2. 锚点 `compute_starts` 使所有切块严格等大（末块锚定 `L-T`），任意微批都能
   直接 `stack`；覆盖首尾完整。
3. 每个切块的融合权重对**内部块边**设 `d < R` 硬零带：权重非零像素距块边
   ≥ R，其感受野完全在切块内，卷积 zero-padding 依赖树与整图直推同构；
   随后 `smoothstep` 羽化；与图像边界重合的块边权重恒 1（边界条件本就与
   整图一致）。
4. 回拼 `P = Σ(w·p_t) / Σw`（float64 累加），权重和处处 > 0；归一化根除
   “边带未归一权重”错层。几何上要求多块轴 `overlap ≥ 2R`，构造计划时强制
   校验并给出明确错误。
5. 归一化常数由整批标定一次（`GlobalNormalizer`：log1p + 中位数 + IQR 稳健
   尺度），整图与所有块共用，杜绝按块/按批统计漂移。
6. 内存上只有两张全片 float64 画布（预测和、权重和，共 ~8 MiB）+ 当前微批
   激活/单块 im2col（T=64 时列矩阵 ~7 MiB）；块输出逐块累加后即释放，
   峰值与整图尺寸解耦。

## 目录结构

```
corevein/
  config.py        # 阈值/预算/路径/模型代号
  synthetic.py     # 高动态 float64 合成薄片 + 矿脉真值（含占比自适应命中）
  normalize.py     # 全片固定稳健归一化
  model.py         # VeinSegNet（FCN+BN）、训练、权重存取、ensure_trained_assets
  windowing.py     # 无拼缝滑窗推算器、TilePlan/权重窗、整图直推
  legacy.py        # 旧法复刻：train-BN 动态批统计 + 后写盖前写；未归一权重对照
  metrics.py       # 最大像元差/占比/接缝指标/跳变残差/RSS 采样与 VmHWM
  station.py       # 取样封存台：钻孔/炉位/裁决/路由/冻结哈希链凭证/审计
  benchmark.py     # stress / naive / sweep 子命令与 JSON 报告
  acceptance.py    # 三处准入编排 + 9 闸门 + Markdown/PNG/CSV 证据
  viz.py           # 零依赖 PNG 编码器与对比面板
  train.py         # 训练入口
  assets/          # 随包训练好的权重与 meta（veinnet_state.pt / veinnet_meta.json）
tests/             # 31 个默认测试 + 2 个 COREVEIN_RUN_STRESS/NAIVE 门控压测
artifacts/         # 验收产物（报告、图、CSV、压测 JSON、整片 npz、参照概率 npy）
run_acceptance.py  # 验收入口；main.py 同义；scripts/run_acceptance.sh；Makefile
```

## 验收闸门（`artifacts/acceptance_report.json -> gates`）

`g1` 单块微批 vs 整图最大像元差/占比；`g2` 多块微批及全部配置；
`g3` 接缝平滑度（接缝梯度比 + 跳变残差 ≤1e-6）；`g4` 矿脉占比精度
（对 GT ≤ 0.06 且对整图 ≤1e-4）；`g5` 旧法断层实证（跳变残差 >0.1、
像元背离 >0.5、B1/B4 敏感 >0.5、新方案 ~0）；`g6` 封存台 17 项动作与
凭证只读/哈希链；`g7` VmHWM ≤ 520 MiB；`g8` 整幅 ≤ 4.5 s 且前向/融合
分列；`g9` 整图展开笨法实测 > 1.7 GiB 对照。

## 备注

- 所有数值结果由固定种子（压测 `20261210`、训练 `20261211`）与随包权重
  复现；在同规格单线程 CPU 环境下运行。换用自有模型时，只要它是全卷积、
  `eval` 后无批相关统计，并提供 `receptive_radius`（或显式传
  `context_radius`），本推算器即可保证等价性；请保持 `overlap ≥ 2R`。
- 本仓库不依赖 scipy/PIL/psutil/matplotlib：PNG 由 stdlib zlib/struct 手写，
  内存通过 `/proc` 与 `resource` 计量。
