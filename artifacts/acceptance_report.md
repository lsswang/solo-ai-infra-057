# 岩心薄片无拼缝滑窗推算 —— 准入验收报告

生成时间（UTC）：2026-12-10T20:14:14.649858+00:00
模型代号：`corevein-veinfcn-v1`

## 1. 滑窗 vs 整图直推（512×1024 float64）

| 方案 | 块/重叠/微批 | 最大像元差 | 预测占比 | 整图占比 | GT占比 | 接缝R(p99) | 前向s | 融合s |
|---|---|---|---|---|---|---|---|---|
| new_t128_o48_b1 | 128/48/B1 | 5.55e-16 | 0.4190 | 0.4190 | 0.4200 | 0.990 | 1.085 | 0.0056 |
| new_t128_o48_b4 | 128/48/B4 | 5.55e-16 | 0.4190 | 0.4190 | 0.4200 | 0.990 | 1.882 | 0.0031 |
| new_t256_o64_b1 | 256/64/B1 | 4.44e-16 | 0.4190 | 0.4190 | 0.4200 | 1.125 | 1.425 | 0.0022 |
| new_t256_o64_b4 | 256/64/B4 | 4.44e-16 | 0.4190 | 0.4190 | 0.4200 | 1.125 | 1.756 | 0.0015 |
| new_t192_o64_b4 | 192/64/B4 | 4.44e-16 | 0.4190 | 0.4190 | 0.4200 | 1.149 | 2.024 | 0.0021 |

## 2. 旧法断层实证

| 旧方案 | 微批 | 最大像元差 | 占比 | GT占比 | 低估量 | 接缝跳变残差Max | 接缝R(p99) | 接缝p99梯度 |
|---|---|---|---|---|---|---|---|---|
| legacy_b1_lastwrite_bnstat | B1 | 0.992 | 0.4115 | 0.4200 | +0.0085 | 0.992 | 2.15 | 0.9403 |
| legacy_b4_lastwrite_bnstat | B4 | 0.989 | 0.4072 | 0.4200 | +0.0128 | 0.938 | 1.29 | 0.5352 |
| unnorm_weight_b4 | B4 | 4.940 | 0.4224 | 0.4200 | -0.0024 | 2.203 | 0.82 | 0.5380 |

- 微批敏感性：旧流水线 B1 vs B4 回拼最大像元差 **0.992**；新方案 B1 vs B4 为 0.00e+00
- 新方案接缝跳变残差最大 3.33e-16（浮点舍入级，接缝丝滑）。

## 3. 512×1024 双精度流式压测（独立子进程）

- 切块 T=64 重叠 O=24 微批 B=1，块数 325
- 中位整幅 **1099 ms** （前向 1086 ms / 边界融合 9.5 ms），预算 4500 ms
- 单核内存顶峰 **VmHWM 292 MiB**，预算 520 MiB；轮询采样峰值 292 MiB（ru_maxrss 1328 MiB 为 fork 编排下继承父进程高水位的参考值）
- 对照笨法整图展开：unfold 1.97 GiB、VmHWM 4531 MiB

## 4. 取样封存台动作

- [x] low_ratio_archived：decision=archived opinion=矿脉占比未达送检线，岩心归档留存，暂不安排取样。
- [x] old_view_shows_archived：latest=archived
- [x] ratio_cross_line_approves：c2=approved live_view=approved
- [x] approval_reserves_furnace_slot：ZK-01 used=1
- [x] stale_view_snapshot_frozen：old_view ratio=0.12
- [x] old_certificate_keeps_historical_ratio：c1 ratio=0.12 decision=archived
- [x] old_certificate_readonly_assignment_raises：
- [x] old_certificate_opinion_readonly：
- [x] seal_locked_holds_borehole：c3=held_seal
- [x] hold_does_not_consume_slot：used=1
- [x] furnace_full_holds_borehole：c4=held_furnace free=0
- [x] neighbor_borehole_routed_approved：target=ZK-02 routed=True decision=approved
- [x] neighbor_slot_reserved：ZK-02 used=1
- [x] certificate_hash_chain_verifies：certificates=5
- [x] history_append_only：sequence 1..5，首证 0.12 定格
- [x] pipeline_ratio_linked_to_station：stress_ratio=0.4190 -> approved
- [x] linked_ratio_respects_seal：ZK-LOCKED -> held_seal

## 5. 闸门判定

- [PASS] **g1_single_microbatch_vs_whole**
- [PASS] **g2_multi_microbatch_vs_whole**
- [PASS] **g3_seam_smoothness**
- [PASS] **g4_vein_ratio_accuracy**
- [PASS] **g5_legacy_fault_empirically_demonstrated**
- [PASS] **g6_station_logic_and_readonly_certs**
- [PASS] **g7_stress_memory_520mb**
- [PASS] **g8_stress_time_4_5s_with_phase_split**
- [PASS] **g9_naive_whole_expansion_contrast**

**总体：PASS ✅**

证据文件：`artifacts/seam_comparison.png`、`artifacts/seam_profile.csv`、`artifacts/stress_report.json`、`artifacts/naive_report.json`。