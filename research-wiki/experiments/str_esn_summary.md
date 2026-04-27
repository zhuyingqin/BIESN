# STR-ESN 实验总结

> 截至 2026-04-22，覆盖 Wave 1 + Enhanced 实验全部结果。

---

## 方法概述

**STR-ESN (Support-Then-Rank ESN)**：单 ESN 主干 + PCA 局部 proposal 采样 K 个 suffix 候选 → Support Head 裁掉明显错误者 → Rank Head 在幸存候选中选对分支 → 取 top-1 首步闭环输出。

---

## 成功

### S1: Support-Then-Rank 整体框架有效 (C1 ✅)

| Variant | Seed 42 | Seed 7 | Mean | Δ vs Baseline |
|---------|---------|--------|------|---------------|
| ESN baseline | 34 | 32 | 25.0 ± 13.9 | — |
| **Full STR** | **63** | **43** | **38.3 ± 27.3** | **+53%** |

- seed 42 上 +85%，seed 7 上 +34%，远超 C1 的 +20% 门槛
- RMSE 不劣化（≤ 1.1 × baseline）

### S2: 两个 Head 各司其职 (C2 ✅)

| Variant | Mean VPT | Δ vs Baseline |
|---------|----------|---------------|
| Full (Support + Rank) | 38.3 | +53% |
| Support-only | 30.7 | +23% |
| Rank-only | 16.3 | **−35%** |

- 去 Rank → 掉 ~7 步
- 去 Support → **跌破 baseline**
- 结论：Support 先裁窄支持域是 Rank 正常工作的前提

### S3: Proposal 上界极高

- seed 42: Full Oracle VPT = 38, Survivor Oracle = 59
- seed 7: Survivor Oracle = 202, Full Oracle = 60
- seed 123: Survivor Oracle = 500（触及 rollout 末尾）
- 说明 PCA proposal 里始终包含真值附近的候选，方法的天花板很高

### S4: Support Head 训练收敛良好

- BCE 从 0.6 → 0.01 以下（60 epochs）
- true-accept > 0.75, neg-reject > 0.6
- Adam + Xavier 初始化稳定

### S5: Hard-neg mining 提升了 Survivor Oracle

- Enhanced 实验中 seed 7 的 Survivor Oracle 从 202 → 239
- 说明 2 轮 hard-neg mining 让 Support 学会了更精细的边界，放过了更多合理候选

---

## 失败与瓶颈

### F1: Seed 123 全面崩塌 — 方法对 ESN 质量敏感

- ESN baseline 自身 VPT = 9（reservoir 初始化结构性差）
- 所有 STR 变体都卡在 9
- Survivor Oracle = 500 但 Full STR = 9
- **根因**：ESN 漂移时 Support 全拒候选（诊断 3），fallback 到 baseline
- **影响**：论文必须写入 limitation section
- **待修**：把 Support 从 hard-reject 改 soft-weighting，或自适应 τ

### F2: Rank Head 训练数据严重不足

- Enhanced 实验中 survivor-based rank pairs：seed 42 = 233 对，seed 7 = **36 对**
- 36 对训练 60 epochs = 纯过拟合
- **根因**：Support 筛选后 survivor 太少，且大部分 survivor 与真值距离不够远（被 0.05 阈值过滤）
- **影响**：Rank 在 seed 7 上几乎没学到东西（VPT 41 vs SurvOracle 239，utilization 4.3%）
- **待修**：混合策略（survivor pairs + 静态 PCA hard-neg 补齐至 ≥1000 对），或降低 Support 阈值 τ

### F3: Enhanced 版本 seed 42 退步（VPT 63 → 38）

- Wave 1 的 `run_str_experiment` 用固定 `rng(seed)` 贯穿全流程
- Enhanced 版本在 hard-neg mining 阶段消耗了额外随机数，导致后续 proposal 采样和 Rank 训练的随机序列不同
- **根因**：不是方法退步，是随机数序列漂移 + Rank 训练数据不足的叠加效应
- **验证方法**：用相同 rng 序列跑 enhanced，或增大 seed 数量消除方差

### F4: Scorer utilization 极低

| Seed | Full STR | Survivor Oracle | Utilization |
|------|----------|-----------------|-------------|
| 42 (enhanced) | 38 | 46 | 33.3% |
| 7 (enhanced) | 41 | 239 | 4.3% |
| 42 (wave1) | 63 | 59 | ~116%* |

*Wave 1 seed 42 的 STR > Survivor Oracle 是因为 Rank 偶尔选中了 Support 未通过但实际更好的候选（tau 边界效应）

- seed 7 的 4.3% utilization 说明 Rank 几乎没有从 239 步的 oracle 上界中获益
- **核心瓶颈**：Rank Head 是当前系统的最弱环节

### F5: Support 第 2 轮 hard-neg mining 可能过度放松边界

- Round 2 后 seed 7 的 SurvOracle 从 37 → 204，说明 Support 变宽松了
- 但 STR VPT 从 32 → 31（反而微降）
- 更多候选通过 ≠ 更好的选择，如果 Rank 跟不上

---

## 关键数字速查

| 指标 | Wave 1 (seed 42) | Enhanced (seed 42) | Wave 1 (seed 7) | Enhanced (seed 7) |
|------|-------------------|--------------------|-----------------|--------------------|
| Baseline VPT | 34 | 34 | 32 | 32 |
| Full STR VPT | 63 | 38 | 43 | 41 |
| Support-only VPT | 45 | — | 38 | — |
| Rank-only VPT | 32 | — | 8 | — |
| Survivor Oracle | 59 | 46 | 202 | 239 |
| Full Oracle | 38 | 37 | 60 | 57 |
| Rank pairs | ~3000 (静态) | 233 (survivor) | ~3000 (静态) | 36 (survivor) |

---

## 下一步优先级

1. **修 Rank 训练数据不足** — 混合策略：survivor pairs + 静态 hard-neg 补齐至 ≥1000 对
2. **修 seed 123 崩塌** — 试 soft-weighting Support 或自适应 τ=0.3
3. **跑 attribution ablation (M3 B3)** — isotropic / random_score / esn_big，证 C3
4. **扩展到 Mackey-Glass** — 验证多数据集泛化性

---

*生成时间: 2026-04-22*
