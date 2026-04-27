# Query Pack

> Compressed wiki summary for /idea-creator. Max 8000 chars. Auto-generated.

## Project Direction (Bl-NN)
TDP-ESN: 用轨迹级概率分布 prior 在推理阶段修正 ESN 闭环多步预测的误差累积。保留 ESN 主干，前段信任 ESN，后段用 KL 散度约束选择与学到的轨迹分布最一致的候选。

## Top Gaps
- G1: 推理期轨迹级分布修正 ESN — 文献 NOT COVERED (unresolved)；Lorenz PoC 验证融合框架可行，但仍为单步分布
- G2: 自适应信任策略（前段确定性/后段概率）— 固定调度 α(t)=exp(-t/τ) 已 PoC (partial)；置信度驱动未做
- G3: 轨迹级 vs 单步分布 — 现有方法仅学单步 marginal (unresolved)

## Paper Clusters
_No papers ingested yet._

## Failed Ideas
- CADR-ESN v1: 学习 ESN 误差修正模型 → VPT 下降 61.8%。教训：不要学习"模型误差"，要学习"数据流形/分布"。训练时误差模式无法泛化到测试时。
- AMP-ESN: Score network + Langevin 投影 → VPT 仅 +8.8%。问题：每步都修正无信任机制；学习流形 p(y) 而非轨迹分布 p(y_{1:T})；投影强度难调优。
- Lorenz 时变融合 (2026-04-23, partial): α=exp(-t/τ) 固定调度让 RMSE 14.96→10.68，但"提升主要来自数据均值兜底"——后期样本均值退化为吸引子中心 [0,0,23.5]，不是真正的预测能力。教训：线性加权融合 + 单步 marginal 不够，必须上轨迹级建模 + KL 约束选候选。

## Top Papers
_No papers ingested yet._

## Active Chains
- G1 (轨迹级分布修正) → TDP-ESN 方法 → Lorenz 融合 PoC 表面成功但均值兜底 → 需要轨迹级建模 + KL 选候选
- G2 (自适应信任) → 固定 τ 已验证 → 待置信度驱动版本
- G3 (单步 vs 轨迹分布) → AMP-ESN / Lorenz BLR+RFF 均为单步 → 待 VAE/Flow/Diffusion 轨迹建模

## Open Unknowns
- Q1: 如何高效学习 p(y_{1:T})? VAE vs Flow vs Diffusion
- Q2: 推理时 KL 散度计算效率?
- Q3: T_trust 如何确定? 固定 vs 自适应 vs 学习 (Lorenz 用固定 τ=0.4s)
- Q4: 候选生成策略? Gaussian noise vs Langevin vs 分布采样
- Q5: 如何让融合均值不退化为数据均值？(Lorenz 实验暴露问题)

---
Last rebuilt: 2026-04-23
