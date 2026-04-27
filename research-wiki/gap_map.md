# Gap Map

> Known field gaps with stable IDs. Referenced by papers and ideas.

---

## G1: 推理期轨迹级分布修正 ESN

**Status**: unresolved  
**Description**: 没有现有工作将轨迹级分布 prior 与 ESN 在推理阶段 per-step 动态融合来修正闭环递归预测的误差累积。  
**Evidence**: LITERATURE_LANDSCAPE.md (2026-04-21) 确认 "NOT COVERED"  
**Linked ideas**: —  
**Linked papers**: —

## G2: 自适应信任策略 (前段确定性 / 后段概率)

**Status**: partial (固定调度已验证, 置信度驱动未做)  
**Description**: 现有概率 ESN 方法（BD-EESN, ESGP）对所有步数一视同仁，缺乏根据预测置信度动态切换确定性/概率模式的机制。  
**Evidence**: ResCP 给区间但不修改 rollout; BD-EESN 输出 marginal 但不用于修正  
**PoC (2026-04-23)**: `lorenz_hybrid.m` 用 α(t)=exp(-t/τ) 固定调度融合 ESN + BLR, RMSE 14.96 → 10.68。证明框架可行, 但真正"自适应"(依据置信度) 仍 open。详见 [experiments/lorenz_hybrid_summary.md](experiments/lorenz_hybrid_summary.md)  
**Linked ideas**: —  
**Linked papers**: —

## G3: 轨迹级 vs 单步分布用于长时域预测

**Status**: unresolved  
**Description**: 现有方法学习单步 marginal p(y_t)，缺乏对轨迹联合分布 p(y_{1:T}) 的建模来捕捉长程依赖。  
**Evidence**: AMP-ESN 学习流形 p(y) 而非轨迹分布，效果有限 (+8.8%)  
**Linked ideas**: —  
**Linked papers**: —
