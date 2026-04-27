# Research Wiki Log

> Append-only timeline of all wiki mutations.

---

- **2026-04-21T00:00:00Z** — Wiki initialized for project Bl-NN (TDP-ESN: Trajectory Distribution Prior for Echo State Networks)
- **2026-04-21T01:00:00Z** — Idea Discovery v3: 基于 4 轮 pilot 实验生成 5 个新方向，推荐 CTE-ESN (条件 EBM + 多 Reservoir)
- **2026-04-22T00:00:00Z** — STR-ESN 实验总结写入 wiki：Wave 1 (L63 × 3 seeds, 4 variants) + Enhanced (2-round hard-neg mining + survivor-based rank)。5 项成功 (C1/C2 通过, proposal 上界高, Support 收敛好, hard-neg 提升 oracle)，5 项失败 (seed123 崩塌, Rank 数据不足, enhanced seed42 退步, utilization 极低, Support 过度放松)
- **2026-04-23T00:00:00Z** — Lorenz 混合预测 PoC 写入 wiki：纯 ESN / 贝叶斯 BLR+RFF / 时变融合 (α=exp(-t/τ), τ=0.4s) 三模型对比。融合 RMSE 10.68 vs 纯 ESN 14.96 (-29%)，但诚实记录"提升主要来自数据均值兜底"。G2 status: unresolved → partial (固定调度已验证, 置信度驱动未做)。
- **2026-04-23T01:00:00Z** — Web viewer 安装 (/research-wiki view)。部署 index.html + app.js + styles.css 静态查看器到 research-wiki/。模板已入 skill 的 templates/，可跨项目复用。浏览方式: `cd research-wiki && python -m http.server 8000` → 打开 http://localhost:8000
