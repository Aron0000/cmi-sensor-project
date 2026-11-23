# CMI — Detect Behavior with Sensor Data

课程项目：面向 Kaggle *CMI - Detect Behavior with Sensor Data* 竞赛的可复现研究。
核心贡献是**协议驱动的约束解码**（Quota-OT / OriOT）：在完全相同的后验概率上，
仅改变解码器即可把 Hierarchical F1 从 argmax 的 0.8720 提升到 0.9416。
最终报告见 [`paper/main.pdf`](paper/main.pdf)（ICLR 2026 版式，正文 9 页）。

## 目录结构

```
.
├── src/            # 全部实验脚本（stage1_* – stage6h_*，49 个）
├── logs/           # 各阶段训练 / 重跑日志（8 个）
├── outputs/        # 实验产物（OOF 概率、权重、统计 JSON；体积大，未纳入版本控制）
├── paper/          # LaTeX 源、图表、参考文献与辅助脚本
│   ├── main.tex        # 论文主文件（ICLR 2026 官方样式）
│   ├── figures/        # 矢量插图（PDF/SVG/PNG）
│   ├── tables/         # 论文数值（JSON/CSV）
│   └── redraw_figures.py / figure_audit/  # 配图重绘与数据反推
├── figure_audit/   # 从原始 SVG 反推配图数值的脚本与数据快照
└── cmi-detect-behavior-with-sensor-data/   # 竞赛原始数据（大文件未纳入版本控制）
```

> `src/` 内的脚本**必须统一从项目根目录运行**：脚本间以平级模块互相 import
> （如 `import stage2f_champion`），且多数脚本使用 `E:/cmi-detect/...` 绝对路径，
> 因此在其他工作目录下执行会导致产物路径错误。

## 环境

Python 3.13，依赖版本见 [`requirements.txt`](requirements.txt)。
已配置虚拟环境 `.venv/`，激活后运行：

```bash
# Windows (Git Bash)
source .venv/Scripts/activate
./.venv/Scripts/python.exe src/<script>.py
```

需要 LaTeX 重新编译论文时，使用 TeX Live 2026
（`/e/TexLive/texlive/2026/bin/windows/`）的 `latexmk -pdf paper/main.tex`。

## 实验流程

脚本按前缀分阶段，对应论文的方法推进顺序：

| 阶段 | 代表脚本 | 作用 |
|---|---|---|
| Stage 1 | `stage1_data_understanding.py` | 数据理解：规模、类别、传感器缺失模式、采样协议反推 |
| Stage 2 | `stage2_modeling.py` → `stage2j_tf_ensemble.py` | 建模与成员搜索：LightGBM、1D-CNN、Transformer、集成与 TTA |
| Stage 3 | `stage3_result_analysis.py` → `stage3j_addmember.py` | 结果分析、代价函数整定与成员组合 |
| Stage 4 | `stage4a_audit_metric.py` – `stage4d_audit_ablation.py` | 可信度审计：指标定义、统计检验、结构验证、消融 |
| Stage 5 | `stage5a_figures.py` – `stage5c_paper_figures.py` | 论文配图与表格数值生成 |
| Stage 6 | `stage6a_orientation.py` – `stage6h_freeze.py` | 姿态预测、OriOT 解码、显著性检验、权重冻结确认 |

`verify_*.py` 与 `investigate_stage2b.py` 为独立的完整性校验与诊断脚本。

## 可复现性

- 所有成员模型固定 `SEED=42`，使用按受试者分组的 `StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=42)`；
- 解码器为确定性算法（每次调用 `scipy.optimize.linear_sum_assignment`），不依赖随机种子；
- 论文中的每个数值都可由上述流水线重新生成；配图的精确数值另在 `figure_audit/` 中留档。
- 竞赛数据由主办方公开发布，本项目未作修改，也未使用任何排行榜提交结果。

## 诚信说明

[`INTEGRITY_AUDIT.md`](INTEGRITY_AUDIT.md) 记录了论文数值与实验产物的一致性核查
过程与发现，包括一处统计方法上的保守估计问题（配对/非配对 bootstrap），
供评审与复核参考。
