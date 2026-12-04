# OriOT — CMI 传感器行为识别与协议驱动约束解码

> **中文**：本项目研究 Kaggle *CMI — Detect Behavior with Sensor Data* 竞赛中的行为识别问题。核心贡献是 **Quota-OT / OriOT 约束解码**：在完全相同的六成员后验概率上，仅改变解码规则，就能把 Hierarchical F1（H-F1）从 argmax 的 **0.8701** 提升到 **0.9021**（Quota-OT）和 **0.9385**（OriOT）。
>
> **English**: This repository studies behavior recognition for the Kaggle *CMI — Detect Behavior with Sensor Data* competition. Its main contribution is **Quota-OT / OriOT constrained decoding**: with the same frozen six-member posterior, changing only the decision rule raises Hierarchical F1 (H-F1) from **0.8701** (argmax) to **0.9021** (Quota-OT) and **0.9385** (OriOT).

论文/Paper：[`paper/main.pdf`](paper/main.pdf) · 论文源码/LaTeX source：[`paper/main.tex`](paper/main.tex) · 可复现产物/Reproducibility bundle：[`artifacts/stage6h/`](artifacts/stage6h/) · 复现入口/Reproduction driver：[`src/reproduce_stage6h.py`](src/reproduce_stage6h.py)

**语言 / Language:** [中文](#chinese) | [English](#english)

---

<a id="chinese"></a>

# 一、中文说明

## 1. 项目概览

本项目是一个完整的研究型代码库，覆盖：

1. 原始数据理解与缓存构建；
2. 多成员模型训练与 out-of-fold（OOF）后验生成；
3. 姿态（posture / orientation）预测；
4. 基于最优传输与 Hungarian 匹配的受试者级约束解码；
5. 统计显著性检验、消融实验、鲁棒性分析；
6. ICLR 风格论文、图表和数值表生成；
7. 可移植、可校验的 posterior bundle。

研究问题可以概括为：官方逐行 `argmax` 是逐样本决策，但 CMI 数据采集协议实际上给每个受试者施加了严格的**类别配额**和**（手势, 姿态）结构**。这些结构在训练时隐含存在，在公开测试文件中不可见。项目把这些协议知识转成解码约束，从而在不重新训练分类器的情况下提升 H-F1。

### 1.1 数据集

原始数据位于：

```text
cmi-detect-behavior-with-sensor-data/
├── train.csv
├── test.csv
├── train_demographics.csv
├── test_demographics.csv
└── kaggle_evaluation/
```

主要事实：

- 原始训练数据：81 个受试者、8,151 个序列、574,945 行；
- 传感器列：7 个 IMU、5 个 thermopile、320 个 ToF；
- 任务：18 个 gesture，其中 8 个 BFRB Target、10 个 Non-Target；
- 正式实验剔除 2 个倒置设备受试者 `SUBJ_045235`、`SUBJ_019262`，保留 79 个受试者、7,947 个序列；
- `test.csv` 不包含 `orientation`、`behavior`、`phase`、`gesture` 等标签/协议列，论文中的姿态头用于从传感器信号预测姿态；
- 数据文件体积较大，原始 CSV 已由 `.gitignore` 排除，不会进入版本库。

### 1.2 评估指标

官方 H-F1 定义为：

\[
\mathrm{H\text{-}F1}=0.5\times \mathrm{F1}_{binary}+0.5\times \mathrm{F1}_{macro(9)}
\]

其中：

- `binary`：Target vs. Non-Target；
- `macro(9)`：8 个 BFRB 类 + 折叠后的 `non_target` 类；
- `BFRB-8` 是额外诊断指标，不等于官方 macro(9)。

所有实验采用：

```python
StratifiedGroupKFold(
    n_splits=5,
    shuffle=True,
    random_state=42,
)
```

`groups` 为 `subject`，即同一受试者的所有序列只能出现在同一折中。可调参数（例如 OriOT 的 λ）采用 nested 选择：在其余 4 折上选择，再应用到 held-out fold。

---

## 2. 主要结果

下表来自 [`artifacts/stage6h/results/stage6h_freeze.json`](artifacts/stage6h/results/stage6h_freeze.json)，是当前论文的**权威数值来源**。

| 解码器 | H-F1 | Binary F1 | Macro F1 (9) | BFRB-8 | Accuracy |
|---|---:|---:|---:|---:|---:|
| Argmax | 0.870096 | 0.9938 | 0.7464 | 0.7160 | 0.7912 |
| Quota-OT | 0.902119 | 0.9972 | 0.8070 | 0.7835 | 0.8486 |
| OriOT（λ=0.5，nested） | **0.938527** | **0.9970** | **0.8801** | **0.8657** | **0.9003** |

补充统计：

- OriOT − Quota-OT：`+0.036408`；
- 5/5 folds 均提升；
- paired t-test：`t = 7.5105`，`p = 0.0016819`；
- Wilcoxon：`W = 0.0`，`p = 0.0625`（n=5 的 floor）；
- 配对 subject-level bootstrap，`B = 4000`：
  - Quota-OT 95% CI：`[0.8893, 0.9141]`
  - OriOT 95% CI：`[0.9259, 0.9500]`
  - Δ 95% CI：`[0.0307, 0.0420]`，`P(Δ ≤ 0) = 0`
- nested λ 在 5 折中均为 `0.5`。

> **重要**：历史运行中的权重和 OOF 文件曾丢失，因此当前论文统一报告**重建后 bundle** 的数值。CUDA 重训不保证逐位一致；`artifacts/stage6h/` 中的冻结 posterior 才是论文数值的权威来源。

---

## 3. 方法概述

### 3.1 统一解码框架

对每个受试者 \(s\)，构造 \(N_s\) 个 slot，并用 Hungarian 算法求解一次 balanced assignment。不同解码器只在 slot 结构和 cost 上不同。

- **Argmax**：逐行取最大概率，无受试者级约束。
- **Quota-OT**：slot 只含 gesture；每个受试者的 gesture 计数严格等于协议配额 \(\{8,6,2\}\)。cost 为：

\[
C_{i,g}=-\log P_{i,g}
\]

- **OriOT**：slot 为实际出现的 `(gesture, posture)` cell；cost 为：

\[
C_{i,(g,o)}=-\log P_{i,g}-\lambda\log P^{o}_{i,o}
\]

其中 \(P^{o}\) 是由 IMU 信号预测的姿态后验，λ 通过 nested CV 选择。

### 3.2 协议结构

每个受试者共有 102 个序列：

- 8 个 BFRB gesture + `Text on phone`：每个 8 条；
- `Pull air toward your face`、`Wave hello`、`Write name in air`：每个 6 条；
- 其余 6 个非目标 gesture：每个 2 条。

在 cell 层面，3,947 / 4,000 个实际出现的 `(subject, gesture, posture)` 三元组恰好包含 2 条序列，53 个包含 1 条。OriOT 利用的正是这个更细粒度的结构。

### 3.3 冻结 posterior

六个成员的概率平均构成所有解码器共享的后验：

| 成员 | 模型 | 冻结权重 |
|---|---|---:|
| `cnn_hier` | 多分支 residual SE-CNN，hierarchical head | 0.55 |
| `m43` | residual SE-CNN，seed family | 0.20 |
| `gbt_s` | sequence-level LightGBM | 0.15 |
| `m44` | residual SE-CNN，seed family | 0.10 |
| `tf42` | grouped Transformer | 0.10 |
| `m42` | residual SE-CNN，seed family | 0.05 |

权重按总和 1.15 归一化；由于所有 cost 共享同一尺度，归一化本身不改变 argmin。

---

## 4. 目录结构

```text
e:/cmi-detect/
├── README.md                               本说明文档
├── .gitignore                              忽略大文件、生成物和虚拟环境
├── artifacts/
│   └── stage6h/                            论文权威 posterior bundle
│       ├── posteriors/                     六个成员的 OOF 概率
│       ├── results/                        冻结解码结果与预测
│       ├── classes.json / groups.npy / labels.npy / ids.npy
│       ├── orientation_*.npy / orientation_meta.json
│       ├── sequence_meta.csv
│       ├── training_manifest.json          训练环境与配方
│       ├── run_manifest.json               bundle 文件清单
│       └── SHA256SUMS.txt                  校验和
├── src/                                    全部实验与复现脚本
├── paper/
│   ├── main.tex / main.pdf                 论文源码与编译结果
│   ├── figures/                            PDF / SVG / PNG 图
│   ├── tables/                             论文数值表
│   ├── redraw_figures.py                   从权威结果重绘主图
│   └── refs.bib / styles                   参考文献与 ICLR 样式
├── figure_audit/                           历史配图数值审计与快照
├── cmi-detect-behavior-with-sensor-data/   Kaggle 数据与官方 gateway
├── outputs/                                生成物；被 git 忽略
└── logs/                                   运行日志；被 git 忽略
```

`src/` 中的 70 多个脚本按前缀分阶段：

- `stage1_*`：数据理解；
- `stage2*`：成员训练、集成与诊断；
- `stage3*`：后处理、exact-quota 与代价函数搜索；
- `stage4*`：指标/统计/结构可信性审计；
- `stage5*`：论文图与补充实验；
- `stage6*`：姿态、Quota-OT、OriOT、统计与冻结；
- `stage7*`：替代 posterior / decoder 探索；
- `stage8*`：reviewer controls 与第二集成控制；
- `verify_*`：独立验证脚本；
- `reproduce_stage6h.py`：端到端重建和 bundle 校验入口。

---

## 5. 环境与依赖

代码在 Python 3.13.14 上开发。训练环境记录于 [`artifacts/stage6h/training_manifest.json`](artifacts/stage6h/training_manifest.json)：

- NumPy 2.5.3
- pandas 3.0.6
- scikit-learn 1.9.1
- SciPy 1.18.1
- matplotlib 3.11.2
- LightGBM 4.7.0
- seaborn 0.13.2
- PyTorch 2.14.0+cu126
- pyarrow ≥ 25

当前仓库中没有 `requirements.txt`，可按下列方式创建环境：

```powershell
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install --upgrade pip
.\.venv\Scripts\python.exe -m pip install `
    numpy==2.5.3 pandas==3.0.6 scikit-learn==1.9.1 scipy==1.18.1 `
    matplotlib==3.11.2 seaborn==0.13.2 lightgbm==4.7.0 pyarrow>=25
```

PyTorch 需按机器的 CUDA 版本从 PyTorch 官方索引安装；原训练环境为 `torch==2.14.0+cu126`，GPU 为 NVIDIA GeForce RTX 2080。若只做 bundle-only 复现，不需要 CUDA，也无需安装 Kaggle gateway 的可选依赖 `polars`。

重新编译论文需要 TeX Live 2026 或兼容的 `latexmk` / `pdflatex` / `bibtex` 工具链。

---

## 6. 数据准备

数据来自 Kaggle 公开比赛。已配置 Kaggle CLI 后，在项目根目录运行：

```powershell
kaggle competitions download `
  -c cmi-detect-behavior-with-sensor-data `
  -p cmi-detect-behavior-with-sensor-data
```

随后将下载的 zip 解压到 `cmi-detect-behavior-with-sensor-data/`，得到：

```text
train.csv
test.csv
train_demographics.csv
test_demographics.csv
```

建议解压后删除 zip 包，避免再次触发大文件推送问题。

> 注意：这些 CSV 被 `.gitignore` 忽略，不属于版本库。仅校验 `artifacts/stage6h` 时无需下载数据。

---

## 7. 快速开始

### 7.1 只验证论文结果（无需数据、无需 GPU）

```powershell
python src/reproduce_stage6h.py --verify-only
```

该命令会：

1. 校验 `artifacts/stage6h/SHA256SUMS.txt`；
2. 只从 bundle 加载 posterior、标签、组别和姿态概率；
3. 在 `logs/stage6h_bundle_check/` 重算所有科学字段；
4. 忽略运行时间等环境相关字段后，逐字段比对归档结果。

也可直接重算主表：

```powershell
python src/stage6h_freeze.py --bundle artifacts/stage6h
```

默认输出写入 `artifacts/stage6h/results/`；若需另存：

```powershell
python src/stage6h_freeze.py `
  --bundle artifacts/stage6h `
  --output-dir logs/my_replay
```

### 7.2 从原始数据完整重建

```powershell
python src/stage1_data_understanding.py
python -u src/reproduce_stage6h.py --dry-run
python -u src/reproduce_stage6h.py
```

完整重建会：

1. 必要时训练 Stage 2 LightGBM baseline；
2. 训练 `public_cnn` 与 `cnn_hier`；
3. 训练 `m42`、`m43`、`m44`；
4. 训练 `tf42` Transformer；
5. 训练 `gbt_s` LightGBM；
6. 验证所有 OOF 的形状、类别顺序、归一化与训练配方；
7. 冻结解码权重、导出 bundle；
8. 执行 SHA-256 与 bundle-only replay。

已完成的 fold 会复用缓存；`--skip-training` 可跳过训练，仅验证已有 posterior 并冻结/导出：

```powershell
python -u src/reproduce_stage6h.py --skip-training
```

---

## 8. 分阶段脚本说明

### Stage 1：数据理解

```powershell
python src/stage1_data_understanding.py
```

可选参数：

- `--data-dir DIR`：覆盖原始数据目录；
- `--out-dir DIR`：覆盖输出目录；
- `--no-cache`：不写 parquet 缓存。

输出：

```text
outputs/stage1/
├── stage1_metrics.json
├── stage1_report.md
├── train_sequence_index.csv
├── train_cache.parquet
├── class_distribution.csv
├── demographics_reference.csv
└── figures/
```

### Stage 2：成员训练与 OOF posterior

| 脚本 | 作用 |
|---|---|
| `stage2_modeling.py` | 基础 LightGBM、OOF 概率与 Stage 2 baseline |
| `stage2_deep_model.py` | 早期深度模型 baseline |
| `stage2b_improvements.py` | 惯用手镜像、倒置设备修正、modality dropout 等 |
| `stage2c_public_cnn.py` | 多分支 1D-SE-CNN；训练 `public_cnn`、`cnn_hier` |
| `stage2c_fusion.py` | CNN / LightGBM 融合诊断 |
| `stage2c_ensemble.py` | OOF 集成权重搜索 |
| `stage2c_tta.py` | TTA；支持 `--passes`、`--batch` |
| `stage2d_residual_diag.py` | 残差与错误结构诊断 |
| `stage2e_slevel.py` | sequence-level LightGBM；`--only-gbt-slevel` 生成 `gbt_s` |
| `stage2f_champion.py` | GPU-resident champion CNN；生成 `m42`、`m43`、`m44` |
| `stage2g_final_ensemble.py` | 最终集成权重与受试者排除 |
| `stage2h_pairwise_verifier.py` | 邻近 BFRB pair verifier |
| `stage2i_transformer.py` | grouped Transformer；生成 `tf42` |
| `stage2j_tf_ensemble.py` | Transformer 成员对集成上限的贡献 |

关键训练配方由 `reproduce_stage6h.py` 固定，所有成员使用 5 折 subject-disjoint CV。`cnn_hier` 的权威配置是 160 epochs；旧草稿中的 180 epochs 不采用。

### Stage 3：后处理与 exact-quota 解码

| 脚本 | 作用 |
|---|---|
| `stage3a_exp.py` | nested 后处理实验框架 |
| `stage3b_structural.py` | per-subject cap assignment |
| `stage3c_final.py` | cap 的 nested 验证 |
| `stage3d_retune.py` | structural decoding 下重搜权重 |
| `stage3e_search.py` | 坐标上升 + cap re-sweep |
| `stage3f_exact.py` | exact `{2,6,8}` gesture quota |
| `stage3g_tuned.py` | exact decoder 下的权重优化 |
| `stage3h_cost.py` | metric-aligned assignment cost |
| `stage3i_combine.py` | logit blend、assignment vote、两阶段组合 |
| `stage3j_addmember.py` | 更长训练的 Transformer 成员测试 |
| `stage3_result_analysis.py` | Stage 2 结果汇总报告 |

### Stage 4：可信性审计

- `stage4a_audit_metric.py`：独立重算官方 H-F1；
- `stage4b_audit_stats.py`：nested 作用域、配对检验、bootstrap、placebo；
- `stage4c_audit_struct.py`：结构先验、fidelity、oracle quota、CV/LB 差异；
- `stage4d_audit_ablation.py`：leave-one-member-out、split seed、消融。

### Stage 5：图表与补充实验

- `stage5a_figures.py`：ICLR 风格论文图；
- `stage5b_extra_exp.py`：class-prior correction、runtime、quota corruption、count-L1；
- `stage5c_paper_figures.py`：论文配图统一生成。

当前论文主图建议由权威 bundle 重绘：

```powershell
python paper/redraw_figures.py
```

### Stage 6：OriOT 主线

| 脚本 | 作用 |
|---|---|
| `stage6a_orientation.py` | 姿态 OOF 预测 |
| `stage6b_decoder.py` | argmax、Quota-OT、hard bucket、soft OriOT |
| `stage6c_stats.py` | paired bootstrap、多 split seed、消融 |
| `stage6d_final.py` | 权重重搜与 bundle 导出 |
| `stage6e_confirm.py` | joint nested 权重 + λ 确认 |
| `stage6f_stats.py` | 显著性、姿态误差敏感度、runtime |
| `stage6g_figures.py` | OriOT 图 |
| `stage6h_freeze.py` | 论文主表权威入口 |

注意：部分早期脚本的 docstring 仍保留过期物理描述（例如 world-frame gravity），最终论文以 sensor-frame attitude/acceleration 的结论为准。

### Stage 7：替代 posterior / decoder 探索

`stage7_*` 包含两成员 posterior、IFD、SDC-Posture、MAC、block-OriOT、SCQ、端到端 Sinkhorn OT、第二集成与 8 类专训模型。这些是控制实验和探索，不替代 Stage 6 的论文主结果。

其中：

```powershell
python src/stage7d_run_decoders.py outputs/stage7c
python src/stage7e_block_oriot.py outputs/stage7c
python src/stage7f_scq.py outputs/stage7c
```

### Stage 8：reviewer controls

- `stage8a_replication.py`：第二集成上的 decoder ladder；
- `stage8b_posture_features.py`：姿态信息来源与互信息消融；
- `stage8c_controls_headline.py`：在 headline posterior 上做控制与 ρ 腐蚀；
- `stage8d_synthetic_protocol.py`：合成协议相图；
- `stage8e_feature_baselines.py`：posture-as-feature 与 joint-cell baseline。

输出集中在 `outputs/stage8/*.json`。

### 独立验证脚本

- `verify_stage2.py`
- `verify_integrity.py`
- `verify_integrity2.py`
- `verify_integrity3.py`
- `verify_champion_constraint.py`
- `verify_orientation_pipeline.py`
- `reproduce_stage6h.py`

---

## 9. `artifacts/stage6h` bundle

bundle 是论文的可移植复现单元，位于 [`artifacts/stage6h/`](artifacts/stage6h/)，约 8.5 MB，包含：

```text
classes.json
groups.npy
ids.npy
labels.npy
orientation_meta.json
orientation_pred.npy
orientation_proba.npy
sequence_meta.csv
training_manifest.json
run_manifest.json
SHA256SUMS.txt
posteriors/
  cnn_hier.npy  m42.npy  m43.npy
  m44.npy       tf42.npy gbt_s.npy
results/
  stage6h_freeze.json
  stage6h_freeze_pred.npy
  stage6h_freeze_quotaot.npy
```

`training_manifest.json` 记录 Python / NumPy / PyTorch / CUDA 版本、GPU、随机种子、折划分与每个成员的完整训练命令。`SHA256SUMS.txt` 覆盖全部 bundle 文件。

`reproduce_stage6h.py --verify-only` 已在一个没有 `outputs/`、没有原始训练数据的隔离目录中通过验证，说明 bundle 可以独立复现论文数字。

---

## 10. 论文构建

从权威 bundle 重绘主图：

```powershell
python paper/redraw_figures.py
```

编译论文：

```powershell
cd paper
latexmk -pdf -interaction=nonstopmode -halt-on-error main.tex
```

输出为 `paper/main.pdf`。论文采用 ICLR 2026 版式，但这是课程项目，并未声称正式发表于 ICLR。

相关文件：

- `paper/main.tex`：论文源码；
- `paper/refs.bib`：参考文献；
- `paper/figures/`：图；
- `paper/tables/`：数值表；
- `paper/tex2preview.py`：HTML 预览生成；
- `paper/render_pdf.py`：PDF 渲染辅助。

---

## 11. 复现性设计

1. **固定划分**：所有实验使用 subject-grouped 5-fold CV，`random_state=42`。
2. **nested 参数选择**：λ 和权重在训练折上选择，再应用到 held-out fold。
3. **共享 posterior**：argmax、Quota-OT、OriOT 使用完全相同的冻结概率矩阵。
4. **确定性解码**：Hungarian assignment 由 SciPy `linear_sum_assignment` 给出。
5. **bundle 校验**：SHA-256 + 全字段 replay。
6. **训练配方约束**：`reproduce_stage6h.py` 会检查成员 OOF 的类别顺序、形状、概率属性与训练参数；不会用别的实验成员替代缺失成员。
7. **明确区分**：
   - bundle replay：逐字段精确可复现；
   - CUDA 重训：不保证 bitwise 一致，因此不替代归档 bundle。

---

## 12. 常见问题

### 12.1 为什么 fresh clone 里没有 `outputs/`？

`outputs/` 是体积很大的生成目录，已被 `.gitignore` 忽略。论文结果的权威副本在 `artifacts/stage6h/`，不需要 `outputs/` 即可校验。

### 12.2 为什么没有原始数据？

`train.csv` 等大文件被 `.gitignore` 忽略，需要从 Kaggle 下载。只做 bundle 验证无需下载。

### 12.3 为什么命令必须尽量从项目根目录运行？

许多早期脚本硬编码了 `E:/cmi-detect/...`。移动仓库后需更新这些路径。较新的 `reproduce_stage6h.py` 与 `stage6h_freeze.py` 使用 `Path(__file__).resolve().parents[1]`，可移植性更好。

### 12.4 完整重训需要多久？

取决于 GPU 和 CUDA 环境。训练涉及多个 CNN、Transformer 与 LightGBM，通常远慢于 bundle replay。若只需要审稿复现，使用 `--verify-only`。

### 12.5 SHA 校验失败怎么办？

说明 bundle 中至少一个文件被修改或下载不完整。不要手动编辑 `artifacts/stage6h/`；从版本库重新检出该目录。

### 12.6 为什么论文数字与旧草稿不一致？

原历史 posterior 文件曾丢失，当前论文使用重建后的冻结 bundle。所有正文、表格和图都已同步到这组可复现数字。

---

## 13. 范围与限制

- 方法在单一 CV split 上反复开发，存在方法选择偏差；
- 姿态模型在公开数据上评估，未验证真实线上 gateway 的动态顺序；
- 解码器假设可获得完整受试者序列块，不是严格 online 算法；
- 协议先验来自本竞赛采集设计，外推到其他数据集需重新验证；
- 项目是课程研究，不是生产级服务。

---

## 14. 作者与数据声明

论文作者：LI Huanrong（SID 60394645），City University of Hong Kong。

竞赛数据由 Kaggle / CMI 公开提供，本项目未修改原始数据，也未使用私有排行榜提交结果作为训练标签。论文成果为课程项目用途。

**Continue in English / 切换到英文：** [English](#english)

---

<a id="english"></a>

# English Documentation

## 1. Overview

This repository contains the complete research pipeline for the Kaggle **CMI — Detect Behavior with Sensor Data** competition. Its central claim is that protocol-aware constrained decoding can substantially improve Hierarchical F1 without changing the underlying classifier posterior.

The repository includes:

1. raw-data understanding and cache construction;
2. multi-member training and out-of-fold posterior generation;
3. posture / orientation prediction;
4. optimal-transport and Hungarian constrained decoding;
5. significance tests, ablations, and robustness analyses;
6. an ICLR-style paper with figures and numeric tables;
7. a portable, checksummed posterior bundle for reproducibility.

The key observation is that per-row `argmax` ignores the acquisition protocol. Each subject has an exact gesture multiset and a highly regular `(gesture, posture)` cell structure. The project converts those constraints into a balanced assignment problem and solves it independently for each subject.

### 1.1 Dataset

Raw data belongs in:

```text
cmi-detect-behavior-with-sensor-data/
├── train.csv
├── test.csv
├── train_demographics.csv
├── test_demographics.csv
└── kaggle_evaluation/
```

Dataset facts:

- 81 subjects, 8,151 sequences, and 574,945 rows before exclusions;
- 7 IMU, 5 thermopile, and 320 ToF sensor channels;
- 18 gestures: 8 BFRB Target classes and 10 Non-Target classes;
- the final experiments exclude `SUBJ_045235` and `SUBJ_019262` because of inverted-device collection, leaving 79 subjects and 7,947 sequences;
- `test.csv` omits labels and posture columns;
- large CSV files are ignored by Git and must be downloaded from Kaggle.

### 1.2 Metric

The official metric is:

\[
\mathrm{H\text{-}F1}=0.5\times \mathrm{F1}_{binary}+0.5\times \mathrm{F1}_{macro(9)}
\]

`binary` is Target vs. Non-Target; `macro(9)` averages 8 BFRB classes plus one collapsed non-target class. `BFRB-8` is a separate diagnostic metric.

Every experiment uses subject-grouped five-fold CV:

```python
StratifiedGroupKFold(
    n_splits=5,
    shuffle=True,
    random_state=42,
)
```

Tunable parameters are selected nestedly: they are chosen on four training folds and evaluated on the held-out fold.

---

## 2. Main results

The authoritative numbers are stored in [`artifacts/stage6h/results/stage6h_freeze.json`](artifacts/stage6h/results/stage6h_freeze.json).

| Decoder | H-F1 | Binary F1 | Macro F1 (9) | BFRB-8 | Accuracy |
|---|---:|---:|---:|---:|---:|
| Argmax | 0.870096 | 0.9938 | 0.7464 | 0.7160 | 0.7912 |
| Quota-OT | 0.902119 | 0.9972 | 0.8070 | 0.7835 | 0.8486 |
| OriOT, nested λ=0.5 | **0.938527** | **0.9970** | **0.8801** | **0.8657** | **0.9003** |

Additional statistics:

- OriOT − Quota-OT: `+0.036408`;
- improvement in 5/5 folds;
- paired t-test: `t = 7.5105`, `p = 0.0016819`;
- Wilcoxon: `W = 0.0`, `p = 0.0625`;
- paired subject-level bootstrap with `B = 4000`:
  - Quota-OT 95% CI: `[0.8893, 0.9141]`
  - OriOT 95% CI: `[0.9259, 0.9500]`
  - Δ 95% CI: `[0.0307, 0.0420]`, `P(Δ ≤ 0) = 0`
- nested λ is `0.5` in all five folds.

> The original historical weights and OOF arrays were lost. The paper therefore reports the rebuilt frozen bundle. CUDA retraining is not guaranteed to be bitwise identical; `artifacts/stage6h/` is the source of truth.

---

## 3. Method

### 3.1 Decoding framework

For each subject \(s\), the decoder constructs \(N_s\) slots and solves one balanced assignment with the Hungarian algorithm.

- **Argmax** performs independent per-row classification.
- **Quota-OT** uses gesture-only slots and enforces the exact per-subject gesture quota \(\{8,6,2\}\):

\[
C_{i,g}=-\log P_{i,g}
\]

- **OriOT** uses realised `(gesture, posture)` cells and adds a posture likelihood term:

\[
C_{i,(g,o)}=-\log P_{i,g}-\lambda\log P^{o}_{i,o}
\]

Here \(P^o\) is predicted from IMU signals, and λ is selected nestedly.

### 3.2 Protocol structure

Each subject has 102 sequences:

- 8 sequences for each of 8 BFRB gestures plus `Text on phone`;
- 6 sequences for each of `Pull air toward your face`, `Wave hello`, and `Write name in air`;
- 2 sequences for each of the remaining six non-target gestures.

At the cell level, 3,947 of 4,000 realised `(subject, gesture, posture)` triples contain exactly two sequences, while 53 contain one.

### 3.3 Frozen posterior

All decoders consume the same six-member probability average:

| Member | Model | Frozen weight |
|---|---|---:|
| `cnn_hier` | residual SE-CNN with hierarchical head | 0.55 |
| `m43` | residual SE-CNN, seed family | 0.20 |
| `gbt_s` | sequence-level LightGBM | 0.15 |
| `m44` | residual SE-CNN, seed family | 0.10 |
| `tf42` | grouped Transformer | 0.10 |
| `m42` | residual SE-CNN, seed family | 0.05 |

Weights are normalised by their sum, 1.15. This global scaling does not change any assignment.

---

## 4. Repository layout

```text
e:/cmi-detect/
├── README.md
├── .gitignore
├── artifacts/stage6h/                  authoritative posterior bundle
├── src/                                experiment and reproduction scripts
├── paper/
│   ├── main.tex / main.pdf
│   ├── figures/
│   ├── tables/
│   └── redraw_figures.py
├── figure_audit/                       historical figure-number audit
├── cmi-detect-behavior-with-sensor-data/
├── outputs/                            generated; ignored by Git
└── logs/                               generated; ignored by Git
```

The `src/` scripts are grouped by prefix:

- `stage1_*`: data understanding;
- `stage2*`: member training and diagnostics;
- `stage3*`: post-processing and exact-quota decoding;
- `stage4*`: metric, statistical, and structural audits;
- `stage5*`: figures and supplemental experiments;
- `stage6*`: posture, Quota-OT, OriOT, statistics, and freezing;
- `stage7*`: alternative posteriors and decoders;
- `stage8*`: reviewer controls and second-ensemble controls;
- `verify_*`: independent checks;
- `reproduce_stage6h.py`: end-to-end rebuild and verification.

---

## 5. Environment

Development used Python 3.13.14. The recorded training environment is in [`artifacts/stage6h/training_manifest.json`](artifacts/stage6h/training_manifest.json):

- NumPy 2.5.3
- pandas 3.0.6
- scikit-learn 1.9.1
- SciPy 1.18.1
- matplotlib 3.11.2
- LightGBM 4.7.0
- seaborn 0.13.2
- PyTorch 2.14.0+cu126
- pyarrow ≥ 25

Create an environment with:

```powershell
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install --upgrade pip
.\.venv\Scripts\python.exe -m pip install `
    numpy==2.5.3 pandas==3.0.6 scikit-learn==1.9.1 scipy==1.18.1 `
    matplotlib==3.11.2 seaborn==0.13.2 lightgbm==4.7.0 pyarrow>=25
```

Install a PyTorch wheel matching your CUDA setup. The recorded environment used `torch==2.14.0+cu126` and an NVIDIA GeForce RTX 2080. Bundle-only verification does not require CUDA or raw data. A TeX Live 2026 compatible toolchain is needed only to rebuild the PDF.

---

## 6. Data preparation

With Kaggle CLI configured:

```powershell
kaggle competitions download `
  -c cmi-detect-behavior-with-sensor-data `
  -p cmi-detect-behavior-with-sensor-data
```

Extract the archive into `cmi-detect-behavior-with-sensor-data/` so that the four CSV files are present. Remove the downloaded archive after extraction to avoid accidentally committing a large file.

The CSV files are ignored by `.gitignore`. They are not needed for bundle-only verification.

---

## 7. Quick start

### 7.1 Verify the paper result only

No raw data and no GPU are required:

```powershell
python src/reproduce_stage6h.py --verify-only
```

This command:

1. validates every file against `SHA256SUMS.txt`;
2. loads only posterior arrays, labels, group IDs, and posture probabilities from the bundle;
3. replays all scientific fields in `logs/stage6h_bundle_check/`;
4. compares the replay against the archived JSON, ignoring only runtime and provenance metadata.

Recompute the main table directly with:

```powershell
python src/stage6h_freeze.py --bundle artifacts/stage6h
```

Use a custom output location if desired:

```powershell
python src/stage6h_freeze.py `
  --bundle artifacts/stage6h `
  --output-dir logs/my_replay
```

### 7.2 Full rebuild from raw data

```powershell
python src/stage1_data_understanding.py
python -u src/reproduce_stage6h.py --dry-run
python -u src/reproduce_stage6h.py
```

The full driver:

1. trains the Stage 2 LightGBM baseline if needed;
2. trains `public_cnn` and `cnn_hier`;
3. trains `m42`, `m43`, and `m44`;
4. trains `tf42`;
5. trains `gbt_s`;
6. validates shapes, class order, normalisation, and training recipes;
7. freezes decoder weights and exports the bundle;
8. verifies checksums and performs a bundle-only replay.

Completed folds are reused. To validate existing posteriors without retraining:

```powershell
python -u src/reproduce_stage6h.py --skip-training
```

---

## 8. Stage-by-stage scripts

### Stage 1: data understanding

```powershell
python src/stage1_data_understanding.py
```

Options include `--data-dir DIR`, `--out-dir DIR`, and `--no-cache`.

Outputs are written to `outputs/stage1/`, including metrics JSON, a Markdown report, the sequence index, a parquet cache, numeric tables, and figures.

### Stage 2: members and OOF posteriors

Key scripts:

- `stage2_modeling.py`: baseline LightGBM and OOF probabilities;
- `stage2_deep_model.py`: early deep baseline;
- `stage2b_improvements.py`: handedness mirroring, inverted-device correction, modality dropout;
- `stage2c_public_cnn.py`: multi-branch 1D SE-CNN members;
- `stage2c_fusion.py`, `stage2c_ensemble.py`, `stage2c_tta.py`: fusion and TTA;
- `stage2d_residual_diag.py`: residual diagnostics;
- `stage2e_slevel.py`: sequence-level LightGBM and `gbt_s`;
- `stage2f_champion.py`: champion CNN members `m42/m43/m44`;
- `stage2g_final_ensemble.py`: ensemble weighting;
- `stage2h_pairwise_verifier.py`: pairwise BFRB verification;
- `stage2i_transformer.py`: grouped Transformer `tf42`;
- `stage2j_tf_ensemble.py`: contribution of the Transformer member.

The authoritative recipes are fixed in `reproduce_stage6h.py`. In particular, the paper specifies **160 epochs** for `cnn_hier`; an older scratch note mentioning 180 epochs is superseded.

### Stages 3–5: analysis and figures

- Stage 3 scripts study caps, exact quotas, cost functions, weight search, and decoder combinations.
- Stage 4 scripts independently audit the metric, statistics, structure, and ablations.
- Stage 5 scripts generate figures and supplemental experiments.

Main figures should be regenerated from the authoritative bundle:

```powershell
python paper/redraw_figures.py
```

### Stage 6: OriOT main line

- `stage6a_orientation.py`: posture OOF predictions;
- `stage6b_decoder.py`: argmax, Quota-OT, hard bucket, soft OriOT;
- `stage6c_stats.py`: paired tests, bootstrap, ablations;
- `stage6d_final.py`: weight refinement;
- `stage6e_confirm.py`: joint nested weight and λ confirmation;
- `stage6f_stats.py`: significance, posture-error sensitivity, runtime;
- `stage6g_figures.py`: OriOT figures;
- `stage6h_freeze.py`: authoritative paper-result entry point.

Some early docstrings contain obsolete physical explanations. The final paper is authoritative.

### Stages 7–8: exploratory and reviewer controls

Stage 7 contains alternative posteriors, IFD, SDC-Posture, MAC, block-OriOT, SCQ, end-to-end Sinkhorn OT, a second ensemble, and BFRB-only models. These are controls and explorations, not replacements for the Stage 6 result.

Stage 8 contains reviewer controls such as second-ensemble replication, posture-feature analysis, headline-posterior controls, synthetic protocol experiments, and feature-level baselines.

---

## 9. Reproducibility bundle

The portable bundle is [`artifacts/stage6h/`](artifacts/stage6h/) and is about 8.5 MB:

```text
classes.json
groups.npy
ids.npy
labels.npy
orientation_meta.json
orientation_pred.npy
orientation_proba.npy
sequence_meta.csv
training_manifest.json
run_manifest.json
SHA256SUMS.txt
posteriors/
  cnn_hier.npy  m42.npy  m43.npy
  m44.npy       tf42.npy gbt_s.npy
results/
  stage6h_freeze.json
  stage6h_freeze_pred.npy
  stage6h_freeze_quotaot.npy
```

`training_manifest.json` records versions, GPU, seed, split protocol, and every member recipe. `SHA256SUMS.txt` covers all bundle files.

The `--verify-only` flow has been tested in an isolated copy without `outputs/` or raw training data, confirming that the bundle independently reproduces the paper results.

---

## 10. Building the paper

Regenerate the main figures:

```powershell
python paper/redraw_figures.py
```

Build the PDF:

```powershell
cd paper
latexmk -pdf -interaction=nonstopmode -halt-on-error main.tex
```

The output is `paper/main.pdf`. The manuscript uses the ICLR 2026 format but is a course project, not a published ICLR paper.

---

## 11. Reproducibility policy

1. All experiments use the same subject-grouped five-fold split with seed 42.
2. Tunable parameters are selected nestedly.
3. All decoders share the exact same frozen posterior matrix.
4. Decoding is deterministic through SciPy's Hungarian solver.
5. The bundle is verified by SHA-256 and full-field replay.
6. The reproduction driver validates OOF shapes, class order, probability validity, and training arguments.
7. Bundle replay is exact; CUDA retraining is explicitly not promised to be bitwise identical.

---

## 12. Troubleshooting

### No `outputs/` in a fresh clone

`outputs/` contains large generated files and is ignored by Git. The authoritative result is in `artifacts/stage6h/` and can be verified without `outputs/`.

### No raw data

Download the CSV files from Kaggle as described above. They are intentionally excluded from version control.

### Scripts fail after moving the repository

Many older scripts hard-code `E:/cmi-detect/...`. Update those constants if the repository is moved. The newer reproduction entry points derive the root from `__file__`.

### Full training is slow

Use `python src/reproduce_stage6h.py --verify-only` for reviewer-style verification. Full training requires a suitable CUDA GPU.

### SHA verification fails

At least one bundle file changed or is incomplete. Re-checkout `artifacts/stage6h/` from Git instead of editing it manually.

### Paper numbers differ from an old draft

The historical posterior was lost. The current manuscript, tables, and figures were synchronised to the rebuilt frozen bundle.

---

## 13. Scope and limitations

- The method was repeatedly developed on one CV split, so some method-selection bias remains.
- The posture model was evaluated on offline folds; the online Kaggle gateway randomises sequence order.
- The decoder assumes a complete subject block and is therefore not strictly online.
- The protocol prior is specific to this dataset and should not be transferred without validation.
- This is an academic course project, not a production system.

---

## 14. Author and data statement

Author: LI Huanrong (SID 60394645), City University of Hong Kong.

The competition data is publicly provided by Kaggle / CMI. The original data was not modified, and no private leaderboard submissions were used as training labels. This work is intended for academic coursework.

**切换回中文 / Back to Chinese：** [中文](#chinese)
