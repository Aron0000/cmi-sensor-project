# CMI-Detect 项目长期笔记

## 项目
Kaggle「CMI - Detect Behavior with Sensor Data」课程项目，四阶段：数据理解 → 建模 → 结果分析 → ICLR 报告。数据：`E:/cmi-detect/cmi-detect-behavior-with-sensor-data/`。

## 环境
- venv `E:/cmi-detect/.venv`（pandas 3.0.6, numpy 2.5.3, sklearn 1.9.1, lightgbm 4.7.0, pyarrow 25）
- **目录已于 2026-11-18 整理**：全部 49 个 `stage*/verify*/investigate*` 脚本移入 `src/`，日志移入 `logs/`。运行：`cd /e/cmi-detect && ./.venv/Scripts/python.exe src/<script>.py`（**必须从项目根目录运行**：脚本间平级 import + 多数用 `E:/cmi-detect/...` 绝对路径）。新 README.md / requirements.txt 已建。
- 隐藏目录 `.thesis_read` 已重命名为 `figure_audit/`（配图数据反推脚本与 JSON；`paper/redraw_figures.py` 已同步改路径）。旧 `preview.pdf` 归档为 `paper/preview_legacy_20261011.pdf`。
- 快速数据加载用 `outputs/stage1/train_cache.parquet`（123.7MB），避免重复读 1.12GB CSV。

## 关键实测结论（Stage 1，勿再重复计算）
- 574,945 行 × 341 列；8,151 序列 × 81 受试者；预测粒度=序列（每序列唯一 gesture，18 类）。
- 8 Target(BFRB) + 10 Non-Target，gesture→type 严格 1:1；Target:Non-Target = 5113:3038。
- ToF 双重缺失：-1 哨兵 57.5% + 硬 NaN 1.9%；96 序列 ToF+THM 同时缺失（IMU-only 预演）。
- 采样频率不可从数据推导（无时间戳），特征须以"样本数"为单位。
- phase 数据中只有 {Gesture, Transition}（官方文档写三种，与数据不符）。
- pandas 3.0 坑：agg 不接受 "25%" 字符串；含 NaN 列不能 dtype=int16。

## 用户偏好
- 中文交流；要真实数值、禁止编造；分阶段确认制；紧凑极简 UI 偏好（408 项目）。

## ICLR 2026 版式要点（本项目论文已按此实现，2026-10-20 核对官方模板）
- 正文上限 **9 页**（初稿，超页 desk-reject；rebuttal/camera-ready 才 10 页）；参考文献 + 附录无限；Reproducibility / Ethics / **LLM Disclosure** / Acknowledgements 不计页数；LLM 未披露可被 desk-reject。
- style：`iclr2026_conference.sty/.bst`，选项 `submission`(默认,匿名+行号)/`preprint`/`final`；已用 `\iclrfinalcopy`（显示作者，非匿名）。
- 正文矩形 5.5in × 9in，左右边距 1.5in，上下 1in；10pt Times、11pt 基线；标题 17pt small-caps 左对齐；一级标题 12pt small-caps（前 1 行距），二级 10pt small-caps（前 1/2 行距）。
- **段落无首行缩进，段间 1/2 行距（5.5pt）**（与默认 article 相反，勿改回 `\parskip=0`）。
- 引用 **作者-年制**（natbib，`\citep`→(Kuhn, 1955)），未引用条目不出现在参考文献；图/表正文连续编号，附录 A1/A2…；附录在参考文献后。
- **TeX Live 2026 已装**：`/e/TexLive/texlive/2026/bin/windows/`（latexmk/pdflatex/pdftoppm 可用），`paper/` 用真实官方 style 编译成功（2026-10-21）。
- **当前状态（`paper/main.pdf`）**：15 页 = 正文恰好 9 页（Conclusion 完整在第 9 页）+ 声明 + References + 附录 A–E；Overfull/Warning/Error 全 0，Underfull=1（附录轻量）。HTML 管线（tex2preview.py/render_pdf.py）仍保留作预览备用。
- 浮动体全部 `[ht]`/`[htbp]`；附录 hyperref 锚点用 `\theHfigure/\theHtable` 加 A 前缀；`\usepackage[hyphens]{url}` 修 URL 溢出。
- 预览器已修：`\subsection` 的 sec: 引用编号（否则 "Section 4.3" 错显示为 "Section 4"）。
