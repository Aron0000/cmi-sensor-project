# CMI-Detect 项目长期笔记

## 项目
Kaggle「CMI - Detect Behavior with Sensor Data」课程项目，四阶段：数据理解 → 建模 → 结果分析 → ICLR 报告。数据：`E:/cmi-detect/cmi-detect-behavior-with-sensor-data/`。

## 环境
- venv `E:/cmi-detect/.venv`（pandas 3.0.6, numpy 2.5.3, sklearn 1.9.1, lightgbm 4.7.0, pyarrow 25）
- 运行：`cd /e/cmi-detect && ./.venv/Scripts/python.exe <script>`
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
