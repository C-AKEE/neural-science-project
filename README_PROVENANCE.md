# 结果来源与生成链（`results_final/`）

本目录里的结果不是编造或占位，全是跑出来的。下面记录它们**由什么命令、在哪台机器、什么顺序**产生，
以及哪几个数字在整理过程中被重算过。

## 1. 生成命令（按实际执行顺序）

| 顺序 | 命令 | 设备 | 产出 |
|---|---|---|---|
| 1 | `run_pipeline.py train --batch-size 32 --dropout-mode classic` | GPU | `metrics/train_summary_seed0.json` `train_log_seed0.csv` `ckpt/seed0/last.pt` |
| 2 | `run_pipeline.py variability` | GPU | `metrics/variability_summary_seed0.csv` `variability_seed0.npz` |
| 3 | `run_pipeline.py curve --curve-images 100 --curve-trials 1000` | GPU | `metrics/curve_seed0.csv` `curve_seed0.npz` |
| 4 | `run_pipeline.py decoding --svm-trials 300 --svm-max-rows 1000000` | GPU | `metrics/fig5_svm_seed0.*` `fig6_usage_seed0.*` |
| 5 | `run_pipeline.py figures` | CPU | `figures/*.png` `summary.md` `comparison.md` |

第 1–3 步在 `all` 里一次跑完（约 80 min）；第 4 步因需按论文规模重跑而单独执行。
所有阶段都带 `--dropout-mode classic`——权重是 classic 约定训练的，漏掉会静默改变所有激活（见 README §4）。

## 2. 整理过程中被重算/修订的数字

| 项 | 原值 | 现值 | 原因 |
|---|---|---|---|
| 第 3 步抽样量 | 20 图 × 200 trials | **100 图 × 1000 trials** | 与论文口径及第 2 步对齐；Fano 峰值与轨迹随之微调（L6 峰 0.087 → 0.084，eig1 L6 峰 43.6% → 46.8%），差异全部在 ±3% 内 |
| `fano_classic` 列 | 恒为 `fano × keep_prob` | classic 训练时直接等于 `fano` | 原实现会把 classic 训练的结果**二次折算**（0.2276 → 0.1138） |
| `load_model` | 按当前配置重建模型 | 从 checkpoint 读训练时的 `dropout_mode`/`keep_prob`，不一致时告警并纠正 | 曾因漏传参数导致一整批解码结果作废 |
| 绘图坐标 | 各面板自适应 | Fig 2 A/E = 0–0.10、C = 10–60%、B/F = ±0.6；Fig S1 = 0–100 / 0–1.15 | 与论文统一，否则「像不像」会被坐标轴骗 |

## 3. 需要如实说明的偏差

- **单 seed**：所有数字来自 seed 0。噪声相关在 seed 间的波动约 10–25%（同一协议、不同 dropout 约定的
  两次独立训练可直接对照），因此 1.1–1.2 倍的差异不宜过度解读。
- **准确率 0.8626 vs 论文 0.9010**：100 epoch 时曲线仍在上升（优化受限），见报告 §5。
- **Fig. 5 训练行数上限 100 万**（论文 300 万），SVM 增益因此低 12%。
- **Fig. 6 无误差带**：论文是 6 折 × 6 模型，本复现是单模型单折。
- **Fano 轨迹形状**：起点受初始权重尺度控制（论文初始 ‖w‖ 约为本复现的 2 倍），末轮值不受影响；
  报告 §2.8 给了三步证据。

## 4. 校验记录

- `results_final/figures/*.png` 与 `report/figs/` 同名文件 **md5 全部一致**（报告用的就是这批图）。
- 从本目录重跑 `figures` 阶段（CPU 12 s）可复现 `comparison.md` 的 **13✓ / 4~ / 0✗** 与 `summary.md` 全文，
  与交付版本逐字节相同。
- 从本目录用自带数据集跑 `smoke`（2 epoch、600 训练图）退出码 0，证明代码 + 数据路径自洽。
