# Dropout 引起的相关变异——复现代码与结果

> **2026-11-26 校正说明：** 下文的原报告、命令及 13/17 判定是历史记录，不代表修正后的实验。Fig. 4、Fig. S6、第一模态残差、D7d 和最后一层 BN 已修正；新训练以验证集选权重。请先看 [修复、配对复算与受控实验报告](report/06_估计器修正与协方差干预.md)，新运行使用独立输出目录，不要覆盖历史权重。

复现 Pan, Coen-Cagli & Schwartz (2024) 关于 **dropout 在 CNN 中诱导神经元间相关噪声** 的核心实验：
六层 CNN + MC dropout（p = 0.5）+ CIFAR-10，逐图逐层测量噪声相关、距离依赖、协方差对齐、
SVM 解码与「四种 dropout 用法」。

本目录 = **能跑的代码** + **写报告所用的那次运行的完整结果**。不含开发期的诊断文档与中间实验。

---

## 1. 安装

```bash
pip install -r requirements.txt      # torch / numpy / scipy / scikit-learn / matplotlib / pandas / PyYAML
```

Python 3.10 验证通过（torch 2.6）。CPU 可以跑全部阶段（慢），训练与解码建议 CUDA。

## 2. 目录

| 路径 | 说明 |
|---|---|
| `run_pipeline.py` | 唯一入口，九个阶段：`train` `variability` `curve` `decoding` `figures` `information` `all` `smoke` `sweep` |
| `dropvar/` | 库代码：`model`（六层 CNN + MCDropout）`train` `analysis`（Fano/相关/特征谱/对齐）`decoding`（SVM 与四种用法）`plotting` `compare`（与论文 17 条结论的自动判定）`report` `config` `data`；扩展部分在 `information`（互信息/ΔI/c_eff/I(N)/符号翻转）与 `plot_info`（扩展图） |
| `configs/default.yaml` | 全部超参。命令行可覆盖任何字段，优先级 `defaults < yaml < 专用参数 < --set` |
| `configs/sweep_dropout.yaml` | 扩展 D6：dropout 强度扫描配方（三个变体，训完自动算 `I`/`ΔI`/`c_eff`） |
| `data/cifar-10-python/` | CIFAR-10（python 版，178 MB，已附带） |
| `results_final/` | **本报告所用的最终结果**：`metrics/`（csv/json/npz）`figures/`（10 张图）`summary.md` `comparison.md` `config_used*.json` |
| `report/01_基线复现_Pan2024.md` | 完整报告（逐图与论文对照 + 17 条判定 + 残差分析） |
| `report/figs/` | 报告用图：10 张本复现图 + 7 张论文原图（从 PDF 内嵌位图提取） |
| `tools/check_docs.py` | 把 `*.md` 里所有 `run_pipeline.py` 命令抽出来逐条解析校验（改文档后跑它） |

> 课程延伸的两份笔记（`05-Neural-Information-summary.md`、`EXTENSION_research_directions.md`）
> 放在**上一级目录**的 `notes/`，不属于这份代码交付物。
>
> 代码侧的扩展（D1–D7，阶段 `information` + 若干可选开关）见 **`README_EXT.md`**：它读
> `results_final/` 的 checkpoint，把产物全部写进 `results_ext/`，复现那套结果与图不受影响。
> 默认参数下复现路径行为不变（`train.decorr.lambda=0`、`decoding.cross_eval=false`）。

## 3. 30 秒验证（不需要 GPU、不需要重训）

```bash
python run_pipeline.py figures --seeds 0 --out results_final --dropout-mode classic
```

从 `results_final/metrics/` 重画 10 张图并重算判定，约 12 s。预期末行：

```
[report] wrote .../comparison.md  (13✓ / 4~ / 0✗)
```

## 4. 从零复现（单卡 GPU 约 2.5 h）

**先做 30 秒预检**——确认 dropout 约定没搞错，再花几小时：

```bash
python run_pipeline.py decoding --device cuda --seeds 0 --out _preflight \
    --dropout-mode classic --svm-trials 2 --fig6-images 100
# 看到 classic 精度 ≈ 0.86 才继续；若打印 ≈ 0.60，说明约定/参数错了，立刻停下
```

**一键跑到尾：**

```bash
python run_pipeline.py all --device cuda --seeds 0 --batch-size 32 \
    --dropout-mode classic --out results_final
```

**分阶段（推荐，某一步失败不用从头来）：**

```bash
python run_pipeline.py train       --device cuda --seeds 0 --batch-size 32 --dropout-mode classic --out results_final
python run_pipeline.py variability --device cuda --seeds 0 --out results_final --dropout-mode classic
python run_pipeline.py curve       --device cuda --seeds 0 --out results_final --dropout-mode classic \
                                   --curve-images 100 --curve-trials 1000
python run_pipeline.py decoding    --device cuda --seeds 0 --out results_final --dropout-mode classic \
                                   --svm-trials 300 --svm-max-rows 1000000
python run_pipeline.py figures     --seeds 0 --out results_final --dropout-mode classic
```

> **每一个后续阶段都要带 `--dropout-mode classic`。** 权重是用 classic 约定训练的，
> 而 `variability` / `decoding` 会按配置重建模型。带上它之前曾出过一次事故：
> 同一组权重在 inverted 下 classic 精度从 0.863 崩到 0.597，整批数字作废。
> 现在 `load_model` 会从 checkpoint 读取训练时的约定并在不一致时告警纠正。

**论文规模与原版默认值的差异**（都用上面的参数覆盖）：

| 量 | 论文 | 本目录默认 | 本报告实际用的 |
|---|---|---|---|
| `--svm-trials` | 300 | 20 | **300** |
| `--svm-max-rows` | 300 万行 | 20 万 | **100 万**（内存 2 GB；300 万需 6–8 GB） |
| `--fig6-images` | 10000（6 折 × 6 模型） | 2000 | 2000（单模型，无 SEM 带） |
| `--align-images` / `--align-pairs` | 100 / 4950 | 30 / 150 | 100 / 4950 |
| `--curve-images` / `--curve-trials` | 100 / 1000 | 20 / 200 | **100 / 1000** |

## 5. 结果（`results_final/`，单 seed，100 epoch）

训练：**final 0.8626 / best 0.8659**（论文 Fig. 6 的 classic 单试次为 0.9010）。

| 指标（末轮） | L2 | L3 | L4 | L5 | L6 | 与论文之比 |
|---|---|---|---|---|---|---|
| Fano factor | 0.228 | 0.391 | 0.524 | 0.606 | 0.679 | 1.42 / 0.93 / 1.09 / **1.01** / **1.01** |
| 噪声相关 | 0.0135 | 0.0098 | 0.0069 | 0.0057 | 0.0314 | 1.20 / 0.89 / 1.13 / 1.13 / 1.61 |
| 第一模态占比 | 18.8% | 16.1% | 17.0% | 15.8% | 22.6% | 0.75 / 0.72 / 0.82 / 0.87 / 0.92 |
| 图间对齐 | 0.746 | 0.929 | 0.927 | 0.946 | 0.913 | **1.69** / 1.18 / 1.14 / 1.10 / 1.20 |
| 噪声-信号对齐 | 0.786 | 0.906 | 0.941 | 0.941 | 0.914 | 1.09 / 1.05 / 1.08 / 1.09 / 1.04 |

SVM 解码（Fig. 5，n=250）：Δacc **+0.0202**（论文 +0.023，88%），Δd′ **+0.116**（论文 +0.09，129%）。

四种 dropout 用法（Fig. 6，1000 trials）：

```
unshuffled 0.8388 < shuffled 0.8586 < classic 0.8625 < MC 0.8735
论文:      0.8634  <  0.8897   <  0.9010   <  0.9075      ← 排序完全一致
```

**17 条结构结论：13 复现 / 4 部分 / 0 不符**（自动判定见 `results_final/comparison.md`）。

## 6. 三个必须知道的点

**① dropout 约定。** 论文用 classic（训练不补偿、测试期激活 ×p），torch 默认是 inverted。
同一组权重两种约定下的 Fano 恰好差 p = 2 倍——这是换算，不是物理差异。本目录的模型按论文用 classic 训练，
所以 `results_final/metrics/variability_summary_*.csv` 里的 `fano` 可直接与论文比，`fano_classic` 列在 classic 模式下等于 `fano`。

**② Fano 的轨迹形状受初始化尺度控制。** `Fano ≈ (1−p)/p · ‖w‖`：wd 决定终点、初始化决定起点。
论文从 ~1.0 单调下降到平衡态，本复现从 0.4 上升——因为初始 ‖w‖ 约为论文的一半
（把卷积核乘 2 可逐层复现论文 ep1，见报告 §2.8）。**末轮值不受影响**，所有定量比较都用末轮。

**③ `analysis.silent_frac=0.9` 是承重超参。** 它是「剔除 >90% 静默单元」的论文口径；
放宽到 0.99 会让 `noise_corr` 变动 −29%~+15%、`residue` 变动 1.5–3 倍，而 `eig1` 只动 1–3%、`fano` 只动 2–7%。
报告里把它作为灵敏度区间报出，默认固定 0.9。

## 7. 数据

`data/cifar-10-python/cifar-10-batches-py/`（已附带）。`configs/default.yaml` 的
`data.root` 指向 `data/cifar-10-python`，相对路径，从本目录运行即可。换位置用 `--data-root`。
需要重新获取时：<https://www.cs.toronto.edu/~kriz/cifar-10-python.tar.gz>（CIFAR-10 的 python 版，MIT 之外的科研使用条款见原站）。

## 8. 未包含的内容

- **模型权重**（`ckpt/*/last.pt`，约 30 MB）：`.zip` 交付时被排除。要重跑 `variability` / `decoding`
  需要它；只重画图不需要（`results_final/metrics/` 已齐）。
- 论文原文 / 补充材料的文本抽取（报告里已内嵌所需的图与读数）。
- 开发期的诊断文档（AUDIT / DIAGNOSIS / PLAN / COMPARE_* 等）与中间实验（sweep、repro_check）。
  这些留在原始工作目录中，需要可另行索取。

## 9. 出处

论文：Pan, Coen-Cagli & Schwartz, *Dropout induces correlated variability across neurons in deep networks*
（NIHMS 1999170）。报告中的论文数值来自图像数字化读数（Fig. 2/3 误差 ±0.0008），
论文未提供的量标注为「论文沉默」。
