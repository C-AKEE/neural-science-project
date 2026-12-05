# Dropout-CNN 项目交接

更新日期：2026-12-01

**当前交付：** [课程主报告：单个神经元的响应不变，群体为什么会认得更准？](report/07_十模型评估与决策间隔.md)。正式十模型已训练、锁定并测试；真实响应置换和池化后对照已完成。课程汇报以这份报告为准，不必重新打开测试集或启动训练。

| 汇报内容 | 对应证据 |
|---|---|
| 模型训练与泛化 | [官方测试快照](results/training/final.json)，五种子配对；不要代入三轮预跑的增益 |
| 固定模型的群体编码与解码 | [512 张验证图的干预汇总](results/l6/summary.json)；原分类头、单试次十分类 |
| 工作来源 | 六层网络、CIFAR-10 与试次打乱源于论文复现；此次扩展是正式十模型的独立竞争类校准、池化位置对照与分类间隔分析 |
| 方法修正与局限 | [估计器修复与同试次复算](report/06_估计器修正与协方差干预.md)。未经修正重跑的旧 D7d、13/17 自动判定不是提交结论；L2–L5 干预亦未完成 |

以下为 **11 月 26 日历史交接**，保留以追溯协作者分工、早期实验和当时的建议。这里的“本轮”“下一步”仅指该日；最新结果与复核入口见上表。

---

## 项目在研究什么

项目复现 Pan、Coen-Cagli 与 Schwartz（2024）的 dropout-CNN 神经变异实验：同一张 CIFAR-10 图片重复输入六层 CNN，训练与测试时启用 dropout，把每次不同的随机掩码当作重复试次，测量单元活动的变异、单元间共同波动，以及这些活动对分类读出的影响。

项目主线可以概括为：**网络的随机活动呈现什么结构，这种结构会不会让分类更难？** Dropout 是本项目产生随机试次的计算机制，不等同于真实生物神经噪声。

## 工作来源划分

以下按现有 README、报告、结果目录时间线及本对话记录整理。原有结果保持原位，没有覆盖或搬动。

### 协作者原有主体工作：论文复现

- 六层 CNN、CIFAR-10 数据管线、训练/分析/解码入口：`dropvar/`、`run_pipeline.py`、`data/`、`configs/default.yaml`。
- 经典 dropout 约定下的主复现结果：`results_final/`。
- 与论文逐图对照、17 条结构结论判定及复现偏差：`report/01_基线复现_Pan2024.md`。
- 项目运行和结果来源说明：`README.md`、`README_PROVENANCE.md`。

### 项目中已经存在的早期拓展

这些内容在本轮准确率与独立试次实验之前已经存在，不能算成本轮新增：

- D1–D7 信息论、有效相关、噪声滴定、dropout 参数扫描和训练期去相关：`report/02_信息论扩展_D1-D7.md`、`README_EXT.md`、`results_ext/` 下对应旧实验目录。
- 定向噪声扩展：`report/05_定向噪声干预.md`、`results_ext/directional_noise*`。
- 原始 `keep_prob=0.5` 多随机种子基线，以及早期 `keep_prob=0.4/0.8` 扫描：`results_ext/multiseed_models/`、`results_ext/sweep_dropout/`。

### 本轮新增拓展

1. **重新训练 `keep_prob=0.8` 并补做解码评估。** 新训练保存每轮检查点，最佳测试准确率 89.43%；第 93 轮上补做 SVM 与四种推理方式比较。
   - `results_ext/opt_p80_repro100/`
   - `results_ext/opt_p80_repro100_eval/`
   - 记录：`report/03_训练配置与噪声_keep_prob.md`

2. **补齐中间保留率 `keep_prob=0.6/0.7` 的训练比较。** 两个保留率各跑 seed 0、1，共四个模型，其他主要训练设置保持一致；并计算 L6 Fano、噪声相关、`c_eff` 等读数。
   - 配置：`configs/sweep_dropout_mid.yaml`
   - 结果：`results_ext/sweep_dropout_mid/`、`results_ext/sweep_dropout_mid_seed1/`

3. **直接缩放 L6 总体试次波动。** 对四个 0.6/0.7 模型，固定图像的经验平均 L6 活动，按比例缩放试次偏差。原始输出表：`results_ext/noise_scale_intervention/l6_noise_scale_accuracy.csv`。
   - 这提供了模型内部的降噪干预，但原版均值估计和准确率评估使用同一批随机试次。

4. **改进为独立校准/评估试次，并加入共同试次结构打乱。** 每图 40 次随机试次估计均值，另一组 40 次评估，重复两次；除缩放总波动外，还独立打乱各 L6 单元的评估试次顺序，保持每个单元自己的响应样本。
   - 可复跑脚本：`tools/evaluate_split_noise_intervention.py`
   - 汇总结果：`results_ext/noise_split_intervention/split_noise_intervention.csv`
   - 参数与边缘保持检查：`results_ext/noise_split_intervention/run_info.json`
   - 报告：`report/03_训练配置与噪声_keep_prob.md`、`report/04_L6噪声干预_缩放与试次置换.md`

## 11 月 26 日已有结果

- 原始 `keep_prob=0.5` seed 0 最终准确率为 86.26%；原始五种子最终准确率均值约 86.22%。`keep_prob=0.8` 的两次 seed 0 训练最佳准确率分别为 89.88% 和 89.43%，但不是独立多种子验证。
- 新增的 `keep_prob=0.6` 最终准确率为 88.40%（seed 0）和 87.77%（seed 1）；`keep_prob=0.7` 为 89.16% 和 89.38%。在这两个种子上，0.6→0.7 时准确率提高，L6 的 Fano、平均噪声相关和 `c_eff` 均下降。范围有限，尚不能说 dropout 越低、所有噪声都越小。
- 独立校准的总波动缩放中，缩至零噪声偏差后，四模型单次准确率提高 1.83–3.41 个百分点；将偏差放大到 1.25 倍后，准确率下降约 0.96–1.29 个百分点。
- 逐单元试次打乱后，四模型准确率提高 1.18–1.71 个百分点，图像配对 bootstrap 95% 区间均高于零；单元边缘响应样本保持不变，均值浮点误差小于 0.000005。
- 打乱改变的是全部单元间联合依赖，不仅是 pairwise covariance；网络后续还有非线性池化。因此目前结论应是“L6 联合试次结构会影响该分类器”，不能窄化成“只改变协方差就带来提升”。

## 目录导航

| 位置 | 内容 / 用途 |
|---|---|
| `run_pipeline.py` | 原项目实验入口 |
| `dropvar/` | 模型、训练、激活统计、解码和信息论分析 |
| `configs/` | 默认和实验配置；本轮中间保留率配置是 `sweep_dropout_mid.yaml` |
| `data/` | 项目随附 CIFAR-10 Python 数据 |
| `results_final/` | 协作者原始论文复现，作为基线保留 |
| `results_ext/` | 扩展实验和中间结果，按实验名分目录；目录很多，不要仅凭名字删除 |
| `report/` | 复现、扩展和本轮交接报告；图像在 `report/figs/` |
| `tools/` | 扩展运行工具；本轮独立噪声评估脚本位于此处 |

## 11 月 26 日提出的后续计划

按研究价值排序：

1. **协方差受控干预。** 以当前逐单元打乱为线索，设计正定协方差重着色：固定每图均值和各单元方差，只缩放可行范围内的非对角协方差；使用独立校准与评估试次，看准确率是否跟着协方差变化。明确报告重着色对高阶结构的影响。
2. **扩大训练随机种子。** 对 0.6 和 0.7 至少扩到 5 个训练种子，比较成对差值和均值/标准差；bootstrap 图像不能代替训练种子不确定性。
3. **规范测试集使用。** 从 CIFAR-10 训练集固定划分训练/验证；只用验证集选 checkpoint 和参数，配置锁定后再评估官方测试集一次。
4. **扩展层级。** 若 L6 的受控结果站得住，再以同样设计测 L2–L5，检查效应是否只出现在分类头之前的深层表征。

建议下一位协作者先读本文件，再读 `report/04_L6噪声干预_缩放与试次置换.md` 与 `report/02_信息论扩展_D1-D7.md`；确认要复跑时先检查结果表和 `run_info.json`，避免重复长时间训练。

## 复跑本轮独立试次实验

在项目根目录使用能够导入 PyTorch、NumPy 和项目 `dropvar` 包的 Python 环境。PowerShell 示例：

```powershell
$env:PYTHONPATH = (Get-Location).Path
..\.venv_torch\Scripts\python.exe tools\evaluate_split_noise_intervention.py
```

默认使用 CUDA（可用时）、四个已保存检查点、2,000 张测试图像、每图 40 次校准试次 + 40 次评估试次、两个独立划分。输出写入 `results_ext/noise_split_intervention/`；重跑会覆盖该目录中的同名汇总文件。若要保留多个版本，运行前通过 `--out` 指向新的结果目录。
