# Dropout 群体噪声：复现与扩展

六层 CNN + MC dropout + CIFAR-10。把不同 dropout 掩码当作重复试次，测量单元间的噪声相关，并追问它是否限制群体读出、能否被干预。项目含 Pan et al. (2024) 的逐图复现与四位成员的扩展；完整叙述见 [`实验报告：噪声相关的几何结构与读出代价.md`](实验报告：噪声相关的几何结构与读出代价.md)及[`report/00_项目总结.md`](report/00_项目总结.md)。

## 结论

1. **相关沿判别方向被放大 16–83 倍。** 逐对平均相关只有 0.005–0.02，有效相关 `c_eff` 为 0.24–0.56；固定读出损失 19–36% 的 `d′²`，白化读出损失 12–22%。
2. **相关有代价，但只在非饱和工作点可测。** 原生信噪比下五层信息量全部达到上限（6.60–6.64 bit）；滴定到 σ=2，模型口径代价 −0.033 bit、解码口径 −0.13 bit，三 seed 15/15 为负。
3. **只改“哪些响应同时出现”，单次判断就会变。** L6 逐单元置换试次：四个历史模型 +1.18–1.71 pp；十个正式模型池化前 +1.57 pp、池化后 +1.50 pp，图内间隔方差降 61%。
4. **方向比能量更决定代价。** 等能量下沿类别方向加噪比正交方向多损失 18.5 pp（五模型、L6、σ=2）；网络自身的波动也更多落在类别方向（13.65% vs 9.38%）。
5. **训练配置：** keep_prob 0.7 vs 0.6 在十个锁定模型上为 88.77% vs 87.38%（+1.39 ± 0.35 pp）。

## 运行

```bash
pip install -r requirements.txt
```

Python 3.10 / torch 2.6 验证通过；CPU 可跑全部阶段（慢），训练与解码建议 CUDA。

### 30 秒验证（不重训）

```bash
python run_pipeline.py figures --seeds 0 --out results_final --dropout-mode classic
```

从现成 metrics 重画 10 张图并重算 17 条判定，末行应为 `(13✓ / 4~ / 0✗)`。

### 基线复现（单卡约 2.5 h）

```bash
# 预检：classic 精度应约 0.86；若约 0.60 说明 dropout 约定或参数错了
python run_pipeline.py decoding --device cuda --seeds 0 --out _preflight \
    --dropout-mode classic --svm-trials 2 --fig6-images 100

# 一键
python run_pipeline.py all --device cuda --seeds 0 --batch-size 32 \
    --dropout-mode classic --out results_final

# 或分阶段
python run_pipeline.py train       --device cuda --seeds 0 --batch-size 32 --dropout-mode classic --out results_final
python run_pipeline.py variability --device cuda --seeds 0 --out results_final --dropout-mode classic
python run_pipeline.py curve       --device cuda --seeds 0 --out results_final --dropout-mode classic \
                                   --curve-images 100 --curve-trials 1000
python run_pipeline.py decoding    --device cuda --seeds 0 --out results_final --dropout-mode classic \
                                   --svm-trials 300 --svm-max-rows 1000000
python run_pipeline.py figures     --seeds 0 --out results_final --dropout-mode classic
```

后续每个阶段都要带 `--dropout-mode classic`：权重按 classic 约定训练，换约定会让 Fano 差 p=2 倍、准确率降到约 0.60。

### 扩展实验（需要 `results_final/ckpt/seed0/last.pt`）

```bash
# D1–D5、D7a–D7c、D2e 滴定
python run_pipeline.py information --device cuda --seeds 0 \
    --info-titrate 0 0.5 1 1.5 2 3 --info-titrate-reps 3 --out results_ext

# 逐 epoch 读数（D6）
python run_pipeline.py information --device cuda --seeds 0 \
    --info-epochs 1 2 5 10 20 100 --info-no-decoder --out results_ext_d6

# dropout 率扫描（D6b）
python run_pipeline.py sweep --config configs/sweep_dropout.yaml --device cuda --seeds 0

# 训练期去相关（D7d，修正版统计量）
python run_pipeline.py train --device cuda --seeds 0 --batch-size 32 --dropout-mode classic \
    --decorr-lambda 200 --decorr-mode offdiag --decorr-layer L6 --out results_ext/decorr_v3
python run_pipeline.py information --device cuda --seeds 0 \
    --info-source results_ext/decorr_v3 --out results_ext_d7d_v3 \
    --info-titrate 0 0.5 1 1.5 2 3 --info-titrate-reps 3
```

> 不要使用旧的 `--decorr-lambda 0.5 --decorr-mode target`：它对无量纲比值用绝对 epsilon，惩罚恒为 0。当前实现已做 RMS 归一化，并在统计量近零时打印 `!! decorr statistic is ~0`。

### 十模型与决策间隔

```bash
bash tools/run_corrected_study.sh          # 45k/5k 划分、5 seeds × keep 0.6/0.7、锁定测试（脚本内已设 PYTHONPATH）

export PYTHONPATH=.                        # 以下脚本 import dropvar，需从仓库根目录运行
python tools/decision_margin_study.py      # 池化前/后置换与分类间隔
python tools/summarize_decision_margin.py  # 汇总与区间
```

### 其他扩展

> 同样需要先重训模型；Hickman 还需按 `report/09_Hickman_图6B复现.md` 重建原始计数输入。

```bash
bash tools/run_extension_all.sh cuda       # D1–D7 + D7d v3 串行，末尾 PASS/FAIL 表
python tools/directional_noise_experiment.py   # 定向噪声
python tools/l6_natural_alignment.py --seed 20261126 --draws 1000
python tools/hickman_fig6b.py decode
python tools/hickman_split_robustness.py --workers 4
```

## 目录与报告

`report/00_项目总结.md` 是总入口（成员与提交时间、各部分方法/结论、差距与方向）；`report/01`–`report/09` 为专题报告；根目录的[实验报告](实验报告：噪声相关的几何结构与读出代价.md)按研究逻辑组织，图在 `report/figs/`。

代码在 `run_pipeline.py` 与 `dropvar/`，结果在 `results_final/`、`results_ext/`、`results/`，数据在 `data/cifar-10-python/`，实验脚本在 `tools/`。

## 说明

- 代码采用成员 C 的修正版；成员 A 的 D7d 与成员 B 的部分历史结果基于旧估计器，`01`、`02` 专题报告顶部有“版本说明”，边界见 `00_项目总结.md` §7–8。
- 模型权重、大激活档案与 Hickman 原始计数已剔除（只保留可解读的 CSV/JSON/PNG），重跑需按上文重新训练。
- 整理结果时修正过两处影响读数的实现：`fano_classic` 在 classic 训练下直接等于 `fano`（旧实现会再乘一次 `keep_prob`）；`load_model` 从 checkpoint 读取训练时的 dropout 约定，不再按当前配置重建。相关差异均在 ±3% 内。
- 合并前的完整目录在 `backup/dropout_repro_premerge_20261203/`。


