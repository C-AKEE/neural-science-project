# 扩展实验：从"噪声结构"到"信息量"

这份文档对应 `notes/EXTENSION_research_directions.md` 的 **D1–D7**，
是在复现代码之上加的一层扩展。硬规则只有一条：**读复现的结果，写自己的目录。**

```
results_final/   复现（论文 17 条结论 + 8 张图）—— 扩展不写这里
results_ext/     扩展（互信息、ΔI、c_eff、I(N)、符号翻转、去相关训练）—— 全部产物在这里
```

原代码允许修改（例如 `decoding.py` 多存了混淆矩阵、`train.py` 多了去相关项），
但**默认参数下行为不变**：`train.decorr.lambda = 0` 时训练循环与原来完全一致，
`decoding.cross_eval = false` 时不多跑一遍 SVM。

---

## 1. 全部实验与一条命令的对应关系

| # | 实验 | 怎么跑 | 产物 |
|---|---|---|---|
| **D1** | 逐层 `I(r;s)`、`ΔI_shuffled`、置换零基线 | `information` | `information_summary_*.csv`、`figI1` |
| **D2a** | 混淆矩阵 → `I(S;Ŝ)`（解码器保留的信息） | `decoding` | `fig5_svm_*.csv` 的 `I_dec` 列 |
| **D2b** | 群体信息 `I_pop`（离散 S + 高斯噪声，交叉拟合） | `information` | `information_summary_*.csv` 的 `I` 列 |
| **D2c** | 2AFC `d′` 与 `I = ½log₂(1+d′²/4)` | `decoding` | `dprime_2afc_adj` / `dprime_2afc_all` 列 |
| **D2d** | 交叉应用 `ΔI_diag`（训练/测试噪声条件不同） | `decoding --cross-eval` | `accuracy_cross` / `I_dec_cross` 列 |
| **D2e** | 滴定：加噪把群体从准确率天花板挪开，再量相关性的代价 | `information --info-titrate` | `information_titration_*.csv`、`figI10` |
| **D3** | 逐对 `(r_sig, r_noise)` 相图 | `information`（读复现的 npz） | `information_phase_*.csv`、`figI0` |
| **D4** | `c_eff`、`κ`、饱和比 `Λ`、`N_half` | `information` | `information_saturation_*.csv`、`figI1` 右 |
| **D5a–c** | `I(N)`、`I_shuffled(N)`、`I₂(N)`、塌缩图 | `information` | `information_IN_*.csv`、`figI2`/`figI3` |
| **D5d** | 子集抽法对照（random / between / spread） | `information` | 同一 CSV 的 `subset_type` 列、`figI6` |
| **D6** | dropout 强度扫描（含 `I` / `ΔI`） | `sweep` | `recipe_table.md` 的 `I L6`/`dI_model L6` 列 |
| **D6** | 训练时间上的 `I` / `ΔI` | `information --info-epochs` | `information_epochs_*.csv`、`figI7` |
| **D6×D2e** | 每个 epoch 的相关代价（比特） | `information --info-epochs … --info-epoch-titrate` | `information_epoch_titration_*.csv`、`figI11` |
| **D7a** | 均匀 `c` 扫描（含可行性下限） | `information` | `information_uniform_*.csv`、`figI5` |
| **D7b** | 保几何符号翻转 `α` | `information` | `information_alpha_*.csv`、`figI4` |
| **D7c** | 线性解码器复核（重着色后训练 SVM） | `information` | `information_decoder_*.csv`、`figI8` |
| **D7d** | 训练期去相关正则（唯一因果实验） | `train --decorr-lambda` | `train_log_*.csv` 的 `decorr` 列 |

---

## 2. 主命令

**一键复跑全部扩展实验**（顺序、产物目录、耗时都已排好）：

```bash
bash tools/run_extension_all.sh cuda
# 可选：SEED=1 / SKIP_DECODING=1 / SKIP_D7D=1 / PY=python3
```

对应的六步，逐条等价如下（想分步跑就照这个抄）：

| # | 命令 | 产物 | 2080 Ti |
|---|---|---|---|
| 1 | `information --device cuda --seeds 0 --info-titrate 0 0.5 1 1.5 2 3 --info-titrate-reps 3 --out results_ext` | D1–D5、D7a–D7c、D2e | ~15–20 min（`n_subsets=20`；取 10 可减半） |
| 2 | `decoding --device cuda --seeds 0 --out results_ext --dropout-mode classic --svm-trials 100 --svm-train-images 8000 --svm-test-images 8000 --svm-max-rows 1000000 --cross-eval --fig6-images 300 --fig6-trials 1 2 5 10 20 50 100` | D2a/D2c/D2d、`figI9` | ~15–25 min |
| 3 | `information --device cuda --seeds 0 --info-epochs 1 2 5 10 20 100 --info-no-decoder --out results_ext_d6` | D6、`figI7` | ~4 min |
| 4 | `train --device cuda --seeds 0 --batch-size 32 --dropout-mode classic --decorr-lambda 200 --decorr-mode offdiag --decorr-layer L6 --out results_ext/decorr_v3` | D7d v3 权重 | ~72 min |
| 5 | `information --device cuda --seeds 0 --info-source results_ext/decorr_v3 --out results_ext_d7d_v3 --info-titrate 0 0.5 1 1.5 2 3 --info-titrate-reps 3` | D7d v3 指标、`figI10` | ~20 min |
| 6 | `figures --out results_ext --seeds 0` | 全部 `figI*` | ~10 s |

前置条件只有一个：`results_final/ckpt/seed0/last.pt`（复现那轮训好的权重）。
第 5 步读的是第 4 步的输出，所以两者必须串行；其余互不依赖。

> 权重查找顺序：`--out` 目录 → `information.source`（默认 `results_final`）。所以把扩展结果写到
> `results_ext/` 时，各阶段仍能找到 `results_final/ckpt/seed0/last.pt`，不必每条命令补 `--ckpt`
> （找不到时它会打印用的是哪个目录）。

> 第 2 步的内存：特征矩阵是 `4 × 图数 × 试次 × 256` 的 float32。论文口径
> `--svm-trials 300 --svm-train-images 10000` 就是 **≈12 GB**，共享机器上会被 OOM 杀掉
> （报错只有一行 `Killed`）。100 试次 × 8000 图 ≈ 3.3 GB，足够支撑 D2a/D2c/D2d；
> 论文 Fig.5 本身的数已经在 `results_final/` 里。真要 300 试次，先确认机器 ≥ 32 GB。
> 现在启动前会自己算这笔账，内存不够就**拒绝启动**并打印该改哪个参数，而不是被内核 kill。

### 各阶段的峰值内存（排查中断用）

| 阶段 | 主机 RAM | 显存 | 主要风险 |
|---|---|---|---|
| `information`（D1–D5、D7） | ~0.6 GB（激活 38 MB/层，LDA 2 万×96） | 1–2 GB（每次前向 100 图） | 时间：`decoder_alpha` 的 LinearSVC 在慢 CPU 上可跑 30–90 min |
| `information` D2e 滴定 | ~0.3 GB | – | 无（纯 CPU 线性代数） |
| `decoding`（D2a/c/d） | 3.3 GB @100 试次，12.3 GB @300 | ~1 GB | OOM：启动前已预检并拒绝 |
| `decoding` fig6 usage | ~0.5 GB | ~1.5 GB（每次前向 1000 图） | 时间（200 万次前向）；脚本已降到 300 图 |
| D6（`--info-epochs`） | 每个 epoch 6000 次前向，释放模型 | ~1 GB | 无 |
| `train` D7d | ~1 GB + 数据 | 2–3 GB（两遍前向） | 快照占磁盘 ≈375 MB；**不要与 decoding 并发** |
| `figures` | ~0.3 GB | – | 无 |

> `tools/run_extension_all.sh` 现在是**出错继续**：某一步失败或被 kill 只记一行，
> 其余步骤照跑，最后打一张 PASS/FAIL 表。一个 OOM 不该废掉整晚训练。

```bash
# 在 dropout_repro/ 下运行（数据与路径都是相对路径）
python run_pipeline.py information --device cuda --seeds 0
```

默认：100 个刺激 × 200 次 MC 采样 × 每层 96 个神经元，读 `results_final/ckpt/seed0/last.pt`，
写 `results_ext/`。GPU 约 3–6 分钟（前向占绝大部分），CPU 约 15 分钟。

> 交付目录里**没有模型权重**（`results_final/ckpt/`，约 30 MB，当初打包时排除了）。
> 跑之前把 GPU 机器上的 `results_final/ckpt/` 整个拷过来即可；或者用
> `--ckpt <某个 last.pt>` / `--info-source <含 ckpt/ 的目录>` 指到别处。
> 找不到时这个阶段会列出它查过的路径，而不是抛 traceback。

> 交付目录里**没有模型权重**（`results_final/ckpt/`，约 30 MB，当初打包时排除了）。
> 跑之前把 GPU 机器上的 `results_final/ckpt/` 整个拷过来即可；或者用
> `--ckpt <某个 last.pt>` / `--info-source <含 ckpt/ 的目录>` 指到别处。
> 找不到时这个阶段会列出它查过的路径，而不是抛 traceback。

想更接近论文口径：

```bash
python run_pipeline.py information --device cuda --seeds 0 \
    --info-neurons 256 --info-trials 500 --info-subsets 50 \
    --set "information.sizes=[2, 5, 10, 25, 50, 100, 150, 200, 256]"
```

> ⚠️ `T·K/N ≥ 20` 是高斯估计器不出偏差的前提。`--info-neurons 256` 配 `--info-trials 500`
> 时是 `100×500/256 ≈ 195`，安全；如果只加神经元不加试次，偏差会随 N 增长，
> 看起来像"信息增长变快"。见 §6。

### D2e：滴定（把工作点从天花板挪下来）

原生信噪比下 LDA 已经 99%+，两个条件都是 6.6 bit，相关性的代价被天花板盖住了。
给响应加各向同性噪声（σ 以每个神经元自身标准差为单位，训练与测试都加），
就能把工作点推到曲线的陡段：

```bash
python run_pipeline.py information --device cuda --seeds 0 \
    --info-titrate 0 0.5 1 1.5 2 3 --info-titrate-reps 3
```

每个 σ 出两组量：解码侧 `dI = I_dec − I_dec.shuffled`，模型侧 `dI_model`（两个协方差模型
各自在自己分布上的 MI 之差）。**两者都 < 0 才说明相关在收费**，且应当同号同峰位。
`I_gauss` 保留作"连续-S 上界何时才落回 `log₂K`"的诊断。`n_rep > 1` 时
`acc_sd`/`dI_sd` 是跨噪声抽样的标准差。CPU 也能跑（全尺寸约 3 分钟），不需要 GPU。

只想换一组 σ 重算、不想再跑一遍前向，就加 `--info-from-npz`（复用
`<out>/metrics/activations_<tag>.npz`，几秒钟完成，连 checkpoint 都不需要）：

```bash
python run_pipeline.py information --seeds 0 --info-from-npz \
    --info-titrate 0 0.25 0.5 1 1.5 2 2.5 3 --info-titrate-reps 5 --out results_ext_d2e
```

### D6：训练时间与 dropout 强度

```bash
# 时间维度：需要 epoch_NNN.pt 快照（train 已按 train.snapshot_epochs 保存）
python run_pipeline.py information --device cuda --seeds 0 \
    --info-epochs 1 5 20 50 100

# 想要“每个 epoch 的代价（比特）”而不只是准确率差：加 --info-epoch-titrate
python run_pipeline.py information --device cuda --seeds 0 \
    --info-epochs 1 2 5 10 20 100 --info-epoch-titrate 0 1 2 \
    --out results_ext_d6

# dropout 强度 A（免费，推荐先做）：权重不动，只改采样期的掩码密度
#   → 回答“p 是不是控制 c_eff 的旋钮”，几分钟，不需要训练
python run_pipeline.py information --device cuda --seeds 0 \
    --info-source results_final --mc-keep-prob 0.7 --out results_ext/psweep/p0.7
#   或者一次跑 p = 0.5/0.6/0.7/0.8 并出对照表：
bash tools/run_psweep.sh cuda

# dropout 强度 B（要训练）：三个变体各训 100 epoch，训完自动算 I / dI_model / c_eff
python run_pipeline.py sweep --config configs/sweep_dropout.yaml --device cuda --seeds 0
```

**A 和 B 问的不是同一个问题。** A 固定权重、只换掩码，隔离出“掩码密度 → 噪声几何”这条通路；
B 让权重也去适应这个掩码，才是论文真正关心的“训练时用不同 p 会得到什么网络”。A 便宜到可以先做：
如果只改掩码就能把 `c_eff` 拉动，B 才有必要花那几个小时。**B 不能用 `--epochs 40` 省时间**——
`c_eff` 强烈依赖训练时长（同一网络第 10 epoch 是 4.57、第 100 epoch 是 0.45），截断后跨变体的
排序可能和 100 epoch 时相反。

`--mc-keep-prob` 只覆盖采样期，权重与 BN 统计量都不动，日志会打印
`keep_prob FORCED to 0.7 at sampling time ... not a retrain`，避免把两类结果混为一谈。

每个 epoch × 每层一行，两种有界口径并列：模型侧 `I`/`dI_model`（交叉拟合，≤log₂K）
与解码器 `I_dec`/`I_dec_shuffled`/`dacc_dec`（主读），外加 `c_eff` 与 `I_saturated`。
`figI7` 画后三者：`I_dec` 与上限线、`dacc_dec`（pt）、`c_eff`。D6 用 **100 个刺激 × 60 试次**
（上限 `log2 100 = 6.64`；早先用 30 个刺激时从第 20 epoch 起就顶到 4.91，曲线全平）。

### D7d：训练期去相关

```bash
# v3：offdiag + RMS 归一化统计量，λ=200，只罚 L6
python run_pipeline.py train --device cuda --seeds 0 --batch-size 32 \
    --dropout-mode classic --decorr-lambda 200 --decorr-mode offdiag \
    --decorr-layer L6 --out results_ext/decorr_v3

# v4：全层罚（堵住"漏到上游"这条逃逸路径）
python run_pipeline.py train --device cuda --seeds 0 --batch-size 32 \
    --dropout-mode classic --decorr-lambda 200 --decorr-mode offdiag \
    --decorr-layer all --out results_ext/decorr_v4
```

跑完用同一条 `information` 命令读这批 checkpoint（`--info-source results_ext/decorr_v3`），
就构成"干预 → 测量"闭环。

> **不要再用旧的 `λ=0.5 --decorr-mode target` 命令。** 它对无量纲比值使用绝对 epsilon，
> 导致 `decorr` 恒为 0、训练没有真正施加惩罚；那两轮（λ=0.5 只罚 L6、λ=2.0 全层）不能作为
> "干预无效"的证据。当前实现先对参与比值的向量做 RMS 归一化，且第 1 epoch 统计量近零时会打印
> `!! decorr statistic is ~0 ...`。v3 的 3-epoch 预检实测 0.006–0.010，无惩罚基线同期约 0.141，
> 惩罚项确实生效。`target` 模式批次噪声大，暂不建议；若要负相关，先用 `offdiag` 验证有效。

### D2：解码侧的信息量

```bash
python run_pipeline.py decoding --device cuda --seeds 0 --out results_ext \
    --dropout-mode classic --svm-trials 300 --svm-max-rows 1000000 \
    --cross-eval
python run_pipeline.py figures  --out results_ext --seeds 0
```

`--cross-eval` 会让每个子集在两个噪声条件下各测一次（训练在打乱噪声、测试在真实噪声，
以及反向），这就是 D2d 的 `w_diag`。

---

## 3. 产物

| 文件 | 内容 |
|---|---|
| `metrics/activations_seed0.npz` | `act_L2..L6`：`K×T×N` 试次激活 + 神经元索引 + 通道/位置 + 标签 |
| `metrics/information_summary_seed0.csv` | 每层一行。主读：`I`、`I_shuffled`（交叉拟合，≤log₂K）、`dI_model`、`dI_model_rel`、`I_model`、`I_model_shuffled`、`I_saturated`、`ceiling`、`I_dec`、`acc_dec`、`dacc_dec`。几何：`c_bar`、`c_eff`、`kappa`、`fisher_ratio`、`I_lin_pair_bits`、`signal_energy_k`、`fano_ratio`。诊断（不作结论）：`I_gauss`、`I_gauss_shuffled`、`dI_gauss`、`I_gauss_above_ceiling`、`I_null`、`I_corrected` |
| `metrics/information_IN_seed0.csv` | 长表：`subset_type, subset, layer, n, I, I_shuffled, dI_model, I2, ceiling, I_saturated` |
| `metrics/information_saturation_seed0.csv` | 每层：`I_per_neuron`、`n_half`、`loglog_slope`、`ratio_measured`、`ratio_uniform_model`、`Lambda`、`frac_ceiling`、`first_n_saturated`、`fit_ceiling_limited` |
| `metrics/information_alpha_seed0.csv` | 长表：`layer, alpha, psd_ok, min_eig, d2, c_eff, d2_rel, I_model, I_rel_model, I_saturated` |
| `metrics/information_uniform_seed0.csv` | 长表：`layer, c, c_min_uniform, psd_ok, c_realized, d2, c_eff, I_model, I_rel_model, I_saturated` |
| `metrics/information_decoder_seed0.csv` | 长表：`layer, alpha, psd_ok, acc_raw, acc_relu, I_raw, I_relu` |
| `metrics/information_phase_seed0.csv` + `.npz` | 每层：`r`、`r2`、`slope`、四象限占比；npz 存散点抽样 |
| `metrics/information_epochs_seed0.csv` | 长表：`epoch, layer, I, I_shuffled, dI_model, dI_model_rel, I_saturated, I_dec, dI_dec, acc_dec, dacc_dec, c_bar, c_eff` |
| `metrics/information_titration_seed0.csv` | 长表：`sigma`、`acc`、`acc_shuffled`、`dacc`、`I_dec`、`dI`（解码侧）、`I_model`、`dI_model`（模型侧）、`dI_model_sd`、`I_gauss`、`ceiling` |

> 两个 `I_model` 出现在不同文件里含义一致：**该协方差模型在自己假设下的 MI**（用
> `mi_mixture` 在给定矩上算，不重采样）。而 `I`/`I_shuffled` 是**实测响应的交叉拟合下界**。
> 前者回答"这个协方差能装多少比特"，后者回答"这批数据实际透出多少比特"，二者不可互换。
| `metrics/information_selftest_seed0.json` | 估计器自检（已知真值的合成数据） |
| `figures/figI0_phase_diagram` | D3：五层 `(r_sig, r_noise)` 散点 + 回归 + 四象限占比 |
| `figures/figI1_bits_by_layer` | D1/D4：每层 `I` vs `I_shuffled`；`c̄` vs `c_eff`（symlog，标 κ） |
| `figures/figI2_I_vs_N` | D5：`I(N)`、`I_shuffled(N)`、成对 `I₂(N)` + 独立参考线 |
| `figures/figI3_collapse` | D4：塌缩图 `x=N·c̄`、`y=I(N)/(N·I₁)`，与 `1/(1+x)` 对照 |
| `figures/figI4_alpha_sweep` | D7b：`d'²(α)/d'²(0)`，空心点 = 协方差被裁剪 |
| `figures/figI5_uniform_sweep` | D7a：均匀 `c` 扫描 + 可行性下限；右图 `d'²` 与 `1/(1+c_eff)` |
| `figures/figI6_subset_types` | D5d：三种子集抽法的 `I(N)/(N·I₁)` 与大 N 处的饱和比 |
| `figures/figI7_epochs` | D6：`I` 与 `ΔI` 随 epoch |
| `figures/figI8_decoder_alpha` | D7c：重着色后 SVM 准确率与 `I(S;Ŝ)` |

图与复现那套同规格：300 dpi PNG + PDF，同一套层配色。

---

## 4. 只重画图（不需要 GPU、不重算）

```bash
python run_pipeline.py figures --out results_ext --seeds 0
```

这个目录里没有复现的 `variability_*.npz`，所以它**只渲染扩展的 9 张图**，不写空 summary。
（在 `results_final/` 上跑同一条命令，则渲染论文那套图 + 顺带刷新扩展图。）

---

## 5. 参数

| 参数 | 配置键 | 默认 | 说明 |
|---|---|---|---|
| `--info-source` | `information.source` | `results_final` | 到哪找 checkpoint |
| `--info-images` | `information.n_images` | 100 | 刺激数 K |
| `--info-trials` | `information.n_trials` | 200 | 每刺激 MC 采样 T |
| `--info-neurons` | `information.n_neurons` | 96 | 每层下采样 N |
| `--info-subsets` | `information.n_subsets` | 20 | `I(N)` 的排列数（误差棒） |
| `--info-pairs` | `information.n_pairs` | 20 | `c_eff` / α 扫描用的刺激对 |
| `--info-pc` | `information.pc_dims` | 10 | MI 前投影维数；`0` = 不截断 |
| `--info-nmc` | `information.n_mc` | 200 | 模型 MI 的每类蒙特卡洛抽样数（150 时噪声约 0.01 bit） |
| `--info-shrink` | `information.shrink` | 1e-3 | 噪声协方差的岭（相对 `mean(diag S)`）；Cholesky 报错时调大 |
| `--info-epochs` | `information.epochs` | `[]` | D6：要读的 epoch 快照列表 |
| `--info-epoch-titrate` | `information.epoch_titrate` | `[]` | 在每个 epoch 快照上重做 D2e 滴定（如 `0 1 2`），产出 `figI11` |
| `--mc-keep-prob` | `information.mc_keep_prob` | `None` | **只改采样期**的 keep_prob（权重不动），用于 D6b-lite 掩码密度对比 |
| `--info-titrate` | `information.titrate` | `[]` | D2e：加噪的 σ 列表，如 `0 0.5 1 1.5 2 3` |
| `--info-titrate-reps` | `information.titrate_reps` | 1 | D2e：每个 σ 的独立噪声抽样数（3 → 误差棒） |
| `--info-from-npz` | `information.from_npz` | false | 复用 `activations_<tag>.npz`，跳过前向（改 σ 列表时用） |
| `--info-no-uniform` | `information.do_uniform` | true | 跳过 D7a |
| `--info-no-decoder` | `information.do_decoder` | true | 跳过 D7c（省约 1/3 时间） |
| — | `information.subset_types` | random/between/spread | D5d |
| — | `information.uniform_c` | −0.02…0.05 | D7a 网格 |
| — | `information.alpha` | −1…+1 共 9 档 | D7b 网格 |
| `--cross-eval` | `decoding.cross_eval` | false | D2d |
| `--decorr-lambda` | `train.decorr.lambda` | 0.0 | D7d 权重；0 = 完全跳过 |
| `--decorr-mode` | `train.decorr.mode` | offdiag | `offdiag` = 批次 `c̄`；`target` = 沿判别方向的 `c_eff` |
| `--decorr-target` | `train.decorr.target` | 0.0 | 目标值（负 = 要负相关） |
| `--decorr-layer` | `train.decorr.layer` | L6 | 在哪一层施加 |

任何字段都可用 `--set information.xxx=...` 覆盖（`--set` 永远最后生效）。

---

## 6. 五个必须先知道的口径

**① 两个估计器分工，别混用。** `I` / `I_shuffled` 是**交叉拟合**的（一半试次拟合 μ、Σ，
另一半评分），所以它是真信息的**下界**，标签置换零基线是 0.000（实测，此前用同一批试次
既拟合又评分时是 0.346）。`dI_model` 是"两个协方差模型各自在自己假设下的 MI 之差"，
这才回答"相关是否收费"；交叉拟合的差 `dI_fit` 不能用于这个目的——它把两个模型放在同一批
真实试次上评分，参数多的那个（96×96 协方差）被惩罚，于是出现 +0.03 bit 的假正值，
连符号都会翻。`dI_fit` 只作为诊断返回，不写进 CSV。

**② `I` 不能跨 K 比较。** K=100 时上限 log₂100 = 6.64 bit，K=10 时 3.32 bit。
K 由 `--info-images` 决定，报告里必须写明。

**③ 成对效应要给上界。** `I₂(N)` 是成对参照：N=2 时理论只差 1–2%，而估计器偏差就有 ±3%，
大概率测不出。写 `abs(ΔI₂/I) < 3%（95% CI）` 才诚实。

**④ 均匀负相关有硬下限 `c > −1/(N−1)`。** N=96 时是 −0.0105，N=250 时 −0.0040。
`uniform_c` 里更负的点会被裁剪，CSV 的 `psd_ok=False` 与图上的空心点标出它们；
这些点的 `I` 留空而不是给一个数——**"这个相关不存在"本身是结论**。

**⑤ 主口径是"离散 S + 高斯噪声"，不是那个行列式公式。** 早先用
`½log₂det(Σn+Σμ)/det(Σn)`，那是"R 与**连续高斯** S"的互信息：把 100 个离散刺激换成高斯，
`H(S)` 从 `log₂100 = 6.64` 变成几百 bit，结果随信噪比无限增长（实测 13.6–20.6 bit）。
它不是算错，是**估错了量**；作为上界仍成立，但松到没有信息量。现在的口径：

    I = log₂K + E[ log₂ P̂(S=k ∣ r) ]，  r 取自留出试次

`P̂` 是等协方差高斯的 softmax 后验，所以 `I ≤ log₂K` **由构造保证**，不需要事后裁剪。
每一行仍写 `ceiling = log₂K` 与 `I_saturated`；**`I_saturated=True` 时 `dI_model ≈ 0` 是
"刺激集用完了比特"，不是"相关免费"**，这类行不能拿来下结论（这正是 D2e 存在的理由）。
`I_gauss` 列保留为诊断，用来看连续-S 松弛到底松多少；`figI1` 已不再画它。

**⑥ 重着色后的激活可能为负。** ReLU 网络不会输出负值，所以 D7c 同时报 `acc_raw` 与
`acc_relu`。若两者斜率符号相反，说明该 α 已超出高斯几何适用的范围，应如实说明而不是挑一个报。

---

## 7. 自检（每次运行都会做）

阶段结束会跑 `dropvar.information.self_test()` 并存进 `information_selftest_seed0.json`：

```
gaussian_mi vs 解析解 (d'^2 = 1/2/4):  0.154/0.161   0.295/0.292   0.514/0.500
分箱 vs 高斯（真值 0.50）:  N=2  0.39/0.48      N=8  2.73/0.50   ← 分箱在 N=8 高估 5 倍
α 律: 经验 0.8047  vs  理论 0.8047                              ← 恒等式，误差 0
recolor: 对角误差 3.0e-15，均值误差 6.2e-15；uniform c=0 与打乱相差 0.0000 bit
decoder_mi: 完美 3.32 bit，随机 0.00 bit（期望 3.32 / 0）
```

第二行说明**分箱法在 N>3 时必须禁用**；第四行说明重着色只改非对角项（这正是
"只改相关、别的不动"的可验证版本）；第五行说明混淆矩阵的信息估计没写错。

---

## 8. 已知限制

- **单 seed、单 checkpoint**：与复现同一套限制（噪声相关在 seed 间波动 10–25%）。
- **PCA 截断有风险**：`--info-pc 10` 在 N≫T 时可能把判别方向截掉；
  `signal_energy_k` 就是用来检查这件事的（信号方差保留比例，正常应 > 0.8）。
- **D7c 的 SVM 是在重着色后的激活上训练的**，只回答"线性可读性是否跟着几何走"，
  不代表真实前向。
- **D7d 的噪声协方差来自一个 batch（32 样本）**，估计很粗；它作为正则项可用，
  作为测量不可用（测量请用 `information`）。
- **`I` 是"高斯 + 离散刺激标签"的口径**：非高斯成分（ReLU 的零膨胀）未建模，
  应读作"高斯近似下可提取的信息"。
