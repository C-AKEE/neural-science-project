# 课程报告的最终结果

- **训练与测试**：[十个锁定模型的官方测试结果](training/final.json)、[验证集 L6 噪声指标](training/validation_noise.json)。同目录的协议、训练/验证索引、权重哈希和测试开启记录用于核查来源。
- **正式模型权重**：交付包已剔除 `training/ckpt/`（原本地按种子和保留率分十个目录，含 `best_val.pt` 与 `last.pt`）。权重哈希见 [training/locked.json](training/locked.json) 与 [training/protocol.json](training/protocol.json)。
- **L6 置换实验**：[主图](l6/decision_margin.png)、[统计汇总与区间](l6/summary.json)、[冻结设计、条件顺序及字段含义](l6/design.json)。十个 NPY 文件为每个种子和保留率的逐图读数，是重算配对区间的输入，不是临时缓存。
- **解读与复核**：[课程主报告](../report/07_十模型评估与决策间隔.md) · [从现有数组复算和绘图](../README.md)。仅重算上述统计不需要加载权重。采样脚本及冻结设计保留原实验路径，不应当作本地提交包的目录清单。
