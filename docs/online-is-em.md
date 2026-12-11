# 在线 IS-EM 实验

当前主实验使用 `configs/search_online_skillrl_aligned_is_em.json`。生成输入 `x` 包括题目、Qwen3-Embedding 检索的 12 条参考技能，以及固定库里的避错提示。生成器输出适配当前题目的技能 `z`。执行器读取题目、`z` 和工具交互历史。运行与配置详见 [六卡实验指南](skillrl-aligned-is-em.md)。

每批先采集，再训练。每题采 8 条独立轨迹，从成功集合随机选一条作为 `y`。E 步用更新前的模型采样 `z`，在原有工具观察下重放成功轨迹，为每个候选计算执行似然。候选权重在题内归一化。M 步固定这些权重，联合最小化技能生成和轨迹执行的加权负对数似然。SkillBank 和参考计划在整次运行中固定。

Round 0 评估初始模型。每 5 次优化器更新和最后一批复用同一份 128 题验证集。训练完成后，自动对验证 Macro EM 最高的训练后 checkpoint 进行测试。有限样本和梯度更新下，IS-EM 的似然没有逐轮单调增长保证。

## 实验产物

| 路径（相对运行目录） | 内容 |
| --- | --- |
| `config.json`、`identity.json` | 本次运行的实际配置和复现标识 |
| `inputs/validation.jsonl`、`inputs/test.jsonl` | 固定的验证与测试题集合 |
| `train/round-*/collection-rank-*.jsonl` | 每个 rank 采集的轨迹及其评分 |
| `skillbank.json` | 固定库快照 |
| `train/round-000/metrics.json` | 初始模型在 step 0 的验证成绩 |
| `train/round-*/progress.json` | 采集、E/M 步耗时及已完成的验证。`validation_delta_from_round0` 记录 Macro EM 比例差 |
| `train/round-*/train-curve.jsonl` | 总损失、skill 生成损失和执行损失 |
| `train/round-*/posterior-rank-*.jsonl` | 每题的全部后验候选、权重、执行似然及 ESS |
| `train/round-*/mstep-cases-rank-*.jsonl` | 每题权重最高的技能候选、参考 ID 和成功轨迹 ID |
| `train/best.json`、`train/latest.json` | 验证最优的训练后 checkpoint 和最近一个可恢复的 checkpoint |
| `evaluation/complete.json`、`curves.png` | 最终测试、基线比较和训练曲线 |

验证和测试用精确匹配（EM）评分。比较训练前后效果时，先在同一验证集上看 Macro EM 的变化，再看 NQ 和 HotpotQA 的分项。在线训练的题目与成功轨迹随轮次变化，训练 loss 反映各批的加权目标。

## 复现旧版四卡实验

在历史提交 `d4a7870ed7ef1e7bb96f3914a113dc6c6adad7a2` 的独立检出中使用原数据和配置。该版本的生成器读取 E5 检索的 top-1 参考，并输出五字段执行技能。[旧版四卡实验说明](https://github.com/Diligentspring/SkillEM/blob/d4a7870ed7ef1e7bb96f3914a113dc6c6adad7a2/docs/online-is-em.md)
