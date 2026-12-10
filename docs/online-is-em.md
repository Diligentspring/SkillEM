# Online IS-EM 实验说明

## 固定参考配置

`configs/search_online_fixed_reference_is_em.json` 定义固定参考实验。每道题的生成输入 \(x\) 由题目和 E5 检索到的 top‑1 skill 构成。E5 使用 SkillBank 条目的 `when_to_apply` 和 `preconditions` 排序。策略模型输出一个包含五个字段的执行 skill \(z\)。执行器读取题目、\(z\) 和工具交互历史。

每批从训练集抽取问题。每题在相同参考下采 8 条轨迹，随机选一条成功轨迹作为 \(y\)。E 步从 \(P_\theta(z\mid x)\) 采样，按完整轨迹的执行似然归一化候选权重。M 步固定这些候选及权重，联合更新 skill 生成和条件执行。SkillBank 在整次运行中保持固定。

| 项目 | 正式配置 |
| --- | --- |
| 初始模型 | Search‑7B‑SFT |
| 训练 | 4 卡 FSDP、BF16、FlashAttention 2、全参数更新 |
| 采集 | 100 批，每批 256 道题，每题 8 条轨迹 |
| E 步 | 每道纳入训练的题采 16 个候选 |
| 字段上限 | `steps` 为 1024 个内容 token，其余四个字段各 128 个 |
| 验证 | Round 0、每 5 批和末批，使用同一份 128 题 |
| 测试 | 最佳训练后验证 checkpoint，每个测试数据集默认 16 题 |

`configs/search_online_model_routed_is_em.json` 保留显式加载决策对照。`scripts/run_online_task_paired.sh` 提供按题比较带参考和留空两组轨迹的对照。

## 运行准备

按仓库根目录 [README](../README.md) 的下载和数据准备步骤生成下列材料。

- `data/processed_clean/train.jsonl` 和 `data/processed_clean/validation.jsonl`
- `data/processed/test.jsonl`
- `data/search_skills_schema_corrected.json`，随源码提供
- `materials/models/Search-7B-SFT` 和 `materials/models/e5-base-v2`
- `materials/retrieval/e5_Flat.index` 和 `materials/retrieval/wiki-18.jsonl`

GPU 环境使用 PyTorch、Transformers 4.51.3、与 CUDA 匹配的 FlashAttention 2 和 Matplotlib。独立检索进程还使用 FAISS、FastAPI 和 Uvicorn。`SKILLEM_PYTHON` 可指定已安装依赖的 Python 解释器。运行命令从仓库根目录执行。

启动或复用 `8033` 上的 GPU 检索服务。新启动时用 `RETRIEVER_GPU` 指定独立于训练的显卡。索引驻留显存，加载前要留出足够空间。

```bash
RETRIEVER_GPU=7 RETRIEVER_PORT=8033 RETRIEVER_SEARCH_BACKEND=cuda-flat \
  bash scripts/start_profiled_retriever.sh
```

在训练终端核对健康状态，再运行短跑和正式训练。`/healthz` 返回的 `backend` 应为 `cuda-flat`。

```bash
curl -fsS http://127.0.0.1:8033/healthz
export CUDA_VISIBLE_DEVICES=0,1,2,3
export RETRIEVER_EXTERNAL=1 RETRIEVER_PORT=8033
bash scripts/run_online_fixed_reference.sh smoke
bash scripts/run_online_fixed_reference.sh train
```

短跑采集 32 道题，训练一批，并用相同的 128 道题完成 Round 0 和训练后验证。各模式有独立的默认运行名。可以用 `TRAIN_NAME` 指定新运行目录。续跑使用相同运行名、配置、数据和 rank 数，从最新完整训练 checkpoint 继续，并复用已完成的 Round 0。

## 实验产物

| 路径（相对运行目录） | 内容 |
| --- | --- |
| `inputs/validation.jsonl` | 固定的验证题集合 |
| `skillbank.json` | 固定库快照 |
| `train/round-000/metrics.json` | 初始模型在 step 0 的验证成绩 |
| `train/round-*/progress.json` | 采集、E/M 步耗时及已完成的验证。`validation_delta_from_round0` 记录 Macro EM 比例差 |
| `train/round-*/train-curve.jsonl` | 总损失、skill 生成损失和执行损失 |
| `train/round-*/posterior-rank-*.jsonl` | 每题的全部后验候选、权重、执行似然及 ESS |
| `train/round-*/mstep-cases-rank-*.jsonl` | 每题代表性 skill、参考 ID 和成功轨迹 ID |
| `train/best.json`、`train/latest.json` | 验证最优的训练后 checkpoint 和最新完整 checkpoint |
| `evaluation/complete.json`、`curves.png` | 最终测试、基线比较和训练曲线 |

验证和测试用精确匹配（EM）评分。比较训练前后效果时，先在同一验证集上看 Macro EM 的变化，再看 NQ 和 HotpotQA 的分项。在线训练的题目与成功轨迹随轮次变化，训练 loss 反映各批的加权目标。
