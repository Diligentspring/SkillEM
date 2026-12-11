# SkillRL 配置对照的六卡 IS-EM

仓库的主实验 `online-is-em-skillrl-aligned-6gpu-1000b-001` 在固定的 SkillRL Search SkillBank 上运行在线 IS-EM。每道题生成自己的执行技能。E 步按成功轨迹的执行似然为技能候选加权，M 步联合训练技能生成和轨迹执行。

## 检索和生成

| 项目 | 当前配置 |
| --- | --- |
| 编码器 | Qwen3‑Embedding‑0.6B，使用固定的模型版本。题目直接编码，技能按 SkillRL 可选 embedding 模式的顺序拼接 `title`、`principle` 和 `when_to_apply` |
| 候选库 | SkillRL 发布的 Search 库，含 10 条通用技能和 20 条题型专用技能。兼容公开 JSON 的 `query_type_skills` 键。运行中固定快照 |
| 排序与数量 | 按余弦相似度分别排序。通用池取前 6，跨题型专用池取前 6。随参考一起提供库中前 5 条通用避错提示。固定映射保存在 `references.json` |
| 生成模型与输入 | 同一个 Search‑7B‑SFT 模型读取题目、12 条参考技能、避错提示和已完成字段。训练和评估沿用同一套 prompt |
| 生成字段 | `title`、`principle`、`when_to_apply`。提示词要求技能适配当前题目的实体、关系和证据需求，并说明可观察的适用条件。三个字段的内容 token 上限分别为 32、1,024、256，另有 EOS |
| 技能使用 | 参考列表进入技能生成 prompt。执行器读取题目、生成技能和工具历史。SkillBank 的 `skill_id` 用于查找和记录 |

各取 6 条采用公开 embedding 实现中默认的两池配额策略，并令专用配额与论文的 K=6 一致。公开 README 的一个示例显式将专用配额设为 5。生成 prompt 将 SkillRL Search 蒸馏 prompt 的简洁、可执行、可迁移和失败规避要求用于逐题生成。SkillRL 上游由教师读成败轨迹、批量蒸馏库条目。在 IS-EM 中，生成先验只读取部署时可见的题目和参考，因此可以用同一个分布训练与评估。[SkillRL embedding 实现](https://github.com/aiming-lab/SkillRL/blob/4d984d455b9b02f0bad283cbe9ab3d66a7e5b89d/agent_system/memory/skills_only_memory.py#L199-L297) · [SkillRL Search 蒸馏 prompt](https://github.com/aiming-lab/SkillRL/blob/4d984d455b9b02f0bad283cbe9ab3d66a7e5b89d/skill_generation/search.py#L159-L193) · [本版生成 prompt](../skillem/online_model_router.py)

Wikipedia 检索与公开 SkillRL Search 配置的模型、语料、索引和返回数一致。两边用 E5‑base‑v2、Wiki‑18、E5 Flat 索引，每次返回 3 篇文档。当前运行使用 SkillEM 的 GPU Flat 服务。服务器实现、数值精度和并列分数顺序可能不同。[上游检索启动脚本](https://raw.githubusercontent.com/aiming-lab/SkillRL/4d984d455b9b02f0bad283cbe9ab3d66a7e5b89d/examples/search/retriever/retrieval_launch.sh) · [上游环境 Top‑3 配置](https://github.com/aiming-lab/SkillRL/blob/4d984d455b9b02f0bad283cbe9ab3d66a7e5b89d/verl/trainer/config/ppo_trainer.yaml#L304-L308)

## 训练配置

正式运行使用 6 卡 FSDP、BF16、FlashAttention 2 和全参数训练，学习率 1e-6。每批采 64 道 NQ 或 HotpotQA 题，每题采 8 条轨迹，从成功集合随机取一条。E 步对每道入选题采 16 个技能候选。每次执行最多 4 个环境步，prompt 和单步动作上限分别为 6,000 和 1,024 token。正式配置默认采集 1,000 批，共 64,000 个题目位置和 512,000 条计划轨迹。GRPO 的 KL 损失、无效动作罚项、梯度累积次数和基于验证失败的扩库机制属于它的更新路径。

Round 0、每 5 次 M 步更新和末批使用同一份 128 题验证集。训练完自动测试验证 Macro EM 最高的训练后 checkpoint，测试集含 7 个数据集，每个默认 16 道题。每批保存训练 loss、执行阶段耗时、技能候选和权重。正式训练输出包括 `curves.png` 和 `evaluation/complete.json`。

## 获取代码与安装

在 Linux GPU 服务器上克隆 GitHub 的 `main`。下面用独立目录存放六卡实验。已有本版源码时，进入已有目录并设置 `WORK`。

```bash
export WORK="${WORK:-$HOME/skillem-work}"
mkdir -p "$WORK"
git clone --branch main https://github.com/Diligentspring/SkillEM.git "$WORK/SkillEM-aligned6"
cd "$WORK/SkillEM-aligned6"
nvidia-smi -L
```

以下是 Linux x86_64、A800 和 CUDA 11.8 方案。新服务器已有兼容的 PyTorch 与 FlashAttention 2 时，直接将 `SKILLEM_PYTHON` 设为该环境的 Python 路径。安装 Torch 的 CUDA 版本需受当前 NVIDIA 驱动支持。

```bash
conda create -p "$WORK/envs/skillem-aligned6" -c conda-forge python=3.11 pip -y
conda activate "$WORK/envs/skillem-aligned6"
export SKILLEM_PYTHON="$CONDA_PREFIX/bin/python"

"$SKILLEM_PYTHON" -m pip install torch==2.6.0 \
  --index-url https://download.pytorch.org/whl/cu118 --timeout 180
"$SKILLEM_PYTHON" -m pip install --index-url https://pypi.tuna.tsinghua.edu.cn/simple \
  numpy==1.26.4 pyarrow==19.0.1 transformers==4.51.3 \
  peft==0.15.2 accelerate==1.6.0 datasets==3.6.0 faiss-cpu==1.9.0.post1 \
  packaging ninja setuptools wheel matplotlib 'fastapi>=0.115,<1' 'uvicorn>=0.30,<1' --timeout 180
```

在进行源码构建时，`nvcc --version` 应显示 CUDA 11.8。如果服务器没有该 toolkit，可在这个环境内安装，再按其真实位置设置 `CUDA_HOME`。

```bash
conda install -y 'nvidia/label/cuda-11.8.0::cuda-toolkit'
export CUDA_HOME="$CONDA_PREFIX"
```

如果服务器提供现成的 CUDA 11.8 toolkit，可用服务器路径替代上面的安装步骤。随后安装并检查 FlashAttention 2。[PyTorch 2.6.0 CUDA 安装](https://pytorch.org/get-started/previous-versions/#v260) · [FlashAttention 2.7.4.post1](https://github.com/Dao-AILab/flash-attention/releases/tag/v2.7.4.post1)

```bash
MAX_JOBS=4 "$SKILLEM_PYTHON" -m pip install --no-build-isolation \
  --index-url https://pypi.tuna.tsinghua.edu.cn/simple 'flash-attn==2.7.4.post1'
CUDA_VISIBLE_DEVICES=0,1,2,3,4,5 "$SKILLEM_PYTHON" -c \
  'import torch, flash_attn; print(torch.__version__, torch.version.cuda, torch.cuda.device_count(), flash_attn.__version__); assert torch.cuda.device_count() == 6'
```

## 下载和准备材料

空服务器需下载 Search‑7B‑SFT、数据集、Wiki‑18、E5 模型与索引以及 Qwen3‑Embedding。脚本从固定版本下载，在本目录准备清理后的数据和索引。Wikipedia 原始分片、拼接后的索引、语料缓存及训练 checkpoint 都会占用磁盘。

```bash
export HF_ENDPOINT=https://hf-mirror.com
nohup bash scripts/prepare_server_assets.sh all \
  > "$WORK/skillem-aligned6-assets.log" 2>&1 < /dev/null &
tail -f "$WORK/skillem-aligned6-assets.log"
```

如果已经从旧服务器复制了完整处理后数据与 Wikipedia 材料，将 `BASE` 改为已有数据、Search 模型和 E5 检索材料所在的仓库目录，即可引用这些资产。Qwen3 单独检查和下载，权重约 1.2 GB。检查成功会打印固定版本。

```bash
export BASE="$WORK/SkillEM"
bash scripts/link_fixed_reference_assets.sh "$BASE"
export RETRIEVER_REPO_DIR="$BASE"

if ! "$SKILLEM_PYTHON" -m scripts.prepare_skillrl_aligned check; then
  HF_HUB_OFFLINE=0 "$SKILLEM_PYTHON" -m scripts.prepare_skillrl_aligned download \
    --endpoint https://hf-mirror.com
fi
"$SKILLEM_PYTHON" -m scripts.prepare_skillrl_aligned check
```

用空服务器下载方式准备材料时，执行 `export RETRIEVER_REPO_DIR="$PWD"`，服务会读取新目录下的 E5 和 Wiki‑18 资产。

## GPU 分配和启动

GPU **0–5** 用于训练、验证和自动测试。GPU **6** 用 Qwen3‑Embedding 预计算训练与评估题目的技能排序，输出参考表后释放显存。在线阶段直接读取参考表。GPU **7** 上常驻 E5 Wikipedia 检索服务。

```bash
nohup env SKILLEM_REPO_DIR="$PWD" RETRIEVER_REPO_DIR="${RETRIEVER_REPO_DIR:-$PWD}" \
  RETRIEVER_GPU=7 RETRIEVER_PORT=8033 RETRIEVER_SEARCH_BACKEND=cuda-flat \
  bash scripts/start_profiled_retriever.sh \
  > "$WORK/skillem-aligned6-e5.log" 2>&1 < /dev/null &
```

用 `curl -fsS http://127.0.0.1:8033/healthz` 确认服务就绪，输出中的 `backend` 应为 `cuda-flat`。加载大型索引和语料需要时间，可以查看 `$WORK/skillem-aligned6-e5.log`。

短跑只运行一批，采 8 道题。每题采 8 条轨迹，E 步为每道入选题采 4 个技能候选。验证用 128 题，测试每个数据集取 2 题。

```bash
CUDA_VISIBLE_DEVICES=6 "$SKILLEM_PYTHON" -m scripts.prepare_skillrl_aligned prepare \
  --mode smoke --output reference-plans/smoke-6gpu --device cuda:0

SKILLEM_CONTROL_DIR="$PWD/reference-plans/smoke-6gpu" \
  TRAIN_NAME=online-is-em-skillrl-aligned-6gpu-smoke-001 \
  CUDA_VISIBLE_DEVICES=0,1,2,3,4,5 bash scripts/run_online_skillrl_aligned.sh
```

正式运行先生成 1,000 批参考计划，再后台启动。训练批大小仍是全局 64 题，六个 rank 会处理不等长分片。续跑使用同一份计划、运行名和六卡配置。计划文件决定运行批数。已有的 100 批计划仍对应 100 批。计划生成命令要求输出目录尚未创建，续跑时直接复用已有计划。

```bash
CUDA_VISIBLE_DEVICES=6 "$SKILLEM_PYTHON" -m scripts.prepare_skillrl_aligned prepare \
  --batches 1000 --output reference-plans/formal-6gpu-1000b --device cuda:0

nohup env SKILLEM_CONTROL_DIR="$PWD/reference-plans/formal-6gpu-1000b" \
  TRAIN_NAME=online-is-em-skillrl-aligned-6gpu-1000b-001 CUDA_VISIBLE_DEVICES=0,1,2,3,4,5 \
  bash scripts/run_online_skillrl_aligned.sh \
  > "$WORK/online-is-em-skillrl-aligned-6gpu-1000b-001.launch.log" 2>&1 < /dev/null &
```

## 用初始模型测同一份测试集

在六卡版代码目录运行。将 `RUN` 指向待测运行目录，含 `config.json`、`identity.json`、`skillbank.json` 和 `inputs/test.jsonl`。脚本按保存的配置选择六卡或四卡，复用该运行的初始化和测试种子。运行目录在其他位置时，用 `--repo-dir` 指定原代码库。

```bash
RUN="$PWD/runs/online-is-em-skillrl-aligned-6gpu-1000b-001"
CUDA_VISIBLE_DEVICES=0,1,2,3,4,5 bash scripts/test_round0.sh --run-dir "$RUN"
cat "$RUN/evaluation-round0/complete.json"
```

若文档检索端点迁移，可传 `--retriever-url http://127.0.0.1:8033/retrieve`。评测输出独立放在 `evaluation-round0/`。

## 吞吐诊断

采集和评估按 token 解码，并在每个环境步等待检索返回。查看日志里的 `elapsed`、`retriever_wait` 和 `HTTP`。如果 `retriever_wait` 占比较高，先看服务端队列延迟与 GPU 索引检索耗时。若占比较低，在独立运行中把 `ONLINE_GENERATION_BATCH` 和 `ONLINE_ROLLOUT_BATCH` 同时从 8 提高到 16，再比较有效吞吐和峰值显存。只扩大生成 batch 且外层每次仍送入 8 条，采集阶段得不到 16 条输入。

E 步的 `e_generate` 从候选生成计时，`e_score` 从重放成功轨迹打分计时。E 步复用已记录的文档。生成时间占优时，优先试增大生成 batch。打分占优且显存有余量时，再试增加 `ONLINE_MAX_LOGIT_ROWS`。按批汇总在 `train/round-*/progress.json` 的 `seconds_by_phase_max_rank`。不同阶段的最慢 rank 可能不同。用每批耗时、有效轨迹数、OOM 和 GPU 峰值显存选设置。GPU 利用率也可用 `nvidia-smi dmon -s um -d 1` 一起观察。
