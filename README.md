# Guava-4B × LIBERO-PRO

用发布版 Guava-4B 在 LIBERO-PRO 上运行经过适配的抓取、移动和放置工具。表 3 对应的 60 个任务条件共评测 3,000 回，原生判定成功 1,389 回（46.3%）。[分套件结果](docs/table3-results.md)

## 跑通一回

在仓库根目录执行。需要 Linux x86-64、支持 CUDA 13 和 EGL 的 NVIDIA 驱动、Git、uv 和 C++ 编译器。单卡验证使用 RTX 4090 48 GB 和 uv 0.11.24。安装脚本以 Python 3.11 分别创建仿真、SAM3 和 vLLM 环境。

### 1. 准备 SAM3 权重

已有 `sam3.pt` 时，直接使用其路径。首次下载时，先在模型页申请访问，再在自己的账号下下载。[SAM3 模型页](https://huggingface.co/facebook/sam3)

```bash
uvx --from huggingface-hub hf auth login
uvx --from huggingface-hub hf download facebook/sam3 sam3.pt \
  --revision 3c879f39826c281e95690f02c7821c4de09afae7 --local-dir models
```

### 2. 安装并检查资产

```bash
bash scripts/setup.sh models/sam3.pt
source deps/runtime.env
```

脚本会校验 SAM3 权重，安装固定版本的 Guava、LIBERO-PRO、RoboSuite 和 Guava-4B，应用工具补丁，并检查 Object、Goal、Spatial 共 60 个任务的官方初始状态。看到 `Validated 60 benchmark tasks` 后即可开始评测。每次打开新终端，先执行 `source deps/runtime.env`。

### 3. 单卡评测

```bash
"$GUAVA_EVAL" src/run-libero-transfer.py runs/smoke \
  --gpus 1 --workers 1 --episodes 1 --paper-case libero_spatial_task/4
```

终端应打印 `ALL COMPLETE …/1`。打开 `runs/smoke/libero_spatial_task/4/episode_0001/result.json`，检查 `init_state_index` 为 `0`。这个状态在我们的单卡复测中得到 `success: true`。同目录的 `motion-feedback.json` 记录请求和实测末端位姿，`skill-feedback.json` 记录抓取和放置反馈。[验收结果](docs/table3-results.md#复现检查)

## 复现 3,000 回

运行 15 个分片，每个分片包含 4 个任务条件，每个条件使用 50 个官方初始状态。下面的命令在一张卡上逐个执行。并行时将各分片放在独立的作业容器中，并保留原输出目录编号。

```bash
for shard in $(seq 0 14); do
  printf -v out 'runs/table3/shard-%02d' "$shard"
  "$GUAVA_EVAL" src/run-libero-transfer.py "$out" \
    --gpus 1 --workers 2 --shard "$shard" 15
done
"$GUAVA_EVAL" src/summarize-libero-table3.py runs/table3
```

汇总文件为 `runs/table3/table3-results.json`，完整时 `completed` 为 `3000`。成功以 LIBERO-PRO 原生判定为准。对照原实验时，重点看同一任务和初始状态下的成功数。推理结果可能随 GPU 和运行环境变化。

## 工具改动

| 代码 | 改动 |
|---|---|
| [libero_skills.py](overlay/guava/tools/libero_skills.py) | 用 RGB-D 和指令关系区分相似物体，检查双指接触，估计放置支撑面 |
| [libero-transfer.py](src/libero-transfer.py) | 用 MuJoCo 原生末端做 IK，保留目标位姿避障并记录实际执行 |
| [Guava 补丁](patches/guava-libero-tools.patch) | 接入多候选分割、技能执行和真实工具反馈 |

服务启动失败时先看输出目录中 `gpu-0/vllm.log` 和 `gpu-0/sam3.log`。若报告 EGL 初始化失败，确认终端能运行 `nvidia-smi`，且容器已挂载 NVIDIA 驱动的 EGL 库。
