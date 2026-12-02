# Guava-4B 的 LIBERO-PRO 工具包

在官方 Guava 代码上补充 RGB-D 定位、抓取确认、持物避障和放置估计。这里提供可安装的工具代码和调用这些工具的 LIBERO-PRO 评测入口。[复测记录](docs/table3-results.md#复现检查)

## 1. 安装到已有的 Guava 仓库

从本工具包的根目录运行。将 `../guava-release` 改成自己的官方 Guava checkout 路径。

```bash
export GUAVA_CHECKOUT="$(cd ../guava-release && pwd)"
bash scripts/install-tools.sh "$GUAVA_CHECKOUT"
```

验证所用的 Guava 基础提交是 [`8eeed908`](https://github.com/hdacnw/guava-release/commit/8eeed908bef4fb63c8bfc7c4e2fa2f5684eb067f)。需要新 checkout 时，在工具包根目录运行以下两条命令，再执行上面的安装命令。

```bash
git clone https://github.com/hdacnw/guava-release.git ../guava-release
git -C ../guava-release checkout --detach 8eeed908bef4fb63c8bfc7c4e2fa2f5684eb067f
```

安装入口只需要 Bash 和 Git。它先检查已有文件和补丁能否应用，然后把代码写入目标 checkout。对同一版本重复执行会跳过已安装内容。安装结果可通过 `git -C "$GUAVA_CHECKOUT" status --short` 查看。

## 2. 安装了哪些代码

下表中的目标路径均相对于官方 Guava checkout。

| 本工具包的来源 | 安装到 Guava | 用途 |
|---|---|---|
| [`libero_skills.py`](overlay/guava/tools/libero_skills.py) | `guava/tools/libero_skills.py` | 用 RGB-D 和指令关系筛选物体。`grasp` 选择进场姿态并检查双指接触。`align(top)` 估计支撑面和建议放置位置。 |
| [工具接入补丁](patches/guava-libero-tools.patch) | `guava/tools/tools.py`、`guava/perception/sam3.py`、`guava/collection/trajectory.py`、`guava/inference/xml_tool_parser.py` | 为 `grasp` 和 `align` 提供挂钩，让 SAM3 返回多个候选，并保留工具实际反馈。 |
| [`libero-transfer.py`](src/libero-transfer.py) | `scripts/libero_pro/libero-transfer.py` | `LiberoRollout.reset()` 把上述能力绑定到 Guava 的工具接口。`CartesianLiberoArm` 用 MuJoCo 原生 IK 和避障执行 `move`，记录请求与实测位姿。 |
| [评测脚本](src/) | `scripts/libero_pro/` | `run-libero-transfer.py` 启动 Guava 和 SAM3。其余脚本负责官方初始状态、资产配置及原生评分汇总。 |
| [SAM3 本地权重补丁](patches/sam3-local-checkpoint.patch) | `guava/scripts/sam3_server.py` | 让 SAM3 服务读取 `GUAVA_SAM3_CHECKPOINT` 指定的权重。 |

评测时运行安装到 Guava 的 `scripts/libero_pro/run-libero-transfer.py`。它会创建 `LiberoRollout` 并启用工具挂钩。模型继续根据图像和工具反馈自行选择工具与参数。

## 3. 确认改进工具已生效

完整运行需要 Linux x86-64、支持 CUDA 13 和 EGL 的 NVIDIA 驱动、uv 和 C++ 编译器。已验证的 GPU 为 RTX 4090 48 GB。已有 `sam3.pt` 可直接使用其路径，首次下载需在 Hugging Face 取得访问权限。[SAM3 模型页](https://huggingface.co/facebook/sam3)

```bash
uvx --from huggingface-hub hf auth login
uvx --from huggingface-hub hf download facebook/sam3 sam3.pt \
  --revision 3c879f39826c281e95690f02c7821c4de09afae7 --local-dir models
bash scripts/setup.sh models/sam3.pt "$GUAVA_CHECKOUT"
source deps/runtime.env
```

`setup.sh` 复用指定的 Guava checkout，安装固定版本的依赖和权重，并检查 60 个任务的官方初始状态。看到 `Validated 60 benchmark tasks` 后，先跑一回。

```bash
"$GUAVA_EVAL" "$GUAVA_REPO/scripts/libero_pro/run-libero-transfer.py" runs/smoke \
  --gpus 1 --workers 1 --episodes 1 --paper-case libero_spatial_task/4
```

- `runs/smoke/manifest.json` 中的 `skill_variant` 应为 `rgbd_grounding_contact_aware_v1`。
- `runs/smoke/libero_spatial_task/4/episode_0001/` 下，`skill-feedback.json` 记录抓取和放置反馈，`motion-feedback.json` 记录运动。单卡复测中，`result.json` 的 `init_state_index` 为 `0`，`success` 为 `true`。[复测记录](docs/table3-results.md#复现检查)

## 4. 复现表 3 的 3,000 回

每个任务条件使用 50 个官方初始状态。以下命令在单卡上顺序运行 15 个分片，最后生成 `runs/table3/table3-results.json`。并行时将各分片放进独立作业容器，保留相同的目录编号。

```bash
for shard in $(seq 0 14); do
  printf -v out 'runs/table3/shard-%02d' "$shard"
  "$GUAVA_EVAL" "$GUAVA_REPO/scripts/libero_pro/run-libero-transfer.py" "$out" \
    --gpus 1 --workers 2 --shard "$shard" 15
done
"$GUAVA_EVAL" "$GUAVA_REPO/scripts/libero_pro/summarize-libero-table3.py" runs/table3
```

完整汇总的 `completed` 为 `3000`。原实验通过 1,389 回（46.3%），以 LIBERO-PRO 原生判定计分。推理结果可能随 GPU 和环境变化。[分套件结果](docs/table3-results.md)
