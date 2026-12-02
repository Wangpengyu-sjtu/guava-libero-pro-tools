# Guava-4B 的 LIBERO-PRO 工具适配

使用发布的 Guava-4B 权重评测 LIBERO-PRO 表 3 的 Object、Goal 和 Spatial 套件。原始 3,000 回评测通过 1,389 回，平均成功率为 46.3%。位置扰动为 45.4%，任务指令扰动为 47.2%。[分套件结果](docs/table3-results.md)

## 代码入口

| 文件 | 用途 |
|---|---|
| [libero_skills.py](overlay/guava/tools/libero_skills.py) | RGB-D 目标选择、抓取姿态、双指接触检查和支撑面估计 |
| [libero-transfer.py](src/libero-transfer.py) | MuJoCo 原生 IK、坐标转换、持物避障和单任务评测 |
| [run-libero-transfer.py](src/run-libero-transfer.py) | 启动本地 Guava 与 SAM3，运行单个案例或分片评测 |
| [Guava 工具补丁](patches/guava-libero-tools.patch) | 多候选分割接口、抓取和对齐挂钩、工具反馈与调用解析 |

模型负责选工具和填写参数。适配器把模型给出的目标变换到机器人坐标系，选择执行路径，并分别记录请求与实测末端位置。任务成败由 LIBERO-PRO 原生判定。

## 运行

需要 Linux x86-64、Python 3.11、NVIDIA CUDA/EGL、Git 和 `uv`。可直接使用已有的 Guava 评测、SAM3 和 vLLM 环境，也可按 [Guava 上游安装步骤](https://github.com/hdacnw/guava-release#-installation) 准备三套独立环境。

在本仓库根目录执行以下命令，将工具补丁应用到对应的 Guava 版本。

```bash
export SHARE_ROOT="$PWD"
mkdir -p deps
git clone https://github.com/hdacnw/guava-release.git deps/guava
export GUAVA_REPO="$SHARE_ROOT/deps/guava"
git -C "$GUAVA_REPO" checkout --detach 8eeed908bef4fb63c8bfc7c4e2fa2f5684eb067f
git -C "$GUAVA_REPO" apply "$SHARE_ROOT/patches/guava-libero-tools.patch"
git -C "$GUAVA_REPO" apply "$SHARE_ROOT/patches/sam3-local-checkpoint.patch"
cp "$SHARE_ROOT/overlay/guava/tools/libero_skills.py" "$GUAVA_REPO/guava/tools/"

git clone https://github.com/Zxy-MLlab/LIBERO-PRO.git deps/libero-pro
export LIBERO_PRO_ROOT="$SHARE_ROOT/deps/libero-pro"
git -C "$LIBERO_PRO_ROOT" checkout --detach eafdb809426b13153aa1e4c42d6601844217dfec
hf download zhouxueyang/LIBERO-Pro --repo-type dataset \
  --revision c86fc3b8293185a6f373677018ff3e37f8391602 --local-dir deps/libero-data
hf download AIcell/Guava-4B \
  --revision 19a8c77544cf7c161966f49bbb2654b85c6b2fa3 --local-dir models/guava-4b
```

原评测使用 [RoboSuite 固定版本](https://github.com/ARISE-Initiative/robosuite/commit/a498b087d4bc5a3981e3d27030d09bc537a537f3)。评测环境还需能导入 PyTorch、BDDL 及 LIBERO-PRO 的仿真依赖。将下列 Python 和环境目录换成已准备好的本机路径，`GUAVA_SAM3_CHECKPOINT` 指向自己取得的 [SAM3 权重](https://huggingface.co/facebook/sam3)。

```bash
export GUAVA_EVAL=/path/to/eval/bin/python
export GUAVA_SAM3=/path/to/sam3/bin/python
export GUAVA_SERVE=/path/to/serve
export GUAVA_SAM3_CHECKPOINT=/path/to/sam3.pt
export GUAVA_WEIGHTS="$SHARE_ROOT/models/guava-4b"
export LIBERO_CONFIG_PATH="$SHARE_ROOT/.libero"
export PYTHONPATH="$GUAVA_REPO:$LIBERO_PRO_ROOT${PYTHONPATH:+:$PYTHONPATH}"
export MUJOCO_GL=egl

"$GUAVA_EVAL" src/prepare-libero.py "$LIBERO_PRO_ROOT" "$SHARE_ROOT/deps/libero-data"
"$GUAVA_EVAL" src/run-libero-transfer.py runs/smoke \
  --gpus 1 --workers 1 --episodes 1 --paper-case libero_object_swap/0
```

全量评测对 60 个案例各运行 50 个初始状态。以下示例在单卡运行一个分片。将编号设为 0 至 14，并为各分片使用不同目录。

```bash
"$GUAVA_EVAL" src/run-libero-transfer.py runs/table3/shard-00 --gpus 1 --workers 1 --shard 0 15
"$GUAVA_EVAL" src/summarize-libero-table3.py runs/table3
```

轨迹目录按回合保存 `result.json`、`motion-feedback.json` 和 `skill-feedback.json`，可以核对原生分数、末端跟踪和工具反馈。
