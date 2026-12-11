# 安装与使用

最短验证路径是启动 B-5k 服务，再让它在一个 Plus 变体上运行到成功或超时。策略进程负责 JAX 推理，仿真进程负责 EGL 渲染和执行动作。两者通过本机 WebSocket 通信，可以使用各自的 Python 环境。[权重下载页](https://huggingface.co/Ethan-Zheng136/Baby/tree/main)

<a id="policy"></a>
## 1. 准备策略环境

使用 Linux、Bash、Git 和支持 CUDA 的 NVIDIA GPU。权重文件合计约 15.9 GiB，另需为 Python 环境、仿真资源和编译缓存预留空间。下表列出本次评测机器上实际使用的主要版本。

| 进程 | Python | 主要依赖 |
| --- | --- | --- |
| 策略服务 | 3.11.18 | JAX 0.5.3、Flax 0.10.2、Optax 0.2.4、Orbax Checkpoint 0.11.13、NumPy 1.26.4 |
| 仿真客户端 | 3.10.22 | MuJoCo 3.3.2、robosuite 1.4.0、NumPy 1.22.4、PyTorch 2.7.1+cpu、websockets 13.1 |

在终端 A 克隆两个代码仓库。保留 `BABY_ROOT` 和 `ATOMIC_REPO` 这两个环境变量，后面的命令会用到它们。

```bash
git clone https://github.com/Ethan-Zheng136/Baby.git
cd Baby
export BABY_ROOT="$PWD"
export ATOMIC_REPO="$(dirname "$BABY_ROOT")/AtomicVLA-B5"
git clone https://github.com/zhanglk9/AtomicVLA.git "$ATOMIC_REPO"
git -C "$ATOMIC_REPO" checkout --detach 33d2f98574a52838b9db34b334bd5cc6cbe57f50
git -C "$ATOMIC_REPO" apply --check "$BABY_ROOT/patches/atomic-b5.patch"
git -C "$ATOMIC_REPO" apply "$BABY_ROOT/patches/atomic-b5.patch"
```

在该 Atomic 检出目录中按作者的 Linux 安装指南建立并激活策略环境，安装 `openpi` 和 `openpi-client`。补丁使动作模型可以接收 Manager 输出的专家权重。首次加载会读取 PaliGemma tokenizer；离线机器需提前准备好 `big_vision/paligemma_tokenizer.model` 的 OpenPI 缓存。[Atomic 安装步骤](https://github.com/zhanglk9/AtomicVLA/blob/33d2f98574a52838b9db34b334bd5cc6cbe57f50/INSTALL.md) · [被修改文件的哈希](../patches/provenance.json)

## 2. 下载、校验并启动

在终端 A 的策略环境运行以下命令。第一行检查 JAX 是否能看到 GPU；下载程序使用 `huggingface_hub`，并将文件放到服务预期的 `experiments/` 子目录。

```bash
cd "$BABY_ROOT"
python -c 'import jax; print(jax.devices("gpu"))'
python scripts/fetch_weights.py
CUDA_VISIBLE_DEVICES=0 bash scripts/serve_b5.sh 8000
```

下载完成时会显示 `Verified 23 files`。已有权重时可以单独运行 `python scripts/fetch_weights.py --verify-only`。保留终端 A，在同一机器的终端 B 检查服务；模型完成装载后应返回 `OK`。

```bash
curl -fsS http://127.0.0.1:8000/healthz
```

<a id="rollout"></a>
## 3. 跑一个 LIBERO-Plus 变体

终端 B 使用独立的仿真环境，从 **Baby 仓库根目录**开始。下面的命令将 Plus 检出到与 Baby 并列的目录。使用已有 Plus 环境时，先确认检出版本和资源位置。

```bash
export BABY_ROOT="$PWD"
export ATOMIC_REPO="$(dirname "$BABY_ROOT")/AtomicVLA-B5"
export PLUS_REPO="$(dirname "$BABY_ROOT")/LIBERO-plus-B5"
git clone https://github.com/sylvestf/LIBERO-plus.git "$PLUS_REPO"
git -C "$PLUS_REPO" checkout --detach 4976dc30028e805ff8094b55501d532c48fec182
git -C "$PLUS_REPO" apply --unidiff-zero --check "$BABY_ROOT/patches/libero-plus-compatibility.patch"
git -C "$PLUS_REPO" apply --unidiff-zero "$BABY_ROOT/patches/libero-plus-compatibility.patch"
```

按 Plus 作者的安装步骤在仿真环境安装依赖，将官方 `assets.zip` 解压到 `$PLUS_REPO/libero/libero`，确保 `assets/` 下可以直接找到对象、材质和场景。评测用兼容补丁处理可信官方初态文件的 PyTorch 加载、运动模糊图像解码、包发现和 BDDL 路径。模拟器读取的 `config.yaml` 应将 `bddl_files`、`init_states`、`assets` 分别指向本次 Plus 检出下的 `libero/libero/{bddl_files,init_files,assets}`。[Plus 安装指南](https://github.com/sylvestf/LIBERO-plus/blob/4976dc30028e805ff8094b55501d532c48fec182/README.md) · [官方仿真资源](https://huggingface.co/datasets/Sylvest/LIBERO-plus/tree/main)

首次使用时，可以为这份 Plus 检出单独生成路径配置。以下命令使用本实验的目录布局；资产位置不同时，先调整 `assets` 一行。

```bash
export LIBERO_CONFIG_PATH="$PLUS_REPO/.baby-config"
mkdir -p "$LIBERO_CONFIG_PATH"
cat > "$LIBERO_CONFIG_PATH/config.yaml" <<EOF
benchmark_root: "$PLUS_REPO/libero/libero"
bddl_files: "$PLUS_REPO/libero/libero/bddl_files"
init_states: "$PLUS_REPO/libero/libero/init_files"
datasets: "$PLUS_REPO/datasets"
assets: "$PLUS_REPO/libero/libero/assets"
EOF
test -d "$PLUS_REPO/libero/libero/assets/articulated_objects"
```

安装客户端并执行一次 Plus-Long 的第 0 个变体。两个终端应使用相同端口。仿真中的重规划记录写在 `rollout.json`，终端同时输出本次成败与控制步数。

```bash
python -m pip install -e "$ATOMIC_REPO/packages/openpi-client"
export MUJOCO_GL=egl PYOPENGL_PLATFORM=egl
cd "$BABY_ROOT"
python scripts/eval_variant.py libero_10 0 --port 8000 --output rollout.json
python - <<'PY'
import json
with open("rollout.json") as f:
    run = json.load(f)
print(run["name"], run["success"], run["steps"])
print("first replan:", run["calls"][0]["step"], run["calls"][0]["alpha"])
PY
```

| 套件参数 | 变体索引（含两端） | 每场最多控制步数 |
| --- | ---: | ---: |
| `libero_spatial` | 0–2401 | 600 |
| `libero_object` | 0–2517 | 600 |
| `libero_goal` | 0–2590 | 600 |
| `libero_10`（Long） | 0–2518 | 700 |

单场景入口运行 B-5k 一次。统计救回和丢掉需要同场景的原生五技能对照记录。完整配对程序还会校验变体、初态及两策略共用的动作噪声键。[套件参数](../evaluation/suites.json) · [配对口径](method-and-results.md#results)

<a id="interface"></a>
## 4. 接入自己的客户端

每次重规划发送一个样本。用已有客户端时，下列字段由它自动生成。[观测预处理](../evaluation/simulate.py) · [服务接口](../experiments/atomic_plus_residual_b_20261207/validation_5k/b_eval.py)

| 方向 | 字段 | 形状或取值 |
| --- | --- | --- |
| 输入 | `observation/image`、`observation/wrist_image` | 各为 `uint8[224,224,3]`。仿真相机两轴翻转后，等比缩放并填充到 224。 |
| 输入 | `prompt`、`observation/state` | 任务指令字符串；8 维状态依次为末端位置 3 维、朝向轴角 3 维、夹爪关节位置 2 维。 |
| 输入 | `_arm`、`_variant`、`_replan` | 策略标记 `b5000`、套件内变体索引、从 0 开始的重规划编号。 |
| 输入 | `_history` | 23 维，依次拼接当前状态 8 维、上次重规划的状态 8 维、上个实际执行的动作 7 维。首步将初态填两次，动作填零。 |
| 输出 | `actions`、`alpha` | `[10,7]` 连续动作块和本次重规划共用的 `[5]` 专家系数。基准设置每次最多执行前五步，遇到成功即终止。 |
| 输出 | `keys`、`tag` | 本次动作采样使用的随机键和 5k 检查点的 SHA-256。 |

`rollout.json` 中的 `success` 是环境给出的整场成败，`steps` 是已执行的控制步数。`calls[i]` 保留第 i 次重规划开始时的控制步号、α 和噪声键；摩卡壶任务的 `moka_flags` 额外记录开炉灶和放壶两个谓词，可以按控制步与 α 对齐。

## 常见问题

| 现象 | 检查方法 |
| --- | --- |
| 找不到权重，或 SHA-256 不匹配 | 在 Baby 根目录运行 `python scripts/fetch_weights.py --verify-only` 查看具体文件。重新运行下载脚本可取回固定版本的缺失文件。 |
| 找不到 `manager_prefix`，或不接受 `manager_alpha` | 核对 `ATOMIC_REPO` 指向打过补丁的固定提交，并用仓库内的 `serve_b5.sh` 启动。 |
| 客户端报告套件大小不符 | 在仿真环境运行 `python -c 'from libero.libero import benchmark; print(benchmark.__file__)'`，核对实际导入的 Plus 检出和初态配置。 |
| 服务有响应，模拟器在加载 XML 或渲染时报错 | 核对 `config.yaml` 的 `assets` 路径、解压后的目录层级，以及仿真环境是否能创建 EGL 上下文。 |
