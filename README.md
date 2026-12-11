# Baby · Atomic B-5k

这份发布保存了在 LIBERO-Plus 上实际评测的 B 模型第 5,000 步检查点，以及对应的训练和推理代码。五个技能是 pick、place、open、close、turn。三层推理权重均来自同一个[模型仓库](https://huggingface.co/Ethan-Zheng136/Baby)。

| 装载顺序 | 文件 | 推理时的作用 |
| --- | --- | --- |
| 1 | `pi_reproduction_20261127/checkpoint/{params,assets}` | 发布版 AtomicVLA-LIBERO 的骨干与 LIBERO 归一化统计，15.48 GiB。 |
| 2 | `atomic_skill_lora_20261203/checkpoints/step_20000/policy_ema.npz` | 五技能模型的 rank-32 LoRA 与原生路由参数，168.8 MiB。这个模型按自己的路由执行，是配对实验的对照组。 |
| 3 | `atomic_plus_residual_b_20261207/checkpoints/step-005000.npy` | B 的训练快照，240.1 MiB。推理装载 EMA 中的 Manager 与五个 rank-10 残差。 |

上游基座来自 [AtomicVLA-LIBERO](https://huggingface.co/likui/AtomicVLA-libero/tree/633dd6ac2b04ff59938b93ebdd10d1ae84d52bef)。第 2 层以共享 FFN 为参照，用五个技能 LoRA 替换原版的专用 FFN 参数。B 训练时冻结骨干和这套技能参数，使用 Plus 示范动作的 flow matching 损失更新 Manager 与残差。训练目录定义了 1,890,973 个十动作窗口、全局 batch 64 和随机种子 42。数据读取器逐任务检查示范划分与官方测试初态排除记录。

### 在 Linux 上加载

使用 [AtomicVLA 的安装说明](https://github.com/zhanglk9/AtomicVLA/tree/33d2f98574a52838b9db34b334bd5cc6cbe57f50) 建好 JAX 策略环境。两个命令行示例均从本仓库根目录执行。`ATOMIC_REPO` 指向上游检出目录，策略环境需能获取上游使用的 tokenizer。

```bash
git clone https://github.com/zhanglk9/AtomicVLA "$HOME/AtomicVLA-B5"
export ATOMIC_REPO="$HOME/AtomicVLA-B5"
git -C "$ATOMIC_REPO" checkout 33d2f98574a52838b9db34b334bd5cc6cbe57f50
git -C "$ATOMIC_REPO" apply --check "$PWD/patches/atomic-b5.patch"
git -C "$ATOMIC_REPO" apply "$PWD/patches/atomic-b5.patch"
python scripts/fetch_weights.py
CUDA_VISIBLE_DEVICES=0 bash scripts/serve_b5.sh 8000
```

`fetch_weights.py` 使用 huggingface_hub，按固定版本下载并校验文件。模型服务在本机监听，输入与原版保持相同的双相机图像、8 维本体状态和指令，另接收当前重规划编号、场景编号与 23 维历史。历史由当前状态、上次重规划的状态、上个已执行动作组成。每次输出十步、每步七维的动作和五个专家系数。评测每执行五步就重新规划。五个系数可同时非零，剩余权重分配给共享 FFN。五个系数全零时仅走共享 FFN，原生五技能路由是独立的对照策略。

在已配置好对应资源、EGL 和 openpi-client 的 LIBERO-Plus 仿真环境中可运行一个变体，保存每次重规划的 α、噪声键及最终成败。所用 LIBERO-Plus 版本为 `4976dc30028e805ff8094b55501d532c48fec182`。

```bash
python scripts/eval_variant.py libero_10 0 --port 8000 --output rollout.json
```

### 已完成的 Plus-Long 配对评测

“救回”表示同起点五技能对照失败、B 成功。“丢掉”表示相反的变化。不同检查点各自使用其对应的配对对照。500 对结果与包含它们的 1,000 对结果有重叠。

| 检查点 | 场景对数 | 原生五技能成功 | B 成功 | 救回 | 丢掉 | 净变化 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 2.5k | 500 | 409 | 417 | 34 | 26 | +1.6 个百分点 |
| 5k | 500 | 407 | 415 | 30 | 22 | +1.6 个百分点 |
| 10k | 500 | 409 | 412 | 30 | 27 | +0.6 个百分点 |
| 20k | 500 | 407 | 400 | 36 | 43 | −1.4 个百分点 |
| 5k 扩展评测 | 1,000 | 787 | 817 | 84 | 54 | +3.0 个百分点 |

四套件目录共有 10,030 个变体，全量比较每个变体为两种策略各做一次 rollout。这份发布中的结果覆盖上表列出的 Plus-Long 子集。

### 代码索引

- [五查询 Manager 及权重投影](support/manager.py)、[动作执行器](support/atomic_executor.py)、[原子技能分支与残差装载](experiments/atomic_plus_residual_b_20261207/b_model.py)。
- [四卡训练](experiments/atomic_plus_residual_b_20261207/train_b.py)、[数据拆分与窗口](experiments/atomic_plus_residual_b_20261207/plus_windows.py)、[训练配置](experiments/atomic_plus_residual_b_20261207/protocol.json)。复训还需要按原协议准备 Plus 示范、逐任务覆盖统计及官方初态排除清单。训练启动脚本保留了原集群的资源检查。
- [实际使用的 EMA 推理入口](experiments/atomic_plus_residual_b_20261207/validation_5k/b_eval.py)、[闭环执行及记录](evaluation/plus_eval.py)、[四套件配对检查](experiments/atomic_plus_residual_b_20261207/validation_5k_full_plus_14/suite.py)。
- [权重大小与校验值](weights.json)、[上游修改前后的源码哈希](patches/provenance.json)。上游 Atomic 权重的署名和 Apache 2.0 许可保留在模型仓库中。
