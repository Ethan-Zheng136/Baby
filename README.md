# Baby · Atomic B-5k 与动作修复实验

Baby B-5k 是用于机器人操作的视觉–语言–动作策略。它沿用 AtomicVLA-LIBERO 的骨干和已有的五技能 LoRA，在每次重规划时，根据双相机画面、任务指令和最近的机器人状态，为五个技能分配权重。这里发布的是训练到第 5,000 步的检查点，以及装载它、在 LIBERO-Plus 中执行它和核对实验结果所用的代码。

**[Hugging Face 模型仓库](https://huggingface.co/Ethan-Zheng136/Baby)** · **[安装与使用指南](docs/usage.md)** · **[模型、训练与评测说明](docs/method-and-results.md)**

## 从哪里开始

| 我想做什么 | 入口 |
| --- | --- |
| 第一次运行模型 | 按顺序准备 Atomic 环境、下载权重并启动策略服务。[安装与推理](docs/usage.md#policy) |
| 在仿真中跑一个场景 | 用第二个终端运行 LIBERO-Plus 客户端，保存成败、动作步数和每次调用的 α。[单场景评测](docs/usage.md#rollout) |
| 接自己的评测客户端 | 查看图像方向、本体状态、历史向量、动作块和重规划约定。[输入输出接口](docs/usage.md#interface) |
| 理解结果或复核训练 | 查看冻结参数、训练信号、对照策略、配对公式和复训所需数据。[实验说明](docs/method-and-results.md) |
| 核对完整 LIBERO-Plus | [10,030 个变体的四模型对比和整回合分流复算](results/plus/README.md) |
| 分析练习成本和负迁移 | [36 条更新记录与回溯验收](results/practice/README.md) |
| 在 B-5k 上试用 GradRGB | [使用说明与配对分析](repairs/grad_rgb/README.md) · [三个种子的附加权重](https://huggingface.co/Ethan-Zheng136/Baby/tree/106ae1ab351a7e552eb2c0e4596c911fd2c32155/repairs/grad_rgb_v1) |

## 权重组成

| 装载顺序 | 内容 | 大小 |
| --- | --- | ---: |
| 1 | 发布版 AtomicVLA-LIBERO 参数和 LIBERO 归一化统计 | 15.48 GiB |
| 2 | 已训练的五技能库，含 rank-32 LoRA 和原生路由参数 | 168.8 MiB |
| 3 | B-5k 训练快照，推理读取 Manager 和五组 rank-10 残差的指数移动平均权重（EMA） | 240.1 MiB |

一次下载即可取得三层文件。下载脚本按本次发布固定的 Hugging Face 版本取件，并逐文件核对大小与哈希。[下载脚本](scripts/fetch_weights.py) · [版本](HF_REVISION) · [文件清单](weights.json)

## 已发布结果

在 [LIBERO-Plus 全部 10,030 个变体](results/plus/README.md)上，原五技能成功率为 84.47%，B-5k 为 84.70%。Long 从 77.45% 升至 80.87%，Goal 从 78.93% 降至 76.30%。四分类 MLP 在回合开始前预测是否调用 B-5k，按两条已执行轨迹重算得到 85.32%。[早期 Long 检查点比较](docs/method-and-results.md#results)保留了选型过程。

**GradRGB** 在另一批 312 组相机扰动开发配对中将成功数从 111 提高到 154，救回 60 场，丢失 17 场。[分组对照和调用边界](repairs/grad_rgb/README.md)列出了跨任务结果、失败案例与复算方法。该修复是可选实验模块，默认 B-5k 保持不变。

## 来源与许可

上游权重来自 `likui/AtomicVLA-libero`。其模型卡声明 Apache-2.0；Gemma 组件适用随附的 Gemma 条款。原作者的模型卡已原样归档，补丁所修改的上游文件可按哈希核查。[上游模型](https://huggingface.co/likui/AtomicVLA-libero/tree/633dd6ac2b04ff59938b93ebdd10d1ae84d52bef) · [原始模型卡](third_party/AtomicVLA-LIBERO-model-card.md) · [Apache-2.0](third_party/Apache-2.0.txt) · [Gemma 条款](third_party/LICENSE_GEMMA.txt) · [署名与修改说明](third_party/Notice)
