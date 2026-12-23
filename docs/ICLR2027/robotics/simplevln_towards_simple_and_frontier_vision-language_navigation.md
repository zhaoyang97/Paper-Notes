---
title: >-
  [论文解读] SimpleVLN: Towards Simple and Frontier Vision-Language Navigation
description: >-
  [ICLR 2027][机器人][视觉语言导航] 本文提出不修改模型结构的原生 MLLM 视觉语言导航框架 SimpleVLN，通过单轮固定预算全局-局部记忆、动作块预测以及渐进式 IL–DAgger–RL 训练管线，仅用单视角 RGB 输入就在 R2R-CE 和 RxR-CE 上分别取得 76.7% 和 80.1% 的成功率，大幅超越现有专用导航架构。
tags:
  - "ICLR 2027"
  - "机器人"
  - "视觉语言导航"
  - "原生多模态大模型"
  - "动作块预测"
  - "全局-局部记忆"
  - "强化学习"
---

[![在线阅读](https://img.shields.io/badge/%E5%9C%A8%E7%BA%BF%E9%98%85%E8%AF%BB-papernotes.org-1f6feb?style=flat-square&logo=readthedocs&logoColor=white)](https://papernotes.org/ICLR2027/robotics/simplevln_towards_simple_and_frontier_vision-language_navigation/)  
📖 在 [papernotes.org](https://papernotes.org/ICLR2027/robotics/simplevln_towards_simple_and_frontier_vision-language_navigation/) 阅读本文：支持目录导航、公式/图表渲染与全站搜索。

# SimpleVLN: Towards Simple and Frontier Vision-Language Navigation

**会议**: ICLR 2027  
**arXiv**: [2610.23203](https://arxiv.org/abs/2610.23203)  
**OpenReview**: [https://openreview.net/forum?id=ROX7Rm99uU](https://openreview.net/forum?id=ROX7Rm99uU)  
**领域**: 机器人/具身智能  
**关键词**: 视觉语言导航, 原生多模态大模型, 动作块预测, 全局-局部记忆, 强化学习  
**网页版**: [https://papernotes.org/ICLR2027/robotics/simplevln_towards_simple_and_frontier_vision-language_navigation/](https://papernotes.org/ICLR2027/robotics/simplevln_towards_simple_and_frontier_vision-language_navigation/)  

## 一句话总结
本文提出不修改模型结构的原生 MLLM 视觉语言导航框架 SimpleVLN，通过单轮固定预算全局-局部记忆、动作块预测以及渐进式 IL–DAgger–RL 训练管线，仅用单视角 RGB 输入就在 R2R-CE 和 RxR-CE 上分别取得 76.7% 和 80.1% 的成功率，大幅超越现有专用导航架构。

## 研究背景与动机
视觉语言导航（VLN）要求具身智能体在未见过的连续环境中依据自然语言指令完成长时程视觉定位、空间推理与动作决策。近年的主流工作虽然广泛引入了多模态大语言模型（MLLM），但几乎都会在其外围叠加任务专用架构——例如流式上下文建模（StreamVLN）、显式 3D 几何编码器与双隐式记忆（JanusVLN）、快慢双系统分层决策（DualVLN、SEDualVLN）或显式思维链推理模块（NavCoT、Aux-Think）。这些复合系统的性能同时混杂了底座模型能力与外部专用模块的效果，导致一个更根本的问题长期被忽略：在引入复杂的专用架构之前，原生 MLLM 本身在 VLN 上的能力上限究竟有没有被真正释放？

直接把现成 MLLM 用于连续环境长时程导航面临三重障碍。在交互形式上，如果按多轮对话方式不断把历史观测与动作追加进上下文，序列长度会随步数线性膨胀，迅速超出 MLLM 有效利用视觉历史的能力范围；而在数据与优化上，单纯基于静态专家轨迹做监督微调（IL）必然遭遇策略执行时的分布偏移，同时标准训练集（R2R、RxR、ScaleVLN）已被监督阶段消耗殆尽，若直接在同样轨迹上做强化学习既无法扩展任务分布，也很难带来真正的新交互反馈。

本文选择彻底保留 MLLM 原生架构（以便无缝复用成熟推理引擎并随底座升级持续受益），将研究重心完全放在「如何把导航问题表述给原生 MLLM、喂什么数据、怎么分阶段优化」三个维度。**核心 idea：在不做任何架构改动的前提下，用单轮重构的固定预算全局-局部视觉记忆与动作块输出重塑决策接口，并配以多源专家示范、偏差驱动 DAgger 与训练场景重合成的渐进式 IL–DAgger–RL 管线，从动作模仿平滑过渡到以任务完成为目标的结果驱动优化。**

## 方法详解

### 整体框架
SimpleVLN 直接以现成 MLLM（如 Qwen3-VL、Qwen3.5）作为策略网络，完全不添加 3D 编码器、拓扑图模块或双系统控制器。在连续环境 VLN-CE 中，智能体在每个底层环境步观察单视角第一人称 RGB 图像，并从四类原子动作 `{Forward(0.25m), TurnLeft(15°), TurnRight(15°), Stop}` 中执行动作，直至触发 `Stop` 或达到步数上限（距目标 3m 内停止即算成功）。SimpleVLN 将交互粒度从底层环境步提升至「模型决策步」：每次决策时从全量历史帧中按固定预算采样视觉记忆，与指令拼成独立单轮输入，让原生 MLLM 一次性预测一个动作块并连续执行；训练侧则按 IL → DAgger → RL 三阶段依次推进。

```mermaid
%%{init: {'flowchart': {'rankSpacing': 24, 'nodeSpacing': 28, 'padding': 6, 'wrappingWidth': 400}}}%%
flowchart TD
    A["自然语言指令 + 历史 RGB 观测流"] --> B["单轮决策输入与固定预算全局-局部记忆<br/>均匀采样至多 M 帧全局 + 最近 N 帧局部"]
    B --> C["原生 MLLM 策略网络<br/>无专用导航架构改动"]
    C --> D["动作块预测<br/>单次决策输出多步原子动作序列"]
    D -->|依次在环境中执行并记录新帧| A
    E["多源专家示范 + 偏差驱动 DAgger + 场景重合成 RL 任务"] --> F["渐进式 IL-DAgger-RL 优化<br/>SFT 动作模仿 -> DAgger 纠偏 -> DAPO 二值结果奖励"]
    F -->|更新策略权重| C
```

### 关键设计

**1. 单轮决策输入与固定预算全局-局部记忆：解决长时程导航中上下文无界膨胀与历史遗忘的矛盾**

如果沿用对话范式把每一步观测和动作不断拼接到历史对话中，长轨迹会迅速制造极长的图文上下文，消融实验显示这会让原生 MLLM 的导航成功率从 53.6% 骤降至 35.7%。SimpleVLN 改为在每一次模型决策时都重新构造一个独立的单轮输入，只包含自然语言指令和经过筛选的视觉历史帧，彻底丢弃过去的对话轮次与历史动作文本。

为了在严格控制 token 开销的同时兼顾早期路线轮廓与当前局部连贯性，历史视觉帧被拆分为两个互补时间尺度：局部历史保留最近的至多 $N$ 帧底层观测，全局历史则从更早的全部底层观测中按时间顺序均匀采样至多 $M$ 帧（不足 $M$ 帧时全部保留），两者按时间先后拼接后作为当前视觉上下文：

$$H_t = G_t \mathbin{\|} L_t, \quad |L_t| \le N, \quad |G_t| \le M$$

这样无论整条导航轨迹持续多少步，单次决策的视觉输入严格不超过 $N+M$ 帧。实证表明视觉预算并非越大越好：当全局帧数 $M=8$、局部帧数 $N=1$（即至多 8 帧均匀采样的早期帧加当前最新观测）时性能达到峰值，继续增加全局或局部帧反而会引入冗余观测、稀释关键导航线索。

**2. 动作块预测：在降低推理频次的同时显著提升动作序列一致性**

底层原子动作粒度极细（前进 0.25m 或转向 15°），每走一小步就调用一次 MLLM 不仅延迟高，而且容易在局部视野变化很小时产生抖动。借鉴 NaVIDA 的做法，SimpleVLN 在输出侧让原生 MLLM 单次决策直接预测一个有序的原子动作序列（动作块）。环境按顺序执行动作块中的每一个原子动作，并在每一步记录对应的 RGB 观测供后续全局-局部记忆采样；只有当整个动作块执行完毕（且未触发 `Stop` 或步数上限）时才再次查询 MLLM。实验证明，动作块不只是提速手段，它还能把单步预测的 45.6% 成功率直接拉升到 53.6%（+8.0%），说明在局部语义单元层面一次规划多步动作更契合 MLLM 的序列生成特性。

**3. 三阶段数据构建：覆盖静态示范、策略分布纠偏与无泄漏 RL 任务合成**

为了在不改架构的前提下把原生 MLLM 的潜力榨干，数据构建被拆成与训练阶段一一对应的三层。第一层合并 R2R、RxR 与 ScaleVLN 的专家轨迹，统一转换成决策级单轮样本，拓宽专家行为与场景覆盖；第二层针对模仿学习的分布偏移，采用基于偏差的 DAgger 策略——拿当前策略在环境中滚出的轨迹与真值轨迹比较，偏差过大时切回专家轨迹纠偏，否则保留策略自身轨迹，再把筛选出的轨迹转为决策级监督样本并入训练集。

第三层专门解决强化学习阶段「无新任务可用」的痛点：由于 R2R、RxR、ScaleVLN 的原有标注轨迹都已经在监督阶段用过，直接复跑无法扩展任务分布。SimpleVLN 在这些数据集的训练场景（严格排除 val-unseen 验证场景）的导航图上跨房间重新采样起终点对（终点关联带语义标签的物体），提取参考路径航点中的转弯、房间、显著物体与第一人称视野，调用 MLLM 生成全新的自然语言导航指令。这些合成任务只用于环境交互和成败判定，参考路径不作为动作模仿标签，从而为 RL 提供大规模、分布全新的探索空间。

**4. 渐进式 IL–DAgger–RL 优化与二值结果奖励：从动作对齐转向任务完成度优化**

SimpleVLN 的后训练沿「专家动作模仿 → 策略相关纠偏 → 轨迹级结果优化」三阶段递进。前两个阶段共享标准的动作块负对数似然损失，分别在纯专家示范与「示范 + DAgger」混合集上做监督微调（SFT），先教会模型输出合法且符合指令的动作块，再让它适应自己执行时遇到的非专家状态。

第三阶段在合成任务上引入在线强化学习，直接最大化整条交互轨迹的期望任务回报。奖励设计极其克制：只要智能体按停止与 3m 距离标准完成任务就给二值奖励 $R(\tau)=\mathbb{I}(\text{success}) \in \{0,1\}$，失败为 0，不强制要求与参考路径吻合，允许模型发现任何可行的成功路线。消融实验表明，这种简单的二值成功奖励在 R2R-CE 和 RxR-CE 上均优于连续的 SPL 奖励，配合 DAPO 优化不仅大幅推高成功率，还让每条轨迹的平均模型决策次数随训练逐步下降，同时提升了精度与决策效率。

### 损失函数 / 训练策略
监督阶段（IL 与 DAgger）均最小化完整目标动作块的负对数似然：

$$\mathcal{L}_{\mathrm{SFT}} = -\mathbb{E}_{(\mathcal{I}, s_t, a_t^{\star}) \sim \mathcal{D}} \left[ \log \pi_{\theta}\big(a_t^{\star} \mid \mathcal{I}, s_t\big) \right]$$

实际执行分为两段 SFT：第一段在 R2R + RxR 专家示范上微调；第二段从第一段检查点初始化，在 R2R + RxR + ScaleVLN + DAgger 联合数据上微调。两个监督阶段均**冻结视觉编码器**。

RL 阶段直接优化期望二值任务回报 $\mathcal{J}_{\mathrm{RL}}(\theta) = \mathbb{E}_{\tau \sim p_{\theta}}[\mathbb{I}(\text{success})]$。主实验采用 DAPO 算法训练 40 步，关键超参为：batch size 256、每个 prompt 采样 16 条 rollout、学习率 $1\times 10^{-6}$、KL 惩罚系数 0、裁剪比例 0.30/0.20。

## 实验关键数据

### 主实验
在 Habitat 仿真器与 Matterport3D 场景下的 R2R-CE 和 RxR-CE val-unseen 验证集上，SimpleVLN 仅用单视角 RGB（S.RGB）输入就全面超越了使用全景图、深度图或专用架构的 SOTA 方法（`†` 表示 RL 前的 IL+DAgger 模型，`*` 表示 RL 后完整模型）：

| 方法 | 参数量 | 观测输入 | R2R-CE NE↓ | R2R-CE OS↑ | R2R-CE SR↑ | R2R-CE SPL↑ | RxR-CE NE↓ | RxR-CE SR↑ | RxR-CE SPL↑ | RxR-CE nDTW↑ |
|------|--------|----------|------------|------------|------------|-------------|------------|------------|-------------|--------------|
| StreamVLN | 7B | S.RGB | 4.98 | 64.2 | 56.9 | 51.9 | 6.22 | 52.9 | 46.0 | 61.9 |
| JanusVLN | 7B | S.RGB | 4.78 | 65.2 | 60.5 | 56.8 | 6.06 | 56.2 | 47.5 | 62.1 |
| DualVLN | 7B | S.RGB | 4.05 | 70.7 | 64.3 | 58.5 | 4.58 | 61.4 | 51.8 | 70.0 |
| SEDualVLN | 7B | S.RGB | 3.75 | 73.7 | 67.3 | 62.5 | 4.12 | 63.9 | 52.4 | 72.8 |
| OmniNav | 3B | Pano. | 3.74 | 74.6 | 69.5 | 66.1 | 3.77 | 73.6 | 62.0 | — |
| Qwen-RobotNav | 8B | Pano. | 3.53 | 78.5 | 72.1 | 66.6 | 3.58 | 76.5 | 65.7 | 72.5 |
| Efficient-VLN | 8B | S.RGB | 3.29 | 78.2 | 73.2 | 65.0 | 3.18 | 75.6 | 60.0 | — |
| SimpleVLN† (Qwen3-VL) | 4B | S.RGB | 4.26 | 74.3 | 65.4 | 58.8 | 4.79 | 63.4 | 54.1 | 66.5 |
| SimpleVLN\* (Qwen3-VL) | 4B | S.RGB | 3.39 | 79.4 | 73.8 | 66.7 | 3.29 | 75.1 | 65.3 | 71.5 |
| SimpleVLN\* (Qwen3-VL) | 8B | S.RGB | 2.93 | 79.2 | 74.4 | 69.5 | 3.11 | 76.4 | 66.4 | 77.4 |
| SimpleVLN\* (Qwen3.5) | 4B | S.RGB | 2.79 | 80.1 | 76.3 | 72.3 | 2.61 | 79.2 | 69.7 | **80.3** |
| SimpleVLN\* (Qwen3.5) | 9B | S.RGB | **2.63** | **84.1** | **76.7** | **72.6** | **2.51** | **80.1** | **69.9** | 79.8 |

在推理效率方面（单张 A100 GPU 上单次动作块决策的纯模型前向延迟），SimpleVLN (Qwen3-VL-4B) 仅需 **293 ms**，与 StreamVLN（300 ms）持平，显著快于 DualVLN（683 ms）、JanusVLN（906 ms）和 FutureNav（1141 ms），同时成功率高出近 8–17 个百分点。作者还在搭载 NVIDIA Jetson Thor GPU 与 Intel RealSense D450（仅用 RGB）的 Daystar 四足机器人上验证了真机多步指令跟随能力。

### 消融实验
以下消融均以 Qwen3-VL 4B 为底座。表 A 为导航接口消融（仅在 R2R 上微调并在 R2R-CE val-unseen 评测）；表 B 为数据与优化管线消融（R2R-CE 与 RxR-CE val-unseen，表中 RL 消融均采用 batch size 32）：

| 接口消融维度 | 配置 | R2R-CE NE↓ | R2R-CE OS↑ | R2R-CE SR↑ | 说明 |
|--------------|------|------------|------------|------------|------|
| 动作形式 | Primitive action | 5.2 | 54.5 | 45.6 | 每次决策输出单步原子动作 |
| 动作形式 | Action chunk（默认） | 5.5 | 61.2 | **53.6** | 动作块带来 +8.0 SR 提升 |
| 对话形式 | Multi-turn | 5.9 | 55.2 | 35.7 | 不断追加图文历史导致上下文过长 |
| 对话形式 | Single-turn（默认） | 5.5 | 61.2 | **53.6** | 单轮重构输入带来 +17.9 SR 提升 |
| 观测采样 | Chunk boundaries | 6.1 | 55.2 | 46.3 | 仅采动作块边界帧 |
| 观测采样 | Primitive (all) | 5.8 | 57.5 | 51.9 | 保留全部底层帧仍有冗余 |
| 观测采样 | Primitive (8)（默认） | 5.5 | 61.2 | **53.6** | 均匀采样 8 帧全局历史最优 |

| 数据与优化阶段配置 | R2R-CE SR↑ | R2R-CE SPL↑ | RxR-CE SR↑ | RxR-CE SPL↑ | 说明 |
|--------------------|------------|-------------|------------|-------------|------|
| R2R | 53.6 | 48.1 | 50.3 | 42.0 | 单一数据集专家示范 |
| R2R + RxR | 56.7 | 51.3 | 54.5 | 46.7 | 多源示范提升域内与跨集表现 |
| R2R + RxR + ScaleVLN | 57.9 | 50.9 | 55.3 | 48.1 | 大规模合成示范提升未见场景泛化 |
| + DAgger（Pre-RL 基线） | 65.4 | 58.8 | 63.4 | 54.1 | DAgger 带来最大监督增益（+7.5 / +8.1） |
| + GRPO + $\mathrm{SPL}(\tau)$ | 68.9 | 63.1 | 67.7 | 58.3 | SPL 连续奖励弱于二值奖励 |
| + GRPO + $\mathbb{I}(\text{success})$ | 70.1 | 65.6 | 71.0 | 62.1 | 三源合成场景混合 + 二值成功奖励 |
| + DAPO + $\mathbb{I}(\text{success})$ | 71.5 | 65.3 | 73.7 | 64.0 | batch size 32 下 DAPO 优于 GRPO |
| 主实验 DAPO (BS=256, 16 rollouts) | **73.8** | **66.7** | **75.1** | **65.3** | 放大 batch 与 rollout 进一步提分 |

### 关键发现
- **单轮重构与动作块是原生 MLLM 适配的基石**：在导航接口消融中，把多轮对话改成单轮固定预算输入带来了高达 +17.9 SR 的跃升，动作块又贡献了 +8.0 SR，说明当前 MLLM 处理长图文多轮对话的退化才是原生方案表现不佳的首要原因。
- **历史记忆存在明显的“过犹不及”效应**：固定 $N=1$ 调节全局预算 $M$ 时，SR 在 $M=8$ 见顶后随帧数增加而下降；固定 $M=8$ 增加局部窗口 $N$ 时，仅保留 1 帧最新观测效果最好，说明相邻帧高度冗余且多余全局帧会稀释注意力。
- **DAgger 与 RL 是监督数据之外的两大决定性推力**：在多源示范基础上加入 DAgger 一次拉升 R2R-CE +7.5 SR、RxR-CE +8.1 SR；随后在三源重合成场景上做 RL（DAPO）又在 Qwen3-VL 4B 上再推高 +8.4 / +11.7 SR，在 Qwen3.5 9B 上最终达到 76.7 / 80.1 SR。
- **原生架构能直接吃到底座模型迭代的红利**：随着底座从 Qwen2.5-VL → Qwen3-VL → Qwen3.5 演进，SimpleVLN 无需任何结构重写就能获得持续且显著的性能跃升（如 Qwen3.5 4B 甚至已经达到 76.3 / 79.2 SR，超越 Qwen3-VL 8B）。
- **二值结果奖励同时提升成功率与决策效率**：与直觉相反，只看成败的稀疏二值奖励不仅在 SR 上全面压过 SPL 奖励，在 R2R-CE/RxR-CE 的 SPL 指标上也更高（65.6/62.1 vs 63.1/58.3），且训练过程中每条轨迹所需的平均动作块决策次数稳步减少。

## 亮点与洞察
- **对“专用架构迷信”的一次有力证伪**：本文没有堆砌 3D 编码器、拓扑图或快慢双系统，而是系统性地证明了“合适的接口表述 + 策略相关数据 + 结果驱动 RL”就能让原生 MLLM 在单目 RGB 下以 4B 参数量打败多数 7B/8B 专用架构，且天然兼容 vLLM/SGLang 等通用推理框架。
- **任务重合成巧妙破解了 VLN 强化学习的数据瓶颈**：利用已有训练场景的导航图重新采样跨房间起终点、借助 MLLM 生成新指令，既避免了与验证集的场景泄漏，又让 RL 摆脱了监督阶段已背熟的旧轨迹，这个思路可直接迁移到其他具身交互任务（如物体导航、桌面操作）的在线 RL 后训练中。
- **极简的全局-局部固定预算记忆设计**：不靠复杂 KV 压缩或外部记忆库，仅用“至多 8 帧均匀采样的全局帧 + 1 帧当前帧”的纯数据层策略就解决了长时程视觉上下文膨胀问题，极易复现和迁移到长视频 Agent 或 GUI Agent 中。

## 局限与展望
- **缺少对更长时程与开放世界任务边界的定量剖析**：论文主要在 R2R-CE 和 RxR-CE 两个室内标准集上定量评测，真机实验仅以定性轨迹展示（Figure 6），缺乏真机成功率、碰撞率以及室外/动态障碍物环境下的定量统计。
- **固定均匀采样在复杂回溯场景下可能丢失关键路标**：全局历史采用无差别均匀采样（上限 8 帧），在需要长距离折返或依赖某个瞬时出现的小物体路标的指令中，可能把关键历史帧漏采；未来可在不改底座的前提下探索基于轻量语义显著性的关键帧选择。
- **细节透明度与可复现信息略显克制**：正文未详细给出动作块长度 $K_t$ 的具体分布/上限、DAgger 偏差阈值的设定、合成 RL 任务的总规模以及视觉编码器解冻与否的对比消融，后续复现需依赖开源代码进一步确认。

## 相关工作与启发
- **vs StreamVLN / JanusVLN**：前者依赖流式上下文缓存与专用慢快记忆机制，后者引入 3D 几何编码器与语义-空间双隐式记忆；SimpleVLN 完全取消这些架构定制，单次推理延迟（293 ms）远低于 JanusVLN（906 ms），且 R2R-CE 成功率高出 16 个百分点以上。
- **vs DualVLN / SEDualVLN**：双系统方法将高层语言规划与底层动作策略解耦成两个模块，工程与联合训练复杂度高；SimpleVLN 证明单个原生 MLLM 配合动作块预测即可直接胜任端到端连续导航，但代价是若未来需要更高频的底层避障控制，仍可能需要与轻量运动控制器衔接。
- **vs Qwen-RobotNav / Efficient-VLN**：Qwen-RobotNav 在使用全景输入时达到 72.1/76.5 SR，Efficient-VLN 在单目 RGB 下达到 73.2/75.6 SR；SimpleVLN 同样基于单目 RGB，通过合成场景 + DAPO 二值奖励把 4B/9B 原生模型推到 76.3–76.7 / 79.2–80.1 SR，进一步验证了数据与 RL 阶段对导航上限的决定性影响。

## 评分
- 新颖性: ⭐⭐⭐⭐☆ 核心思想并非发明新模块，而是以极简、克制的系统工程与问题重构释放原生 MLLM 的 VLN 上限，视角清晰且反直觉。
- 实验充分度: ⭐⭐⭐⭐☆ 覆盖多系列多尺寸底座、接口/数据/RL 全链路消融、推理延迟对比及四足真机演示，若能补充真机定量指标与合成数据细节会更完整。
- 写作质量: ⭐⭐⭐⭐⭐ 逻辑主线极其清晰，从表述、数据到优化三部分层层递进，图表紧凑直观，读来毫无冗余。
- 价值: ⭐⭐⭐⭐⭐ 为具身导航提供了高性价比、易部署且能随基础模型自动进化的强基线范式，对 VLN 与具身 Agent 社区启发很大。

<!-- RELATED:START -->

<div class="related-papers" markdown="1">

## 相关论文

- [\[ICLR 2027\] MOON: Learning When to Forget and How to Move On in Vision-and-Language Navigation](moon_learning_when_to_forget_and_how_to_move_on_in_vision-and-language_navigatio.md)
- [\[ECCV 2024\] LLM as Copilot for Coarse-Grained Vision-and-Language Navigation](../../ECCV2024/robotics/llm_as_copilot_for_coarse-grained_vision-and-language_navigation.md)
- [\[CVPR 2026\] AwareVLN: Reasoning with Self-awareness for Vision-Language Navigation](../../CVPR2026/robotics/awarevln_reasoning_with_self-awareness_for_vision-language_navigation.md)
- [\[ICLR 2026\] Uncertainty-Aware Gaussian Map for Vision-Language Navigation](../../ICLR2026/robotics/uncertainty-aware_gaussian_map_for_vision-language_navigation.md)
- [\[ICLR 2027\] Capek 0.5: An Execution-Centric Vision-Language Model for Embodied Intelligence](capek_05_an_execution-centric_vision-language_model_for_embodied_intelligence.md)

</div>

<!-- RELATED:END -->
