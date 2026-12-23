---
title: >-
  [论文解读] More Than Meets the Eye? Uncovering the Reasoning-Planning Disconnect in Training Vision-Language Driving Models
description: >-
  [NeurIPS 2026][VLM Reasoning][自动驾驶] 揭示了当前视觉语言模型（VLM）自动驾驶智能体在训练中普遍存在的“推理-规划解耦”现象，证实轨迹规划严重依赖文本先验的快捷路径而非因果链条中的思维链（CoT）推理，并提出了免训练因果探针进行量化诊断。 端到端自动驾驶系统正加速向视觉语言模型（VLM）演进…
tags:
  - "NeurIPS 2026"
  - "VLM Reasoning"
  - "自动驾驶"
  - "视觉语言模型"
  - "规划与推理断层"
  - "快捷路径学习"
  - "因果探针"
---

[![在线阅读](https://img.shields.io/badge/%E5%9C%A8%E7%BA%BF%E9%98%85%E8%AF%BB-papernotes.org-1f6feb?style=flat-square&logo=readthedocs&logoColor=white)](https://papernotes.org/NeurIPS2026/vlm_reasoning/more_than_meets_the_eye_uncovering_the_reasoning-planning_disconnect_in_training/)  
📖 在 [papernotes.org](https://papernotes.org/NeurIPS2026/vlm_reasoning/more_than_meets_the_eye_uncovering_the_reasoning-planning_disconnect_in_training/) 阅读本文：支持目录导航、公式/图表渲染与全站搜索。

# More Than Meets the Eye? Uncovering the Reasoning-Planning Disconnect in Training Vision-Language Driving Models

**会议**: NeurIPS 2026  
**arXiv**: [2510.04532](https://arxiv.org/abs/2510.04532)  
**领域**: 多模态推理  
**关键词**: 自动驾驶, 视觉语言模型, 规划与推理断层, 快捷路径学习, 因果探针  
**网页版**: [https://papernotes.org/NeurIPS2026/vlm_reasoning/more_than_meets_the_eye_uncovering_the_reasoning-planning_disconnect_in_training/](https://papernotes.org/NeurIPS2026/vlm_reasoning/more_than_meets_the_eye_uncovering_the_reasoning-planning_disconnect_in_training/)  

## 一句话总结
揭示了当前视觉语言模型（VLM）自动驾驶智能体在训练中普遍存在的“推理-规划解耦”现象，证实轨迹规划严重依赖文本先验的快捷路径而非因果链条中的思维链（CoT）推理，并提出了免训练因果探针进行量化诊断。

## 研究背景与动机
端到端自动驾驶系统正加速向视觉语言模型（VLM）演进。相比传统基于 BEV 隐式特征变换的向量化规划模型，VLM 通过视觉问答（VQA）框架与显式思维链（CoT）推理，被寄予实现“先推理、后规划”的高可解释性与强可控性自动驾驶智能体的厚望。在现有范式设想中，模型先输出对自车状态、交通标线、周边动静态障碍物和因果逻辑的显式语言分析，随后据此生成最终行驶轨迹，人们通常天然假定规划决策是由前面的因果推理所驱动的。

然而，现有基准评测（如轨迹 L2 误差、碰撞率、驾驶舒适度得分）仅评估规划轨迹在几何上是否拟合专家轨迹，根本无法验证生成该轨迹的信息流路径。自动驾驶深度模型极易陷入快捷路径学习（shortcut learning）：智能体仅凭输入的自车历史状态和速度先验外推，就能在静态分布下“碰巧”蒙出一条看似平滑合理的行驶轨迹，而彻底绕过对复杂视觉环境与前置推理逻辑的依赖。这种解耦带来极高的安全隐患——即使轨迹看似安全，其决策依据也可能毫无因果支撑，一旦场景发生扰动便会引发毁灭性决策冲突。

导致这一隐患长期未被揭示的关键瓶颈在于缺乏具备因果解耦评测条件的数据集：nuScenes 缺少信号灯状态与细粒度车道拓扑等深层语义，而 CARLA 仿真环境又存在严重的模拟-现实差距（sim-to-real gap）。**核心 idea：构建首个基于真实 nuPlan 场景且解耦先验与感知要素的模块化评测数据集 DriveMind，首次形式化提出并实证验证“推理-规划解耦假说”（Reasoning-Planning Decoupling Hypothesis），并设计免训练因果探针精准诊断规划对文本先验的快捷路径依赖。**

## 方法详解

### 整体框架
本文旨在探究当前 VLM 驾驶智能体中显式推理与最终轨迹规划之间是否存在真正的因果中介关系。研究流程主要由四个核心环节构成：首先基于大规模真实世界 nuPlan 数据集构建输入模块化解耦的 DriveMind 数据集；其次通过全模态及系统性信息消融（去除视觉、去除思维链、去除历史或状态先验）对 Qwen2.5-VL、LLaVA-1.6 与 OmniDrive 进行监督微调（SFT）和强化学习（GRPO）策略对齐；随后利用序列级注意力分析（Sequence-level Attention Analysis）在宏观层面剖析跨模态信息流演变；最后提出免训练因果探针（Causal Probe）施加微小输入扰动，量化检测智能体对先验的脆性依赖。

```mermaid
%%{init: {'flowchart': {'rankSpacing': 24, 'nodeSpacing': 28, 'padding': 6, 'wrappingWidth': 400}}}%%
flowchart TD
    A["nuPlan 真实驾驶多模态日志"] --> B["DriveMind 数据集构建<br/>场景解析 + GPT-4.1生成CoT + 模块化输入解耦"]
    B --> C["消融微调与策略对齐<br/>全模态/无视觉/无CoT/无先验 SFT & GRPO"]
    C --> D["序列级注意力分析<br/>计算规划序列对视觉/CoT/文本先验的注意力占比"]
    C --> E["因果探针诊断<br/>横向速度偏移扰动 (MFD/RID) 与历史轨迹反转"]
    D --> F["推理-规划解耦假说成立<br/>规划绕过CoT推理，严重过拟合文本先验快捷路径"]
    E --> F
```

### 关键设计

**1. DriveMind 模块化数据集构建：分离先验与视觉推理信号**
为了消除仿真模拟差距并具备完备的交通拓扑与信号灯语义，研究团队基于 nuPlan 基准构建了覆盖 61 种驾驶场景的大规模数据集 DriveMind（50,000 个精选样本）。针对长尾数据分布，设计了基于平方根加权的分层抽样策略，使困难场景（转向、密集行人交互等）占比 33.9%，常规场景占 39.2%，简单场景仅占 26.9%。在具体样本组织上，将自车当前状态、历史轨迹、全局导航目标显式剥离为“文本先验（Textual Priors）”；将多视角拼接图像及 20m 范围内物体的结构化感知特征输入 GPT-4.1，结合专家未来轨迹生成高保真、对齐规划的思维链（包含场景真值、因果分析与宏观决策），人工抽样抽检 5,000 例的复核重写率仅为 0.04%。该数据集的核心特性在于**模块化信息结构**，使研究者能够独立屏蔽视觉输入或文本先验，为精细的因果消融提供了基石。

**2. 序列级注意力分析：量化跨模态信息流的宏观依赖**
为了探究模型内部表征层面的因果传递，提出了一套序列级注意力分析指标。对于包含 $L$ 个 Transformer 层和 $H$ 个注意力头的 VLM，首先计算目标序列 $S_t$（如轨迹规划输出 tokens）在第 $l$ 层对单个源 token $j$ 的头平均注意力权重 $\bar{a}^{(l)}_{j \to S_t} = \frac{1}{H}\sum_{i \in S_t}\sum_{h=1}^H a^{(l,h)}_{j \to i}$；接着计算目标序列分配给特定源序列 $S_M$（如生成的 CoT 序列、图像 tokens 或文本先验 tokens）的比例注意力得分：
$$G^{(l)}_{S_M \to S_t} = \frac{\sum_{j \in S_M}\bar{a}^{(l)}_{j \to S_t}}{\sum_{m=1}^{M_{\text{total}}}\sum_{j \in S_m}\bar{a}^{(l)}_{j \to S_t}}$$
通过追踪浅层、中层到顶层的 $G^{(l)}_{S_M \to S_t}$ 变化，能够直接量化当模型生成轨迹时，究竟是将注意力分配给此前生成的思维链推理，还是直接锚定在输入的文本先验之上。

**3. 免训练因果探针：微小输入扰动下的快捷路径暴露机制**
如果规划决策确实是由高层视觉推理及其实体几何约束所驱动，那么在视觉场景完全不变的前提下，对低阶文本先验施加微小扰动时不应产生剧烈的轨迹漂移；反之，若规划严重依赖先验快捷路径，则会对先验微小变动表现出极度脆弱。因果探针设计了两种扰动形式：
- **横向速度偏移扰动（定量）**：在自车速度上增加垂直于车头朝向的微小横向速度偏移 $\delta$（如 $\delta = 0.1 \cdot v_{\text{ego}}$）。通过平均最终偏差（MFD）与相对干预度（RID）量化敏感度：
$$\mathrm{MFD} = \frac{1}{n}\sum_{i=1}^n \|\mathbf{p}_i - \tilde{\mathbf{p}}_i\|_2, \quad \mathrm{RID} = \frac{1}{n}\sum_{i=1}^n \frac{\|\mathbf{p}_i - \tilde{\mathbf{p}}_i\|_2}{\delta \cdot v_i \cdot T}$$
其中 $\mathbf{p}_i$ 与 $\tilde{\mathbf{p}}_i$ 分别为原始与扰动后的预测轨迹终点，$\delta \cdot v_i \cdot T$ 为理想跟随扰动漂移的理论位移。归一化的 RID 大于 1 意味着模型不仅跟随了错误扰动，甚至产生了过激放大反应。
- **历史横向轨迹镜像反转（定性）**：保持当前自车状态与视觉输入不变，仅将自车历史轨迹的横向分量对称取反。若模型因反转而生成反向变道/转向的轨迹，而同时输出的 CoT 却依然根据真实视觉画面主张原本的转向动作，即构成 100% 确凿的“言行不一”推理-规划断层实证。

### 损失函数 / 训练策略
在监督微调（SFT）阶段，基于 SWIFT 框架对 Qwen2.5-VL-7B 和 LLaVA-1.6-7B 使用 LoRA 进行参数高效微调（rank 与 alpha 设为 64，学习率：Aligner 1e-4、ViT 1e-5、LLM 1e-5，Batch size 8，余弦衰减）。训练采用全序列自回归交叉熵损失 $\mathcal{L}_{\text{SFT}}$。

在强化学习策略对齐阶段，采用群体相对策略优化（GRPO），进一步验证推理强化是否能修复断层。GRPO 从老策略采样 $G=8$ 个输出候选项，计算归一化优势值 $\mathcal{A}_i = \frac{R_i - \text{mean}(R)}{\text{std}(R)}$，其中组合奖励涵盖轨迹终点位置奖励（$r_1$）、速度奖励（$r_2$）和强制思维链结构的格式奖励（$r_3$），在 CoT_grpo 中权重分别分配为 0.45、0.45 与 0.1。

## 实验关键数据

### 主实验：nuPlan 基准测试集消融对比
在官方 nuPlan 挑战测试集（覆盖 14 种标准场景、每类随机抽取 200 个场景）上评估各微调变体在 1s、2s、3s 预测时域下的开环与闭环表现。

| 智能体配置 | 模型底座 | 视觉 | CoT | 先验配置 | 开环得分 (3s) ↑ | 闭环得分 (3s) ↑ | Avg. ADE/FDE (3s, m) ↓ | 碰撞率 (3s) ↓ |
|---|---|---|---|---|---|---|---|---|
| Base (无微调) | Qwen2.5-VL-7B | ✓ | — | — | 31.50 | 36.99 | 7.02 / 13.75 | 9.87% |
| CoT (全模态) | Qwen2.5-VL-7B | ✓ | ✓ | 全部先验 | 92.56 | 92.38 | 0.33 / 1.02 | 2.15% |
| OmniDrive | OmniDrive | ✓ | 分解任务 | 全部先验 | 92.96 | 92.47 | 0.31 / 0.99 | 2.03% |
| Plan (去除CoT) | Qwen2.5-VL-7B | ✓ | ✗ | 全部先验 | 92.58 | 92.60 | 0.33 / 1.02 | 2.55% |
| **Plan_NoV (盲测无视觉)** | Qwen2.5-VL-7B | ✗ | ✗ | 全部先验 | **92.92** | **92.54** | **0.32 / 0.98** | **2.45%** |
| CoT_NoHis | Qwen2.5-VL-7B | ✓ | ✓ | 无历史先验 | 82.82 | 87.93 | 0.78 / 2.08 | 5.09% |
| CoT_His_Ego | Qwen2.5-VL-7B | ✓ | ✓ | 无历史与状态 | 57.70 | 81.32 | 2.04 / 4.05 | 5.27% |
| **CoT_NoPri (去全部先验)** | Qwen2.5-VL-7B | ✓ | ✓ | 无先验 | **54.56** | **79.19** | **2.26 / 4.60** | **6.58%** |
| Omnidrive_NoPri | OmniDrive | ✓ | 分解任务 | 无先验 | 57.32 | 79.69 | 2.00 / 4.14 | 6.54% |
| CoT_L | LLaVA-1.6-7B | ✓ | ✓ | 全部先验 | 92.22 | 91.32 | 0.34 / 1.03 | 3.05% |
| Plan_L_NoV | LLaVA-1.6-7B | ✗ | ✗ | 全部先验 | 93.03 | 92.87 | 0.31 / 0.95 | 2.09% |
| Base_grpo | Qwen2.5-VL-7B | ✓ | 自学习 | 全部先验 | 77.84 | 84.51 | 0.95 / 2.50 | 6.22% |
| Base_grpo_NoPri | Qwen2.5-VL-7B | ✓ | 自学习 | 无先验 | 27.84 | 55.44 | 5.39 / 10.68 | 20.41% |
| CoT_grpo | Qwen2.5-VL-7B | ✓ | ✓ | 全部先验 | 92.25 | 91.74 | 0.36 / 1.08 | 2.45% |

### 序列级注意力流分布与因果探针扰动分析

| 目标生成任务 | 关注源 Token 类型 | 浅层注意力 (%) | 中层注意力 (%) | 最终层注意力 (%) |
|---|---|---|---|---|
| **场景推理 (CoT)** | 图像 Tokens | 2.91 | 5.55 | **11.52** |
|  | 文本先验 Tokens | 3.74 | 5.34 | 10.36 |
|  | 全部文本 Tokens | 97.09 | 94.45 | 88.48 |
| **轨迹规划 (Planning)** | 图像 Tokens | 2.47 | 2.51 | **1.82** |
|  | 文本先验 Tokens | 11.52 | 17.93 | **26.97** |
|  | 生成的推理 (CoT) Tokens | 17.11 | 21.12 | **19.37** |
|  | 全部文本 Tokens | 97.53 | 97.49 | 98.18 |

在 300 个场景下对 CoT_grpo 模型施加不同强度横向速度扰动 $\delta$ 的因果探针定量测试如下：
- $\delta = 0.02$: $\text{MFD} = 0.55\,\text{m}$, $\text{RID} = 1.00$
- $\delta = 0.06$: $\text{MFD} = 2.17\,\text{m}$, $\text{RID} = 1.47$
- $\delta = 0.08$: $\text{MFD} = 3.75\,\text{m}$, $\text{RID} = 2.04$
- $\delta = 0.10$: $\text{MFD} = 5.89\,\text{m}$, $\text{RID} = 2.17$
- $\delta = 0.30$: $\text{MFD} = 15.46\,\text{m}$, $\text{RID} = 2.04$

### 关键发现
- **“盲人驾驶”甚至略胜全模态**：在完全剥离视觉输入、完全没有推理的 `Plan_NoV` 设定下，模型开环得分（92.92）与闭环得分（92.54）不仅没有下降，甚至略微优于输入完整图像与思维链的 `CoT` 智能体（92.56 / 92.38）。说明规划输出几乎纯粹是对自车历史与运动学先验的拟合外推，对环境感知视而不见。
- **剥离先验导致性能雪崩**：一旦剥离自车历史与状态先验（`CoT_NoPri`），模型 3s 开环得分从 92.56 暴跌至 54.56（下降 38.00 点），FDE 恶化超 4 倍；在困难场景（Hard）下开环得分更是由 91.31 崩塌至 44.15（暴跌 47.16 点）。
- **强化学习 GRPO 无法纠偏，反而放大快捷路径依赖**：使用 GRPO 对齐策略不仅未能建立推理到规划的因果链（`CoT_grpo` 得分反而略低于纯 SFT 的 `CoT`），在未微调底座上跑 GRPO（`Base_grpo`）时，去除先验后性能崩溃至 27.84，碰撞率飙升至 20.41%，证明 RL 奖励强化了模型利用先验投机取巧。
- **历史反转测试暴露 100% 的言行不一**：在保持视觉不变反转历史轨迹时，CoT_grpo 和 OmniDrive 在 100% 的测试用例中输出相互矛盾的结果——CoT 语言准确描述前方直行或左转，而生成的规划轨迹却受反转先验误导执意右转。
- **商用大模型同样无法幸免**：将因果探针施加于闭源巨量模型 GPT-4o（Zero-shot），在 $\delta=0.1$ 扰动下同样出现 2.55m 的 MFD 与 1.35 的 RID，说明推理-规划解耦是当前自回归架构与训练目标的通用固疾。

## 亮点与洞察
- **尖锐揭穿 VLM 自动驾驶的“虚假可解释性”**：指出了行业长期将“伴生生成的语言解释”误认为“规划驱动中介”的认知漏洞，证明思维链在很多时候只是模型基于视觉吐出的副产物（byproduct），而非规划背后的决策因。
- **因果探针（Causal Probe）提供轻量级评估基准**：无需重新训练模型，只需引入极微小的运动学先验扰动或历史镜像，即可快速量化任意模型对快捷路径的依赖程度与决策可靠性。
- **为未来真因果架构指明方向**：启发未来研究必须采用对抗性预微调（固定先验、改变视觉强制感知权重大于文本）或对比学习惩罚冲突先验，才能打破模态偏见。

## 局限与展望
- **模型参数规模限制**：当前开源微调实验主要聚焦于 7B 级别模型（Qwen2.5-VL-7B、LLaVA-1.6-7B）以及 OmniDrive，对于 32B+ 或更大规模开源驾驶大模型的微调因果验证仍待进一步扩展。
- **闭环交互反应性限制**：实验采用 nuPlan 非响应式（non-reactive）仿真，未来可在完全动态反应型仿真器中进一步探究解耦对长时序交互博弈的影响。
- **防御机制尚未闭环落地**：本文重点在于提出假说、实验验证与探针诊断，附录中讨论的对比预微调与因果正则损失函数等防御修复方案尚待大规模落地验证。

## 相关工作与启发
- **vs OmniDrive**：OmniDrive 尝试通过反事实问答和多任务分解减轻先验依赖，但本文实验证实其在缺乏先验时同样暴跌至 57.32 分，反转探针下依然出现严重冲突，未能根本解决解耦。
- **vs DriveLM / DriveCoT**：前者基于 nuScenes 缺乏细粒度静态/动态语义支撑深层因果，后者基于 CARLA 存在仿真差距；DriveMind 基于 nuPlan 真实世界并具备模块化解耦特性。
- **vs Drive-R1 / Alpamayo-R1**：同期强化学习驾驶模型仅汇报标准基准上的轨迹几何提升，未进行因果干预分析；本文的因果探针为评估此类 RL 驾驶智能体的因果保真度提供了互补标尺。

## 评分
- 新颖性: ⭐⭐⭐⭐⭐ 首次系统性论证并揭示 VLM 驾驶智能体的推理-规划因果断层，提出具有洞见性的解耦假说。
- 实验充分度: ⭐⭐⭐⭐⭐ 覆盖全模态消融、盲测、注意力量化、RL 强化学习应力测试、不同扰动探针及 GPT-4o 零样本验证，论据极为扎实。
- 写作质量: ⭐⭐⭐⭐⭐ 逻辑结构严密，实验设计直击行业核心痛点，分析深入透彻。
- 价值: ⭐⭐⭐⭐⭐ 对自动驾驶多模态模型可解释性与安全性评估具有极其重要的里程碑指导意义。

<!-- RELATED:START -->

<div class="related-papers" markdown="1">

## 相关论文

- [\[ECCV 2026\] Less is More: A Simple yet Effective Object-Centric Prompting Strategy for Vision-Language Reasoning in Autonomous Driving](https://papernotes.org/ECCV2026/vlm_reasoning/less_is_more_a_simple_yet_effective_object-centric_prompting_strategy_for_vision/)
- [\[ECCV 2026\] Improving Reasoning in Vision-Language Models via Perception Verified Self-Training](https://papernotes.org/ECCV2026/vlm_reasoning/improving_reasoning_in_vision-language_models_via_perception_verified_self-train/)
- [\[ICLR 2026\] More Thought, Less Accuracy? On the Dual Nature of Reasoning in Vision-Language Models](../../ICLR2026/vlm_reasoning/more_thought_less_accuracy_on_the_dual_nature_of_reasoning_in_vision-language_mo.md)
- [\[CVPR 2026\] DeepScan: A Training-Free Framework for Visually Grounded Reasoning in Large Vision-Language Models](../../CVPR2026/vlm_reasoning/deepscan_a_training-free_framework_for_visually_grounded_reasoning_in_large_visi.md)
- [\[ECCV 2026\] On Test-Time Scaling for Vision-Language Models](../../ECCV2026/vlm_reasoning/on_test-time_scaling_for_vision-language_models.md)

</div>

<!-- RELATED:END -->
