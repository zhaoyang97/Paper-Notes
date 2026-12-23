---
title: >-
  [Paper Note] Thinking with Imagination: Agentic Visual-Spatial Reasoning with World Simulators
description: >-
  [NeurIPS 2026][VLM 推理][世界模拟器] 提出 Astra 框架，通过两阶段强化学习将 VLM 策略与世界模拟器结合，实现面向空间推理的主动视觉想象。
tags:
  - NeurIPS 2026
  - VLM 推理
  - 空间推理
  - 世界模拟器
  - 强化学习
date: 2026-10-30
---

[![在线阅读](https://img.shields.io/badge/%E5%9C%A8%E7%BA%BF%E9%98%85%E8%AF%BB-papernotes.org-1f6feb?style=flat-square&logo=readthedocs&logoColor=white)](https://papernotes.org/NeurIPS2026/vlm_reasoning/thinking_with_imagination_agentic_visual_spatial_reasoning_with_world_simulators/)  
📖 在 [papernotes.org](https://papernotes.org/NeurIPS2026/vlm_reasoning/thinking_with_imagination_agentic_visual_spatial_reasoning_with_world_simulators/) 阅读本文：支持目录导航、公式/图表渲染与全站搜索。

# Thinking with Imagination: Agentic Visual-Spatial Reasoning with World Simulators

**会议**: NeurIPS 2026  
**arXiv**: [2606.06476](https://arxiv.org/abs/2606.06476)  
**OpenReview**: [https://openreview.net/forum?id=wYAS2pbniI](https://openreview.net/forum?id=wYAS2pbniI)  
**论文**: [https://arxiv.org/abs/2606.06476](https://arxiv.org/abs/2606.06476)  
**领域**: VLM 推理  
**关键词**: 空间推理、世界模拟器、主动视觉想象、强化学习、视角一致性  
**网页版**: [https://papernotes.org/NeurIPS2026/vlm_reasoning/thinking_with_imagination_agentic_visual_spatial_reasoning_with_world_simulators/](https://papernotes.org/NeurIPS2026/vlm_reasoning/thinking_with_imagination_agentic_visual_spatial_reasoning_with_world_simulators/)  

## 一句话总结
提出 Astra 框架，将动作条件化世界模拟器（Astra-WM）与基于两阶段强化学习训练的 VLM 智能体策略（Astra-VL）协同解耦，使多模态模型能够在多视角空间推理过程中按需主动“想象”并获取新视点观测证据。

## 研究背景与动机
多视角空间推理远不止识别视野内可见物体的类别与属性，更要求智能体在仅有少量第一人称观测时推断未见区域的几何布局、维护跨视角一致性，并能心理切换至替代视点进行推演。人类在面对视线遮挡或视角歧义时，往往能够主动构建环境的空间心智模型，并在头脑中“模拟”走出几步或转动视角后所能看到的场景以消除不确定性。相比之下，现有多模态视觉语言模型（VLM）的推理过程高度受限于静态给定的输入像素和纯文本思维链（CoT），在面对视角受限、透视畸变严重的多视角问答时极易出现幻觉。

近期研究尝试引入中间推理链、认知地图或显式 3D 几何表征来辅助 VLM，但这些方案通常假设观测集合预先固定或依赖被动的几何计算工具，模型无法在推理过程中自主判断“当前缺少哪一个特定视点的视觉证据”，更无法主动获取该视点的新图像。直接将预训练视频或图像生成模型（如 Bagel）挂载到通用 VLM 上并不可行：一方面，现成生成模型缺乏严谨的 3D 几何与姿态一致性，生成的虚假视点极易“误导”下游推理；另一方面，通用 VLM 并未经历交互式调用的训练，机械式强制调用甚至会导致在原本清晰的几何关系上因生成噪声而严重掉点。

因此，核心矛盾在于：空间推理需要主动获取未观测视点的视觉证据，但工具调用必须兼具可靠的视点生成几何保真度与自主判断“何时想象、朝哪想象、如何采纳”的智能体策略。**核心 idea：将多视角空间推理建模为与世界模拟器交互的“想象式思考”决策过程，构建具备视角一致性微调的世界模拟器 Astra-WM，并通过模拟器在环的两阶段强化学习课程训练 Astra-VL 策略，实现自适应按需视点生成与空间证据融合。**

## 方法详解

### 整体框架
Astra 将空间推理过程公式化为交互式决策轨迹：给定空间问题 $q$ 和初始上下文观测图像集合 $\mathcal{O}_0 = \{I_1, \dots, I_n\}$，智能体在每个推理轮次不仅可以在思维链中推演，还可以输出高层动作——若当前信息充分则执行最终回答并终止轨迹；若存在空间模糊，则向动作条件化世界模拟器发出包含参考图像索引、动作类别和位移幅度的摄像机移动查询。世界模拟器返回对应的新视点合成图像及运动溯源信息，智能体将其追加到观测轨迹中继续下一轮推理。

整个框架解耦为两大核心组件：基于 Bagel 经过视角一致性微调（View Consistency Tuning）构建的动作条件化世界模拟器 Astra-WM，以及基于 Qwen3-VL-8B 经两阶段强化学习课程（Two-Phase RL Curriculum）训练的智能体推理模型 Astra-VL。

```mermaid
%%{init: {'flowchart': {'rankSpacing': 24, 'nodeSpacing': 28, 'padding': 6, 'wrappingWidth': 400}}}%%
flowchart TD
    A["输入: 空间问题 q 与上下文图像 𝒪₀"] --> B["Astra-VL 空间思维链推理"]
    B --> C{"是否需要补充视点证据?"}
    C -->|需要额外证据| D["动作条件化查询生成: 参考帧 + 相机位移"]
    D --> E["Astra-WM 视角一致性模拟生成"]
    E -->|返回新视角图像及运动元数据| B
    C -->|信息充分| F["选择性终止并输出最终答案"]
```

### 关键设计

**1. 视角一致性微调：约束动作条件化世界模拟器的几何与内容保真度**
直接使用通用多模态生成模型作为世界模拟器时，生成的图像往往无法精确响应相机运动指令，且存在物体漂移与空间拓扑畸变。为此，作者从 ScanNet、ScanNet++、Matterport3D、ARKitScenes 和 DL3DV 等 11,292 个真实室内外 RGB-D 扫描场景中构建了 54.4 万条高质量训练样本。每条样本由上下文相机、参考相机、相机位移指令与目标视角图像组成。在数据清洗阶段严格施加两项几何约束：一是**视见覆盖率约束**，要求目标视角可见点云与上下文点云的重叠率 $\text{Coverage} \ge 0.85$，保证背景信息完整；二是**视点多样性约束**，确保上下文相机间平移位移 $\ge 1.0\text{ m}$ 或俯仰/偏航角差异 $\ge 30^\circ$，防止冗余。通过对 Bagel 进行 SFT 微调，使其能够精确将自然语言相机动作指令（左右平移、前后移动、上下位移、偏航和俯仰旋转）转化为保真度极高的新视角观测。

**2. 轨迹状态与溯源感知动作空间：显式追踪合成证据来源**
在多轮推理中，智能体极易混淆真实给定的上下文图像与模型生成的想象图像。Astra 在轨迹表征中显式引入运动溯源元数据：每当模拟器执行调用时，返回的观测元组为 $o_{t+1} = (m_{t+1}, \hat{I}_{t+1})$，其中 $m_{t+1}$ 严格记录参考图像索引及所执行的相对位移变换 $\Delta \mathbf{T}$。动作空间则统一建模为：
$$a_t \in \{\textsc{Invoke}(\rho_t), \textsc{Answer}(y_t)\}$$
其中 $\rho_t$ 明确包含参考帧选择、运动轴向与运动幅度。显式溯源使 Astra-VL 在后续推导中能够准确定位该虚拟观测对应的物理相对坐标，避免将想象视点错认为原始观测而造成空间坐标系崩溃。

**3. 模拟器在环两阶段强化学习：从动作习得过渡到选择性想象**
训练开源 VLM 自主调用世界模拟器面临严峻的探索困境：若仅使用最终答案正确率与无工具基线的增量奖励（Tool Gain），策略在训练初期极难随机探索出有效的连续工具调用轨迹，导致迅速坍缩为零调用的直接作答；而若给予无上限的工具调用密集奖励，模型又会退化为不加节制的逢题必调用（Over-imagination）。为此，Astra 提出了两阶段强化学习课程：
- **阶段一（探索与工具机制获取）**：引入带截断上限的工具使用激励，奖励函数为：
$$r^{(1)}_i = r^{\text{em}}_i + \lambda_{\text{fmt}} r^{\text{fmt}}_i + \lambda_{\text{use}} \min(n^{\text{tool}}_i, c)$$
其中 $c=1$ 设定调用奖励上限，配合格式奖励 $\lambda_{\text{fmt}}$ 确保模型在保持在策略分布的同时掌握合法工具调用协议，防止探索坍缩。
- **阶段二（选择性想象）**：在 Rollout 组内引入禁止调用工具的直接回答基线 $e^{\text{direct}}_g$，计算工具带来的增益 $\Delta_i = e_i - e^{\text{direct}}_g$，奖励函数切换为：
$$r^{(2)}_i = r^{\text{em}}_i + \lambda_{\text{fmt}} r^{\text{fmt}}_i + \lambda_{\text{use}} \min(n^{\text{tool}}_i, c) + \alpha \max(0, \Delta_i) - \beta \max(0, -\Delta_i)$$
通过对正向收益施加奖励（$\alpha=0.1$）并对导致负收益的盲目调用施加惩罚（$\beta=0.03$），迫使智能体学会仅在面对高度模糊、能够通过视点变换明确消除不确定性时才触发想象。

### 损失函数 / 训练策略
Astra-VL 以 Qwen3-VL-8B-Instruct 为底座，冻结视觉编码器，采用 GRPO 算法在 veRL 框架下进行端到端强化学习，训练样本为从 SenseNova-800K、VST-500K 和 Hard-UMMQA 中筛选出的 6,000 条基座模型高失败率困难样本。采用 Clip-Higher 机制（$\epsilon_{\text{low}}=0.2, \epsilon_{\text{high}}=0.28$），去除显式 KL 惩罚，超参数设定为 $\lambda_{\text{fmt}}=0.5, \lambda_{\text{use}}=0.02, c=1, \alpha=0.1, \beta=0.03$。在线模拟器服务通过 vLLM-Omni 部署。

## 实验关键数据

### 主实验
在两个极具挑战性的多视角空间基准 MMSI-Bench 和 MindCube-tiny 上评估 Astra。实验对比了三种工作流模式：无工具的直接作答（Direct Answer）、强制每题必须调用固定轮次模拟器的强制工具调用（Forced Tool-Use），以及 Astra 采取的自主选择性工具调用（Agentic Tool-Use）。

| 评测设定 | 模型名称 | MMSI-Bench (All) | MMSI 位置关系 (PR) | MindCube (All) | MindCube 旋转 (Rot) |
|---|---|---|---|---|---|
| Direct Answer | Qwen3-VL-8B-Instruct | 29.8 | 30.8 | 36.8 | 53.6 |
| Direct Answer | Qwen3-VL-30B-Instruct | 30.6 | 31.2 | 41.8 | 39.9 |
| Direct Answer | Bagel-7B-MoT | 31.0 | 33.5 | 34.7 | 34.5 |
| Direct Answer | SpatialLLM (CVPR25) | 25.3 | 24.5 | 31.1 | 34.0 |
| Direct Answer | Gemini-3-Flash | 45.4 | 45.6 | 70.5 | 93.0 |
| Forced Tool-Use | Qwen3-VL-8B-Instruct | 28.6 (-1.2) | 30.4 (-0.4) | 27.6 (-9.2) | 31.1 (-22.5) |
| Forced Tool-Use | Qwen3-VL-30B-Instruct | 28.9 (-1.7) | 31.5 (+0.3) | 35.7 (-6.1) | 34.7 (-5.2) |
| Forced Tool-Use | Gemini-3-Flash (+ Astra-WM) | 49.5 (+4.1) | 50.4 (+4.8) | 72.7 (+2.2) | 93.0 (+0.0) |
| Agentic Tool-Use | **Astra (Qwen3-VL-8B)** | **38.8 (+9.0)** | **42.3 (+11.5)** | **42.7 (+5.9)** | **60.1 (+6.5)** |

### 消融实验

**1. 两阶段 RL 课程各组件消融（在 MMSI-Bench 上的工具行为与准确率表现）**

| 训练配置 / 阶段 | 工具调用率 (%) | 平均调用次数/题 | PR 准确率 (%) | MMSI-Bench 总分 (%) | 说明 |
|---|---|---|---|---|---|
| 单阶段：仅 Tool-gain ($\lambda_{\text{use}}=0$) | 4.9 | 0.049 | 36.5 | 34.3 | 探索严重坍缩，退化为几乎不调用 |
| 单阶段：仅 Usage bonus ($\lambda_{\text{use}}=0.02$) | 98.1 | 1.400 | 39.4 | 36.1 | 盲目滥用工具，过度想象导致噪声累积 |
| 两阶段：仅 Phase 1 | 98.0 | 1.120 | 40.1 | 36.8 | 掌握调用协议但缺乏停止准则 |
| **完整两阶段：Phase 1 → Phase 2** | **61.5** | **0.780** | **42.3** | **38.8** | **达到探索与选择性想象的最佳平衡** |

**2. 世界模拟器生成质量消融（Gemini-3-Flash 在 MMSI-Bench 上的增强表现）**

| 模拟器底座 | 姿态一致性 (Pose Cons.) | 内容一致性 (P / R / Topology) | MMSI 总体准确率 | 相机-相机关系 | 相机-物体关系 |
|---|---|---|---|---|---|
| 无模拟器 (Direct) | – | – | 0.451 | 0.430 | 0.442 |
| + 原始 Bagel-7B | 9.0 / 3.0 | 0.356 / 0.396 / 0.102 | 0.458 | 0.443 | 0.523 |
| + Astra-WM (30k SFT) | 72.5 / 70.5 | 0.532 / 0.560 / 0.230 | 0.463 | 0.411 | 0.510 |
| **+ Astra-WM (60k SFT)** | **69.0 / 75.0** | **0.534 / 0.561 / 0.234** | **0.495** | **0.554** | **0.500** |

### 关键发现
- **强制调用是“双刃剑”，自主决策是核心破局点**：对于开源基座 Qwen3-VL，若不加训练直接提示其强制调用世界模拟器，其 MMSI-Bench 总分反而从 29.8 降至 28.6，MindCube 更大跌 9.2 分；而经 Astra 训练后，模型不仅能够正确调用，且总分大幅提升 9.0 分（达到 38.8），远超 30B 参数量的基座直接回答水平（30.6）。
- **细分空间任务受益差异显著**：在相机中心视角任务（如相机-相机关系从 39.1 提至 47.9，相机-物体关系从 39.2 提至 56.8）中，生成替代视点能带来巨大收益；而在无需变动视点的物体-物体（Obj-Obj）及区域-区域（Reg-Reg）任务中，强制调用反而因生成瑕疵导致轻微掉点，Astra 的智能体策略成功在这些任务上保留直接回答，避免了无效噪声干扰。
- **生成一致性决定推理上限**：原始 Bagel 的位姿一致性极低（仅 9.0），导致辅助 Gemini-3-Flash 时提升极其微弱（0.451 → 0.458）；经过视角一致性微调后位姿准确率超过 70%，推动 Gemini-3-Flash 跨越至 0.495。

## 亮点与洞察
- **解耦推理策略与世界模拟**：不同于将几何生成与文本推理糅杂在单一模型中的做法，Astra 将其解耦为“策略智能体 + 外部世界模拟器”，使两者可以依托各自专业的数据集与优化目标（视角几何控制 vs 序贯决策 RL）分别迭代升级。
- **两阶段课程破解 RL 工具探索“坍缩与滥用”两难困境**：利用截断式调用奖励（Phase 1）快速建立调用先验，再利用相对于无工具基线的相对增量奖励 $\Delta_i$（Phase 2）进行选择性剪枝，这种设计可直接推广到其他需要权衡工具调用成本与信息增益的多模态智能体任务中。
- **严格的几何保真度评测闭环**：通过深度估计重构位姿对齐计算姿态一致性，结合 GroundingDINO 与拓扑方向图量化内容一致性，为多模态世界模拟器的客观评估建立了严谨的技术范例。

## 局限与展望
- **单步与单自由度运动假设**：当前 Astra-WM 的微调数据主要聚焦于单个主导自由度的离散相机运动，面对连续轨迹、多自由度复合移动或复杂障碍物动力学场景时生成能力仍有局限。
- **对生成证据的批判性审计（Verification）机制仍需完善**：论文在错误分析中指出，模型偶尔仍会盲信含有细微形变的模拟器输出，或未能准确结合相机位移元数据修正初始假设。
- **未来方向**：引入基于信息增益（Expected Information Gain）的相机动作生成策略，并在智能体框架中融入专门的“视点验证器”，进一步消除低质量想象帧带来的反噬效应。

## 相关工作与启发
- **vs 静态空间增强 VLM (如 SpatialLLM, Spatial-MLLM)**：以往工作通常将静态 3D 几何特征注入模型参数或构建复杂的空间提示词，但输入信息始终受限于初始图像；Astra 则赋予智能体“主动探求新视角”的交互式能力，从根本上打破了视场盲区的物理壁垒。
- **vs 传统几何工具智能体 (如 TIGeR, Geometrically-constrained Agent)**：传统方案调用的是确定性几何解算器（如深度图投影、点云分割、坐标变换），处理的是现有像素的数值操作；Astra 调用的则是生成式世界模拟器，具备“凭空想象未见区域”的环境外推能力。
- **vs 视觉思维链 (如 DeepEyes, Pixel Reasoner, Mini-o3)**：先前的“Thinking with Images”工作主要集中于裁剪、缩放、涂鸦等 2D 像素层面的操作；Astra 将其升维至 3D 动作条件化的世界模拟，构建了真正的具身化视觉心智模拟机制。

## 评分
- 新颖性: ⭐⭐⭐⭐⭐ 首次系统性提出将动作条件化世界模拟器作为空间推理的交互式想象工具，并提出了针对性的视角一致性微调与两阶段 RL 课程。
- 实验充分度: ⭐⭐⭐⭐⭐ 在 MMSI-Bench 和 MindCube 上深入对比了直接作答、强制调用和智能体调用三种范式，消融实验详实，错误分析条理清晰。
- 写作质量: ⭐⭐⭐⭐⭐ 论文逻辑清晰严密，从人类心智模型自然过渡到交互式决策公式化，图表专业精美。
- 价值: ⭐⭐⭐⭐⭐ 为具身智能、自动驾驶与复杂场景 3D 空间理解指明了一条极具潜力的“生成即推理（Generation as Mental Simulation）”演进路径。

<!-- RELATED:START -->

<div class="related-papers" markdown="1">

## 相关论文

- [\[NeurIPS 2026\] AlloSpatial: Agentic Harness Framework for Spatial Reasoning in Foundation Models](allospatial_agentic_harness_framework_for_spatial_reasoning_in_foundation_models.md)
- [\[NeurIPS 2026\] SpatialClaw: Rethinking Action Interface for Agentic Spatial Reasoning](spatialclaw_rethinking_action_interface_for_agentic_spatial_reasoning.md)
- [\[NeurIPS 2026\] UniVR: Thinking in Visual Space for Unified Visual Reasoning](https://papernotes.org/NeurIPS2026/vlm_reasoning/univr_thinking_in_visual_space_for_unified_visual_reaso/)
- [\[NeurIPS 2026\] ATLAS: Agentic or Latent Visual Reasoning? One Word is Enough for Both](https://papernotes.org/NeurIPS2026/vlm_reasoning/atlas_agentic_or_latent_visual_reasoning_one_word_is_enough_for_both/)
- [\[NeurIPS 2026\] When and How Much to Imagine: Adaptive Test-Time Scaling with World Models for Visual Spatial Reasoning](when_and_how_much_to_imagine_adaptive_test-time_scaling_with_world_models_for_vi.md)

</div>

<!-- RELATED:END -->
