---
title: >-
  [论文解读] When and How Much to Imagine: Adaptive Test-Time Scaling with World Models for Visual Spatial Reasoning
description: >-
  [NeurIPS 2026][VLM Reasoning][视觉空间推理] 针对多模态大模型在空间推理中无节制调用世界模型导致算力浪费与幻觉噪声的痛点，本文提出了自适应测试时视觉想象控制框架 AVIC 及基于 GRPO 强化学习训练的 AVIC-R，实现了根据视觉充分性自适应决定“何时想象”与“想象多少”，以更低的世界模型调用次数和语言 token 消耗超越了常开想象基线与强商业模型。
tags:
  - "NeurIPS 2026"
  - "VLM Reasoning"
  - "视觉空间推理"
  - "世界模型"
  - "测试时计算扩展"
  - "自适应门控"
  - "GRPO"
---

[![在线阅读](https://img.shields.io/badge/%E5%9C%A8%E7%BA%BF%E9%98%85%E8%AF%BB-papernotes.org-1f6feb?style=flat-square&logo=readthedocs&logoColor=white)](https://papernotes.org/NeurIPS2026/vlm_reasoning/when_and_how_much_to_imagine_adaptive_test-time_scaling_with_world_models_for_vi/)  
📖 在 [papernotes.org](https://papernotes.org/NeurIPS2026/vlm_reasoning/when_and_how_much_to_imagine_adaptive_test-time_scaling_with_world_models_for_vi/) 阅读本文：支持目录导航、公式/图表渲染与全站搜索。

# When and How Much to Imagine: Adaptive Test-Time Scaling with World Models for Visual Spatial Reasoning

**会议**: NeurIPS 2026  
**arXiv**: [2602.08236](https://arxiv.org/abs/2602.08236)  
**论文**: [https://arxiv.org/abs/2602.08236](https://arxiv.org/abs/2602.08236)  
**代码**: [https://adaptive-visual-tts.github.io](https://adaptive-visual-tts.github.io)  
**领域**: VLM 推理  
**关键词**: 视觉空间推理, 世界模型, 测试时计算扩展, 自适应门控, GRPO  
**网页版**: [https://papernotes.org/NeurIPS2026/vlm_reasoning/when_and_how_much_to_imagine_adaptive_test-time_scaling_with_world_models_for_vi/](https://papernotes.org/NeurIPS2026/vlm_reasoning/when_and_how_much_to_imagine_adaptive_test-time_scaling_with_world_models_for_vi/)  

## 一句话总结
针对多模态大模型在空间推理中无节制调用世界模型导致算力浪费与幻觉噪声的痛点，本文提出了自适应测试时视觉想象控制框架 AVIC 及基于 GRPO 强化学习训练的 AVIC-R，实现了根据视觉充分性自适应决定“何时想象”与“想象多少”，以更低的世界模型调用次数和语言 token 消耗超越了常开想象基线与强商业模型。

## 研究背景与动机
多模态大模型（MLLM）在通用视觉感知与图文理解上取得了显著进展，但在面对复杂视觉空间推理任务时依然脆弱，尤其当问题依赖于未观测视角、遮挡区域或假想动作触发的几何场景演化时，仅凭单张静态 2D 观测往往无法给出确定性推断。人类在面临类似空间困境时，通常会调动心理旋转或心智模拟（mental simulation），在大脑中想象场景在不同视点或动作下的演变。受此启发，近期工作开始将 MLLM 与能够依据动作合成新视角画面的视觉世界模型（World Model）相结合，通过生成新视角来进行“视觉想象”，从而在测试时扩展计算预算（Test-Time Scaling）。

然而，现存的视觉想象方案几乎无一例外采用“常开型”（Always-On）与穷举式搜索策略，无论输入图像的信息是否已经完备，都在每个样本上盲目调用世界模型并生成大量候选帧。本文深入实证分析指出，这种常开机制存在严重缺陷：在 SAT 真实基准上，超过 54% 的问题仅凭原始视角即可准确回答（想象非必要），而真正需要且受益于世界模型的样本仅占 14%；过度或不合时宜的视觉想象不仅带来高达数十倍的延迟与 token 算力开销，世界模型生成的伪影、几何畸变甚至关键目标丢失（如餐桌消失）还会引入误导性假线索，使最终推理准确率反遭反噬。

针对这种在“何时想象（When）”与“想象多少（How much）”上的双重失控，本文的核心切入点是将测试时视觉想象视为一种动态受控、按需分配的稀缺认知资源。**核心 idea：构建自适应视觉想象控制框架 AVIC，由策略模型显式判断当前视觉证据是否充分，按需触发动态长度动作序列生成新视角，并配合轨迹级一致性验证器进行全局时空筛选；进一步通过非对称奖励机制的 GRPO 强化学习（AVIC-R）实现无监督轨迹端到端策略演进。**

## 方法详解

### 整体框架
AVIC 的整体推理流程包含三个核心阶段：首先由策略模型（Policy Model）依据当前输入图像、问题与候选选项判断视觉信息充分性，输出二元决策（`skip` 或 `call_wm`）；若决策为跳过则直接进入问答，若调用世界模型则输出动态长度的离散动作规划；随后利用视觉世界模型沿动作序列渲染出多条候选想象轨迹，由轨迹级验证器（Trajectory-Level Verifier）评估整条轨迹的时空一致性并选出最优观测；最后将原始图像与选定的想象视角一并送入下游推理模型（Reasoner）得出答案。对于 AVIC-R，策略模型则在冻结的问答与世界模型环境中通过 GRPO 强化学习进行在线轻量微调。

```mermaid
%%{init: {'flowchart': {'rankSpacing': 24, 'nodeSpacing': 28, 'padding': 6, 'wrappingWidth': 400}}}%%
flowchart TD
    A["输入查询<br/>观测图像 I + 问题 q + 选项 A"] --> B["自适应门控与动作规划<br/>评估视觉充分性并采样决策 (d, π)"]
    B -->|d = skip| E["下游多模态推理模型<br/>仅基于原始静态观测直接回答"]
    B -->|d = call_wm| C["世界模型轨迹渲染<br/>依据动作序列 π 模拟生成假想轨迹"]
    C --> D["轨迹级一致性验证器<br/>评估候选轨迹全局时空与几何一致性"]
    D -->|选出最优视角轨迹 π*| F["下游多模态推理模型<br/>融合原始观测与想象视角联合推理"]
    E --> G["输出最终空间推理答案"]
    F --> G
```

### 关键设计

**1. 自适应门控与动态动作规划：在推理时按需分配视觉想象计算**
现有方法无论问题难易均固定调用世界模型，导致在简单或信息已完备的样本上浪费大量算力。AVIC 设计了一个轻量策略模型 $\theta(d, \pi \mid I, q, \mathcal{A})$，其中 $d \in \{\text{skip}, \text{call\_wm}\}$ 为是否想象的门控决策，$\pi$ 为由原子动作构成的离散动作序列（如前进 0.25 米、旋转 9 度等），动作步数 $T \le 6$ 随问题动态可变。为了在免训练测试时抑制单次解码的不确定性，策略模型通过独立采样 $M$ 次候选计划并进行多数表决（Majority Voting），从而根据决策分布自发感知当前视觉证据的置信度。当判定为 `skip` 时直接返回空动作 $\pi = \varnothing$，彻底规避世界模型调用；当判定为 `call_wm` 时则生成聚焦关键遮挡区域的定向短程动作序列，实现了空间推理算力在样本间的弹性分配。

**2. 轨迹级一致性验证：基于全局时空连贯性筛选最优视角序列**
在多采样动作规划产生多条想象视角序列时，以往基于束搜索（Beam Search）的方案通常对单个孤立关键帧打分，割裂了多步相机移动之间的几何与时间连续性，极易受局部渲染伪影干扰。AVIC 引入了轨迹级验证器 $V(I, q, \mathcal{I}_{\pi^{(m)}})$，将世界模型渲染出的整条动作轨迹 $\mathcal{I}_{\pi^{(m)}} = W(I, \pi^{(m)})$ 作为一个连贯的物理过程进行整体评估。验证器综合考虑当前轨迹是否能够有效揭示目标空间关系、视角转换是否合理以及整条视频序列的时空保真度，输出标量评分 $s^{(m)}$，并从中选出得分最高的单一轨迹 $\pi^* = \arg\max_m s^{(m)}$ 交付下游多模态推理模型。这种设计有效过滤了扩散生成模型单帧容易产生的结构漂移与物体消失问题。

**3. 成本感知的免标注强化学习：非对称惩罚与 GRPO 驱动策略自主涌现**
由于现实世界中缺乏“何时该想象、怎样移动最优”的人类真值轨迹标注，传统监督微调（SFT）无法适用。AVIC-R 采用组相对策略优化（GRPO），在冻结的 QA 模型 $\phi$ 与世界模型 $W$ 构成的环境中，仅使用下游问答正确率与计算成本构建复合奖励驱动策略模型（基于 Qwen2.5-VL-7B）更新。设计的奖励函数如下：
$$r = \mathbf{1}_{\text{correct}} - c\,|\pi| - \beta_s\,\mathbf{1}_{\text{wrong-skip}} - \beta_p\,\mathbf{1}_{\text{parse-fail}}$$
其中动作长度惩罚项 $c\,|\pi|$（设置 $c=0.1$）显式惩罚过长的动作轨迹，促使策略以最少视角获取充分信息；格式错误惩罚 $\beta_p=0.5$ 约束输出规范；尤为关键的是非对称的错误跳过惩罚 $\beta_s\,\mathbf{1}_{\text{wrong-skip}}$（$\beta_s=0.5$）。若没有该项，策略在不确定时会倾向于跳过调用（因为错误跳过不扣动作成本，而调用即便做对也扣成本），导致策略极易坍塌为“全跳过”；通过赋予错误跳过 -0.5 的重罚，使其惩罚显著高于尝试短程调用失败的成本（$-0.1 \sim -0.3$），迫使模型在犹豫时主动探索合理想象，最终在完全无需人类步骤标注的情况下自主涌现出类人的按需想象行为。

### 损失函数 / 训练策略
在 AVIC-R 训练中，策略模型针对每个输入问题独立采样 $K=16$ 条轨迹展开（Rollout），利用组内所有展开的均值 $\mu_q$ 与方差 $\sigma_q$ 对奖励 $r_i$ 进行组归一化计算优势函数 $A_i = (r_i - \mu_q) / (\sigma_q + \epsilon)$，从而自适应消除不同问题本身的固有难度偏置。策略优化采用带裁剪的比率目标函数，并施加相对于参考模型 $\theta_{\text{ref}}$ 的 KL 散度约束，仅通过 LoRA（$r=8, \alpha=16$）更新策略模型的注意力投影权重（约 5M 参数），训练 140 步即可收敛。此外，训练集通过前置预评分构建为 30% 易跳过样本与 70% 需想象样本的平衡配比，避免平庸样本导致梯度方差消失。

## 实验关键数据

### 主实验
在代表性 3D 视觉空间推理基准 SAT-Real（涵盖第一人称移动 EgoM、物体移动 ObjM、动作结果 EgoAct、目标朝向 Goal、视点透视 Pers 等子类）上，AVIC 与 AVIC-R 对比了无世界模型的 Baseline 以及常开式世界模型搜索方案 MindJourney。

| 方法 | 策略模型 | EgoM | ObjM | EgoAct | Goal | Pers | 平均准确率 (%) | Token 消耗 (K) | 平均调用次数 |
|---|---|---|---|---|---|---|---|---|---|
| InternVL3-14B | – | 56.5 | 69.5 | 54.0 | 73.5 | 45.4 | 59.3 | 0.2 | 0 |
| + MindJourney | – | 69.6 | 60.9 | 78.4 | 79.4 | 42.4 | 66.7 | 2.5 | 12.34 |
| + AVIC (Ours) | InternVL3-14B | 95.6 | 73.9 | 62.1 | 76.4 | 42.4 | 68.0 | 2.0 | 0.64 |
| + AVIC-R (Ours) | Qwen2.5VL-7B | 82.6 | 52.1 | 70.2 | 85.2 | 54.5 | **69.3** | 4.8 | 3.03 |
| GPT-4o | – | 56.5 | 85.0 | 50.0 | 64.0 | 45.0 | 60.3 | 0.9 | 0 |
| + MindJourney | – | 78.3 | 60.9 | 78.4 | 70.6 | 57.5 | 69.3 | 26.0 | 12.34 |
| + AVIC (Ours) | GPT-4o | 86.9 | 60.9 | 64.8 | 82.3 | 48.4 | 69.3 | 9.5 | 0.72 |
| + AVIC-R (Ours) | Qwen2.5VL-7B | 82.6 | 82.6 | 81.0 | 91.1 | 51.2 | **77.3** | 5.4 | 3.03 |
| GPT-4.1 | – | 95.7 | 73.9 | 78.3 | 88.2 | 39.4 | 74.0 | 0.7 | 0 |
| + MindJourney | – | 100.0 | 82.6 | 86.5 | 79.4 | 45.4 | 77.3 | 67.1 | 12.34 |
| + AVIC (Ours) | GPT-4.1 | 100.0 | 78.2 | 83.7 | 85.2 | 54.5 | 79.3 | 7.6 | 0.73 |
| + AVIC-R (Ours) | Qwen2.5VL-7B | 91.3 | 86.9 | 83.7 | 85.2 | 57.5 | **80.0** | 5.2 | 3.03 |
| o1 | – | 78.3 | 82.6 | 73.0 | 73.5 | 69.7 | 74.6 | 1.4 | 0 |
| + MindJourney | – | 100.0 | 65.2 | 78.4 | 82.4 | 63.7 | 77.3 | 39.4 | 12.34 |
| + AVIC (Ours) | o1 | 100.0 | 86.9 | 86.4 | 91.1 | 66.6 | **85.3** | 14.6 | 1.28 |
| + AVIC-R (Ours) | Qwen2.5VL-7B | 86.9 | 65.2 | 81.0 | 94.1 | 69.6 | 80.0 | 6.1 | 3.03 |

在具身导航基准 R2R（72 场景）测试中，MapGPT (GPT-4o) 引入 AVIC 后导航误差 NE 从 6.04 降至 5.97，成功率 SR 从 36.0% 提升至 37.5%，路径加权成功率 SPL 从 30.8% 升至 31.9%。

### 消融实验
基于 GPT-4.1 对动作扩展（Action Scaling）、门控（Gating）以及世界模型（WM）各组件进行解耦验证，并评估了 AVIC-R 奖励中“错误跳过惩罚项”对策略稳定性的决定性作用：

| 配置 | 门控 (Gating) | 动作扩展 (Scaling) | 世界模型 (WM) | 平均调用次数 | 准确率 (%) | 说明 |
|---|---|---|---|---|---|---|
| 静态无想象基线 | – | – | – | 0 | 74.0 | 仅依靠初始 2D 观测 |
| 常开式穷举想象 | – | – | ✓ | 12.34 | 77.3 | 算力消耗极大且引入噪声 |
| 仅门控无动作规划 | ✓ | – | ✓ | 0.51 | 73.3 | 二元开关但缺乏精细动作规划，负收益 |
| AVIC 完整框架 | ✓ | ✓ | ✓ | 0.73 | **79.3** | 门控与自适应规划结合，性能与效率兼得 |
| AVIC-R (去掉错误跳过惩罚) | ✓ | ✓ | ✓ | – | 62.67 | 奖励无负偏置导致全跳过坍塌，骤降 14.66% |
| AVIC-R (完整奖励函数) | ✓ | ✓ | ✓ | 3.03 | **77.33** | 采用非对称惩罚，平衡探索与节制 |

### 关键发现
- **世界模型最契合动作条件型推理，而非全任务灵丹妙药**：细粒度误差分析表明，世界模型想象带来的提升主要集中在动作条件推理（Action-Conditioned, +57.1%）和部分有限观测（Limited Observability）问题上；对于仅需在当前视点进行几何坐标变换的视点依赖（Viewpoint-Dependent）任务，调用世界模型提升有限甚至易因画面畸变造成负迁移。
- **空间推理仅需极少定向视角，盲目扩充有害无益**：生成视角数量与精度的实验表明，1~2 个高质量的假想视角即可激活绝大多数性能增益（准确率从 74% 跃升至 80%），当生成视角进一步增加时精度迅速饱和并发生回落，证明密集过度想象会堆积生成误差与冗余干扰。
- **小模型通过 RL 涌现出自适应控制能力**：参数量仅 7B 的 Qwen2.5-VL 经 AVIC-R 轻量 RL 训练后，作为独立策略模型指导 GPT-4o/GPT-4.1，其最终表现超越了直接使用 GPT-4o/GPT-4.1 自身作为策略模型的 AVIC 变体，证明了专门化决策奖励对长链规划决策的显著增益。

## 亮点与洞察
- **将视觉想象由“无脑常开”重塑为“可控自适应资源”**：打破了此前测试时视觉搜索必须遍历多分支视角的粗暴假设，首次量化证明了过半样本无需想象、盲目想象有害的行业盲点。
- **非对称奖励设计精准化解策略早熟收敛**：通过让错误跳过的扣分严厉于执行短动作失败的扣分，巧妙化解了 RL 在面临连续计算代价时极易坍塌为“偷懒不调用”的典型纳什均衡缺陷。
- **即插即用迁移至具身智能导航任务**：自适应门控机制无需对底层世界模型与问答模型重新训练，可无缝嵌入 MapGPT 等多轮具身智能决策循环，动态剔除冗余建图视角。

## 局限与展望
- **依赖预训练世界模型的局部保真度**：当世界模型自身存在严重的几何漂移或特定物理常识缺失时（如 Cosmos 产生不稳定位姿），即使策略选对动作也可能生成失真画面；未来需要探索将世界模型置信度与不确定度直接纳入门控信号。
- **动作空间局限于离散低维步长**：目前动作原语为固定离散的角度旋转与直线前进，无法直接处理连续复杂物理交互、灵巧手操作或多自由度视角调整。
- **聚焦单步与短程空间推理**：评测主要集中在单轮或短程问答与简单导航，未拓展至包含长时序记忆与多阶段目标分解的长程任务规划。

## 相关工作与启发
- **vs MindJourney / SpatialDreamer**: 后者在测试时采用固定的束搜索（Beam Search）或固定视角数扩展，在所有样本上均常开世界模型；本文 AVIC 引入门控与自适应规划，以不足 10% 的 token 和远低于基线的调用开销取得更高准确率。
- **vs 静态 MLLM 提示工程 (CoT / SpatialVLM)**: 现有静态方法依赖 2D 文本链或静态多视角输入，受限于观测视野与遮挡盲区；AVIC 赋予模型类人的动态心智模拟能力，在必要时主动创造新视点。
- **vs 传统强化学习策略**: AVIC-R 无需昂贵的专家轨迹标注，通过非对称任务结果奖励结合 GRPO，实现了无监督的自主工具调用策略演化。

## 评分
- 新颖性: ⭐⭐⭐⭐⭐ [首次系统剖析视觉想象的双刃剑效应，提出测试时自适应想象控制与免标注 RL 训练方法]
- 实验充分度: ⭐⭐⭐⭐⭐ [全面覆盖 SAT-Real、MMSI 和 R2R 导航，细致分析了误差类型与想象收益的因果关联]
- 写作质量: ⭐⭐⭐⭐⭐ [逻辑严密清晰，动机分析有理有据，理论建模与实证消融互为印证]
- 价值: ⭐⭐⭐⭐⭐ [为多模态大模型测试时计算扩展（TTS）与世界模型结合提供了高效可靠的方法范式]

<!-- RELATED:START -->

<div class="related-papers" markdown="1">

## 相关论文

- [\[NeurIPS 2026\] AVIS: Adaptive Test-Time Scaling for Vision–Language Models](avis_adaptive_test-time_scaling_for_visionlanguage_models.md)
- [\[NeurIPS 2026\] Test-time scaling of diffusions with flow maps](test-time_scaling_of_diffusions_with_flow_maps.md)
- [\[ECCV 2026\] On Test-Time Scaling for Vision-Language Models](../../ECCV2026/vlm_reasoning/on_test-time_scaling_for_vision-language_models.md)
- [\[NeurIPS 2026\] Temporal Backtracking Search for Test-time Generative Video Reasoning](temporal_backtracking_search_for_test-time_generative_video_reasoning.md)
- [\[ICLR 2026\] Unleashing Perception-Time Scaling to Multimodal Reasoning Models](../../ICLR2026/vlm_reasoning/unleashing_perception-time_scaling_to_multimodal_reasoning_models.md)

</div>

<!-- RELATED:END -->
