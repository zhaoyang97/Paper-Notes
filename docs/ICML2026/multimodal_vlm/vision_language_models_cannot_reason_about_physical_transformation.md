---
title: >-
  [论文解读] Vision Language Models 无法推理物理变换
description: >-
  [ICML 2026][多模态VLM][视觉语言模型] 本文通过 ConservationBench 基准测试揭示——112 个 VLM 虽然声称具有强大的感知和推理能力，但在判断物理变换中的守恒性（如倒水体积不变）时系统性失败，仅依赖文本先验而非真正的视觉理解。 领域现状：VLM 在感知、推理和常识理解上展现了显著能力…
tags:
  - "ICML 2026"
  - "多模态VLM"
  - "视觉语言模型"
  - "物理推理"
  - "不变性"
  - "守恒性"
  - "基准测试"
---

[![在线阅读](https://img.shields.io/badge/%E5%9C%A8%E7%BA%BF%E9%98%85%E8%AF%BB-papernotes.org-1f6feb?style=flat-square&logo=readthedocs&logoColor=white)](https://papernotes.org/ICML2026/multimodal_vlm/vision_language_models_cannot_reason_about_physical_transformation/)  
📖 在 [papernotes.org](https://papernotes.org/ICML2026/multimodal_vlm/vision_language_models_cannot_reason_about_physical_transformation/) 阅读本文：支持目录导航、公式/图表渲染与全站搜索。

# Vision Language Models 无法推理物理变换

**会议**: ICML 2026  
**arXiv**: [2603.07109](https://arxiv.org/abs/2603.07109)  
**代码**: 待确认  
**领域**: 多模态 VLM / 物理理解 / 视觉推理  
**关键词**: 视觉语言模型, 物理推理, 不变性, 守恒性, 基准测试  
**网页版**: [https://papernotes.org/ICML2026/multimodal_vlm/vision_language_models_cannot_reason_about_physical_transformation/](https://papernotes.org/ICML2026/multimodal_vlm/vision_language_models_cannot_reason_about_physical_transformation/)  

## 一句话总结
本文通过 ConservationBench 基准测试揭示——112 个 VLM 虽然声称具有强大的感知和推理能力，但在判断物理变换中的守恒性（如倒水体积不变）时系统性失败，仅依赖文本先验而非真正的视觉理解。

## 研究背景与动机

**领域现状**：VLM 在感知、推理和常识理解上展现了显著能力，并被应用于具身智能等需要物理世界理解的任务中。

**现有痛点**：尽管 VLM 在各类基准测试上表现亮眼，但人类对其是否真正理解物理原理、能否在动态环境中可靠运作仍缺乏深入认识。现有物理理解评估多聚焦于静态场景或结果预测。

**核心矛盾**：VLM 的高准确率可能来自表面启发式（如文本中的"不变"偏好）而非对物理原理的真正掌握。需要诊断性基准区分真正推理与浅层捷径。

**本文目标**：设计认知科学启发的基准评估 VLM 是否能理解守恒性；系统分析失败模式的根本原因。

**切入角度**：借鉴发展心理学守恒任务（Piaget 经典实验），创建 192 个守恒视频与 192 个非守恒对照的 ConservationBench，涵盖数量、长度、体积、大小四个维度。

**核心 idea**：通过配对设计（守恒 vs 非守恒，相同视觉背景，仅改变目标量）强制模型在匹配条件下展示对变换的理解；若模型在守恒任务上高准确、非守恒上低准确（反向相关 $r=-0.510$），则暴露其依赖固定启发式而非灵活推理。

## 方法详解

### 整体框架
ConservationBench 分层评估——底层 4 守恒类型 × 48 视频变体 = 192 守恒任务 + 192 非守恒对照；中层通过帧提取/帧数/提示组合成 $3 \times 5 \times 4 = 60$ 个实验条件；顶层评估 112 VLM，共 23,040 试验。

### 关键设计

**1. 守恒 vs 非守恒对照：用配对任务揭穿"无脑答不变"的启发式**

如果只用守恒任务测模型，一个无条件爱答"体积不变"的模型反而会拿高分，把它根本不会识别变换的事实完全掩盖掉。ConservationBench 的破解办法是给每个守恒视频配一个非守恒对照：守恒任务问"水倒进不同形状的杯子后体积是否不变"（答 Yes），非守恒对照在相同的视觉背景下偷偷加入或移除水量（答 No），两者唯一的差别就是目标量变没变。这样设计后，真正会推理的模型应当在两类任务上都准，而靠固定偏见的模型会在守恒任务上高、非守恒任务上低——表现为两类准确率的反向相关。实测 $r=-0.510$ 的强负相关正好坐实了这一点：高分模型几乎都是靠"默认答不变"在守恒任务里刷分。

**2. 多帧时间分辨率条件：检验模型到底有没有从时序证据里推理**

物理变换是个动态过程，理论上看的帧越多、证据越足，模型应该判得越准。作者据此把两个因素拆开做析因实验：一是**时间分辨率**，设置 3/5/7/9/16 帧五个条件；二是**抽帧策略**，对比均匀采样、人工挑选、模型自选（SeViLA）三种方式。结果两个方向都打脸：帧数增加对准确率没有可靠提升（数量和长度任务 $F(4,444)=0.98,\ p=0.416$），证据再多也不管用；而在体积、大小这类"必须看到变换过程"的任务上，抽帧策略产生了显著主效应（$F(2,222)=8.75,\ p=0.0002$），且最朴素的均匀采样竟反而优于人工或模型精挑的"高质量"帧——精选帧反而会突出误导性的静态特征。换句话说，给模型更多帧、更好的证据，它判得不升反降，说明它的失败不是证据不够，而是它压根没在用时序视觉证据推理。

**3. 文本/视觉解离实验：把失败的根因从"文本先验"和"视觉缺陷"里拆开**

前两个设计证明了模型在偷懒，这一个回答"偷的是文本的懒还是视觉坏了"。作者做三组对照：（1）标准条件给完整图文；（2）把图像内容清空成白色画布、只留文本；（3）干脆只给文本不给图。逻辑很直接——如果纯文本也能产生高准确率，说明模型被强烈的文本先验主导；如果清空图像后准确率反而上升，说明真实的视觉内容不仅没帮忙、反而在破坏判断。实验里清空图像后守恒准确率冲到 85.7%（而非守恒只剩 14.3%），两个信号同时坐实：模型核心缺陷不是"不懂物理"，而是它无法从动态视觉里提取并维护物体的状态表征，于是只能退回到文本里"物体应当守恒"的先验上。

## 实验关键数据

### 主实验

| 模型性能维度 | 数值 | 说明 |
|-----------|------|------|
| VLM 准确率范围 | 20-69% | 112 个 VLM 分布 |
| 人类基准 | 98.35% | 6 名受试者 |
| 守恒-非守恒准确率相关性 | r = -0.510 | 强负相关 |
| 严格配对精度 | <10% (82/112 模型) | 仅 3 个超过随机 |

### 解离实验

| 实验条件 | 守恒准确率 | 非守恒准确率 | 解读 |
|---------|----------|-----------|------|
| 标准条件（7 帧） | ~60% | ~30% | 基线：守恒任务高估 |
| 清空图像（白色）| 85.7% | 14.3% | 文本先验强制"保持"答案 |
| 仅文本无图像 | 73.7% | 26.3% | 文本单独驱动偏见 |
| 16 帧（最高分辨率） | ~60% | ~30% | 时间分辨率无帮助 |
| CoT 提示 | 降低 | 恶化 | 强制逐步推理反而加重启发式依赖 |

### 关键发现
- 启发式反转——模型对非守恒对照低准确率（均值~30%）系统性倾向答"保持"。
- 时间分辨率无效——帧数从 3 增至 16 无显著改进（$F(4,444)=0.98, p=0.416$）。
- 模型规模无帮助——模型参数与守恒准确率无相关性（$R^2=0.019$）。
- 机制分析：Qwen2.5-VL-7B 在非守恒失败案例中高度确信答"相同"，注意力过度集中于首帧。

## 亮点与洞察
- **诊断性基准设计的巧妙性**：通过配对任务强制暴露启发式偏见——若单用守恒任务模型的"默认保持"偏见会掩盖真正推理缺陷。
- **文本-视觉解离的发现**：清空图像反而提升准确率深刻洞察 VLM 的文本和视觉编码器之间存在张力。
- **可复用 ConservationBench 设计**：四维度、帧可变、对照配对的框架可扩展到其他变换不变性任务。

## 局限与展望
- 情景简化性——受控实验室条件，未涵盖遮挡、可变形物体、嘈杂观测等。
- 机制分析初步——跨模型族群因果验证和干预实验尚缺。
- 下游任务影响未知——守恒推理缺陷是否损害具身任务（规划、工具使用）仍需实证。
- 改进：下一代模型应采用预测性、基于状态的视觉抽象（如潜在物体状态跟踪）而非纯静态语义特征。

## 相关工作与启发
- **vs MMMU/MMBench 等通用 VLM 基准**：宽泛感知和推理；ConservationBench 是专一诊断"变换不变表征"的微观基准。
- **vs PhysBench/BLINK 等物理基准**：覆盖多样化日常物理场景但仍嵌入复杂上下文；ConservationBench 通过控制非任务相关特征确保观察到的失败可直接归因。
- **vs 发展心理学启发**：借鉴 Piaget 守恒任务 50+ 年的认知科学文献。

## 评分
- 新颖性: ⭐⭐⭐⭐⭐  首次系统化基准测试 VLM 对守恒性的理解，配对设计巧妙暴露文本-视觉互相干扰机制。
- 实验充分度: ⭐⭐⭐⭐⭐  112 VLM + 23,040 试验 + 多角度因素操纵 + 人类基准 + 解离实验 + 机制分析。
- 写作质量: ⭐⭐⭐⭐⭐  逻辑清晰，从认知科学根据出发。
- 价值: ⭐⭐⭐⭐⭐  对具身 AI 和 VLM 部署有直接警示意义。

<!-- RELATED:START -->

<div class="related-papers" markdown="1">

## 相关论文

- [\[ICML 2026\] Neutral-Reference Prompting for Vision-Language Models](neutral-reference_prompting_for_vision-language_models.md)
- [\[ICML 2026\] Circle-RoPE: Cone-like Decoupled Rotary Positional Embedding for Vision-Language Models](circle-rope_cone-like_decoupled_rotary_positional_embedding_for_large_vision-lan.md)
- [\[ICML 2026\] Jailbreaking Vision-Language Models Through the Visual Modality](jailbreaking_vision-language_models_through_the_visual_modality.md)
- [\[ICML 2026\] Large Vision-Language Models Get Lost in Attention](large_vision-language_models_get_lost_in_attention.md)
- [\[CVPR 2026\] SIMPACT: Simulation-Enabled Action Planning using Vision-Language Models](../../CVPR2026/multimodal_vlm/simpact_simulation-enabled_action_planning_using_vision-language_models.md)

</div>

<!-- RELATED:END -->
