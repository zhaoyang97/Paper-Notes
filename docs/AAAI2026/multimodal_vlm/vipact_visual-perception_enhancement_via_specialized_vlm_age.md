---
title: >-
  [论文解读] VipAct: Visual-Perception Enhancement via Specialized VLM Agent Collaboration and Tool-use
description: >-
  [AAAI 2026][多模态VLM][VLM Agent] VipAct 提出了一个多Agent协作框架，通过编排器Agent（任务分析+规划+协调）、专用Agent（描述/比较/视觉提示解读）和视觉专家模型（深度估计/目标检测/分割等）三层协作，显著提升 VLM 在细粒度视觉感知任务上的表现，在 Blink 上从 63.74% (zero-shot GPT-4o) 提升到 73.79%。
tags:
  - "AAAI 2026"
  - "多模态VLM"
  - "VLM Agent"
  - "多Agent协作"
  - "工具使用"
  - "细粒度视觉感知"
  - "System-2推理"
---

[![在线阅读](https://img.shields.io/badge/%E5%9C%A8%E7%BA%BF%E9%98%85%E8%AF%BB-papernotes.org-1f6feb?style=flat-square&logo=readthedocs&logoColor=white)](https://papernotes.org/AAAI2026/multimodal_vlm/vipact_visual-perception_enhancement_via_specialized_vlm_age/)  
📖 在 [papernotes.org](https://papernotes.org/AAAI2026/multimodal_vlm/vipact_visual-perception_enhancement_via_specialized_vlm_age/) 阅读本文：支持目录导航、公式/图表渲染与全站搜索。

# VipAct: Visual-Perception Enhancement via Specialized VLM Agent Collaboration and Tool-use

**会议**: AAAI 2026  
**arXiv**: [2410.16400](https://arxiv.org/abs/2410.16400)  
**代码**: 无  
**领域**: 多模态VLM / Agent  
**关键词**: VLM Agent, 多Agent协作, 工具使用, 细粒度视觉感知, System-2推理  
**网页版**: [https://papernotes.org/AAAI2026/multimodal_vlm/vipact_visual-perception_enhancement_via_specialized_vlm_age/](https://papernotes.org/AAAI2026/multimodal_vlm/vipact_visual-perception_enhancement_via_specialized_vlm_age/)  

## 一句话总结
VipAct 提出了一个多Agent协作框架，通过编排器Agent（任务分析+规划+协调）、专用Agent（描述/比较/视觉提示解读）和视觉专家模型（深度估计/目标检测/分割等）三层协作，显著提升 VLM 在细粒度视觉感知任务上的表现，在 Blink 上从 63.74% (zero-shot GPT-4o) 提升到 73.79%。

## 研究背景与动机
**领域现状**：VLM（如 GPT-4o）在图文理解综合任务上表现出色，但在需要像素级精细分析的细粒度视觉感知任务（如线条交叉检测、物体边界判断、深度比较）上仍然困难重重——这些任务对人类来说很容易。

**现有痛点**：现有解决方案分两类——(1) 视觉编程方法（ViperGPT、VisProg）用 LLM 生成代码调用视觉工具，但依赖预定义工具集、不支持视觉提示和多图输入，泛化性差；(2) 文本提示方法（CoT、ToT）在文本任务有效，但在细粒度视觉感知上效果不一致，推理步骤常与视觉内容脱节。

**核心矛盾**：VLM 本身的视觉感知精度有限（缺乏像素级分析能力），但单纯调用外部工具又缺乏灵活性和全局推理能力。需要将 VLM 的推理规划能力和专用模型的精细感知能力有机结合。

**本文目标** 如何让 VLM 在保持灵活推理能力的同时，获得像素级的精细视觉感知？

**切入角度**：受 LLM Agent 领域多Agent协作的启发，将复杂视觉任务分解给不同角色的 Agent 和工具模型处理，编排器Agent负责整合证据和最终推理。

**核心 idea**：用多Agent协作（编排+专用Agent+视觉专家模型）增强 VLM 的 System-2 推理和细粒度视觉感知。

## 方法详解

### 整体框架
VipAct 由三层组件构成：(1) 编排器Agent（Orchestrator Agent）负责任务分析、规划、工具选择、证据汇总和最终推理；(2) 3个专用Agent处理子任务（图像描述、视觉提示解读、图像对比）；(3) 5个视觉专家模型提供像素级感知信息（深度估计、目标检测、分割、Visual Prompt检测、嵌入相似度）。整个流程基于迭代的思考-行动-观察循环。

### 关键设计

1. **编排器Agent（Orchestrator Agent）**:

    - 功能：接收图像和查询，分析任务需求，制定计划，选择合适的工具/Agent，汇总所有证据，推导最终答案
    - 核心思路：采用 ReAct 风格的迭代推理框架。关键创新是编排器Agent**直接接收图像输入**（而非仅文本查询），使其能根据视觉内容制定更精确的计划。编排器还具备冲突解决和事实核查能力，不盲目信任工具输出
    - 设计动机：与 ViperGPT 等纯文本规划方案相比，图像输入使编排器能识别需要关注的视觉特征并精确设置参数（如 focus），消融实验显示去掉图像输入后性能大幅下降（73.79→64.36）

2. **专用Agent（Specialized Agents）**:

    - 功能：通过 function calling 在独立环境中为编排器提供详细视觉分析
    - 三个专用Agent：(a) **Focused Image Captioning**——带可选 focus 参数的精细图像描述，如只描述"红色汽车和背景建筑"；(b) **Visual Prompt Description**——专门解读图像中的视觉标注（圆圈、箭头、边框等）及其指向的区域/物体；(c) **Focused Image Comparison**——多图精细对比分析，支持指定关注元素
    - 设计动机：核心洞察是多Agent协作能引出更详细的 System-2 推理——专用Agent在独立环境中专注分析视觉信息，不受格式指令等干扰，生成的 token 数量比单Agent方案多 80%。消融显示去掉多Agent后性能稳定下降

3. **视觉专家模型（Vision Expert Models）**:

    - 功能：提供 VLM 预训练数据中缺乏的像素级精细感知信息
    - 包含5个工具：Depth-Anything-V2（深度估计）、SAM（分割）、YOLOv8（目标检测）、Visual Prompt Detector（视觉标注定位）、CLIP（嵌入相似度）
    - 核心创新：返回**文本+处理后图像**双模态输出，处理后图像直接进入编排器Agent的后续推理循环——这是最早将视觉信息融入 Agent 推理工作流的框架之一
    - 设计动机：VLM 自身无法做深度估计、精确分割等像素级操作，需要专用模型补充

### 训练策略
VipAct 是无训练框架（training-free），仅依赖精心设计的 prompt 和已有模型的 API 调用。

## 实验关键数据

### 主实验 — Blink Benchmark (GPT-4o)

| 方法 | Similarity | Counting | Depth | Spatial | Average |
|------|-----------|----------|-------|---------|---------|
| Zero-shot | 65.44 | 50.83 | 64.52 | 79.92 | 63.74 |
| CoT | 63.70 | 65.00 | 73.39 | 82.52 | 65.85 |
| SoM | 63.70 | 43.33 | 68.55 | 76.22 | 60.13 |
| MM-ReAct | - | 30.00 | 0.81 | 63.64 | - |
| ViperGPT | - | 29.17 | 0.00 | 48.95 | - |
| **VipAct** | **81.48** | **70.00** | **90.80** | **86.70** | **73.79** |

### 消融实验 — Blink (GPT-4o, Average across tasks)

| 配置 | Depth | Multi-view | 说明 |
|------|-------|-----------|------|
| VipAct (Full) | 90.80 | 62.63 | 完整模型 |
| w/o Multi-agent | 75.00 | 48.87 | 去掉多Agent，性能明显下降 |
| w/o Visual Input | 69.35 | 48.12 | 去掉编排器图像输入，下降最大 |
| w/o Spec. Agents | 85.62 | 46.75 | 去掉专用Agent |
| w/o Vision Expert | 72.58 | 56.40 | 去掉视觉专家模型 |

### 关键发现
- VipAct 在 Blink 所有 10 个子任务上都超过所有 baseline，平均提升约 10 个百分点（63.74→73.79）
- 深度估计任务提升最显著（64.52→90.80），因为有 Depth-Anything-V2 专家模型补充
- SoM 视觉提示方法在大多数任务上反而降低 VLM 性能（63.74→60.13），因为覆盖的标注遮挡原始视觉信息
- 图像输入对编排器至关重要——仅用文本查询的旧范式性能大幅下降
- 错误分析显示 VLM 的核心瓶颈：细粒度空间推理（24%）、小物体感知失败（17%）、视觉提示区分困难（15%）

## 亮点与洞察
- **多Agent引出System-2推理**：多Agent协作使生成 token 数增加 80%+，推理更详细，这说明将问题分解给专门角色有助于 VLM 进行更深层次的思考
- **视觉信息回路**：专家模型输出处理后图像（如深度图）直接进入后续推理循环，形成"视觉→文本→（调用工具）→视觉→文本"的闭环，大多数 Agent 框架只用文本中间结果
- **focus参数设计**：允许编排器根据任务需求指定描述/比较的焦点，实现了灵活的注意力控制，这个思路可迁移到其他 Agent 框架

## 局限与展望
- 完全依赖闭源 VLM（GPT-4o/Gemini/Claude），开源 VLM 因指令遵循能力不足无法运行 VipAct
- 推理成本高——多 Agent 调用和多次 VLM API 调用，实际部署效率堪忧
- 视觉专家模型是固定的5个，新任务需要手动添加工具
- VLM 本身的视觉感知瓶颈（空间推理24%、小物体17%）无法被框架层面解决
- MMVP 上提升有限（68.0→70.7），说明在某些感知模式上工具辅助帮助有限

## 相关工作与启发
- **vs MM-ReAct**: 虽然也整合 VLM+工具，但 MM-ReAct 缺乏多Agent协作、不支持图像规划输入和多图输入，在 Blink 上几乎不可用
- **vs ViperGPT/VisProg**: 代码生成方式只依赖文本查询，不看图像，无法处理视觉提示和细粒度任务
- **vs 直接提示（CoT/ToT）**: 文本提示虽能引出推理但常与视觉脱节，VipAct 通过工具获取真实感知数据
- 启发：Agent 框架的价值不仅在于工具调用，更在于"分解任务+专注分析+证据汇总"的协作模式

## 评分
- 新颖性: ⭐⭐⭐⭐ 多Agent+视觉专家的组合在 VLM 感知任务上是较新的尝试，但架构本身不复杂
- 实验充分度: ⭐⭐⭐⭐⭐ 丰富的消融、错误分析、跨VLM验证、公平性分析
- 写作质量: ⭐⭐⭐⭐⭐ 结构清晰，分析深入，附录极其详尽
- 价值: ⭐⭐⭐⭐ 揭示了多Agent对VLM推理的增强作用，但依赖闭源API限制了实用性

<!-- RELATED:START -->

<div class="related-papers" markdown="1">

## 相关论文

- [\[ACL 2026\] AdaTooler-V: Adaptive Tool-Use for Images and Videos](../../ACL2026/multimodal_vlm/adatooler-v_adaptive_tool-use_for_images_and_videos.md)
- [\[AAAI 2026\] Zero-Reference Joint Low-Light Enhancement and Deblurring via Visual Autoregressive Modeling with VLM-Derived Modulation](zero-reference_joint_low-light_enhancement_and_deblurring_via_visual_autoregress.md)
- [\[AAAI 2026\] Empowering Semantic-Sensitive Underwater Image Enhancement with VLM](empowering_semantic-sensitive_underwater_image_enhancement_with_vlm.md)
- [\[ECCV 2024\] m&m's: A Benchmark to Evaluate Tool-Use for Multi-step Multi-modal Tasks](../../ECCV2024/multimodal_vlm/m_ampmaposs_a_benchmark_to_evaluate_tool-use_for_multi-step_multi-modal_tasks.md)
- [\[ICML 2026\] AgentHijack: Benchmarking Computer Use Agent Robustness to Common Environment Corruptions](../../ICML2026/multimodal_vlm/agenthijack_benchmarking_computer_use_agent_robustness_to_common_environment_cor.md)

</div>

<!-- RELATED:END -->
