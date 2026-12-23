---
title: >-
  [论文解读] BLINK-Twice: You See But Do You Observe? A Reasoning Benchmark on Visual Perception
description: >-
  [NeurIPS 2025][LLM评测][视觉推理] 提出视觉中心推理 benchmark BLINK-Twice（345 张视觉挑战图 + 103 个对抗样本 + 896 个 VQA + 1725 个推理步骤标注），通过 7 类视觉错觉场景评估 MLLM "看到但未观察到"的推理能力，发现最强模型 Gemini-2.5 Pro 的 G-Acc 仅 26.9%，多轮图像观察和主动视觉交互是提升方向。
tags:
  - "NeurIPS 2025"
  - "LLM评测"
  - "视觉推理"
  - "VLM评估"
  - "感知vs推理"
  - "自然对抗样本"
  - "推理链评估"
  - "benchmark"
---

[![在线阅读](https://img.shields.io/badge/%E5%9C%A8%E7%BA%BF%E9%98%85%E8%AF%BB-papernotes.org-1f6feb?style=flat-square&logo=readthedocs&logoColor=white)](https://papernotes.org/NeurIPS2025/llm_evaluation/blink-twice_you_see_but_do_you_observe_a_reasoning_benchmark_on_visual_perceptio/)  
📖 在 [papernotes.org](https://papernotes.org/NeurIPS2025/llm_evaluation/blink-twice_you_see_but_do_you_observe_a_reasoning_benchmark_on_visual_perceptio/) 阅读本文：支持目录导航、公式/图表渲染与全站搜索。

# BLINK-Twice: You See But Do You Observe? A Reasoning Benchmark on Visual Perception

**会议**: NeurIPS 2025  
**arXiv**: [2510.09361](https://arxiv.org/abs/2510.09361)  
**代码**: [GitHub](https://github.com/PicoTrex/BLINK-Twice)  
**领域**: LLM评测  
**关键词**: 视觉推理, VLM评估, 感知vs推理, 自然对抗样本, 推理链评估, benchmark  
**网页版**: [https://papernotes.org/NeurIPS2025/llm_evaluation/blink-twice_you_see_but_do_you_observe_a_reasoning_benchmark_on_visual_perceptio/](https://papernotes.org/NeurIPS2025/llm_evaluation/blink-twice_you_see_but_do_you_observe_a_reasoning_benchmark_on_visual_perceptio/)  

## 一句话总结
提出视觉中心推理 benchmark BLINK-Twice（345 张视觉挑战图 + 103 个对抗样本 + 896 个 VQA + 1725 个推理步骤标注），通过 7 类视觉错觉场景评估 MLLM "看到但未观察到"的推理能力，发现最强模型 Gemini-2.5 Pro 的 G-Acc 仅 26.9%，多轮图像观察和主动视觉交互是提升方向。

## 研究背景与动机
**领域现状**：MLLM 在 VQA、图像理解等任务上快速进步，推理增强模型（o1, DeepSeek-R1, QVQ）引入 CoT 机制。

**现有痛点**：现有推理 benchmark（MMMU, MathVista, OlympiadBench）以文本知识和数学推理为中心，视觉输入只是辅助——甚至可以被文本替代。它们测的是语言模型的知识和逻辑推理，而非基于视觉内容的推理。

**核心矛盾**：模型能"看到"（感知）但不能"观察"（推理）——在需要从视觉细节中推断真实情况的场景（如视觉错觉、强迫透视、遮挡误判）中大幅掉分。

**本文目标**：设计一个以视觉内容为核心的推理 benchmark，确保答案必须来自图像内容而非先验知识。

**切入角度**：利用视觉错觉等天然欺骗性图像——这些图像需要模型先识别误导，再从细节中推理出真实情况，完美体现"看到 ≠ 理解"。

**核心 idea**：用 7 类视觉挑战图 + 自然对抗样本 + 推理链标注，构建从"See"到"Observe"的视觉推理评估。

## 方法详解

### 整体框架
三大组件：(1) 7 类视觉挑战图像（测试视觉推理能力）；(2) 自然对抗图像对（视觉相似但语义相反，强制依赖视觉内容）；(3) 推理步骤标注（评估推理过程质量，不仅看最终答案）。

### 关键设计

1. **7 类视觉挑战分类**:

    - Visual Misleading：颜色/形状巧合导致物体误识别（如管道口的天鹅头被误认为水花）
    - Visual Dislocation：前景/背景空间巧合（如人站在树前看起来有夸张"爆炸头"）
    - Art Illusion：平面绘画/景观模拟 3D 效果
    - Visual Occlusion：部分遮挡导致身份/结构误判
    - Forced Perspective：相机角度造成大小扭曲
    - Physical Illusion：折射/反射等物理现象的视觉扭曲
    - Motion Illusion：静态图捕捉高速运动产生的运动错觉
    - 设计动机：每类对应不同的视觉误感知机制，要求模型识别误导性外观并推理真实情况

2. **自然对抗样本生成**:

    - 功能：用 GPT-4o 的图像编辑能力生成语义相反但视觉相似的对抗图像
    - 核心思路：原始问题答案为"No"的图 → 指导 GPT-4o 编辑使答案变为"Yes" → 手动筛选保证质量
    - 设计动机：同一问题在原图和对抗图上答案相反，迫使模型真正分析图像而非靠常识猜测
    - 最终保留 103 个高质量对抗样本

3. **推理链标注与评分**:

    - 功能：标注 5 步推理链（初始感知 → 识别误导 → 详细视觉线索 → 真实情况 → 最终答案）
    - CoT-Score：评估推理过程质量，基于两个关键评分点——"详细视觉线索"和"真实情况"的识别
    - 设计动机：即使答案正确也可能是猜对的，只有推理过程正确才说明真正理解

### 评估指标
- Q-Acc：任一问题正确率
- I-Acc：同一图像两个问题都正确（更严格）
- G-Acc：一组 4 个问题（含对抗图）全部正确（最严格）
- CoT-Score：推理链质量评分 [0,1]

## 实验关键数据

### 主实验（20 个 MLLM 评估）

| 模型 | Q-Acc | I-Acc | G-Acc | CoT-Score |
|------|-------|-------|-------|-----------|
| **Gemini-2.5 Pro** ✩ | **0.667** | **0.470** | **0.269** | 0.584 |
| o1 ✩ | 0.608 | 0.392 | 0.186 | – |
| GPT-4o | 0.571 | 0.351 | 0.198 | **0.601** |
| QVQ-72B ✩ | 0.575 | 0.336 | 0.067 | 0.438 |
| Qwen-2.5-VL-32B ✩ | 0.578 | 0.353 | 0.158 | 0.328 |
| Qwen-2.5-VL-72B | 0.520 | 0.261 | 0.152 | 0.360 |
| InternVL2-8B | 0.478 | 0.194 | 0.083 | 0.194 |

### 消融实验

| 分析维度 | 关键发现 | 说明 |
|----------|---------|------|
| CoT 推理增强 | QVQ > Qwen2-VL-72B (+15%), Claude-3.7-Thinking > Claude-3.7 (+20%) | CoT 显著改善视觉推理 |
| 推理链效率 | QVQ 平均 950+ tokens，标准答案 <100 tokens | 大量冗余/自我矛盾推理 |
| 多轮对话 | 弱模型（Gemini-2.0-flash-thinking）提升显著 | 重复观察图像改善感知 |
| 强模型多轮 | GPT-4o, QwenVL2.5-72B 提升有限 | 已有较强视觉基础 |
| MM-Eureka | 几乎无提升 | 数学推理增强不迁移到视觉推理 |

### 关键发现
- **最强模型 G-Acc 仅 27%**：Gemini-2.5 Pro 是最好的但在最严格指标上仍远不够
- **CoT-Score 常低于答案准确率**：说明部分正确答案是猜对而非真正推理
- **推理模型常过度推理**：QVQ 的自我矛盾机制虽提升准确率但生成大量冗余 token
- **o3 的主动视觉推理是新范式**：通过动态裁剪和变换图像区域进行多步视觉推理，而非单次感知后纯文本推理

## 亮点与洞察
- **"看到 ≠ 观察到"的实证**：通过精心设计的视觉错觉和对抗样本，量化了 MLLM 在感知和推理之间的巨大鸿沟。这对 MLLM 能力评估有方法论意义。
- **推理过程评估**：不只看答案，用标注的推理链评估推理质量，揭示了"瞎猜对 vs 真理解"的区别。
- **多模态推理的新方向**：数据表明纯文本空间的 CoT 不够，需要多轮图像观察和主动视觉交互（如 o3 的动态裁剪）。这指向了下一代 MLLM 的设计方向。

## 局限与展望
- 数据集较小（345 基础图像），可能不覆盖所有视觉推理场景
- 对抗样本由 GPT-4o 编辑生成，可能引入编辑痕迹（给模型额外线索）
- 7 类视觉挑战偏向"光学错觉"场景，日常视觉推理（如因果关系、物理直觉）未涵盖
- CoT-Score 依赖 GPT-4o 评分，可能存在评估偏见

## 相关工作与启发
- **vs BLINK (Fu et al., 2024)**：BLINK 关注基础感知（"See and Get"），BLINK-Twice 在此基础上要求推理（"See then Observe"）
- **vs NaturalBench (2024)**：NaturalBench 用 CLIP 筛选对抗样本，本文用 GPT-4o 编辑更精细可控
- **vs MMMU/MathVista**：它们的视觉输入可被文本替代，本文确保答案必须来自图像内容
- **vs MME-CoT**：MME-CoT 评估 CoT 能力但不以视觉为中心，本文专注视觉驱动推理

## 评分
- 新颖性: ⭐⭐⭐⭐ 视觉错觉 + 对抗样本 + 推理链评估的三合一设计，"See vs Observe"的框架有方法论价值
- 实验充分度: ⭐⭐⭐⭐ 20 个模型（含 8 个推理增强模型）的全面评估，含多轮对话和效率分析
- 写作质量: ⭐⭐⭐⭐⭐ Sherlock Holmes 的引用画龙点睛，叙事流畅，可视化丰富
- 价值: ⭐⭐⭐⭐ 揭示 MLLM 视觉推理短板，指出多模态主动推理的发展方向

<!-- RELATED:START -->

<div class="related-papers" markdown="1">

## 相关论文

- [\[ICLR 2026\] Can You Hear Me Now? A Benchmark for Long-Range Graph Propagation and Beyond](../../ICLR2026/llm_evaluation/can_you_hear_me_now_a_benchmark_for_long-range_graph_propagation_and_beyond.md)
- [\[ACL 2026\] DiningBench: A Hierarchical Multi-view Benchmark for Perception and Reasoning in the Dietary Domain](../../ACL2026/llm_evaluation/diningbench_a_hierarchical_multi-view_benchmark_for_perception_and_reasoning_in_.md)
- [\[ACL 2025\] CoV-Eval: Can You Really Trust Code Copilots? Evaluating Large Language Models from a Code Security Perspective](../../ACL2025/llm_evaluation/cov_eval_evaluating_llms_from_code_security_perspective.md)
- [\[ACL 2025\] PhysReason: A Comprehensive Benchmark towards Physics-Based Reasoning](../../ACL2025/llm_evaluation/physreason_a_comprehensive_benchmark_towards_physics-based_reasoning.md)
- [\[ICCV 2025\] 3DSRBench: A Comprehensive 3D Spatial Reasoning Benchmark](../../ICCV2025/llm_evaluation/3dsrbench_a_comprehensive_3d_spatial_reasoning_benchmark.md)

</div>

<!-- RELATED:END -->
