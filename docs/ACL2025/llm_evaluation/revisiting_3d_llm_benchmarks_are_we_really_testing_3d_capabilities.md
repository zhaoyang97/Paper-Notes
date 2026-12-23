---
title: >-
  [论文解读] Revisiting 3D LLM Benchmarks: Are We Really Testing 3D Capabilities?
description: >-
  [ACL 2025][LLM评测][3D LLM] 揭示了 3D LLM 评测中的"2D-Cheating"问题——将点云渲染为图像后，2D VLM 在部分基准上超越 3D SOTA，说明这些基准未能有效评估真正的 3D 理解能力，并据此提出了有效 3D 评测的设计原则。 3D LLM 的发展旨在让语言模型理解真实的 3D…
tags:
  - "ACL 2025"
  - "LLM评测"
  - "3D LLM"
  - "2D-Cheating"
  - "Benchmark Evaluation"
  - "点云"
  - "视觉语言"
---

[![在线阅读](https://img.shields.io/badge/%E5%9C%A8%E7%BA%BF%E9%98%85%E8%AF%BB-papernotes.org-1f6feb?style=flat-square&logo=readthedocs&logoColor=white)](https://papernotes.org/ACL2025/llm_evaluation/revisiting_3d_llm_benchmarks_are_we_really_testing_3d_capabilities/)  
📖 在 [papernotes.org](https://papernotes.org/ACL2025/llm_evaluation/revisiting_3d_llm_benchmarks_are_we_really_testing_3d_capabilities/) 阅读本文：支持目录导航、公式/图表渲染与全站搜索。

# Revisiting 3D LLM Benchmarks: Are We Really Testing 3D Capabilities?

**会议**: ACL 2025  
**arXiv**: [2502.08503](https://arxiv.org/abs/2502.08503)  
**代码**: [https://github.com/JiaheJin/VLM3D](https://github.com/JiaheJin/VLM3D)  
**领域**: LLM评测  
**关键词**: 3D LLM, 2D-Cheating, Benchmark Evaluation, Point Cloud, Vision-Language Model  
**网页版**: [https://papernotes.org/ACL2025/llm_evaluation/revisiting_3d_llm_benchmarks_are_we_really_testing_3d_capabilities/](https://papernotes.org/ACL2025/llm_evaluation/revisiting_3d_llm_benchmarks_are_we_really_testing_3d_capabilities/)  

## 一句话总结

揭示了 3D LLM 评测中的"2D-Cheating"问题——将点云渲染为图像后，2D VLM 在部分基准上超越 3D SOTA，说明这些基准未能有效评估真正的 3D 理解能力，并据此提出了有效 3D 评测的设计原则。

## 研究背景与动机

3D LLM 的发展旨在让语言模型理解真实的 3D 物理世界。然而，由于 3D 训练数据极度稀缺，大量方法依赖已有的 2D VLM 和 LLM 来为 3D 数据生成标注。这引发了一个根本性问题：**3D LLM 到底具备了哪些真正区别于 2D VLM 的能力？**

作者提出了"2D-Cheating"概念：如果把点云渲染成图像后，普通的 2D VLM 就能轻松解决某些"3D 任务"，那么这些任务实际上并没有在评估真正的 3D 能力。这个问题的存在意味着当前 3D LLM 基准可能给社区造成了虚假的进展感——一些看似优秀的 3D 模型可能只是在做 2D 就能完成的事情。

## 方法详解

### 整体框架

提出 VLM3D 流水线：点云渲染成图像 → 少样本增强查询 → 输入 VLM。通过在多个 3D LLM 基准上测试 VLM3D 的性能，与 3D SOTA 进行对比，识别哪些基准存在 2D-Cheating 问题。

### 关键设计

1. **视角选择策略（Viewpoint Selection）**: 视角是 2D 模型理解 3D 场景的关键瓶颈。作者假设 2D 模型的核心限制来自视角依赖性：(i) 视角外的盲区；(ii) 遮挡和重叠；(iii) 单一表面捕获缺乏多面几何。针对不同复杂度设计了三种策略：

    - **单视角（Single View）**: 物体用固定视角，场景用鸟瞰图（BEV），作为基础配置。
    - **多视角（Multi View）**: 从东南西北四个方向渲染图像并组合，理论上提供更完整的 3D 信息。
    - **Oracle 视角（Oracle View）**: 使用 Best-of-N 方法——从 5 个视角各采样 20 个回答，取平均分最高的视角作为 oracle。这种设计去除了"碰巧猜对"的随机性（通过多次采样取平均），探索 VLM 的性能上界。

2. **Human-Intuition-Selection（HIS）**: 计算相关物体的质心，用启发式算法选择最佳视角。这是一种更现实的视角选择方法，但实验表明其效果远不如 Best-of-N，原因包括复杂场景中直觉选角困难、遮挡问题、以及很多问题依赖常识而非 3D 细节。

3. **有效 3D 评测的设计原则**: 基于实验分析，提出四条原则：

    - 选择复杂点云（场景而非简单物体）
    - 任务应超越表面级信息，深入 3D 结构细节
    - 避免过于通用的问题，测试对当前 3D 输入的真正理解
    - 评估方法论：包含多种合理答案，使用 LLM 而非文本相似度指标

## 实验关键数据

### 主实验——物体点云基准

| 基准 | 指标 | 3D SOTA | VLM3D (GPT-4o) | 差值 |
|------|------|---------|----------------|------|
| 3D MM-Vet | LLM-eval | 43.2 | **58.1** | +14.9 |
| ObjaverseXL-LVIS Caption | BLEU-1 | 32.2 | **36.2** | +4.0 |
| ObjaverseXL-LVIS Caption | ROUGE-L | 35.5 | **36.8** | +1.3 |
| ObjaverseXL-LVIS Caption | CIDEr | 78.0 | **79.3** | +1.3 |

VLM 仅用单视角图像就全面超越 3D SOTA → 这些物体基准存在严重 2D-Cheating。

### 主实验——场景点云基准

| 基准 | 指标 | 3D Baseline | 3D SOTA | VLM3D 单视角 | VLM3D Oracle |
|------|------|-------------|---------|-------------|-------------|
| ScanQA | METEOR | 13.1 | 20.0 | 12.8 (-0.3) | 28.2 (+15.1) |
| ScanQA | CIDEr | 64.9 | 101.4 | 51.2 (-13.7) | 71.2 (+6.3) |
| SQA3D | EM | 47.2 | 52.6 | 42.2 (-5.0) | - |

场景基准下 VLM 单视角不如 3D 模型 → 这些基准能更好评估 3D 能力。

### 消融实验

| 配置 | 关键指标 | 说明 |
|------|----------|------|
| 单视角 vs 多视角 | CIDEr: 51.2 → 54.0 | 多视角仅带来微小提升 |
| 单视角 vs Oracle | CIDEr: 51.2 → 71.2 | Oracle 大幅超越 3D Baseline |
| HIS vs Best-of-N | HIS 远差于 BoN | 直觉选角在复杂场景中不可靠 |

### 原则验证

| 基准 | 通过率：点云选择 | 通过率：任务聚焦 | 通过率：三者全通过 |
|------|-----------------|-----------------|-------------------|
| 3D MM-Vet | 53.9% | 25.9% | 16.0% |
| ObjaverseXL-LVIS | 36.3% | 19.0% | 7.3% |
| ScanQA | 69.7% | 76.5% | 62.9% |
| SQA3D | 86.2% | 91.6% | 81.9% |

通过率低的基准（物体基准）正好是 VLM 超越 3D SOTA 的基准，验证了原则的有效性。

### 关键发现

1. **物体点云任务基本不需要 3D 表示**：VLM 仅靠渲染图像就能超越 3D SOTA，暴露了这些基准的无效性，原因在于物体结构简单且任务仅需表面信息。
2. **VLM 难以从多视角形成统一 3D 理解**：4 个视角的组合理论上包含了足够信息，但 VLM 实际只获得微小提升，说明当前 VLM 缺乏多视角融合能力。
3. **好视角可大幅提升 VLM 性能**：Oracle 视角使 VLM 超越 3D Baseline，但仍不及 3D SOTA，说明即使给最佳视角，VLM 在部分任务中仍有不足。
4. **很多 3D 问题实际靠常识回答**：HIS 失败的部分原因是很多题目不需要 3D 细节，用世界知识+随机视角反而得分更高。

## 亮点与洞察

- **"2D-Cheating"概念精准**：用简洁的概念捕获了 3D 评测中的核心问题，易于理解且有广泛影响力。
- **负面结果有价值**：揭示现有基准的不足比提出新基准同样重要，能帮助社区避免在无效方向上投入资源。
- **原则设计有操作性**：四条原则具体可执行，通过 LLM 自动评估通过率来量化验证，而非停留在定性讨论。
- **方法论的巧妙**：Oracle View 的 Best-of-N 设计通过多次采样取平均来控制随机性，既保证了上界估计的可靠性，又避免了过度乐观。

## 局限与展望

- 仅使用 GPT-4o 和 Qwen2-VL-72B 两个 VLM，不能完全代表所有 VLM 的能力。
- VLM 仅通过 few-shot 方式适配 3D 任务，而 3D LLM 在对应训练集上训练过，比较不完全公平。
- 点云渲染为图像本身会丢失信息（相比真实照片），可能低估了 VLM 的实际能力。
- 仅提出原则但未构建符合这些原则的新基准，这是最直接的后续工作。
- 对 2D-Cheating 的分析主要集中在 QA/Caption 任务，未涉及检测、分割等下游任务。

## 相关工作与启发

- 与 ScanQA、SQA3D 等 3D QA 基准的关系：本文不是提出新基准，而是反思现有基准的有效性。
- 启发 1：在任何"高维输入"领域（3D、视频等），都应检验低维代理（图像、帧采样）能否达到同等性能，以确保评测的有效性。
- 启发 2：3D LLM 社区需要更明确地解耦和分别评估 1D（语言）、2D（视觉）和 3D 能力。

## 评分

- **新颖性**: ⭐⭐⭐⭐⭐ — "2D-Cheating"概念新颖且影响深远，直击 3D LLM 评测的核心痛点。
- **实验充分度**: ⭐⭐⭐⭐ — 覆盖物体/场景基准、多种视角策略、定量原则验证，但 VLM 种类偏少。
- **写作质量**: ⭐⭐⭐⭐ — 概念清晰、论证逻辑严密，图表直观。
- **价值**: ⭐⭐⭐⭐⭐ — 对 3D LLM 社区的评测方法论有重要的纠偏作用，四条原则将影响未来基准设计。

<!-- RELATED:START -->

<div class="related-papers" markdown="1">

## 相关论文

- [\[ICCV 2025\] 3DSRBench: A Comprehensive 3D Spatial Reasoning Benchmark](../../ICCV2025/llm_evaluation/3dsrbench_a_comprehensive_3d_spatial_reasoning_benchmark.md)
- [\[ICCV 2025\] SketchSplat: 3D Edge Reconstruction via Differentiable Multi-view Sketch Splatting](../../ICCV2025/llm_evaluation/sketchsplat_3d_edge_reconstruction_via_differentiable_multi-view_sketch_splattin.md)
- [\[ACL 2025\] ELABORATION: A Comprehensive Benchmark on Human-LLM Competitive Programming](elaboration_competitive_programming.md)
- [\[ACL 2025\] ChatBench: From Static Benchmarks to Human-AI Evaluation](chatbench_from_static_benchmarks_to_human-ai_evaluation.md)
- [\[ACL 2025\] CoV-Eval: Can You Really Trust Code Copilots? Evaluating Large Language Models from a Code Security Perspective](cov_eval_evaluating_llms_from_code_security_perspective.md)

</div>

<!-- RELATED:END -->
