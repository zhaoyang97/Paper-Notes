---
title: >-
  [论文解读] MathVerse: Does Your Multi-modal LLM Truly See the Diagrams in Visual Math Problems?
description: >-
  [ECCV 2024][多模态VLM][视觉数学推理] 提出MathVerse——一个包含2612道视觉数学题目（转化为6个版本共15K测试样本）的多模态数学推理评测基准，通过系统性地调控文本与图像中的信息分配来检验MLLM是否真正"看懂"了数学图表，并提出CoT评估策略进行细粒度推理过程评分，揭示了大多数MLLM严重依赖文本而非视觉图表进行数学推理。
tags:
  - "ECCV 2024"
  - "多模态VLM"
  - "视觉数学推理"
  - "多模态评测基准"
  - "图表理解"
  - "CoT评估"
  - "文本冗余"
---

[![在线阅读](https://img.shields.io/badge/%E5%9C%A8%E7%BA%BF%E9%98%85%E8%AF%BB-papernotes.org-1f6feb?style=flat-square&logo=readthedocs&logoColor=white)](https://papernotes.org/ECCV2024/multimodal_vlm/mathverse_does_your_multi-modal_llm_truly_see_the_diagrams_in_visual_math_proble/)  
📖 在 [papernotes.org](https://papernotes.org/ECCV2024/multimodal_vlm/mathverse_does_your_multi-modal_llm_truly_see_the_diagrams_in_visual_math_proble/) 阅读本文：支持目录导航、公式/图表渲染与全站搜索。

# MathVerse: Does Your Multi-modal LLM Truly See the Diagrams in Visual Math Problems?

**会议**: ECCV 2024  
**arXiv**: [2403.14624](https://arxiv.org/abs/2403.14624)  
**代码**: [Project Page](https://mathverse-cuhk.github.io)  
**领域**: 多模态VLM  
**关键词**: 视觉数学推理, 多模态评测基准, 图表理解, CoT评估, 文本冗余  
**网页版**: [https://papernotes.org/ECCV2024/multimodal_vlm/mathverse_does_your_multi-modal_llm_truly_see_the_diagrams_in_visual_math_proble/](https://papernotes.org/ECCV2024/multimodal_vlm/mathverse_does_your_multi-modal_llm_truly_see_the_diagrams_in_visual_math_proble/)  

## 一句话总结

提出MathVerse——一个包含2612道视觉数学题目（转化为6个版本共15K测试样本）的多模态数学推理评测基准，通过系统性地调控文本与图像中的信息分配来检验MLLM是否真正"看懂"了数学图表，并提出CoT评估策略进行细粒度推理过程评分，揭示了大多数MLLM严重依赖文本而非视觉图表进行数学推理。

## 研究背景与动机

**领域现状**：MLLMs在视觉理解方面取得了显著进展，解决包含图表的数学问题被视为衡量多模态逻辑推理能力的关键指标。已有基准如GeoQA、MathVista和MMMU覆盖了几何、函数、统计等多种题型。

**现有痛点**：通过深入分析，作者发现现有数学基准存在三大核心问题：
   - (a) **文本冗余**：题目文本中包含大量与图表重复的信息（如"三角形ABC中AB与CD相交于点E"——这些信息其实从图中就能看出），使得MLLM可以"不看图"就答题
   - (b) **评估粗糙**：仅判断最终答案对错，忽略中间推理过程的质量差异
   - (c) **不够专业**：MathVista包含大量非数学推理任务（19/28），MMMU的大学水平题目过于依赖领域知识

**核心矛盾**：现有基准可能让MLLM"作弊"——通过阅读冗余文本而非理解图表来解题。实验证实：去掉冗余文本后大多数MLLM准确率暴跌，甚至低于完全不看图的成绩。

**本文要解决的问题**：如何公平、全面地评估MLLM是否真正理解视觉数学图表？

**切入角度**：将题目文本按重要性分为三类信息（描述性信息DI、隐含属性IP、核心条件EC），系统性地将文本信息逐步转移到视觉图表中，生成6个版本的测试题来逐步挑战MLLM的视觉理解能力。

**核心idea**：通过多版本问题变换探测MLLM在不同文本-视觉信息配比下的表现，从而量化其真正的图表理解能力。

## 方法详解

### 整体框架

原始数学题 → 人工标注三类文本信息(DI/IP/EC) → 生成6个版本(Text-dominant到Vision-only) → MLLMs作答 → CoT评估策略(Key-step Extraction + Multi-step Scoring) → 细粒度评分与错误分析

### 关键设计

1. **三类文本信息分类体系**:

    - 功能：将数学题的文本内容按对解题的重要性分为三个层次
    - 核心思路：
        - **描述性信息（DI）**：图表中直接可观察的内容，如"三角形ABC"、"函数f(x)的图像"——本质上与图表冗余
        - **隐含属性（IP）**：需要更高视觉感知但不需数学知识就能从图中识别的信息，如平行、垂直、相似关系
        - **核心条件（EC）**：具体的数值或代数表达式，如"角A=45°"、"BC=6"，这些无法从图表中推导
    - 设计动机：这种分类让我们能系统性地控制"文本给多少信息，图需要多少理解"，从而精确测量MLLM的视觉理解能力

2. **六版本问题变换策略**:

    - 功能：将每道题目转化为6个版本，形成从文本主导到纯视觉的连续谱
    - 核心思路：
        - **Text-dominant**：完整文本(DI+IP+EC) + 图表（基线）
        - **Text-lite**：去掉DI(IP+EC) + 图表（需从图中获取基本信息）
        - **Text-only**：完整文本 + 无图表（检验不看图能答多少）
        - **Vision-intensive**：仅EC + 图表（需从图中识别空间关系）
        - **Vision-dominant**：仅IP文本 + 图表标注EC（需从图中读取数值）
        - **Vision-only**：无文本 + 所有信息渲染到图表中（终极视觉挑战）
    - 设计动机：通过比较各版本表现差异，可以精确定位模型在哪个层次的视觉理解上失败

3. **CoT评估策略（Chain-of-Thought Evaluation）**:

    - 功能：对MLLM的推理过程进行逐步评分，而非简单判断最终答案对错
    - 核心思路：分两步进行——
        - **关键步骤提取**：用GPT-4（纯文本版）从MLLM输出中提取N个关键推理步骤 $[s_1, s_2, \ldots, s_N]$，故意不输入原始题目和答案以避免GPT-4自身的解题偏差
        - **多步骤评分**：用GPT-4V（多模态版）结合原题、图表和标准答案对每个步骤打分，最终得分为：
    $\text{Score}_{\text{final}} = \alpha \cdot \frac{1}{N}\sum_{i=1}^{N}\text{Score}(s_i) + (1-\alpha) \cdot \text{Score}(s_A)$
      其中 $\alpha=0.7$ 强调推理过程的重要性
    - 设计动机：传统True/False评估无法区分"推理正确但计算错误"和"完全瞎猜"的差异，CoT评估能揭示MLLM真实的推理能力

### 损失函数 / 训练策略

MathVerse是评测基准而非训练方法，不涉及损失函数。所有实验在零样本设置下进行，使用CoT提示技术鼓励MLLM展示完整推理步骤。

## 实验关键数据

### 主实验（六版本对比，CoT-E评分）

| 模型 | 全部 | Text-dominant | Text-lite | Text-only | Vision-intensive | Vision-dominant | Vision-only |
|------|------|--------------|-----------|-----------|-----------------|----------------|-------------|
| GPT-4V | 54.4 | 63.1 | 56.6 | 60.3 | 51.4 | 50.8 | 50.3 |
| Qwen-VL-Max | 37.2 | 42.8 | 37.7 | **47.9**(!) | 33.6 | 35.9 | 35.9 |
| Gemini-Pro | 35.3 | 39.8 | 34.7 | **44.5**(!) | 32.0 | 36.8 | 33.3 |
| InternLM-XC2 | 25.9 | 36.9 | 28.3 | **42.5**(!) | 20.1 | 24.4 | 19.8 |
| SPHINX-MoE | 22.8 | 33.3 | 21.9 | **40.7**(!) | 21.1 | 19.6 | 18.3 |
| 人类 | 64.9 | 71.2 | 70.9 | 41.7 | 61.4 | 68.3 | 66.7 |

**注**: (!) 标记表示Text-only版本（不看图）反而高于看图版本，暴露了模型不理解图表的问题。

### 消融实验（GPT-4V错误类型分析）

| 错误类型 | Text-dominant | Text-lite | Vision-intensive | Vision-dominant | Vision-only |
|---------|--------------|-----------|-----------------|----------------|-------------|
| 视觉感知错误 | 占比最高 | 占比增加 | 显著增加 | 显著增加 | 最高 |
| 推理错误 | 较高 | 较高 | 较高 | 较高 | 较高 |
| 计算错误 | 中等 | 中等 | 中等 | 中等 | 中等 |
| 知识错误 | 最低 | 最低 | 最低 | 最低 | 最低 |

### 关键发现

- **MLLM更依赖文本描述而非图表**：Qwen-VL-Max、InternLM-XC2等模型在Text-only（不看图）时成绩反而比看图高5%以上！说明视觉编码器不仅没帮忙，反而干扰了推理
- **GPT-4V和ShareGPT4V相对更好**：它们看图后成绩优于不看图，表明视觉编码有正面贡献
- **CoT评估与传统评估差异巨大**：GPT-4V的CoT-E比Acc高16.1%，说明很多推理步骤正确但最终答案错误，传统评估严重低估了模型能力
- **视觉感知错误是最大瓶颈**：随着从Text-dominant到Vision-only推进，视觉感知错误比例持续上升
- **数学训练确实有效**：SPHINX-MoE和InternLM-XC2包含数学专项训练数据，表现领先其他开源模型
- **纯文本LLM（GPT-4）在Text版本上能超过大多数MLLM**：进一步证明MLLM的视觉理解是短板

## 亮点与洞察

- **文本冗余分析是极深刻的insight**：揭示了现有基准可能"虚高"的问题——MLLM的多模态数学推理能力可能被严重高估
- **六版本渐进式评测设计非常精巧**：从Text-dominant到Vision-only形成连续谱，能精确定位模型在哪个层次的视觉理解上失败
- **CoT评估策略的两阶段设计很聪明**：提取阶段故意不给原题避免GPT-4偏差，评分阶段再引入全部信息确保准确性
- **"不看图反而更准"这一发现震撼且有启发性**：说明当前MLLM的视觉编码器对数学图表的编码本身就是噪声源
- **实验设计可迁移**：多版本信息控制+细粒度CoT评估的范式可推广到其他需要精确视觉理解的领域

## 局限与展望

- 仅覆盖平面几何、立体几何、函数三个数学领域，统计、概率、离散数学等未涉及
- 问题主要集中在高中水平，未测试更高阶数学推理能力
- CoT评估依赖GPT-4/4V，评估成本高且可能有自身偏差
- 未涉及多图推理或需要画辅助线等更复杂的数学问题
- 数据集构建依赖人工标注文本分类和图表修改，扩展成本较高
- 可以进一步探索如何训练更好的"数学视觉编码器"

## 相关工作与启发

- **vs MathVista [Lu et al.]**: MathVista包含大量非数学任务(19/28)，且存在严重文本冗余问题；MathVerse专注数学推理且系统性消除冗余
- **vs MMMU [Yue et al.]**: MMMU的大学水平题目过于依赖专业领域知识，可能限制MLLM展示推理能力；MathVerse聚焦高中水平以纯粹测试推理
- **vs GeoQA [Chen et al.]**: GeoQA仅覆盖几何文字题；MathVerse扩展到立体几何和函数，且提供多版本评测
- **vs 传统Acc评估**: 传统评估无法区分"推理正确结果错"和"纯猜测"；CoT评估提供了更公平的细粒度度量

## 评分

- 新颖性: ⭐⭐⭐⭐⭐ 文本冗余问题的发现和六版本渐进评测设计极具原创性，开创了新的评测范式
- 实验充分度: ⭐⭐⭐⭐⭐ 覆盖闭源和开源MLLM共13+个模型，六版本×十二子领域的全面评测，错误类型精细分析
- 写作质量: ⭐⭐⭐⭐⭐ 问题引入层层递进，图表设计直观美观，实验分析深入有条理
- 价值: ⭐⭐⭐⭐⭐ 揭示了MLLM视觉数学推理的核心瓶颈——视觉感知而非推理，为后续研究指明方向

<!-- RELATED:START -->

<div class="related-papers" markdown="1">

## 相关论文

- [\[ECCV 2024\] MMBench: Is Your Multi-modal Model an All-Around Player?](mmbench_is_your_multi-modal_model_an_all-around_player.md)
- [\[ECCV 2024\] m&m's: A Benchmark to Evaluate Tool-Use for Multi-step Multi-modal Tasks](m_ampmaposs_a_benchmark_to_evaluate_tool-use_for_multi-step_multi-modal_tasks.md)
- [\[ECCV 2024\] BLINK: Multimodal Large Language Models Can See but Not Perceive](blink_multimodal_large_language_models_can_see_but_not_perceive.md)
- [\[CVPR 2026\] ROSE: Rotate Your Large Language Model to See](../../CVPR2026/multimodal_vlm/rose_rotate_your_large_language_model_to_see.md)
- [\[ECCV 2024\] ShareGPT4V: Improving Large Multi-Modal Models with Better Captions](sharegpt4v_improving_large_multi-modal_models_with_better_captions.md)

</div>

<!-- RELATED:END -->
