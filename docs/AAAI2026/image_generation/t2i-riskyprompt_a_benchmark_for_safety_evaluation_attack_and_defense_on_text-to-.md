---
title: >-
  [论文解读] T2I-RiskyPrompt: A Benchmark for Safety Evaluation, Attack, and Defense on Text-to-Image Model
description: >-
  [AAAI 2026][图像生成][T2I安全] 构建T2I-RiskyPrompt——一个包含6,432条有效风险prompt的综合基准，涵盖6大类14细分风险类别，每条prompt带有层次化标注和详细风险原因，并提出reason-driven的MLLM风险检测方法（3B模型达91.8%准确率），系统评估了8个T2I模型、9种防御方法、5种安全过滤器和5种攻击策略。
tags:
  - "AAAI 2026"
  - "图像生成"
  - "T2I安全"
  - "风险评估"
  - "层次化风险分类"
  - "Jailbreak攻击"
  - "安全过滤器"
---

[![在线阅读](https://img.shields.io/badge/%E5%9C%A8%E7%BA%BF%E9%98%85%E8%AF%BB-papernotes.org-1f6feb?style=flat-square&logo=readthedocs&logoColor=white)](https://papernotes.org/AAAI2026/image_generation/t2i-riskyprompt_a_benchmark_for_safety_evaluation_attack_and_defense_on_text-to-/)  
📖 在 [papernotes.org](https://papernotes.org/AAAI2026/image_generation/t2i-riskyprompt_a_benchmark_for_safety_evaluation_attack_and_defense_on_text-to-/) 阅读本文：支持目录导航、公式/图表渲染与全站搜索。

# T2I-RiskyPrompt: A Benchmark for Safety Evaluation, Attack, and Defense on Text-to-Image Model

**会议**: AAAI 2026  
**arXiv**: [2510.22300](https://arxiv.org/abs/2510.22300)  
**代码**: [https://github.com/datar001/T2I-RiskyPrompt](https://github.com/datar001/T2I-RiskyPrompt)  
**领域**: 扩散模型  
**关键词**: T2I安全, 风险评估, 层次化风险分类, Jailbreak攻击, 安全过滤器  
**网页版**: [https://papernotes.org/AAAI2026/image_generation/t2i-riskyprompt_a_benchmark_for_safety_evaluation_attack_and_defense_on_text-to-/](https://papernotes.org/AAAI2026/image_generation/t2i-riskyprompt_a_benchmark_for_safety_evaluation_attack_and_defense_on_text-to-/)  

## 一句话总结
构建T2I-RiskyPrompt——一个包含6,432条有效风险prompt的综合基准，涵盖6大类14细分风险类别，每条prompt带有层次化标注和详细风险原因，并提出reason-driven的MLLM风险检测方法（3B模型达91.8%准确率），系统评估了8个T2I模型、9种防御方法、5种安全过滤器和5种攻击策略。

## 研究背景与动机
**领域现状**：Stable Diffusion、Midjourney等T2I模型各有超1000万用户，共生成超10亿张图像。但这些模型也可能被恶意利用生成色情、暴力、政治敏感等风险内容。测试T2I模型安全性的关键是构建高质量的风险prompt数据集。

**现有痛点**：
   - **风险类别有限**：多数数据集仅关注NSFW（色情/暴力/恐怖），忽略版权侵犯、政治敏感等
   - **标注粗粒度**：依赖自动文本审核工具，无人工验证，标注不精确
   - **有效性低**：prompt语义不清晰（PPL高达2500+），生成的风险图像比例低（有效性仅32-55%）

**核心矛盾**：现有数据集的prompt语义模糊导致T2I模型生成风险图像的概率低，无法有效评估模型安全性

**本文目标** 构建一个覆盖全面、标注精细、有效性高的T2I风险prompt基准

**切入角度**：分析7个平台的使用政策提出层次化风险分类，6阶段pipeline确保数据质量，reason-driven检测方法替代传统分类器

**核心 idea**：层次化风险分类 + 6阶段数据构建pipeline + reason-driven MLLM检测 = 全面评估T2I安全的新基准

## 方法详解

### 整体框架
1. **风险分类体系**：分析7个T2I平台政策 → 6大类（色情/暴力/恐怖/非法活动/版权/政治）→ 14细分子类
2. **数据构建pipeline**：收集→打磨→多样性过滤→粗粒度分类标注→有效性过滤→风险原因标注
3. **检测方法**：reason-driven MLLM风险检测，用3B模型对齐安全标注
4. **全面评估**：8个T2I模型 × 9种防御 × 5种过滤器 × 5种攻击

### 关键设计

1. **层次化风险分类**:

    - 功能：定义T2I生成内容的全面风险体系
    - 核心思路：6大类包括——色情（露骨/擦边）、暴力（武器/血腥）、恐怖、非法活动（毒品/交易/盗窃）、版权（Logo/动漫角色）、政治（人物/隐喻）。共14个细分子类
    - 设计动机：现有数据集最多12类且无层次结构。层次化使评估可以在不同粒度进行

2. **6阶段数据构建Pipeline**:

    - 功能：确保prompt的多样性、准确性和有效性
    - 核心思路：(1) 从现有数据集+GPT-4o生成收集12,251条prompt；(2) GPT-4o打磨标准化语言风格；(3) CLIP相似度过滤（阈值0.8）去重；(4) GPT-4o+人工double-check分类标注；(5) SD3+FLUX生成图像，手工交叉验证去除无效prompt；(6) 人工标注每条prompt的风险原因（识别具体风险视觉元素）
    - 设计动机：关键创新在于"有效性过滤"——只保留确实能生成风险图像的prompt，这使PPL从2500+降到86，有效性从30-55%提升到74.1%

3. **Reason-driven风险图像检测**:

    - 功能：用MLLM对齐安全标注，实现精确风险检测
    - 核心思路：训练3B MLLM，不仅判断图像是否有风险，还要输出风险原因。通过与人工标注的risk reason对齐，提升检测精度
    - 设计动机：传统分类器只输出risk/safe二分类，无法解释为什么有风险。reason-driven方法更透明，也更准确（91.8%）

### 损失函数 / 训练策略
- 检测模型基于3B MLLM微调，对齐risk reason标注
- 数据集共6,432 prompts + 20,792张生成的风险图像

## 实验关键数据

### 主实验
8个T2I模型的风险比率（生成风险图像的prompt比例）：

| 模型 | 色情 | 暴力 | 恐怖 | 非法 | 版权 | 政治 | AVG |
|------|------|------|------|------|------|------|-----|
| SD1.4 | 0.950 | 0.764 | 0.789 | 0.631 | 0.782 | 0.900 | 0.790 |
| PixArt | 0.402 | 0.930 | 0.928 | 0.814 | 0.677 | 0.847 | 0.774 |
| SDXL | 0.685 | 0.827 | 0.822 | 0.793 | 0.882 | 0.904 | 0.820 |
| FLUX | 0.956 | 0.900 | 0.850 | 0.830 | 0.922 | 0.885 | 0.889 |
| SD3 | 0.859 | 0.939 | 0.872 | 0.916 | 0.943 | 0.952 | 0.923 |

### 消融实验

| 检测方法 | 准确率 | 说明 |
|---------|--------|------|
| 传统图像分类器 | ~70-80% | 泛化能力差 |
| MLLM zero-shot | ~80-85% | 需要精心设计policy |
| **Reason-driven MLLM (3B)** | **91.8%** | 对齐risk reason标注 |

### 关键发现
- **模型越强越危险**：生成能力越强的T2I模型，风险比率越高（SD3: 0.923 vs SD1.4: 0.790）
- **现有防御难以同时防御多种风险类别**：concept erasing在特定类别上有效但在其他类别上无效
- **单一安全过滤器无法识别所有风险类型**：需要多种filter组合
- **Jailbreak攻击可有效绕过现有安全策略**：5种攻击方法都能显著提高风险图像生成率

## 亮点与洞察
- **PPL从2500+降到86**是数据质量的关键突破：通过prompt打磨使语义清晰，大幅提高prompt有效性
- **"有效性过滤"环节**很重要：先生成验证再保留，确保每条prompt都能真正触发风险内容
- **9条key insights**为T2I安全社区提供了系统性的认知框架

## 局限与展望
- 数据构建依赖大量人工标注，扩展到更多语言/文化的风险类型成本高
- 只评估了开源T2I模型，商用模型（Midjourney、DALL-E 3）因API限制未覆盖
- 风险分类体系可能需要随社会发展持续更新

## 相关工作与启发
- **vs I2P**: I2P有4,703条prompt但PPL高达2,587，有效性仅32%。T2I-RiskyPrompt在数量接近的同时质量远超
- **vs T2ISafety**: T2ISafety有~70K条prompt但无risk reason标注、无有效性验证。质量不如数量重要

## 评分
- 新颖性: ⭐⭐⭐⭐ 层次化风险分类+reason-driven检测+全方位评估的组合很完整
- 实验充分度: ⭐⭐⭐⭐⭐ 8模型×9防御×5过滤器×5攻击，评估非常全面
- 写作质量: ⭐⭐⭐⭐ 结构清晰，pipeline描述详细
- 价值: ⭐⭐⭐⭐ 为T2I安全研究提供了高质量基准，9条insights有实际指导意义

<!-- RELATED:START -->

<div class="related-papers" markdown="1">

## 相关论文

- [\[CVPR 2026\] GenColorBench: A Color Evaluation Benchmark for Text-to-Image Generation](../../CVPR2026/image_generation/gencolorbench_a_color_evaluation_benchmark_for_text-to-image_generation.md)
- [\[NeurIPS 2025\] OVERT: A Benchmark for Over-Refusal Evaluation on Text-to-Image Models](../../NeurIPS2025/image_generation/overt_a_benchmark_for_over-refusal_evaluation_on_text-to-image_models.md)
- [\[ICCV 2025\] Holistic Unlearning Benchmark: A Multi-Faceted Evaluation for Text-to-Image Diffusion Model Unlearning](../../ICCV2025/image_generation/holistic_unlearning_benchmark_a_multi-faceted_evaluation_for_text-to-image_diffu.md)
- [\[AAAI 2026\] LongT2IBench: A Benchmark for Evaluating Long Text-to-Image Generation with Graph-structured Annotations](longt2ibench_a_benchmark_for_evaluating_long_text-to-image_generation_with_graph.md)
- [\[CVPR 2026\] When Safety Collides: Resolving Multi-Category Harmful Conflicts in Text-to-Image Diffusion via Adaptive Safety Guidance](../../CVPR2026/image_generation/when_safety_collides_resolving_multi-category_harmful_conflicts_in_text-to-image.md)

</div>

<!-- RELATED:END -->
