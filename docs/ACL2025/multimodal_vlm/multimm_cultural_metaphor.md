---
title: >-
  [论文解读] MultiMM: Cultural Bias Matters — Cross-Cultural Benchmark for Multimodal Metaphors
description: >-
  [ACL 2025][多模态VLM][多模态隐喻] 提出MultiMM——首个跨文化多模态隐喻数据集，包含8461个中英文广告图文对及细粒度标注，并设计SEMD模型融合情感特征增强隐喻检测。 领域现状： 隐喻在通信中普遍存在，约三分之一的句子包含隐喻。多模态隐喻比单模态更具表现力，但现有数据集主要来自西方文化背景…
tags:
  - "ACL 2025"
  - "多模态VLM"
  - "多模态隐喻"
  - "文化偏见"
  - "跨文化"
  - "情感分析"
  - "隐喻检测"
---

[![在线阅读](https://img.shields.io/badge/%E5%9C%A8%E7%BA%BF%E9%98%85%E8%AF%BB-papernotes.org-1f6feb?style=flat-square&logo=readthedocs&logoColor=white)](https://papernotes.org/ACL2025/multimodal_vlm/multimm_cultural_metaphor/)  
📖 在 [papernotes.org](https://papernotes.org/ACL2025/multimodal_vlm/multimm_cultural_metaphor/) 阅读本文：支持目录导航、公式/图表渲染与全站搜索。

# MultiMM: Cultural Bias Matters — Cross-Cultural Benchmark for Multimodal Metaphors

**会议**: ACL 2025  
**arXiv**: [2506.06987](https://arxiv.org/abs/2506.06987)  
**代码**: [GitHub](https://github.com/DUTIR-YSQ/MultiMM)  
**领域**: 多模态VLM  
**关键词**: 多模态隐喻, 文化偏见, 跨文化, 情感分析, 隐喻检测  
**网页版**: [https://papernotes.org/ACL2025/multimodal_vlm/multimm_cultural_metaphor/](https://papernotes.org/ACL2025/multimodal_vlm/multimm_cultural_metaphor/)  

## 一句话总结

提出MultiMM——首个跨文化多模态隐喻数据集，包含8461个中英文广告图文对及细粒度标注，并设计SEMD模型融合情感特征增强隐喻检测。

## 研究背景与动机

**领域现状**: 隐喻在通信中普遍存在，约三分之一的句子包含隐喻。多模态隐喻比单模态更具表现力，但现有数据集主要来自西方文化背景。

**现有痛点**: 训练数据的文化偏倚导致模型性能被高估，且在非西方文化场景中表现不佳。跨文化多模态隐喻研究缺乏基准数据集。

**核心矛盾**: 隐喻的概念映射虽具有普遍性，但具体的语言和视觉表达高度依赖文化背景（如"恐龙"在英文中指"过时"，在中文中指"丑陋"）。

**本文目标**: 构建首个跨文化多模态隐喻数据集，揭示文化偏见对隐喻处理的影响。

**切入角度**: 从中英文广告收集图文对，标注隐喻出现、源域/目标域关系、情感类别三个维度。

**核心 idea**: 文化偏见对多模态隐喻处理的影响被严重低估，情感信息可作为跨文化隐喻理解的桥梁。

## 方法详解

### 整体框架

构建8461个中英文广告图文对数据集（中文4397、英文4064），设计三分支SEMD模型：ViT提取图像特征、BERT提取文本特征、情感分析提取情感特征，级联融合后分类。

### 关键设计

1. **数据收集与标注**: 中文样本通过百度搜索收集，英文样本来自公开广告数据集。标注模型包含：隐喻出现（字面/隐喻）、源域/目标域词汇、情感类别（正/中/负）。8名专家标注，Fleiss' κ=0.73（隐喻）、0.82（情感）。
2. **SEMD模型**: 三分支架构——ViT编码图像、mBERT编码文本、情感分析模块提取情感特征（NRCLex情感+VADER情感分数），通过concat融合和前馈网络得到最终预测。
3. **跨文化分析**: 分析中英文广告中源域词汇分布的文化差异——英文偏爱狮/鹰（力量自由），中文偏爱龙/熊猫（权力国家自豪感）。同一源域在不同文化中可能表达不同情感。

### 评估策略

在隐喻检测和情感分析两个任务上评估，报告Accuracy、Macro Precision和Macro F1。对比18个基线模型（文本8个、视觉3个、多模态7个）。

## 实验关键数据

### 主实验（隐喻检测 F1%）

| 模型 | 英文 | 中文 |
|------|------|------|
| mBERT（文本） | 64.00 | 65.52 |
| ViT（图像） | 71.67 | 69.04 |
| CMGCN（多模态） | 79.04 | 74.91 |
| GPT-4o（多模态LLM） | 64.00 | 67.00 |
| LLaVA | 73.31 | 69.84 |
| Qwen2.5-VL-72B | 59.12 | 67.66 |
| **SEMD（本文）** | **80.16** | **77.79** |

### 消融实验（融合方法 + 情感特征）

| 情感特征 | 融合方法 | 英文 F1% | 中文 F1% |
|---------|---------|---------|---------|
| 无 | concat | 78.64 | 74.84 |
| 有 | add | 77.76 | 74.37 |
| 有 | max | 78.59 | 74.37 |
| 有 | concat | **80.88** | **77.39** |

### 关键发现

- 视觉模态通常优于文本模态，说明广告图像中蕴含丰富隐喻特征
- 多模态模型显著优于单模态，但GPT-4o等大型多模态LLM反而表现不佳
- 隐喻内容中正面情感占主导（英文74.75%、中文56.42%），英文广告情感更极端
- 翻译后的隐喻检测性能下降，证实文化背景对隐喻理解的重要性

## 亮点与洞察

- 首个跨文化多模态隐喻数据集，填补了东方文化在隐喻研究中的空白
- 发现情感作为跨文化通用特征可有效增强隐喻理解
- 大型多模态LLM在隐喻检测上并不占优，说明隐喻理解需要专门化设计

## 局限与展望

- 仅覆盖中英两种文化，未扩展到更多文化背景
- SEMD模型架构简单（concat融合），可探索更复杂的跨模态交互
- 情感特征依赖现有工具（NRCLex/VADER），可能引入工具偏差

## 相关工作与启发

- 与MultiMET等前期工作互补，从单文化扩展到跨文化
- 提示研究者关注NLP系统中的文化偏见问题
- 情感-隐喻关联值得在更多任务中探索

## 技术细节补充

- SEMD隐喻检测预测：$P_{Meta} = \text{Sigmoid}(\text{Fusion}(\text{concat}(I_i, T_i, S_i)))$
- 情感分析预测（不含情感特征输入）：$P_{Senti} = \text{Sigmoid}(\text{Fusion}(\text{concat}(I_i, T_i)))$
- 模型超参数：embedding 768维，dropout 0.3，最大文本长度30 token，batch 64，LR 3e-5~5e-4
- 数据集划分：训练/验证/测试 = 80%/10%/10%（中:3517/440/440, 英:3251/406/407）
- Fleiss' κ：隐喻0.73、目标域0.70、源域0.66、情感0.82
- 文化差异发现：英文metaphorical广告完全没有negative情感(0.69%)，中文有3.17%
- 翻译实验：EN→CN后SEMD F1从80.16降至78.57，CN→EN后从77.79降至75.53

## 评分

- 新颖性: ⭐⭐⭐⭐ 首个跨文化多模态隐喻基准，任务定义有价值
- 实验充分度: ⭐⭐⭐⭐⭐ 18+个基线，多维度分析充分
- 写作质量: ⭐⭐⭐⭐ 数据分析部分丰富，模型部分略简单
- 价值: ⭐⭐⭐⭐ 提升对文化偏见的认识，促进更公平的NLP系统

<!-- RELATED:START -->

<div class="related-papers" markdown="1">

## 相关论文

- [\[ACL 2025\] Evaluating Visual and Cultural Interpretation: The K-Viscuit Benchmark with Human-VLM Collaboration](evaluating_visual_and_cultural_interpretation_the_k-viscuit_benchmark_with_human.md)
- [\[ACL 2025\] Unveiling Cultural Blind Spots: Analyzing the Limitations of mLLMs in Procedural Text Comprehension](unveiling_cultural_blind_spots_analyzing_the_limitations_of_mllms_in_procedural_.md)
- [\[ACL 2026\] VULCA-Bench: A Multicultural Vision-Language Benchmark for Evaluating Cultural Understanding](../../ACL2026/multimodal_vlm/vulca-bench_a_multicultural_vision-language_benchmark_for_evaluating_cultural_un.md)
- [\[ACL 2026\] Cross-Cultural Expert-Level Art Critique Evaluation with Vision-Language Models](../../ACL2026/multimodal_vlm/cross-cultural_expert-level_art_critique_evaluation_with_vision-language_models.md)
- [\[ACL 2025\] Maximal Matching Matters: Preventing Representation Collapse for Robust Cross-Modal Retrieval](maximal_matching_matters_preventing_representation_collapse_for_robust_cross-mod.md)

</div>

<!-- RELATED:END -->
