---
title: >-
  [论文解读] Hidden in Plain Sight: Evaluation of the Deception Detection Capabilities of LLMs in Multimodal Settings
description: >-
  [ACL 2025][多模态VLM][欺骗检测] 本文系统评估了LLM和多模态大模型在文本、视频、音频等多种模态上的欺骗检测能力，发现微调后的LLM在文本欺骗检测上达到SOTA，但多模态模型在利用跨模态线索方面仍存在显著不足。 领域现状：欺骗检测是一个涉及安全、法律、网络诚信等多个领域的关键任务。传统方法依赖手工特征工程和小…
tags:
  - "ACL 2025"
  - "多模态VLM"
  - "欺骗检测"
  - "大语言模型"
  - "多模态"
  - "零样本/少样本"
  - "推理策略"
---

[![在线阅读](https://img.shields.io/badge/%E5%9C%A8%E7%BA%BF%E9%98%85%E8%AF%BB-papernotes.org-1f6feb?style=flat-square&logo=readthedocs&logoColor=white)](https://papernotes.org/ACL2025/multimodal_vlm/hidden_in_plain_sight_evaluation_of_the_deception_detection_capabilities_of_llms/)  
📖 在 [papernotes.org](https://papernotes.org/ACL2025/multimodal_vlm/hidden_in_plain_sight_evaluation_of_the_deception_detection_capabilities_of_llms/) 阅读本文：支持目录导航、公式/图表渲染与全站搜索。

# Hidden in Plain Sight: Evaluation of the Deception Detection Capabilities of LLMs in Multimodal Settings

**会议**: ACL 2025  
**arXiv**: [2506.09424](https://arxiv.org/abs/2506.09424)  
**代码**: 无  
**领域**: 多模态VLM  
**关键词**: 欺骗检测, 大语言模型, 多模态, 零样本/少样本, 推理策略  
**网页版**: [https://papernotes.org/ACL2025/multimodal_vlm/hidden_in_plain_sight_evaluation_of_the_deception_detection_capabilities_of_llms/](https://papernotes.org/ACL2025/multimodal_vlm/hidden_in_plain_sight_evaluation_of_the_deception_detection_capabilities_of_llms/)  

## 一句话总结

本文系统评估了LLM和多模态大模型在文本、视频、音频等多种模态上的欺骗检测能力，发现微调后的LLM在文本欺骗检测上达到SOTA，但多模态模型在利用跨模态线索方面仍存在显著不足。

## 研究背景与动机

**领域现状**：欺骗检测是一个涉及安全、法律、网络诚信等多个领域的关键任务。传统方法依赖手工特征工程和小规模标注数据，近年来研究者开始探索利用大语言模型（LLM）进行自动化欺骗检测。

**现有痛点**：现有工作多集中在单一数据集或单一模态上，缺乏跨域、跨模态的系统性评估。此外，对LLM在不同提示策略（零样本、少样本、相似度选择等）下的表现缺乏全面分析，也未深入研究非语言特征（面部表情、手势等）对检测效果的影响。

**核心矛盾**：LLM在自然语言理解上展现了强大能力，但欺骗检测天然需要综合文本语义、非语言行为、语境等多维信息，现有评估未能揭示LLM在多模态欺骗检测中的真实能力边界。

**本文目标**：在三个不同领域的数据集上，系统评估开源和商用LLM/LMM的欺骗检测能力，分析不同实验设置（零样本、少样本、微调）和提示策略（直接标签预测、推理生成）的效果。

**切入角度**：作者选择三个差异显著的数据集——法庭审判视频（RLTD）、设计性人际欺骗场景（MU3D）和虚假评论（OpSpam），覆盖从面对面交流到纯文本的多种欺骗类型。

**核心 idea**：通过多数据集、多模态、多策略的全面评估，揭示LLM在欺骗检测任务中的潜力与瓶颈。

## 方法详解

### 整体框架

本文构建了一个系统性的评估框架：输入为三个异构数据集的样本（文本转录、视频、音频），经由不同的实验设置（零样本、少样本随机选择、少样本相似度选择、微调）和不同的提示策略（直接标签预测、后验推理生成），输出为二分类结果（真实/欺骗）。评估覆盖LLaMA 3.1、Gemma 2、GPT-4o等LLM，以及LLaVA-NEXT-Video、Qwen2VL等多模态模型。

### 关键设计

1. **多样化数据集选择**:

    - 功能：覆盖不同欺骗场景和模态
    - 核心思路：选择RLTD（真实法庭审判视频，高风险场景）、MU3D（受控实验中的人际欺骗，含视频/音频）和OpSpam（虚假在线评论，纯文本）三个数据集。RLTD包含121个样本，MU3D包含320个样本，OpSpam包含1600个样本。每个数据集代表不同的欺骗类型和可用模态，使评估结果更具泛化性。
    - 设计动机：单一数据集无法反映欺骗检测的真实挑战复杂度，跨域评估才能揭示模型的通用能力。

2. **多层次提示策略**:

    - 功能：系统比较不同提示方式对欺骗检测效果的影响
    - 核心思路：零样本直接预测作为基线，少样本学习中分别采用随机选择和基于语义相似度的上下文示例选择（sim-top）。对于推理策略，比较直接标签预测（先标签）和后验推理生成（先标签后推理）以及思维链推理（先推理后标签）三种方式。实验探索了2、4、6、8、10个少样本示例，报告最佳结果。
    - 设计动机：不同提示策略可能激活LLM不同的推理模式，系统比较有助于发现最优实践。

3. **辅助特征与多模态融合评估**:

    - 功能：评估非语言特征和跨模态信息对检测效果的贡献
    - 核心思路：对于视频数据集（RLTD），提取16个关键非语言特征（如眉毛抬起、目光方向、嘴部动作、手部运动等）作为辅助输入。对于多模态模型，使用GPT-4o生成视频摘要和音频摘要，将其作为额外上下文提供给模型。同时对比纯文本输入与文本+辅助特征输入的效果差异。
    - 设计动机：人类在欺骗检测中会综合利用语言和非语言线索，评估LMM能否类似地利用多模态信息至关重要。

### 损失函数 / 训练策略

微调实验中使用学习率4e-5训练20个epoch，在A6000 GPU上进行。对LLaMA 3.1和Gemma 2进行了微调，GPT-4o通过API调用。所有结果为3个随机种子的平均值。

## 实验关键数据

### 主实验

| 数据集 | 模型 | 设置 | Accuracy | F1 |
|--------|------|------|----------|-----|
| RLTD | GPT-4o | Few-shot (sim-top) | 72.98 | 73.77 |
| RLTD | LLaMA 3.1 | 微调 | **最优** | SOTA |
| RLTD | Gemma 2 | 微调 | **最优** | SOTA |
| MU3D | GPT-4o | Few-shot | - | ~60 |
| MU3D | LLaMA 3.1 | Few-shot (推理) | - | 56.15 |
| OpSpam | GPT-4o | Few-shot | - | 67.58 |
| OpSpam | GPT-4o | Few-shot+推理 | - | 61.04 |

### 消融实验

| 策略对比 | RLTD F1 | MU3D F1 | OpSpam F1 | 说明 |
|---------|---------|---------|-----------|------|
| 直接标签(Few-shot) | 71.39 | ~55 | 67.58 | GPT-4o基线 |
| 标签+推理(Few-shot) | 69.63 | ~56 | 61.04 | 推理反而降低 |
| 随机示例选择 | 基线 | 基线 | 基线 | 少样本基线 |
| 相似度示例选择 | +3.19% | +4.69% | +5.54% | 一致提升 |
| 后验推理 vs 思维链 | 优于CoT | 优于CoT | 优于CoT | 后验策略更优 |

### 关键发现

- **微调LLM在文本欺骗检测上达到SOTA**：微调后的LLaMA 3.1和Gemma 2在所有三个数据集上均超越传统基线方法。
- **多模态模型未能有效利用跨模态线索**：LMM（LLaVA-NEXT-Video、Qwen2VL）在视频数据集上的表现未显著优于纯文本LLM，说明当前LMM在理解人类欺骗行为的视觉线索方面能力有限。
- **直接标签预测通常优于推理生成**：后验推理生成虽提高可解释性，但在多数设置下略降F1。思维链推理表现更差，因为模型在推理过程中同时考虑真实和欺骗线索，导致判断模糊。
- **语义相似度少样本选择一致优于随机选择**：sim-top策略在三个数据集上平均提升3-5%。
- **少样本示例数并非越多越好**：GPT-4o在示例增多后性能开始下降，可能由于提示复杂度增加干扰了推理。

## 亮点与洞察

- **后验推理 vs 思维链的对比分析**非常精彩：发现先给标签再推理比先推理再标签效果更好，原因在于CoT会让模型同时列出支持和反对的线索，导致最终判断模糊。这个洞察对其他分类任务也有借鉴价值。
- **数据来源偏差的深入分析**：作者在附录中专门讨论了OpSpam数据集中Mechanical Turk生成的虚假评论与真实评论之间的风格差异可能引入偏差，并在Prolific数据集上做了额外验证，展现了严谨的实验态度。
- **非语言特征的有限贡献**揭示了当前模型在理解人类微表情和肢体语言方面的根本局限，这为下一代多模态模型的设计提供了方向。

## 局限与展望

- **仅支持英文数据集**：未能捕捉跨语言和跨文化背景下的欺骗模式差异，不同文化中的欺骗线索可能截然不同。
- **未涉及AI生成内容的欺骗检测**：随着深度伪造和AI生成文本的普及，这一缺口需要尽快填补。
- **数据集规模有限**：RLTD仅121个样本，统计置信度可能不足。
- **实验成本高**：GPT-4o实验花费约300美元，开源模型需大量GPU资源。
- 改进思路：可结合fine-grained视觉理解（如AU编码、微表情识别）与LLM，构建更强的多模态欺骗检测流水线。

## 相关工作与启发

- **vs 传统欺骗检测方法**：传统方法依赖手工特征（如LIWC词汇特征、语音韵律）和专门的分类器，本文证明LLM微调可以在无需手工特征工程的情况下达到SOTA，但在利用多模态线索方面传统方法仍有优势。
- **vs GPT-4V/Gemini等通用LMM**：虽然这些模型在视觉理解上表现优异，但在欺骗检测这一需要深层理解人类行为模式的任务上仍显不足，说明视觉理解能力≠行为理解能力。

## 评分

- 新颖性: ⭐⭐⭐ 评估框架全面但方法层面创新有限，主要贡献在于系统性基准测试
- 实验充分度: ⭐⭐⭐⭐ 多数据集、多模型、多策略的全面评估，附录中有大量辅助实验
- 写作质量: ⭐⭐⭐⭐ 组织清晰，分析深入，对局限性的讨论诚实充分
- 价值: ⭐⭐⭐⭐ 为LLM在欺骗检测领域的应用提供了重要参考基准

<!-- RELATED:START -->

<div class="related-papers" markdown="1">

## 相关论文

- [\[ACL 2025\] Insight Over Sight: Exploring the Vision-Knowledge Conflicts in Multimodal LLMs](conflictvis_vision_knowledge_conflict.md)
- [\[ACL 2026\] Dynamic Emotion and Personality Profiling for Multimodal Deception Detection](../../ACL2026/multimodal_vlm/dynamic_emotion_and_personality_profiling_for_multimodal_deception_detection.md)
- [\[NeurIPS 2025\] MME-VideoOCR: Evaluating OCR-Based Capabilities of Multimodal LLMs in Video Scenarios](../../NeurIPS2025/multimodal_vlm/mme-videoocr_evaluating_ocr-based_capabilities_of_multimodal_llms_in_video_scena.md)
- [\[ACL 2025\] Unsolvable Problem Detection: Evaluating Trustworthiness of Large Multimodal Models](unsolvable_problem_detection.md)
- [\[ACL 2025\] MMSafeAware: Can't See the Forest for the Trees: Benchmarking Multimodal Safety Awareness for Multimodal LLMs](cant_see_the_forest_for_the.md)

</div>

<!-- RELATED:END -->
