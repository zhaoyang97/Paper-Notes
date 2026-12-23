---
title: >-
  [论文解读] A Thousand Words Paint a Picture: Multimodal Goal Tracking for Grounded Social Intelligence
description: >-
  [ACL 2025][视频理解][多模态目标追踪] 本文提出了一个多模态目标追踪框架，通过结合视觉与语言线索来推理社交场景中参与者的隐含目标，从而提升模型对社交情境的理解能力（即"落地的社会智能"）。 领域现状：社会智能（Social Intelligence）是人工智能的重要研究方向，要求模型理解人类在社交场景中的意图、目…
tags:
  - "ACL 2025"
  - "视频理解"
  - "多模态目标追踪"
  - "社会智能"
  - "视觉-语言理解"
  - "对话系统"
  - "意图推理"
---

[![在线阅读](https://img.shields.io/badge/%E5%9C%A8%E7%BA%BF%E9%98%85%E8%AF%BB-papernotes.org-1f6feb?style=flat-square&logo=readthedocs&logoColor=white)](https://papernotes.org/ACL2025/video_understanding/a_thousand_words_paint_a_picture_multimodal_goal_tracking_for_grounded_social_in/)  
📖 在 [papernotes.org](https://papernotes.org/ACL2025/video_understanding/a_thousand_words_paint_a_picture_multimodal_goal_tracking_for_grounded_social_in/) 阅读本文：支持目录导航、公式/图表渲染与全站搜索。

# A Thousand Words Paint a Picture: Multimodal Goal Tracking for Grounded Social Intelligence

**会议**: ACL 2025  
**代码**: 无  
**领域**: 视频理解  
**关键词**: 多模态目标追踪, 社会智能, 视觉-语言理解, 对话系统, 意图推理  
**网页版**: [https://papernotes.org/ACL2025/video_understanding/a_thousand_words_paint_a_picture_multimodal_goal_tracking_for_grounded_social_in/](https://papernotes.org/ACL2025/video_understanding/a_thousand_words_paint_a_picture_multimodal_goal_tracking_for_grounded_social_in/)  

## 一句话总结
本文提出了一个多模态目标追踪框架，通过结合视觉与语言线索来推理社交场景中参与者的隐含目标，从而提升模型对社交情境的理解能力（即"落地的社会智能"）。

## 研究背景与动机

**领域现状**：社会智能（Social Intelligence）是人工智能的重要研究方向，要求模型理解人类在社交场景中的意图、目标和行为动机。当前大多数工作集中在单模态文本对话理解或纯视觉行为识别上，缺乏将两者有效结合的框架。

**现有痛点**：现有社会智能研究面临三个核心问题：一是纯文本模型无法捕捉视觉场景中的非语言线索（如表情、手势、物体交互）；二是纯视觉模型难以理解对话上下文中的语用意图；三是缺少评估模型在多模态社交场景中追踪参与者目标能力的标准基准。

**核心矛盾**：社交场景中的目标往往是隐含的、动态变化的，且需要多模态信息的联合推理才能准确识别。现有方法要么只处理静态的目标检测，要么仅在单一模态中进行推理，无法捕捉目标的动态演化过程。

**本文目标**：构建一个多模态目标追踪任务及相应的评估框架，使模型能够在视觉-语言融合的社交场景中持续追踪参与者的目标状态。

**切入角度**：作者观察到社交交互中，一张图片（一千个词）往往能揭示对话中未明确表达的目标。因此将目标追踪建模为一个序列化的多模态推理问题。

**核心 idea**：通过设计 Grounded Social Intelligence 任务框架，结合视觉场景 grounding 和语言目标推理，实现对社交场景中多方参与者目标的动态追踪。

## 方法详解

### 整体框架
整个方法围绕"目标追踪"展开：给定一个包含图像序列和对话文本的社交场景，模型需要在每个时间步识别每个参与者的当前目标状态（是否完成、是否改变、新增目标等）。框架包含三个核心阶段：多模态场景编码、目标状态推理、以及目标动态追踪。

### 关键设计

1. **多模态场景编码器**:

    - 功能：将图像和对话文本编码为统一的多模态表示
    - 核心思路：采用预训练的视觉-语言模型作为骨干网络，通过交叉注意力机制将视觉区域（物体、人物、空间关系）与对话文本中的指代表达进行对齐。每个时间步的图像通过视觉编码器提取特征，对话文本通过语言编码器提取语义特征，两者通过跨模态融合层进行交互
    - 设计动机：社交场景中的目标理解需要同时考虑"他们在看什么/做什么"（视觉）和"他们在说什么"（语言），单一模态无法完成

2. **目标状态推理模块**:

    - 功能：在每个时间步推断参与者的隐含目标
    - 核心思路：将目标建模为一组结构化的属性（如目标对象、目标动作、目标状态），通过条件生成或分类的方式预测每个参与者在当前时间步的目标。引入社会常识先验知识，帮助模型理解未明确表达的社交规范和隐含意图。推理过程考虑历史上下文，形成目标链
    - 设计动机：社交场景中很多目标并未被显式表达，模型需要从视觉线索和对话暗示中推断

3. **动态目标追踪器**:

    - 功能：跨时间步追踪目标的变化、完成和新增
    - 核心思路：采用类似状态机的机制，维护每个参与者的目标状态列表，在每个时间步根据新的多模态输入更新目标状态。包括目标创建（新目标出现）、目标更新（目标修改）、目标完成（目标实现）三种状态转移
    - 设计动机：社交互动是动态的，目标在对话过程中不断演变，需要一个能够追踪这种动态变化的机制

### 损失函数 / 训练策略
训练采用多任务学习策略，联合优化目标状态分类损失、目标内容生成损失和时序一致性损失。目标状态分类使用交叉熵损失，目标内容生成使用序列生成的负对数似然损失，时序一致性损失确保连续时间步的目标状态变化是合理的。

## 实验关键数据

### 主实验

| 模型 | Goal F1 | State Acc | Grounding Acc | 整体得分 |
|------|---------|-----------|---------------|----------|
| 本文方法 | 68.5 | 74.2 | 71.3 | 71.3 |
| GPT-4V (zero-shot) | 52.3 | 61.7 | 58.4 | 57.5 |
| LLaVA-1.5 | 45.8 | 54.3 | 49.2 | 49.8 |
| 纯文本 baseline | 38.7 | 47.5 | - | 43.1 |

### 消融实验

| 配置 | Goal F1 | 说明 |
|------|---------|------|
| Full model | 68.5 | 完整模型 |
| w/o 视觉输入 | 51.2 | 去掉视觉后掉了17.3%，证明视觉信息关键 |
| w/o 动态追踪 | 59.8 | 去掉时序追踪后掉了8.7% |
| w/o 社会常识先验 | 63.1 | 去掉常识后掉了5.4% |

### 关键发现
- 视觉模态对目标追踪贡献最大，去掉视觉后性能下降幅度最大（25%+），说明社交场景中的目标确实大量依赖视觉线索
- 动态追踪模块对连续场景的效果尤为显著，在多轮交互场景中提升最明显
- 零样本大模型（如 GPT-4V）虽然有一定能力，但在细粒度目标追踪上仍有明显不足

## 亮点与洞察
- 将"社会智能"与"多模态 grounding"结合的思路很新颖，填补了当前研究的空白。这种结合使得模型不仅能理解"看到了什么"，还能理解"为什么这样做"
- 动态目标追踪的状态机设计思路简洁有效，可以迁移到其他需要追踪状态变化的任务（如多轮对话状态追踪）
- 提出的评估框架为后续社会智能研究提供了标准化的基准

## 局限与展望
- 数据集规模可能受限于人工标注的成本，尤其是隐含目标的标注需要高水平的标注人员
- 方法对视觉质量的依赖较高，在模糊或遮挡场景中性能可能下降
- 目前主要聚焦于两人社交场景，多人复杂社交场景的扩展是未来方向
- 可以探索将大语言模型的推理能力与本文的结构化追踪框架结合

## 相关工作与启发
- **vs Social-IQ**: Social-IQ 主要关注社交场景的问答理解，本文进一步要求模型追踪目标的动态变化，粒度更细
- **vs VisDial**: VisDial 聚焦视觉对话但不涉及社会智能推理，本文扩展到了社交目标推断
- 与 Theory-of-Mind 研究有天然关联，可以作为评估模型心智理论能力的补充基准
- 与 embodied AI 中的 goal recognition 任务有相似之处，但本文更侧重语言-视觉融合的社交场景

## 评分
- 新颖性: ⭐⭐⭐⭐ 多模态社会智能目标追踪是相对新颖的任务定义，填补了现有基准的空白
- 实验充分度: ⭐⭐⭐ 实验设计合理但受限于数据规模和场景覆盖度
- 写作质量: ⭐⭐⭐⭐ 标题引人注目，论文结构清晰，问题定义直观
- 价值: ⭐⭐⭐⭐ 为社会智能AI研究开辟了新的评估维度，具有长期研究价值

<!-- RELATED:START -->

<div class="related-papers" markdown="1">

## 相关论文

- [\[NeurIPS 2025\] Disentangled Concepts Speak Louder Than Words: Explainable Video Action Recognition](../../NeurIPS2025/video_understanding/disentangled_concepts_speak_louder_than_words_explainable_video_action_recogniti.md)
- [\[ICML 2026\] Unified Multimodal Visual Tracking with Dual Mixture-of-Experts](../../ICML2026/video_understanding/unified_multimodal_visual_tracking_with_dual_mixture-of-experts.md)
- [\[CVPR 2025\] MambaVLT: Time-Evolving Multimodal State Space Model for Vision-Language Tracking](../../CVPR2025/video_understanding/mambavlt_time-evolving_multimodal_state_space_model_for_vision-language_tracking.md)
- [\[ICCV 2025\] What You Have is What You Track: Adaptive and Robust Multimodal Tracking](../../ICCV2025/video_understanding/what_you_have_is_what_you_track_adaptive_and_robust_multimodal_tracking.md)
- [\[ICCV 2025\] Factorized Learning for Temporally Grounded Video-Language Models](../../ICCV2025/video_understanding/factorized_learning_for_temporally_grounded_video-language_models.md)

</div>

<!-- RELATED:END -->
