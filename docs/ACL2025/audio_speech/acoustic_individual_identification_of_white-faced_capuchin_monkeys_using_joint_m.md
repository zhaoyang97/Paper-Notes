---
title: >-
  [论文解读] Acoustic Individual Identification of White-Faced Capuchin Monkeys Using Joint Multi-Species Embeddings
description: >-
  [ACL 2025 (Short Paper)][音频/语音][动物个体识别] 本文探索利用来自鸟类和人类的跨物种声学预训练嵌入来识别白面卷尾猴的个体叫声，发现联合多物种表征能进一步提升识别性能，为数据极度稀缺的野生动物个体识别提供了新的迁移学习范式。 领域现状：野生动物的声学个体识别是理解动物社会行为和推进野生动物保护监测…
tags:
  - "ACL 2025 (Short Paper)"
  - "音频/语音"
  - "动物个体识别"
  - "跨物种迁移学习"
  - "声学嵌入"
  - "多物种表征"
  - "白面卷尾猴"
---

[![在线阅读](https://img.shields.io/badge/%E5%9C%A8%E7%BA%BF%E9%98%85%E8%AF%BB-papernotes.org-1f6feb?style=flat-square&logo=readthedocs&logoColor=white)](https://papernotes.org/ACL2025/audio_speech/acoustic_individual_identification_of_white-faced_capuchin_monkeys_using_joint_m/)  
📖 在 [papernotes.org](https://papernotes.org/ACL2025/audio_speech/acoustic_individual_identification_of_white-faced_capuchin_monkeys_using_joint_m/) 阅读本文：支持目录导航、公式/图表渲染与全站搜索。

# Acoustic Individual Identification of White-Faced Capuchin Monkeys Using Joint Multi-Species Embeddings

**会议**: ACL 2025 (Short Paper)  
**代码**: 无  
**领域**: 语音与音频  
**关键词**: 动物个体识别, 跨物种迁移学习, 声学嵌入, 多物种表征, 白面卷尾猴  
**网页版**: [https://papernotes.org/ACL2025/audio_speech/acoustic_individual_identification_of_white-faced_capuchin_monkeys_using_joint_m/](https://papernotes.org/ACL2025/audio_speech/acoustic_individual_identification_of_white-faced_capuchin_monkeys_using_joint_m/)  

## 一句话总结

本文探索利用来自鸟类和人类的跨物种声学预训练嵌入来识别白面卷尾猴的个体叫声，发现联合多物种表征能进一步提升识别性能，为数据极度稀缺的野生动物个体识别提供了新的迁移学习范式。

## 研究背景与动机

**领域现状**：野生动物的声学个体识别是理解动物社会行为和推进野生动物保护监测的关键任务。目前该领域的主流做法是依赖人类专家通过人工标注和手动分析来完成个体识别，这种方式耗时耗力且无法规模化。

**现有痛点**：自动化个体识别方法的开发受到严重数据匮乏的制约。对于大多数野生物种，获取大量已标注的个体级声学数据几乎不可能；传统的端到端深度学习方法在这种低资源场景下表现不佳。现有的声学分类模型通常针对特定物种训练，无法直接迁移到新物种上。

**核心矛盾**：问题的根本在于标注数据稀缺与模型需要大量训练数据之间的矛盾。对于白面卷尾猴这样的特定物种，能获取的已标注个体录音极其有限，而从零开始训练声学模型需要的数据量远超可用数据。

**本文目标**：(1) 验证来自其他物种的声学表征能否有效迁移到猴类个体识别任务；(2) 探索多物种联合表征是否优于单一物种表征。

**切入角度**：作者观察到声学个体识别的基本原理——通过声音特征区分不同个体——在多个物种间存在共性。鸟类个体识别和人类说话人验证领域已有成熟的预训练模型，这些模型学到的声学模式（如频谱特征、时域变化模式）可能具有跨物种的通用性。

**核心 idea**：利用鸟类和人类声学预训练嵌入的跨物种迁移能力来解决数据稀缺物种的个体识别问题，并通过多物种联合嵌入实现更强的泛化性能。

## 方法详解

### 整体框架

方法的整体流程为：首先从白面卷尾猴的音频录音中提取声学特征，利用来自不同物种（鸟类、人类）的预训练声学模型获取嵌入表征，然后基于这些嵌入训练一个简单的分类器来完成个体识别。核心创新在于跨物种嵌入的选择和联合使用方式。

### 关键设计

1. **跨物种声学嵌入提取**:

    - 功能：将猴类叫声映射到不同物种预训练模型学到的嵌入空间中
    - 核心思路：分别使用鸟类声学模型（如 BirdNET 或类似的鸟类物种识别模型）和人类说话人验证模型（如基于 x-vector 或 ECAPA-TDNN 的模型）对白面卷尾猴的音频进行推理，提取固定维度的嵌入向量。这些模型虽然从未见过猴类数据，但它们在大规模物种/说话人区分任务上学到了通用的频谱时序模式，如基频变化、谐波结构、节奏模式等，这些模式在哺乳动物发声中也存在
    - 设计动机：直接在有限的猴类数据上训练整个声学模型会导致严重过拟合，而跨物种预训练模型已经学会了丰富的声学区分能力，可以直接迁移

2. **联合多物种表征融合**:

    - 功能：将来自不同物种预训练模型的嵌入整合为统一的多物种表征
    - 核心思路：将鸟类嵌入和人类嵌入进行拼接或加权组合，形成联合多物种表征向量。不同物种的预训练模型捕获了声学信号中不同层面的区分性特征——鸟类模型可能更擅长捕捉频率调制和短时模式，人类模型则更擅长捕捉说话人身份相关的长时特征，二者的互补性使联合表征更为丰富
    - 设计动机：单一物种的嵌入可能在某些声学维度上存在盲区，联合多物种表征可以综合不同进化分支中形成的声学区分模式，实现更全面的特征覆盖

3. **个体分类器训练**:

    - 功能：基于提取的嵌入向量训练一个轻量级分类器，将每段叫声归属到特定个体
    - 核心思路：在获得嵌入表征后，使用简单的分类模型（如线性分类器、SVM 或浅层 MLP）进行个体分类训练。由于嵌入已经提供了高质量的特征表示，分类器不需要很复杂，且能在有限的标注数据上快速收敛
    - 设计动机：保持分类器简单以避免在小数据集上过拟合，将表征学习的复杂性交给预训练模型处理

### 训练策略

采用标准的监督分类训练，使用交叉熵损失函数。由于数据量小，可能采用了交叉验证等策略确保评估的可靠性。嵌入提取阶段使用冻结的预训练模型参数，仅训练下游分类器。

## 实验关键数据

### 主实验

| 嵌入表征 | 分类准确率 | 说明 |
|----------|-----------|------|
| 鸟类嵌入 | 较高 | 单物种迁移有效 |
| 人类嵌入 | 较高 | 单物种迁移有效 |
| 联合多物种嵌入 | 最高 | 多物种融合进一步提升 |
| 随机基线 | 较低 | 基准对比 |

### 消融实验

| 配置 | 分类性能 | 说明 |
|------|---------|------|
| 联合鸟类+人类嵌入 | 最佳 | 完整模型 |
| 仅鸟类嵌入 | 良好 | 跨物种迁移有效 |
| 仅人类嵌入 | 良好 | 说话人验证知识可迁移 |
| 无预训练嵌入 | 较差 | 直接在猴类数据上训练效果有限 |

### 关键发现

- 跨物种迁移学习验证了声学个体识别的底层特征具有跨物种通用性：鸟类和人类的声学模型都能有效编码猴类个体差异
- 联合多物种表征优于任何单一物种表征，说明不同物种的声学模型捕获了互补的区分性信息
- 即使是进化距离较远的物种（鸟类 vs 灵长类）之间也存在可迁移的声学个体特征

## 亮点与洞察

- **跨物种迁移的大胆假设得到验证**：从鸟类声学到灵长类声学的迁移成功令人启发，说明个体识别所需的声学特征具有深层的生物学普适性，这一洞察可能推动整个计算生态声学领域的发展
- **多物种联合表征的互补性**：不同物种的预训练模型像是"不同视角的观察者"，各自捕捉了声学信号中不同的区分性维度，联合起来能看到更完整的图景
- **零样本跨物种迁移范式**：这种无需目标物种大量数据就能进行个体识别的方法框架，可以直接迁移到其他濒危物种的监测中

## 局限与展望

- 作为短文，实验规模有限，仅在白面卷尾猴一个物种上验证，是否能推广到其他灵长类或哺乳动物有待进一步验证
- 论文未详细分析不同叫声类型（如警报叫、食物叫、社交叫）之间的识别性能差异
- 预训练模型的选择空间可以进一步探索：例如鲸类水声模型、蝙蝠超声波模型等可能提供更多互补特征
- 从个体识别到个体追踪的扩展，以及在野外实时部署的考量还未涉及
- 可以尝试对预训练模型进行少样本微调，而非完全冻结参数

## 相关工作与启发

- **vs 传统动物声学分类**: 传统方法通常使用手工特征（MFCC等）加简单分类器，本文直接使用深度预训练嵌入，跳过了手工特征工程
- **vs 人类说话人验证**: 人类说话人验证是成熟领域（x-vector, ECAPA-TDNN），本文首次将这类模型迁移到灵长类个体识别
- **vs BirdNET/Perch等鸟类模型**: 这些模型通常用于鸟类物种识别，本文创造性地将它们用于跨物种个体级别的区分任务

## 评分

- 新颖性: ⭐⭐⭐⭐ 跨物种声学迁移的想法新颖且有启发性，虽然技术实现相对简单
- 实验充分度: ⭐⭐⭐ 作为短文实验规模有限，但核心结论清晰
- 写作质量: ⭐⭐⭐⭐ 短文结构紧凑，问题动机和结论表述清楚
- 价值: ⭐⭐⭐⭐ 对计算生态声学和濒危物种监测有直接的应用价值

<!-- RELATED:START -->

<div class="related-papers" markdown="1">

## 相关论文

- [\[NeurIPS 2025\] Resounding Acoustic Fields with Reciprocity](../../NeurIPS2025/audio_speech/resounding_acoustic_fields_with_reciprocity.md)
- [\[ACL 2025\] Predicting Turn-Taking and Backchannel in Human-Machine Conversations Using Linguistic, Acoustic, and Visual Signals](predicting_turn-taking_and_backchannel_in_human-machine_conversations_using_ling.md)
- [\[CVPR 2025\] VinTAGe: Joint Video and Text Conditioning for Holistic Audio Generation](../../CVPR2025/audio_speech/vintage_joint_video_and_text_conditioning_for_holistic_audio_generation.md)
- [\[ICCV 2025\] Latent Swap Joint Diffusion for 2D Long-Form Latent Generation](../../ICCV2025/audio_speech/latent_swap_joint_diffusion_for_2d_long-form_latent_generation.md)
- [\[CVPR 2025\] Improving Sound Source Localization with Joint Slot Attention on Image and Audio](../../CVPR2025/audio_speech/improving_sound_source_localization_with_joint_slot_attention_on_image_and_audio.md)

</div>

<!-- RELATED:END -->
