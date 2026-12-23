---
title: >-
  [论文解读] Few-Shot Recognition via Stage-Wise Retrieval-Augmented Finetuning
description: >-
  [CVPR 2025][信息检索/RAG][少样本学习] 本文首次将检索增强学习（RAL）扩展到少样本识别（FSR），揭示了检索数据的分布不平衡和域差距两大挑战，提出两阶段方法 SWAT（先在混合数据上微调视觉编码器、再在少量标注数据上重训分类器），在 9 个基准上以 >6% 的优势超越所有先前方法。
tags:
  - "CVPR 2025"
  - "信息检索/RAG"
  - "少样本学习"
  - "检索增强学习"
  - "视觉-语言模型"
  - "阶段式微调"
  - "数据不平衡"
---

[![在线阅读](https://img.shields.io/badge/%E5%9C%A8%E7%BA%BF%E9%98%85%E8%AF%BB-papernotes.org-1f6feb?style=flat-square&logo=readthedocs&logoColor=white)](https://papernotes.org/CVPR2025/information_retrieval/few-shot_recognition_via_stage-wise_retrieval-augmented_finetuning/)  
📖 在 [papernotes.org](https://papernotes.org/CVPR2025/information_retrieval/few-shot_recognition_via_stage-wise_retrieval-augmented_finetuning/) 阅读本文：支持目录导航、公式/图表渲染与全站搜索。

# Few-Shot Recognition via Stage-Wise Retrieval-Augmented Finetuning

**会议**: CVPR 2025  
**arXiv**: [2406.11148](https://arxiv.org/abs/2406.11148)  
**代码**: [https://tian1327.github.io/SWAT](https://tian1327.github.io/SWAT)  
**领域**: 信息检索  
**关键词**: 少样本学习、检索增强学习、视觉-语言模型、阶段式微调、数据不平衡  
**网页版**: [https://papernotes.org/CVPR2025/information_retrieval/few-shot_recognition_via_stage-wise_retrieval-augmented_finetuning/](https://papernotes.org/CVPR2025/information_retrieval/few-shot_recognition_via_stage-wise_retrieval-augmented_finetuning/)  

## 一句话总结

本文首次将检索增强学习（RAL）扩展到少样本识别（FSR），揭示了检索数据的分布不平衡和域差距两大挑战，提出两阶段方法 SWAT（先在混合数据上微调视觉编码器、再在少量标注数据上重训分类器），在 9 个基准上以 >6% 的优势超越所有先前方法。

## 研究背景与动机

**领域现状**：少样本识别（FSR）旨在仅用每类少量标注样本训练分类模型。当前主流方法基于预训练视觉-语言模型（VLM，如 CLIP），主要通过学习少量参数（如 prompt token、轻量 adapter、分类头）来适配下游任务，保持视觉编码器冻结。另一条路线是检索增强学习（RAL），从 VLM 的预训练数据中检索相关样本用于零样本识别，已取得 SOTA 效果。

**现有痛点**：(1) 现有 FSR 方法将 FSR 当作研究 PEFT 或模型鲁棒性的代理任务，而非真正追求最高精度，导致方法设计受限——冻结 backbone、只学少量参数，错失了简单微调整个编码器的潜力。(2) 大部分 FSR 方法不合理地使用大规模验证集进行超参调优，缺乏实际应用价值。(3) RAL 在零样本识别中表现优异，但尚未被应用到 FSR。

**核心矛盾**：直觉上 RAL 应该能帮助 FSR（更多相关数据理应有助于学习），但实验发现仅在检索数据上微调 VLM 的效果甚至不如 SOTA 零样本方法。原因在于检索数据存在两个严重问题：**分布不平衡**（VLM 预训练数据天然呈长尾分布，某些类别检索不到足够样本）和**域差距**（网络图像与下游任务图像在风格、分辨率、背景上差异巨大，二分类器可达 >90% 的区分准确率）。

**本文目标** (1) 能否通过微调整个 VLM 编码器来提升 FSR 精度？ (2) 如何有效利用检索数据来进一步提升 FSR，同时应对其分布不平衡和域差距的挑战？

**切入角度**：作者从数据标注应用出发（而非 PEFT 研究），不限制可学习参数数量，发现一个令人惊讶的结论——仅在少量标注数据上微调整个视觉编码器就已超越所有先前 FSR 方法 3%+！在此基础上，将 RAL 引入 FSR，识别出挑战并提出两阶段解决方案。

**核心 idea**：通过两阶段训练——先在检索数据 + 少样本混合数据上端到端微调学习通用表示，再仅用少样本数据重训分类器消除分布偏差——同时解决域差距和不平衡问题。

## 方法详解

### 整体框架

SWAT 基于 CLIP 的视觉编码器，分两个阶段工作。输入为下游任务的少量标注样本和从 VLM 预训练数据中检索到的相关图像。Stage 1 在混合数据上端到端微调视觉编码器 + 分类器；Stage 2 冻结编码器，仅用少量标注样本重训分类器。推理时直接用 Stage 2 得到的模型做分类。

### 关键设计

1. **少样本全微调（FSFT）基线**:

    - 功能：验证仅在少样本数据上微调整个编码器的潜力
    - 核心思路：直接在每类 K 个标注样本上端到端微调 CLIP 的视觉编码器（ViT-B/16），使用鲁棒的超参数（来自文献的默认值，包括文本嵌入初始化分类器、视觉编码器使用较小学习率）。不使用验证集调参。令人惊讶的是，尽管数据极少（如 16-shot），全编码器微调并不会过拟合，反而显著超越所有先前 FSR 方法 3%+
    - 设计动机：打破 FSR 领域"必须冻结 backbone"的惯性思维。过去担心的过拟合问题在正确的超参数设置下并不成立，这可能是因为预训练模型的强初始化提供了足够的正则化

2. **检索增强学习（RAL）引入 FSR 与挑战识别**:

    - 功能：利用 VLM 预训练数据扩充训练集
    - 核心思路：采用字符串匹配方式从 LAION 数据集中检索与下游任务类别相关的图像（比特征匹配更高效且效果更好）。但仅用检索数据微调的效果**不如零样本方法**，原因是两个问题的叠加：(a) **域差距**——检索图像与下游任务图像差异巨大（验证实验中二分类器区分两个来源准确率 >90%）；(b) **分布不平衡**——某些类别检索到大量图像而另一些类别很少，导致模型偏向多数类
    - 设计动机：RAL 在零样本中有效是因为没有更好的数据选择，但在 FSR 中有真实标注的少样本数据，直接用检索数据会引入噪声。必须找到正确的使用方式

3. **SWAT 两阶段训练**:

    - 功能：联合解决域差距和分布不平衡问题
    - 核心思路：**Stage 1**——将检索数据和少样本标注数据混合，端到端微调视觉编码器 + 分类器。混合数据虽然不平衡但规模更大，能学到更通用的特征表示（类似源域预训练）。同时使用 CutMix 数据增强，将少样本图像的随机区域粘贴到检索图像上，既增加了样本多样性又隐式地弥合了域差距。**Stage 2**——冻结编码器，仅在平衡的少样本数据上重训线性分类器，消除 Stage 1 中因不平衡数据带来的分类器偏差。这与长尾学习中经典的"解耦学习"策略一致
    - 设计动机：Stage 1 解决域差距（通过更大数据集学到的表示更通用，相当于迁移学习），Stage 2 解决分布不平衡（在平衡数据上重训分类器消除偏差）。两阶段各司其职，联合解决两个问题

### 损失函数 / 训练策略

两阶段均使用标准交叉熵损失。分类器初始化使用文本嵌入（将类别名通过 CLIP 文本编码器映射得到的向量作为分类权重初始值）。视觉编码器学习率为分类器的 1/10。不使用验证集调参，所有超参在所有数据集上保持一致。CutMix 是唯一使用的数据增强技术（更复杂的增强如 MixUp+CutMix 组合没有额外收益）。

## 实验关键数据

### 主实验

| 方法 | 类型 | 4-shot | 8-shot | 16-shot |
|------|------|--------|--------|---------|
| CLAP (CVPR'24) | adapter | 66.9 | 70.0 | 72.9 |
| CrossModal-LP (CVPR'23) | adapter | 65.4 | 68.8 | 71.8 |
| CoOp (IJCV'22) | prompt | 61.0 | 64.6 | 68.4 |
| REAL-Linear (CVPR'24) | RAL zero-shot | 64.8 | 64.8 | 64.8 |
| Few-shot finetune (Ours) | finetune | 69.7 (+2.8) | 73.3 (+3.3) | 76.3 (+3.4) |
| **SWAT (Ours)** | **finetune+RAL** | **73.5 (+6.6)** | **76.0 (+6.0)** | **78.2 (+5.3)** |

SWAT 在 9 个数据集的平均准确率上以 >6% 的绝对优势超越先前最优方法 CLAP，在 16-shot 下达到 78.2%。即使是简单的少样本全微调（FSFT）也超越 CLAP 3%+。

### 消融实验

| 配置 | Common 类准确率 | Rare 类准确率 | 平均准确率 |
|------|---------------|-------------|----------|
| Stage 1: few-shot only | 76.8 | 73.6 | 76.3 |
| Stage 1: retrieved only | 64.8 | 44.2 | 62.8 |
| Stage 1: mixed | 76.1 | 68.2 | 75.3 |
| Stage 1: mixed + CutMix | 78.0 | 71.9 | 77.3 |
| + Stage 2: 分类器重训 | **78.7** (+0.7) | **74.1** (+2.2) | **78.2** (+0.9) |

### 关键发现

- **最令人惊讶的发现**：仅在少样本数据上微调整个 CLIP 编码器就超越所有先前 FSR 方法 3%+，说明 FSR 社区过度聚焦 PEFT 而忽视了全微调的潜力
- **RAL 的双刃剑效应**：仅用检索数据微调（62.8%）反而不如直接用少样本微调（76.3%），域差距和不平衡是罪魁祸首
- **Stage 2 分类器重训对稀有类提升最大**：稀有类准确率提升 2.2%（vs 常见类 0.7%），证实了解耦学习策略对解决不平衡问题的有效性
- **CutMix 是唯一有效的增强**：其他增强方法（MixUp、CutMix+MixUp 混合）没有额外收益但增加了计算开销
- **训练效率高**：由于少样本数据量极小，全编码器微调的计算开销完全可接受（比 adapter 方法多不了多少）

## 亮点与洞察

- **打破 FSR 领域的思维定式**：这篇论文最大的贡献是揭示了一个被忽视了很久的巨大盲区——FSR 社区把太多精力放在 PEFT 上，却从未尝试最简单的全微调。这个"embarrassingly simple"的基线就超越了所有先前方法。这提醒我们在追求复杂方法之前，先验证简单方法的潜力
- **两阶段解耦策略的优雅简洁**：不需要任何特殊架构或正则化，仅通过控制"什么数据在什么阶段使用"就同时解决了域差距和不平衡两个问题。这种策略的通用性极强，可直接迁移到任何存在噪声或不平衡辅助数据的学习场景
- **严格的实验设置**：不使用验证集调参、所有数据集统一超参数、报告标准差——这种设置比大多数 FSR 论文更诚实

## 局限与展望

- **检索策略较简单**：仅用字符串匹配检索，缺乏语义级别的相关性过滤。若能在检索阶段就筛除与下游任务域差距过大的样本，Stage 1 的效果可能更好
- **未利用 CLIP 的文本编码器做 RAL**：论文聚焦于用检索数据改进视觉编码器，但文本端的检索增强（如用检索到的文本描述改进分类 prompt）可能是互补的提升方向
- **仅在 CLIP ViT-B/16 上验证**：未测试更大的骨干网络（ViT-L/14）或不同的预训练策略（如 SigLIP），泛化性需进一步验证
- **CutMix 增强比较表面**：仅测试了 CutMix，未探索更智能的增强（如基于显著性的 CutMix、风格迁移增强等）

## 相关工作与启发

- **vs CLAP (CVPR'24)**：CLAP 是最强的先前 FSR 方法，使用轻量 adapter 在冻结编码器上学习。SWAT 不限制可学参数，通过全微调 + RAL 以 >6% 的优势超越。两者的差距说明了"方法约束"对性能的限制
- **vs REAL (CVPR'24)**：REAL 首次将 RAL 用于零样本识别，通过检索预训练数据学习分类器。SWAT 将 RAL 扩展到 FSR，发现了零样本中不存在的新挑战（域差距+不平衡），并提出了针对性解决方案
- **vs 长尾学习 (Kang et al., 2020)**：SWAT 的两阶段策略（Stage 1 学表示 + Stage 2 校准分类器）直接借鉴了长尾学习的解耦范式，这种跨领域的知识迁移值得学习

## 评分

- 新颖性: ⭐⭐⭐⭐ 首次将 RAL 引入 FSR 并揭示新挑战，"简单全微调超越所有方法"的发现极具启发性
- 实验充分度: ⭐⭐⭐⭐⭐ 9 个数据集、严格设置、全面消融、效率分析、域差距量化——堪称 FSR 论文的标杆
- 写作质量: ⭐⭐⭐⭐⭐ 动机清晰、发现层层递进、图表直观、叙事流畅
- 价值: ⭐⭐⭐⭐⭐ 改变了 FSR 领域的研究范式，提出的方法简单有效且广泛适用

<!-- RELATED:START -->

<div class="related-papers" markdown="1">

## 相关论文

- [\[CVPR 2025\] COBRA: COmBinatorial Retrieval Augmentation for Few-Shot Adaptation](cobra_combinatorial_retrieval_augmentation_for_few-shot_adaptation.md)
- [\[CVPR 2025\] EZSR: Event-based Zero-Shot Recognition](ezsr_event-based_zero-shot_recognition.md)
- [\[CVPR 2025\] VDocRAG: Retrieval-Augmented Generation over Visually-Rich Documents](vdocrag_retrieval-augmented_generation_over_visually-rich_documents.md)
- [\[CVPR 2025\] RANGE: Retrieval Augmented Neural Fields for Multi-Resolution Geo-Embeddings](range_retrieval_augmented_neural_fields_for_multi-resolution_geo-embeddings.md)
- [\[NeurIPS 2025\] SeCon-RAG: A Two-Stage Semantic Filtering and Conflict-Free Framework for Trustworthy RAG](../../NeurIPS2025/information_retrieval/secon-rag_a_two-stage_semantic_filtering_and_conflict-free_framework_for_trustwo.md)

</div>

<!-- RELATED:END -->
