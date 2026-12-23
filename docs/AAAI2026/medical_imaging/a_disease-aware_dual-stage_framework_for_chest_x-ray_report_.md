---
title: >-
  [论文解读] A Disease-Aware Dual-Stage Framework for Chest X-ray Report Generation
description: >-
  [AAAI 2026][医学图像][胸部X光报告生成] 提出一种两阶段疾病感知框架，通过学习14个与病理类别对应的疾病感知语义token（DASTs）实现显式的疾病表征，再利用疾病-视觉注意力融合（DVAF）和双模态相似性检索（DMSR）机制辅助LLM生成临床准确的胸部X光报告，在CheXpert Plus、IU X-Ray和MIMIC-CXR三个数据集上取得SOTA。
tags:
  - "AAAI 2026"
  - "医学图像"
  - "胸部X光报告生成"
  - "疾病感知语义token"
  - "视觉-语言对齐"
  - "检索增强生成"
  - "状态空间模型"
---

[![在线阅读](https://img.shields.io/badge/%E5%9C%A8%E7%BA%BF%E9%98%85%E8%AF%BB-papernotes.org-1f6feb?style=flat-square&logo=readthedocs&logoColor=white)](https://papernotes.org/AAAI2026/medical_imaging/a_disease-aware_dual-stage_framework_for_chest_x-ray_report_/)  
📖 在 [papernotes.org](https://papernotes.org/AAAI2026/medical_imaging/a_disease-aware_dual-stage_framework_for_chest_x-ray_report_/) 阅读本文：支持目录导航、公式/图表渲染与全站搜索。

# A Disease-Aware Dual-Stage Framework for Chest X-ray Report Generation

**会议**: AAAI 2026  
**arXiv**: [2511.12259](https://arxiv.org/abs/2511.12259)  
**代码**: 无  
**领域**: 医学图像/报告生成  
**关键词**: 胸部X光报告生成, 疾病感知语义token, 视觉-语言对齐, 检索增强生成, 状态空间模型  
**网页版**: [https://papernotes.org/AAAI2026/medical_imaging/a_disease-aware_dual-stage_framework_for_chest_x-ray_report_/](https://papernotes.org/AAAI2026/medical_imaging/a_disease-aware_dual-stage_framework_for_chest_x-ray_report_/)  

## 一句话总结

提出一种两阶段疾病感知框架，通过学习14个与病理类别对应的疾病感知语义token（DASTs）实现显式的疾病表征，再利用疾病-视觉注意力融合（DVAF）和双模态相似性检索（DMSR）机制辅助LLM生成临床准确的胸部X光报告，在CheXpert Plus、IU X-Ray和MIMIC-CXR三个数据集上取得SOTA。

## 背景与动机

胸部X光报告自动生成是医学AI的重要任务，可以减轻放射科医生的工作负担、缩短患者等待时间。目前主流方法基于编码器-解码器架构（如R2Gen系列），也有引入LLM的方法（如R2GenGPT），虽然取得了不错的进展，但仍存在几个关键痛点：

1. **缺乏疾病感知能力**：现有视觉编码器提取的特征往往是通用的图像表征，没有显式地编码每种疾病的存在与否，导致模型容易遗漏不显著的病理发现，生成的报告流于笼统描述。
2. **视觉-语言对齐不足**：图像特征和医学文本之间存在较大的语义鸿沟，单纯依赖编码器-解码器的隐式对齐不够可靠。
3. **缺少上下文参考**：大多数方法只基于当前图像生成报告，没有利用相似历史病例的信息作为参考，尤其在罕见疾病或非典型表现时能力不足。

## 核心问题

如何在胸部X光报告生成中引入显式的疾病感知能力，让模型不仅"看到"图像，还能"理解"每种疾病的存在情况，并结合相似病例的参考来生成更完整、更临床准确的报告？

## 方法详解

### 整体框架

框架分为两个阶段：

- **输入**：胸部X光图像
- **Stage 1**：使用VMamba视觉编码器提取图像patch token，同时学习14个可学习的疾病感知语义token（DASTs），通过交叉注意力机制让每个DAST关注图像中与其对应病理相关的区域，用多标签分类任务监督DAST学习疾病语义。同时使用对比学习对齐视觉和文本表示。
- **Stage 2**：冻结LLM（Phi-4）参数，通过DVAF模块将DASTs与视觉特征融合，通过DMSR机制从训练集中检索最相似的病例报告作为上下文示例，最终将融合特征和检索到的报告一起喂给LLM生成最终报告。
- **输出**：结构化的放射学报告

### 关键设计

1. **疾病感知语义token（DASTs）**：这是本文最核心的创新。定义14个可学习的token，每个对应CheXpert本体中的一个病理类别。这些token作为query，通过交叉注意力机制去关注视觉patch token（作为key/value），从而选择性地聚合与各自病理相关的视觉区域信息。每个DAST后接独立的分类头做多标签分类。这个设计巧妙地把"疾病识别"这个显式任务嵌入到了特征学习中，让视觉编码器被迫学习有判别力的、与疾病相关的特征，而不是泛泛的图像表征。

2. **疾病-视觉注意力融合模块（DVAF）**：Stage 2中将DASTs和视觉特征融合的核心模块。工作流程是：先用交叉注意力让DASTs再次关注视觉patch token以注入空间上下文→用自注意力建模疾病间的关系→注意力池化得到一个统一的疾病表示→用门控机制将这个疾病表示与全局视觉均值特征融合→将融合token拼接到原始patch序列末尾，送入LLM。相比简单拼接或均值池化，DVAF能更精细地关注病灶区域并考虑疾病间的共现关系。

3. **双模态相似性检索（DMSR）**：构建一个复合查询向量，同时考虑视觉特征相似度和疾病分类logits相似度来检索训练集中最相关的病例。检索到的报告作为in-context example插入LLM的prompt中。这个设计比纯视觉检索更精准，因为加入了疾病语义维度；比如两张X光片视觉上可能很相似，但一个有心影增大一个没有，纯视觉检索可能混淆，加上疾病logits就能区分。

### 损失函数 / 训练策略

**Stage 1损失**：
- $\mathcal{L}_{CLS}$：二元交叉熵多标签分类损失，监督DASTs学习疾病语义
- $\mathcal{L}_{CTL}$：对比学习损失，对齐VMamba提取的视觉特征（全局平均池化）和Bio-ClinicalBERT提取的文本特征
- $\mathcal{L}_{total} = \mathcal{L}_{CLS} + \mathcal{L}_{CTL}$

**Stage 2损失**：
- $\mathcal{L}_{LM}$：标准语言建模损失（自回归），只优化投影层和归一化参数，冻结Stage 1组件和LLM

**训练策略要点**：
- Stage 1使用48万个图文对（来自MIMIC-CXR、CheXpert Plus、IU X-ray训练集的合集），14类病理标签由CheXpert labeler自动提取
- VMamba编码器用ImageNet预训练初始化，图像分辨率224×224灰度
- AdamW优化器，学习率1e-4，500步线性warm-up + cosine decay
- Stage 2中按数据集分别微调，LLM使用Phi-4

## 实验关键数据

| 数据集 | 指标 | 本文 | 之前SOTA (MambaXray) | 提升 |
|--------|------|------|----------|------|
| CheXpert Plus | BLEU-4 | 0.133 | 0.112 | +18.8% |
| CheXpert Plus | ROUGE-L | 0.291 | 0.276 | +5.4% |
| CheXpert Plus | CIDEr | 0.227 | 0.139 | +63.3% |
| CheXpert Plus | Precision | 0.394 | 0.377 | +4.5% |
| CheXpert Plus | Recall | 0.356 | 0.319 | +11.6% |
| CheXpert Plus | F1 | 0.361 | 0.335 | +7.8% |
| IU X-Ray | BLEU-4 | 0.187 | 0.185 | +1.1% |
| IU X-Ray | ROUGE-L | 0.384 | 0.371 | +3.5% |
| IU X-Ray | CIDEr | 0.634 | 0.524 | +21.0% |
| MIMIC-CXR | BLEU-4 | 0.131 | 0.133 | -1.5% |
| MIMIC-CXR | ROUGE-L | 0.291 | 0.289 | +0.7% |

### 消融实验要点

- **DASTs的贡献**：在CheXpert Plus上，加入DASTs+DVAF后BLEU-4从0.114提升到0.122，CIDEr从0.193提到0.206，说明疾病感知token确实带来了有意义的提升
- **DVAF vs 简单融合**：DVAF（0.122/0.288/0.206）显著优于简单拼接（0.110/0.279/0.188）和均值池化（0.112/0.285/0.190），验证了级联注意力融合的有效性
- **DMSR的贡献**：在DVAF基础上再加DMSR，CheXpert Plus的CIDEr从0.206跃升至0.227，IU X-Ray的CIDEr从0.597到0.634，说明检索增强对报告质量的提升非常显著
- 整体消融显示三个组件都有独立贡献，且组合后效果最好

## 亮点

- **疾病感知token的设计思路非常巧妙**：用可学习的token+交叉注意力+多标签分类来显式编码疾病语义，这个中间表示既是疾病检测的副产品，又是报告生成的语义桥梁，一举两得
- **双模态检索比纯视觉检索更合理**：同时考虑视觉相似度和疾病分类logits相似度，能够避免"看起来像但疾病不同"的检索错误
- **两阶段训练策略清晰合理**：Stage 1专注学习疾病感知表征和视觉-语言对齐，Stage 2利用这些表征做报告生成，职责分明
- **使用VMamba作为视觉编码器**：线性复杂度O(N)对比Transformer的O(N²)，在处理高分辨率医学图像时更高效
- **CheXpert Plus上的CIDEr提升高达63.3%**，说明生成的报告在术语使用的精确性和独特性上有很大进步

## 局限与展望

- **14个DAST固定对应CheXpert本体**：这个设计和CheXpert的14类标签绑定，无法覆盖更多疾病类别或适应其他标注体系，泛化能力存疑
- **MIMIC-CXR上提升有限**：在MIMIC-CXR这个最大最难的数据集上，BLEU-4甚至略低于MambaXray，CIDEr也偏低，作者解释是MIMIC-CXR报告风格多样，但这也可能暴露了方法在处理多样化写作风格时的不足
- **检索数据库的构建和维护成本**：DMSR需要预先计算训练集所有样本的视觉特征和疾病logits，存储和检索的效率在大规模部署时需要关注
- **Stage 1的48万训练数据来自三个数据集混合**：但没有讨论数据来源不同对学习质量的影响
- **没有和其他多疾病标签方案对比**：比如使用RadGraph等更细粒度的标注，可能比14类CheXpert标签提供更丰富的疾病语义

## 与相关工作的对比

- **vs MambaXray (CVPR'25)**：同样使用Mamba系列编码器，但MambaXray直接用Vim接LLM，没有显式的疾病感知机制。本文通过DASTs增加了中间语义层，在CheXpert Plus上大幅领先（CIDEr 0.227 vs 0.139），但在MIMIC-CXR上优势不明显
- **vs R2GenGPT**：R2GenGPT也用LLM做解码器（Llama2），但只做简单的视觉特征投影，没有疾病感知和检索增强。本文在几乎所有指标上都优于R2GenGPT
- **vs PromptMRG (AAAI'24)**：PromptMRG使用prompt引导加诊断结果，和本文的疾病感知思路有一定相似性，但粒度和实现方式不同。本文在大多数指标上领先
- **核心差异**：本文的独特之处在于将"疾病识别"和"报告生成"解耦为两个阶段，并通过DASTs建立显式的语义桥梁，而不是端到端地隐式学习

## 启发与关联

- DASTs的设计可以迁移到其他需要"类别感知"特征的任务中，比如在多标签场景下用可学习token去query视觉特征，相当于一种soft的类别提示
- 双模态检索的思路对任何RAG系统都有借鉴——不要只用一种模态做检索，结合任务相关的语义信号可以大幅提升检索质量
- 两阶段训练中"先学疾病+对齐，再学生成"的范式可以推广到其他医学报告生成任务（如病理报告、超声报告）
- 可以考虑把DAST的数量做成动态的，或者用层次化的疾病本体来组织token

## 评分

- 新颖性: ⭐⭐⭐⭐ 疾病感知语义token的设计有新意，双模态检索也不错，但两阶段框架和检索增强本身不算新
- 实验充分度: ⭐⭐⭐⭐ 三个数据集+消融实验+可视化，但MIMIC-CXR上的提升有限且未深入分析原因
- 写作质量: ⭐⭐⭐⭐ 结构清晰，方法描述详细，但某些公式（如对比损失）写得过于简略
- 价值: ⭐⭐⭐⭐ 在CheXpert Plus上的提升显著，DAST和双模态检索的思路有实际价值，但泛化性有待验证

<!-- RELATED:START -->

<div class="related-papers" markdown="1">

## 相关论文

- [\[AAAI 2026\] PriorRG: Prior-Guided Contrastive Pre-training and Coarse-to-Fine Decoding for Chest X-ray Report Generation](priorrg_prior-guided_contrastive_pre-training_and_coarse-to-fine_decoding_for_ch.md)
- [\[AAAI 2026\] Human-in-the-Loop Interactive Report Generation for Chronic Disease Adherence](human-in-the-loop_interactive_report_generation_for_chronic_disease_adherence.md)
- [\[CVPR 2026\] Phrase-grounded APO for Improving Chest X-ray Report Generation](../../CVPR2026/medical_imaging/phrase-grounded_apo_for_improving_chest_x-ray_report_generation.md)
- [\[CVPR 2026\] BiOTPrompt: Bidirectional Optimal Transport Guided Prompting for Disease Evolution-aware Radiology Report Generation](../../CVPR2026/medical_imaging/biotprompt_bidirectional_optimal_transport_guided_prompting_for_disease_evolutio.md)
- [\[CVPR 2026\] DARC: Dual Adjustment Reasoning with Counterfactuals for Trustworthy Chest X-ray Classification](../../CVPR2026/medical_imaging/darc_dual_adjustment_reasoning_with_counterfactuals_for_trustworthy_chest_x-ray_.md)

</div>

<!-- RELATED:END -->
