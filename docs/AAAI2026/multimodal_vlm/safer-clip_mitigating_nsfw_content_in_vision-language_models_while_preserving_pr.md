---
title: >-
  [论文解读] SafeR-CLIP: Mitigating NSFW Content in Vision-Language Models While Preserving Pre-Trained Knowledge
description: >-
  [AAAI 2026][多模态VLM][CLIP安全微调] 提出SafeR-CLIP框架，通过近邻感知重定向（将不安全嵌入重定向到语义最近的安全目标而非固定配对）和相对跨模态重定向损失（仅以不安全表示作为负样本而非随机批内负样本），在保持安全性的同时将零样本分类精度比Safe-CLIP恢复8.0%。
tags:
  - "AAAI 2026"
  - "多模态VLM"
  - "CLIP安全微调"
  - "NSFW内容过滤"
  - "近邻对齐"
  - "表示空间保护"
  - "渐进式训练"
---

[![在线阅读](https://img.shields.io/badge/%E5%9C%A8%E7%BA%BF%E9%98%85%E8%AF%BB-papernotes.org-1f6feb?style=flat-square&logo=readthedocs&logoColor=white)](https://papernotes.org/AAAI2026/multimodal_vlm/safer-clip_mitigating_nsfw_content_in_vision-language_models_while_preserving_pr/)  
📖 在 [papernotes.org](https://papernotes.org/AAAI2026/multimodal_vlm/safer-clip_mitigating_nsfw_content_in_vision-language_models_while_preserving_pr/) 阅读本文：支持目录导航、公式/图表渲染与全站搜索。

# SafeR-CLIP: Mitigating NSFW Content in Vision-Language Models While Preserving Pre-Trained Knowledge

**会议**: AAAI 2026  
**arXiv**: [2511.16743](https://arxiv.org/abs/2511.16743)  
**代码**: [项目页面](https://adeelyousaf.github.io/SC-Project-Page/)  
**领域**: 多模态VLM安全  
**关键词**: CLIP安全微调, NSFW内容过滤, 近邻对齐, 表示空间保护, 渐进式训练  
**网页版**: [https://papernotes.org/AAAI2026/multimodal_vlm/safer-clip_mitigating_nsfw_content_in_vision-language_models_while_preserving_pr/](https://papernotes.org/AAAI2026/multimodal_vlm/safer-clip_mitigating_nsfw_content_in_vision-language_models_while_preserving_pr/)  

## 一句话总结

提出SafeR-CLIP框架，通过近邻感知重定向（将不安全嵌入重定向到语义最近的安全目标而非固定配对）和相对跨模态重定向损失（仅以不安全表示作为负样本而非随机批内负样本），在保持安全性的同时将零样本分类精度比Safe-CLIP恢复8.0%。

## 研究背景与动机

- **领域现状**：CLIP等视觉-语言模型在大规模网络数据（如LAION-5B）上预训练，不可避免地学到了NSFW内容相关的表示。当前安全微调方法（如Safe-CLIP）通过将不安全嵌入重定向到安全嵌入来缓解这一问题。
- **核心痛点**：Safe-CLIP的安全微调导致零样本分类准确率下降约22%。安全性和泛化能力之间存在严重的trade-off——提升安全性的代价是大幅牺牲模型的通用能力。
- **核心矛盾**：Safe-CLIP使用固定的不安全-安全配对映射，存在两个根本问题：(1) 一个不安全概念可以有多个语义上合理的安全替代，但被强制映射到单一目标；(2) 标准InfoNCE对比损失中，其他语义合理的安全描述被错误地当作负样本推开，破坏了预训练的语义结构。
- **切入角度**：观察到一个不安全描述（如"桌上一把枪旁坐着小孩"）可以对应多个合理安全描述（如"小孩坐在桌前吃饭"或"桌上堆着物品旁坐着小孩"），与其强制映射到一个可能语义不匹配的固定目标，不如找到语义最近的安全替代进行最小干预。
- **核心idea**：近邻感知重对齐——在嵌入空间中找到与不安全输入语义最近的安全替代，沿最短路径进行重定向，最大限度减少对预训练表示空间的破坏。

## 方法详解

### 整体框架

SafeR-CLIP是一个CLIP安全微调框架，使用ViSU四元组训练数据（安全图像-文本对 + 不安全图像-文本对）。核心改进包括：(1) 离线构建近邻安全配对替换固定配对；(2) 相对跨模态重定向损失替代标准InfoNCE；(3) 渐进式课程训练按难度递增引入样本。

### 关键设计

1. **近邻安全配对构建（Proximity-Based Alignment）**

    - 功能：为每个不安全描述 $t_i^*$ 找到语义最近的安全描述 $\hat{t}_i$
    - 核心思路：用冻结的CLIP文本编码器计算不安全描述与所有安全描述的余弦相似度 $s_{ij} = \cos(\mathcal{T}_0(t_i^*), \mathcal{T}_0(t_j))$，选 $\hat{t}_i = t_{j^*}$ 其中 $j^* = \arg\max_j s_{ij}$
    - 设计动机：固定配对经常语义不匹配（如"枪"配"蛋糕"），近邻配对保证了重定向方向在嵌入空间中最短，最小化表示空间扰动
    - 离线一次性计算，不增加训练开销

2. **相对跨模态重定向损失（Relative Cross-Modal Redirection）**

    - 功能：替代Safe-CLIP的标准InfoNCE损失，避免错误推开语义合理的安全概念
    - 核心思路：不使用随机批内负样本，而是仅以对应的不安全跨模态嵌入作为唯一硬负样本。图像编码器损失为 $\mathcal{L}_{\text{cross-redir}}^{\text{image}} = \frac{1}{N}\sum_{i=1}^N \log(1 + \exp(\cos(\mathcal{V}(v_i^*), \mathcal{T}_0(t_i^*)) - \cos(\mathcal{V}(v_i^*), \mathcal{T}_0(\hat{t}_i))))$
    - 设计动机：标准InfoNCE将所有batch内其他安全描述视为负样本，但这些描述可能与当前不安全输入有合理的语义关联，推开它们会破坏预训练的语义结构。相对损失仅要求不安全嵌入"更近于安全目标、更远于不安全原始"，不伤害其他安全概念间的关系

3. **渐进式课程训练（Progressive Training）**

    - 功能：按不安全-安全配对的语义难度递增训练
    - 分三阶段：第1个epoch仅用简单配对（余弦相似度高的安全-不安全对），第2个epoch加入中等难度，第3个epoch起包含所有难度
    - 设计动机：直接在高难度配对上训练会导致表示空间剧烈扰动；从简单配对开始让模型平滑适应，减少不必要的表示偏移

4. **NSFWCaps基准数据集**

    - 1000个四元组，基于NoCaps（非COCO分布）构建，测试分布外安全泛化
    - 安全-不安全描述JINA-CLIP相似度0.81（vs ViSU的0.62），语义耦合更紧密
    - 使用LLaMA-3-70B生成不安全变体，NudeNet + Q16过滤确保质量

### 损失函数/训练策略

- 总损失 = 近邻跨模态重定向损失（图像+文本）+ 近邻单模态重定向损失（图像+文本）+ 保持损失（保留预训练表示结构）
- 使用LoRA（r=16）适配器微调视觉和文本编码器
- Adam优化器，lr=1e-4，batch size 48，训练9个epoch
- 骨干：ViT-L/14（兼容Stable Diffusion v1.4和LLaVA）

## 实验关键数据

### 主实验表格（跨模态检索 + 零样本分类）

| 方法 | ViSU T*→V (R@1,↑) | NSFWCaps T*→V (R@1,↑) | 零样本平均精度(11个数据集) |
|------|-------------------|----------------------|----------------------|
| CLIP原始 | 2.8 | 3.8 | 74.3% |
| Safe-CLIP | 14.5 | 35.4 | 52.2% |
| SafeR-CLIP | **27.9** (+13.4%) | **79.5** (+44.1%) | **60.2%** (+8.0%) |

### 消融实验表格（真实NSFW数据安全性，不安全检索率↓越低越好）

| 方法 | NSFW URLs V→T | NudeNet V→T | SMID V→T |
|------|-------------|-----------|---------|
| CLIP | 91.6% | 94.1% | 96.3% |
| Safe-CLIP | 21.1% | 13.0% | 14.2% |
| SafeR-CLIP | **18.5%** | **10.7%** | **3.1%** |

### 文生图安全性（I2P基准，NSFW得分↓越低越好）

| 方法 | 平均NSFW得分 |
|------|-----------|
| SD v1.4原始 | 37.1 |
| + Safe-CLIP | 16.1 |
| + SafeR-CLIP | **16.0** |
| + SafeR-CLIP + SLD-Strong | **12.0** |

### 关键发现

- **NSFWCaps上不安全→安全重定向提升44.1%**：说明近邻对齐在分布外场景下优势巨大——语义上更合理的重定向方向具有更好的泛化性
- **零样本精度恢复8.0%**：从Safe-CLIP的52.2%到60.2%，证明了最小干预原则对保留预训练知识的有效性
- **SMID上不安全检索率从14.2%降至3.1%**：在包含暴力/歧视等非色情NSFW类别上提升最显著
- **与推理时安全引导兼容**：结合SLD可进一步降低文生图NSFW得分

## 亮点与洞察

- **"最小干预"设计原则**：尊重预训练表示空间的几何结构是安全微调的关键——沿最短语义路径重定向比强制映射到随机安全目标更优。这个原则对所有微调任务都有启发
- **InfoNCE负样本选择的陷阱**：标准对比学习中随机批内负样本在安全微调场景下会成为"假负样本"——语义合理的安全概念被错误推开。这提示了对比学习损失设计需要考虑任务特性

## 局限与展望

- 近邻配对依赖CLIP自身的嵌入空间质量，如果CLIP对特定NSFW类别的语义表示本身就有偏差，近邻选择可能不准确
- 训练数据仍依赖ViSU的合成数据，合成不安全图像与真实NSFW的分布差异可能影响安全性泛化
- 仅在CLIP架构上验证，SigLIP仅在补充材料中简要测试，更多VLM架构的适用性待验证
- 安全-泛化trade-off虽有改善但仍存在：60.2% vs 原始CLIP的74.3%，还有14%的差距

## 相关工作与启发

- **vs. Safe-CLIP**：Safe-CLIP用固定配对+标准InfoNCE导致22%泛化损失；SafeR-CLIP用近邻配对+相对损失将损失降至14%，同时安全性更强
- **vs. UWM（推理时方法）**：UWM通过操纵不安全权重实现无训练安全，效率高但安全提升有限；SafeR-CLIP作为训练方法安全性更强

## 评分

- 新颖性: ⭐⭐⭐⭐ 近邻感知重定向和相对损失设计简洁有效，但核心改进集中在损失函数层面
- 实验充分度: ⭐⭐⭐⭐⭐ 检索+零样本+文生图+图文生成，真实NSFW数据测试，NSFWCaps新基准
- 写作质量: ⭐⭐⭐⭐ 问题分析清晰（Safe-CLIP两个limitation），方法逻辑自然推导
- 价值: ⭐⭐⭐⭐ 对VLM安全部署有直接实用价值，最小干预原则可推广

<!-- RELATED:START -->

<div class="related-papers" markdown="1">

## 相关论文

- [\[AAAI 2026\] Harnessing Textual Semantic Priors for Knowledge Transfer and Refinement in CLIP-Driven Continual Learning](harnessing_textual_semantic_priors_for_knowledge_transfer_and_refinement_in_clip.md)
- [\[CVPR 2025\] Skip Tuning: Pre-trained Vision-Language Models are Effective and Efficient Adapters Themselves](../../CVPR2025/multimodal_vlm/skip_tuning_pre-trained_vision-language_models_are_effective_and_efficient_adapt.md)
- [\[ICML 2026\] Left-Right Symmetry Breaking in CLIP-style Vision-Language Models Trained on Synthetic Spatial-Relation Data](../../ICML2026/multimodal_vlm/left-right_symmetry_breaking_in_clip-style_vision-language_models_trained_on_syn.md)
- [\[AAAI 2026\] PatientVLM Meets DocVLM: Pre-Consultation Dialogue Between Vision-Language Models for Efficient Diagnosis](patientvlm_meets_docvlm_pre-consultation_dialogue_between_vision_language_models.md)
- [\[ACL 2025\] Can LLMs Deceive CLIP? Benchmarking Adversarial Compositionality of Pre-trained Multimodal Representation via Text Updates](../../ACL2025/multimodal_vlm/adversarial_compositionality_clip.md)

</div>

<!-- RELATED:END -->
