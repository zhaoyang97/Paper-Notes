---
title: >-
  [论文解读] ShifCon: Enhancing Non-Dominant Language Capabilities with a Shift-based Multilingual Contrastive Framework
description: >-
  [ACL 2025][多语言/翻译][Multilingual LLM] 提出 ShifCon 框架，通过将非优势语言的表示 shift 到优势语言子空间以获取更丰富的模型知识，再 shift 回原语言子空间进行生成，结合多语言对比学习，显著提升低资源语言的表现。 领域现状： - LLM 展现了强大的多语言能力…
tags:
  - "ACL 2025"
  - "多语言/翻译"
  - "Multilingual LLM"
  - "Language Subspace"
  - "Shift Projection"
  - "对比学习"
  - "Non-Dominant Language"
---

[![在线阅读](https://img.shields.io/badge/%E5%9C%A8%E7%BA%BF%E9%98%85%E8%AF%BB-papernotes.org-1f6feb?style=flat-square&logo=readthedocs&logoColor=white)](https://papernotes.org/ACL2025/multilingual_mt/shifcon_nondominant_language/)  
📖 在 [papernotes.org](https://papernotes.org/ACL2025/multilingual_mt/shifcon_nondominant_language/) 阅读本文：支持目录导航、公式/图表渲染与全站搜索。

# ShifCon: Enhancing Non-Dominant Language Capabilities with a Shift-based Multilingual Contrastive Framework

**会议**: ACL 2025  
**arXiv**: [2410.19453](https://arxiv.org/abs/2410.19453)  
**代码**: 无  
**领域**: LLM NLP / 多语言  
**关键词**: Multilingual LLM, Language Subspace, Shift Projection, Contrastive Learning, Non-Dominant Language  
**网页版**: [https://papernotes.org/ACL2025/multilingual_mt/shifcon_nondominant_language/](https://papernotes.org/ACL2025/multilingual_mt/shifcon_nondominant_language/)  

## 一句话总结

提出 ShifCon 框架，通过将非优势语言的表示 shift 到优势语言子空间以获取更丰富的模型知识，再 shift 回原语言子空间进行生成，结合多语言对比学习，显著提升低资源语言的表现。

## 研究背景与动机

**领域现状**:
   - LLM 展现了强大的多语言能力，但优势语言（如英语）和非优势语言之间存在显著性能差距
   - 这种差距主要源于预训练数据中各语言的严重不均衡（英语数据远多于其他语言）
   - 常见的缓解策略是将优势语言数据翻译为非优势语言，进行多语言监督微调（MSFT）

**现有痛点**:
   - 高质量非优势语言数据标注成本高昂
   - 翻译误差会在后续流程中传播
   - MSFT 受限于数据规模，效果有天花板
   - 即使中间层的表示看似语言无关（language-agnostic），但通过 LDA 可视化发现不同语言仍占据不同子空间

**核心矛盾**:
   - 模型的大部分知识以优势语言格式编码在参数中，非优势语言的表示难以有效访问这些知识
   - 但生成输出时又必须使用目标语言的特定信息（language-specific information），不能简单地在优势语言空间中完成所有处理

**本文目标**
   - 在有限的 MSFT 数据条件下，通过操作模型内部的语言表示来提升非优势语言的性能

**切入角度**:
   - 从模型内部表示空间出发，利用语言向量（language vectors）在语言子空间之间进行 shift 操作
   - 结合子空间距离度量自动确定最优 shift 层

**核心 idea**:
   - 将非优势语言的表示"借道"优势语言子空间获取丰富知识，再"回到"原语言子空间完成生成

## 方法详解

### 整体框架

ShifCon 包含两个核心模块：
1. **Shift Projection**：包括 shift-toward（向优势语言空间映射）和 shift-backward（映射回原语言空间）
2. **Multilingual Contrastive Learning (MCL)**：增强 shift 后表示与优势语言表示的对齐

### 关键设计

1. **Shift-toward Projection (前向映射)**:

    - 功能：在第 L_to 层，将非优势语言 l 的表示映射到优势语言（英语）子空间
    - 核心公式：h̃_l^{L_to} = h_l^{L_to} - v_l^{L_to} + v_d^{L_to}
    - 即：减去原语言向量，加上优势语言向量
    - 语言向量 v_l^i 通过在模型第 i 层对该语言的句子表示取均值获得
    - 设计动机：非优势语言的表示进入优势语言子空间后，可以更好地访问模型参数中以优势语言格式编码的知识

2. **Shift-backward Projection (后向映射)**:

    - 功能：在第 L_bk 层，将 dominant-like 表示映射回原语言子空间
    - 核心公式：h'_l^{L_bk} = h̃_l^{L_bk} - v_d^{L_bk} + v_l^{L_bk}
    - 设计动机：语言特定信息对生成目标语言的输出至关重要，必须在生成前恢复

3. **Language Subspace Distance (子空间距离度量)**:

    - 功能：自动确定 shift-toward 和 shift-backward 的最优层位置
    - 核心思路：使用基于 Riemannian 距离的度量方法衡量 dominant-like 子空间与优势语言子空间的对齐程度
    - 公式：Dist(S^{D'}, S^D) = sqrt(Σ log²(λᵢ)) + ||μ_{D'} - μ_D||₂
    - 通过 SVD 获取各语言子空间的主方向，选取距离最小的连续层区域（低子空间距离区域）
    - 排序距离取 top-β%（如 30%），发现这些层在不同模型中都是连续的中间层

4. **Multilingual Contrastive Learning (MCL)**:

    - 功能：进一步对齐 dominant-like 表示与优势语言对应表示
    - 核心思路：使用多语言翻译对作为正样本，推近非优势语言的 dominant-like 表示与优势语言表示，推远其他表示
    - 设计动机：仅靠 shift projection 不足以完全对齐表示空间，MCL 提供更强的对齐信号

### 损失函数 / 训练策略

- MCL 使用标准对比学习损失
- 训练数据：少量 MSFT 数据 + FLORES 翻译数据用于计算语言向量
- 重要发现：直接在原始表示（非 shift 后）上使用 MCL 会损害语言特定信息，影响目标语言生成

## 实验关键数据

### 主实验

在 Llama-2 7B 上的结果（高资源语言 vs 低资源语言）：

| 方法 | MGSM-High | MGSM-Low | FLORES(en→xx)-High | FLORES(en→xx)-Low |
|------|-----------|----------|--------------------|--------------------|
| Base | 35.2 | 5.1 | 33.5 | 15.9 |
| +MSFT | 44.9 | 29.5 | 34.7 | 18.4 |
| +AFP | 46.3 | 31.7 | 35.2 | 19.1 |
| **+ShifCon** | **48.2** | **35.1** | **35.6** | **19.7** |

- 低资源语言 MGSM：从 5.1 提升到 35.1（在 MSFT 基础上 +18.9%）
- ShifCon 在所有任务和语言设置上均优于 MSFT 和 AFP

**其他模型**（XGLM 7.5B 也有类似改进）

### 关键发现

1. **低资源语言获益最大**：ShifCon 对低资源语言的提升远大于高资源语言
2. **中间层是最优 shift 区域**：通过子空间距离度量，发现中间层的语言子空间距离最小
3. **连续性质**：低子空间距离层在不同模型、不同规模上都是连续的一段中间层
4. **MCL 必须在 shift 后的表示上进行**：直接对原始表示做对比学习会破坏语言特定信息
5. **β=30% 是较优选择**：低子空间距离区域覆盖约 30% 的模型层效果最佳
6. **推测：低距离层主要做信息聚合**：这些层可能侧重于跨语言的语义融合

## 亮点与洞察

- **直觉驱动的优雅设计**：将不同语言的表示空间理解为可通过向量平移进行转换的子空间，简单但有效
- **子空间距离度量的贡献**：提供了一种原则性的方法来自动选择最优 shift 层，避免了盲目搜索
- **对 LLM 多语言内部机制的深入理解**：
    - 即使表面看来 language-agnostic 的中间层，在另一个投影方向上仍保留语言特定信息
    - 模型知识更多以优势语言格式编码在参数中
- **实用价值高**：无需额外的多语言数据标注，仅利用已有的 MSFT 数据即可显著改善

## 局限与展望

1. 语言向量通过简单均值池化获得，更精细的语言表示提取方法可能更有效
2. shift 操作假设语言子空间间的关系是线性的（向量加减），实际可能更复杂
3. MCL 使用翻译对作为正样本，翻译质量直接影响对比学习效果
4. 主要在 7B 规模模型上验证，更大模型的效果和最优超参数可能不同
5. 生成和分类任务的提升幅度有差异，跨任务的鲁棒性有待提高
6. 计算语言向量需要一定量的该语言数据，对于极低资源语言可能不适用

## 相关工作与启发

- **语言向量相关工作** (Libovický et al., 2020; Xu et al., 2023; Tang et al., 2024)：语言向量作为子空间映射的有效工具
- **MSFT 方法** (Chen et al., 2023; Zhang et al., 2023)：标准的多语言微调方法，是本文的 baseline
- **LLM 内部表示对齐** (Yoon et al., 2024; Li et al., 2024)：通过内部表示对齐提升多语言性能
- 启发：LLM 的多语言能力不仅取决于数据量，还可以通过操作内部表示空间来增强

## 评分

- 新颖性: ⭐⭐⭐⭐ — shift projection + 子空间距离度量的组合较新，但语言向量操作本身不新
- 实验充分度: ⭐⭐⭐⭐⭐ — 多模型、多任务、多语言（高/低资源）、丰富的消融实验
- 写作质量: ⭐⭐⭐⭐ — 框架图清晰，LDA 可视化直观，数学形式化完整
- 价值: ⭐⭐⭐⭐⭐ — 对低资源多语言 LLM 有重要实用价值

<!-- RELATED:START -->

<div class="related-papers" markdown="1">

## 相关论文

- [\[ACL 2025\] Just Go Parallel: Improving the Multilingual Capabilities of Large Language Models](just_go_parallel_improving_the_multilingual_capabilities_of_large_language_model.md)
- [\[ACL 2025\] Cross-Lingual Representation Alignment Through Contrastive Image-Caption Tuning](cross-lingual_representation_alignment_through_contrastive_image-caption_tuning.md)
- [\[ACL 2025\] Alleviating Distribution Shift in Synthetic Data for Machine Translation Quality Estimation](alleviating_distribution_shift_in_synthetic_data_for_machine_translation_quality.md)
- [\[AAAI 2026\] How Does Alignment Enhance LLMs' Multilingual Capabilities? A Language Neurons Perspective](../../AAAI2026/multilingual_mt/how_does_alignment_enhance_llms_multilingual_capabilities_a_language_neurons_per.md)
- [\[ACL 2025\] Group then Scale: Dynamic Mixture-of-Experts Multilingual Language Model](group_then_scale_dynamic_mixture-of-experts_multilingual_language_model.md)

</div>

<!-- RELATED:END -->
