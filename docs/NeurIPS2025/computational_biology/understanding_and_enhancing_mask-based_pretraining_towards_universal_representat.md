---
title: >-
  [论文解读] Understanding and Enhancing Mask-Based Pretraining towards Universal Representations
description: >-
  [NEURIPS2025][计算生物][masked autoencoder] 用高维线性回归理论精确刻画了 mask-based pretraining 中掩码率对测试风险的影响（偏差-方差分解），揭示了最优掩码率依赖于任务和模型大小，并据此提出 R2MAE（随机随机掩码），在视觉、语言、DNA、单细胞模型上一致超越固定掩码率。
tags:
  - "NEURIPS2025"
  - "计算生物"
  - "masked autoencoder"
  - "pretraining theory"
  - "random matrix theory"
  - "bias-variance tradeoff"
  - "R2MAE"
---

[![在线阅读](https://img.shields.io/badge/%E5%9C%A8%E7%BA%BF%E9%98%85%E8%AF%BB-papernotes.org-1f6feb?style=flat-square&logo=readthedocs&logoColor=white)](https://papernotes.org/NeurIPS2025/computational_biology/understanding_and_enhancing_mask-based_pretraining_towards_universal_representat/)  
📖 在 [papernotes.org](https://papernotes.org/NeurIPS2025/computational_biology/understanding_and_enhancing_mask-based_pretraining_towards_universal_representat/) 阅读本文：支持目录导航、公式/图表渲染与全站搜索。

# Understanding and Enhancing Mask-Based Pretraining towards Universal Representations

**会议**: NEURIPS2025  
**arXiv**: [2509.21650](https://arxiv.org/abs/2509.21650)  
**代码**: 无  
**领域**: 计算生物  
**关键词**: masked autoencoder, pretraining theory, random matrix theory, bias-variance tradeoff, R2MAE  
**网页版**: [https://papernotes.org/NeurIPS2025/computational_biology/understanding_and_enhancing_mask-based_pretraining_towards_universal_representat/](https://papernotes.org/NeurIPS2025/computational_biology/understanding_and_enhancing_mask-based_pretraining_towards_universal_representat/)  

## 一句话总结
用高维线性回归理论精确刻画了 mask-based pretraining 中掩码率对测试风险的影响（偏差-方差分解），揭示了最优掩码率依赖于任务和模型大小，并据此提出 R2MAE（随机随机掩码），在视觉、语言、DNA、单细胞模型上一致超越固定掩码率。

## 研究背景与动机

### 领域现状

**领域现状**：领域现状**：mask-based pretraining（BERT 15%、MAE 75%）是 NLP/CV/生物信息学的主流自监督范式，但为什么不同领域的最优掩码率差异如此之大，理论上并不清楚。

**现有痛点**：(1) BERT 用 15%，MAE 用 75%——为什么？(2) 最优掩码率随下游任务和模型大小变化；(3) 现有理论无法统一解释不同域的定量行为。

**核心矛盾**：掩码太少→学不到特征关联；掩码太多→信息不足。最优平衡点在哪里？

**本文目标** 精确刻画掩码率与性能的定量关系，解释最优掩码率为何依赖于任务/模型大小，并设计更好的掩码策略。

**切入角度**：将 mask pretraining 简化为高维最小范数线性回归，用随机矩阵理论推导闭式测试风险。

**核心 idea**：mask pretraining 的行为用偏差-方差分解完全解释，理论指导的随机掩码率比固定掩码率更好。

## 方法详解

### 整体框架
将 mask autoencoding 的每个特征重建建模为高维线性回归。掩码率 $p$ 同时控制有效样本数和协变量稀疏度，通过 ridgeless 回归的偏差-方差分解揭示最优 $p$。

### 关键设计

1. **等方差模型（Theorem 1）**：$\Sigma = I$ 时测试风险有闭式。欠参数化时风险随 $p$ 单调增；过参数化时非单调——存在最优掩码率。

2. **尖峰协方差模型（Corollary 1）**：特征有相关性时，掩码的真正好处出现——模型被迫学习特征依赖关系。最优掩码率取决于信噪比、过参数化比、信号方向与主成分的对齐度。

3. **R2MAE**：训练时从 $[p_{\min}, p_{\max}]$ 均匀采样掩码率。强制模型学习多尺度特征——高掩码率捕捉全局结构，低掩码率捕捉局部细节。

### 关键理论发现
- 掩码仅在过参数化时有益
- 最优掩码率依赖于模型大小（更大模型需要更高掩码率）
- 掩码强制特征幅度差异，有助于学习判别性表示

## 实验关键数据

### 主实验

| 域 | 模型 | 固定最优掩码率 | R2MAE | 说明 |
|-----|------|-------------|-------|------|
| 视觉 | ViT-B MAE | 75% | **超越** | 显著提升 |
| 语言 | BERT | 15% | **超越** | 中等提升 |
| DNA | DNABERT | 15% | **超越** | 显著提升 |
| 单细胞 | scBERT | 15% | **超越** | 显著提升 |

### 关键发现
- 理论预测与实际行为高度吻合——线性模型预测的曲线形状在 MLP/CNN/Transformer 上都复现
- R2MAE 的核心是多尺度特征学习
- 生物数据上提升尤其显著（首个成功的掩码策略改进）

## 亮点与洞察
- **偏差-方差分解完全解释 mask pretraining**——将复杂现象归约为经典统计概念
- **R2MAE 极简**：只需修改一行代码（掩码率从常数变为随机采样）
- 跨域统一的理论和方法

## 局限与展望
- 线性模型假设与实际深度非线性模型有差距
- 未覆盖自回归 pretraining
- R2MAE 的区间范围仍需调参

## 相关工作与启发
- **vs Kong et al. (2024)**: 他们解释了最优掩码率存在性，本文给出精确量化
- **vs MAE (He et al.)**: MAE 经验发现 75% 最优，本文理论解释了原因

## 评分
- 新颖性: ⭐⭐⭐⭐⭐ 首个精确量化 mask pretraining 行为的理论框架
- 实验充分度: ⭐⭐⭐⭐⭐ 四个域多种架构验证
- 写作质量: ⭐⭐⭐⭐ 理论推导清晰
- 价值: ⭐⭐⭐⭐⭐ 理论和实用价值兼具

<!-- RELATED:START -->

<div class="related-papers" markdown="1">

## 相关论文

- [\[NeurIPS 2025\] Mol-LLaMA: Towards General Understanding of Molecules in Large Molecular Language Models](mol-llama_towards_general_understanding_of_molecules_in_large_molecular_language.md)
- [\[ICML 2025\] ExLM: Rethinking the Impact of \[MASK\] Tokens in Masked Language Models](../../ICML2025/computational_biology/exlm_rethinking_the_impact_of_mask_tokens_in_masked_language_models.md)
- [\[NeurIPS 2025\] Learning Repetition-Invariant Representations for Polymer Informatics](learning_repetition-invariant_representations_for_polymer_informatics.md)
- [\[NeurIPS 2025\] Diffusion Generative Modeling on Lie Group Representations](diffusion_generative_modeling_on_lie_group_representations.md)
- [\[NeurIPS 2025\] GFlowNets for Learning Better Drug-Drug Interaction Representations](gflownets_for_learning_better_drug-drug_interaction_representations.md)

</div>

<!-- RELATED:END -->
