---
title: >-
  [论文解读] GOAL: Geometrically Optimal Alignment for Continual Generalized Category Discovery
description: >-
  [AAAI 2026][自监督学习][continual generalized category discovery] 基于 Neural Collapse 理论，使用固定等角紧框架（ETF）分类器替代动态分类器，通过监督对齐和置信度引导的无监督对齐实现持续泛化类别发现，在四个基准上遗忘率降低 16.1%、新类发现提升 3.2%。
tags:
  - "AAAI 2026"
  - "自监督学习"
  - "continual generalized category discovery"
  - "Neural Collapse"
  - "ETF classifier"
  - "forgetting mitigation"
  - "confidence-guided alignment"
---

[![在线阅读](https://img.shields.io/badge/%E5%9C%A8%E7%BA%BF%E9%98%85%E8%AF%BB-papernotes.org-1f6feb?style=flat-square&logo=readthedocs&logoColor=white)](https://papernotes.org/AAAI2026/self_supervised/goal_geometrically_optimal_alignment_for_continual_generalized_category_discover/)  
📖 在 [papernotes.org](https://papernotes.org/AAAI2026/self_supervised/goal_geometrically_optimal_alignment_for_continual_generalized_category_discover/) 阅读本文：支持目录导航、公式/图表渲染与全站搜索。

# GOAL: Geometrically Optimal Alignment for Continual Generalized Category Discovery

**会议**: AAAI 2026  
**arXiv**: [2602.19872](https://arxiv.org/abs/2602.19872)  
**代码**: 无  
**领域**: LLM评测  
**关键词**: continual generalized category discovery, Neural Collapse, ETF classifier, forgetting mitigation, confidence-guided alignment  
**网页版**: [https://papernotes.org/AAAI2026/self_supervised/goal_geometrically_optimal_alignment_for_continual_generalized_category_discover/](https://papernotes.org/AAAI2026/self_supervised/goal_geometrically_optimal_alignment_for_continual_generalized_category_discover/)  

## 一句话总结
基于 Neural Collapse 理论，使用固定等角紧框架（ETF）分类器替代动态分类器，通过监督对齐和置信度引导的无监督对齐实现持续泛化类别发现，在四个基准上遗忘率降低 16.1%、新类发现提升 3.2%。

## 研究背景与动机

**领域现状**：持续泛化类别发现（C-GCD）要求模型在持续接收无标注数据时识别新类别同时保持旧类别性能。现有方法如 Happy 使用熵正则化和原型重采样，MetaGCD 用元学习。

**现有痛点**：现有 C-GCD 框架依赖动态优化的分类器头或类原型，导致两个核心问题：（1）灾难性遗忘——新类训练覆盖旧知识；（2）类别混淆——缺乏几何约束导致相似类别决策边界模糊。

**核心矛盾**：动态分类器更新导致优化目标在不同 session 间不一致，既要学新又要记旧，但优化目标本身在变。

**本文目标** 能否预定义一个最优的统一几何结构，让所有类别始终向固定方向对齐？

**切入角度**：Neural Collapse 现象表明，训练良好的分类器最终会将特征组织成等角紧框架（ETF），类均值最大分离、类内方差趋于零。

**核心 idea**：用固定 ETF 分类器作为全局几何锚点，让所有 session 中的特征对齐到预定义的最优方向。

## 方法详解

### 整体框架

GOAL 分为基础 session 和增量 session。基础 session 用有标注数据训练特征编码器对齐到固定 ETF 原型；增量 session 接收无标注数据，通过置信度筛选和聚类将新类样本对齐到未使用的 ETF 方向。整个过程不需要存储样本缓冲区或更新原型。

### 关键设计

1. **固定 ETF 原型集（Predefined ETF Prototypes）**

    - 功能：预定义 $K$ 个等角紧框架原型 $\mathbf{P} = \{p_1, \ldots, p_K\}$，作为所有类别的固定对齐目标
    - 核心思路：构造满足 $p_k^\top p_j = -\frac{1}{K-1}$（$k \neq j$）的单位向量集，确保所有类别间角距相等且最大化分离
    - 设计动机：Neural Collapse (NC2) 表明最优分类器结构就是 simplex ETF，直接用它作为固定目标可避免动态优化带来的不一致性

2. **监督对齐（Base Session）**

    - 功能：在有标注的基础阶段将特征对齐到对应的 ETF 方向
    - 核心思路：对齐损失 $\mathcal{L}_{\text{Align}}^s = -\frac{1}{N} \sum_{i} \langle \hat{e}_i, p_{y_i} \rangle$ 加上监督对比损失 $\mathcal{L}_{\text{rep}}^s$ 和标准交叉熵 $\mathcal{L}_{\text{cls}}$
    - 设计动机：三个损失协同——ETF 对齐确保全局结构、对比学习增强类内紧凑、交叉熵训练可参数化分类器

3. **置信度引导的无监督 ETF 对齐（Incremental Sessions）**

    - 功能：从无标注数据中发现新类别并对齐到未使用的 ETF 方向
    - 核心思路：分三步——（1）KMeans 聚类初始化新类权重，选择与旧分类器相似度最低的聚类中心；（2）按预测熵排序选取 top-$\alpha\%$ 高置信度样本；（3）高置信度样本通过聚类匹配到未分配 ETF 原型，用 $\mathcal{L}_{\text{Align}}^u$ 对齐
    - 设计动机：ETF 结构中有大量预留方向，新类只需"占用"新方向即可，不会影响旧类的对齐目标

### 损失函数 / 训练策略

- 基础 session：$\mathcal{L}_{Base} = \mathcal{L}_{\text{Align}}^s + \mathcal{L}_{\text{rep}}^{Base} + \mathcal{L}_{\text{cls}}$
- 增量 session：$\mathcal{L}_{Inc} = \mathcal{L}_{\text{Align}}^u + \mathcal{L}_{\text{rep}}^{Inc} + \mathcal{L}_{\text{cls}}^u$，其中 $\mathcal{L}_{\text{cls}}^u$ 使用伪标签的交叉熵加均值预测的熵正则化
- 无需存储旧样本，无需更新 ETF 原型

## 实验关键数据

### 主实验（5 阶段 C-GCD，4 个基准）

| 数据集 | 指标 | GOAL | Happy (之前SOTA) | 提升 |
|--------|------|------|----------|------|
| CIFAR-100 | Avg All Acc | 72.1% | 69.0% | +3.1% |
| TinyImageNet | Avg All Acc | 67.1% | 65.6% | +1.5% |
| CUB-200 | Avg All Acc | 69.9% | 68.9% | +1.0% |
| ImageNet-100 | Avg All Acc | 85.9% | 85.0% | +0.9% |

### 遗忘与发现指标

| 数据集 | $\mathcal{M}_f \downarrow$ GOAL / Happy | $\mathcal{M}_d \uparrow$ GOAL / Happy |
|--------|------|------|
| CIFAR-100 | 11.82 / 29.40 | 53.97 / 51.36 |
| TinyImageNet | 11.66 / 29.20 | 47.88 / 43.38 |
| CUB-200 | 14.36 / 29.77 | 58.57 / 53.13 |
| ImageNet-100 | 3.24 / 17.09 | 73.08 / 72.88 |
| **平均** | **10.27 / 26.37** | **58.38 / 55.19** |

### 关键发现
- 遗忘率大幅下降（平均 $\mathcal{M}_f$：10.27 vs 26.37，改善 16.1 个百分点），这是固定 ETF 结构的核心优势
- 在 10 阶段长期实验中优势更明显（C100 上 +5.25%），说明几何一致性在长 horizon 下更关键
- 旧类准确率保持能力强（10 阶段的 Old Acc：82.63% vs 71.89%），但新类发现提升相对温和

## 亮点与洞察
- **固定几何结构替代动态优化**：ETF 原型不需要更新，新类只需"占用"预留方向，这从根本上避免了旧类被覆盖的问题。思路可迁移到持续学习的其他场景。
- **置信度引导的渐进对齐**：只选高置信度样本对齐 ETF，避免噪声伪标签污染全局结构，是一个简单但有效的质量控制策略。
- **Neural Collapse 的工程应用**：将理论现象转化为实用的架构设计，展示了 NC 理论从"解释现象"到"指导设计"的跨越。

## 局限与展望
- **ETF 需要预知总类别数 $K$**：实际中可能无法提前知道最终有多少类别，需要更灵活的结构
- **新类发现提升相对有限**（+3.2%）：主要优势在减少遗忘而非发现新类
- **依赖聚类质量**：KMeans 初始化和置信度筛选的效果取决于特征空间质量，早期阶段特征不好时可能不稳定
- **仅验证图像分类**：C-GCD 在 NLP 或多模态场景的适用性未探索

## 相关工作与启发
- **vs Happy**: Happy 用熵正则化和原型重采样缓解偏置，但仍用动态原型导致遗忘率高达 26.37%，GOAL 通过固定 ETF 降至 10.27%
- **vs MetaGCD**: MetaGCD 用元学习提升跨阶段迁移，但遗忘问题未根本解决（$\mathcal{M}_f$ 33.07%）
- **vs NCGCD**: NCGCD 也探索 ETF 在 GCD 中的应用，但不支持增量学习，GOAL 扩展到持续场景

## 评分
- 新颖性: ⭐⭐⭐⭐ Neural Collapse + C-GCD 的结合是创新的，固定 ETF 作为全局锚点的设计优雅
- 实验充分度: ⭐⭐⭐⭐⭐ 4 数据集、5 阶段和 10 阶段、遗忘/发现两个维度全面评估
- 写作质量: ⭐⭐⭐⭐ 几何直觉清晰，方法描述条理分明
- 价值: ⭐⭐⭐⭐ 遗忘率降低 16% 是显著的，但新类发现提升有限

<!-- RELATED:START -->

<div class="related-papers" markdown="1">

## 相关论文

- [\[NeurIPS 2025\] Consistent Supervised-Unsupervised Alignment for Generalized Category Discovery](../../NeurIPS2025/self_supervised/consistent_supervised-unsupervised_alignment_for_generalized_category_discovery.md)
- [\[CVPR 2026\] Decouple Your Discovery and Memory in Continual Generalized Category Discovery](../../CVPR2026/self_supervised/decouple_your_discovery_and_memory_in_continual_generalized_category_discovery.md)
- [\[CVPR 2026\] TAR: Token-Aware Refinement for Fine-grained Generalized Category Discovery](../../CVPR2026/self_supervised/tar_token-aware_refinement_for_fine-grained_generalized_category_discovery.md)
- [\[CVPR 2026\] Seeing Through the Shift: Causality-Inspired Robust Generalized Category Discovery](../../CVPR2026/self_supervised/seeing_through_the_shift_causality-inspired_robust_generalized_category_discover.md)
- [\[CVPR 2026\] Learning Like Humans: Analogical Concept Learning for Generalized Category Discovery](../../CVPR2026/self_supervised/learning_like_humans_analogical_concept_learning_for_generalized_category_discov.md)

</div>

<!-- RELATED:END -->
