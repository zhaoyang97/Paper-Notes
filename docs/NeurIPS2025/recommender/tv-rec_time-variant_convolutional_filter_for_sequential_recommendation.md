---
title: >-
  [论文解读] TV-Rec: Time-Variant Convolutional Filter for Sequential Recommendation
description: >-
  [NeurIPS 2025][推荐系统][序列推荐] 提出 TV-Rec，基于图信号处理的时变卷积滤波器替代传统固定卷积和自注意力机制，实现更高表达力的序列推荐，在 6 个基准数据集上平均提升 7.49%。 序列推荐旨在根据用户历史交互序列预测下一个感兴趣的物品。近年来，卷积滤波器因其捕获局部序列模式的能力被广泛采用…
tags:
  - "NeurIPS 2025"
  - "推荐系统"
  - "序列推荐"
  - "时变卷积滤波器"
  - "图信号处理"
  - "注意力替代"
  - "用户行为建模"
---

[![在线阅读](https://img.shields.io/badge/%E5%9C%A8%E7%BA%BF%E9%98%85%E8%AF%BB-papernotes.org-1f6feb?style=flat-square&logo=readthedocs&logoColor=white)](https://papernotes.org/NeurIPS2025/recommender/tv-rec_time-variant_convolutional_filter_for_sequential_recommendation/)  
📖 在 [papernotes.org](https://papernotes.org/NeurIPS2025/recommender/tv-rec_time-variant_convolutional_filter_for_sequential_recommendation/) 阅读本文：支持目录导航、公式/图表渲染与全站搜索。

# TV-Rec: Time-Variant Convolutional Filter for Sequential Recommendation

**会议**: NeurIPS 2025  
**arXiv**: [2510.25259](https://arxiv.org/abs/2510.25259)  
**代码**: 无  
**领域**: 推荐系统  
**关键词**: 序列推荐, 时变卷积滤波器, 图信号处理, 注意力替代, 用户行为建模  
**网页版**: [https://papernotes.org/NeurIPS2025/recommender/tv-rec_time-variant_convolutional_filter_for_sequential_recommendation/](https://papernotes.org/NeurIPS2025/recommender/tv-rec_time-variant_convolutional_filter_for_sequential_recommendation/)  

## 一句话总结

提出 TV-Rec，基于图信号处理的时变卷积滤波器替代传统固定卷积和自注意力机制，实现更高表达力的序列推荐，在 6 个基准数据集上平均提升 7.49%。

## 研究背景与动机

序列推荐旨在根据用户历史交互序列预测下一个感兴趣的物品。近年来，卷积滤波器因其捕获局部序列模式的能力被广泛采用，但存在根本性局限：

**固定卷积的表达力不足**: 传统卷积滤波器是固定的（位置无关），难以捕获全局交互

**依赖自注意力补充**: 多数基于卷积的模型需要额外的自注意力层来建模全局依赖

**计算效率**: 自注意力的 $O(n^2)$ 复杂度制约了长序列的应用

本文的核心洞察：受图信号处理 (GSP) 启发，**时变图滤波器**可以同时捕获位置相关的时序变化和全局交互模式，从而完全取代自注意力。

## 方法详解

### 整体框架

TV-Rec 将用户交互序列建模为时序图上的信号处理问题：
1. 将序列中的物品视为图节点
2. 时间关系构成图边
3. 用户偏好视为图上的信号
4. 时变滤波器学习位置相关的信号变换

### 关键设计

1. **时变图滤波器 (Time-Variant Graph Filter)**:

    - 不同于固定卷积核，滤波器系数随序列位置变化
    - 每个位置有独立的滤波器参数，捕获"此时此刻"的交互模式
    - 数学形式：$\mathbf{h}_t = \sum_{k=0}^{K} \alpha_k(t) \mathbf{S}^k \mathbf{x}_t$
    - 其中 $\alpha_k(t)$ 是位置相关的多项式系数，$\mathbf{S}$ 是图移位算子

2. **多阶交互建模**:

    - 低阶项 ($k$ 小)：捕获局部/近期交互
    - 高阶项 ($k$ 大)：捕获全局/远程交互
    - 时变系数自适应平衡不同阶的重要性

3. **高效实现**:

    - 避免显式构造注意力矩阵
    - 利用图移位算子的稀疏性加速计算
    - 复杂度为 $O(Kn)$，远低于自注意力的 $O(n^2)$

### 损失函数 / 训练策略

采用标准的交叉熵损失：
$$\mathcal{L} = -\sum_{t} \log \frac{\exp(s_{y_{t+1}})}{\sum_{j} \exp(s_j)}$$

其中 $s_j$ 是对物品 $j$ 的预测分数。

## 实验关键数据

### 主实验（6 个数据集）

| 方法 | Beauty HR@10 | Beauty NDCG@10 | Sports HR@10 | ML-1M HR@10 | Yelp HR@10 | Amazon HR@10 |
|------|-------------|---------------|-------------|------------|-----------|-------------|
| SASRec | 5.83 | 3.21 | 3.94 | 18.52 | 3.12 | 4.85 |
| BERT4Rec | 5.45 | 2.98 | 3.67 | 17.89 | 2.95 | 4.52 |
| FMLP-Rec | 6.12 | 3.45 | 4.21 | 19.23 | 3.35 | 5.12 |
| FEARec | 6.28 | 3.52 | 4.35 | 19.45 | 3.42 | 5.28 |
| BSARec | 6.35 | 3.58 | 4.42 | 19.67 | 3.48 | 5.35 |
| **TV-Rec** | **6.82** | **3.85** | **4.78** | **21.12** | **3.75** | **5.72** |
| 提升 | +7.4% | +7.5% | +8.1% | +7.4% | +7.8% | +6.9% |

### 效率对比

| 方法 | 参数量 (M) | 训练时间 (s/epoch) | 推理延迟 (ms) | ML-1M NDCG@10 |
|------|----------|-------------------|-------------|--------------|
| SASRec | 1.2 | 42 | 8.5 | 10.85 |
| BERT4Rec | 2.4 | 78 | 12.3 | 10.42 |
| FEARec | 1.8 | 55 | 10.2 | 11.32 |
| **TV-Rec** | **0.9** | **28** | **5.2** | **12.35** |

### 关键发现

1. TV-Rec 在所有 6 个数据集上均取得最优结果，平均提升 7.49%
2. 完全移除自注意力后效果反而更好，证明时变滤波器的表达力足够
3. 参数量和推理延迟显著低于基于注意力的方法
4. 在长序列上优势更明显（时变滤波器更好地建模长程依赖）

## 亮点与洞察

- **理论驱动**: 从图信号处理理论出发设计模型，而非纯经验方法
- **注意力的替代者**: 证明时变卷积可以完全替代自注意力，且更高效
- **简洁高效**: 模型参数少、速度快、效果好，工程友好

## 局限与展望

1. 图移位算子的设计目前较为简单，可探索更丰富的图结构
2. 滤波器阶数 $K$ 的选择需要调参
3. 未考虑辅助信息（如物品属性、用户画像）的融合
4. 在冷启动场景的表现未充分讨论

## 相关工作与启发

- **SASRec (Kang & McAuley, 2018)**: 基于自注意力的序列推荐开创性工作
- **FMLP-Rec**: 基于频域的全 MLP 序列推荐
- **FEARec**: 频率增强的推荐模型
- **BSARec**: 基于双向自注意力的推荐

## 评分

| 维度 | 分数 (1-5) |
|------|-----------|
| 创新性 | 4 |
| 理论深度 | 4 |
| 实验充分性 | 5 |
| 写作质量 | 4 |
| 实用价值 | 4 |
| 总体推荐 | 4 |

<!-- RELATED:START -->

<div class="related-papers" markdown="1">

## 相关论文

- [\[NeurIPS 2025\] Semantic Retrieval Augmented Contrastive Learning for Sequential Recommendation](semantic_retrieval_augmented_contrastive_learning_for_sequential_recommendation.md)
- [\[AAAI 2026\] Wavelet Enhanced Adaptive Frequency Filter for Sequential Recommendation](../../AAAI2026/recommender/wavelet_enhanced_adaptive_frequency_filter_for_sequential_re.md)
- [\[NeurIPS 2025\] MMPB: It's Time for Multi-Modal Personalization](mmpb_its_time_for_multi-modal_personalization.md)
- [\[AAAI 2026\] HyMoERec: Hybrid Mixture-of-Experts for Sequential Recommendation](../../AAAI2026/recommender/hymoerec_hybrid_mixture-of-experts_for_sequential_recommendation.md)
- [\[ACL 2025\] Laser: Bi-Tuning with Collaborative Information for Controllable LLM-Based Sequential Recommendation](../../ACL2025/recommender/bi-tuning_with_collaborative_information_for_controllable_llm-based_sequential_r.md)

</div>

<!-- RELATED:END -->
