---
title: >-
  [论文解读] A Simple Data Augmentation for Feature Distribution Skewed Federated Learning
description: >-
  [CVPR 2025][安全][联邦学习] 提出FedRDN——一种极其简单的联邦学习数据增强方法，在训练时随机使用其他客户端的通道级均值/标准差做数据归一化（而非固定用本地统计），仅需几行代码即可显著缓解特征分布偏移问题，在多种FL方法上一致提升性能。 领域现状：联邦学习中的非IID问题是核心挑战…
tags:
  - "CVPR 2025"
  - "安全"
  - "联邦学习"
  - "特征分布偏移"
  - "数据归一化增强"
  - "即插即用"
  - "非IID数据"
---

[![在线阅读](https://img.shields.io/badge/%E5%9C%A8%E7%BA%BF%E9%98%85%E8%AF%BB-papernotes.org-1f6feb?style=flat-square&logo=readthedocs&logoColor=white)](https://papernotes.org/CVPR2025/llm_safety/a_simple_data_augmentation_for_feature_distribution_skewed_federated_learning/)  
📖 在 [papernotes.org](https://papernotes.org/CVPR2025/llm_safety/a_simple_data_augmentation_for_feature_distribution_skewed_federated_learning/) 阅读本文：支持目录导航、公式/图表渲染与全站搜索。

# A Simple Data Augmentation for Feature Distribution Skewed Federated Learning

**会议**: CVPR 2025  
**arXiv**: [2306.09363](https://arxiv.org/abs/2306.09363)  
**代码**: 即将发布  
**领域**: 安全  
**关键词**: 联邦学习, 特征分布偏移, 数据归一化增强, 即插即用, 非IID数据  
**网页版**: [https://papernotes.org/CVPR2025/llm_safety/a_simple_data_augmentation_for_feature_distribution_skewed_federated_learning/](https://papernotes.org/CVPR2025/llm_safety/a_simple_data_augmentation_for_feature_distribution_skewed_federated_learning/)  

## 一句话总结

提出FedRDN——一种极其简单的联邦学习数据增强方法，在训练时随机使用其他客户端的通道级均值/标准差做数据归一化（而非固定用本地统计），仅需几行代码即可显著缓解特征分布偏移问题，在多种FL方法上一致提升性能。

## 研究背景与动机

**领域现状**：联邦学习中的非IID问题是核心挑战。特征分布偏移（feature distribution skew）是常见场景——不同客户端的数据来自不同设备/环境（如不同医院的MRI扫描仪），导致 $P_k(x)$ 不同但 $P_k(y|x)$ 相同。

**现有痛点**：现有方法（FedBN、HarmoFL、FedFA）都在模型层面（BN参数、频域特征、特征增强）解决特征偏移，忽略了数据本身。FedFA需要修改网络结构且有额外通信开销。唯一的输入级增强FedMix需要共享平均图像，存在隐私风险。

**核心矛盾**：特征偏移的根源在于各客户端数据分布不同，但FL中客户端无法直接访问其他客户端的数据。如何在不泄露隐私的前提下注入全局分布信息？

**核心idea**：训练阶段从所有客户端的统计信息 $\{(\mu^k, \sigma^k)\}_{k=1}^K$ 中随机选择一对做数据归一化 $\hat{x}_i^k = (x_i^k - \mu^j) / \sigma^j$，让模型见到多种分布下的同一样本。仅共享数据集级别统计量（不可逆推个体图像），隐私安全。

## 方法详解

### 整体框架

预训练阶段：各客户端统计本地数据的通道级均值/标准差 → 发送到server汇聚 → 分发给所有客户端。训练阶段：每个样本的归一化统计量从所有客户端的统计量集合中**随机选择**（而非固定用本地统计）。测试阶段：用本地统计量归一化。

### 关键设计

1. **数据分布统计**：

    - 每个客户端k计算通道级 $\mu^k, \sigma^k \in \mathbb{R}^C$
    - 仅一次通信，之后在训练全程复用

2. **随机数据归一化**：

    - 每个样本每个epoch随机选择一个客户端的统计量做归一化
    - 经过多轮次，每个样本被多种分布"见过"，隐式注入全局信息
    - 关键：每次为每个图像**独立随机**选择，不是整个batch用同一个

3. **即插即用设计**：

    - 仅需在`transforms.Compose()`中替换`transforms.Normalize()`
    - 不修改网络结构、不增加训练epoch、不增加计算开销
    - 可与任何FL方法组合：FedAvg、FedProx、FedBN等

### 隐私安全

仅共享数据集级别的均值和标准差（每个通道一个标量），无法从中逆推任何个体图像。比FedMix（共享平均图像）安全得多。

## 实验关键数据

### 主实验：Office-Caltech-10各FL方法 + FedRDN

| 基线方法 | 原始Avg | +传统norm | +FedMix | +**FedRDN** |
|---------|:-:|:-:|:-:|:-:|
| FedAvg | 62.51 | 61.46↓ | 63.59↑1.1 | **69.80↑7.3** |
| FedProx | 61.84 | 62.57↑0.7 | 63.92↑2.1 | **69.71↑7.9** |
| FedNova | 60.71 | 63.15↑2.4 | 63.20↑2.5 | **69.40↑8.7** |

### 消融实验（DomainNet）

| 基线方法 | 原始Avg | +FedRDN |
|---------|:-:|:-:|
| FedAvg | 42.32 | 43.55↑1.2 |
| FedProx | 42.85 | 44.63↑1.8 |

### 关键发现

- **一致性提升**：FedRDN在所有测试的FL方法上都带来正向提升，无negative case
- **提升幅度远超其他增强**：Office-Caltech-10上+7.3% vs FedMix +1.1% vs 传统norm -1.1%
- **传统归一化可能有害**：在某些设置下固定统计量反而降低性能（FedAvg -1.05%），说明关键是"随机"而非"归一化"本身
- MRI分割（ISIC皮肤癌检测）上同样有效——AUC从74.0提升到77.6
- 可与FedFA叠加使用——因为二者分别在输入级和特征级工作

## 亮点与洞察

- **极致的简洁性**：整个方法核心就是一行代码——把`Normalize(fixed_mean, fixed_std)`改为`Normalize(random_mean, random_std)`。但insight深刻
- **从数据角度思考FL**：绝大多数FL研究关注优化/聚合策略，本文回归数据本身——"如果分布偏移是数据导致的，为什么不直接处理数据?"
- **随机性是关键**：不是用某个"最优"统计量做归一化，而是随机选择——这让模型见到多种分布视角，类似数据增强中的随机性原则

## 局限与展望

- 仅验证了特征分布偏移场景，未测试标签分布偏移和联合偏移
- 统计量仅在训练前一次性计算，不随模型训练动态更新
- 在大规模数据集（如DomainNet 6域）上提升幅度较小（+1.2%），可能因统计量粒度不够精细
- 通道级统计量可能不足以捕获复杂的分布差异（如空间结构差异）

## 评分

- 新颖性: ⭐⭐⭐⭐ 极简方法但insight深刻——用随机归一化做分布增强的思路新颖
- 实验充分度: ⭐⭐⭐⭐ 3个数据集、6种FL方法、与4种增强对比，但缺乏更多non-IID场景
- 写作质量: ⭐⭐⭐⭐ 方法描述清晰，Algorithm伪代码简洁
- 价值: ⭐⭐⭐⭐⭐ 即插即用、零额外开销、隐私安全、一致提升——FL从业者可立即采用

<!-- RELATED:START -->

<div class="related-papers" markdown="1">

## 相关论文

- [\[CVPR 2026\] Domain-Skewed Federated Learning with Feature Decoupling and Calibration](../../CVPR2026/llm_safety/domain-skewed_federated_learning_with_feature_decoupling_and_calibration.md)
- [\[CVPR 2025\] FedAWA: Adaptive Optimization of Aggregation Weights in Federated Learning Using Client Vectors](fedawa_adaptive_optimization_of_aggregation_weights_in_federated_learning_using_.md)
- [\[CVPR 2025\] Geometric Knowledge-Guided Localized Global Distribution Alignment for Federated Learning](geometric_knowledge-guided_localized_global_distribution_alignment_for_federated.md)
- [\[CVPR 2025\] Joint Out-of-Distribution Filtering and Data Discovery Active Learning](joint_out-of-distribution_filtering_and_data_discovery_active_learning.md)
- [\[ICCV 2025\] Client2Vec: Improving Federated Learning by Distribution Shifts Aware Client Indexing](../../ICCV2025/llm_safety/client2vec_improving_federated_learning_by_distribution_shifts_aware_client_inde.md)

</div>

<!-- RELATED:END -->
