---
title: >-
  [论文解读] MAR-FL: A Communication Efficient Peer-to-Peer Federated Learning System
description: >-
  [NeurIPS 2025][优化/理论][联邦学习] 提出 MAR-FL 系统，通过 Moshpit All-Reduce 机制和动态分组聚合，将 P2P 联邦学习的通信复杂度从 $O(N^2)$ 降至 $O(N \log N)$，同时保持对网络抖动的鲁棒性。 领域现状：联邦学习（FL）正从中心化向 P2P 架构迁移…
tags:
  - "NeurIPS 2025"
  - "优化/理论"
  - "联邦学习"
  - "P2P通信"
  - "Moshpit All-Reduce"
  - "差分隐私"
  - "知识蒸馏"
---

[![在线阅读](https://img.shields.io/badge/%E5%9C%A8%E7%BA%BF%E9%98%85%E8%AF%BB-papernotes.org-1f6feb?style=flat-square&logo=readthedocs&logoColor=white)](https://papernotes.org/NeurIPS2025/optimization/mar-fl_a_communication_efficient_peer-to-peer_federated_learning_system/)  
📖 在 [papernotes.org](https://papernotes.org/NeurIPS2025/optimization/mar-fl_a_communication_efficient_peer-to-peer_federated_learning_system/) 阅读本文：支持目录导航、公式/图表渲染与全站搜索。

# MAR-FL: A Communication Efficient Peer-to-Peer Federated Learning System

**会议**: NeurIPS 2025  
**arXiv**: [2512.05234](https://arxiv.org/abs/2512.05234)  
**代码**: [https://github.com/felix-fjm/mar-fl](https://github.com/felix-fjm/mar-fl)  
**领域**: 优化 / 联邦学习  
**关键词**: 联邦学习, P2P通信, Moshpit All-Reduce, 差分隐私, 知识蒸馏  
**网页版**: [https://papernotes.org/NeurIPS2025/optimization/mar-fl_a_communication_efficient_peer-to-peer_federated_learning_system/](https://papernotes.org/NeurIPS2025/optimization/mar-fl_a_communication_efficient_peer-to-peer_federated_learning_system/)  

## 一句话总结

提出 MAR-FL 系统，通过 Moshpit All-Reduce 机制和动态分组聚合，将 P2P 联邦学习的通信复杂度从 $O(N^2)$ 降至 $O(N \log N)$，同时保持对网络抖动的鲁棒性。

## 研究背景与动机

**领域现状**：联邦学习（FL）正从中心化向 P2P 架构迁移，以消除中心服务器瓶颈和单点故障。

**现有痛点**：P2P FL 方案通信成本高（RDFL：$O(N^2)$），难以扩展到大规模部署；且对节点流失（churn）脆弱。

**核心矛盾**：全局模型聚合需要所有节点通信，但 P2P 无中心协调器——如何在分布式设置下高效达成全局平均？

**切入角度**：借鉴 Moshpit SGD 的动态分组思想，用分布式哈希表（DHT）仅协调元数据而非模型参数。

**核心 idea**：将全局聚合分解为 $\lceil\log_M N\rceil$ 轮局部分组聚合，通过确定性 group key 避免重复配对。

## 方法详解

### 整体框架

每个对等体：本地 Momentum-SGD 更新 → 多轮 Moshpit All-Reduce（MAR）分组聚合 → 可选知识蒸馏（MKD）→ 全局平均模型。

### 关键设计

1. **Moshpit All-Reduce 聚合（MAR）**

    - 功能：将 N 个对等体分为大小为 M 的小组，每轮与 M-1 个其他对等体通信
    - 核心思路：需要 $\lceil\log_M N\rceil \approx \log N$ 轮即可实现全局平均，总通信复杂度 $O(N \log N)$
    - 设计动机：单个对等体掉线仅影响其所在组，不阻塞全流程

2. **分布式协调（DHT）**

    - 功能：使用 Hivemind Kademlia DHT 仅协调轻量级信息
    - 核心思路：模型权重从不通过 DHT 传输，仅传递 barrier 和 group 元数据
    - 设计动机：控制平面开销 $O(N \log N)$，相对模型交换流量可忽略

3. **Moshpit 知识蒸馏（MKD）**

    - 功能：加速收敛，进一步减少通信轮数
    - 核心思路：自动选择 top-$\ell$ teachers（基于 KL 散度最小），融合 KL 发散和交叉熵损失，$\lambda = \max(0, 1 - (t-1)/K)$ 实现平滑权重衰减
    - 设计动机：将通信需求再降低 2-3 倍

4. **差分隐私适配**

    - 功能：改进 FedAvg 的 DP 机制以适配无服务器 P2P 架构
    - 核心思路：每对等体本地裁剪+加噪，通过 MAR 在小组内平均
    - 设计动机：DP 保证完全分散化，无需中心服务器

### 损失函数 / 训练策略

知识蒸馏损失：$L = \lambda\tau^2 D_{KL}(teacher \| student) + (1-\lambda)CE(y, student)$。收敛分析：混合误差满足指数收敛。

## 实验关键数据

### 主实验

| 方法 | 通信成本(相对) | 模型性能 | 扩展性 |
|------|-------------|---------|--------|
| FedAvg (中心化) | 1.0x | 99%+ | 中心瓶颈 |
| RDFL (P2P, 125 节点) | 10.0x | 99%+ | $O(N^2)$ |
| **MAR-FL** | **1.0x** | **99%+** | **$O(N\log N)$** |

### 消融实验

| 配置 | 达到50%准确率所需通信轮数 | 相对改进 |
|------|---------------------|---------|
| MAR-FL 基础 | 8 轮 | 基准 |
| + MKD (K=20) | 3.5 轮 | 2.3x |
| + 教师选择 | 3.2 轮 | 2.5x |
| + 渐进衰减 | 3.1 轮 | 2.6x |

### 关键发现

- 通信效率相比 RDFL 提升 10 倍（$O(N\log N)$ vs $O(N^2)$）
- 50% 参与率下性能下降 <5%，展现对部分参与的鲁棒性
- DP-MAR-FL 与中心化 FedAvg 展现相同 DP-效用权衡曲线
- MKD 将收敛通信量再减少 56%

## 亮点与洞察

- **通信复杂度突破**：$O(N^2) \to O(N\log N)$ 是 P2P FL 的重大突破，使系统可扩展到数千节点。
- **模块化无服务设计**：完全分散化，无单点故障，DHT 仅传元数据。
- **隐私保护自然扩展**：DP 适配不需要中心协调，保留了隐私保证。

## 局限与展望

- 相比中心化 FedAvg 仍有性能缺口（虽然相对 P2P baseline 优势明显）
- 参与率 <50% 时性能明显下降
- 实验仅在 MNIST/20NG 评估，真实无线网络部署未模拟

## 相关工作与启发

- **vs RDFL**：闭合拓扑，通信 $O(N^2)$，不容错；MAR-FL 动态分组，容错性强
- **vs Moshpit SGD**：本文首次在 FL 中应用动态分组，加入 DP 和知识蒸馏

## 评分
- 新颖性: ⭐⭐⭐⭐⭐ 通信复杂度突破 + 知识蒸馏集成
- 实验充分度: ⭐⭐⭐⭐ 优化实验充分，真实网络部署缺失
- 写作质量: ⭐⭐⭐⭐⭐ 逻辑清晰，推导严谨
- 价值: ⭐⭐⭐⭐⭐ P2P FL 可扩展性难题的直接解决

<!-- RELATED:START -->

<div class="related-papers" markdown="1">

## 相关论文

- [\[NeurIPS 2025\] Layer-wise Update Aggregation with Recycling for Communication-Efficient Federated Learning](layer-wise_update_aggregation_with_recycling_for_communication-efficient_federat.md)
- [\[NeurIPS 2025\] Multiplayer Federated Learning: Reaching Equilibrium with Less Communication](multiplayer_federated_learning_reaching_equilibrium_with_less_communication.md)
- [\[ICML 2025\] The Panaceas for Improving Low-Rank Decomposition in Communication-Efficient Federated Learning](../../ICML2025/optimization/the_panaceas_for_improving_low-rank_decomposition_in_communication-efficient_fed.md)
- [\[NeurIPS 2025\] Efficient Adaptive Federated Optimization](efficient_adaptive_federated_optimization.md)
- [\[NeurIPS 2025\] Efficient Federated Learning against Byzantine Attacks and Data Heterogeneity via Aggregating Normalized Gradients](efficient_federated_learning_against_byzantine_attacks_and_data_heterogeneity_vi.md)

</div>

<!-- RELATED:END -->
