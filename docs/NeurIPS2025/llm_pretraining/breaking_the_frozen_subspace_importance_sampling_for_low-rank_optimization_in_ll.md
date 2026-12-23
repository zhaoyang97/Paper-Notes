---
title: >-
  [论文解读] Breaking the Frozen Subspace: Importance Sampling for Low-Rank Optimization in LLM Pretraining
description: >-
  [NeurIPS 2025][预训练][低秩优化] 发现GaLore等低秩优化方法的主导子空间在预训练中会"冻结"（相邻子空间重叠度趋近1），导致权重更新卡在固定低秩子空间中；提出SARA（重要性采样子空间选择），按奇异值权重随机采样奇异向量构建子空间，证明收敛性的同时将低秩优化器与全秩Adam的性能差距缩小最高46%。
tags:
  - "NeurIPS 2025"
  - "预训练"
  - "低秩优化"
  - "GaLore"
  - "重要性采样"
  - "LLM预训练"
  - "内存高效"
---

[![在线阅读](https://img.shields.io/badge/%E5%9C%A8%E7%BA%BF%E9%98%85%E8%AF%BB-papernotes.org-1f6feb?style=flat-square&logo=readthedocs&logoColor=white)](https://papernotes.org/NeurIPS2025/llm_pretraining/breaking_the_frozen_subspace_importance_sampling_for_low-rank_optimization_in_ll/)  
📖 在 [papernotes.org](https://papernotes.org/NeurIPS2025/llm_pretraining/breaking_the_frozen_subspace_importance_sampling_for_low-rank_optimization_in_ll/) 阅读本文：支持目录导航、公式/图表渲染与全站搜索。

# Breaking the Frozen Subspace: Importance Sampling for Low-Rank Optimization in LLM Pretraining

**会议**: NeurIPS 2025  
**arXiv**: [2502.05790](https://arxiv.org/abs/2502.05790)  
**代码**: 无  
**领域**: LLM预训练  
**关键词**: 低秩优化, GaLore, 重要性采样, LLM预训练, 内存高效  
**网页版**: [https://papernotes.org/NeurIPS2025/llm_pretraining/breaking_the_frozen_subspace_importance_sampling_for_low-rank_optimization_in_ll/](https://papernotes.org/NeurIPS2025/llm_pretraining/breaking_the_frozen_subspace_importance_sampling_for_low-rank_optimization_in_ll/)  

## 一句话总结
发现GaLore等低秩优化方法的主导子空间在预训练中会"冻结"（相邻子空间重叠度趋近1），导致权重更新卡在固定低秩子空间中；提出SARA（重要性采样子空间选择），按奇异值权重随机采样奇异向量构建子空间，证明收敛性的同时将低秩优化器与全秩Adam的性能差距缩小最高46%。

## 研究背景与动机
**领域现状**：低秩优化（如GaLore、Fira）通过将梯度投影到低秩子空间来减少优化器状态的内存占用，是LLM预训练中节省内存的重要方法。核心问题是如何选择投影子空间。

**现有痛点**：GaLore选择梯度的**主导子空间**（最大奇异值对应的奇异向量），直觉上保留最多梯度信息。但实际中，主导子空间在预训练早期之后几乎停止变化——相邻更新周期的子空间重叠度接近1.0，特别是gate_proj和up_proj层。

**核心矛盾**：当子空间冻结时，所有周期的权重更新都被限制在同一个低秩子空间内。即使每个周期内的更新是低秩的，如果不同周期的子空间足够多样化，累积更新仍可以是高秩的。冻结子空间使得这种"秩恢复"失效——**累积权重更新本身也卡在低秩中**。

**切入角度**：引入随机性打破子空间冻结。不总选最大的$r$个奇异向量，而是按奇异值大小做重要性采样——大奇异值的方向仍有更高概率被选中，但小奇异值方向也有机会。

**核心 idea**：用奇异值加权的重要性采样替代top-r子空间选择，在保证收敛的同时显著增加相邻子空间的多样性。

## 方法详解

### 整体框架
SARA是GaLore/Fira的即插即用替代模块——只替换子空间选择步骤，其余（低秩投影、Adam状态更新、权重更新）完全不变。

### 关键设计

1. **重要性采样子空间选择**：

    - 功能：对梯度 $G^{(t)}$ 做SVD得到 $m$ 个奇异向量，按奇异值权重 $\omega_i = S_i / \sum_j S_j$ 做无放回采样，选 $r$ 个
    - 与主导子空间的区别：主导法总选前 $r$ 个最大的（确定性），SARA按概率采样（随机性）——大奇异值方向仍被偏好，但不是永远锁定
    - 额外开销可忽略：采样仅需0.0005秒（SVD 0.34秒）

2. **收敛保证**：

    - 证明SARA达到与GoLore（完全随机子空间）相当的收敛速率 $O(1/\sqrt{T})$
    - GaLore的主导子空间选择没有收敛保证（因为冻结子空间可能卡在非最优解）
    - 代价：收敛率多一个 $\delta^{-3.5}$ 因子，其中 $\delta$ 是最小选择概率——但实验中性能反而更好

3. **与多种低秩优化器兼容**：

    - GaLore-Adam、Fira-Adam、Adafactor、Adam-mini
    - 也兼容低精度优化器（4-bit/8-bit状态）
    - 对所有组合都有改善

## 实验关键数据

### LLaMA预训练（C4数据集，验证困惑度PPL）

| 方法 | 60M | 130M | 350M | 1.1B |
|------|-----|------|------|------|
| Full-Rank Adam | 27.71 | 23.27 | 18.21 | - |
| GaLore-Adam | ~29.5 | ~24.8 | ~19.5 | - |
| **GaLore-SARA-Adam** | ~28.8 | ~24.1 | ~18.9 | - |
| Fira-Adam | ~28.5 | ~23.8 | ~18.8 | - |
| **Fira-SARA-Adam** | ~28.1 | ~23.5 | ~18.5 | - |

### 差距缩小比例

| 模型规模 | 与Full-Rank差距缩小 |
|----------|-------------------|
| 60M | 最高 ~30% |
| 130M | 最高 ~40% |
| 350M | 最高 **46%** |

### 子空间分析

| 指标 | 主导子空间 | SARA |
|------|-----------|------|
| 相邻子空间重叠度 | 0.85-0.99 | 0.3-0.7 |
| 累积权重更新秩 | 低 | 显著更高 |

### 关键发现
- SARA在所有模型规模和所有低秩优化器组合上一致优于主导子空间选择
- 子空间重叠度从0.85-0.99降到0.3-0.7——成功打破冻结
- 累积权重更新的有效秩显著提高——验证了"子空间多样性→高秩更新"的假设
- 与Fira组合效果最好（SARA + 残差利用双重收益）
- 在1.1B规模上也有效，可扩展性好

## 亮点与洞察
- **"冻结子空间"问题的发现**本身就很有价值：揭示了GaLore性能瓶颈的根本原因——不是低秩近似不够好，而是子空间不够多样
- **重要性采样是优雅的权衡**：不像GoLore那样完全随机（丢失梯度信息），也不像GaLore那样完全确定（子空间冻结）。按奇异值加权采样是两者的自然折中
- **即插即用设计**：修改量极小（仅替换子空间选择函数），对现有低秩优化生态完全兼容

## 局限与展望
- 理论收敛率比GoLore多 $\delta^{-3.5}$ 因子——虽然实验更好，但理论界更松
- 只在C4上预训练验证——其他数据集（如RefinedWeb、StarCoder等）未测试
- 采样的随机性可能导致训练方差增大——未详细分析方差影响
- 固定的 $\tau$（子空间更新频率）——自适应 $\tau$ 可能进一步改善

## 相关工作与启发
- **vs GaLore**：GaLore用top-r主导子空间，冻结后性能受限。SARA用重要性采样打破冻结
- **vs GoLore**：GoLore用完全随机投影，有收敛保证但性能不如GaLore。SARA在两者之间取得更好平衡
- **vs Fira**：Fira利用投影残差但仍用主导子空间。SARA+Fira双重改善

## 评分
- 新颖性: ⭐⭐⭐⭐ 冻结子空间的诊断和重要性采样的解决方案都很有洞察力
- 实验充分度: ⭐⭐⭐⭐ 4个模型规模、多个优化器组合、子空间分析详尽
- 写作质量: ⭐⭐⭐⭐⭐ 问题motivation清晰，Figure 1/2直观，理论和实验结合紧密
- 价值: ⭐⭐⭐⭐ 对低秩优化社区有直接的实际价值，成本几乎为零的改进

<!-- RELATED:START -->

<div class="related-papers" markdown="1">

## 相关论文

- [\[NeurIPS 2025\] Leveraging Importance Sampling to Detach Alignment Modules from Large Language Models](leveraging_importance_sampling_to_detach_alignment_modules_from_large_language_m.md)
- [\[NeurIPS 2025\] Generalization Bounds for Rank-sparse Neural Networks](generalization_bounds_for_rank-sparse_neural_networks.md)
- [\[ICML 2025\] LLM Data Selection and Utilization via Dynamic Bi-level Optimization](../../ICML2025/llm_pretraining/llm_data_selection_and_utilization_via_dynamic_bi-level_optimization.md)
- [\[ICML 2026\] FlexRank: Nested Low-Rank Knowledge Decomposition for Adaptive Model Deployment](../../ICML2026/llm_pretraining/flexrank_nested_low-rank_knowledge_decomposition_for_adaptive_model_deployment.md)
- [\[ICLR 2026\] Implicit Bias and Loss of Plasticity in Matrix Completion: Depth Promotes Low-Rank](../../ICLR2026/llm_pretraining/implicit_bias_and_loss_of_plasticity_in_matrix_completion_depth_promotes_low-ran.md)

</div>

<!-- RELATED:END -->
