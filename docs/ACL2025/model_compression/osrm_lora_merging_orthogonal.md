---
title: >-
  [论文解读] Unraveling LoRA Interference: Orthogonal Subspaces for Robust Model Merging
description: >-
  [ACL 2025][模型压缩][LoRA merging] OSRM 发现 LoRA 模型合并失败的根因是参数与数据分布的交互干扰（而非仅仅是参数冲突），提出在微调前通过数据协方差矩阵的特征分解来初始化 LoRA 矩阵 A，使其子空间与其他任务的数据分布正交，从而在合并时最小化跨任务干扰，在 8 个数据集、5 个模型上显著提升合并性能。
tags:
  - "ACL 2025"
  - "模型压缩"
  - "LoRA merging"
  - "model merging"
  - "orthogonal subspace"
  - "parameter-data interaction"
  - "task interference"
---

[![在线阅读](https://img.shields.io/badge/%E5%9C%A8%E7%BA%BF%E9%98%85%E8%AF%BB-papernotes.org-1f6feb?style=flat-square&logo=readthedocs&logoColor=white)](https://papernotes.org/ACL2025/model_compression/osrm_lora_merging_orthogonal/)  
📖 在 [papernotes.org](https://papernotes.org/ACL2025/model_compression/osrm_lora_merging_orthogonal/) 阅读本文：支持目录导航、公式/图表渲染与全站搜索。

# Unraveling LoRA Interference: Orthogonal Subspaces for Robust Model Merging

**会议**: ACL 2025  
**arXiv**: [2505.22934](https://arxiv.org/abs/2505.22934)  
**代码**: 无  
**领域**: 模型压缩  
**关键词**: LoRA merging, model merging, orthogonal subspace, parameter-data interaction, task interference  
**网页版**: [https://papernotes.org/ACL2025/model_compression/osrm_lora_merging_orthogonal/](https://papernotes.org/ACL2025/model_compression/osrm_lora_merging_orthogonal/)  

## 一句话总结
OSRM 发现 LoRA 模型合并失败的根因是参数与数据分布的交互干扰（而非仅仅是参数冲突），提出在微调前通过数据协方差矩阵的特征分解来初始化 LoRA 矩阵 A，使其子空间与其他任务的数据分布正交，从而在合并时最小化跨任务干扰，在 8 个数据集、5 个模型上显著提升合并性能。

## 研究背景与动机
**领域现状**：模型合并（Task Arithmetic、TIES 等）可以在不重新训练的情况下将多个任务模型合并为一个，但对 LoRA 微调的模型效果差——性能严重退化

**现有痛点**：现有方法（KnOTS、参数正交化）只关注参数间的对齐/解耦，忽略了参数如何与输入数据交互——合并后任务 1 的数据经过任务 2 的 LoRA 产生非预期输出偏移 $B_2 A_2 h_1$

**核心矛盾**：即使两个 LoRA 的 task vector 正交，$A_2 h_1$ 也可能非零——参数正交不等于功能正交

**本文目标** 确保任务 $i$ 的 LoRA 更新对任务 $j$ 的数据不产生干扰

**切入角度**：在微调前约束 LoRA 的子空间——让 $A_i$ 的行空间与其他任务的数据协方差矩阵的主成分正交

**核心 idea**：用其他任务数据的协方差矩阵特征分解，找到与之正交的子空间来初始化 LoRA A 矩阵，从根源减少合并干扰

## 方法详解

### 整体框架
OSRM 在微调前对每个任务执行以下操作：(1) 收集其他任务的数据样本，计算各层隐藏特征的协方差矩阵；(2) 对协方差矩阵做特征分解，取最小特征值对应的特征向量作为"正交子空间"；(3) 用这些特征向量初始化 LoRA 的 A 矩阵（而非随机初始化）。微调后可直接用 Task Arithmetic、TIES 等方法合并。

### 关键设计

1. **数据-参数干扰分析**:

    - 核心发现：合并后 $W_m h_1 = W_1 h_1 + B_2 A_2 h_1$，其中 $B_2 A_2 h_1$ 是干扰项。要最小化这个干扰，需要 $\|A_2 h_1\|_F \approx 0$
    - 在正交基假设下，$\|A_2 h_1\|_F$ 可以通过让 $A_2$ 的行空间与 $h_1$ 的主要方向正交来最小化

2. **正交子空间初始化**:

    - 功能：用其他任务数据的协方差矩阵的最小特征向量初始化 LoRA A 矩阵
    - 核心思路：计算其他所有任务数据在目标层的隐藏特征协方差 $\Sigma = \mathbb{E}[h h^\top]$，做特征分解 $\Sigma = U \Lambda U^\top$，取最小的 $r$ 个特征值对应的特征向量作为 $A$ 的初始行向量
    - 设计动机：最小特征值方向是其他任务数据最不活跃的方向——在这些方向上的投影最小，最大化减少合并干扰

3. **插件式兼容**:

    - OSRM 只修改了 LoRA 的初始化阶段，微调和合并过程不变
    - 可以与 Task Arithmetic、TIES、Fisher Merging、RegMean、EMR 等任何合并方法组合

## 实验关键数据

### 主实验

**RoBERTa-base, 4 任务合并 (Task Arithmetic)**:

| 方法 | 多任务平均性能 | 单任务保持 |
|------|:----------:|:--------:|
| Task Arithmetic (标准 LoRA init) | ~65% | ~85% |
| + OSRM init | **~75%** | **~87%** |

OSRM 提升约 10% 多任务性能，同时保持甚至提升单任务性能。

### 消融实验

| 配置 | 效果 | 说明 |
|------|:----:|------|
| OSRM + TA | 最优 | 完整方法 |
| OSRM + TIES | 显著提升 | 与 TIES 也兼容 |
| Random init (baseline) | 基准 | 标准 LoRA |
| 仅参数正交化 | 小提升 | 忽略数据交互，效果有限 |

### 关键发现
- OSRM 对合并超参数（scaling coefficient $\lambda$）更鲁棒——标准方法对 $\lambda$ 极敏感，OSRM 在更大范围内保持稳定
- 样本需求很低——仅需每个其他任务几十个样本计算协方差
- 在大模型（LLaMA-7B）上同样有效

## 亮点与洞察
- **识别了合并失败的真正原因**：不是参数冲突而是参数-数据交互干扰——这个洞察改变了合并研究的方向
- **在微调前解决合并问题**：不同于后处理方法（微调后再优化合并），OSRM 在微调前就消除了干扰源——更根本
- **极低的额外成本**：只需在初始化时计算一次协方差+特征分解，微调过程无额外开销

## 局限与展望
- **需要访问其他任务的数据**：需要知道会合并哪些任务并获取少量数据——不适合完全未知任务的合并
- **正交基假设**：分析基于 A 矩阵是正交基的假设，实际微调后可能偏离
- **仅验证了 LoRA**：对全微调模型的合并干扰是否有类似分析未探讨

## 相关工作与启发
- **vs KnOTS**: KnOTS 在共享空间中对齐 LoRA，数据无关；OSRM 用数据驱动初始化，更有针对性
- **vs TIES/Task Arithmetic**: 这些是后处理方法；OSRM 是预处理方法——两者正交可叠加
- 可探索将正交初始化替换为正则化（在微调过程中持续约束正交性）

## 评分
- 新颖性: ⭐⭐⭐⭐⭐ 数据-参数干扰分析和预微调正交初始化是全新视角
- 实验充分度: ⭐⭐⭐⭐ 8 数据集、5 模型，与多种合并方法组合验证
- 写作质量: ⭐⭐⭐⭐⭐ 问题分析透彻，数学推导严谨
- 价值: ⭐⭐⭐⭐ 为 LoRA 模型合并提供了简洁有效的即插即用方案

<!-- RELATED:START -->

<div class="related-papers" markdown="1">

## 相关论文

- [\[CVPR 2025\] Task Singular Vectors: Reducing Task Interference in Model Merging](../../CVPR2025/model_compression/task_singular_vectors_reducing_task_interference_in_model_merging.md)
- [\[ACL 2025\] DRPruning: Efficient Large Language Model Pruning through Distributionally Robust Optimization](drpruning_robust_pruning.md)
- [\[CVPR 2026\] DuetMerging: Synergizing Dynamic and Static Strategies for Mitigating Task Interference in Model Merging](../../CVPR2026/model_compression/duetmerging_synergizing_dynamic_and_static_strategies_for_mitigating_task_interf.md)
- [\[ACL 2025\] Sci-LoRA: Mixture of Scientific LoRAs for Cross-Domain Lay Paraphrasing](sci-lora_mixture_of_scientific_loras_for_cross-domain_lay_paraphrasing.md)
- [\[ACL 2025\] Bone Soups: A Seek-and-Soup Model Merging Approach for Controllable Multi-Objective Generation](bone_soups_multi_objective_gen.md)

</div>

<!-- RELATED:END -->
