---
title: >-
  [论文解读] Foundations of the Theory of Performance-Based Ranking
description: >-
  [CVPR 2025][性能排名理论] 本文基于概率论和序理论建立了性能排名的严格数学基础，提出了包含6大支柱的通用框架和3条公理，定义了参数化的"排名分数"族，并在二分类任务中证明了 accuracy、TPR、TNR、PPV、F-score 等满足公理，而 MCC、几何均值等常用指标不适合用于排名。
tags:
  - "CVPR 2025"
  - "性能排名理论"
  - "公理化定义"
  - "排名分数"
  - "二分类"
  - "序理论"
---

[![在线阅读](https://img.shields.io/badge/%E5%9C%A8%E7%BA%BF%E9%98%85%E8%AF%BB-papernotes.org-1f6feb?style=flat-square&logo=readthedocs&logoColor=white)](https://papernotes.org/CVPR2025/others/foundations_of_the_theory_of_performance-based_ranking/)  
📖 在 [papernotes.org](https://papernotes.org/CVPR2025/others/foundations_of_the_theory_of_performance-based_ranking/) 阅读本文：支持目录导航、公式/图表渲染与全站搜索。

# Foundations of the Theory of Performance-Based Ranking

**会议**: CVPR 2025  
**arXiv**: [2412.04227](https://arxiv.org/abs/2412.04227)  
**代码**: 无  
**领域**: 机器人  
**关键词**: 性能排名理论, 公理化定义, 排名分数, 二分类, 序理论  
**网页版**: [https://papernotes.org/CVPR2025/others/foundations_of_the_theory_of_performance-based_ranking/](https://papernotes.org/CVPR2025/others/foundations_of_the_theory_of_performance-based_ranking/)  

## 一句话总结
本文基于概率论和序理论建立了性能排名的严格数学基础，提出了包含6大支柱的通用框架和3条公理，定义了参数化的"排名分数"族，并在二分类任务中证明了 accuracy、TPR、TNR、PPV、F-score 等满足公理，而 MCC、几何均值等常用指标不适合用于排名。

## 研究背景与动机

1. **领域现状**：在计算机视觉、医学影像、体育分析等领域，基于性能的实体（算法、模型、设备等）排名极其普遍。各类竞赛（如 SoccerNet、VOT、CDnet）通过排名评估参赛算法的优劣。实践中，研究者通常选择一个或多个数值指标（如 accuracy、F1-score、MCC 等）来量化性能并据此排名。

2. **现有痛点**：(a) 150 个生物医学图像分析竞赛的批判分析表明，仅 23% 的竞赛说明了所用指标的合理性，仅 36% 报告了排名计算方法；(b) 至少存在 10 种不同的多指标排名方法，其性质基本未知；(c) "性能"与"数值分数"之间的混淆普遍存在——研究者常凭直觉或模仿选择指标，导致排名缺乏多样性。

3. **核心矛盾**：缺乏严格的数学基础来定义"什么是性能"、"性能的数学性质是什么"、"如何合法地比较性能"。现有实践中，性能被简单等同于数值分数，但没有人明确给出性能所在的可度量空间及其允许的运算。

4. **本文目标**：
    - 建立一个通用的数学框架来操作性能对象
    - 提出性能排序的公理化定义
    - 构建满足公理的通用排名分数族
    - 在二分类任务中验证哪些常用指标满足/违反公理

5. **切入角度**：将性能定义为概率测度，利用序理论中的预序关系来定义"更好"、"等价"、"不可比"等比较关系，通过"满意度"和"重要性"两个随机变量分别建模任务目标和应用偏好。

6. **核心 idea**：性能不是一个数值，而是一个概率测度；基于此，可以公理化地定义性能排序，并构造一个由"重要性"参数化的通用排名分数族 $R_I$，既覆盖了已知的有效指标，又揭示了部分常用指标的不合理性。

## 方法详解

### 整体框架

本文的框架如同一座"神殿"（图1），由6根支柱和3层楣梁构成：

**6大支柱（数学框架）**：
- 支柱1: 性能 $P$ 作为概率测度
- 支柱2: 预序关系 $\lesssim$ 用于比较性能
- 支柱3: 满意度 $S$ 建模任务
- 支柱4: 评估函数 $\Phi$ 建模实体评估
- 支柱5: 分数 $X$ 将性能映射为实数值
- 支柱6: 重要性 $I$ 编码应用偏好

**3层楣梁（理论构建）**：
- 楣梁1: 3条公理定义性能排序
- 楣梁2: 3个定理给出分数满足公理的充分条件
- 楣梁3: 排名分数族 $R_I$ 提供满足所有公理的通用解

### 关键设计

1. **性能作为概率测度**:
    - 功能：定义"性能"的数学本质
    - 核心思路：性能 $P$ 是定义在可度量空间 $(\Omega, \Sigma)$ 上的概率测度，而非简单的实数值。例如二分类中，$\Omega = \{tn, fp, fn, tp\}$，性能就是四元概率分布（即归一化的混淆矩阵）
    - 设计动机：概率论是处理不确定性和随机性的理想框架，而性能天然涉及不确定性；将性能定义为概率测度可以严格定义所有允许的操作

2. **预序关系与公理化排序**:
    - 功能：严格定义"更好"、"更差"、"等价"、"不可比"
    - 核心思路：通过预序 $\lesssim$（自反+传递）导出四种关系：$P_1 \sim P_2$（等价）、$P_1 > P_2$（更好）、$P_1 < P_2$（更差）、$P_1 \not\lesseqqgtr P_2$（不可比）
    - 三条公理：
        - **公理1**（利用预序）：排名函数必须基于预序 $\lesssim$，确保增减实体不影响已排名实体的相对顺序
        - **公理2**（利用满意度 $S$）：若使用实体 $\epsilon_1$ 的满意度确定 $\leq$ 使用 $\epsilon_2$ 的满意度，则 $P_1$ 不能优于 $P_2$
        - **公理3**（利用组合 $\Phi$）：通过组合可达性能不能得到比最优更好或比最差更差的性能
    - 设计动机：有了公理化定义，才能客观判断一个指标是否"合法"用于排名

3. **排名分数族 $R_I$**:
    - 功能：提供满足所有公理的通用参数化排名分数
    - 核心思路：定义 $R_I(P) = \frac{\mathbf{E}_P[IS]}{\mathbf{E}_P[I]}$，其中 $I$ 为重要性随机变量，$S$ 为满意度随机变量。该分数是期望满意度 $\mathbf{E}_P[S]$ 在经过重要性加权滤波 $\text{filter}_I$ 后的推广
    - 关键性质：
        - $R_I$ 可分解为 $X_S^E \circ \text{filter}_I$（重要性滤波 + 期望满意度）
        - 满意度的线性变换不影响排序
        - 重要性的缩放不影响排序（$R_{kI} = R_I$）
        - $R_I$ 是伪线性函数，保证所有轮廓集都是凸的
    - 设计动机：研究者面对众多指标时缺乏选择依据；排名分数族提供了一个由应用偏好参数化的无限指标家族，既覆盖已知有效指标，又能生成新指标

### 损失函数 / 训练策略

本文为纯理论工作，不涉及训练策略。核心"验证策略"包括三个测试：
- **测试1**：检验分数诱导的排序 $\lesssim_X$ 是否满足公理2（满意度一致性）
- **测试2**：检验凸组合的上界性质（公理3相关）
- **测试3**：检验凸组合的下界性质（公理3相关）

此外通过 Kendall's $\tau$ 秩相关系数分析各指标与排名分数族的相关性。

## 实验关键数据

### 主实验

在二分类任务中，对约30种常用指标进行三类测试（无约束/固定先验0.2/固定先验0.5）：

| 指标 | 无约束三测试 | 固定先验三测试 | 与排名分数最大相关 |
|------|-------------|---------------|-------------------|
| Accuracy | V/V/V | V/V/V | $\tau_{max} = 1$ |
| F1-score | V/V/V | V/V/V | $\tau_{max} = 1$ |
| TPR (Recall) | V/V/V | V/V/V | $\tau_{max} = 1$ |
| TNR (Specificity) | V/V/V | V/V/V | $\tau_{max} = 1$ |
| PPV (Precision) | V/V/V | V/V/V | $\tau_{max} = 1$ |
| NPV | V/V/V | V/V/V | $\tau_{max} = 1$ |
| Balanced Accuracy | V/X/X | V/V/V | $\tau_{max} = 0.713$ (无约束) |
| MCC | V/X/X | V/X/X | $\tau_{max} = 0.963$ (固定0.5) |
| Geometric Mean | V/X/X | V/X/V | $\tau_{max} = 0.831$ (固定0.2) |

### 消融实验

| 指标类别 | 无约束可用 | 固定先验可用 | 始终不可用 |
|---------|-----------|-------------|-----------|
| 绿色（始终合法） | Accuracy, TPR, TNR, PPV, NPV, F-scores | 同左 | — |
| 橙色（需固定先验） | — | Balanced Accuracy, Cohen's κ, Informedness | — |
| 黑色（不可用） | — | — | MCC, Geometric Mean, Markedness, Odds Ratio |

### 关键发现
- **发现1**：多个经典二分类指标（绿色组）在所有条件下满足全部三条公理，且与排名分数存在完美相关（$\tau_{max} = 1$）
- **发现2**：Balanced Accuracy、Cohen's κ 等橙色组指标仅在固定先验时可用于排名，无约束时违反公理
- **发现3**：MCC、几何均值等被广泛使用的指标，即使固定先验也无法满足公理，不应用于排名
- **发现4**：在所有满足公理的情况下，相应指标与某个排名分数具有完美秩相关，说明排名分数族覆盖面广

## 亮点与洞察
- **理论突破**：首次为性能排名提供公理化基础，将"性能"从含糊的数值概念提升为严格的概率测度对象
- **实用价值**：竞赛组织者可据此检验所选指标是否"合法"，避免出现"新增方法导致已有方法相对排序改变"的反直觉现象
- **意外发现**：MCC（Matthews Correlation Coefficient）被广泛推荐用于不平衡分类评估，但本文证明它在排名意义上不满足公理——这对大量使用 MCC 的研究社区构成重要警示
- **通用性**：排名分数族不仅适用于二分类，还可扩展到多分类、回归、检测、聚类、信息检索等多种任务（附录提供了详细示例）

## 局限与展望
- **局限1**：理论框架目前最完整的实例化仅针对二分类任务，对更复杂任务（如目标检测）的具体排名分数尚待深入研究
- **局限2**：排名分数族要求 $\Phi = \text{conv}$（凸组合封闭），其他形式的 $\Phi$ 尚未完全覆盖
- **局限3**：实验验证主要依赖理论证明和数值仿真（约6550个均匀分布的性能点），缺少真实竞赛场景的大规模验证
- **展望**：作者后续工作 [Halin et al., 2024] 提出了 "Tile" 可视化工具将排名分数组织在单一图中；[Piérard et al., 2024] 提供了使用 Tile 的实践指南，在74个分割分类器上进行了分析

## 相关工作与启发
- **vs Nguyen et al. [2023]**：该工作提出排名应具备可靠性、有意义性、数学一致性三个属性，但缺乏形式化框架。本文通过公理化定义和排名分数族在更深层次上解决了这些要求
- **vs Maier-Hein et al. [2018]**：该工作批判了生物医学竞赛中排名实践的混乱，但未提出替代理论。本文提供了理论基础来指导这些竞赛的指标选择
- **vs 经典评估综述 [Sokolova & Lapalme, 2009; Canbek et al., 2017]**：这些工作系统地列举和分析了各种指标，但未从排名合法性角度审视它们。本文证明其中部分常用指标在排名意义上是不合法的

## 评分
- 新颖性: ⭐⭐⭐⭐⭐ 首次为性能排名提供公理化数学基础，填补了长期理论空白
- 实验充分度: ⭐⭐⭐⭐ 理论证明严谨，数值验证全面，但缺少真实竞赛场景验证
- 写作质量: ⭐⭐⭐⭐⭐ 论文结构清晰，"神殿"隐喻贯穿始终，将复杂理论阐述得易于理解
- 价值: ⭐⭐⭐⭐⭐ 对各类竞赛和基准评测具有深远影响，MCC不适合排名的发现尤为重要

<!-- RELATED:START -->

<div class="related-papers" markdown="1">

## 相关论文

- [\[ICML 2025\] Bipartite Ranking From Multiple Labels: On Loss Versus Label Aggregation](../../ICML2025/others/bipartite_ranking_from_multiple_labels_on_loss_versus_label_aggregation.md)
- [\[ICML 2025\] Constrained Hamiltonian Systems on Observation-Induced Fiber Bundles: Theory of Symmetry and Integrability](../../ICML2025/others/constrained_hamiltonian_systems_on_observation-induced_fiber_bundles_theory_of_s.md)
- [\[AAAI 2026\] Measuring Model Performance in the Presence of an Intervention](../../AAAI2026/others/measuring_model_performance_in_the_presence_of_an_intervention.md)
- [\[ICML 2025\] LapSum -- One Method to Differentiate Them All: Ranking, Sorting and Top-k Selection](../../ICML2025/others/lapsum_--_one_method_to_differentiate_them_all_ranking_sorting_and_top-k_selecti.md)
- [\[CVPR 2026\] Bridging Domain Expertise and Generalization for Performance Estimation](../../CVPR2026/others/bridging_domain_expertise_and_generalization_for_performance_estimation.md)

</div>

<!-- RELATED:END -->
