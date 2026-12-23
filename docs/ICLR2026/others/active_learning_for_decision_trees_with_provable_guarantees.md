---
title: >-
  [论文解读] Active Learning for Decision Trees with Provable Guarantees
description: >-
  [ICLR 2026][主动学习] 为决策树主动学习提供首个理论保证：(1) 首次分析决策树的不一致系数（disagreement coefficient）并给出 $O(\ln^{OPT}(n))$ 上界；(2) 提出首个达到乘法误差 $(1+\epsilon)$ 保证的二分类主动学习算法；结合两者实现数据集大小的多对数标签复杂度。
tags:
  - "ICLR 2026"
  - "主动学习"
  - "决策树"
  - "标签复杂度"
  - "不一致系数"
  - "乘法误差"
---

[![在线阅读](https://img.shields.io/badge/%E5%9C%A8%E7%BA%BF%E9%98%85%E8%AF%BB-papernotes.org-1f6feb?style=flat-square&logo=readthedocs&logoColor=white)](https://papernotes.org/ICLR2026/others/active_learning_for_decision_trees_with_provable_guarantees/)  
📖 在 [papernotes.org](https://papernotes.org/ICLR2026/others/active_learning_for_decision_trees_with_provable_guarantees/) 阅读本文：支持目录导航、公式/图表渲染与全站搜索。

# Active Learning for Decision Trees with Provable Guarantees

**会议**: ICLR 2026  
**arXiv**: [2601.20775](https://arxiv.org/abs/2601.20775)  
**代码**: 无  
**领域**: 主动学习 / 理论  
**关键词**: 主动学习, 决策树, 标签复杂度, 不一致系数, 乘法误差  
**网页版**: [https://papernotes.org/ICLR2026/others/active_learning_for_decision_trees_with_provable_guarantees/](https://papernotes.org/ICLR2026/others/active_learning_for_decision_trees_with_provable_guarantees/)  

## 一句话总结
为决策树主动学习提供首个理论保证：(1) 首次分析决策树的不一致系数（disagreement coefficient）并给出 $O(\ln^{OPT}(n))$ 上界；(2) 提出首个达到乘法误差 $(1+\epsilon)$ 保证的二分类主动学习算法；结合两者实现数据集大小的多对数标签复杂度。

## 研究背景与动机

### 领域现状

**领域现状**：主动学习通过策略性选择最有信息量的数据点进行标注来减少标签需求。决策树因可解释性和特征选择能力被广泛使用（Random Forest, XGBoost 的基础）。

**现有痛点**：决策树的主动学习缺乏严格的理论基础——之前没有对其不一致系数的显式计算，也没有针对分类任务的乘法误差主动学习算法。加性误差算法无法适配乘法误差设置（以适应性估计最优误差 $\eta$ 需要 $O(1/\eta)$ 的标签量，失去了效率优势）。

**核心矛盾**：理论上需要不一致系数的界来保证标签效率，但对决策树类这个界之前只知道是有限的而无法定量。乘法误差模型比加性误差更强（可实现的设置下保证完美分类），但需要全新的算法设计。

**本文目标** 建立决策树主动学习的标签复杂度理论。

**切入角度**：分析 LineTree 概念分解决策树的不一致区域，设计利用"版本空间收缩停滞信号"来下界最优误差的新算法。

**核心 idea**：决策树在两个自然假设下（根到叶路径查询不同维度+网格数据）不一致系数为多对数，结合新的乘法误差算法可实现多对数标签复杂度。

## 方法详解

### 整体框架
全文要回答一个问题：决策树的主动学习到底能省多少标签，能不能有可证明的保证。论文把它拆成两个相互独立、最后再拼起来的部分。第一部分是纯组合分析，给决策树这个假设类算出不一致系数 $\theta$ 的显式界，这是套用现成标签复杂度框架的前提；第二部分是一个与决策树无关的通用算法，第一次让主动学习在分类任务上拿到乘法误差 $(1+\epsilon)$ 的保证。两块各自成立，组合起来落到决策树上，就得到 Corollary 1.3：标签复杂度是数据集大小的多对数级。最后再补一条下界，证明这套算法对 $\epsilon$ 的依赖已经接近最优、没把效率留在桌上。

### 关键设计

**1. 决策树不一致系数分析（Theorem 1.1）：把"标签到底要花多少"这件事和一个可计算的几何量挂钩**

主动学习能省多少标签，理论上由不一致系数 $\theta$ 决定——Hanneke 2014 的经典结果把标签复杂度写成 $\theta \cdot \text{poly}(\text{VC-dim}, \ln n, 1/\epsilon)$，所以只要 $\theta$ 小，总标签量就小。痛点在于，决策树类的 $\theta$ 之前只被 Balcan et al. 2010 证明"有限"，却始终没人算出具体是多少，框架就用不起来。本文的做法是把一棵决策树拆成若干 LineTree（每个对应一条根到叶的路径所诱导的子结构），先逐个分析单条 LineTree 的不一致区域有多大，再把这些区域组合回整棵树。在两个自然假设下——根到叶路径上每一步查询不同的特征维度、且数据落在网格分布上——组合的结果是 $\theta = O(\ln^{OPT}(n))$，一个关于数据集大小的多对数量级。代回 Hanneke 的框架，多对数的 $\theta$ 直接换来多对数的总标签复杂度，这也是整篇能省标签的根源。

**2. 乘法误差主动学习算法（Algorithm 2, Theorem 1.2）：用版本空间"卡住不动"当信号，绕开估计最优误差的死循环**

乘法误差模型比加性误差更强：在可实现设置下它能保证完美分类，但代价是旧算法搬不过来。加性误差的算法要先估计最优误差 $\eta$ 才能定精度，而把 $\eta$ 估准本身就要 $O(1/\eta)$ 个标签——越想要乘法保证、$\eta$ 越小，估计反而越贵，主动学习的效率优势全被吃掉，形成一个 catch-22。本文的算法不去显式估计 $\eta$：它维护一个版本空间（还没被排除、仍可能是最优的那批分类器），每轮靠新标签去精炼、收缩这个集合。关键创新是读"收缩停滞"这个信号——如果某一轮版本空间不再显著变小，就说明剩下的分歧不是噪声而是最优误差本身已经较大，于是可以就地停下。这等于用算法的内在动力学间接下界了 $\eta$，既拿到 $(1+\epsilon)$ 的乘法保证，又不用为估计 $\eta$ 额外烧标签。

**3. 标签复杂度下界（Theorem 4.3）：证明上面算法对 $\epsilon$ 的依赖已经接近最优**

光有上界还不够，得说明算法不是在浪费标签。论文挑了最简单的假设类——决策桩（decision stump，单次划分）——在它上面构造下界，表明任何乘法误差主动学习算法在 $\epsilon$ 这一项上的标签消耗都逃不掉某个量级。由于决策桩是决策树的特例，这条下界顺带说明前面算法关于 $\epsilon$ 的依赖已经近最优，理论上没有大的改进空间被留在桌上。

### 损失函数 / 训练策略
本文是纯理论贡献，不涉及具体训练。算法框架建立在 disagreement-based active learning 之上，所有保证以版本空间精炼的标签查询次数来度量。

## 实验关键数据

### 主实验
本文为纯理论贡献，无实验结果。

### 关键理论结果

| 定理 | 内容 | 意义 |
|------|------|------|
| Theorem 1.1 | $\theta = O(\ln^{OPT}(n))$ | 首个决策树不一致系数界 |
| Theorem 1.2 | 乘法误差算法 | 首个 $(1+\epsilon)$ 分类主动学习 |
| Corollary 1.3 | 多对数标签复杂度 | 两者结合的核心结果 |
| Theorem 4.3 | 下界 | $\epsilon$ 依赖近最优 |

### 关键发现
- 两个假设都是必要的：放松任一假设（允许路径上重复查询同一维度，或非网格数据）都导致多项式标签复杂度
- 乘法误差框架在可实现设置下保证完美分类——加性误差做不到
- 版本空间停滞信号是区分乘法和加性误差算法的关键技术创新

## 亮点与洞察
- **理论空白的填补**：Balcan et al. 2010 只断言决策树不一致系数是有限的但未给出计算；本文时隔 16 年首次给出显式界——这是理论计算机科学中重要的"从存在到构造"的进步
- **乘法 vs 加性误差的不等价**：形式化证明了加性误差算法不能直接适配乘法误差设置，需要全新算法——这是主动学习理论中的概念性贡献
- **必要性的证明**：不仅给出充分条件下的上界，还证明假设的必要性，理论完备

## 局限与展望
- 两个关键假设（不同维度查询+网格数据）在实际应用中可能不成立
- 纯理论贡献，缺乏实验验证在实际数据集上的表现
- 标签复杂度虽然是多对数的但常数因子中包含 $2^{OPT}$ 等项，实际可能较大
- 仅考虑二分类，多分类扩展有待研究

## 相关工作与启发
- **vs Balcan et al. 2010**: 他们证明了不一致系数有限但未定量；本文给出显式界 $O(\ln^{OPT}(n))$
- **vs Hanneke 2014**: Hanneke 的框架用加性误差保证；本文首次实现乘法误差保证
- **vs Hopkins et al. 2021**: Hopkins 用更强的查询模型（比较查询）且假设可实现；本文用标准标签查询且不假设可实现

## 评分
- 新颖性: ⭐⭐⭐⭐⭐ 首次分析决策树不一致系数+首个乘法误差分类算法，两个独立的理论贡献
- 实验充分度: ⭐⭐ 纯理论论文，无实验
- 写作质量: ⭐⭐⭐⭐ 理论推导严谨，但符号密度高
- 价值: ⭐⭐⭐⭐ 填补了主动学习理论中的重要空白

<!-- RELATED:START -->

<div class="related-papers" markdown="1">

## 相关论文

- [\[ICLR 2026\] Scaling Direct Feedback Learning with Jacobian Alignment Guarantees](scaling_direct_feedback_learning_with_jacobian_alignment_guarantees.md)
- [\[ICLR 2026\] From Fields to Random Trees](from_fields_to_random_trees.md)
- [\[NeurIPS 2025\] Improving Decision Trees through the Lens of Parameterized Local Search](../../NeurIPS2025/others/improving_decision_trees_through_the_lens_of_parameterized_local_search.md)
- [\[AAAI 2026\] From Decision Trees to Boolean Logic: A Fast and Unified SHAP Algorithm](../../AAAI2026/others/from_decision_trees_to_boolean_logic_a_fast_and_unified_shap_algorithm.md)
- [\[ICML 2026\] Decision Tree Learning on Product Spaces](../../ICML2026/others/decision_tree_learning_on_product_spaces.md)

</div>

<!-- RELATED:END -->
