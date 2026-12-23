---
title: >-
  [论文解读] Online Prediction of Stochastic Sequences with High Probability Regret Bounds
description: >-
  [ICLR 2026][强化学习][在线预测] 重新审视有限时间范围 $T$ 下随机序列的通用预测经典问题，首次给出以高概率成立的消退遗憾界（形式为 $O(T^{-1/2}\delta^{-1/2})$），与已有的期望遗憾界 $O(T^{-1/2})$ 形式高度一致，并证明在不附加额外假设时 $\delta$ 的指数无法改进。
tags:
  - "ICLR 2026"
  - "强化学习"
  - "在线预测"
  - "随机序列"
  - "高概率遗憾界"
  - "通用预测"
  - "可数字母表"
---

[![在线阅读](https://img.shields.io/badge/%E5%9C%A8%E7%BA%BF%E9%98%85%E8%AF%BB-papernotes.org-1f6feb?style=flat-square&logo=readthedocs&logoColor=white)](https://papernotes.org/ICLR2026/reinforcement_learning/online_prediction_of_stochastic_sequences_with_high_probability_regret_bounds/)  
📖 在 [papernotes.org](https://papernotes.org/ICLR2026/reinforcement_learning/online_prediction_of_stochastic_sequences_with_high_probability_regret_bounds/) 阅读本文：支持目录导航、公式/图表渲染与全站搜索。

# Online Prediction of Stochastic Sequences with High Probability Regret Bounds

**会议**: ICLR 2026  
**arXiv**: [2602.16236](https://arxiv.org/abs/2602.16236)  
**代码**: 无  
**领域**: 强化学习 / 在线学习理论  
**关键词**: 在线预测, 随机序列, 高概率遗憾界, 通用预测, 可数字母表  
**网页版**: [https://papernotes.org/ICLR2026/reinforcement_learning/online_prediction_of_stochastic_sequences_with_high_probability_regret_bounds/](https://papernotes.org/ICLR2026/reinforcement_learning/online_prediction_of_stochastic_sequences_with_high_probability_regret_bounds/)  

## 一句话总结

重新审视有限时间范围 $T$ 下随机序列的通用预测经典问题，首次给出以高概率成立的消退遗憾界（形式为 $O(T^{-1/2}\delta^{-1/2})$），与已有的期望遗憾界 $O(T^{-1/2})$ 形式高度一致，并证明在不附加额外假设时 $\delta$ 的指数无法改进。

## 研究背景与动机

通用预测（Universal Prediction）是信息论和在线学习的经典问题：给定一个由未知随机过程生成的序列，学习者的目标是对每一步的下一观测进行最优预测，使其累积损失（遗憾/regret）尽可能逼近"知道真实分布的先知"策略。

在已有文献中，通用预测的遗憾界主要以**期望**形式给出。例如，对于可数字母表上的随机过程，经典结果给出的期望遗憾收敛率为 $O(T^{-1/2})$。然而，期望界存在本质局限：

**尾部风险不可控**：期望界只保证"平均"表现良好，但不排除在某些（可能概率不低的）实现路径上遗憾极大

**不适合风险敏感场景**：在安全关键、金融风控等应用中，需要的是"除了极小概率事件外，遗憾一定不超过某个阈值"这类更强的高概率保证

**理论空白**：是否能在不显著牺牲收敛率的情况下，将期望界提升为高概率界，这一问题此前尚未解决

本文的核心贡献就是回答了这个问题：**可以**——并给出了形式上与期望界高度一致的高概率界，代价仅是多一个 $\delta^{-1/2}$ 因子。

## 方法详解

### 整体框架

学习者在已知有限时间范围 $T$ 内，逐步观测由未知平稳可遍历过程 $P$ 生成的序列 $X_1,\dots,X_T$（字母表为可数集 $\mathcal{X}$，可无限可数），每步用 $\hat{q}_t(\cdot\mid X^{t-1})$ 预测下一观测的条件分布。衡量好坏的累积遗憾取对数损失/KL 散度形式 $R_T=\sum_{t=1}^T D_{\text{KL}}(p_t\,\|\,\hat{q}_t)$，其中 $p_t$ 为真实条件分布。论文的全部工作是把这一遗憾从"期望意义下小"提升到"以高概率小"，且只走数学分析、不涉及任何训练或优化：先用鞅集中给出一个高概率上界，再用对抗构造证明这个界在置信参数 $\delta$ 上无法再省，最后把整套结论从有限字母表推广到一般的可数字母表。

### 关键设计

**1. 高概率上界：用鞅集中把"平均好"换成"几乎总是好"**

已有文献对可数字母表上的通用预测只给出期望遗憾界 $E[R_T]=O(\sqrt{T})$，归一化后即 $E[R_T/T]=O(T^{-1/2})$。但期望小并不排除少数实现路径上 $R_T$ 极大——对安全关键、金融风控这类风险敏感场景，需要的是"除极小概率事件外遗憾一定不超阈值"的尾部控制，期望界给不了。论文改而追求形如 $P(R_T/T\ge\epsilon)\le\delta$ 的保证。最朴素的做法是对期望界直接套 Markov 不等式，但那只能得到 $\epsilon=O(T^{-1/2}\delta^{-1})$，$\delta$ 的指数停在 $-1$，一旦要求高置信（$\delta$ 很小）界就迅速变松。论文转而把累积遗憾分解成一个鞅序列，借助过程的混合性质与 Azuma-Hoeffding 类集中不等式逐项控制，从而把指数改进到 $-1/2$，得到

$$P\!\left(R_T/T \ge O(T^{-1/2}\delta^{-1/2})\right)\le\delta.$$

也就是以至少 $1-\delta$ 的概率，归一化遗憾不超过 $O(T^{-1/2}\delta^{-1/2})$——与期望界形式高度一致，只多出一个刻画"置信代价"的 $\delta^{-1/2}$ 因子。这一步看似只是常数级改写，却是整篇结果区别于"对期望界套 Markov"这一平凡推论的核心技术。

**2. 匹配下界：对抗构造证明 $\delta^{-1/2}$ 是问题本身的极限**

仅有上界还不知道它紧不紧——$\delta^{-1/2}$ 到底是分析不够利落，还是问题的固有代价？论文在不附加任何额外假设（如更强混合条件、指数矩条件）的前提下构造对抗性实例，证明任何预测器都无法把 $\delta$ 的指数压到比 $-1/2$ 更优。其根源在于随机过程的内在变异性（inherent variability）：不同于独立同分布设定能享受更强集中，可遍历过程的固有波动天然限制了高概率集中度。上界与下界在 $\delta$ 依赖上由此精确匹配，给出了完整刻画——这种上下界吻合在理论工作中并不常见。

**3. 推广到可数（含无限可数）字母表：摆脱"字母表有限"的便利假设**

上述结果若只对有限字母表成立，适用面会大打折扣。相比有限情形，可数字母表的模型类更丰富，需要在无限维分布空间上处理一致收敛，证明技术更复杂。论文让鞅集中与下界构造两套论证都直接覆盖这一更一般设定，使最终的界在形式上与有限字母表情形保持一致，而不依赖字母表有限这一便利假设。

### 损失函数 / 训练策略

论文是纯理论工作，没有训练过程，核心是数学分析而非优化算法。预测损失取标准的对数损失，遗憾以 KL 散度度量；高概率分析依赖鞅集中不等式，随机过程的刻画则用到互信息、条件熵等信息论工具。

## 实验关键数据

### 主实验

本文为纯理论贡献，主要结果为定理和命题形式：

| 结果类型 | 界的形式 | 概率保证 | 字母表 | 备注 |
|---------|---------|---------|--------|------|
| 已有期望界 | $E[R_T/T] = O(T^{-1/2})$ | 期望 | 可数 | 文献已知 |
| **本文高概率界** | $R_T/T \leq O(T^{-1/2}\delta^{-1/2})$ | $\geq 1-\delta$ | 可数 | 新结果 |
| Markov 不等式转换 | $R_T/T \leq O(T^{-1/2}\delta^{-1})$ | $\geq 1-\delta$ | — | 平凡转换 |
| **本文下界** | $\delta^{-1/2}$ 指数不可提升 | — | — | 匹配上界 |

### 消融实验

| 方法/条件 | δ 指数 | 是否最优 | 说明 |
|----------|--------|---------|------|
| 期望界 + Markov 不等式 | $-1$ | 否 | 过于粗糙的转换 |
| 本文高概率分析 | $-1/2$ | **是** | 通过精细分析改进 |
| 加强假设（如强混合） | 可能更好 | 条件依赖 | 需额外假设 |

### 关键发现

1. **期望界到高概率界的代价是平方根**：从 $O(T^{-1/2})$ 到 $O(T^{-1/2}\delta^{-1/2})$，额外付出的 $\delta^{-1/2}$ 因子是必要且充分的
2. **不可能性结果的根本原因**：随机过程的内在变异性（inherent variability）限制了高概率集中度，不同于独立同分布设定中更强的集中现象
3. **与有限字母表结果的对比**：可数字母表的结果在形式上与有限字母表一致，但证明技术更复杂

## 亮点与洞察

1. **极致简洁的主定理**：$O(T^{-1/2}\delta^{-1/2})$ 与期望界 $O(T^{-1/2})$ 形式高度一致，多出的 $\delta^{-1/2}$ 因子优雅地刻画了"概率保证的代价"
2. **上下界匹配**：不仅给出了高概率界，还通过不可能性证明了其最优性，这在理论研究中非常罕见且珍贵
3. **重新审视经典问题**：在已有大量文献的经典问题上仍能找到未回答的自然问题并给出完美解答，体现了深厚的理论功底
4. **连接两大研究传统**：将信息论中的通用预测与在线学习中的高概率分析有机结合

## 局限与展望

1. **需知 $T$**：学习者需要预先知道时间范围 $T$，对于 anytime（任意时刻成立的）设定的推广值得探索
2. **平稳性假设**：是否能推广到非平稳或对抗性环境是重要方向
3. **实际算法效率**：理论结果是否对应计算高效的预测算法需要进一步讨论
4. **更一般的损失函数**：本文聚焦于对数损失/KL 散度，能否推广到其他损失（如平方损失、绝对损失）有待研究
5. **有限样本常数**：$O(\cdot)$ 记号隐藏的常数对实际应用的影响值得分析

## 相关工作与启发

- **Rissanen 的随机复杂度理论**：通用预测与数据压缩的深层联系，本文的遗憾界也可解读为编码长度的界
- **Coverage & Online Learning**：在线学习中的高概率分析（如 PAC-Bayes 界、鞅方法）提供了关键技术工具
- **Cesà-Bianchi & Lugosi 的在线凸优化**：本文将该领域的高概率分析技术迁移到通用预测问题
- 本文的不可能性结果技术可能启发在线学习其他问题中的下界证明

## 评分

- 新颖性: ⭐⭐⭐⭐ — 经典问题的新回答，技术上可能非平凡但概念创新有限
- 实验充分度: ⭐⭐⭐ — 纯理论工作，无实验验证，但定理本身即为"实验"
- 写作质量: ⭐⭐⭐⭐ — 理论论文的清晰表述需要高水平技巧
- 价值: ⭐⭐⭐⭐ — 填补了理论空白，上下界匹配具有数学上的完美性

<!-- RELATED:START -->

<div class="related-papers" markdown="1">

## 相关论文

- [\[ICML 2026\] Data- and Variance-dependent Regret Bounds for Online Tabular MDPs](../../ICML2026/reinforcement_learning/data-_and_variance-dependent_regret_bounds_for_online_tabular_mdps.md)
- [\[ICLR 2026\] Towards High Data Efficiency in Reinforcement Learning with Verifiable Reward](towards_high_data_efficiency_in_reinforcement_learning_with_verifiable_reward.md)
- [\[ICLR 2026\] Solving General-Utility Markov Decision Processes in the Single-Trial Regime with Online Planning](solving_general-utility_markov_decision_processes_in_the_single-trial_regime_wit.md)
- [\[ICLR 2026\] Post-training Large Language Models for Diverse High-Quality Responses](post-training_large_language_models_for_diverse_high-quality_responses.md)
- [\[NeurIPS 2025\] Bandit and Delayed Feedback in Online Structured Prediction](../../NeurIPS2025/reinforcement_learning/bandit_and_delayed_feedback_in_online_structured_prediction.md)

</div>

<!-- RELATED:END -->
