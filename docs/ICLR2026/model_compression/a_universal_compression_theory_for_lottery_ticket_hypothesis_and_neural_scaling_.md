---
title: >-
  [论文解读] A universal compression theory for lottery ticket hypothesis and neural scaling laws
description: >-
  [ICLR 2026][模型压缩][彩票假说] 本文证明了一个通用压缩定理：任意置换不变函数可以被渐近压缩至 polylog(d) 规模且误差趋近于零（这是最优压缩率），由此直接推导出动态彩票假说的证明——任何网络可被压缩至多对数宽度同时保持学习动力学不变，以及数据集可被压缩至多对数大小同时保持损失景观不变，并且幂律缩放定律可被加速至任意快的衰减率。
tags:
  - "ICLR 2026"
  - "模型压缩"
  - "彩票假说"
  - "神经网络缩放定律"
  - "数据压缩"
  - "置换不变函数"
  - "理论证明"
---

[![在线阅读](https://img.shields.io/badge/%E5%9C%A8%E7%BA%BF%E9%98%85%E8%AF%BB-papernotes.org-1f6feb?style=flat-square&logo=readthedocs&logoColor=white)](https://papernotes.org/ICLR2026/model_compression/a_universal_compression_theory_for_lottery_ticket_hypothesis_and_neural_scaling_/)  
📖 在 [papernotes.org](https://papernotes.org/ICLR2026/model_compression/a_universal_compression_theory_for_lottery_ticket_hypothesis_and_neural_scaling_/) 阅读本文：支持目录导航、公式/图表渲染与全站搜索。

# A universal compression theory for lottery ticket hypothesis and neural scaling laws

**会议**: ICLR 2026  
**arXiv**: [2510.00504](https://arxiv.org/abs/2510.00504)  
**代码**: 无  
**领域**: Model Compression  
**关键词**: 彩票假说, 神经网络缩放定律, 数据压缩, 置换不变函数, 理论证明  
**网页版**: [https://papernotes.org/ICLR2026/model_compression/a_universal_compression_theory_for_lottery_ticket_hypothesis_and_neural_scaling_/](https://papernotes.org/ICLR2026/model_compression/a_universal_compression_theory_for_lottery_ticket_hypothesis_and_neural_scaling_/)  

## 一句话总结
本文证明了一个通用压缩定理：任意置换不变函数可以被渐近压缩至 polylog(d) 规模且误差趋近于零（这是最优压缩率），由此直接推导出动态彩票假说的证明——任何网络可被压缩至多对数宽度同时保持学习动力学不变，以及数据集可被压缩至多对数大小同时保持损失景观不变，并且幂律缩放定律可被加速至任意快的衰减率。

## 研究背景与动机

**领域现状**：训练大规模模型时，性能通常按照参数量和数据集大小的慢幂律进行缩放（neural scaling law），即 $L \sim d^{-\alpha}$，经验上语言模型的指数 $\alpha$ 多在 0.1–0.3 之间。这引出了一个根本性的理论和实际问题：**是否可以用显著更小的模型和显著更少的数据达到相当的性能？** 作者用一个直观对比凸显这个缺口——人脑在约 $10^8$ 个词的输入下就掌握母语，而当代大模型动辄需要万亿 token，两者数据效率相差约四个数量级。

这一问题与深度学习中两个广受关注、却一直被分开研究的主题密切相关：

**痛点一·彩票假说的动态版无证明**：Frankle & Carlin (2019) 的彩票假说（Lottery Ticket Hypothesis, LTH）认为随机初始化的网络中藏着"中奖票"——一个稀疏子网络独立训练就能追平完整网络。经验证据很多，但**动态版本**（压缩后的子网络不只是最终性能相当，整条学习动力学轨迹也保持不变）一直缺理论证明。

**痛点二·缩放定律的慢幂律能否打破**：幂律缩放 $L \sim d^{-\alpha}$ 意味着规模越大、收益越慢，目前没有原则性的方法回答这条慢衰减究竟能不能、能加速到多快。

**核心矛盾**：这两个现象在经验上都被反复探索，却各说各话、缺一个统一的理论解释；已有理论要么只覆盖特殊网络结构，要么假设过强。

**核心 idea**：作者发现两者背后是同一种结构——置换对称性。只要把网络神经元和数据样本都看成可互换的"对象"，就能用一条关于置换不变函数的压缩定理同时回答上面两个问题。

## 方法详解

### 整体框架
全文围绕一个**通用压缩定理（Universal Compression Theorem）**展开：任意作用在 $d$ 个对象上的置换不变函数都能被一个只作用在 $\text{polylog}(d)$ 个对象上的函数渐近逼近，误差随 $d\to\infty$ 趋于零，且这个对数级压缩率被证明是不可改善的最优值。把对象解读为神经元就得到动态彩票假说，解读为数据样本就得到数据集压缩与缩放定律加速，原本两个看似无关的现象由此统一在同一条定理之下。

### 关键设计

**1. 通用压缩定理：把置换对称性兑换成对数级压缩率**

定理的出发点是大模型里普遍存在的置换不变性——全连接层的神经元、attention 的多个 head 之间互换顺序并不改变网络计算的函数，这种冗余正是可压缩性的根源。定理形式化地断言：对任意作用在 $d$ 个对象上的通用置换不变函数 $f$，都存在一个只依赖 $\text{polylog}(d)$ 个对象的函数 $\tilde{f}$，使得 $\|f-\tilde{f}\|\to 0$ 当 $d\to\infty$。证明用置换群的表示论刻画 $f$ 的结构，再构造性地给出从 $d$ 维到 $\text{polylog}(d)$ 维的压缩映射，因此结论不只是存在性的，而是给出了具体的压缩对象，便于后续落到网络和数据两个场景。与此配套的下界证明说明 $\text{polylog}(d)$ 已经是极限：再往下压误差就无法消失，这一最优性把后续所有压缩方法的理论天花板钉死在对数级。

**2. 推论 (Ia)——动态彩票假说：压到对数宽度还保住整条训练轨迹**

把定理里的"对象"换成网络神经元，立刻得到比传统彩票假说更强的结论：对宽度为 $d$ 的网络，存在一个宽度仅 $\text{polylog}(d)$ 的子网络，二者在相同优化算法下不仅最终性能相当，连整条学习动力学轨迹（损失曲线、梯度流向）都在渐近意义上一致。Frankle & Carlin 原版只保证"中奖票"独立训练后能追平最终精度，属于静态结论；这里保留的是整个训练过程，因此称为动态彩票假说，也是该问题第一次拿到理论证明。

**3. 推论 (Ib)——数据集压缩与缩放定律加速：把慢幂律换成快衰减**

把"对象"换成数据样本，则一个大数据集可被压到对数大小而保持对应模型的损失景观不变。更关键的推论落在缩放定律上：经验幂律 $L\sim d^{-\alpha}$ 意味着性能随规模增大而越改越慢，而压缩定理表明这条慢衰减可以被加速为任意快的幂律，乃至指数形式 $\exp(-\alpha'\sqrt[m]{d})$。这在理论上给出了打破慢幂律、用更少数据逼近同等性能的可能路径。

### 证明思路与适用范围
本文是纯理论工作，不涉及具体训练流程，核心贡献全部落在数学证明上。技术路线是：先借助 Deep Sets 式表示 $f(w_1,\dots,w_d)=h\big(\sum_i g(w_i)\big)$ 把任意光滑置换不变函数写成可分析的形式，再构造性地给出从 $d$ 个对象到 $\text{polylog}(d)$ 个对象的压缩映射，并以下界证明确立 $\text{polylog}(d)$ 压缩率在常数因子内最优，最后把抽象定理分别具体化到神经网络宽度（推论 Ia）与数据集规模（推论 Ib）。需要注意定理依赖光滑性与置换对称性假设，对位置编码、ReLU 非光滑等违反假设的结构需额外讨论，结论也是在 $d\to\infty$ 的渐近意义下成立。

## 实验关键数据

### 主实验
本文以理论证明为核心，实验部分主要用于验证理论预测的合理性。

| 验证场景 | 理论预测 | 实验观察 | 一致性 |
|----------|---------|---------|--------|
| 网络宽度压缩 | polylog(d) 宽度足以保持性能 | 大幅压缩后性能保持良好 | 一致 |
| 数据集压缩 | polylog(d) 数据量即足够 | 小数据集上损失景观结构保持 | 一致 |
| 缩放定律行为 | 可加速至快于幂律的衰减 | 在合适条件下观察到加速缩放 | 一致 |

### 消融实验

| 配置 | 关键指标 | 说明 |
|------|---------|------|
| 不同网络宽度 | 压缩vs性能曲线 | 验证 polylog 压缩率的可实现性 |
| 不同数据集大小 | 损失景观相似度 | 验证数据集压缩后损失景观的保持 |
| 不同缩放指数 α | 加速后的衰减率 | 验证缩放定律可被加速的理论预测 |

### 关键发现
- **polylog(d) 是最优压缩率**: 不仅证明了 polylog(d) 的可达性，还证明了这是不可进一步改善的下界
- **动态彩票假说成立**: 首次给出了动态版本（保持学习动力学不变）的理论证明
- **缩放定律可被打破**: 理论上幂律缩放 $L \sim d^{-\alpha}$ 可以被加速至 $\exp(-\alpha' \sqrt[m]{d})$，这对大规模模型训练的效率有深刻启示
- **置换不变性是关键**: 压缩能力的来源在于神经网络中广泛存在的置换对称性

## 亮点与洞察
- **统一理论框架**: 用一个通用压缩定理同时回答了彩票假说和缩放定律两个看似不相关的问题，展现了深刻的理论洞察
- **构造性证明**: 证明不仅是存在性的，而是给出了具体的压缩构造，增强了理论的实际指导意义
- **最优性保证**: 证明了 polylog(d) 是不可改善的最优压缩率，为未来的压缩方法设定了理论上限
- **对缩放定律的重新理解**: 揭示了慢幂律缩放并非不可打破——通过适当的压缩策略，效率可以大幅提升
- **跨领域影响**: 理论结果涉及统计物理（无序系统）、信息论、机器学习等多个领域

## 局限与展望
- **理论与实践的差距**: 虽然证明是构造性的，但实际实现该压缩（特别是对大型 Transformer）的算法仍不明确
- **渐近性质**: 定理在渐近意义下成立（d → ∞），对有限规模网络的适用性需要进一步分析
- **置换不变性假设**: 并非所有神经网络结构都具有完美的置换不变性（如位置编码、固定架构等），对违反此假设的情况需要更多讨论
- **缩放定律加速的实际可操作性**: 虽然理论上可以加速缩放定律，但如何在实际训练中实现这种加速尚需探索
- **仅考虑了宽度压缩**: 对深度压缩（层数减少）的分析尚未涵盖

## 相关工作与启发
- **Frankle & Carlin (2019) 彩票假说**: 原始版本聚焦于静态性能保持，本文扩展至动态学习过程的保持
- **Kaplan et al. (2020) 神经缩放定律**: 经验性地建立了缩放定律，本文从理论上揭示了打破其限制的可能性
- **信息论与压缩**: 与 Kolmogorov 复杂度和信息论中的率失真理论有深层联系
- **置换等变网络**: Deep Sets、Invariant Theory 等工作为理解置换不变性提供了背景
- **启发**: 对称性（如置换不变性）不仅是简化计算的工具，更是压缩和泛化的根本来源。未来的模型设计可以更有意识地利用这些对称性来提升效率。

## 评分
- 新颖性: ⭐⭐⭐⭐⭐
- 实验充分度: ⭐⭐⭐
- 写作质量: ⭐⭐⭐⭐
- 价值: ⭐⭐⭐⭐⭐

<!-- RELATED:START -->

<div class="related-papers" markdown="1">

## 相关论文

- [\[ICML 2026\] Model Merging Scaling Laws in Large Language Models](../../ICML2026/model_compression/model_merging_scaling_laws_in_large_language_models.md)
- [\[ICLR 2026\] SGD-Based Knowledge Distillation with Bayesian Teachers: Theory and Guidelines](sgd-based_knowledge_distillation_with_bayesian_teachers_theory_and_guidelines.md)
- [\[ICML 2026\] LLMs as Noisy Channels: A Shannon Perspective on Model Capacity and Scaling Laws](../../ICML2026/model_compression/llms_as_noisy_channels_a_shannon_perspective_on_model_capacity_and_scaling_laws.md)
- [\[ACL 2026\] Task-Stratified Knowledge Scaling Laws for Post-Training Quantized LLMs](../../ACL2026/model_compression/task-stratified_knowledge_scaling_laws_for_post-training_quantized_large_languag.md)
- [\[ICLR 2026\] UNITE: Universal Knowledge Integration from Task-Specific Experts](unite_universal_knowledge_integration_from_task-specific_experts.md)

</div>

<!-- RELATED:END -->
