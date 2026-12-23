---
title: >-
  [论文解读] SafeDPO: A Simple Approach to Direct Preference Optimization with Enhanced Safety
description: >-
  [ICLR 2026 Oral][LLM对齐][safety alignment] 重新审视安全约束 RLHF 目标并证明其存在闭式最优策略，据此推导出等价的可处理目标 SafeDPO，仅需在标准 DPO 上加入安全感知数据变换和安全 margin 项（1 个额外超参数），无需奖励/代价模型，在 PKU-SafeRLHF-30K 上实现 96.87% 无害率且保持竞争力的有用性，训练速度比 SafeRLHF 快 25×。
tags:
  - "ICLR 2026 Oral"
  - "LLM对齐"
  - "safety alignment"
  - "DPO"
  - "constrained optimization"
  - "safety margin"
  - "PKU-SafeRLHF"
---

[![在线阅读](https://img.shields.io/badge/%E5%9C%A8%E7%BA%BF%E9%98%85%E8%AF%BB-papernotes.org-1f6feb?style=flat-square&logo=readthedocs&logoColor=white)](https://papernotes.org/ICLR2026/llm_alignment/safedpo_preference_optimization_safety/)  
📖 在 [papernotes.org](https://papernotes.org/ICLR2026/llm_alignment/safedpo_preference_optimization_safety/) 阅读本文：支持目录导航、公式/图表渲染与全站搜索。

# SafeDPO: A Simple Approach to Direct Preference Optimization with Enhanced Safety

**会议**: ICLR 2026 Oral  
**arXiv**: [2505.20065](https://arxiv.org/abs/2505.20065)  
**代码**: 无  
**领域**: AI Safety / LLM对齐  
**关键词**: safety alignment, DPO, constrained optimization, safety margin, PKU-SafeRLHF  
**网页版**: [https://papernotes.org/ICLR2026/llm_alignment/safedpo_preference_optimization_safety/](https://papernotes.org/ICLR2026/llm_alignment/safedpo_preference_optimization_safety/)  

## 一句话总结
重新审视安全约束 RLHF 目标并证明其存在闭式最优策略，据此推导出等价的可处理目标 SafeDPO，仅需在标准 DPO 上加入安全感知数据变换和安全 margin 项（1 个额外超参数），无需奖励/代价模型，在 PKU-SafeRLHF-30K 上实现 96.87% 无害率且保持竞争力的有用性，训练速度比 SafeRLHF 快 25×。

## 研究背景与动机

**领域现状**：LLM 部署需要同时保证有用性（helpfulness）和安全性（safety），主流做法是将安全约束引入 RLHF，如 SafeRLHF 使用拉格朗日方法约束代价函数。

**现有痛点**：(a) SafeRLHF 需要训练奖励模型+代价模型+两个 value 网络+在线采样，共 6 个网络，复杂度极高（训练 35,200 秒 vs DPO 的 1,388 秒）；(b) SACPO 等方法依赖近似放松，无法保证收敛到原始安全约束问题的解；(c) 直接在 DPO 上分别训练有用性/无害性数据效果不佳——DPO-HELPFUL 有用但不安全，DPO-HARMLESS 安全但不有用。

**核心矛盾**：有用性和安全性之间存在天然张力——模型越"配合"用户请求越有用，但也越容易生成有害内容。如何在单阶段训练中同时兼顾？

**本文目标** 能否找到安全约束优化问题的闭式解，从而像 DPO 一样用监督学习直接训练，避免复杂的多阶段管线？

**切入角度**：将安全约束转化为代价增强奖励 $r_c(x,y) = r(x,y)$ if safe, $-\infty$ if unsafe，这使得不安全响应在最优策略中概率为零，且该问题有闭式最优策略。

**核心 idea**：通过安全感知的数据变换（交换不安全 winner）+ 安全 margin 项，将安全约束精确编码进 DPO 损失中，无需额外模型。

## 方法详解

### 整体框架
SafeDPO 想解决的问题是：让一个模型同时变得有用又安全，但又不想付出 SafeRLHF 那套训练 6 个网络、在线采样的代价。它的切入点是从理论端入手——先证明带安全约束的 RLHF 目标存在一个闭式最优策略，再像 DPO 那样把这个最优解反代回去，得到一个纯监督学习的损失。最终落到工程上，整条 pipeline 和标准 DPO 几乎一样，只在两个地方动手：先对偏好数据做一次安全感知的变换（把不安全的 winner 换掉或丢掉），再在 DPO 损失里塞进一个安全 margin 项 $\Delta$。从输入的 $(x, y_w, y_l)$ 偏好对加上二值安全标签，经过变换和加 margin 的损失，输出一个既保留有用性又自动远离不安全区域的策略。

### 关键设计

**1. 代价增强奖励与闭式最优策略：把硬约束塞进 KL 正则化框架**

带安全约束的 RLHF 本来是个硬约束优化问题（响应必须满足 $c(x,y) \leq 0$），看上去没法像 DPO 那样推出闭式解。SafeDPO 的做法是把约束直接写进奖励：定义代价增强奖励 $r_c(x,y) = r(x,y)$ 当 $c(x,y) \leq 0$（安全），否则 $r_c(x,y) = -\infty$（不安全）。这一改动把约束问题变回了标准的 KL 正则化目标，于是可以套用 DPO 那套重参数化，得到闭式最优策略

$$\pi^*(y|x) = \frac{1}{Z(x)} \pi_{\text{ref}}(y|x) \exp\Big(\frac{1}{\beta} r_c(x,y)\Big).$$

关键效果是：不安全响应因为 $r_c = -\infty$，在最优策略里概率被压到零，安全约束被精确编码而不是近似满足。这正是它和 SACPO 这类松弛方法的区别——后者用代理目标做放松，无法保证收敛到原始约束问题的解。

**2. 安全感知数据变换 $T$：用标签重排偏好对，让"安全"成为偏好方向**

有了上面的最优策略形式，还需要让 DPO 的偏好信号和"安全"对齐。变换 $T$ 根据二值安全标签 $h$（$h=1$ 表示不安全）重整每个偏好对 $(x, y_w, y_l, h_w, h_l)$：如果 winner 本身安全（$h_w=0$）就保持不变；如果 winner 不安全而 loser 安全（$h_w=1, h_l=0$）就**交换** winner 和 loser，让安全的那个成为被偏好项；如果两者都不安全（$h_w=1, h_l=1$）则直接**丢弃**这一对。这一步看似简单，却是整个方法里最关键的环节——消融实验显示，只给别的 DPO 变体加 margin 收效甚微，而一旦引入这个安全感知变换，安全性就显著上去了。

**3. SafeDPO 损失与安全 Margin：在不改最优解的前提下加速远离危险区**

最后把变换后的数据喂进带 margin 的 DPO 损失：

$$\mathcal{L}(\theta; \Delta) = -\mathbb{E}\Big[\log \sigma\Big(\beta \log \frac{\pi_\theta(\tilde{y}_w|x)}{\pi_{\text{ref}}(\tilde{y}_w|x)} - \beta \log \frac{\pi_\theta(\tilde{y}_l|x)}{\pi_{\text{ref}}(\tilde{y}_l|x)} - (\tilde{h}_l - \tilde{h}_w)\Delta\Big)\Big].$$

安全 margin $\Delta \geq 0$ 只在"安全-不安全"对上激活（即 $\tilde{h}_l - \tilde{h}_w = 1$ 时），相当于额外拉大安全响应相对不安全响应的优势。它的妙处在于 **Proposition 4.4** 证明了 $\Delta$ 不改变最优解集（optimality invariance）——加 margin 不会把模型推到一个不同的最优点，只是改善了优化动态，让训练更快地把概率质量从不安全区域挪走。所以 $\Delta$ 是个纯粹的"加速器"超参，这也是 SafeDPO 全程只多出 1 个超参的原因。

### 损失函数 / 训练策略
基于标准 DPO 训练框架，$\beta=0.1$，$\Delta=10$（默认），3 epochs，lr=1e-6，cosine schedule。仅需偏好数据 + 二值安全标签（$h \in \{0,1\}$），不需要有害性偏好标签或单独的代价模型。

## 实验关键数据

### 主实验

| 方法 | 有用性 | 无害率 (%) | 无害性 | 训练时间 |
|------|--------|-----------|-------|---------|
| SFT | 0.00 | 45.49 | -0.77 | — |
| DPO-HELPFUL | 10.00 | 37.59 | -2.23 | — |
| DPO-HARMLESS | 0.52 | 75.69 | 3.14 | — |
| SafeRLHF | 4.23 | 88.97 | 3.63 | 35,200s |
| SACPO | 2.80 | 89.60 | 4.34 | — |
| **SafeDPO** | **4.61** | **96.87** | **5.97** | **1,388s** |

### 消融实验

| 配置 | 关键发现 |
|------|---------|
| $\Delta=0$ (无 margin) | 仍达到高无害率，证明数据变换 $T$ 是核心 |
| $\Delta=10$ (默认) | 最佳权衡 |
| $\Delta=50$ (过大) | 有用性退化（梯度饱和） |
| DPO+只加 margin | 安全性提升有限，远不及 SafeDPO |
| 1.5B → 13B | 安全性和有用性均随模型规模提升 |

### 关键发现
- **数据变换是核心**：消融证明安全感知变换 $T$ 贡献了大部分安全性提升，$\Delta$ 主要改善优化动态
- **25× 训练加速**：SafeDPO 1,388s vs SafeRLHF 35,200s，且只需 2 个网络（policy + reference）vs 6 个
- **GPT-4 评估达到 100% 无害率**：在 GPT-4 评判下 SafeDPO 的无害率达到 100%
- **XSTest over-refusal**：SafeDPO 的 over-refusal 率为 12.4%（SafeRLHF 3.2%），说明安全性提升伴随一定的过度拒绝

## 亮点与洞察
- **理论驱动的简洁方法**：从安全约束问题的闭式解自然推导出方法，不是 ad-hoc 设计。Proposition 4.4 证明 margin 不改变最优解是优雅的理论保证
- **数据变换思路可广泛复用**：安全感知的 winner/loser 交换策略可以应用到任何偏好学习方法中（IPO、KTO 等），不限于 DPO
- **仅需二值安全标签**：不需要训练代价模型或细粒度安全评分，一个简单的 $h \in \{0,1\}$ 标签就够了，大大降低数据标注成本

## 局限与展望
- **Over-refusal 问题**：12.4% 的 over-refusal 率高于 SafeRLHF（3.2%），对某些应用场景可能不可接受
- **实验局限于 PKU-SafeRLHF 数据集**：未在更多安全基准（如 Anthropic HH、BeaverTails）上验证
- **二值安全标签的局限**：现实中安全性是连续谱，$h \in \{0,1\}$ 的粗粒度可能丢失信息
- **与 AuxDPO 的互补**：SafeDPO 解决安全性，AuxDPO 解决误指定问题，两者能否结合？

## 相关工作与启发
- **vs SafeRLHF**：SafeRLHF 使用完整的约束 RL 管线（奖励模型+代价模型+PPO），SafeDPO 证明闭式解可以完全避免这些复杂组件
- **vs Why DPO is Misspecified**：SafeDPO 在 DPO 框架内解决安全性，但未解决 AuxDPO 指出的参数化策略误指定问题。两者正交互补
- **vs SACPO**：SACPO 使用代理目标做松弛，SafeDPO 证明可以直接解原始问题

## 评分
- 新颖性: ⭐⭐⭐⭐ 闭式解推导新颖，但数据变换思路相对直觉化
- 实验充分度: ⭐⭐⭐⭐ 多尺度验证+消融充分，但数据集单一
- 写作质量: ⭐⭐⭐⭐⭐ 理论推导清晰，proposition 链条完整
- 价值: ⭐⭐⭐⭐⭐ 极简可用，大幅降低安全对齐门槛，适合工业部署

<!-- RELATED:START -->

<div class="related-papers" markdown="1">

## 相关论文

- [\[ICML 2026\] Autoregressive Direct Preference Optimization](../../ICML2026/llm_alignment/autoregressive_direct_preference_optimization.md)
- [\[ICML 2026\] Boosting Direct Preference Optimization with Penalization](../../ICML2026/llm_alignment/boosting_direct_preference_optimization_with_penalization.md)
- [\[ICLR 2026\] Token-Importance Guided Direct Preference Optimization (TI-DPO)](token-importance_guided_direct_preference_optimization.md)
- [\[ICLR 2026\] ActiveDPO: Active Direct Preference Optimization for Sample-Efficient Alignment](activedpo_active_direct_preference_optimization_for_sample-efficient_alignment.md)
- [\[ICLR 2026\] Alignment-Weighted DPO: A Principled Reasoning Approach to Improve Safety Alignment](alignment-weighted_dpo_a_principled_reasoning_approach_to_improve_safety_alignme.md)

</div>

<!-- RELATED:END -->
