---
title: >-
  [论文解读] 机器遗忘的两个盲点：过度遗忘与原型重学习攻击
description: >-
  [ICML 2026][安全][机器遗忘] 本文揭示机器遗忘的两个关键盲点——过度遗忘（对边界附近样本的误伤）和原型重学习攻击（用少量样本复原遗忘知识），并提出 Spotter 框架通过边界掩膜蒸馏和类内散布损失同时缓解这两个问题。 领域现状：机器遗忘（MU）旨在快速删除指定数据对模型的影响，避免昂贵的完全重训…
tags:
  - "ICML 2026"
  - "安全"
  - "机器遗忘"
  - "过度遗忘"
  - "重学习攻击"
  - "隐私"
  - "分类器"
---

[![在线阅读](https://img.shields.io/badge/%E5%9C%A8%E7%BA%BF%E9%98%85%E8%AF%BB-papernotes.org-1f6feb?style=flat-square&logo=readthedocs&logoColor=white)](https://papernotes.org/ICML2026/llm_safety/unlearnings_blind_spots_over-unlearning_and_prototypical_relearning_attack/)  
📖 在 [papernotes.org](https://papernotes.org/ICML2026/llm_safety/unlearnings_blind_spots_over-unlearning_and_prototypical_relearning_attack/) 阅读本文：支持目录导航、公式/图表渲染与全站搜索。

# 机器遗忘的两个盲点：过度遗忘与原型重学习攻击

**会议**: ICML 2026  
**arXiv**: [2506.01318](https://arxiv.org/abs/2506.01318)  
**代码**: 待确认  
**领域**: 安全  
**关键词**: 机器遗忘, 过度遗忘, 重学习攻击, 隐私, 分类器  
**网页版**: [https://papernotes.org/ICML2026/llm_safety/unlearnings_blind_spots_over-unlearning_and_prototypical_relearning_attack/](https://papernotes.org/ICML2026/llm_safety/unlearnings_blind_spots_over-unlearning_and_prototypical_relearning_attack/)  

## 一句话总结
本文揭示机器遗忘的两个关键盲点——过度遗忘（对边界附近样本的误伤）和原型重学习攻击（用少量样本复原遗忘知识），并提出 Spotter 框架通过边界掩膜蒸馏和类内散布损失同时缓解这两个问题。

## 研究背景与动机

**领域现状**：机器遗忘（MU）旨在快速删除指定数据对模型的影响，避免昂贵的完全重训。已有方法包括参数重置、决策边界移动、数据分割和知识蒸馏等。

**现有痛点**：现有遗忘方法存在两个严重但长期被忽视的问题——**过度遗忘**（删除忘记类时，与其接近的保留样本也遭受性能下降）和**遗忘后的脆弱性**（对手仅用少量样本就能快速重学习被删除的知识）。

**核心矛盾**：如何同时实现彻底遗忘与保留完整性？现有方法通常只关注遗忘质量（忘记类精度→0）或保留精度，忽视边界区域的隐蔽损伤和后续的重学习攻击威胁。

**本文目标**：针对类级遗忘——定量化度量过度遗忘，暴露重学习风险，并设计防御方案。

**切入角度**：将焦点从全局保留精度转向**边界邻域**，因为决策边界移动时，邻近保留样本最容易被误伤。同时观察到被遗忘类的特征在嵌入空间中仍呈高聚集性，这为原型重学习提供了可乘之机。

**核心 idea**：用可逆扰动定义边界邻域、设计保留数据无关的过度遗忘度量 $OU@\varepsilon$；组合边界掩膜蒸馏和类内特征散布，构建抗同时抵抗两个攻击的遗忘框架。

## 方法详解

### 整体框架
Spotter 想解决的是类级遗忘里两个一直没被认真对待的副作用：删掉某个忘记类时连带误伤决策边界附近的保留样本（过度遗忘），以及遗忘后模型还能被少量样本轻易复原（重学习攻击）。它把这两个问题拆成"先量化、再防御"两条线——先沿决策边界生成扰动样本，用一个保留数据无关的指标把边界损伤量化出来并以掩膜蒸馏修正；同时在特征空间里把遗忘类强行打散，让攻击者拿不到可用的原型结构。

### 关键设计

**1. 过度遗忘度量 $OU@\varepsilon$：把看不见的边界损伤量化出来**

全局保留精度只看整体对不对，掩盖了一个隐蔽的痛点：当遗忘把决策边界往外推时，紧贴边界的那些保留样本最容易被顺手误判，但平均精度几乎察觉不到。本文先把"边界邻域"具体化——围绕每个遗忘样本 $\boldsymbol{x}$ 加可逆扰动 $\delta$ 得到扰动集 $\mathcal{A}_{\varepsilon}(\mathcal{D}_f) = \{\boldsymbol{x} + \delta \mid \boldsymbol{x} \in \mathcal{D}_f, \delta \in \Delta_{\varepsilon}\}$，这些点恰好落在边界附近。然后用掩膜 softmax $\tilde{\sigma}$ 把遗忘类概率先清零（避免"遗忘类被删"本身污染度量），再比较原模型 $\theta$ 与遗忘模型 $\theta_u$ 在这些点上的预测分布漂移：

$$OU@\varepsilon := \mathbb{E}_{\boldsymbol{x}_p \sim \mathcal{A}_\varepsilon}\left[D\big(\tilde{\sigma}(\boldsymbol{z}(\boldsymbol{x}_p;\theta)) \,\|\, \sigma(\boldsymbol{z}(\boldsymbol{x}_p;\theta_u))\big)\right]$$

KL 散度越大说明边界附近被改动越多。关键是整个度量只用遗忘样本生成扰动、不碰原始保留集，因此在拿不到原训练数据的现实场景里也能算，这正是它比"全局保留精度"更实用的地方。

**2. 原型重学习攻击 PRA：揭穿遗忘的特征空间漏洞**

很多遗忘方法只动了决策头，让忘记类精度归零就以为大功告成，却没注意到特征提取器 $\phi_{\theta_u}$ 在遗忘类上仍然把样本聚成一团。攻击者正是利用这一点：只要拿到 $k$ 个遗忘样本，取它们特征的均值当类原型 $\mathbf{p}^{(c)} = \frac{1}{k}\sum_{i=1}^k \phi_{\theta_u}(\boldsymbol{x}_i^{(c)})$，再把这个原型直接塞回分类器头当权重，被删的类别就复活了——实验里只需 1–10 张图就能恢复接近原始精度。这个攻击的意义在于把"遗忘其实不彻底"从猜测变成可复现的实证威胁，也直接定义了第三个设计要堵的口子：必须破坏特征空间里的这种聚集性。

**3. 组合优化目标：决策空间与特征空间同时施压**

针对上面两个痛点，Spotter 把基础遗忘、边界保护、抗重学习三件事写进一个目标：

$$\mathcal{L} = \lambda_1 \mathcal{L}_u + (1-\lambda_1) \mathcal{L}_o + \lambda_2 \mathcal{L}_{sim}$$

其中 $\mathcal{L}_u$ 是标准遗忘损失，负责把忘记类精度压到 0；$\mathcal{L}_o$ 是边界邻域上的掩膜蒸馏损失，约束遗忘模型在扰动集 $\mathcal{A}_\varepsilon$ 上的预测贴近清零遗忘类后的原模型分布，专门修复第 1 点暴露的边界损伤；$\mathcal{L}_{sim}$ 是类内特征余弦相似度之和，最小化它等于把遗忘类特征往四面八方推散，直接瓦解第 2 点 PRA 赖以工作的原型结构。前两项在决策空间保证"遗忘干净且不误伤边界"，第三项在特征空间主动防御重学习，两个空间各管一头，所以能同时抵抗两种攻击。$\lambda_2$ 控制散布强度，越大抗重学习越强（实测 $\lambda_2=1$ 几乎完全击败 PRA），代价是过度遗忘略有回升。

### 一个完整示例
以 CIFAR-10 上遗忘"飞机"类为例：先从飞机样本加可逆扰动得到一批边界点，算出基础遗忘后 $OU@\varepsilon=0.16$ 左右，说明边界附近的保留样本（比如外形相近的鸟）已被悄悄改动。开启 $\mathcal{L}_o$ 后，模型在这些边界点上被拉回原模型的判断，$OU@\varepsilon$ 降到 0.03 量级。与此同时，攻击者若拿 10 张飞机图取特征均值当原型，在没有 $\mathcal{L}_{sim}$ 时能把飞机精度复原到 60%+；开启 $\lambda_2=1$ 的 $\mathcal{L}_{sim}$ 后，飞机特征被打散、原型不再代表任何聚集中心，复原精度被压到 0.24%——遗忘真正变得不可逆。

## 实验关键数据

### 主实验

| 方法 | CIFAR-10 忘却精度↓ | CIFAR-10 保留精度↑ | 过度遗忘↓ | 原型攻击精度↓ | CIFAR-100 保留↑ |
|------|----------|----------|---------|---------|----------|
| 原始模型 | 100.00 | 100.00 | - | 100.00 | 99.99 |
| Retrain 基准 | 0.00 | 100.00 | 0.2384 | 58.70 | 99.78 |
| NegGrad | 0.18 | 87.73 | 0.3269 | 2.54 | 15.61 |
| Boundary Shrink | 3.82 | 93.79 | 0.1435 | 72.96 | 11.90 |
| UNSC | 0.00 | 99.98 | 0.1575 | 71.10 | 99.09 |
| **Spotter (λ₂=0.1)** | **0.00** | **100.00** | **0.0139** | **62.12** | **99.79** |
| **Spotter (λ₂=1)** | **0.00** | **99.98** | **0.0228** | **0.24** | **99.69** |

### 消融与组合实验

| 基础方法 | 原型攻击前 | Spotter 后 | 改善 |
|--------|---------|---------|------|
| SalUn | 11.70% | 4.44% | ↓62% |
| DELETE | 31.72% | 3.34% | ↓89% |
| UNSC | 73.62% | 18.54% | ↓75% |

### 关键发现
- Spotter 作为即插即用模块可叠加到任何遗忘基础方法。
- 联合 SalUn 时 $OU@\varepsilon$ 从 0.1664 ↓0.0345（降 79%）。
- 联合 DELETE 时过度遗忘从 0.1216 ↓0.0232。
- $\lambda_2=1$ 时完全击败重学习但过度遗忘略增。

## 亮点与洞察
- **定量化边界损伤**：首次提出保留数据无关的 $OU@\varepsilon$ 度量。
- **原型重学习攻击的实证威胁**：仅需 1-10 张图片就能恢复 90%+ 精度，对人脸识别等身份感知应用构成真实安全隐患。
- **双重防御的设计巧妙**：掩膜蒸馏与类内散布损失从不同维度（决策空间 vs 特征空间）同时施压。
- **插件化框架的通用性**：仅需在损失函数中加入两项，在 DELETE、UNSC、SalUn 等异质方法上验证有效。

## 局限与展望
- 边界定义的参数敏感性——$\varepsilon$ 选择对 $OU@\varepsilon$ 的计算有影响。
- 样本量假设——PRA 实验基于"攻击者掌握 k 个遗忘样本"。
- 扩展到其他遗忘场景——专注类级遗忘，对样本级、概念遗忘的适用性未明确。
- 改进：结合样本难度加权；探索自适应 $\lambda_1, \lambda_2$ 调度策略。

## 相关工作与启发
- **vs 过度遗忘研究（Hu et al., 2024a）**：前作定性报告存在；本文首次定量化（$OU@\varepsilon$）。
- **vs 重学习防御（Lynch et al., 2024）**：LLM 场景用 SAM 等鲁棒优化防御；本文针对视觉分类提出特征散布策略。
- **vs 知识蒸馏遗忘**：掩膜蒸馏复用蒸馏思路但加入遗忘约束和边界邻域正则。

## 评分
- 新颖性: ⭐⭐⭐⭐⭐  首次系统暴露两个长期忽视但实践中严重的盲点。
- 实验充分度: ⭐⭐⭐⭐⭐  跨 CIFAR-10/100、TinyImageNet、人脸识别多数据集 + 超 8 种基础方法对比。
- 写作质量: ⭐⭐⭐⭐  问题表述清晰，方法推导严谨。
- 价值: ⭐⭐⭐⭐⭐  Spotter 即插即用可增强现有遗忘方法，对 GDPR 合规和隐私保护有直接产业价值。

<!-- RELATED:START -->

<div class="related-papers" markdown="1">

## 相关论文

- [\[ICML 2026\] 遗忘并非删除：大语言模型机器遗忘中的可逆性调查](unlearning_isnt_deletion_investigating_reversibility_of_machine_unlearning_in_ll.md)
- [\[ICML 2026\] Demystifying the Optimal Fair Classifier in Multi-Class Classification](demystifying_the_optimal_fair_classifier_in_multi-class_classification.md)
- [\[ICML 2026\] TimeGuard: Channel-wise Pool Training for Backdoor Defense in Time Series Forecasting](timeguard_channel-wise_pool_training_for_backdoor_defense_in_time_series_forecas.md)
- [\[ICML 2026\] COPF: An Online Framework for Deployment-Stable Counterfactual Fairness in Evolving Graphs](copf_an_online_framework_for_deployment-stable_counterfactual_fairness_in_evolvi.md)
- [\[ICML 2026\] How Does Bayesian Sampling Help Membership Inference Attacks?](how_does_bayesian_sampling_help_membership_inference_attacks.md)

</div>

<!-- RELATED:END -->
