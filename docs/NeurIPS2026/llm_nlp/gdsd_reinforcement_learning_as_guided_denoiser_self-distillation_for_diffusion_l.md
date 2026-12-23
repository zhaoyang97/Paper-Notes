---
title: >-
  [论文解读] GDSD: Reinforcement Learning as Guided Denoiser Self-Distillation for Diffusion Language Models
description: >-
  [NeurIPS 2026][LLM 其他][扩散大语言模型] 针对扩散大语言模型策略似然不可解及现有 ELBO 替代引入训练推理不匹配（TIM）偏差的难题，本文提出引导去噪器自蒸馏（GDSD），通过逆向 KL 正则化导出能量优势引导的自教师去噪器，并结合无归一化常数与 Logit 中心化技术实现高效无似然自蒸馏优化。
tags:
  - "NeurIPS 2026"
  - "LLM 其他"
  - "扩散大语言模型"
  - "强化学习"
  - "自蒸馏"
  - "无似然优化"
  - "训练推理不匹配"
---

[![在线阅读](https://img.shields.io/badge/%E5%9C%A8%E7%BA%BF%E9%98%85%E8%AF%BB-papernotes.org-1f6feb?style=flat-square&logo=readthedocs&logoColor=white)](https://papernotes.org/NeurIPS2026/llm_nlp/gdsd_reinforcement_learning_as_guided_denoiser_self-distillation_for_diffusion_l/)  
📖 在 [papernotes.org](https://papernotes.org/NeurIPS2026/llm_nlp/gdsd_reinforcement_learning_as_guided_denoiser_self-distillation_for_diffusion_l/) 阅读本文：支持目录导航、公式/图表渲染与全站搜索。

# GDSD: Reinforcement Learning as Guided Denoiser Self-Distillation for Diffusion Language Models

**会议**: NeurIPS 2026  
**arXiv**: [2605.29398](https://arxiv.org/abs/2605.29398)  
**OpenReview**: [https://openreview.net/forum?id=WxO85pTOHz](https://openreview.net/forum?id=WxO85pTOHz)  
**代码**: [https://github.com/GaryBall/GDSD](https://github.com/GaryBall/GDSD)  
**领域**: LLM 其他  
**关键词**: 扩散大语言模型、强化学习、自蒸馏、无似然优化、训练推理不匹配  
**网页版**: [https://papernotes.org/NeurIPS2026/llm_nlp/gdsd_reinforcement_learning_as_guided_denoiser_self-distillation_for_diffusion_l/](https://papernotes.org/NeurIPS2026/llm_nlp/gdsd_reinforcement_learning_as_guided_denoiser_self-distillation_for_diffusion_l/)  

## 一句话总结
针对扩散大语言模型策略似然不可解及现有 ELBO 替代引入训练推理不匹配（TIM）偏差的难题，本文提出引导去噪器自蒸馏（GDSD），通过逆向 KL 正则化导出能量优势引导的自教师去噪器，并结合无归一化常数与 Logit 中心化技术实现高效无似然自蒸馏优化。

## 研究背景与动机
扩散大语言模型（dLLMs，如 LLaDA 与 Dream）凭借多词元并行解码与非自回归的全局上下文建模能力，成为突破传统自回归模型（ARMs）按部就班自左向右生成瓶颈的新范式。在大规模参数扩展和块级扩散机制的驱动下，dLLMs 展现出相比 ARMs 超过三倍乃至十倍的推理速度潜力。然而，在复杂逻辑推理、代码合成与长程规划任务中，dLLMs 的生成质量仍显著落后于前沿自回归基座。借助强化学习（RL）对扩散策略进行针对性对齐与能力提升，成为释放其潜力不可或缺的核心途径。

然而，dLLMs 在引入强化学习时面临根本性数学屏障：离散去噪轨迹的边界似然在多步重掩码与迭代精炼过程中高度不可解。当前主流的高效 RL 方案（如 diffu-GRPO、wd1、SPG、ESPO 等）普遍采用随机掩码序列上的证据下界（ELBO）作为序列似然的替代标量，并直接代入策略梯度（PG）或 PPO 的重要性采样比率中。这种妥协带来了严重的训练与推理不匹配（Training-Inference Mismatch, TIM）偏差：一方面，ELBO 与真实边缘似然之间存在不可忽略且高方差的理论间隙，严重扭曲重要性权重；另一方面，推理采样依赖多步迭代重掩码（如置信度阈值过滤），其诱导的采样分布与训练阶段统一前向加噪过程并不一致。这两类偏差的叠加在实践中往往导致优化不稳定乃至灾难性训练崩溃。

为彻底消除 TIM 偏差，本文跳出传统依赖似然比修正的重要性采样框架，转向离散去噪器本身的确定性自蒸馏路径。**本文的核心 idea 是：将逆向 KL 正则化的在线强化学习最优解等价转化为能量优势引导的自教师去噪器分布，并通过词元级 Logit 中心化消除不可解的配分函数，把 dLLM 的强化学习直接简化为完全无似然、免重要性采样的离散去噪器自蒸馏过程。**

## 方法详解

### 整体框架
GDSD 围绕“最优策略导出的自教师构建”与“无归一化常数的 Logit 匹配”两条主线展开。在每轮训练迭代中，当前旧策略模型首先通过多步迭代重掩码采样生成一组候选输出序列，并由下游任务验证器评估其标量奖励与相对优势；随后，算法在加噪时间维度上抽取离散时间步，构建前向加噪序列并获取学生模型、旧模型及参考模型的去噪预测；最后，利用优势信号将旧模型与参考模型在 Logit 空间进行能量平移得到自教师分布，并经由中心化去除全局配分常数，直接指导学生去噪器进行均方误差对齐。

```mermaid
%%{init: {'flowchart': {'rankSpacing': 24, 'nodeSpacing': 28, 'padding': 6, 'wrappingWidth': 400}}}%%
flowchart TD
    A["提示词输入与重掩码采样<br/>迭代生成补全序列集合"] --> B["优势引导自教师推导<br/>逆向KL封闭解诱导能量引导分布"]
    B --> C["词元级Logit中心化<br/>Softmax平移不变性消除配分常数"]
    C --> D["均方Logit自蒸馏损失<br/>无似然更新解耦参考正则项"]
    D --> E["策略参数单次推理更新<br/>周期性刷新旧策略模型"]
```

### 关键设计

**1. 优势引导自教师推导：将逆向 KL 强化学习转化为能量引导去噪分布**
传统 PPO 依赖的显式似然比截断在扩散模型中无法计算，本文从逆向 KL 正则化的优化目标出发：
$$\max_{\pi} \mathbb{E}_{x_0 \sim \pi} \left[ \psi A(x_0) - D_{\text{KL}}(\pi \parallel \pi_{\text{old}}) - \beta D_{\text{KL}}(\pi \parallel \pi_{\text{ref}}) \right]$$
其中 $\psi$ 为引导强度，$\beta$ 为参考策略约束。利用拉格朗日乘子法，该目标在序列空间存在唯一封闭最优策略 $\pi^*(x_0) \propto \pi_{\text{old}}(x_0)^{1-\beta} \pi_{\text{ref}}(x_0)^\beta \exp(\psi A(x_0))$。在保持前向加噪过程一致的条件下，该最优序列分布在任意扩散步 $t$ 和加噪状态 $x_t$ 下诱导出一个能量引导的教师去噪器：
$$p^*(x_0|x_t) = p_{\text{old}}^{\text{ref}}(x_0|x_t) \cdot \exp\big(\psi A(x_0) - A_t(x_t)\big)$$
其中基模型为旧策略与参考策略的几何混合 $p_{\text{old}}^{\text{ref}}(x_0|x_t) \propto p_{\text{old}}(x_0|x_t)^{1-\beta} p_{\text{ref}}(x_0|x_t)^\beta$，负能量项对应优势函数 $- \mathcal{E}(x_0) = \psi A(x_0)$，而 $A_t(x_t)$ 为状态依赖的对数归一化因子。由此，离散 dLLM 的强化学习被严密等价为当前模型 $p_\theta$ 对自教师去噪器 $p^*$ 的自蒸馏过程，优势的正负自然拉伸或抑制不同样本的去噪概率，完全规避了传统重要性采样中的似然比构造。

**2. 词元级 Logit 中心化（TLC）：利用 Softmax 平移不变性消除配分常数**
直接利用教师去噪器 $p^*(x_0|x_t)$ 进行监督的最大技术阻碍是配分函数 $\log Z_t(x_t) = \log \sum_{x_0 \in \mathcal{X}} p_{\text{old}}(x_0|x_t)^{1-\beta} p_{\text{ref}}(x_0|x_t)^\beta \exp(\psi A(x_0))$，其对指数级候选序列空间求和，直接蒙特卡洛估计将带来不可接受的推理开销。针对 Softmax 算子对任意常数偏移具备严格平移不变性（即 $\operatorname{Softmax}(\mathbf{y}) = \operatorname{Softmax}(\mathbf{y} + c)$）的数学本质，本文提出在词元级别执行 Logit 中心化：
$$\log \bar{p}(x_0|x_t) \overset{\text{def}}{=} \sum_{n=1}^N \log p(x_0^{(n)}|x_t) - \sum_{n=1}^N \frac{1}{|\mathcal{V}|} \sum_{v \in \mathcal{V}} \log p(v|x_t)$$
论文从理论上严格证明，由于离散掩码序列去噪概率沿词元位置独立分解，词元级的均值相消在全序列空间严格等价于减去序列维度的全局均值。由于配分常数 $\log Z_t(x_t)$ 与具体输出 $x_0$ 无关，它在中心化操作中被作为均匀常数彻底消除，从而导出严格无配分项的教师 Logit：
$$\log \bar{p}^*(x_0|x_t) = (1-\beta) \log \bar{p}_{\text{old}}(x_0|x_t) + \beta \log \bar{p}_{\text{ref}}(x_0|x_t) + \psi A(x_0) - b$$
其中优势基线 $b = \frac{1}{|\mathcal{X}|}\sum_{x_0} A(x_0)$ 仅为一个与时间步和输入完全无关的全局标量常数，在实践中直接省略亦不改变 Softmax 后的分布。Logit 中心化既根除了昂贵的配分函数估计，又因中心化后零均值优势而约束了模型 Logit 在持续更新中的数值漂移。

**3. 均方 Logit 自蒸馏损失与训练流水线解耦**
在规避归一化常数后，GDSD 采用学生模型与自教师模型之间的均方距离作为最终蒸馏准则。为了在工程实现中更灵活地解耦强化更新步长与基座防遗忘约束，实际训练中将参考模型的 Logit 差异转化为外置正则化项，并采用 $k_2$ 近似构建实用梯度目标：
$$\nabla_\theta \bar{\mathcal{L}}_{\text{GDSD}} \propto \nabla_\theta \mathbb{E}_{t, x_0, x_t} \left[ \left( \log \frac{\bar{p}_\theta(x_0|x_t)}{\bar{p}_{\text{old}}(x_0|x_t)} - \psi A(x_0) \right)^2 + \frac{\beta}{1-\beta} \left( \log \bar{p}_\theta(x_0|x_t) - \log \bar{p}_{\text{ref}}(x_0|x_t) \right)^2 \right]$$
该损失函数赋予模型对全批次正负样本对称利用的能力：高优势样本直接驱动 Logit 向上拉升，而负优势样本则平稳压低对应去噪 Logit，无需像以往加权 ELBO 类方法那样引入额外的人工负样本截断或惩罚损失。在单步反向传播中，多个采样时间步 $t$ 的加噪特征拼接为统一批次进行单次前向推理，结合互补对称掩码的方差缩减与 $1/t$ 时间加权机制，实现了极低计算开销下的平稳训练。

### 损失函数 / 训练策略
GDSD 运行于在线 RL 框架，环境交互与策略优化交替进行。每轮由旧策略 $\pi_{\text{old}}$ 针对每个提示词并行生成 $G$ 条轨迹，计算均值中心化优势；随后通过前向加噪抽取 $K$ 个时间步（实验中一般设 $K \in \{2, 4\}$），计算各模型中心化去噪 Logit 并执行均方自蒸馏更新。优化器采用 AdamW 并配合短周期线性预热与常数衰减，旧策略参数每隔 $\mu = 8$ 步由当前参数刷新。

## 实验关键数据

### 主实验
实验基于两大代表性开源离散扩散基座：纯离散扩散模型 Dream-7B 与块级离散扩散模型 LLaDA-8B-Instruct，涵盖逻辑规划（Sudoku、Countdown）、数学推理（GSM8K、MATH500）以及代码生成（HumanEval、MBPP）六项具有挑战性的评测基准。

在纯扩散模型 Dream-7B 上，各方法在零样本逻辑规划任务上的测试准确率对比如下：

| 模型与方法 | Sudoku (128) | Sudoku (256) | Sudoku (512) | Sudoku 平均 | Countdown (128) | Countdown (256) | Countdown (512) | Countdown 平均 |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| Dream-7B 基座 | 9.3% | 2.1% | 14.0% | 8.5% | 8.5% | 7.8% | 17.4% | 11.2% |
| + diffu-GRPO (d1) | 64.4% | 69.7% | 51.1% | 61.7% | 27.3% | 27.7% | 37.5% | 30.8% |
| + wd1 | 29.5% | 39.2% | 30.3% | 33.0% | 28.9% | 37.9% | 42.2% | 36.3% |
| + ESPO | 71.7% | 72.3% | 71.3% | 71.8% | 68.8% | 66.8% | 64.8% | 66.8% |
| + GDSD (直接匹配) | 82.3% | 82.2% | 79.3% | 81.3% | 70.3% | 68.4% | 63.7% | 67.5% |
| **+ GDSD w/ TLC (本文完整方案)** | **91.1%** | **91.3%** | **91.7%** | **91.4%** | **83.2%** | **82.4%** | **84.8%** | **83.5%** |

在以块级掩码扩散为代表的 LLaDA-8B 模型上，跨逻辑规划、数学推理与代码任务的综合性能对比如下：

| 评估基准与方法 | LLaDA-8B 基座 | diffu-GRPO (d1) | wd1 | SPG | ESPO | GDSD (直接匹配) | GDSD w/ TLC |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **Sudoku 平均准确率** | 15.7% | 22.2% | 53.9% | 82.4% | 86.0% | 89.4% | **91.0%** |
| **Countdown 平均准确率** | 18.7% | 33.9% | 48.3% | 69.9% | 81.0% | **83.1%** | 80.4% |
| **GSM8K 平均准确率** | 75.9% | 78.0% | 80.1% | 84.2% | 82.4% | **85.4%** | 84.0% |
| **MATH500 平均准确率** | 37.0% | 37.7% | 36.9% | 38.4% | 39.5% | **40.6%** | 40.1% |
| **HumanEval-Plus 平均准确率** | 31.7% | 29.7% | 30.9% | 35.0% | 34.6% | 38.6% | **39.2%** |
| **MBPP(3-shot) 平均准确率** | 38.8% | 36.5% | 36.5% | 40.5% | 42.7% | 42.0% | **43.3%** |

### 消融实验
论文围绕词元级 Logit 中心化（TLC）与能量引导系数 $\psi$ 展开了深入消融，揭示了无归一化理论与实际泛化之间的权衡：

| 实验配置 / 变体 | 训练收敛平稳性 | GSM8K 测试平均准确率 | Sudoku 测试平均准确率 | 机制与行为说明 |
| :--- | :---: | :---: | :---: | :---: |
| GDSD (直接匹配，无 TLC) | 奖励偶有波动，整体平稳 | **85.4%** | 89.4% | 忽略配分常数对测试泛化极具鲁棒性，绝对性能拔尖 |
| GDSD w/ TLC (完整中心化) | 极度平稳，无振荡收敛 | 84.0% | **91.0%** | 严格消除配分项与偏移，极大提升训练拟合与探索跳出局部极小值能力 |
| 引导强度 $\psi = 5.0$ | 平稳，奖励增长偏缓 | 82.8% | 86.5% | 能量偏置不足，自教师对优质样本去噪分布强化缓慢 |
| 引导强度 $\psi = 10.0$ (默认) | 快速进入高奖励区间 | 85.4% | 89.4% | 最优信噪比，自教师分布显著偏向高优势样本 |
| 引导强度 $\psi = 20.0$ | 训练后期轻度过拟合 | 83.9% | 88.1% | 激进的能量放大可能引入对训练格式等浅层奖励的过拟合 |

### 关键发现
- **去噪自蒸馏全面优于 ELBO 替代类方案**：相较于严重依赖重要性加权的 d1 和 wd1，以及采用 PPO 截断的 ESPO，GDSD 在 Dream-7B 上取得高达 +19.6% 的绝对提升，在 LLaDA-8B 上平均提升 1%~5%，证明消除 TIM 偏差是提升扩散策略强化学习稳定性的核心关键。
- **Logit 中心化具备帮助模型逃逸局部极值点的特性**：在 Sudoku 任务的奖励曲线上，未启用 TLC 的模型在训练前 4k 步收敛于准确率约 50% 的次优盆地；而引入 TLC 后，优化动力学展现出陡峭跳跃，越过局部鞍点并最终攀升至 90% 以上准确率。
- **理论统一性视角**：论文通过前向与逆向 KL 散度分析证明，现有带权 ELBO（如 wd1、DMPO）本质是前向 KL 蒸馏（产生指数加权导致负样本失效），而策略梯度方法（如 SPG、ESPO）是逆向 KL 蒸馏（但因 ELBO 逼近导致严重 TIM 偏差）。GDSD 选用的均方 $L_2$ 匹配在避开两类病态特性的同时保留了全样本正负信号的高效利用。

## 亮点与洞察
- **无似然强化学习新视角**：跳出传统语言模型强化学习中“必须估算序列生成概率”的惯性思维，证明离散扩散模型完全可以通过调整去噪网络在隐空间 Logit 的相对几何距离，实现与逆向 KL 正则化强化学习等价的策略更新。
- **巧妙利用 Softmax 平移不变性消除配分常数**：高维离散序列的配分常数通常需要繁复的 MCMC 采样估算，而 GDSD 证明通过行内词元级零均值化，能在全序列概率空间无损抵消指数级配分项与基线偏移，将复杂的能量引导模型简化为一步确定性运算。
- **开箱即用的工程通用性**：不改变扩散模型底层的前向加噪与迭代重掩码框架，单次前向完成多时步去噪推断，以极简的几行 Logit MSE 代码无缝替换原有的 PPO 损失。

## 局限与展望
- **测试泛化与训练拟合的潜在鸿沟**：消融表明，理论上更严密的 TLC 在部分复杂推理任务（如 GSM8K、Countdown）上的测试泛化略逊于简单的直接无常数匹配，暗示纯相对 Logit 强化可能加剧策略对训练集浅层模式的过拟合。
- **离散时间步采样的蒙特卡洛方差**：虽然采用互补掩码配对技术，但由于单步反向仅随机抽样 2 到 4 个时间步 $t$，全轨迹连续扩散过程的时间积分仍存在一定离散估计方差。
- **离散步长与测试截断依赖**：实验中扩散去噪步长固定为生成长度的半数或全长，尚未探索在动态提前终止或自适应重掩码调度下的泛化表现。

<!-- RELATED:START -->

<div class="related-papers" markdown="1">

## 相关论文

- [\[NeurIPS 2026\] DACA-GRPO: Denoising-Aware Credit Assignment for Reinforcement Learning in Diffusion Language Models](https://papernotes.org/NeurIPS2026/llm_nlp/daca-grpo_denoising-aware_credit_assignment_for_reinforcement_learning_in_diffus/)
- [\[NeurIPS 2026\] Dependency-Guided Parallel Decoding in Discrete Diffusion Language Models](dependency_guided_parallel_decoding_in_discrete_diffusion_language_models.md)
- [\[NeurIPS 2026\] Diffusion-State Policy Optimization for Masked Diffusion Language Models](diffusion_state_policy_optimization_for_masked_diffusion_language_models.md)
- [\[NeurIPS 2026\] Self-Rewarding Sequential Monte Carlo for Masked Diffusion Language Models](self-rewarding_sequential_monte_carlo_for_masked_diffusion_language_models.md)
- [\[ICML 2026\] T$^2$PO: Uncertainty-Guided Exploration Control for Stable Multi-Turn Agentic Reinforcement Learning](../../ICML2026/llm_nlp/t2po_uncertainty-guided_exploration_control_for_stable_multi-turn_agentic_reinfo.md)

</div>

<!-- RELATED:END -->
