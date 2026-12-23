---
title: >-
  [论文解读] Uniform Diffusion Models revisited: Leave-One-Out Denoiser and Absorbing State Reformulation
description: >-
  [NeurIPS 2026][图像生成][离散扩散模型] 揭示了均匀扩散模型（UDM）中 Plug-in Bridge 参数化与标准去噪交叉熵目标之间的理论不匹配，证明其 ELBO 最小化目标本质上是留一后验分布（Leave-One-Out Posterior），并通过显式转换公式与吸收态重构（AUDM/ReAUDM）彻底消除 UDM 与掩码扩散模型（MDM）在性能与采样上的长期差距。
tags:
  - "NeurIPS 2026"
  - "图像生成"
  - "离散扩散模型"
  - "均匀扩散模型"
  - "留一去噪器"
  - "吸收态重构"
  - "预测器-校正器采样"
---

[![在线阅读](https://img.shields.io/badge/%E5%9C%A8%E7%BA%BF%E9%98%85%E8%AF%BB-papernotes.org-1f6feb?style=flat-square&logo=readthedocs&logoColor=white)](https://papernotes.org/NeurIPS2026/image_generation/uniform_diffusion_models_revisited_leave-one-out_denoiser_and_absorbing_state_re/)  
📖 在 [papernotes.org](https://papernotes.org/NeurIPS2026/image_generation/uniform_diffusion_models_revisited_leave-one-out_denoiser_and_absorbing_state_re/) 阅读本文：支持目录导航、公式/图表渲染与全站搜索。

# Uniform Diffusion Models revisited: Leave-One-Out Denoiser and Absorbing State Reformulation

**会议**: NeurIPS 2026  
**arXiv**: [2605.22765](https://arxiv.org/abs/2605.22765)  
**OpenReview**: [https://openreview.net/forum?id=JJGRXH8cyk](https://openreview.net/forum?id=JJGRXH8cyk)  
**代码**: [https://github.com/samsongourevitch/rev_udm](https://github.com/samsongourevitch/rev_udm)  
**领域**: 图像生成  
**关键词**: 离散扩散模型, 均匀扩散模型, 留一去噪器, 吸收态重构, 预测器-校正器采样  
**网页版**: [https://papernotes.org/NeurIPS2026/image_generation/uniform_diffusion_models_revisited_leave-one-out_denoiser_and_absorbing_state_re/](https://papernotes.org/NeurIPS2026/image_generation/uniform_diffusion_models_revisited_leave-one-out_denoiser_and_absorbing_state_re/)  

## 一句话总结
揭示了均匀扩散模型（UDM）中 Plug-in Bridge 参数化与标准去噪交叉熵目标之间的理论不匹配，证明其 ELBO 最小化目标本质上是留一后验分布（Leave-One-Out Posterior），并通过显式转换公式与吸收态重构（AUDM/ReAUDM）彻底消除 UDM 与掩码扩散模型（MDM）在性能与采样上的长期差距。

## 研究背景与动机
离散扩散模型近年来成为自回归模型在语言生成及结构化离散数据领域强有力的竞争者，具备全序列并行更新、灵活可控补全以及推理计算量与生成质量自由权衡等关键优势。在技术演进中，早期方法广泛探索了均匀扩散模型（UDM，各位置以一定概率均匀替换为词表中任一 token），但随后研究界迅速转向掩码扩散模型（MDM，通过专门的 mask 标记进行单向吸收破坏），核心原因在于 MDM 在大词表场景下表现出显著更优的困惑度与生成稳定性。这一实证迁移导致离散扩散中针对反向动力学参数化的理论机制研究长期处于停滞与模糊状态。

在连续时间或离散步长的反向扩散建模中，神经网络预测通常有三类经典参数化路径：作为速率矩阵的 score 函数、作为完整去噪后验分布的边缘化加权（Marginalization），或者将网络预测的干净 token 概率向量直接作为干净样本代理代入 Bridge 条件转移核中（Bridge Plug-in）。在 MDM 中，由于前向转移概率在未掩码位置具有平凡退化性，且 Bridge 对输入干净样本呈现仿射线性，使得 Marginalization 与 Bridge Plug-in 在数学上严格等价。然而在 UDM 中，由于归一化项依赖于观测值与干净 token 的重合度，Bridge 关于候选输入具有强烈的非线性，现有文献普遍沿用 Bridge Plug-in 并默认其在最小化负证据下界（NELBO）时收敛到标准去噪后验 $p(x_0|x_t)$，这在理论推导上存在严重断层。

本文深入审视该核心矛盾，系统证明了 UDM 在标准 NELBO 优化下，Bridge Plug-in 的唯一最优解并非全序列去噪后验，而是在预测当前位置 token 时显式排除其自身局部带噪观测的“留一后验分布”（Leave-One-Out Posterior）。**核心 idea：通过推导去噪后验、留一后验与 score 之间的精确闭式双向转换，解耦模型参数化形式与训练目标，并进一步将均匀扩散重构为基于随机吸收序列的吸收态扩散模型（AUDM/ReAUDM），在严格保持 UDM 联合分布的同时继承 MDM 的 carry-over 结构与重掩码机制。**

## 方法详解

### 整体框架
本文针对离散扩散的反向转移核构建了一套兼具理论严谨性与采样实用性的统一框架。首先在参数化层面，揭示 Bridge Plug-in 损失在 UDM 下对应的是条件留一目标，推导出去噪器与留一后验之间的解析双向映射；该转换使模型既可以通过易于训练的标准交叉熵损失直接学习留一预测器，也可以在推理阶段直接将网络输出转化为坐标条件边缘分布，无需额外训练网络即可构造严密的 Gibbs 校正器与精确的温度/Top-$p$ 截断。其次在过程重构层面，通过引入空间独立的随机吸收序列，将非单调的 UDM 前向过程提升为带有隐式吸收态的单调吸收过程，既大幅简化了反向去噪核，又允许在反向轨迹上通过自适应重采样精确恢复 UDM 的全链联合概率分布。

```mermaid
%%{init: {'flowchart': {'rankSpacing': 24, 'nodeSpacing': 28, 'padding': 6, 'wrappingWidth': 400}}}%%
flowchart TD
    A["离散扩散带噪观测 X_t"] --> B["留一后验与去噪器精确闭式转换<br/>解耦参数化与交叉熵/ELBO目标"]
    B --> C["免训练知情预测器-校正器采样<br/>单坐标条件边缘驱动Gibbs校正"]
    B --> D["吸收态均匀扩散重构 AUDM<br/>条件吸收与Carry-over结构"]
    D --> E["反向轨迹重采样机制 ReAUDM<br/>重构完整UDM反向链联合分布"]
    C --> F["高质量离散序列生成输出"]
    E --> F
```

### 关键设计

**1. 留一后验与去噪器精确闭式转换：解耦参数化形式与优化目标**

针对以往研究中默认 Bridge Plug-in 拟合全条件去噪后验 $p_{0|t}^\ell(x_0^\ell|x_t)$ 的认知误区，论文证明在贝叶斯相容的单纯形扩展假设下，期望 NELBO 的唯一最小化子满足 $\hat{x}_{0|t}^{\theta\star}(x_t)^\ell = \mathbb{E}[X_0^\ell | X_t^{-\ell} = x_t^{-\ell}] =: \hat{x}_{0|t}^{\mathrm{loo}}(x_t)^\ell$。这意味着模型在该参数化下天然学习的是留一后验（LOO Denoiser）。为了摆脱架构必须使用 Hollow Transformer（防止自身注意力泄漏但牺牲表征能力）的困境，论文推导出 UDM 下全去噪后验与留一后验的精确双向转换关系。全去噪后验由留一后验通过重新引入局部观测似然 $q_{t|0}^\ell(x_t^\ell|x_0^\ell)$ 获得：
$$p_{0|t}^\ell(x_0^\ell|x_t) = \frac{q_{t|0}^\ell(x_t^\ell|x_0^\ell) p_{0|t}^{\mathrm{loo},\ell}(x_0^\ell|x_t^{-\ell})}{\sum_{\tilde{x}_0^\ell} q_{t|0}^\ell(x_t^\ell|\tilde{x}_0^\ell) p_{0|t}^{\mathrm{loo},\ell}(\tilde{x}_0^\ell|x_t^{-\ell})}$$
利用该对射性质，模型输出 logits $f_\theta(x_t, t)^\ell$ 可以直接参数化留一后验 $\hat{x}_{0}^{\theta}(x_t, t)^\ell = \mathrm{softmax}(f_\theta(x_t, t)^\ell)$，并通过公式直接映射到去噪分布 $d_\theta(x_t, t)^\ell = \mathrm{softmax}\big(f_\theta(x_t, t)^\ell + \log\big(1 + \frac{K\alpha_t}{1-\alpha_t}\big) x_t^\ell\big)$，从而直接使用标准交叉熵损失 $-\mathbb{E}\big[\sum_{\ell=1}^L \log \langle X_0^\ell, d_\theta(X_t, t)^\ell \rangle\big]$ 完成训练，彻底消除了连续时间 NELBO 复杂的数值求积，并在收敛速度与生成质量上全面超越传统去噪器。

**2. 免训练知情预测器-校正器采样：基于留一表征的 Gibbs 校正**

传统的离散扩散校正器（Corrector）往往采用与数据分布无关的生成元组合，或需要耗费双倍算力单独训练一个辅助神经网络来估计反向转移的不确定性。论文发现，根据离散扩散的数学结构，边缘概率的单坐标条件分布恰好由留一后验给出：
$$p_t^\ell(x_t^\ell | x_t^{-\ell}) = q_{t|0}^\ell(x_t^\ell | \hat{x}_{0|t}^{\mathrm{loo}}(x_t)^\ell) = \mathrm{Cat}\big(\alpha_t \hat{x}_{0|t}^{\mathrm{loo}}(x_t)^\ell + (1 - \alpha_t)\pi^\ell\big)$$
这一恒等式表明，只要拥有了留一后验（无论是直接参数化得到的，还是由训练好的去噪器通过闭式反解公式转化而得），就能以极低代价构造出保持边缘分布 $p_t$ 严格不变的知情 Gibbs 校正核。在具体的采样算法中，论文引入基于预测边际信心的并行更新策略：在每个反向预测步之后，识别出预测置信度最低的 $k$ 个 token 位置，利用单坐标条件边缘分布进行重新采样。由于无需额外训练辅助网络，且只对少量低置信度 token 进行并行校正，该机制在几乎不增加端到端采样延迟的前提下，大幅压低了生成困惑度并显著延展了 Pareto 生成前沿。

**3. 吸收态均匀扩散重构 AUDM：条件吸收与 Carry-over 结构**

掩码扩散模型（MDM）相较于均匀扩散模型（UDM）的实证优势，长期以来被归因于“掩码吸收过程”优于“均匀噪声过程”。本文提出吸收态均匀扩散（AUDM），彻底打破了这一二元对立。AUDM 引入一个与序列等长的隐式独立随机吸收序列 $U \sim \mathrm{Uniform}(\{1, \dots, K\})^L$。在给定 $U=u$ 的条件下，每个坐标的扩散前向过程被定义为吸收目标为 $u^\ell$ 的单调吸收态马尔可夫链。通过对辅助变量 $U$ 取边际期望，其单时刻边际分布 $\sum_u p_t(x_t|u)\upsilon(u)$ 严格恒等于标准 UDM 的边际分布 $p_t(x_t)$。
这一视角赋予了 UDM 与 MDM 完全相同的 carry-over unmasking 结构：若 $x_t^\ell \neq u^\ell$，则真实干净 token 必然确定为 $x_0^\ell = x_t^\ell$，去噪后验退化为 Dirac 测度；仅当 $x_t^\ell = u^\ell$ 时，该位置才处于歧义状态并需要网络进行概率预测。以此为基础推导出的 AUDM 连续时间 NELBO 目标：
$$\mathcal{L}_{\infty}^{\mathrm{AUDM}}(x_0; \theta) = -\int_0^1 \frac{\alpha_t'}{1-\alpha_t} \mathbb{E}\left[ \sum_{\ell=1}^L \mathbf{1}_{X_t^\ell = U^\ell} \left( 1 - \langle U^\ell, \hat{x}_0^\theta(X_t, t; U)^\ell \rangle - \mathbf{1}_{x_0^\ell \neq U^\ell}(1 + \log \langle x_0^\ell, \hat{x}_0^\theta(X_t, t; U)^\ell \rangle) \right) \right] dt$$
不仅形式上与 MDM 的零重掩码 ELBO 高度同构，而且消除了非线性 Bridge 带来的优化阻碍，使 UDM 架构在参数仅增加 4.1%（用于编码吸收向量 $U$）的情况下，在语言建模困惑度上全面比肩甚至超越 MDM。

**4. 反向轨迹重采样机制 ReAUDM：重构完整 UDM 反向链联合分布**

虽然 AUDM 在固定单步边缘上复现了 UDM 的分布，但若在整个反向生成过程中保持吸收向量 $U$ 恒定不变，其多步反向轨迹的联合路径测度与真实 UDM 仍存在偏差。为此，论文进一步设计了带重采样机制的 ReAUDM（Resampled AUDM）。在反向时间网格上，算法每前进一步，先从当前吸收态去噪器采样出候选干净序列 $X_0 \sim p_{0|t}^\theta(\cdot|X_t, U_t)$，再经由 UDM Bridge 采样前一时刻状态 $X_s \sim q_{s|0,t}(\cdot|X_0, X_t)$，最后根据后验条件概率 $\upsilon_{s|0}(u_s|X_0, X_s)$ 刷新吸收状态：
$$\upsilon_{s|0}(u_s^\ell | x_0^\ell, x_s^\ell) = \begin{cases} \delta_{x_s^\ell}, & x_s^\ell \neq x_0^\ell \\ \mathrm{Cat}\left( \frac{\alpha_s \mathbf{1} + (1 - \alpha_s)x_0^\ell}{1 + (K-1)\alpha_s} \right), & x_s^\ell = x_0^\ell \end{cases}$$
该机制蕴含了清晰的物理意义：若某位置在扩散过程中发生变化（$x_s^\ell \neq x_0^\ell$），则其吸收噪声值必然就是当前观测值 $x_s^\ell$；若未改变，则在先验概率下自适应分配未跳变与跳变后偶然重合的权重。论文严格证明了该增广马尔可夫链边缘化消解所有中间吸收变量后，生成轨迹的联合分布 $\mathrm{Law}(X_{t_0}, \dots, X_{t_n})$ 严格精确等于 UDM 的全链联合法则 $p_{0:n}$。这一构造将复杂的 UDM 反向演化无损拆解为极简的吸收态去噪、标准 Bridge 转移与重采样三阶段操作。

### 损失函数 / 训练策略
模型在训练阶段主要涉及两种优化路径：
- **留一去噪交叉熵（LOO Cross-Entropy）**：基于式 (13) 的对数似然转化，模型直接输出对留一后验的非归一化预测值，通过融入时间依赖与观测项构造成全去噪概率分布，采用标准加权负对数似然进行端到端优化，无需估计离散转移速率。
- **AUDM 连续时间 NELBO**：依据式 (19)，采样时间 $t \sim \mathcal{U}(0, 1)$，独立采样均匀吸收向量 $U$，按照单调前向过程破坏样本生成 $X_t$，仅对 $X_t^\ell = U^\ell$ 的位置计算广义连续交叉熵与归一化惩罚项。
在语言建模任务中，网络骨干采用与主流离散扩散一致的 170M 参数 DiT 架构，AUDM 外加 7M 参数的条件吸收投影层（参数增量仅 4.1%）。模型在 512 全局 batch size 下从头训练 1M 步，采用 AdamW 优化器并辅以余弦衰减学习率调度。

## 实验关键数据

### 主实验
在语言建模大基准测试中，评估涵盖 OpenWebText（OWT，GPT-2 tokenizer，序列长度 $L=1024$）及其在 6 个跨域数据集上的零样本迁移困惑度（Perplexity $\downarrow$）。同时横向比较了掩码扩散模型（MDM）、标准均匀扩散（UDM，含不同参数化与优化损失）以及极大耦合均匀扩散（Max Coupling UDM）。

| 方法 | 损失函数 | 参数化目标 | OWT (Val) | AG News | Lambada | LM1B | PTB | PubMed | WikiText |
| :--- | :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **Masked Diffusion (MDM)** | ELBO | Denoiser | **22.90** | 64.57 | 48.79 | 73.06 | 74.99 | 43.13 | 35.16 |
| **Absorbing Uniform (AUDM)** | ELBO | Denoiser | 23.32 | **61.37** | **45.87** | **72.02** | **72.21** | **43.01** | **33.22** |
| Uniform Diffusion | Cross-Entropy | Denoiser | 25.45 | 74.03 | 49.04 | 83.43 | 84.13 | 44.66 | 39.17 |
| Uniform Diffusion | Cross-Entropy | **LOO-Denoiser** | 25.18 | 72.66 | 46.91 | 81.54 | 87.79 | 43.72 | 36.67 |
| Uniform Diffusion | ELBO | Denoiser | 25.20 | 73.33 | 46.80 | 80.33 | 84.94 | 45.75 | 37.44 |
| Uniform Diffusion | ELBO | **LOO-Denoiser** | 25.30 | 73.82 | 46.22 | 82.03 | 83.24 | 44.52 | 37.23 |
| Max Coupling UDM | ELBO | Denoiser | 32.96 | 112.64 | 64.71 | 117.21 | 110.78 | 65.82 | 51.40 |
| Max Coupling UDM | ELBO | **LOO-Denoiser** | 32.21 | 109.97 | 62.44 | 112.70 | 106.53 | 61.20 | 49.41 |

### 消融实验
在结构化约束离散推理任务（$9 \times 9$ 数独填空，50k 谜题集，6M 参数小型 DiT）以及生成困惑度前沿（Gen-PPL 随 1-gram 熵变化，表征样本质量与多样性权衡）上进行消融验证。

| 模型与配置配置 | 核心采样与推断机制 | 验证集数独求解率 (%) | Gen-PPL 前沿表现 (低熵区间) | 说明 |
| :--- | :--- | :---: | :---: | :--- |
| **UDM (LOO 参数化)** | 交叉熵 / ELBO 训练 | **~99.8%** | 显著占优 | 无论何种损失均大幅领先普通去噪器 |
| **UDM (普通去噪器)** | 交叉熵训练 | ~88.4% | 性能明显劣化 | 缺乏留一自适应能力，优化最弱 |
| **UDM (普通去噪器)** | 推理期转化为 LOO + Top-$p$ | - | 显著改善并逼近 LOO | 闭式转化使已训练去噪器零成本获益 |
| **UDM + 知情校正器** | 留一驱动 Gibbs 校正 | - | **Pareto 绝对支配** | 保持常数级延迟下生成质量大幅跃升 |
| **ReAUDM (重采样)** | 吸收态去噪 + 联合重采样 | 92.1% | 优于 AUDM 与 MDM | 同一权重下仅通过重采样消除轨迹漂移 |
| **AUDM (固定 U)** | 吸收态条件前向与去噪 | 89.3% | 与 MDM 持平 | 确立吸收态结构对离散生成的有效性 |
| **MDM 基线** | 经典 Mask-then-unmask | 84.7% | 弱于 UDM (LOO) | 面对复杂双向约束推理任务略显乏力 |

### 关键发现
- **留一参数化的普适增益**：在所有对比实验中，留一参数化（LOO Denoiser）在语言建模零样本迁移测试中全面超越对应普通去噪器。在交叉熵训练下，将目标对齐为 LOO 使得朴素的单步交叉熵损失几乎完全追平复杂的连续时间 ELBO，极大简化了离散扩散工程实现。
- **推理期表示转换的零成本飞跃**：即便是针对已经按照传统方式训练好的普通去噪器模型，在采样前利用解析公式 (28) 将其输出转为留一概率分布，再实施 Top-$p$ 截断或温度采样，其生成的 Gen-PPL 曲线显著优于直接在去噪器分布上做启发式截断，验证了留一表征是承载离散采样截断的更优物理量。
- **AUDM 瓦解“掩码优于均匀”的刻板印象**：AUDM 在所有 6 个零样本迁移语言测试集上困惑度均超越标准 MDM（如 Lambada 上 45.87 vs 48.79，WikiText 上 33.22 vs 35.16），证明以往 MDM 的实证优势并非来源于掩码边际分布本身，而是吸收态所赋予的 carry-over 显式解耦机制。通过重采样机制恢复 UDM 完整联合路径的 ReAUDM，更在数独与文本前沿评估中超越了不可重掩码的单向生成。

## 亮点与洞察
- **解开 UDM 参数化中长达数年的理论错位**：清晰指出了为什么以往 Bridge Plug-in 能在实践中工作却无法在理论上与去噪后验对齐——因为其连续优化极限对应的是显式剔除自身信息的留一后验。这一理论发现不仅彻底解释了前人经验现象，还给出了严格的数学闭式推导。
- **巧妙的增广马尔可夫链无损投影（AUDM/ReAUDM）**：通过引入随机吸收向量 $U$ 与时间动态重采样核，不仅获得了单向吸收扩散才具备的确定性直接保留（carry-over unmasking）性质，还保证了边缘消解后的多步联合分布与经典均匀扩散在数学上完全等价，是离散马尔可夫过程重构的典范之作。
- **高价值跨任务迁移思想**：留一后验与局部观测解耦的思想可直接泛化至离散基因序列、蛋白质残基突变生成以及代码符号重构等场景；在这些具备高度先验互信息的离散结构中，直接利用留一后验替代全概率去噪能有效抑制模型退化为局部恒等映射的倾向。

## 局限与展望
- **理论下界优势的深层解释仍待完善**：作者在文中坦陈，尽管留一参数化在全场景下表现出一致的优化加速与更优的生成困惑度前沿，但对于其在统计泛化层面为何严格优于普通去噪器的严格理论证明仍未彻底闭环。
- **AUDM 条件向量的表达维度限制**：目前 AUDM 在训练与采样中强绑定于离散的 one-hot 吸收变量 $U$；未来可探索将其推广至整个连续概率单纯形或引入显式 mask 向量的连续加权吸收，从而在一个统一的通用模型内平滑插值 UDM、MDM 与混合腐蚀扩散机制。

## 相关工作与启发
- **vs D3PM / Austin et al. [1]**: D3PM 提出了统一离散扩散框架，但在 UDM 上依赖离散时间混合损失；本文指出其连续时间极限下 Bridge Plug-in 实际上优化的是留一后验，并通过闭式转换公式大幅提升了连续时间下 UDM 的训练稳定性与困惑度。
- **vs CRM / Sun et al. [32]**: CRM 试图通过比率匹配学习具体 score 并被迫引入受限的 Hollow Transformer 架构来防范自身恒等泄漏；本文证明标准 UDM 配合普通 Transformer 已天然对齐留一目标，且提出的交叉熵闭式直接学习无需任何特殊的网络结构破坏。
- **vs MDM / Sahoo et al. [26]**: MDM 依赖固定 mask 标记实现快速收敛与单向去噪；本文通过 AUDM 与 ReAUDM 证明，均匀扩散只需引入隐式吸收变量与状态重采样，即可在严格维持均匀边际的前提下完美复刻 MDM 的去噪优势与计算效率。

## 评分
- 新颖性: ⭐⭐⭐⭐⭐ 首次揭示 UDM Bridge Plug-in 与留一后验的理论等价性，并提出 AUDM/ReAUDM 的完美吸收重构。
- 实验充分度: ⭐⭐⭐⭐⭐ 涵盖 1B/OWT 大规模语言建模、多基准零样本迁移、生成 Pareto 前沿及结构化数独任务。
- 写作质量: ⭐⭐⭐⭐⭐ 理论推导清晰完备，从微观 token 条件分布到宏观增广马尔可夫链证明环环相扣。
- 价值: ⭐⭐⭐⭐⭐ 彻底重塑离散扩散的底层参数化认知，提供了免训练知情采样算法与高性能新基线。

<!-- RELATED:START -->

<div class="related-papers" markdown="1">

## 相关论文

- [\[NeurIPS 2026\] X2HDR: HDR Image Generation in a Perceptually Uniform Space](x2hdr_hdr_image_generation_in_a_perceptually_uniform_space.md)
- [\[NeurIPS 2026\] Active Flow Expansion for Out-of-Distribution Discovery: from Theory to Molecules](https://papernotes.org/NeurIPS2026/image_generation/active_flow_expansion_for_out-of-distribution_discovery_from_theory_to_molecules/)
- [\[NeurIPS 2026\] PDE-SSM: A Spectral State Space Approach to Spatial Mixing in Diffusion Transformers](https://papernotes.org/NeurIPS2026/image_generation/pde-ssm_a_spectral_state_space_approach_to_spatial_mixing_in_diffusion_transform/)
- [\[NeurIPS 2026\] DiffRatio: Training One-Step Diffusion Models Without Teacher Supervision](diffratio_training_one-step_diffusion_models_without_teacher_supervision.md)
- [\[NeurIPS 2026\] Generation Navigator: A State-Aware Agentic Framework for Image Generation](https://papernotes.org/NeurIPS2026/image_generation/generation_navigator_a_state-aware_agentic_framework_for_image_generation/)

</div>

<!-- RELATED:END -->
