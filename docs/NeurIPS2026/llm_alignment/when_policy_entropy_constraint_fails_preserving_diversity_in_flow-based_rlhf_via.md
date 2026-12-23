---
title: >-
  [论文解读] When Policy Entropy Constraint Fails: Preserving Diversity in Flow-based RLHF via Perceptual Entropy
distinctions: [Spotlight]
description: >-
  [NeurIPS 2026][LLM对齐][流匹配] 解释固定噪声调度下的策略熵为何无法反映视觉多样性坍缩，并通过感知奖励重塑改善实验中的生成质量与多样性权衡。
tags:
  - "NeurIPS 2026"
  - "LLM对齐"
  - "流匹配"
  - "RLHF"
  - "流模型对齐"
  - "多样性坍缩"
  - "感知熵"
---

[![在线阅读](https://img.shields.io/badge/%E5%9C%A8%E7%BA%BF%E9%98%85%E8%AF%BB-papernotes.org-1f6feb?style=flat-square&logo=readthedocs&logoColor=white)](https://papernotes.org/NeurIPS2026/llm_alignment/when_policy_entropy_constraint_fails_preserving_diversity_in_flow-based_rlhf_via/)  
📖 在 [papernotes.org](https://papernotes.org/NeurIPS2026/llm_alignment/when_policy_entropy_constraint_fails_preserving_diversity_in_flow-based_rlhf_via/) 阅读本文：支持目录导航、公式/图表渲染与全站搜索。

# When Policy Entropy Constraint Fails: Preserving Diversity in Flow-based RLHF via Perceptual Entropy

**会议**: NeurIPS 2026  
**arXiv**: [2605.12112](https://arxiv.org/abs/2605.12112)  
**OpenReview**: [https://openreview.net/forum?id=2TmlUKr7RZ](https://openreview.net/forum?id=2TmlUKr7RZ)  
**领域**: 对齐/RLHF  
**关键词**: 流匹配、RLHF、流模型对齐、多样性坍缩、感知熵  
**网页版**: [https://papernotes.org/NeurIPS2026/llm_alignment/when_policy_entropy_constraint_fails_preserving_diversity_in_flow-based_rlhf_via/](https://papernotes.org/NeurIPS2026/llm_alignment/when_policy_entropy_constraint_fails_preserving_diversity_in_flow-based_rlhf_via/)  

## 一句话总结
固定噪声调度下，流匹配 RLHF 的单步策略熵不随训练改变，却可能伴随视觉多样性坍缩；论文用感知特征离散度重塑奖励，改善了实验中的质量与多样性权衡。

## 研究背景与动机
用 Flow-GRPO 后训练文生图模型，可以提高偏好得分，但同一个提示词下的候选图像可能越来越相似：例如肖像身份与姿势重复，客厅的布局、布光与陈设也趋于一致。候选越相似，在线强化学习可探索的范围就越小。

直接估计最终样本的边缘熵很难；单步反向转移的策略熵虽然容易算，却只由固定噪声调度决定。训练可以改变每一步往哪里去，却不改变该步围绕均值的加噪尺度。因此，恒定的条件熵并不排除最终样本集中在少数高奖励区域。

**核心 idea：用感知熵（Perceptual Entropy）近似刻画局部视觉特征离散度，再用感知熵约束（PEC）或生成空间感知约束（PCVAE）重塑 Flow-GRPO 的训练奖励。**

## 方法详解

### 整体框架
训练时，旧策略为同一提示词采样多条反向去噪轨迹。最终图像提供任务奖励，中间步的样本与旧策略转移均值用于计算感知熵代理。感知奖励重塑将两路分数合为一条轨迹奖励，再交给 Flow-GRPO 更新；推理时不需要这条打分支路。

```mermaid
%%{init: {'flowchart': {'rankSpacing': 24, 'nodeSpacing': 28, 'padding': 6, 'wrappingWidth': 400}}}%%
flowchart TD
    A["提示词与初始噪声"] --> B["旧策略反向采样"]
    B --> C["感知熵代理<br/>解码并比较视觉特征"]
    B --> D["最终图像任务奖励"]
    C --> E["感知奖励重塑<br/>PEC 或 PCVAE"]
    D --> E
    E --> F["组内归一化优势<br/>更新 Flow-GRPO 策略"]
```

**诊断：固定协方差使条件策略熵与最终样本多样性脱钩**

固定协方差给出了失效诊断，而不是训练步骤。模型预测的速度场决定反向高斯转移均值，噪声调度决定协方差 $\sigma_t^2\mathrm{d}t\,\mathbf I$。因此固定时间步的条件微分熵是 $\mathcal H_t=\frac d2[1+\log(2\pi\sigma_t^2\mathrm{d}t)]$，与网络参数无关。初始高斯噪声的熵也是固定的，所以整条轨迹的联合熵同样不变；这不能推出最终样本的边缘熵不变。

论文用局部未截断策略梯度解释寻模倾向：固定旧策略和优势后，梯度对应 $-D_{\mathrm{KL}}(p_\theta\|p_{\mathcal A})+D_{\mathrm{KL}}(p_\theta\|p_{\theta_{\mathrm{old}}})$，其中 $p_{\mathcal A}\propto p_{\theta_{\mathrm{old}}}\exp(\mathcal A)$，各分布定义在轨迹空间。对优势加权目标的反向 KL 有助于解释为何迭代可能集中到少数已采样的高奖励区域；这不是完整截断目标的等价式，也不是必然收缩到单峰的证明。

### 关键设计

**1. 感知熵代理：比较每步采样结果与对应均值的视觉特征**

对旧策略轨迹中的每一步，先用 VAE 解码器解码采样潜变量 $\mathbf{x}_{t-1}^k$ 及其旧策略转移均值 $\mathbf m^k$，再用视觉编码器提取特征，即 $\phi=\mathcal E_p\circ\mathcal D_{\mathrm{vae}}$。以 $\phi(\mathbf m^k)$ 为中心、以 $\sigma_t^2\mathrm{d}t\,\mathbf I$ 为协方差，用局部高斯 $p^{\mathrm{perc}}$ 对 $\phi(\mathbf{x}_{t-1}^k)$ 打分。感知熵代理就是跨时间步与轨迹取平均的负对数分数。神经奖励实验可复用 PickScore 编码器；也可独立使用冻结的 DINO 或 CLIP 编码器。

当映射局部近似保均值时，该分数近似跟踪按噪声尺度加权的条件特征方差（协方差的迹），不是最终图像之间的总体方差，也不是变换后分布的精确熵。图 5 的 $\mathcal R=-a\exp(\mathcal H_{\mathrm{perc}})+b$ 是经验拟合，不是普遍定律。

**2. 感知奖励重塑：先合并轨迹分数，再计算组相对优势**

PEC 在最终图像的任务奖励上加上沿轨迹平均的感知负对数分数，鼓励更大的局部感知离散度。PCVAE 则在这个步进分数中再减去 VAE 潜空间的负对数转移分数，用潜空间转移作为参照。论文将其写作 KL 型约束；实际使用两种空间的对数分数差，不应解读成精确的跨空间 KL 或与标准高斯初始先验对齐。

两种分数均在固定的旧策略轨迹上计算，并与图像任务奖励合成标量，再在同一提示词的轨迹组内一起归一化。这样无需把感知编码器接进策略梯度的反向传播路径。图 6 中，奖励重塑比直接加入独立正则项更稳定，但未证明收敛保证。

### 损失函数 / 训练策略
最终优化基于截断代理目标的 Flow-GRPO 损失进行单步策略更新：

$$\mathcal{J}_{m\text{-GRPO}}(\theta) = \mathbb{E}_{c, \{\mathbf{x}_t^k\}}\left[\min\left(\rho_{t,k}(\theta) \hat{\mathcal{A}}_k^m, \operatorname{clip}(\rho_{t,k}(\theta), 1-\epsilon, 1+\epsilon)\hat{\mathcal{A}}_k^m\right)\right]$$

其中重要性权重比值为 $\rho_{t,k}(\theta) = \frac{p_\theta(\mathbf{x}_{t-1}^k \mid \mathbf{x}_t^k, c)}{p_{\theta_{\mathrm{old}}}(\mathbf{x}_{t-1}^k \mid \mathbf{x}_t^k, c)}$，实验考察 $\lambda\in\{0.03,0.05,0.10\}$，用来调节感知项在奖励中的权重。

## 实验关键数据

### 主实验
以 FLUX.dev 为底座，用 Pick-a-Pic 的 37,523 个提示词进行微调，任务奖励为 PickScore。HPD 评测取 400 个提示词，每个生成 30 张图（每种方法 12,000 张）；质量指标包括 PickScore、Aes.v2.5、ImageReward 和 CLIP 等，多样性用特征方差与 Vendi Score（V.S.，归一化相似度矩阵的有效秩）衡量。下表摘自原文表 1。

| 方法 | 感知空间 | 质量 (Aes.v2.5)↑ | 质量 (ImageReward)↑ | 多样性 (V.S. DINO)↑ | 多样性归一化均值↑ | 综合总分↑ |
|---|---|---|---|---|---|---|
| Flux Dev (Base) | – | 5.837 | 1.089 | 27.05 | 0.753 | 0.376 |
| Flow-GRPO (Baseline) | – | 6.305 | 1.375 | 16.91 | 0.047 | 0.366 |
| Flow-GRPO w/ KL | – | 5.998 | 1.289 | 25.42 | 0.599 | 0.459 |
| Clip-Higher | – | 6.273 | 1.367 | 15.51 | 0.025 | 0.321 |
| Entropy Reg. | VAE | 5.965 | 1.362 | 20.02 | 0.247 | 0.360 |
| Entropy Reg. | PickScore | 6.079 | 1.365 | 25.75 | 0.519 | 0.498 |
| Clip-Cov | PickScore | 6.153 | 1.448 | 25.21 | 0.466 | 0.573 |
| KL-Cov | PickScore | 6.296 | 1.474 | 23.82 | 0.393 | 0.588 |
| **PCVAE (Ours, $\lambda=0.03$)** | DINO | 6.362 | 1.497 | 20.14 | 0.342 | 0.609 |
| **PEC (Ours, $\lambda=0.05$)** | PickScore | **6.412** | 1.446 | 26.11 | 0.626 | **0.734** |
| **PEC (Ours, $\lambda=0.10$)** | DINO | 6.195 | 1.327 | **30.41** | **0.989** | 0.728 |

### 消融实验
针对 PEC 架构中感知熵设计以及感知编码器计算开销进行消融分析：

| 配置 | 熵代理类型 | 审美得分 (Aes.v2.5)↑ | ImageReward↑ | CLIP 分数↑ | DINO 方差↑ |
|---|---|---|---|---|---|
| PEC (原生策略熵) | 原生反向转移熵 $\mathcal{H}$ | 6.372 | 1.439 | 0.405 | 89.98 |
| PEC (感知熵) | 本文感知熵 $\mathcal{H}_{\mathrm{perc}}$ | **6.412** | **1.446** | **0.412** | **105.01** |

| 方法 | 感知编码器 | 相对迭代耗时 | 显存峰值 |
|---|---|---|---|
| Flow-GRPO | 无（–） | $1.00\times$ | 78.7G |
| PEC (Ours) | PickScore Encoder | $1.01\times$ | 78.7G |
| PEC (Ours) | DINO Encoder | $1.03\times$ | 79.2G |

### 关键发现
- 表 1 中，潜空间熵正则的归一化多样性从 Flow-GRPO 基线的 0.047 升到 0.247，但综合分从 0.366 降到 0.360。DINO-PEC（$\lambda=0.10$）取得最高多样性 0.989，其 ImageReward（1.327）低于基线（1.375）。
- PickScore-PEC（$\lambda=0.05$）取得表 1 最高审美分 6.412 和最高综合分 0.734；这是不同于最高多样性的配置。综合分为表内归一化后的质量与多样性均值的平均，不宜直接跨表比较。表 3 中，用感知熵替代原生熵时，DINO 方差由 89.98 提升到 105.01。
- 表 4 的配置下，复用 PickScore 增加约 $1\%$ 迭代时间，峰值显存不变；使用 DINO 增加约 $3\%$ 迭代时间及 0.5 GB 峰值显存。

## 亮点与洞察
- 敏锐捕捉到流匹配机制下策略熵不变性与感知多样性坍缩并存的理论佯谬，为扩散与流模型强化学习的多样性机理研究提供了关键视角。
- 感知分数作为固定轨迹的奖励项，与任务奖励一起参与组内归一化。图 6 的对照显示，这比单独对正则项求梯度更稳定。
- PickScore、DINO、CLIP 均在实验中用作感知编码器。方法不改主干架构，但仍更新流模型权重。

## 局限与展望
- 当前探索主要基于 Flow-GRPO 框架和文生图任务展开，尚未覆盖视频流模型（Video Flow Matching）以及音频多模态对齐。
- 在计算感知似然时忽略了跨异构特征变换的雅可比行列式修正，理论严密性仍有待进一步完善；未来可探索针对多样性敏感的自适应 $\lambda$ 调度策略。

## 相关工作与启发
- **vs Flow-GRPO**: 论文中的标准基线只用任务奖励，归一化多样性降至 0.047；感知奖励重塑保留了其组相对优势估计与截断目标，同时缓解了实验中的多样性坍缩。
- **vs KL 惩罚基线 (Flow-GRPO w/ KL)**: 表 1 中，加入 KL 后多样性归一化均值从 0.047 升至 0.599，而审美分从 6.305 降至 5.998；PEC 在不同配置下提供了其他权衡点。这组数字不是收敛速度或画质上限的测量。
- **vs LLM 熵正则化**: 大模型因离散 Token 概率分布可直接优化单步转移熵，而连续流模型依赖固定加噪协方差使传统熵正则失效，必须显式重定向至人类感知表征空间。

## 评分
- 新颖性: ⭐⭐⭐⭐⭐ 首次系统论证流模型策略熵失效悖论并提出感知熵及其配套奖励重塑机制。
- 实验充分度: ⭐⭐⭐⭐⭐ 涵盖多基模型、多种奖励类型及感知编码器，实验指标详实且提供了系统的多样性与开销评测。
- 写作质量: ⭐⭐⭐⭐⭐ 理论推导清晰，图表与论述高度自洽，逻辑链条层层递进。
- 价值: ⭐⭐⭐⭐⭐ 解决了文生图对齐微调中普遍存在的风格趋同顽疾，具备极高工程参考与学术启发价值。

<!-- RELATED:START -->

<div class="related-papers" markdown="1">

## 相关论文

- [\[NeurIPS 2026\] SCOPE-RL: Stable and Quantitative Control of Policy Entropy in RL Post-Training](scope-rl_stable_and_quantitative_control_of_policy_entropy_in_rl_post-training.md)
- [\[ICML 2026\] SFT Overtraining Predicts Rank Inversion via Entropy Collapse Under RLVR](../../ICML2026/llm_alignment/sft_overtraining_predicts_rank_inversion_via_entropy_collapse_under_rlvr.md)
- [\[NeurIPS 2026\] Distributionally Robust Token Optimization in RLHF](https://papernotes.org/NeurIPS2026/llm_alignment/distributionally_robust_token_optimization_in_rlhf/)
- [\[AAAI 2026\] When Human Preferences Flip: An Instance-Dependent Robust Loss for RLHF](../../AAAI2026/llm_alignment/when_human_preferences_flip_an_instance-dependent_robust_loss_for_rlhf.md)
- [\[NeurIPS 2026\] S2T-RLHF: Hierarchical Credit Assignment for Stable Preference-Based RLHF](https://papernotes.org/NeurIPS2026/llm_alignment/s2t-rlhf_hierarchical_credit_assignment_for_stable_preference-based_rlhf/)

</div>

<!-- RELATED:END -->
