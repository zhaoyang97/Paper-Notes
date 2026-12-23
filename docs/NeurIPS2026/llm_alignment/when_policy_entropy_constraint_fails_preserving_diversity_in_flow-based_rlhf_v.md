---
title: >-
  [论文解读] When Policy Entropy Constraint Fails: Preserving Diversity in Flow-based RLHF via Perceptual Entropy
distinctions: [Spotlight]
description: >-
  [NeurIPS 2026][LLM对齐][流匹配模型] 针对流匹配文生图模型在 RLHF 微调后策略熵恒定却出现严重视觉多样性坍缩的悖论，提出在感知特征空间度量离散度的「感知熵」（Perceptual Entropy）及其奖励重塑约束机制（PEC 与 PCVAE），在显著缓解模式坍缩的同时提升生成质量与多样性的 Pareto 前沿。
tags:
  - "NeurIPS 2026"
  - "LLM对齐"
  - "流匹配模型"
  - "RLHF"
  - "Flow-GRPO"
  - "多样性坍缩"
  - "感知熵"
---

[![在线阅读](https://img.shields.io/badge/%E5%9C%A8%E7%BA%BF%E9%98%85%E8%AF%BB-papernotes.org-1f6feb?style=flat-square&logo=readthedocs&logoColor=white)](https://papernotes.org/NeurIPS2026/llm_alignment/when_policy_entropy_constraint_fails_preserving_diversity_in_flow-based_rlhf_v/)  
📖 在 [papernotes.org](https://papernotes.org/NeurIPS2026/llm_alignment/when_policy_entropy_constraint_fails_preserving_diversity_in_flow-based_rlhf_v/) 阅读本文：支持目录导航、公式/图表渲染与全站搜索。

# When Policy Entropy Constraint Fails: Preserving Diversity in Flow-based RLHF via Perceptual Entropy

**会议**: NeurIPS 2026  
**arXiv**: [2605.12112](https://arxiv.org/abs/2605.12112)  
**领域**: 大模型对齐  
**关键词**: 流匹配模型、RLHF、Flow-GRPO、多样性坍缩、感知熵  
**网页版**: [https://papernotes.org/NeurIPS2026/llm_alignment/when_policy_entropy_constraint_fails_preserving_diversity_in_flow-based_rlhf_v/](https://papernotes.org/NeurIPS2026/llm_alignment/when_policy_entropy_constraint_fails_preserving_diversity_in_flow-based_rlhf_v/)  

## 一句话总结
针对流匹配文生图模型在 RLHF 微调后策略熵恒定却出现严重视觉多样性坍缩的悖论，提出在感知特征空间度量离散度的「感知熵」（Perceptual Entropy）及其奖励重塑约束机制（PEC 与 PCVAE），在显著缓解模式坍缩的同时提升生成质量与多样性的 Pareto 前沿。

## 研究背景与动机
流匹配（Flow Matching）与扩散模型已成为现代大规模文本到图像生成的主流底座，而基于人类反馈的强化学习（RLHF，如结合 GRPO 策略梯度的 Flow-GRPO）被广泛用于美学偏好、语义图文一致性与安全性对齐。然而，模型在经过 RLHF 后往往伴随极度严重的多样性坍缩（Diversity Collapse）：面对同一句描述，生成样本收敛至雷同的角色面孔、构图、光照与背景风格，既严重削弱了真实落地应用中的创意多样性，又因探索范围骤缩而反噬了强化学习的后续优化潜力。

在基于大语言模型（LLM）的强化学习中，样本多样性通常与策略熵（Policy Entropy）紧密相关，经典的应对方案是通过熵正则化（Entropy Regularization）来鼓励探索与维持多样性。然而在连续时间的流匹配反向采样中，研究者观察到了一个反常悖论：生成样本在像素与视觉感知层面的多样性急剧坍缩，但其逐步策略熵以及轨迹联合熵却保持恒定不变，导致直接套用传统的策略熵约束完全失效。该矛盾的根源在于流匹配每一步逆向高斯转移的方差由预设的噪声调度表完全固定，与模型参数无关；而局部未截断策略梯度的寻模倾向，有助于解释最终图像为何集中到少数高奖励视觉模态。

面对策略生成空间熵无法反映真实视觉多样性的困境，本文的切入角度是走出生成潜在空间、转入人类或奖励模型能感知到的视觉表征流形来定义熵。**核心 idea：提出在视觉表征流形上刻画样本离散程度的「感知熵」（Perceptual Entropy），揭示其与奖励之间的指数衰减规律，并通过感知奖励重塑将感知熵最大化（PEC）与感知-潜在空间对齐（PCVAE）无缝注入流匹配 GRPO，以最小计算开销实现高奖励与高视觉多样性的兼得。**

## 方法详解

### 整体框架
训练时，旧策略从噪声出发进行反向采样。感知熵代理构建使用中间步的样本与转移均值；最终图像则用于计算任务奖励。感知正则化约束策略给出 PEC 或 PCVAE 打分，感知奖励重塑将其与任务奖励合并，再计算组相对优势。固定协方差与寻模分析是论文的诊断，不是训练流程。推理无需感知打分支路。

```mermaid
%%{init: {'flowchart': {'rankSpacing': 24, 'nodeSpacing': 28, 'padding': 6, 'wrappingWidth': 400}}}%%
flowchart TD
    A["提示词与初始噪声"] --> B["旧策略反向采样"]
    B --> C["感知熵代理构建"]
    B --> R["最终图像任务奖励"]
    C --> D["感知正则化约束策略<br/>PEC 或 PCVAE"]
    D --> E["感知奖励重塑"]
    R --> E
    E --> F["组内归一化优势<br/>更新 Flow-GRPO 策略"]
```

### 关键设计

**诊断：固定协方差使条件策略熵与最终样本多样性脱钩**

流匹配模型通过反向时间 SDE 进行逐步采样，单步逆向转移概率服从高斯分布 $p_\theta(\mathbf{x}_{t-1}\mid\mathbf{x}_t, c) = \mathcal{N}(\mathbf{x}_{t-1}; \mu_\theta(\mathbf{x}_t, t, c), \sigma_t^2 \mathrm{d}t\,\mathbf{I})$。对其计算条件微分熵可得：
$$\mathcal{H}_t(p_\theta) = -\mathbb{E}\left[\log p_\theta(\mathbf{x}_{t-1}\mid\mathbf{x}_t, c)\right] = \frac{d}{2} - C_t, \quad C_t = -\frac{d}{2}\log(2\pi\sigma_t^2\mathrm{d}t)$$
其中 $d$ 为潜在空间特征维度。该式表明，逐步策略熵完全由时间步步长 $\mathrm{d}t$、预设噪声强度 $\sigma_t$ 和空间维度决定，参数 $\theta$ 的更新仅改变高斯分布的均值 $\mu_\theta$ 而无法影响协方差。因此在整个微调过程中，潜在空间的策略熵严格恒定。与此同时，无截断的轨迹级策略梯度方向等价于最小化与优势诱导目标分布 $p_\mathcal{A}$ 之间的反向 KL 散度 $\nabla_\theta \mathcal{J}(\theta) = \nabla_\theta \left(-D_{\mathrm{KL}}(p_\theta \parallel p_\mathcal{A}) + D_{\mathrm{KL}}(p_\theta \parallel p_{\theta_{\text{old}}})\right)$。这里 $p_\mathcal{A}\propto p_{\theta_{\mathrm{old}}}\exp(\mathcal{A})$，旧策略与优势在一次更新内固定。该恒等式描述局部未截断方向，而非完整的截断 GRPO 目标；寻模是可能导致少数高奖励模态集中的倾向，不是单峰收敛保证。固定初始噪声下联合轨迹熵也不变，但最终样本的边缘熵不受此结论约束。

**1. 感知熵代理构建：在视觉语义特征空间刻画离散度**

为真实捕获人类感知层面的特征分布离散度，本文定义映射 $\phi = \mathcal{E}_p \circ \mathcal{D}_{\text{vae}}$，其中 $\mathcal{D}_{\text{vae}}$ 为流模型底层的 VAE 图像解码器，$\mathcal{E}_p$ 为特征感知编码器（如 PickScore 特征头、DINO 或 CLIP）。对于探索过程中的噪声样本 $\mathbf{x}_{t-1}^k$ 和旧策略均值 $\mathbf{m}^k = \mu_{\theta_{\text{old}}}(\mathbf{x}_t^k, t, c)$，定义感知似然 $p_\theta^{\text{perc}}(\mathbf{x}_{t-1}^k\mid\mathbf{x}_t^k, c) := \mathcal{N}\left(\phi(\mathbf{x}_{t-1}^k); \phi(\mathbf{m}^k), \sigma_t^2\mathrm{d}t\,\mathbf{I}\right)$，进而得到感知熵代理：
$$\mathcal{H}_{\text{perc}}(p_\theta) = \mathbb{E}_{t, k}\left[-\log p_\theta^{\text{perc}}(\mathbf{x}_{t-1}^k\mid\mathbf{x}_t^k, c)\right]$$
在局部近似保均值时，附录 B.4 的 Taylor 展开说明该分数为何近似跟踪按噪声尺度加权的条件特征方差（协方差的迹）。它不是最终样本的总体方差，也不是经变量变换得到的精确熵。图 5 的奖励关系 $\mathcal{R}=-a\exp(\mathcal{H}_{\text{perc}})+b$ 是经验拟合。

**2. 感知正则化约束策略：PEC 扩大离散度，PCVAE 以潜空间转移为参照**

PEC 在期望任务奖励上加上加权的感知熵代理。PCVAE 则写成 KL 型约束，实现时比较同一反向转移的感知高斯与 VAE 潜空间高斯的对数分数。后者不是均匀分布，也不是初始高斯噪声先验；两种空间的对数分数差不应解读为精确的跨空间 KL。

**3. 感知奖励重塑：在组内归一化之前合并两种分数**

图 6 中，直接优化独立正则项的训练曲线较不稳定。作者改用轨迹奖励：PEC 将逐步感知负对数分数的平均值加入最终图像的任务奖励；PCVAE 在此基础上减去同一轨迹的平均潜空间负对数分数。PEC 的重塑奖励为：
$$\tilde{\mathcal{R}}_{\text{PEC}}^k = \mathcal{R}(\mathbf{x}_0^k, c) - \lambda \mathbb{E}_t\left[\log p_\theta^{\text{perc}}(\mathbf{x}_{t-1}^k\mid\mathbf{x}_t^k, c)\right]$$
PCVAE 的重塑奖励为：
$$\tilde{\mathcal{R}}_{\text{PCVAE}}^k = \mathcal{R}(\mathbf{x}_0^k,c) - \lambda \mathbb{E}_t\left[\log p_\theta^{\text{perc}}(\mathbf{x}_{t-1}^k\mid\mathbf{x}_t^k,c)-\log p_\theta^{\text{vae}}(\mathbf{x}_{t-1}^k\mid\mathbf{x}_t^k,c)\right]$$
这些分数在固定的旧策略轨迹上计算，不对感知编码器反向传播。合并后的标量奖励参与组内归一化，得到组相对优势；Flow-GRPO 仍以潜空间的单步似然比更新策略。图 6 的稳定性结论来自对照实验，不是收敛保证。

### 损失函数 / 训练策略
对于每个输入提示词 $c$，并行采样 $K$ 条逆向去噪轨迹。基于重塑后的奖励 $\tilde{\mathcal{R}}_m^k$（$m \in \{\text{PEC}, \text{PCVAE}\}$），计算组相对优势值：
$$\hat{\mathcal{A}}_k^m = \frac{\tilde{\mathcal{R}}_m^k - \mathrm{mean}\{\tilde{\mathcal{R}}_m\}}{\mathrm{std}\{\tilde{\mathcal{R}}_m\}}$$
最终在全部去噪时间步和采样样本上联合优化截断替代目标：
$$\mathcal{J}_{m\text{-GRPO}}(\theta) = \mathbb{E}_{c, \{\mathbf{x}_t^k\}}\left[\min\left(\rho_{t, k}(\theta)\hat{\mathcal{A}}_k^m, \;\operatorname{clip}(\rho_{t, k}(\theta), 1-\epsilon, 1+\epsilon)\hat{\mathcal{A}}_k^m\right)\right]$$
其中比率 $\rho_{t, k}(\theta) = \frac{p_\theta(\mathbf{x}_{t-1}^k\mid\mathbf{x}_t^k, c)}{p_{\theta_{\text{old}}}(\mathbf{x}_{t-1}^k\mid\mathbf{x}_t^k, c)}$。权重系数 $\lambda \in \{0.03, 0.05, 0.10\}$ 用于灵活权衡生成质量与视觉多样性偏好。

## 实验关键数据

### 主实验
基于 FLUX.dev 模型，在 Pick-a-Pic 数据集（37,523 个提示词）上使用 PickScore 作为奖励模型进行微调，并在 HPD 基准测试集（400 个提示词，每词采样 30 张图像共 12,000 张）上评测生成质量指标（PickScore、Aesthetic v2.5、ImageReward、CLIP、HPSv2.1、Unified Reward）与多样性指标（DINO 特征方差、CLIP 特征方差、以及在四种特征空间上的 Vendi 分数 $\mathrm{V.S.}$）。

| 方法 | 感知空间 | 质量归一均值↑ | DINO方差↑ | CLIP方差↑ | $\mathrm{V.S.}_{\mathrm{CLIP}}$↑ | $\mathrm{V.S.}_{\mathrm{DINO}}$↑ | 多样性归一均值↑ | 综合总分 (Overall)↑ |
|---|---|---|---|---|---|---|---|---|
| FLUX.dev (原始未调优) | – | 0.000 | 104.76 | 1.11 | 13.45 | 27.05 | 0.753 | 0.376 |
| Flow-GRPO (标准基线) | – | 0.685 | 84.17 | 0.81 | 7.18 | 16.91 | 0.047 | 0.366 |
| Flow-GRPO w/ KL | – | 0.319 | 101.11 | 1.08 | 12.32 | 25.42 | 0.599 | 0.459 |
| 传统 Entropy Reg. | VAE | 0.473 | 88.32 | 0.94 | 9.15 | 20.02 | 0.247 | 0.360 |
| 传统 Entropy Reg. | PickScore | 0.478 | 96.25 | 1.01 | 10.71 | 25.75 | 0.519 | 0.498 |
| KL-Cov 协方差控制 | PickScore | 0.783 | 96.82 | 0.91 | 9.96 | 23.82 | 0.393 | 0.588 |
| **PCVAE ($\lambda=0.03$)** | DINO | **0.876** | 92.76 | 0.99 | 9.67 | 20.14 | 0.342 | 0.609 |
| **PCVAE ($\lambda=0.10$)** | DINO | 0.546 | **118.09** | 1.26 | 12.68 | 27.94 | 0.884 | 0.715 |
| **PEC ($\lambda=0.05$)** | PickScore | 0.842 | 105.01 | 1.09 | 10.73 | 26.11 | 0.626 | **0.734** |
| **PEC ($\lambda=0.10$)** | DINO | 0.468 | 116.97 | **1.34** | 13.23 | **30.41** | **0.989** | 0.728 |

### 消融实验
针对 PEC 机制中的核心熵定义进行替换对比，验证感知熵相比传统单步高斯熵的直接优越性，以及计算开销分析。

| 配置 / 方法 | 熵定义类型 | Aesthetic v2.5↑ | ImageReward↑ | CLIP得分↑ | DINO特征方差↑ |
|---|---|---|---|---|---|
| PEC ($\lambda=0.05$) | 传统策略熵 $\mathcal{H}$ | 6.372 | 1.439 | 0.405 | 89.98 |
| **PEC ($\lambda=0.05$)** | **感知熵 $\mathcal{H}_{\text{perc}}$** | **6.412** | **1.446** | **0.412** | **105.01** |

| 方法 | 感知编码器类型 | 单步迭代耗时 (归一化) | 显存峰值 (Peak GPU Memory) |
|---|---|---|---|
| Flow-GRPO 基线 | – | $1.00\times$ | 78.7 GB |
| PEC (Ours) | PickScore 编码器（复用奖励头） | $1.01\times$ | 78.7 GB |
| PEC (Ours) | 额外 DINO 冻结编码器 | $1.03\times$ | 79.2 GB |

### 关键发现
- **多样性与质量的权衡**：表 1 中，Flow-GRPO 的归一化多样性从原始模型的 0.753 降到 0.047；DINO-PEC（$\lambda=0.10$）取得 0.989，综合分为 0.728，但归一化质量低于 Flow-GRPO（0.468 对 0.685）。
- **最高综合分来自另一配置**：PickScore-PEC（$\lambda=0.05$）的表 1 综合分为 0.734，但其训练奖励对应的 PickScore 为 0.240，低于 Flow-GRPO 的 0.243。表内归一化总分不可直接跨表比较。PCVAE ($\lambda=0.03$) 的加粗质量值只代表本摘录；表 1 的 PickScore-PCVAE 同权重设置达到 0.962。
- **实测开销**：表 4 中，复用 PickScore 增加 $1\%$ 迭代时间，峰值显存不变；DINO 增加 $3\%$ 迭代时间及 0.5 GB 峰值显存。
- **规则奖励实验**：在 SD3.5-M 上，使用冻结 CLIP 编码器的 PEC 将 GenEval 总分从 0.95 提升到 0.97，表 S2 的归一化多样性从 0.000 升至 1.000。后者是表内相对值，不表示绝对零多样性或完美覆盖。

## 亮点与洞察
- **洞悉流匹配策略熵恒定假象**：严谨指出连续逆向 SDE 去噪过程的步进转移分布方差完全由噪声预调度器锁定这一事实，打破了强化学习领域直接将策略概率熵作为多样性控制代理的固有思维定式。
- **感知奖励重塑**：固定轨迹上的感知分数与任务奖励共同参与组内归一化，省去独立的感知损失反向传播。
- **编码器可替换**：论文分别验证了复用 PickScore 特征，以及使用独立的 DINO 或 CLIP 编码器。附录 A.1 的盲评中，100 条判断里有 82% 在多样性上选 PEC，64% 在综合偏好上选 PEC；单看画质则为 PEC 38%、Flow-GRPO 43%、无明确偏好 19%。

## 局限与展望
- **依赖预训练感知编码器的特征流形先验**：感知熵的有效性取决于编码器（DINO、CLIP 或 PickScore）能否真实映射人类感知中的多样性（如构图、材质、主体风格），若编码器自身存在某些维度的感知盲区，可能导致相应维度的多样性无法被充分激励。
- **感知分数依赖局部近似**：局部高斯是评分模型，不是对非线性特征映射后分布的精确建模。作者不计算变换的雅可比项；只有在映射局部近似保均值时，分数才可近似解释为条件方差。
- **拓展应用场景**：当前主要基于 GRPO 验证于文生图领域，未来需拓展探索至文生视频、音频连续流匹配模型，以及 DPO / DDPO 等其他强化对齐算法。

## 相关工作与启发
- **vs Flow-GRPO**: 保留组相对优势估计与截断目标，新增感知打分，缓解了实验中观察到的多样性坍缩。
- **vs 原生转移熵正则**: 真实的单步条件熵在固定协方差时是常数，而基于有限轨迹计算的基线统计量并非恒定。表 1 的 VAE 熵正则有部分多样性收益（0.247 对 0.047），但综合分略低（0.360 对 0.366）。
- **vs 流模型的生成空间熵估计**: 变量变换或终点分布熵最大化等先前研究面向不同的生成空间目标；本文用固定特征空间的局部打分，不计算精确的变量变换密度。

## 评分
- 新颖性: ⭐⭐⭐⭐⭐ 首次揭示流匹配逆向 SDE 策略熵恒定的数学本质与多样性坍缩矛盾，提出感知熵及其奖励重塑机制，理论清晰深刻。
- 实验充分度: ⭐⭐⭐⭐⭐ 涵盖 FLUX.dev 与 SD3.5-M 双模型底座、神经与规则奖励、3类感知空间以及全面的质量与 Vendi 多样性定量评估和人评，数据详实。
- 写作质量: ⭐⭐⭐⭐⭐ 理论推导严谨自洽，散文叙事逻辑通顺，动机、框架与实验呼应紧凑。
- 价值: ⭐⭐⭐⭐⭐ 直击文生图与视觉连续扩散模型强化学习落地中最痛的“千图一面”难题，轻量易用，极具学术与工业推广价值。

<!-- RELATED:START -->

<div class="related-papers" markdown="1">

## 相关论文

- [\[NeurIPS 2026\] S2T-RLHF: Hierarchical Credit Assignment for Stable Preference-Based RLHF](https://papernotes.org/NeurIPS2026/llm_alignment/s2t-rlhf_hierarchical_credit_assignment_for_stable_pre/)
- [\[NeurIPS 2026\] Distributionally Robust Token Optimization in RLHF](https://papernotes.org/NeurIPS2026/llm_alignment/distributionally_robust_token_optimization_in_rlhf/)
- [\[NeurIPS 2026\] SCOPE-RL: Stable and Quantitative Control of Policy Entropy in RL Post-Training](scope-rl_stable_and_quantitative_control_of_policy_entropy_in_rl_post-training.md)
- [\[NeurIPS 2026\] Reward Bias Substitution: Single-Axis Bias Mitigations Redirect Optimization Pressure](reward_bias_substitution_single-axis_bias_mitigations_redirect_optimization_pres.md)
- [\[NeurIPS 2026\] Proposing Better Rollouts for On-Policy Distillation](https://papernotes.org/NeurIPS2026/llm_alignment/proposing_better_rollouts_for_on_policy_distillation/)

</div>

<!-- RELATED:END -->
