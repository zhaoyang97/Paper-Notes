---
title: >-
  [论文解读] TIC-GRPO: Provable and Efficient Optimization for Reinforcement Learning from Human Feedback
description: >-
  [NeurIPS 2026][LLM对齐][强化学习] 针对群体相对策略优化（GRPO）中负优势截断失效与长响应步长方差爆炸问题，本文提出 TIC-GRPO，通过单向上截断与全轨迹重要性权重修正，在理论上将响应级方差由 $\mathcal{O}(1)$ 降至 $\mathcal{O}(1/T)$，并在多项数学与代码推理评测中显著提升优化稳定性与性能。
tags:
  - "NeurIPS 2026"
  - "LLM对齐"
  - "强化学习"
  - "GRPO"
  - "轨迹级重要性修正"
  - "策略优化"
  - "大模型对齐"
---

[![在线阅读](https://img.shields.io/badge/%E5%9C%A8%E7%BA%BF%E9%98%85%E8%AF%BB-papernotes.org-1f6feb?style=flat-square&logo=readthedocs&logoColor=white)](https://papernotes.org/NeurIPS2026/llm_alignment/tic-grpo_provable_and_efficient_optimization_for_reinforcement_learning_from_hum/)  
📖 在 [papernotes.org](https://papernotes.org/NeurIPS2026/llm_alignment/tic-grpo_provable_and_efficient_optimization_for_reinforcement_learning_from_hum/) 阅读本文：支持目录导航、公式/图表渲染与全站搜索。

# TIC-GRPO: Provable and Efficient Optimization for Reinforcement Learning from Human Feedback

**会议**: NeurIPS 2026  
**arXiv**: [2508.02833](https://arxiv.org/abs/2508.02833)  
**领域**: 大模型对齐  
**关键词**: 强化学习, GRPO, 轨迹级重要性修正, 策略优化, 大模型对齐  
**网页版**: [https://papernotes.org/NeurIPS2026/llm_alignment/tic-grpo_provable_and_efficient_optimization_for_reinforcement_learning_from_hum/](https://papernotes.org/NeurIPS2026/llm_alignment/tic-grpo_provable_and_efficient_optimization_for_reinforcement_learning_from_hum/)  

## 一句话总结
针对群体相对策略优化（GRPO）中负优势截断失效与长响应步长方差爆炸问题，本文提出 TIC-GRPO，通过单向上截断与全轨迹重要性权重修正，在理论上将响应级方差由 $\mathcal{O}(1)$ 降至 $\mathcal{O}(1/T)$，并在多项数学与代码推理评测中显著提升优化稳定性与性能。

## 研究背景与动机
基于人类反馈的强化学习（RLHF）已成为对齐大语言模型、激发长思维链与复杂推理能力的核心技术范式。为了摆脱传统 PPO 算法中训练价值基线网络（Critic）带来的巨大显存开销与训练不稳定性，群体相对策略优化（GRPO）应运而生。GRPO 通过对同一 Prompt 采样一组响应并依据组内经验均值构建优势估计，实现了纯 Actor 的无 Critic 策略优化，在 DeepSeekMath、DeepSeek-R1 等推理模型训练中大放异彩。然而，当推理模型生成极长响应序列（如数千甚至上万 Token）并在多轮内部更新中复用旧策略采样的轨迹时，GRPO 随机梯度的方差瓶颈开始急剧凸显。

传统 GRPO 沿袭了 PPO-Clip 的双向或下界截断机制，但在群相对优势 $A_c(s_T) < 0$ 的负优势分支上，目标函数的 $\min$ 操作会保留未被截断的原始重要性比率 $\rho_t A_c(s_T)$。一旦旧策略概率较小，过大的正向上比率就会直接灌入梯度，导致单步更新剧烈震荡甚至崩溃。更关键的是，GRPO 采用 Token 级别的独立重要性加权与截断，截断后的 Token 梯度在旧策略下并不具备条件零均值性质；直接对序列中 $T$ 个位置应用柯西-施瓦茨不等式累加，会导致交叉项无法抵消，使得梯度二阶矩随序列长度呈 $T^2$ 剧烈膨胀。此外，GRPO 对每条响应按其自身实际长度归一化的做法，还在总体更新中引入了不随组大小 $|G|$ 衰减的响应长度方差偏差项。

解决这一方差困境的核心切入点在于：重构采样测度变换机制，使得长序列梯度能够充分享受马尔可夫决策过程中得分函数的鞅差正交性。**核心 idea：提出轨迹级重要性修正 GRPO（TIC-GRPO），结合统一的单向上截断与完整轨迹似然比，利用测度变换在当前策略下恢复得分函数鞅差性质，消除跨 Token 交叉项，在理论上将响应级方差上界收缩 $T$ 倍并实现更优的稳态收敛阶。**

## 方法详解

### 整体框架
TIC-GRPO 建立在无 Critic 的组相对优势框架下。在每次内部迭代中，算法接收批量 Prompt 并为每个 Prompt 采样包含 $|G|$ 条响应的组，计算组内经验中心化优势。随后，算法抛弃了传统 GRPO 的逐 Token 重要性截断，而是计算整条生成轨迹的联合似然比并实施单向上截断，将轨迹级标量权重赋予整条轨迹的联合得分向量，并以预设的最大序列长度 $T$ 统一归一化。

整体优化与方差消除数据流如下图所示：

```mermaid
%%{init: {'flowchart': {'rankSpacing': 24, 'nodeSpacing': 28, 'padding': 6, 'wrappingWidth': 400}}}%%
flowchart TD
    P["输入 Prompt 批次与生成响应组<br/>c ~ p, s_T ~ P_old(·|c), 组大小 |G|"] --> A["经验优势计算<br/>A_c(s_T) = r(s_T) - μ_c"]
    A --> B["单向上截断裁剪<br/>上界截断 ρ_0:T+ = min(ρ_0:T, 1+ε_high)"]
    B --> C["轨迹级重要性比率修正<br/>全轨迹联合似然比变换测度"]
    C --> M["得分鞅差正交消除<br/>E_θ[g_i (g_j)^T | c] = 0, 交叉项归零"]
    M --> D["最大长度确定性归一化<br/>统一除以最大步长 T 计算最终梯度"]
    D --> U["策略参数更新<br/>θ_k+1 = θ_k + η G_TIC"]
```

### 关键设计

**1. 单向上截断裁剪：彻底杜绝负优势分支下的极大权重渗透**
在标准的 PPO/GRPO 截断机制中，当优势为负（$A_c(s_T) < 0$）且重要性比率 $\rho_t = \frac{\mathbb{P}_\theta(s_t \mid s_{t-1})}{\mathbb{P}_{\theta_{\text{old}}}(s_t \mid s_{t-1})} > 1 + \epsilon_{\text{high}}$ 时，截断目标 $\min\{\rho_t A_c(s_T), \operatorname{Clip}(\rho_t) A_c(s_T)\}$ 会选择未被截断的 $\rho_t A_c(s_T)$ 分支，导致极大的正向比率未受任何约束。TIC-GRPO 引入统一的单向上截断（Up-only Clipping），无论优势 $A_c(s_T)$ 符号正负，均强制对重要性比率施加上界封顶：
$$
\bar{\rho}_{0:T}(\theta, \theta_{\text{old}}) \coloneqq \min\left\{\rho_{0:T}(\theta, \theta_{\text{old}}), 1 + \epsilon_{\text{high}}\right\}.
$$
该设计彻底阻断了由于旧策略生成概率极小（$1/\mathbb{P}_{\theta_{\text{old}}}$ 极大）导致的梯度爆炸路径，使重要性权重在全空间有界。

**2. 轨迹级重要性比率修正：激活鞅差正交性以消除序列交叉方差**
传统 GRPO 采用 Token 级别的加权乘积，但截断后的 Token 梯度并不服从当前策略分布，各时间步得分的交叉协方差无法消除，对 $T$ 个 Token 累加导致二阶矩膨胀至 $\mathcal{O}(T^2)$。TIC-GRPO 将重要性加权提升至整条轨迹的似然比 $\rho_{0:T}(\theta, \theta_{\text{old}}) = \frac{\mathbb{P}_\theta(s_T \mid c)}{\mathbb{P}_{\theta_{\text{old}}}(s_T \mid c)}$。未截断的 $\rho_{0:T}$ 构成了从旧策略测度变换到当前策略测度的 Radon-Nikodym 导数。结合单向上截断后，满足关键不等式 $(\bar{\rho}_{0:T})^2 \le (1+\epsilon_{\text{high}}) \rho_{0:T}$。其中一个因子 $\rho_{0:T}$ 完成测度变换，将期望转移到当前策略 $\mathbb{P}_\theta$ 下，另一个因子被常数 $1+\epsilon_{\text{high}}$ 控制；而在当前策略下，单步得分函数 $g_t^\theta = \nabla \log \mathbb{P}_\theta(s_t \mid s_{t-1})$ 具备标准的鞅差性质：
$$
\mathbb{E}_\theta\left[g_t^\theta \mid s_{t-1}\right] = 0 \implies \mathbb{E}_\theta\left[g_i^\theta (g_j^\theta)^\top \mid c\right] = 0 \quad (\forall i \neq j).
$$
因此，全轨迹联合得分 $G_T^\theta = \sum_{t=1}^T g_t^\theta$ 的二阶矩精确等于各步得分二阶矩之和，消除所有跨步交叉项，使得联合得分二阶矩关于长度仅呈线性 $\mathcal{O}(T)$ 增长，而非平方 $\mathcal{O}(T^2)$。

**3. 统一最大长度确定性归一化：消除长度协方差偏差与最坏情况方差膨胀**
原版 GRPO 除以每条响应自身实际长度 $|s_T|$，在期望更新中引入了响应长度方差项 $\frac{\sigma_{\theta_{n,0}}^2}{\mathbb{E}[|s_T|]}$，即便组大小 $|G| \to \infty$ 也无法消除该偏差。TIC-GRPO 采用预设的最大生成步长 $T$ 作为确定性分母。在理论分析中，以 $1/T$ 归一化后的 TIC 响应核心方差为 $\mathcal{O}(R^2 L c_+ \log|\mathcal{V}| / T)$，而 Token 级截断的 GRPO2 为 $\mathcal{O}(R^2 L c_+ \log|\mathcal{V}|)$，原版 GRPO 则受逆概率极大值 $\mathcal{M}_n$ 控制且下界达 $\Omega(R^2 L T)$。TIC-GRPO 在单样本响应级方差上实现了严格的 $\mathcal{O}(1/T)$ 缩减。

### 损失函数 / 训练策略
TIC-GRPO 在第 $k$ 步内部迭代中的随机梯度方向定义为：
$$
\widehat{G}_{\mathrm{TIC}}^{(k)}(\theta, \theta_{\text{old}}) \coloneqq \frac{1}{T} \frac{1}{B} \sum_{c} \sum_{s_T \in \mathcal{S}_T} \xi_c(s_T) \bar{\rho}_{0:T}(\theta, \theta_{\text{old}}) A_c(s_T) \nabla \log \mathbb{P}_\theta(s_T \mid c),
$$
其中 $B$ 为 Prompt 数量，$\xi_c(s_T)$ 为组内经验经验测度，$A_c(s_T) = r(s_T) - \mu_c$ 为无标准差缩放的组相对优势。参数更新采用随机梯度上升 $\theta_{k+1} = \theta_k + \eta \widehat{G}_{\mathrm{TIC}}^{(k)}$，每 $K$ 步内部更新后同步刷新旧策略 $\theta_{\text{old}} \leftarrow \theta_{k}$。

在理论收敛性方面，经最优学习率整定后，TIC-GRPO 的平均梯度范数平方界为：
$$
\frac{1}{(N-1)K} \sum_{n=1}^{N-1} \sum_{k=0}^{K-1} \mathbb{E}\|\nabla J(\theta_{n,k})\|^2 \le \mathcal{O}\left(\frac{T}{N-1}\right) + \mathcal{O}\left(T \sqrt{\frac{B^{-1} + |G|^{-1}}{N-1}}\right),
$$
相比之下，Token 级截断的 GRPO2 采样项为 $\mathcal{O}\left(T^{3/2} \sqrt{\frac{B^{-1} + |G|^{-1}}{N-1}}\right)$。TIC-GRPO 在视界依赖上严格节省了一个 $\sqrt{T}$ 因子。

## 实验关键数据

### 主实验
论文在 Qwen3 系列模型（Qwen3-1.7B 和 Qwen3-8B）上，基于 VeRL 框架在混合数据集（DAPO-Math-17K 加上 AIME 历史高难赛题）进行单 Epoch 训练，并在数学推理与代码基准上进行评测。对比基线包括 DAPO 风格的 GRPO 以及序列级策略优化基线 GSPO。

主实验结果如下表所示（Avg@1 采用贪心解码，Avg@32 采用 32 样本采样平均精度）：

| 模型规模 | 方法 | AIME24 (Avg@32) | AIME25 (Avg@32) | MATH500 (Avg@1) | LiveCodeBench (Avg@1) |
|---|---|---|---|---|---|
| **Qwen3-1.7B** | GRPO | 9.17 | 5.31 | 66.6 | 10.67 |
| | GSPO | 10.31 (+1.14) | 6.24 (+0.93) | 69.0 (+2.4) | 11.23 (+0.56) |
| | **TIC-GRPO** | **11.77 (+2.60)** | **6.98 (+1.67)** | **69.8 (+3.2)** | **12.11 (+1.44)** |
| **Qwen3-8B** | GRPO | 31.35 | 22.90 | 88.6 | 19.88 |
| | GSPO | 30.21 (-1.14) | 22.50 (-0.40) | 88.4 (-0.2) | 20.00 (+0.12) |
| | **TIC-GRPO** | **33.34 (+1.99)** | **24.12 (+1.22)** | **90.0 (+1.4)** | **21.00 (+1.12)** |

### 消融实验
为验证单向上截断（UB_Clip）与轨迹级重要性采样（Traj_IS）各自的独立贡献，论文在 Qwen3-1.7B 上进行了细粒度消融评测：

| 配置 / 变体 | AIME24 (Avg@32) | AIME25 (Avg@32) | MATH500 (Avg@1) | LiveCodeBench (Avg@1) | 说明 |
|---|---|---|---|---|---|
| **GRPO Baseline** | 9.17 | 5.31 | 66.6 | 10.67 | 原始 Token 级截断基线 |
| **GRPO + UB_Clip** | 10.31 (+1.14) | 6.64 (+1.33) | 67.4 (+0.8) | 11.34 (+0.67) | 仅引入单向上截断，保留 Token 级权重 |
| **GRPO + Traj_IS** | 10.62 (+1.45) | 6.77 (+1.46) | 68.0 (+1.4) | 11.44 (+0.77) | 仅引入全轨迹似然比，保留双向截断 |
| **TIC-GRPO (Full)** | **11.77 (+2.60)** | **6.98 (+1.67)** | **69.8 (+3.2)** | **12.11 (+1.44)** | 二者结合，展现互补增益 |

此外，论文统计了前 200 个优化步内连续参数更新位移平方欧氏距离 $\|\theta_{k+1}-\theta_k\|_2^2$（单位 $10^6$），验证了优化动态的方差稳定性：

| 模型与统计量 | GRPO | GRPO2 | GSPO | TIC-GRPO |
|---|---|---|---|---|
| **Qwen3-0.6B (总体均值 ± 标准差)** | $33.81 \pm 11.14$ | $33.56 \pm 10.66$ | $33.30 \pm 9.03$ | **$26.29 \pm 2.78$** |
| **Qwen3-1.7B (总体均值 ± 标准差)** | $113.66 \pm 26.57$ | $112.41 \pm 37.90$ | $109.31 \pm 37.18$ | **$80.65 \pm 8.86$** |

### 关键发现
- **双组件正交互补**：单独使用 UB_Clip 或 Traj_IS 均优于原始 GRPO，其中 Traj_IS 的性能增益略大（AIME24 达 10.62），而二者结合的 TIC-GRPO 进一步跃升至 11.77，验证了方差上界控制与测度变换消除交叉项具有强互补性。
- **参数更新方差大幅缩减**：相比于 GSPO，TIC-GRPO 在 Qwen3-0.6B 和 Qwen3-1.7B 上的实际参数更新位移时间标准差分别降低了 69% 与 76%，且均值降低 21%~26%，尤其彻底平抑了训练早期（26-75 步）由策略快速演化导致的梯度剧烈震荡。
- **大模型尺度泛化性优异**：在 8B 规模下，GSPO 在 AIME24、AIME25 和 MATH500 上均出现了性能负增长，而 TIC-GRPO 依旧取得全线 SOTA，展现了强健的缩放稳定性。

## 亮点与洞察
- **从统计物理测度变换洞察 RL 梯度方差**：巧妙指出整条轨迹的似然比不仅是一个权重，其无截断形式还是严谨的 Radon-Nikodym 导数，能将期望流转回当前策略下，从而天然利用单步得分函数的鞅差正交性消除序列交叉方差。
- **理论上下界严格匹配闭合**：不仅给出了 TIC-GRPO 相对于 GRPO2 的 $\mathcal{O}(1/T)$ 对比 $\mathcal{O}(1)$ 的二阶矩上界，还通过一维二值策略构造给出了同阶匹配的下界，证明了该视界改进的紧致性。
- **简洁优雅且工程友好**：不改变主流无 Critic 架构的简洁性，不需要复杂的值函数网络或重参数化技巧，仅通过修正重要性比率的计算与截断逻辑即可直接落地至大规模大模型对齐训练管线。

## 局限与展望
- **极端序列截断下的数值下溢风险**：在超长文本（如 >16k Token）中，未经长度归一化的整轨迹联合似然比可能因累乘而面临浮点数值下溢或上溢挑战，工程实现中需要极其稳健的 Log-Sum-Exp 稳定性防护。
- **理论与实际工程归一化存在差异**：理论证明采用最大生成长度 $T$ 确定性归一化，而主流大规模工程实现（如 VeRL、DAPO）通常除以当前批次采样的实际活跃 Token 均值；二者在实际超长长尾样本下的动力学差异仍有待进一步理论对齐。
- **未来方向**：探索将轨迹级重要性修正拓展至多轮 Agent 对话、树搜索强化学习（MCTS-RL）以及多模态长视频推理场景中。

## 相关工作与启发
- **vs GRPO (DeepSeekMath)**：GRPO 采用逐 Token 截断加权并对单条样本自身长度归一化，在负优势下存在比率泄露且更新方差膨胀；TIC-GRPO 采用单向上截断与全轨迹比率，严格消除交叉方差并消除长度偏差。
- **vs DAPO**：DAPO 提出了不对称截断与采样 Token 归一化；TIC-GRPO 在其基础上证明了单向上截断的上界方差控制优势，并引入轨迹级似然变换。
- **vs GSPO**：GSPO 采用几何平均（开 $|s_T|$ 次方）的序列比率，其在测度变换时会残留发散的逆比率项；TIC-GRPO 坚持完整轨迹 Radon-Nikodym 似然比，保证了期望转移下的数学严密性与更低的更新方差。

## 评分
- 新颖性: ⭐⭐⭐⭐⭐ 首次从理论上建立组相对策略优化的鞅差方差消除机制，给出匹配的紧致上下界。
- 实验充分度: ⭐⭐⭐⭐⭐ 涵盖 0.6B、1.7B、8B 三个参数量级，覆盖数学与代码四大基准，包含详尽消融与位移方差统计。
- 写作质量: ⭐⭐⭐⭐⭐ 数学推导严密规范，证明完备详实，概念阐述清晰流畅。
- 价值: ⭐⭐⭐⭐⭐ 为大模型长推理强化学习提供了兼具理论保证与工程实效的重要算法范式。

<!-- RELATED:START -->

<div class="related-papers" markdown="1">

## 相关论文

- [\[NeurIPS 2026\] Knowledge-Level Consistency Reinforcement Learning: Dual-Fact Alignment for Long-Form Factuality](https://papernotes.org/NeurIPS2026/llm_alignment/knowledge-level_consistency_reinforcement_learning_dual-fact_alignment_for_long-/)
- [\[NeurIPS 2025\] Strategyproof Reinforcement Learning from Human Feedback](../../NeurIPS2025/llm_alignment/strategyproof_reinforcement_learning_from_human_feedback.md)
- [\[ACL 2025\] Curiosity-Driven Reinforcement Learning from Human Feedback](../../ACL2025/llm_alignment/curiosity_driven_rlhf.md)
- [\[ICLR 2026\] Stackelberg Learning from Human Feedback: Preference Optimization as a Sequential Game](../../ICLR2026/llm_alignment/stackelberg_learning_from_human_feedback_preference_optimization_as_a_sequential.md)
- [\[ICLR 2026\] Text2Grad: Reinforcement Learning from Natural Language Feedback](../../ICLR2026/llm_alignment/text2grad_reinforcement_learning_from_natural_language_feedback.md)

</div>

<!-- RELATED:END -->
