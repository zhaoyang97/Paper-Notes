---
title: >-
  [论文解读] When to Stop Reusing: Dynamic Gradient Gating for Sample-Efficient RLVR
description: >-
  [ICLR 2027][强化学习][可验证奖励强化学习] 本文揭示了 RLVR 样本复用导致训练崩溃时的「非对称权重发散（DWD）」现象，从理论上证明 `lm_head` 梯度能量是灾难性策略偏移的下界信号，并提出轻量级动态梯度门控（DGG）在优化器更新前实时拦截异常梯度、终止复用，在数学推理与多类智能体任务上实现最高 2.93 倍样本效率与 2.14 倍端到端时间加速。
tags:
  - "ICLR 2027"
  - "强化学习"
  - "可验证奖励强化学习"
  - "样本复用"
  - "动态梯度门控"
  - "策略偏移"
  - "GRPO"
---

[![在线阅读](https://img.shields.io/badge/%E5%9C%A8%E7%BA%BF%E9%98%85%E8%AF%BB-papernotes.org-1f6feb?style=flat-square&logo=readthedocs&logoColor=white)](https://papernotes.org/ICLR2027/reinforcement_learning/when_to_stop_reusing_dynamic_gradient_gating_for_sample-efficient_rlvr/)  
📖 在 [papernotes.org](https://papernotes.org/ICLR2027/reinforcement_learning/when_to_stop_reusing_dynamic_gradient_gating_for_sample-efficient_rlvr/) 阅读本文：支持目录导航、公式/图表渲染与全站搜索。

# When to Stop Reusing: Dynamic Gradient Gating for Sample-Efficient RLVR

**会议**: ICLR 2027  
**arXiv**: [2605.19425](https://arxiv.org/abs/2605.19425)  
**OpenReview**: [https://openreview.net/forum?id=KuoHhKvV9P](https://openreview.net/forum?id=KuoHhKvV9P)  
**领域**: 强化学习  
**关键词**: 可验证奖励强化学习, 样本复用, 动态梯度门控, 策略偏移, GRPO  
**网页版**: [https://papernotes.org/ICLR2027/reinforcement_learning/when_to_stop_reusing_dynamic_gradient_gating_for_sample-efficient_rlvr/](https://papernotes.org/ICLR2027/reinforcement_learning/when_to_stop_reusing_dynamic_gradient_gating_for_sample-efficient_rlvr/)  

## 一句话总结
本文揭示了 RLVR 样本复用导致训练崩溃时的「非对称权重发散（DWD）」现象，从理论上证明 `lm_head` 梯度能量是灾难性策略偏移的下界信号，并提出轻量级动态梯度门控（DGG）在优化器更新前实时拦截异常梯度、终止复用，在数学推理与多类智能体任务上实现最高 2.93 倍样本效率与 2.14 倍端到端时间加速。

## 研究背景与动机
可验证奖励强化学习（RLVR）已成为激发大语言模型复杂推理与多轮智能体能力的核心范式，在长程数学、代码和交互式任务上取得了显著突破。然而，现代 RLVR 流水线的计算瓶颈高度集中在 rollout 采样阶段，往往消耗超过 80% 的后训练 GPU 算力。在经典策略梯度算法（如 PPO）中，对同一批 rollout 样本执行多次梯度更新的「样本复用（sample reuse）」是提升样本效率的标准手段；但在 LLM 的 RLVR 训练里，直接复用样本极易放大更新策略 $\pi_\theta$ 与行为策略 $\pi_{\text{old}}$ 之间的策略偏移，触发严重的性能雪崩。因此，当前主流生产系统普遍退回到保守的单次使用（single-use）策略，每批高成本采样只做一次更新便丢弃，样本利用率极低。

这一困境背后的核心矛盾在于：LLM 词表庞大、推理轨迹极长，行为策略会给大量长尾 token 赋予极低概率；在多轮复用中，这些极小分母使重要性采样比率 $r_i(\theta)$ 呈数量级膨胀。由于 GRPO 的裁剪机制存在不对称保护——对负优势且 $r_i(\theta) > 1 + \epsilon_c$ 的 token 并不会裁剪——少数长尾 token 的异常大梯度会毫无阻碍地灌入网络并主导更新。已有的样本高效 RLVR 工作大多停留在采样端（如经验回放、按难度或方差分配 rollout 预算），在更新阶段仍然受限于单次更新，缺乏一种低开销、可实时检测崩溃前兆的机制来回答「何时应当停止复用」。

作者从网络内部的微观训练动态切入，在多款 Qwen 与 Llama 模型及四类任务上逐层追踪权重变化，发现了极具结构性的**非对称权重发散（Disproportionate Weight Divergence, DWD）**现象：样本复用引发性能崩溃的瞬间，总是与 `lm_head` 权重的陡峭突增严格同步，而所有中间层（Attention 与 MLP）则保持平稳。**核心 idea：利用理论上受架构保护而高度局域化、且能下界约束策略 $\chi^2$ 散度的 `lm_head` 梯度能量作为实时预警信号，提出动态梯度门控（DGG），在异常突增发生时于 Adam 优化器步进前直接清零梯度并终止当前批次的样本复用。**

## 方法详解

### 整体框架
DGG 作为一个即插即用的轻量级包装层嵌入标准 GRPO 样本复用循环中，无需修改原始损失函数或优化器结构。每次训练迭代先用当前策略采样一批 rollout 数据，随后在最多 $K$ 轮的复用循环里依次计算 GRPO 损失并反向传播；在真正执行 Adam 更新前，系统提取 `lm_head` 梯度能量并计算其步间增量的在线 Z-score，一旦检测到统计异常，立即在优化器前清零全部梯度并跳出复用循环、重新采样，否则正常更新参数并刷新滑动窗口统计量。

```mermaid
%%{init: {'flowchart': {'rankSpacing': 24, 'nodeSpacing': 28, 'padding': 6, 'wrappingWidth': 400}}}%%
flowchart TD
    A["采样 Rollout 批次 D<br/>固定行为策略 pi_old"] --> B["复用轮次 k = 1..K<br/>计算 GRPO 损失并反向传播"]
    B --> C["提取 lm_head 梯度能量<br/>构造步间增量 Delta g_t"]
    C --> D["在线 Z-score 异常检测<br/>对比滑动窗口历史统计"]
    D -->|k > 1 且 z_t > tau| E["优化器前梯度拦截<br/>清零梯度并终止复用"]
    D -->|正常更新| F["执行 Adam 参数更新<br/>刷新滑动窗口均值与方差"]
    E --> A
    F -->|k < K| B
    F -->|k = K| A
```

### 关键设计

**1. 提取 `lm_head` 梯度能量：基于 DWD 理论的局域化策略偏移监测**

之所以放弃 KL 散度、裁剪比例或全局梯度范数，而单独监控 `lm_head` 的 Frobenius 梯度能量 $g_t = \|G_t^{\text{lm}}\|_F^2$，源于作者对 DWD 现象的两项理论刻画。首先，将单 token 的 GRPO 梯度分解为秩 1 外积形式后可见，`lm_head` 直接承受原始误差向量 $E_i$ 的冲击，而任意中间线性层都会被下游复合雅可比投影 $J_i^\top$ 衰减。结合 Pre-Norm 架构下的激活范数界与雅可比有界假设，任意中间层与 `lm_head` 的梯度能量比满足：

$$
\frac{\|G_i^{\text{int}}\|_F^2}{\|G_i^{\text{lm}}\|_F^2} \le \mathcal{C}_{\text{struct}} \cdot \frac{1}{(1 - \pi_\theta(a_i))^2}, \quad \mathcal{C}_{\text{struct}} = \frac{4\beta_{\max}C}{\alpha_{\min}}
$$

其中架构常数 $\mathcal{C}_{\text{struct}}$ 在 1.5B–235B 的十款主流 Dense 与 MoE 模型上中位数均低于 $10^{-1}$（95 分位亦低于 $0.5$），因此长尾低概率 token 引发的异常梯度天然集中在 `lm_head`，而在全局梯度范数中则容易被大量平稳的中间层稀释。其次，作者证明批次级的 `lm_head` 梯度能量与经验 Pearson $\chi^2$ 散度 $\hat{\chi}^2 = \frac{1}{T}\sum_{i=1}^T (r_i^2 - 1)$ 存在确定的下界关系：

$$
\hat{\chi}^2 \ge \frac{\|G^{\text{lm}}\|_F^2}{c_{\max}} - 1
$$

这意味着 `lm_head` 梯度能量的突增在数学上必然对应策略偏移的剧烈放大，使其成为既有结构局域性又有理论背书的实时崩溃探针。

**2. 在线 Z-score 异常检测：基于步间增量的自适应阈值判定**

由于不同模型规模、任务领域及训练阶段的绝对梯度能量量级差异极大，直接对 $\|G_t^{\text{lm}}\|_F^2$ 设定静态阈值极难泛化。更重要的是，DWD 表现为短时间内的急剧跳变而非缓慢漂移，因此 DGG 监控相邻两步的梯度能量增量 $\Delta g_t = g_t - g_{t-1}$，并用最近 $W=20$ 步历史增量（不含当前步）维护滑动窗口样本均值 $\mu_t$ 与标准差 $\sigma_t$，实时计算瞬时 Z-score：

$$
z_t = \frac{\Delta g_t - \mu_t}{\sigma_t + \varepsilon}
$$

当滑动窗口已填满（$t \ge W$）且处于复用阶段（$k > 1$）时，只要 $z_t > \tau$ 即判定当前复用步出现异常突增。仅在 $k > 1$ 激活门控保证了每批新采样的首轮在策略更新始终放行，同时精准锁定由多轮复用引发的策略偏移。

**3. 优化器前梯度拦截：梯度清零与复用终止双阶段阻断**

在检测到 $z_t > \tau$ 后，如果等到参数更新后再回滚或仅衰减学习率，异常梯度已经污染了 Adam 的一阶与二阶动量估计，其负面惯性会在后续许多步持续破坏训练。DGG 采用两阶段前置拦截：先在 `optimizer.step()` 之前将全部参数的梯度清零，保护模型权重与优化器动量状态免受污染；随后立即 `break` 跳出当前批次的复用循环，放弃剩余复用轮次并重新采样新 rollout，从源头切断「策略偏移 → 重要性比率膨胀 → 更大偏移」的正反馈回路。整个门控每步只需计算一次 `lm_head` 的 Frobenius 范数，几乎零额外开销。

### 损失函数 / 训练策略
DGG 保持标准 GRPO 裁剪代理目标（Eq. 1）与 Adam 优化器不变，全部实验统一使用学习率 $1\times 10^{-6}$ 与采样温度 $0.7$。DGG 仅引入两个超参数：最大复用次数默认 $K=4$，滑动窗口长度 $W=20$（$\varepsilon=10^{-8}$），异常阈值 $\tau$ 从 $\{0.1, 0.5, 1.0\}$ 中选取（偏向较小值以获得更稳妥的安全边际）。数学推理任务在 32 张 H800 上训练（group size 16、prompt batch size 512、KL 系数 0）；ALFWorld、WebShop 与 Search-QA 智能体任务在 16 张 H800 上训练（group size 8、KL 系数 0.001）。

## 实验关键数据

### 主实验
实验在 Qwen3-4B-Instruct-2507 与 Qwen2.5-7B-Instruct 两款模型上覆盖四大任务共 10 个基准（数学：MATH500、AIME25、Minerva Math、Olympiad Bench，报 mean@16；智能体：ALFWorld、WebShop 及基于 E5 检索的 HotpotQA、2Wiki、MuSiQue、Bamboogle）。下表汇总 DGG 达到单次使用 GRPO 基线收敛性能（取末 5 个 checkpoint 均值）所需的 rollout 样本加速比与墙钟时间加速比（括号内为相对成本降幅）：

| 模型 | Math (avg.) Rollout / Time | ALFWorld Rollout / Time | WebShop Rollout / Time | Search-QA (avg.) Rollout / Time |
|------|---------------------------|-------------------------|------------------------|---------------------------------|
| Qwen3-4B-Instruct | 2.64x (62.2%) / 1.45x (30.9%) | 2.50x (60.0%) / 2.14x (53.4%) | 2.00x (50.0%) / 1.31x (23.6%) | 2.24x (55.4%) / 1.82x (45.1%) |
| Qwen2.5-7B-Instruct | 2.93x (65.9%) / 1.37x (26.9%) | 2.17x (53.9%) / 1.90x (47.5%) | 2.88x (65.2%) / 1.81x (44.7%) | 2.19x (54.3%) / 1.64x (38.9%) |

在全部 16 组「模型 × 基准」训练曲线中，朴素复用（固定 $K=4$）虽在初期收敛更快，但无一例外在中后期出现严重性能塌陷；DGG 则完整保留了早期加速，不仅零崩溃，还在多数设置上取得了略高于单次使用基线的最终收敛精度，且在 Math500 的 3 组随机种子重复实验中保持紧凑的标准差带。

### 消融实验
论文在附录中对十款主流 LLM（1.5B–235B，含 Dense 与 MoE）实测了定理 1 的结构常数 $\mathcal{C}_{\text{struct}}$，并在正文对比了不同监控信号、固定复用次数与超参敏感性。下表节选代表性架构的 $\mathcal{C}_{\text{struct}}$ 实测值（中位数 / 95% 分位）以定量支撑结构不对称性：

| 模型 | $\beta_{\max}/\alpha_{\min}$ (Med. / 95%) | $C$ (Med. / 95%) | $\mathcal{C}_{\text{struct}}$ (Med. / 95%) | 说明 |
|------|------------------------------------------|------------------|---------------------------------------------|------|
| Llama-3.2-3B-Inst. | $3.74\times 10^{-2}$ / $9.42\times 10^{-2}$ | $8.39\times 10^{-2}$ / $9.15\times 10^{-1}$ | $1.26\times 10^{-2}$ / $3.45\times 10^{-1}$ | 中位数远小于 $10^{-1}$ |
| Llama-3.1-8B-Inst. | $2.48\times 10^{-2}$ / $5.35\times 10^{-2}$ | $1.50\times 10^{-1}$ / $9.85\times 10^{-1}$ | $1.49\times 10^{-2}$ / $2.11\times 10^{-1}$ | 中间层梯度显著衰减 |
| Qwen2.5-7B-Inst. | $1.35\times 10^{-2}$ / $4.96\times 10^{-2}$ | $3.12\times 10^{-1}$ / $9.36\times 10^{-1}$ | $1.68\times 10^{-2}$ / $1.86\times 10^{-1}$ | 训练全程保持稳定 |
| Qwen3-4B-Inst-2507 | $1.63\times 10^{-2}$ / $1.53\times 10^{-1}$ | $7.56\times 10^{-2}$ / $3.84\times 10^{-1}$ | $4.93\times 10^{-3}$ / $2.35\times 10^{-1}$ | 崩溃前夕亦无突增 |
| Qwen3-32B | $1.99\times 10^{-2}$ / $1.53\times 10^{-1}$ | $7.61\times 10^{-1}$ / $2.85\times 10^{-1}$ | $6.06\times 10^{-2}$ / $1.74\times 10^{-1}$ | 大尺寸 Dense 同样成立 |
| Qwen3-235B-A22B | $1.63\times 10^{-2}$ / $5.51\times 10^{-2}$ | $2.83\times 10^{-5}$ / $1.58\times 10^{-3}$ | $1.85\times 10^{-6}$ / $3.48\times 10^{-4}$ | MoE 架构衰减更极端 |

### 关键发现
- **监控信号对比**：在 Qwen2.5-7B-Instruct（Math500）上对比 KL 散度、裁剪比例、全局梯度范数与 `lm_head` 梯度范数时，前三种常用指标在崩溃前夕均缺乏清晰尖峰，唯有 `lm_head` 梯度范数在崩溃起点出现幅度鲜明、时间严格对齐的脉冲。
- **自适应门控优于固定复用**：与固定复用次数 $K \in \{1, 2, 3, 4\}$ 对比，固定小 $K$ 稳定但提速有限，大 $K$ 初期快但必然崩溃；DGG 通过动态调节复用步数，在所有阶段均优于全部固定配置，打破了稳定性与效率的固有权衡。
- **超参敏感性具有不对称容错**：在 Qwen3-4B-Instruct（Math500）上，$\tau \in \{0.1, 0.5, 1.0\}$ 均优于单次使用基线。$\tau$ 偏小只会保守地少复用几步、仍明显快于基线；$\tau$ 过大则会放过有害梯度导致掉点。$K \ge 2$ 均优于基线，$K \in \{4, 6, 8\}$ 差异微弱，因此推荐默认 $K=4$ 且 $\tau$ 偏向候选集较小一端。
- **控制变量排除了更新步数混杂**：在单次使用（w/o Reuse）下跑完整个训练周期，即便匹配总梯度更新次数，`lm_head` 相对权重变化依然全程平滑，证实 DWD 的直接诱因是样本复用本身而非总更新步数增加。

## 亮点与洞察
- **现象发现与理论闭环极度扎实**：作者先用逐层权重剖析定位出 DWD 现象，再通过秩 1 梯度分解、Pre-Norm 激活界和 Pearson $\chi^2$ 下界把「为什么偏偏是 `lm_head`」和「为什么它能预警策略偏移」讲透，并在 1.5B 到 235B 的十款模型上实测常数验证理论，整条逻辑链严密无虚。
- **「在优化器前拦截」的工程洞察**：意识到 Adam 的一阶/二阶矩会长期记忆异常梯度，因此选择在 `optimizer.step()` 之前清零梯度并立即终止复用，而不是在崩溃发生后事后调小学习率，这种前置止损设计极简却直击要害。
- **强正交性与高可迁移性**：DGG 作用于更新阶段，与采样端优化（如经验回放、难度筛选、动态 rollout 分配）完全正交，可直接叠加使用；其「寻找网络中未受雅可比衰减的末端敏感头作为实时异常探针」的思路，也适合迁移到多模态 RL、视觉策略或带价值头的 Actor-Critic 训练稳定性监控中。

## 局限与展望
- **理论与实验聚焦于 GRPO**：作者在结论中坦承，当前分析围绕无 Critic 的 GRPO 目标展开，对于带独立价值网络的标准 PPO，价值崩溃时 `value_head` 是否也会出现类似的非对称发散及能否联合门控，仍有待进一步验证。
- **实验未覆盖更大规模训练与离线样本回放**：DGG 的端到端 RL 训练验证集中在 4B 与 7B 两款 Qwen 模型上（虽然 DWD 剖析覆盖了 Llama 与 1.5B–8B，常数测量覆盖至 235B），且未报告与经验回放或 off-policy 异步 RL 流水线结合时的实际加速表现；此外，主结果仅在表格中给出加速比，各基准的最终绝对分数主要通过训练曲线呈现。
- **改进方向**：一是将 `lm_head` 门控推广至 PPO 的 `policy_head + value_head` 双探针框架；二是探索异步/陈旧数据（stale rollout）场景下，如何结合 token 级长尾裁剪与 DGG 进一步延长安全复用窗口。

## 相关工作与启发
- **vs 采样端样本高效 RLVR（ExGRPO、EFRame、Knapsack RL、Selective Rollouts 等）**：这些方法通过经验回放、按难度/方差筛选或重分配 rollout 预算来提升采样质量，但在梯度更新阶段仍停留在单次使用；本文切入与之正交的更新阶段，解决「同一批样本最多能安全复用几轮」的问题，两者可直接互补叠加。
- **vs Off-Policy 稳定化与裁剪改进（GSPO、ASPO、STAPO、DAPO 等）**：此类工作多通过改进重要性采样裁剪、抑制低概率异常 token 或修改序列级目标来缓解策略偏移；本文不改核心损失函数，而是从网络层间梯度动力学出发，直接以 `lm_head` 梯度能量为信号在优化器前动态止损，部署成本更低且更易与各类 GRPO 变体兼容。

## 评分
- 新颖性: ⭐⭐⭐⭐⭐ 首次清晰刻画并从理论上证明 RLVR 样本复用中的 DWD 现象，用 `lm_head` 梯度能量作为 $\chi^2$ 散度下界探针的视角非常锐利。
- 实验充分度: ⭐⭐⭐⭐☆ 跨数学与三大智能体任务共 10 个基准验证了最高近 3 倍样本加速，且有 10 款模型常数实测与多随机种子复现，但端到端训练仅验证了 4B/7B 两个规模且未与最新 off-policy 稳定化基线直接同台对比。
- 写作质量: ⭐⭐⭐⭐⭐ 问题引入、实证剖析、理论推导与极简算法环环相扣，图表直觉强，附录证明与工程细节完备。
- 价值: ⭐⭐⭐⭐⭐ 几乎零额外开销、几行代码即可接入现有 GRPO/RLVR 框架，对算力高度受限于 rollout 的推理与智能体后训练具有极高实用价值。

<!-- RELATED:START -->

<div class="related-papers" markdown="1">

## 相关论文

- [\[ICLR 2027\] Beyond Scripted Search: Sample-Efficient Reward Discovery via Agentic Black-box Optimization](beyond_scripted_search_sample-efficient_reward_discovery_via_agentic_black-box_o.md)
- [\[ICLR 2026\] Sample-efficient and Scalable Exploration in Continuous-Time RL](../../ICLR2026/reinforcement_learning/sample-efficient_and_scalable_exploration_in_continuous-time_rl.md)
- [\[ICLR 2027\] ISO: An RLVR-Native Optimization Stack](iso_an_rlvr-native_optimization_stack.md)
- [\[ICLR 2027\] A Finite-Sample Analysis of Quantile Temporal-Difference Learning](a_finite-sample_analysis_of_quantile_temporal-difference_learning.md)
- [\[ICLR 2026\] PROS: Towards Compute-Efficient RLVR via Rollout Prefix Reuse](../../ICLR2026/reinforcement_learning/pros_towards_compute-efficient_rlvr_via_rollout_prefix_reuse.md)

</div>

<!-- RELATED:END -->
