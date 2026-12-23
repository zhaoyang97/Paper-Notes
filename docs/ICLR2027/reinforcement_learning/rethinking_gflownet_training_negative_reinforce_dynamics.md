---
title: >-
  [论文解读] Rethinking GFlowNet Training: Negative Reinforce Dynamics
description: >-
  [ICLR 2027][强化学习][GFlowNet] 本文揭示了 GFlowNet 期望轨迹平衡损失全梯度中的 score 项具有反探索的「避错」效应，并通过将「GFlowNet-采样器」对抗博弈绑定为单策略更新，提出仅强化负残差（欠分配）轨迹的 Negative Reinforce Dynamics (NRD)，在不引入任何辅助网络或新超参数的前提下显著提升了分布拟合速度与稀疏奖励下的高回报发现能力。
tags:
  - "ICLR 2027"
  - "强化学习"
  - "GFlowNet"
  - "轨迹平衡"
  - "自适应探索"
  - "对抗博弈"
  - "负残差强化动力学"
---

[![在线阅读](https://img.shields.io/badge/%E5%9C%A8%E7%BA%BF%E9%98%85%E8%AF%BB-papernotes.org-1f6feb?style=flat-square&logo=readthedocs&logoColor=white)](https://papernotes.org/ICLR2027/reinforcement_learning/rethinking_gflownet_training_negative_reinforce_dynamics/)  
📖 在 [papernotes.org](https://papernotes.org/ICLR2027/reinforcement_learning/rethinking_gflownet_training_negative_reinforce_dynamics/) 阅读本文：支持目录导航、公式/图表渲染与全站搜索。

# Rethinking GFlowNet Training: Negative Reinforce Dynamics

**会议**: ICLR 2027  
**arXiv**: [2610.38994](https://arxiv.org/abs/2610.38994)  
**OpenReview**: [https://openreview.net/forum?id=srUgGtPvXf](https://openreview.net/forum?id=srUgGtPvXf)  
**领域**: 强化学习  
**关键词**: GFlowNet, 轨迹平衡, 自适应探索, 对抗博弈, 负残差强化动力学  
**网页版**: [https://papernotes.org/ICLR2027/reinforcement_learning/rethinking_gflownet_training_negative_reinforce_dynamics/](https://papernotes.org/ICLR2027/reinforcement_learning/rethinking_gflownet_training_negative_reinforce_dynamics/)  

## 一句话总结
本文揭示了 GFlowNet 期望轨迹平衡损失全梯度中的 score 项具有反探索的「避错」效应，并通过将「GFlowNet-采样器」对抗博弈绑定为单策略更新，提出仅强化负残差（欠分配）轨迹的 Negative Reinforce Dynamics (NRD)，在不引入任何辅助网络或新超参数的前提下显著提升了分布拟合速度与稀疏奖励下的高回报发现能力。

## 研究背景与动机
生成流网络（GFlowNet）通过在有向无环状态图上学习随机前向策略，按与非负奖励成正比的概率生成离散结构对象，已在生物序列设计、贝叶斯结构学习与大语言模型后训练中得到广泛应用。训练 GFlowNet 的标准范式是最小化轨迹平衡（Trajectory Balance, TB）条件在采样分布下的期望平方对数残差损失。然而，平衡条件只有在轨迹被实际访问到时才能得到修正；在有限训练预算下，若策略长期未能覆盖某些高奖励区域，平衡误差就会一直残留。因此，实际训练往往依赖 $\varepsilon$-greedy 噪声，或额外训练辅助探索策略（如 ACE 的对抗采样器、SA-GFN 的新颖性兄弟策略、Adaptive Teacher 的误差驱动教师策略）来将采样引向未解决的误差区域。

这一现状背后隐藏着一个根本性的优化矛盾：尽管采样分布本身随策略参数自适应演化，标准 TB 训练却始终使用「半梯度（semi-gradient）」，在求导时将当前采样分布视为固定常数，从而主动丢弃了策略演化对采样分布的影响。若直接对期望损失求全梯度，根据 score-function 恒等式会多出一个 score 项；但在普通最小化下，这个 score 项会通过把概率质量移向低误差区域来「规避」高误差区域，导致期望损失下降却并未真正修正全局平衡违背。另一方面，如果为了获得面向高误差区域的自适应探索而显式引入第二个采样器或教师模型，又会带来翻倍的策略维护开销与额外的奖励权重、分配阈值等超参数。

本文的切入角度是重新审视全梯度中被丢弃的 score 项：把单策略全梯度看作「GFlowNet 与解耦采样器共同最小化期望损失」这一合作双人博弈在参数绑定后的特例，反过来就可以通过构造「GFlowNet 最小化误差、采样器最大化误差」的对抗双人博弈，再将两者参数重新绑定为单一策略，把 score 项从反探索信号转化为有益的探索信号。进一步地，作者指出直接翻转 score 项符号会因平方损失抹除残差方向而放大过分配区域的误差，因此必须按残差符号做选择性过滤。**核心 idea：提出 Negative Reinforce Dynamics (NRD)，在标准 TB 半梯度更新之上仅对负残差（欠分配）轨迹叠加一个截断梯度的 score 修正项，以零额外参数和零新增超参数实现单策略自适应探索。**

## 方法详解

### 整体框架
NRD 的设计沿着「梯度分解 $\rightarrow$ 双人对抗博弈重构 $\rightarrow$ 残差符号过滤 $\rightarrow$ 参数绑定单策略更新」的逻辑展开。训练时无需维护任何辅助探索策略：每一步仅用当前采样策略 $Q_\theta$ 采样一批完整轨迹，计算每条轨迹的 TB 对数残差与平方损失，一方面沿标准 TB 半梯度修正平衡误差，另一方面仅筛出负残差（欠分配）轨迹计算 score 梯度修正项，将两项合成为最终的单策略参数更新。

```mermaid
%%{init: {'flowchart': {'rankSpacing': 24, 'nodeSpacing': 28, 'padding': 6, 'wrappingWidth': 400}}}%%
flowchart TD
    A["当前策略 Q_θ 采样轨迹 τ → x"] --> B["期望损失梯度分解与双人博弈映射<br/>区分半梯度纠错与 score 项采样偏移"]
    B --> C["负残差门控的对抗采样机制<br/>仅对 δ_θ(τ) < 0 的欠分配轨迹施加正向 score 压力"]
    C --> D["参数绑定单策略更新 (NRD)<br/>TB 半梯度 + 负残差 score 修正项"]
    D --> E["更新前向策略 P_F、后向策略 P_B 与归一化项 Z"]
```

### 关键设计

**1. 期望损失梯度分解与双人博弈映射：揭示 score 项的探索潜力并建立单双策略桥梁**

标准 GFlowNet 训练最小化采样分布 $Q_\theta$ 下的期望 TB 损失 $\mathbb{E}_{\tau \sim Q_\theta}[L_\theta(\tau)]$，其中对数残差为 $\delta_\theta(\tau) = \log \frac{Z_\theta P_F^\theta(\tau)}{R(x)P_B^\theta(\tau \mid x)}$，单轨迹损失为 $L_\theta(\tau)=\delta_\theta(\tau)^2$。利用 score-function 恒等式对全梯度做精确分解，可以得到两类截然不同的动力学：

$$\nabla_\theta \mathbb{E}_{\tau \sim Q_\theta}[L_\theta(\tau)] = \underbrace{\mathbb{E}_{Q_\theta}[\nabla_\theta L_\theta(\tau)]}_{\text{半梯度（纠错）}} + \underbrace{\mathbb{E}_{Q_\theta}[L_\theta(\tau)\nabla_\theta \log Q_\theta(\tau)]}_{\text{score 项（采样偏移）}}$$

其中第一项即标准 TB 半梯度（在严格 on-policy 条件下等价于最小化前向轨迹分布与目标轨迹分布之间反向 KL 散度的两倍），负责在已观测轨迹上压缩残差；第二项则在普通梯度下降中将采样概率推离高误差区域，造成「避错」而非「纠错」。作者发现，如果把 GFlowNet 参数 $\theta$ 与采样器参数 $\phi$ 拆开，让双方共同最小化期望损失 $\min_{\theta,\phi}\mathbb{E}_{\tau\sim Q_\phi}[L_\theta(\tau)]$，再令 $\phi=\theta$ 绑定参数，恰好精确还原上述全梯度。由此自然得到反向构造：将合作博弈改为对抗博弈 $\min_\theta \max_\phi \mathbb{E}_{\tau\sim Q_\phi}[L_\theta(\tau)]$，使采样器主动寻找高误差轨迹；若直接绑定 $\phi=\theta$，则得到 Naive NRD，即在半梯度下降方向上加上正向的 score 项 $+\mathbb{E}_{Q_\theta}[L_\theta(\tau)\nabla_\theta \log Q_\theta(\tau)]$。

**2. 负残差门控的对抗采样机制：消除过分配正反馈循环与虚假驻点**

将对抗双人博弈直接绑定为 Naive NRD 会引发严重的不一致性：一旦采样策略与被评估的前向策略共享参数，增大一条轨迹的采样概率就同时增大了它的前向概率 $P_F^\theta(\tau)$。对于负残差轨迹（$\delta_\theta(\tau) < 0$，即 $Z_\theta P_F^\theta(\tau) < R(x)P_B^\theta(\tau \mid x)$），当前前向策略给该轨迹分配了过少的概率质量（欠分配），施加正向 score 压力既能暴露该区域，又恰好朝平衡点方向增加质量；但对于正残差轨迹（$\delta_\theta(\tau) > 0$，过分配），正向 score 压力会进一步推高本就过高的前向概率，导致残差更大、吸引更多样本，形成自增强的过分配正反馈循环。平方损失 $\delta_\theta(\tau)^2$ 恰好抹去了这一方向信息，使 Naive NRD 产生不满足轨迹平衡的虚假内部不动点（论文在双轨迹模型中构造出 $p_1=1/4, p_2=3/4, \delta_1=3, \delta_2=-1$ 的显式反例）。

为保留对抗探索又阻断过分配反馈，作者定义负残差损失 $L_\theta^-(\tau) = L_\theta(\tau)\mathbf{1}\{\delta_\theta(\tau) < 0\}$，让对抗博弈中的采样器只最大化欠分配轨迹的误差贡献，而 GFlowNet 仍最小化完整的 TB 损失。这样一来，只有真正欠分配的高误差轨迹会获得与残差平方成正比的采样强化，而过分配轨迹完全不触发 score 项更新。

**3. 参数绑定单策略更新 (NRD)：零额外开销的收敛保证与加速动力学**

对经过负残差门控的双人动力学执行参数绑定 $\phi=\theta$，即得到最终的 Negative Reinforce Dynamics (NRD) 连续时间更新方程：

$$\dot{\theta}_{\mathrm{NRD}} = -\mathbb{E}_{Q_\theta}[\nabla_\theta L_\theta(\tau)] + \mathbb{E}_{Q_\theta}[L_\theta^-(\tau)\nabla_\theta \log Q_\theta(\tau)]$$

在理论性质上，NRD 在平衡点 $\theta^\star$ 附近的一阶线性化雅可比矩阵与标准 TB 完全相同（因为 $x \mapsto x^2\mathbf{1}\{x<0\}$ 在原点处函数值与一阶导数均为零），说明所有加速都来自远离平衡点时的非局部探索推进。在自由轨迹参数化与混合采样分布 $Q_\varepsilon = (1-\varepsilon)p + \varepsilon\mu$ 下，NRD 与 TB 拥有完全相同的唯一内部平衡点 $(p^\star, Z^\star)$，彻底消除了全梯度和 Naive NRD 的虚假不动点；在任意相同内部状态下，NRD 对轨迹对数比极差 $D(p, p^\star)=\max_i r_i - \min_i r_i$ 的瞬时收缩速率都不慢于 TB（$\dot{D}_{\mathrm{NRD}} \le \dot{D}_{\mathrm{TB}}$），在 on-policy 条件下保证全局收敛。进一步在正则一维指数族与快速归一化假设下，NRD 到达任意正 Jeffreys 散度阈值 $\epsilon$ 的首达时间严格小于 TB（$T_{\mathrm{NRD}}(\epsilon) < T_{\mathrm{TB}}(\epsilon)$），在双轨迹伯努利特例中两者首达时间差随初始偏差增大趋于无穷。

### 损失函数 / 训练策略
实现上，NRD 不修改 TB 残差定义，也不引入新超参数或辅助网络：在每步 mini-batch 更新中，将 $L_\theta^-(\tau)$ 视作截断梯度的权重（stop-gradient / detached），在标准 TB 半梯度损失上减去 $L_\theta^-(\tau)\log Q_\theta(\tau)$（等价于沿 $+\mathbb{E}[L_\theta^-(\tau)\nabla_\theta \log Q_\theta(\tau)]$ 方向更新策略参数）。当采样采用动作级 $\varepsilon$-greedy 混合策略 $Q_\varepsilon(a \mid s)=(1-\varepsilon)P_F(a \mid s)+\varepsilon U(a \mid s)$ 时，score 项可以精确对 $\log Q_\varepsilon$ 求导，也可以简化为对 $\log P_F$ 求导。在具体优化配置上，DiffusionGrid 使用 AdamW（策略学习率 $0.005$，归一化项学习率 $0.05$，weight decay $0.01$，$\varepsilon=0.1$，batch size $1024$）；HyperGrid 与结构化组合任务对矩阵参数使用 Muon、非矩阵参数使用 Adam 分支（10% 线性 warmup + 余弦退火，峰值学习率 $0.01$，$\log Z$ 固定 Adam 学习率 $0.1$）；多肽设计任务使用 AdamW（策略学习率 $0.05$，归一化项学习率 $0.1$，$\varepsilon=0.3$，batch size $4096$）。

## 实验关键数据

### 主实验
实验涵盖三类任务（4 个随机种子 39–42，单策略方法与双策略辅助方法按 GFlowNet 策略更新步数对齐预算）：一是多模态分布拟合（DiffusionGrid 上的 Rings / Moons / 8 Gaussians 与 $15\times 15$ HyperGrid），指标为估计终端总变差距离（Estimated TV，越低越好）；二是稀疏奖励多肽发现（19 种氨基酸、最大长度 10、搜索空间 $19^{10}\approx 6.1\times 10^{12}$，统计 GRAMPA 随机森林 oracle 预测活性概率 $\ge 0.95$ 的去重候选数，4 种子几何均值）；三是 8 个结构化组合发现任务（Bags、Knapsack128 与自回归序列，统计训练期间遇见的 Top-200 唯一对象平均对数奖励，越高越好）。

| 任务 / 指标 | NRD (本文) | TB | Linex(1) / CB | ACE | SA-GFN | Adaptive Teacher |
|---|---|---|---|---|---|---|
| Rings (Est. TV ↓) | **0.110** | 0.639 | 优于 TB 但逊于 NRD (见原文图 6) | 高于 NRD (见原文图 7) | 高于 NRD (见原文图 7) | 高于 NRD (见原文图 7) |
| Peptide Discovery (唯一合格序列数 ↑) | **11,637** | 111 | 953 / 107 | 2,674 | 81 | 218 |
| Bags18 (Top-200 log-R ↑) | **5.734 ± 0.008** | **5.748 ± 0.038** | — | 5.641 ± 0.049 | **5.726 ± 0.023** | **5.719 ± 0.070** |
| Bags24 (Top-200 log-R ↑) | **5.459 ± 0.020** | **5.468 ± 0.044** | — | 5.260 ± 0.075 | **5.395 ± 0.073** | **5.455 ± 0.077** |
| Knapsack128 (Top-200 log-R ↑) | **3.375 ± 0.093** | **3.219 ± 0.098** | — | **3.235 ± 0.070** | 3.137 ± 0.064 | 3.191 ± 0.081 |
| Binary32 (Top-200 log-R ↑) | 38.897 ± 0.073 | 38.483 ± 0.028 | — | **39.010 ± 0.497** | 38.488 ± 0.016 | **39.306 ± 0.292** |
| Seq24/V4 (Top-200 log-R ↑) | **31.667 ± 0.107** | 31.248 ± 0.040 | — | **32.105 ± 0.580** | 31.221 ± 0.037 | **31.582 ± 0.045** |
| Seq24/V6 (Top-200 log-R ↑) | **30.244 ± 0.199** | 29.781 ± 0.073 | — | **30.252 ± 0.265** | 29.781 ± 0.049 | **29.968 ± 0.020** |
| Seq32/V4 (Top-200 log-R ↑) | **40.751 ± 0.286** | 39.640 ± 0.048 | — | **42.011 ± 1.117** | 39.626 ± 0.083 | 39.865 ± 0.086 |
| Seq32/V6 (Top-200 log-R ↑) | **38.923 ± 0.577** | 37.504 ± 0.139 | — | **39.997 ± 0.913** | 37.537 ± 0.104 | 37.539 ± 0.130 |

注：原文未在正文中给出 Moons、8 Gaussians 和 HyperGrid 的完整数值表格，但图 6 与图 7 显示 NRD 在全部 4 个分布学习面板上均取得最低的最终均值 Estimated TV（在 8 Gaussians 上与 SA-GFN 存在种子方差重叠）。表 2 中加粗表示均值±1 标准差区间与该行最高均值区间重叠。

### 消融实验
附录 C 针对 score 修正项所采用的分布进行了系统消融：在动作级 $\varepsilon$-greedy 采样下，比较精确使用 $\nabla \log Q_\varepsilon$ 与近似使用 $\nabla \log P_F$ 在整个训练预算内的误差曲线面积相对缩减 $\Delta_{\mathrm{AUC}} = 100(1 - A_{Q_\varepsilon}/A_{P_F})$（正值表示 $Q_\varepsilon$ 累计误差更低；网格任务用 Estimated TV，结构化任务用子图流一致性代理指标 FCS）。

| 环境 | 指标 | $\varepsilon=0.1$ | $\varepsilon=0.3$ | $\varepsilon=0.5$ | $\varepsilon=0.8$ | 说明 |
|---|---|---|---|---|---|---|
| Rings | Est. TV | -11.14% | +2.50% | +3.88% | -22.96% | 中等噪声利好 $Q_\varepsilon$，极端噪声利好 $P_F$ |
| Moons | Est. TV | -34.92% | -2.14% | -6.13% | -10.25% | 全部噪声水平均偏向 $P_F$ |
| 8 Gaussians | Est. TV | -13.93% | +14.03% | +31.43% | +3.71% | $\varepsilon \ge 0.3$ 时 $Q_\varepsilon$ 瞬态收益明显 |
| HyperGrid | Est. TV | +6.30% | +11.40% | -1.86% | -0.20% | 低中噪声利好 $Q_\varepsilon$ |
| Bags18 / Bags24 | FCS | +1.44% / +0.87% | +5.89% / +8.67% | +14.12% / +10.89% | +20.75% / +15.24% | 噪声越大 $Q_\varepsilon$ 优势越显著 |
| Knapsack128 | FCS | -1.06% | -1.88% | +2.85% | +8.00% | 低噪声略偏 $P_F$，高噪声偏 $Q_\varepsilon$ |
| Binary32 | FCS | +42.26% | +45.50% | +32.66% | +7.60% | $Q_\varepsilon$ 取得全场最大瞬态误差降幅 |
| Seq32/V4 / Seq32/V6 | FCS | +23.08% / +16.71% | +33.09% / +25.06% | +25.95% / +21.83% | +8.60% / +6.41% | 序列任务全噪声水平稳定偏向 $Q_\varepsilon$ |

### 关键发现
- **单策略即可追平甚至超越双策略探索**：在全部 4 个分布拟合任务上，NRD 不仅大幅领先 TB、Linex(1) 和 CB（如 Rings 上 Est. TV 从 0.639 降至 0.110），而且在相同策略更新预算下取得低于 ACE、SA-GFN 和 Adaptive Teacher 的最终均值误差，在 Rings 和 Moons 上换算为墙钟时间（wall time）后优势依然在大部分共享时间段内保持。
- **稀疏奖励发现能力跃升显著，但非绝对支配**：在多肽发现任务中，NRD 发现的几何均值合格序列数（11,637）达到 TB（111）的约 $105\times$、ACE（2,674）的约 $4.35\times$，且种子间乘性方差小于 ACE；不过 ACE 在 4 个种子中的 1 个上超过 NRD，而在部分非二元自回归序列任务上 ACE 或 Adaptive Teacher 也能拿到更高的 Top-200 平均对数奖励。
- **score 分布选择存在任务依赖性**：在结构化组合任务的 32 个「环境×噪声」组合中，使用精确 $\nabla \log Q_\varepsilon$ 在 30 个组合上降低了累计 FCS 误差（最高降幅 45.50%）；而在连续网格任务中仅有 7/16 偏向 $Q_\varepsilon$（Moons 在所有噪声下均偏向 $P_F$），说明两种实现各有适用场景而非普遍占优。

## 亮点与洞察
- **把「病态项」翻转为「探索项」的视角极富启发性**：以往工作习惯将期望损失全梯度中的 score 项视为需要靠 stop-gradient 屏蔽掉的有害项；本文通过双人博弈参数绑定将其与对抗采样建立一一对应，证明只需翻转符号并做负残差门控，就能把原本的反探索项直接变成免费的自适应探索器。
- **精确捕捉平方损失丢失的方向信息**：从 Naive NRD 到 NRD 的关键跃迁只是一行指示函数 $\mathbf{1}\{\delta_\theta(\tau)<0\}$，但其背后是对「欠分配探索 vs. 过分配自激」非对称耦合机制的深刻洞察，既保证了平衡点附近一阶动力学不变，又在远离平衡点时提供可证明的严格首达时间加速。
- **极简可复用的即插即用更新规则**：NRD 不新增神经网络、不新增超参数，理论上可直接迁移到其他基于平衡条件（如 SubTB、DB、$f$-TB）的 GFlowNet 训练，甚至启发一般变分推断与强化学习中对自适应采样器 score 项的符号选择性利用。

## 局限与展望
- **理论分析仍基于理想化模型**：无虚假驻点、逐点极差收缩和首达时间优势的证明均建立在精确期望连续时间动力学、自由轨迹 logits 或一维指数族 + 快速归一化假设之上，尚未覆盖深度神经网络函数逼近、随机小批量梯度方差以及同时学习 $P_B$ 时的有限步收敛行为。
- **在部分组合优化任务上仍弱于专用辅助探索器**：在 Binary32 和四个非二元序列任务上，Adaptive Teacher 或 ACE 的 Top-200 均值对数奖励略高于 NRD（尽管方差也更大），且多肽任务仅衡量计算筛选模型（GRAMPA 随机森林）的命中广度，并未验证真实生物活性。
- **与非 TB 平衡损失及大规模场景的结合有待验证**：作者指出 NRD 原则上可叠加到其他平衡损失上，但本文仅在 TB 上做了完整分析与评测；未来可将其推广至 Detailed Balance / SubTB、结合异步回放缓冲区的 LLM 后训练，并探索根据任务特征自适应选择 $\nabla \log Q_\varepsilon$ 与 $\nabla \log P_F$ 的策略。

## 相关工作与启发
- **vs Linex(1) / $f$-TB / Contrastive Balance (单策略损失改进)**：这类方法通过改写残差惩罚形状（如非对称 zero-avoiding 损失）或配对消去归一化项 $Z$ 来改善探索与模式覆盖，仍停留在半梯度范式内；NRD 保留标准 TB 半梯度不变，而是从采样分布自身的 score 项引入显式定向探索压力，两者在设计维度上正交。
- **vs ACE / SA-GFN / Adaptive Teacher (辅助探索策略)**：这类方法显式训练第二个采样器、新颖性兄弟网络或误差驱动教师模型以引导主策略访问未覆盖区域，效果强但引入双倍策略开销与额外超参数；NRD 将双人对抗博弈折叠回单策略参数空间，在大幅降低实现与计算复杂度的同时保留了大部分自适应探索收益。

## 评分
- 新颖性: ⭐⭐⭐⭐⭐ 从期望损失全梯度 score 项出发，经由双人对抗博弈绑定导出负残差门控的 NRD，视角非常新颖且本质。
- 实验充分度: ⭐⭐⭐⭐☆ 覆盖多模态分布拟合、稀疏奖励多肽发现与 8 个结构化组合任务，并包含墙钟时间与 score 分布消融，唯独缺少非 TB 损失与更大规模（如 LLM 后训练）场景验证。
- 写作质量: ⭐⭐⭐⭐⭐ 问题动机、直觉图示、双轨迹反例与严谨证明层层递进，实验设定与统计口径披露透明克制。
- 价值: ⭐⭐⭐⭐⭐ 零额外参数、零新增超参数且实现仅需极小改动，对 GFlowNet 实际训练具有很高的直接实用价值。

<!-- RELATED:START -->

<div class="related-papers" markdown="1">

## 相关论文

- [\[ICML 2026\] Beyond the Proxy: Trajectory-Distilled Guidance for Offline GFlowNet Training](../../ICML2026/reinforcement_learning/beyond_the_proxy_trajectory-distilled_guidance_for_offline_gflownet_training.md)
- [\[ICLR 2027\] Defeating the Training-Inference Mismatch via FP16](defeating_the_training-inference_mismatch_via_fp16.md)
- [\[ICLR 2027\] Bilinear World Models: Learning Representations with Structured Dynamics for Efficient Control](bilinear_world_models_learning_representations_with_structured_dynamics_for_effi.md)
- [\[NeurIPS 2025\] EvoLM: In Search of Lost Language Model Training Dynamics](../../NeurIPS2025/reinforcement_learning/evolm_in_search_of_lost_language_model_training_dynamics.md)
- [\[ICLR 2026\] Masked Skill Token Training for Hierarchical Off-Dynamics Transfer](../../ICLR2026/reinforcement_learning/masked_skill_token_training_for_hierarchical_off-dynamics_transfer.md)

</div>

<!-- RELATED:END -->
