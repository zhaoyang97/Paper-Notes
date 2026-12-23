---
title: >-
  [论文解读] Three Steps at a Time: Learning Representations from Action Sequences in Contrastive RL
description: >-
  [ICLR 2027][强化学习][对比强化学习] 本文将对比强化学习（CRL）的 Critic 输入与 Actor 输出从单步原子动作扩展为长度为 $H$ 的动作块（默认 $H=3$），在不改变轨迹采样和损失结构的前提下，在离线 OGBench 操作任务与在线 JaxGCRL 基准上分别取得 +31.7% 和 +93.1% 的平均成功率提升，并揭示动作块通过提供更多未来目标互信息直接改善了 Critic 表示质量。
tags:
  - "ICLR 2027"
  - "强化学习"
  - "对比强化学习"
  - "动作分块"
  - "表示学习"
  - "目标条件强化学习"
  - "自监督强化学习"
---

[![在线阅读](https://img.shields.io/badge/%E5%9C%A8%E7%BA%BF%E9%98%85%E8%AF%BB-papernotes.org-1f6feb?style=flat-square&logo=readthedocs&logoColor=white)](https://papernotes.org/ICLR2027/reinforcement_learning/three_steps_at_a_time_learning_representations_from_action_sequences_in_contrast/)  
📖 在 [papernotes.org](https://papernotes.org/ICLR2027/reinforcement_learning/three_steps_at_a_time_learning_representations_from_action_sequences_in_contrast/) 阅读本文：支持目录导航、公式/图表渲染与全站搜索。

# Three Steps at a Time: Learning Representations from Action Sequences in Contrastive RL

**会议**: ICLR 2027  
**arXiv**: [2608.30640](https://arxiv.org/abs/2608.30640)  
**OpenReview**: [https://openreview.net/forum?id=hR6UurFESW](https://openreview.net/forum?id=hR6UurFESW)  
**代码**: [https://github.com/M-Korniak/action-chunked-contrastive-rl](https://github.com/M-Korniak/action-chunked-contrastive-rl)  
**领域**: 强化学习  
**关键词**: 对比强化学习, 动作分块, 表示学习, 目标条件强化学习, 自监督强化学习  
**网页版**: [https://papernotes.org/ICLR2027/reinforcement_learning/three_steps_at_a_time_learning_representations_from_action_sequences_in_contrast/](https://papernotes.org/ICLR2027/reinforcement_learning/three_steps_at_a_time_learning_representations_from_action_sequences_in_contrast/)  

## 一句话总结
本文将对比强化学习（CRL）的 Critic 输入与 Actor 输出从单步原子动作扩展为长度为 $H$ 的动作块（默认 $H=3$），在不改变轨迹采样和损失结构的前提下，在离线 OGBench 操作任务与在线 JaxGCRL 基准上分别取得 +31.7% 和 +93.1% 的平均成功率提升，并揭示动作块通过提供更多未来目标互信息直接改善了 Critic 表示质量。

## 研究背景与动机
自监督强化学习无需人工奖励即可从无标签交互轨迹中学习多样化技能，其中对比强化学习（Contrastive RL, CRL）是代表性范式：它通过区分「从当前状态出发、执行单个动作后未来实际访问到的状态」与「随机负样本状态」，将目标条件价值估计转化为对比表示学习问题。然而，现有 CRL 始终在单步原子动作的粒度上建模状态-动作表示。在连续控制或带噪声的次优数据集中，单个原子动作往往对长期未来目标的指向性极弱，导致 Critic 很难从动作维度提取出足够的判别信息。

与此同时，动作分块（Action Chunking, AC）——即让策略与价值函数直接处理连续 $H$ 步动作序列——已在模仿学习和基于时序差分（TD）的强化学习中取得显著成功。先前工作通常用三条机制解释其收益：拟合非马尔可夫演示、传播无偏多步回报、以及在执行/探索阶段保持时间一致性。但 CRL 本身是蒙特卡洛式的对比目标，并不依赖 TD 引导（bootstrapping），且在离线数据中不存在在线探索，因此动作分块在 CRL 中是否同样有效、以及背后的真正机理是否与 TD 方法一致，仍是悬而未决的问题。

本文系统性地在离线与在线基准上检验动作分块与 CRL 的结合，并设计解耦诊断实验剔除上述三条传统解释。**核心 idea：将 CRL 的对比 Critic 和 Actor 改为以连续 $H$ 步动作块为条件（CRL + AC），利用动作序列相对于单步动作携带更高未来目标互信息的特性，直接增强 Critic 的表征判别力，并与网络深度扩展和噪声数据场景形成正向协同。**

## 方法详解

### 整体框架
CRL + AC 对标准 CRL 的改动极小：经验回放池仍按原方式存储原始轨迹，仅在采样阶段将从状态 $s$ 出发的连续 $H$ 步动作拼接为展平的动作块 $a_{1:H} \in \mathcal{A}^H$，同时按几何分布从同一轨迹的未来状态中独立采样正样本目标 $g^+$（不必恰好落在第 $H$ 步）。随后，状态-动作编码器与目标编码器通过对比损失训练表示，Actor 直接输出完整动作块以最大化 Critic 打分，并在推理期按可配置的重规划间隔 $H_{\text{exec}} \le H$ 执行，或在极长动作块下借助 DQC 进行视野解耦蒸馏。

```mermaid
%%{init: {'flowchart': {'rankSpacing': 24, 'nodeSpacing': 28, 'padding': 6, 'wrappingWidth': 400}}}%%
flowchart TD
    A["轨迹回放池采样<br/>状态 s、连续 H 步动作块、几何采样未来目标"] --> B["动作块对比 Critic<br/>编码状态-动作块与目标并做对比判别"]
    B --> C["提取方式无关的块级策略<br/>Actor 输出 H 步动作块以最大化 Critic 得分"]
    C --> D["可调重规划执行与 DQC 视野解耦<br/>按 H_exec 执行或向短视野 Critic 蒸馏"]
    D --> E["环境交互 / 离线与在线目标达成评估"]
```

### 关键设计

**1. 动作块对比 Critic：用多步动作序列增强状态-动作表示对目标的互信息**

在标准 CRL 中，状态-动作编码器只接收当前状态与单步原子动作，当数据含噪声或单个动作对长期轨迹影响微弱时，正负未来目标的区分几乎完全依赖状态本身，动作维度的梯度信号很弱。CRL + AC 将状态-动作编码器的输入替换为展平后的 $H$ 步动作序列，其余 MLP 主干和目标编码器均保持不变，使 Critic 的打分函数变为：

$$f(s, a_{1:H}, g) = \phi(s, a_{1:H})^\top \psi(g)$$

关键在于正样本目标 $g^+$ 仍然沿整个未来轨迹按几何分布采样，与动作块长度 $H$ 解耦，这保证对比目标依然估计折扣后继测度而非局限于 $H$ 步后的瞬时状态。由数据处理不等式可知，动作块与未来目标之间的互信息满足 $I(s, a_{1:H}; g) \ge I(s, a; g)$，因此 Critic 能获得更锐利的目标判别信号；验证集分类准确率也随 $H$ 单调上升（直至超大 $H=50$ 出现过拟合）。

**2. 提取方式无关的块级策略：在任意策略提取器上直接优化动作块得分**

既然 Critic 已经评估整个动作块到达目标的对数概率比，Actor 只需将输出维度扩展为展平的 $H$ 步动作序列，并用与标准 CRL 相同的策略改进目标最大化 Critic 打分：

$$\mathcal{L}(\pi) = -\mathbb{E}_{s, g \sim p^\beta(g),\, a_{1:H} \sim \pi(\cdot \mid s, g)}\big[f(s, a_{1:H}, g)\big]$$

由于改动仅限于 Critic 输入和 Actor 输出接口，CRL + AC 对具体策略提取机制完全透明：离线场景中可直接与流匹配策略和 Flow Q-Learning（FQL）结合，通过系数 $\alpha$ 平衡 Q 值提升与行为克隆正则；在线场景中则沿用 DDPG 风格策略并配合熵正则化，同时将目标熵按动作块维度等比例缩放，以保持高维动作空间下的探索强度一致。

**3. 可调重规划执行与 DQC 视野解耦：兼顾执行灵活性并打破长块策略提取瓶颈**

推理阶段，策略每预测一个长度为 $H$ 的动作块，只需执行前 $H_{\text{exec}} \le H$ 步即可重新查询策略：$H_{\text{exec}} = H$ 对应完全开环执行（主实验默认设置），而 $H_{\text{exec}} = 1$ 对应每步闭环重规划。更重要的是，作者发现随着 $H$ 增大（如 $H=30, 50$），Critic 的表示准确率持续上升，但直接提取的策略成功率却崩塌至接近 0%，瓶颈在于让 Actor 拟合高维长动作块分布过于困难。

为此，本文引入 Decoupled Q-Chunking（DQC）将高信息量的长块 Critic 蒸馏到短视野状态-动作编码器 $\phi'(s, a_{1:H_\pi})$（共享目标编码器 $\psi$ 并对教师 Critic 施加停止梯度）：

$$\mathcal{L}_\kappa(\phi') = \mathbb{E}\Big[\ell_\kappa\Big(\texttt{sg}\big[\phi(s, a_{1:H})^\top \psi(g)\big] - \phi'(s, a_{1:H_\pi})^\top \texttt{sg}\big[\psi(g)\big]\Big)\Big]$$

该机制发挥双重作用：当 $H_\pi = 1$（$\kappa=0.95$）时，蒸馏出的单步策略无法利用非马尔可夫建模、多步回报或开环执行，却仍显著胜过标准 CRL，从而证明了纯粹的表征收益；当 $H_\pi = 5$（$\kappa=0.9$）时，它能将 $H=30, 50$ 处崩塌的策略成功率从约 0% 恢复至约 50%，证实长块失效源于策略提取而非 Critic 退化。

### 损失函数 / 训练策略
离线 OGBench 实验采用 Sigmoid 二元交叉熵（Sigmoid BCE）对比损失与点积能量函数，折扣因子 $\gamma=0.95$（经消融优于默认 $0.99$），批大小 1024，6 层 512 宽 MLP（带 LayerNorm），学习率 $3\times 10^{-4}$，训练 100 万步，使用 10 步流匹配 FQL 提取策略，按环境从 $\{1, 3, 10\}$ 选取最优 $\alpha$，每组 3 个随机种子。在线 JaxGCRL 实验采用 InfoNCE 对比损失与 $L_2$ 能量函数（logsumexp 惩罚 0.1），$\gamma=0.99$，批大小 256，512 并行环境，2 层 256 宽网络（表示维度 64），训练 6000 万步，使用 DDPG 风格策略与维度缩放目标熵，每组 5 个随机种子。所有聚合统计与 95% 置信区间均使用 RLiable 分层自助法计算。

## 实验关键数据

### 主实验
在 21 个离线 OGBench 状态观测环境（18 个操作环境 + 3 个 AntMaze 探索环境）与 11 个在线 JaxGCRL 运动/导航环境上，固定短动作块 $H=3$、开环执行（$H_{\text{exec}}=3$）的 CRL + AC 相对标准 CRL 取得全面提升，且在干净 play 数据上无性能退化：

| 基准 / 任务组 | 指标 | CRL ($H=1$) | CRL + AC ($H=3$) | 相对提升 / 对比说明 |
|---|---|---|---|---|
| OGBench 操作任务总汇（18 环境，90 任务） | 聚合成功率 | 基准 | **CRL + AC** | **+31.7%** 相对提升 |
| OGBench 次优数据总汇（noisy + explore，12 环境） | 聚合成功率 | 基准 | **CRL + AC** | **+69.4%** 相对提升 |
| Cube (play avg.) | 成功率 (%) | **29 ± 2** | **28 ± 1** | 95% CI 内持平（GCBC 2, GCIQL 28） |
| Cube (noisy avg.) | 成功率 (%) | **24 ± 1** | **26 ± 1** | `cube-double-noisy`: 10±1 → **25±3** |
| Puzzle (play avg.) | 成功率 (%) | **29 ± 4** | **28 ± 4** | 95% CI 内持平（GCIQL 37, GCIVL 9） |
| Puzzle (noisy avg.) | 成功率 (%) | 9 ± 3 | **34 ± 2** | +278%（`puzzle-4x4-noisy`: 1±1 → **42±3**） |
| Scene (avg.) | 成功率 (%) | 24 ± 7 | **44 ± 6** | +83%（`scene-play`: 33±9 → **54±2**；`scene-noisy`: 17±4 → **30±3**） |
| AntMaze (explore avg.) | 成功率 (%) | **8 ± 2** | **9 ± 4** | `antmaze-teleport-explore`: 19±3 → **25±3** |
| JaxGCRL 在线运动与导航（11 环境，5 种子） | 聚合成功率 / Time-at-Goal | 基准 | **CRL + AC** | 成功率 **+93.1%**；Time-at-Goal **+111.2%** |

### 消融实验

| 消融 / 诊断维度 | 配置 | 关键指标结果 | 核心结论 |
|---|---|---|---|
| Critic 信息量（`cube-single-noisy`，$\sigma=1.0$，$H_{\text{exec}}=1$） | $H=0$（仅状态） / $H=1$ / $H=30$ / $H=50$ | 验证分类准确率相对 $H=0$（~57%）：$H=1$ +4.5 pp，$H=30$ 峰值 **+9.5 pp**，$H=50$ 下降（过拟合） | 动作块相对单步动作将动作信息增益翻倍 |
| 长块崩塌诊断（同上环境，$H_{\text{exec}}=1$） | $H=5$ / $H=30, 50$ 直接提取 / $H=30, 50$ + DQC ($H_\pi=5$) | 成功率：$H=5$ 峰值 **~72%**；$H=30, 50$ 直接提取 **~0%**；DQC 蒸馏后恢复至 **~50%** | 长块失效来自策略提取瓶颈，而非 Critic 质量下降 |
| 纯表征收益剥离（3 个噪声离线数据集） | $H=5$ Critic → DQC 蒸馏为单步策略 ($H_\pi=1$) | 全程优于标准 CRL，相对提升 **~30%–100%** | 剔除全部传统解释后，Critic 表征增益依然显著 |
| 网络深度扩展（JaxGCRL：Humanoid、Ant Hardest Maze） | 深度 $\{2, 4, 8, 16\}$ 层，CRL vs CRL + AC ($H=3$) | 各深度均持平或超越 CRL；Ant Hardest Maze 上 **2 层** CRL + AC 媲美 **16 层** CRL | 动作块收益与模型容量叠加，计算效率大幅提升 |
| 重规划间隔（$H=3$） | 开环 ($H_{\text{exec}}=3$) vs 每步重规划 ($H_{\text{exec}}=1$) | 离线 OGBench 均约 +30%–32%（无显著差异）；在线 JaxGCRL 重规划跌至低于标准 CRL | 离线增益不依赖开环执行；在线与开环强耦合 |
| 动作噪声扫描（`cube-single-noisy`、`puzzle-3x3-noisy`） | 专家动作噪声 $\sigma$ 递增，$H \in \{3, 5\}$ | $\sigma \ge 0.3$ 时优势稳定扩大，最高噪声下相对提升达 **+100%** | 数据越嘈杂，多步动作块聚合意图的作用越强 |
| 泛化至其他自监督 RL（`cube-single-play-v0`） | TD-JEPA + AC ($H=3$) / Forward-Backward + AC ($H=3$) | 成功率分别提升 **~30%** 与 **~50%** | 动作分块对更广泛的自监督 RL 范式同样有效 |

### 关键发现
- **纯表征增益真实存在且可与传统机制叠加**：通过 DQC 将 $H=5$ 的块级 Critic 蒸馏为单步策略后，即使彻底失去非马尔可夫建模、多步回报与开环执行三项优势，仍能比标准 CRL 高出 30%–100%；而保留完整块级策略还能在此基础上进一步提升，说明表征收益与非马尔可夫建模相互叠加。
- **动作块长度存在「信息量上升 vs 提取变难」的权衡**：$H=3$ 在离线和在线基准上都是最稳健的默认选择（$H=5$ 次之，$H=10$ 在线常变弱）；$H$ 过大（30/50）虽让 Critic 验证准确率达到峰值，但高维动作分布导致策略提取崩塌，且 $H=50$ 伴随训练过拟合。
- **离线与在线对重规划的敏感度截然相反**：离线 OGBench 上每步重规划与开环执行平均表现相当，确认了离线收益并非来自开环提交；但在线 JaxGCRL 中一旦每步重规划，性能便显著低于标准 CRL，表明在线训练的探索与执行一致性机制与表征收益紧密交织。
- **噪声数据显著放大动作块优势**：在噪声扫描中，动作块带来的 Critic 准确率增量在各噪声等级上大致恒定，但最终任务成功率的相对差距却随噪声单调拉大，表明噪声环境下更准确的小幅动作排序改进能被策略优化显著放大。

## 亮点与洞察
- **极简改动撬动大幅收益且计算高效**：仅修改回放采样接口以及 Critic/Actor 的输入输出维度，就能在不改动主干架构和核心损失的前提下在离线/在线基准上实现 31.7%–93.1% 的成功率跃升，甚至让 2 层网络在 Ant Hardest Maze 上打平 16 层标准 CRL。
- **教科书式的机理剥离实验设计**：用 DQC 蒸馏出单步策略（$H_\pi=1$）来排除非马尔可夫、多步回报和开环执行三个混杂因子，再用状态-only Critic（$H=0$）作基线测量分类准确率增量，把「为什么有效」和「为什么大 $H$ 失效」两个问题讲得非常透彻。
- **可直接迁移的「长视野 Critic + 短视野策略」思路**：在连续控制或具身操作任务中，当需要利用长时序动作上下文学习更强表征、但又不愿让策略承担高维动作预测负担时，可以采用长块对比训练配合 DQC 蒸馏至短块执行。

## 局限与展望
- **动作块长度仍需人工固定**：虽然 $H=3$ 普遍有效，但不同任务甚至同一任务的不同状态最优时间尺度可能不同，论文尚未给出离线自动选择或按状态自适应调整 $H$ 的方法。
- **在线场景下的机理尚未完全解耦**：在线 JaxGCRL 中每步重规划会令性能大幅下滑，导致无法像离线那样把表征收益与开环执行/探索效应彻底分开；如何在享受块级 Critic 表征优势的同时恢复在线闭环反应性仍是开放问题。
- **实验限于状态观测与中等噪声机理未完全解释**：离线 OGBench 排除了视觉像素观测任务，仅在状态空间验证；此外，为何噪声增加会放大恒定的 Critic 准确率优势，目前缺乏定量理论解释，且动作块与历史状态/未来状态等其他时序上下文增强的对比也有待探索。

## 相关工作与启发
- **vs 标准 Contrastive RL (Eysenbach et al., 2022)**：两者共享蒙特卡洛几何采样与对比表示学习框架，但标准 CRL 仅以单步动作为条件，在噪声或长时域任务中动作信息稀薄；本文仅扩展到动作块即显著增强 Critic 表征并与深度扩展叠加。
- **vs Q-Chunking / DQC (Li et al., 2025; 2026)**：先前工作将动作分块用于 TD-based Q 学习，核心归因于无偏 $H$ 步回报传播与非马尔可夫拟合；本文证明在无 TD bootstrapping 的对比 RL 中动作分块依然强效，并把 DQC 巧妙复用为剥离表征增益和拯救长块策略提取的诊断工具。
- **vs 1000-Layer Self-Supervised RL (Wang et al., 2026)**：该工作通过大幅加深网络提升 CRL 能力；本文表明动作分块与网络深度正交且互补，在浅层网络上即可换取相当于数倍深度的性能收益。

## 评分
- 新颖性: ⭐⭐⭐⭐☆ 方法本身极为简洁，但发现了动作分块与对比 RL 之间的表征互信息协同机制，视角独到且有说服力。
- 实验充分度: ⭐⭐⭐⭐⭐ 覆盖 21 个离线 OGBench 与 11 个在线 JaxGCRL 环境，配合 DQC 剥离、信息量探测、深度缩放、噪声扫描与跨算法验证，统计严谨。
- 写作质量: ⭐⭐⭐⭐⭐ 问题提出、假设检验与消融逻辑层层递进，图表信息密度高，对负结果（大 $H$ 崩塌、在线重规划失效）交代坦诚。
- 价值: ⭐⭐⭐⭐⭐ 改动成本几乎为零却带来显著收益与算力节省，对自监督 RL 与具身策略表示学习具有直接的工程和研究启发。

<!-- RELATED:START -->

<div class="related-papers" markdown="1">

## 相关论文

- [\[ICLR 2027\] Outperforming 1000 Euclidean Layers With Hyperbolic Contrastive RL](outperforming_1000_euclidean_layers_with_hyperbolic_contrastive_rl.md)
- [\[ICLR 2027\] Taylor Representations for Model-Free RL in Networked MDPs](taylor_representations_for_model-free_rl_in_networked_mdps.md)
- [\[ICML 2026\] Laplacian Representations for Decision-Time Planning](../../ICML2026/reinforcement_learning/laplacian_representations_for_decision-time_planning.md)
- [\[ICLR 2027\] Privileged Likelihood is not Automatically Value: Three Checks for Token Credit in On-Policy Self-Distillation](privileged_likelihood_is_not_automatically_value_three_checks_for_token_credit_i.md)
- [\[ICLR 2027\] Learning Commute-Time-Preserving World Models for Planning](learning_commute-time-preserving_world_models_for_planning.md)

</div>

<!-- RELATED:END -->
