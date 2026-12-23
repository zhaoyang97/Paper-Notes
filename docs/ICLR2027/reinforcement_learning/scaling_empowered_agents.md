---
title: >-
  [论文解读] Scaling Empowered Agents
description: >-
  [ICLR 2027][强化学习][赋能最大化] 本文提出可扩展的在线赋能最大化算法 SEE，通过把基于互信息的无监督技能学习转化为状态级闭环赋能下界估计器，并用双策略切换训练将赋能最大化扩展到高维连续控制与开放式离散环境 Craftax-Classic，无外部奖励即涌现出资源采集、建造房屋、制作工具与避敌求生等行为。
tags:
  - "ICLR 2027"
  - "强化学习"
  - "赋能最大化"
  - "无监督技能发现"
  - "互信息"
  - "内在动机"
---

[![在线阅读](https://img.shields.io/badge/%E5%9C%A8%E7%BA%BF%E9%98%85%E8%AF%BB-papernotes.org-1f6feb?style=flat-square&logo=readthedocs&logoColor=white)](https://papernotes.org/ICLR2027/reinforcement_learning/scaling_empowered_agents/)  
📖 在 [papernotes.org](https://papernotes.org/ICLR2027/reinforcement_learning/scaling_empowered_agents/) 阅读本文：支持目录导航、公式/图表渲染与全站搜索。

# Scaling Empowered Agents

**会议**: ICLR 2027  
**arXiv**: [2610.13002](https://arxiv.org/abs/2610.13002)  
**OpenReview**: [https://openreview.net/forum?id=xfUuHllNd9](https://openreview.net/forum?id=xfUuHllNd9)  
**代码**: [https://empowerment-geometry.github.io/scaling-empowerment/](https://empowerment-geometry.github.io/scaling-empowerment/)  
**领域**: 强化学习  
**关键词**: 赋能最大化, 无监督技能发现, 互信息, 内在动机, 强化学习  
**网页版**: [https://papernotes.org/ICLR2027/reinforcement_learning/scaling_empowered_agents/](https://papernotes.org/ICLR2027/reinforcement_learning/scaling_empowered_agents/)  

## 一句话总结
本文提出可扩展的在线赋能最大化算法 SEE，通过把基于互信息的无监督技能学习转化为状态级闭环赋能下界估计器，并用双策略切换训练将赋能最大化扩展到高维连续控制与开放式离散环境 Craftax-Classic，无外部奖励即涌现出资源采集、建造房屋、制作工具与避敌求生等行为。

## 研究背景与动机
赋能（Empowerment）是衡量智能体对未来环境主动控制能力的信息论指标，长期以来被视作解释因果建模、资源获取、稳态维持乃至儿童探索行为的统一数学原理。然而，尽管学界在理论上反复预言赋能最大化应在开放式“大世界”中涌现出环境改造、工具使用与生存等复杂智能，过去数十年的实证研究却几乎停留在表格型或极低维玩具环境中。无论是经典的 Blahut-Arimoto 精确求解，还是基于深度学习的 VIM 与 LatentGCE，在进入高维连续控制或大规模部分可观测离散环境时都会迅速失效。

造成这一扩展瓶颈的核心矛盾在于：潜在赋能（potential empowerment）要求智能体在所有可达状态上先解出最优控制信道容量，再驱动策略爬升到高赋能状态。以往方法普遍基于开环动作序列定义赋能，需要在高维动作序列空间上同时拟合动力学或逆向解码器并求解最优源分布，在高自由度任务中极易训练崩溃或缺乏足够覆盖。与此同时，现代无监督技能发现中的互信息技能学习（MISL，如 CSF、METRA）已经能在高维控制任务中稳定学出多样化技能，但它们只在固定初始状态分布下最大化有效赋能（effective empowerment），并不会训练智能体主动前往“拥有更多可选技能”的高赋能状态。

本文敏锐地抓住两者的桥梁：在闭环赋能定义下，一个状态的赋能本质上对应从该状态出发能够区分并执行的技能数量，因此 MISL 学到的技能价值函数天然给出该状态潜在赋能的变分下界。**核心 idea：提出两策略协同的在线算法 SEE（Skills Estimate Empowerment），用受限表示与两阶段切换采样训练闭环技能策略以局部探测并估计状态赋能下界，再将该估计作为内在奖励训练潜在赋能策略爬升赋能地形，从而把任意可扩展的技能学习方法转化为可扩展的赋能最大化算法。**

## 方法详解

### 整体框架
SEE 将无奖励受控马尔可夫过程中的赋能最大化拆解为内外两层相互促进的强化学习循环：外层的潜在赋能策略 $\pi_{\mathrm{pot}}$ 负责“积攒力量”，在回合前半段把智能体带到可控选项最丰富的状态 $s_0$；内层的有效赋能技能策略 $\pi_{\mathrm{eff}}(a \mid s, z; s_0)$ 负责“消耗力量”，在切换点 $s_0$ 随机采样技能向量 $z$ 并执行长时程闭环控制，以技能分类器的变分互信息下界估计 $s_0$ 的赋能值，再把平均技能价值反馈给 $\pi_{\mathrm{pot}}$ 作为逐状态内在奖励。

```mermaid
%%{init: {'flowchart': {'rankSpacing': 24, 'nodeSpacing': 28, 'padding': 6, 'wrappingWidth': 400}}}%%
flowchart TD
    A["环境重置与当前状态"] --> B["两阶段切换采样<br/>先运行潜在策略，再切换技能策略"]
    B --> C["双线性长时程技能分类器与信息瓶颈<br/>InfoNCE 区分几何步长未来状态"]
    C --> D["内层有效赋能学习与退火归一化奖励<br/>更新技能策略与技能价值函数"]
    D --> E["外层潜在赋能策略优化<br/>8 个随机技能均值作为内在奖励"]
    E -->|驱动智能体前往高赋能切换点| B
```

### 关键设计

**1. 两阶段切换采样：只在可达的高赋能区域按需探测技能**

在大规模状态空间中，不可能像表格型方法那样在所有状态上预先算出赋能场再做规划；而标准 MISL 只从环境重置点采样技能，无法覆盖远离起点的潜在高赋能区域。SEE 在每个数据采集回合中采用两阶段切换机制：先运行潜在赋能策略 $\pi_{\mathrm{pot}}$ 执行 $M$ 步（连续环境与 Craftax 均为 100 步）到达切换状态 $s_0$，再从单位球面均匀先验 $p(z)=\mathrm{Unif}(\mathbb{S}^{d-1})$ 中抽取固定技能 $z$，执行技能策略 $\pi_{\mathrm{eff}}(a \mid s, z; s_0)$ 持续 $T-M$ 步（连续环境 300 步，Craftax 900 步）。

这种切换把技能策略变成了赋能地形的“局部探针”：技能只在 $\pi_{\mathrm{pot}}$ 实际访问的边界区域学习，既避免了在无意义状态上浪费样本，又保证随着 $\pi_{\mathrm{pot}}$ 探索到更有价值的状态（如靠近球、积木或收集到木头），技能策略能及时在新的落脚点上量化并放大可用选项。

**2. 双线性长时程技能分类器与信息瓶颈：防止高维连续空间中的互信息作弊与过拟合**

为了把闭环有效赋能 $\mathcal{E}_{\mathrm{eff}}(\pi, s_0) = I^\pi(Z; S_+ \mid S_0 = s_0)$ 扩展到长时程控制，SEE 基于对比后继特征（CSF）构建技能分类器，但不再只看单步转移，而是按几何分布 $\Delta \sim \mathrm{Geom}(1-\gamma)$ 采样折扣未来状态 $s_+$，并用双线性表示差值参数化分类器对数几率：

$$f_\phi(s, s_+, z) = \frac{1}{\tau} z^\top \bigl(\phi(s_+) - \phi(s)\bigr)$$

其中温度 $\tau=0.1$，以 InfoNCE 损失训练。相比直接拼接状态对的通用 MLP 解码器，表示差值形式强制不同技能在潜在空间中产生持续、线性的位移分离，避免策略钻分类器敏感区域的空子。

同时，连续空间中的无约束互信息可以因微小抖动而趋近无穷大。SEE 引入两项关键正则：一是在连续环境中训练分类器时对输入状态独立注入高斯噪声（策略与评论家训练不加噪），形成信息瓶颈，迫使技能产生超过噪声尺度的实质状态变化；二是限定赋能上下文自由度，只把关心变量送入分类器（如 AntSoccer 只看球坐标、BuilderBench 看三块积木坐标、Craftax 只看 12 维物品栏，避免智能体为了“控制血量”去故意掉血），而策略和评论家仍接收完整观测。此外，针对上下文过拟合问题，SEE 在连续环境中默认采用在轨迹内随机采样的联合互信息（Joint MI）分类器，在 Craftax 中则从复制的切换状态分叉采样多条新鲜技能轨迹，以无偏估计条件互信息（CMI）。

**3. 内层有效赋能学习与退火归一化奖励：兼顾前期探索与后期严格下界**

理论上，将技能奖励设为归一化后的分类器对数似然比，其折扣累积价值函数的期望才是有效赋能的严格变分下界。然而 MISL 实践表明，归一化项（对数配分函数）具有与技能无关的“反探索”效应，训练初期直接开启会导致策略停滞。SEE 为此设计了带退火权重 $\lambda$ 的技能内在奖励：

$$r_{\mathrm{eff}}(s, a, s'; s_0, z) = f_\phi(s_0, s', z) - \lambda \log \frac{1}{K}\left(e^{f_\phi(s_0, s', z)} + \sum_{j=1}^{K-1} e^{f_\phi(s_0, s', z_j)}\right)$$

其中 $K=1024$ 个负样本技能从均匀球面先验独立采样。训练前 30% 步数保持 $\lambda=0$ 以充分探索，随后在 30% 到 80% 步数间线性退火至 $\lambda=1$，最后 20% 固定为 1，确保收敛时技能价值函数 $Q_{\mathrm{eff}}$ 真正对应赋能下界。

由于技能策略与评论家同时依赖当前状态、切换起始状态和技能 $(s, s_0, z)$，连续环境（SAC）下 SEE 引入事后经验重标记（HER），按几何分布向后重采样起始锚点 $s_0'$ 并按蒙特卡洛回报贪心重标记技能 $z'$ 以提升样本效率；在部分可观测的 Craftax-Classic 中，则采用带 512 维 LSTM 的 PQN 网络，并在每次技能切换时重置循环隐状态，让技能从干净记忆出发。

**4. 外层潜在赋能策略优化：以技能价值期望作为状态级赋能奖励**

内层技能价值函数一旦训练成型，任意状态 $s$ 的逐点潜在赋能下界即可通过把该状态当作切换起点、对均匀先验采样 $8$ 个技能求蒙特卡洛均值得到：

$$r_{\mathrm{pot}}(s) = \frac{1}{8} \sum_{k=1}^{8} Q_{\mathrm{eff}}(s, a_k; s, z_k), \qquad z_k \sim p(z),\; a_k \sim \pi_{\mathrm{eff}}(\cdot \mid s, z_k; s)$$

外层潜在赋能策略 $\pi_{\mathrm{pot}}(a \mid s)$ 及其评论家只需把 $r_{\mathrm{pot}}(s)$ 当作标准强化学习的状态奖励进行优化，即可学会主动寻找并停留在“可展开技能最丰富”的高赋能区域。此外，由于分类器必须紧跟当前策略分布才能保证变分下界紧致，SEE 将分类器回放缓冲区与演员-评论家缓冲区严格分离，使分类器仅在较小的近期经验池上更新。

### 损失函数 / 训练策略
- **分类器训练**：在近期独立缓冲区上使用 InfoNCE 损失更新编码器 $\phi$（$\tau=0.1$，批大小连续环境 256/1024、Craftax 4096）。
- **连续控制（Ant / AntSoccer / BuilderBench）**：采用 SAC，双 512 维 GELU+LayerNorm MLP 评论家，学习率 $3\times 10^{-4}$，折扣因子 $\gamma=0.99$，Ant/AntSoccer 训练 500M 步、BuilderBench 训练 100M 步；分类器高斯噪声标准差分别为 0.05、0.05、0.01。
- **开放式离散控制（Craftax-Classic）**：采用 GPU 加速的并行 Q 网络 PQN（512 维 FC + LayerNorm + ReLU + 512 维 LSTM），禁用 HER，采用 CMI 分叉采样（每活步额外 0.9 步分叉仿真），折扣因子 $\gamma=0.95$，总计 2B 活环境步（1B 步时已达 7-8 项成就），$\lambda$ 在 600M 至 1.6B 步线性退火。

## 实验关键数据

### 主实验
本文在 3 个高自由度连续控制任务（Ant、AntSoccer、BuilderBench）和 1 个大规模部分可观测开放式离散环境（Craftax-Classic）上评估 SEE，并对比两种深度学习赋能最大化基线 VIM 与 LatentGCE（由于连续环境不同方法的 MI 目标不可直接比大小，论文额外使用外部行为指标评估）。

| 环境 | 任务与赋能自由度 | 外部评估指标 | SEE（本文） | VIM | LatentGCE | 已有最优内在探索 |
|------|------------------|--------------|-------------|-----|-----------|------------------|
| Craftax-Classic | 1345 维观测，12 维物品栏赋能 | 单回合解锁成就数（共 22 项，1B 步） | **7–8** | — | — | ~5.5（Mohamed et al., 2026） |
| Ant | 42 维全状态赋能 | 距场地中心距离 & 空间覆盖 | 稳定到达中心并近满覆盖 576 格 | 训练不稳定、几乎静止 | 几乎静止，未达中心 | — |
| AntSoccer | 2 维足球 $(x,y)$ 赋能 | 距球距离 & 球覆盖格数（共 576 格） | 贴近球并向多方向带球/踢球（**539** 格） | 训练不稳定、几乎静止 | 不稳定靠近，常把球踢进低赋能角落 | — |
| BuilderBench | 9 维三积木位置赋能 | 夹爪距积木距离 & 推块位移 | 绕至积木后方并持续贴近，多方向推块 | 仅短暂扰动，结束时远离积木 | 仅短暂扰动，结束时远离积木 | — |

### 消融实验

| 配置 | 连续控制（Ant / AntSoccer / BuilderBench） | 开放式离散（Craftax-Classic） | 说明 |
|------|---------------------------------------------|-------------------------------|------|
| Full SEE（连续用 Joint MI，Craftax 用 CMI） | 全部稳定到达目标并高覆盖（AntSoccer 539 格） | 赋能估计稳步上升，解锁 7–8 项成就 | 完整方法，兼顾稳定性与下界语义 |
| w/o 两阶段切换（25% 潜在 / 75% 技能独立采样） | Ant 偏离中心，BuilderBench 远离积木，AntSoccer 偏离球 | 成就数显著下降 | 不切换无法在远离起点的高赋能区域学好技能 |
| 替换互信息形式（连续改 CMI / Craftax 改 Joint MI） | Ant 中 CMI 过拟合微小扰动、策略几乎不动；AntSoccer 位移变小 | Joint MI 出现赋能估计崩溃（尽管成就高） | 连续高维需 Joint MI 抗过拟合，离散需 CMI 防崩溃 |
| 替换双线性差值编码器为通用 Pair Decoder | AntSoccer 覆盖从 **539 降至 280 格**，球几乎不动 | 表现与稳定性下降 | 过强分类器导致策略过拟合敏感特征 |
| 固定奖励归一化（$\lambda=1$ 或 $\lambda=0$） | 连续环境对 $\lambda$ 退火不敏感 | $\lambda=1$ 成就大幅下降；$\lambda=0$ 达 **>9** 成就但失去下界性质 | 退火是离散环境中兼顾探索与合法赋能下界的关键 |

### 关键发现
- **两阶段切换与表示正则最关键**：去掉切换采样或把双线性表示差值换成通用 MLP 解码器，都会在 Ant 和 AntSoccer 上造成最严重的行为退化（AntSoccer 空间覆盖腰斩至 280/576 格），证明不能简单把现成 MISL 直接拿来做潜在赋能最大化。
- **“积攒力量”与“消耗力量”的清晰分工**：轨迹可视化显示，在所有环境中 $\pi_{\mathrm{pot}}$ 执行期间状态赋能估计单调上升（走到场地中心、贴近足球/积木、收集木材和工具），而在切换点后执行具体技能 $\pi_{\mathrm{eff}}$ 时，智能体把积攒的控制权转化为多样化结果（向四周跑散、把球踢飞、建造与挖矿），直观印证了潜在赋能与有效赋能的互补性。
- **无外部奖励涌现三类理论预言的智能行为**：在 Craftax-Classic 中，SEE 自发学会了（1）采集木材/树苗、搭建工作台并制作木剑/镐/熔炉等工具；（2）环境改造，在训练早期就学会用植物和工作台筑起“房屋”抵御夜间敌人；（3）主动躲避和击杀僵尸、骷髅以维持生存——且其行为远比单纯给每步存活奖励 $r=1$ 学到的策略丰富得多。

## 亮点与洞察
- **把赋能最大化优雅归约为“技能学习 + 外层爬坡”**：长期以来赋能被视作难以扩展的昂贵信道容量优化问题，本文清晰区分有效赋能与潜在赋能，并利用 MISL 价值函数天然作为闭环赋能下界的性质，直接复用 SAC/PQN 与 CSF 等成熟深度 RL 基础设施，首次在十亿步量级和开放式环境中跑通赋能最大化。
- **务实而深刻的高维赋能工程洞察**：论文没有停留在优雅的理论公式上，而是精准揭示了高维赋能落地必须跨过的四道暗礁——连续空间互信息无穷大（高斯噪声信息瓶颈）、无意义自由度作弊（受限赋能上下文）、分类器过拟合（双线性表示差值 + 独立近期缓冲区）、探索与下界冲突（$\lambda$ 线性退火），每一条都有清晰的消融佐证。
- **可迁移的“双策略探测”范式**：先用外层策略到达高价值切换点、再由内层条件策略做局部行为探测并反馈状态价值，这一范式不仅适用于赋能，也可迁移到分层强化学习的子目标发现、安全可恢复状态寻找以及开放式具身操作中的预抓取/预交互站位学习。

## 局限与展望
- **赋能结果高度依赖人为指定的感知自由度**：为了防止智能体去控制血量、饥饿度或无关关节抖动，本文需要人工为分类器挑选赋能变量（如物品栏、球坐标、积木位置）；如何在不依赖手工筛选特征的前提下让智能体自动学出“值得控制的世界表示”，仍是开放难题。
- **连续与离散环境的最佳配置尚未完全统一**：连续环境默认用 Joint MI + SAC + HER + 高斯噪声瓶颈，而 Craftax-Classic 需要 CMI 分叉仿真 + PQN + 禁用 HER + $\lambda$ 退火，其中 CMI 分叉还依赖模拟器状态复制能力，在真实机器人或不可重置环境中难以直接套用。
- **样本开销较大且 HER 引入偏差**：Craftax-Classic 需 1B–2B 环境步，连续环境需 100M–500M 步；同时作者坦承 HER 重标记会引入估计偏差并导致一定程度的技能坍塌。未来可探索更简洁的统一参数化、离线/世界模型辅助的赋能估计，以及与预训练表示结合以大幅降低样本复杂度。

## 相关工作与启发
- **vs VIM / LatentGCE**：VIM 通过逆向解码器变分优化开环动作序列赋能，LatentGCE 用线性高斯潜变量前向模型闭式求解开环赋能；两者在高维任务中均难以稳定扩展。SEE 转向闭环策略赋能，借助 MISL 技能价值函数避免显式优化高维动作序列源分布，在连续与开放式离散环境中全面胜出。
- **vs CSF / METRA / DIAYN（MISL 技能发现）**：传统 MISL 在固定初始状态下最大化技能与结果间的互信息（即有效赋能），不会主动寻找“高选项状态”；SEE 以 CSF 的双线性表示差值分类器为内层引擎，通过两阶段切换与外层潜在策略将其升格为真正的潜在赋能最大化算法。
- **vs VIC（Variational Intrinsic Control）**：VIC 早已在理论上提出闭环赋能与交替优化下界的思想，但仅在简单任务中验证；本文明确承接 VIC 的理论框架，核心突破在于提供了一套能在高自由度连续控制和 Craftax 级开放世界中稳定工作的可扩展实践配方。

## 评分
- 新颖性: ⭐⭐⭐⭐☆ 概念桥梁清晰，将现代 MISL 转化为闭环潜在赋能最大化的双策略配方简洁有力，理论虽承接 VIC 但工程与算法拼图极具原创性。
- 实验充分度: ⭐⭐⭐⭐⭐ 覆盖高自由度连续移动、机械臂操作与开放式离散 Craftax，基线复现扎实，关键设计与超参消融完整且坦诚。
- 写作质量: ⭐⭐⭐⭐⭐ 概念辨析（潜在 vs 有效赋能、开环 vs 闭环）极为清晰，直觉与图表配合得当，附录实现细节详尽。
- 价值: ⭐⭐⭐⭐⭐ 首次在“大世界”尺度上给出赋能最大化涌现建造、工具使用与生存行为的扎实实证，为内在动机与开放式智能体研究提供了重要基线与代码基础。

<!-- RELATED:START -->

<div class="related-papers" markdown="1">

## 相关论文

- [\[ICLR 2027\] PlatoLTL: Scaling LTL-Guided Multi-Task RL](platoltl_scaling_ltl-guided_multi-task_rl.md)
- [\[ICLR 2026\] ComputerRL: Scaling End-to-End Online Reinforcement Learning for Computer Use Agents](../../ICLR2026/reinforcement_learning/computerrl_scaling_end-to-end_online_reinforcement_learning_for_computer_use_age.md)
- [\[ICLR 2027\] GROW: Aligning GRPO with State-Action Modeling for Open-World VLM Agents](grow_aligning_grpo_with_state-action_modeling_for_open-world_vlm_agents.md)
- [\[NeurIPS 2025\] Reinforcement Learning Teachers of Test Time Scaling](../../NeurIPS2025/reinforcement_learning/reinforcement_learning_teachers_of_test_time_scaling.md)
- [\[ICLR 2026\] The State of Reinforcement Finetuning for Transformer-based Agents](../../ICLR2026/reinforcement_learning/the_state_of_reinforcement_finetuning_for_transformer-based_agents.md)

</div>

<!-- RELATED:END -->
