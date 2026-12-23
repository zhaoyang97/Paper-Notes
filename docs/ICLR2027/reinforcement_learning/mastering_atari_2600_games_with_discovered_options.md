---
title: >-
  [论文解读] Mastering Atari 2600 Games With Discovered Options
description: >-
  [ICLR 2027][强化学习][选项发现] 本文提出通用在线深度强化学习智能体 Wayfarer，通过将主体中心拉普拉斯表示学习、多头特征选项发现与扩展动作空间值学习耦合在同一单流经验闭环中，在 Atari 2600 高难探索基准上实现了单流无模型方法的 SOTA 表现，并在 Montezuma's Revenge 和 Private Eye 等长视野任务中取得大幅突破。
tags:
  - "ICLR 2027"
  - "强化学习"
  - "选项发现"
  - "拉普拉斯表示学习"
  - "层次化强化学习"
  - "稀疏奖励探索"
  - "Atari 2600"
---

[![在线阅读](https://img.shields.io/badge/%E5%9C%A8%E7%BA%BF%E9%98%85%E8%AF%BB-papernotes.org-1f6feb?style=flat-square&logo=readthedocs&logoColor=white)](https://papernotes.org/ICLR2027/reinforcement_learning/mastering_atari_2600_games_with_discovered_options/)  
📖 在 [papernotes.org](https://papernotes.org/ICLR2027/reinforcement_learning/mastering_atari_2600_games_with_discovered_options/) 阅读本文：支持目录导航、公式/图表渲染与全站搜索。

# Mastering Atari 2600 Games With Discovered Options

**会议**: ICLR 2027  
**arXiv**: [2610.03604](https://arxiv.org/abs/2610.03604)  
**OpenReview**: [https://openreview.net/forum?id=MUlcXzyThE](https://openreview.net/forum?id=MUlcXzyThE)  
**领域**: 强化学习  
**关键词**: 选项发现, 拉普拉斯表示学习, 层次化强化学习, 稀疏奖励探索, Atari 2600  
**网页版**: [https://papernotes.org/ICLR2027/reinforcement_learning/mastering_atari_2600_games_with_discovered_options/](https://papernotes.org/ICLR2027/reinforcement_learning/mastering_atari_2600_games_with_discovered_options/)  

## 一句话总结
本文提出通用在线深度强化学习智能体 Wayfarer，通过将主体中心拉普拉斯表示学习、多头特征选项发现与扩展动作空间值学习耦合在同一单流经验闭环中，在 Atari 2600 高难探索基准上实现了单流无模型方法的 SOTA 表现，并在 Montezuma's Revenge 和 Private Eye 等长视野任务中取得大幅突破。

## 研究背景与动机
在强化学习中，选项（options）作为时间抽象的核心形式，长期被寄予三大期望：用连贯的跨时间步行为替代单步盲目徘徊以加速探索、把功劳分配给少数高层决策而非冗长原始动作序列以加速信用分配、以及将学到的技能零样本迁移到未见场景以实现泛化。然而在像素等高维观测域中，真正能从经验中自主发现有效选项的方法依然稀缺。现有工作大多依赖任务奖励（如 Option-Critic、FeUdal Networks）或人工指定的子目标（如 h-DQN）：一旦遇到像 Montezuma's Revenge 这样奖励极度稀疏的环境，基于任务奖励的方法根本无从起步；而依赖手工子目标的方法又把“该发现什么”预先写死，丧失了通用性。

为了摆脱对任务奖励和人工子目标的依赖，基于环境转移结构、通过拉普拉斯表示（Laplacian representation）推导特征选项（eigenoptions）是一条极具潜力的路线。拉普拉斯特征函数捕捉状态空间中变化最缓慢的大尺度拓扑结构，其梯度方向天然指向弱连通区域之间的瓶颈通路。但过去的研究存在两个根本断层：其一，这些工作往往只孤立地展示探索、信用分配或技能迁移中的某一项收益，且多数先在离线静态数据集上拟合表示，暗含了“已经覆盖好状态空间”的循环前提；即便少数在线方法（如 DCEO）也仅把选项当成随机探索工具，不学习选项本身的任务价值。其二，在高维像素观测下直接在线学习拉普拉斯表示极易掉入“外生干扰陷阱”——诸如倒计时器或不受智能体控制的慢速车流同样变化缓慢，会误导选项去追逐与自身控制无关的画面变化；同时，在线数据分布不断漂移也会导致表示和选项策略持续非平稳，使高层选项值估计难以稳定收敛。

本文正面迎击上述难题，让表示学习、选项发现与任务控制在同一条单流在线交互经验中形成相互强化的正向循环，既过滤掉不可控的外生噪声，又在选项持续演化的过程中把有效行为平稳沉淀到原始动作策略里。**核心 idea：构建由主体中心拉普拉斯表示网络、统一多头技能网络与扩展选项主网络组成的三网络在线闭环（Wayfarer），用多步逆动力学正则约束拉普拉斯特征聚焦可控状态，用特征函数差分驱动多选项并行学习，并借助共享回放池的固定 $n$ 步更新将前沿探索选项的价值与轨迹持续蒸馏为精细原始动作策略。**

## 方法详解

### 整体框架
Wayfarer 是一个无模型、领域无关的单流在线深度强化学习智能体，由三个结构独立但共享同一经验回放池 $\mathcal{D}$、在同一更新步同步训练的神经网络构成：主体中心拉普拉斯表示网络、统一技能网络和扩展选项主网络。智能体在每个决策点由主网络在“原始动作 + 发现选项”的扩展集合中选出行为；一旦选中某个选项，便将控制权交给技能网络对应的选项策略，直至按固定概率终止并交回控制权。三者构成完整的表示驱动选项发现（ROD）闭环：主网络的选择塑造收集到的经验分布，新经验驱动表示网络刻画更大范围的可控时空结构，更新后的表示重塑技能网络的内在奖励并催生更强的选项，进而反哺主网络向未知前沿推进。

```mermaid
%%{init: {'flowchart': {'rankSpacing': 24, 'nodeSpacing': 28, 'padding': 6, 'wrappingWidth': 400}}}%%
flowchart TD
    ENV["环境单流交互<br/>像素观测与任务奖励"] --> BUF["共享经验回放池 D"]
    BUF --> REP["主体中心拉普拉斯表示<br/>逆动力学正则 + 稳定化 ALLO"]
    REP -->|特征函数差分内在奖励| SKILL["统一多头特征选项学习<br/>共享编码器 + K 个 IQN 技能头"]
    BUF --> SKILL
    BUF --> MAIN["扩展选项控制与原始动作蒸馏<br/>主网络 IQN-Rainbow"]
    SKILL -->|K 个选项策略| MAIN
    MAIN -->|选中选项交由技能执行<br/>或直接输出原始动作| ENV
```

### 关键设计

**1. 主体中心拉普拉斯表示：过滤外生干扰并稳定在线谱特征学习**

在高维视觉环境中直接优化拉普拉斯目标，最平滑的特征函数往往会被画面中缓慢变化但智能体无法控制的因素（如 Freeway 中的慢速车辆或计分板倒计时）占据，导致据此生成的选项毫无探索价值。为此，表示网络让一个共享卷积编码器同时连接两个分支：拉普拉斯头输出 $d$ 维特征函数估计，多步逆动力学预测头则将相隔 $\Delta$ 步的两帧特征拼接后预测起始动作 $a_t$（步长 $\Delta$ 按几何分布 $P(\Delta) \propto \gamma_{\mathrm{rep}}^{\Delta - 1}$ 采样）。逆动力学交叉熵损失迫使共享编码器只保留与智能体动作因果相关的内生状态信息，从而让拉普拉斯头自然忽略外生噪声；与此同时，主网络保有独立编码器，因此高层决策仍能利用计时器、来车等不可控全局信息。

在谱表示优化本身，Wayfarer 采用增强拉格朗日拉普拉斯目标（ALLO），利用不对称的截断梯度正交归一化约束，确保真实拉普拉斯特征函数成为唯一稳定平衡点而不会收敛到任意旋转。但标准 ALLO 通常面向固定策略的静态分布，在在线单流训练中，新探索到的陌生画面容易引发极端输出与约束误差，若按常规递增惩罚系数会放大梯度震荡。Wayfarer 采取了两项简洁而关键的稳定化措施：保持二次惩罚系数 $b$ 恒定不变，并对表示网络输出施加对称对数变换（symmetric log transformation）压缩极端幅值。联合表示目标写为：

$$\max_{\bm{\beta}}\;\min_{\psi,\,\phi,\,\chi}\;\mathcal{L}_{\mathrm{lap}}(\psi,\phi;\bm{\beta},b) + w_{\mathrm{aux}}\,\mathcal{L}_{\mathrm{inv}}(\psi,\chi)$$

其中 $\psi$ 为共享编码器，$\phi$ 和 $\chi$ 分别为拉普拉斯头与逆动力学头，仅共享编码器同时接收两路梯度。

**2. 统一多头特征选项学习：用可伸缩差分奖励并行演化技能库**

拿到 $d$ 个特征函数后，丢弃恒定的第一特征函数 $u_1$，其余每个非恒定特征函数 $u_i$（$i \in \{2,\dots,d\}$）都定义一对方向相反的内在奖励，分别鼓励智能体沿该特征函数上升或下降，从而总共诱导出 $K = 2(d-1)$ 个特征选项。为了与主网络的多步更新对齐，每个选项的 $n$ 步内在奖励直接取两端特征函数之差：

$$r^{i+}(x_t, x_{t+n}) := u_i(x_{t+n}) - u_i(x_t), \qquad r^{i-}(x_t, x_{t+n}) := -\big(u_i(x_{t+n}) - u_i(x_t)\big)$$

由于单步差分在时间上首尾相消，该式等价于无折扣的 $n$ 步变化累计。内在奖励始终使用当前最新表示即时重算，因此随着探索前沿外扩，选项会自动重塑行为以适应新发现的环境拓扑。在架构上，技能网络并非为每个选项单独维护独立模型，而是用一个共享卷积编码器接 $K$ 个 IQN 动作值头，从回放池均匀采样并以 $n$ 步 Q 学习同步更新所有头，共享编码器沿各头平均梯度下降。这种设计不仅大幅降低计算与样本开销，还让不同选项共享底层视觉表征。

**3. 扩展选项控制与原始动作蒸馏：用固定 $n$ 步回放破解非平稳选项值学习**

主网络将 Rainbow 组件（Double Q、优先经验回放、Dueling 架构、$n$ 步回报、NoisyNet）与隐式分位数网络（IQN）结合，在扩展选项集 $\mathcal{O} = \mathcal{A} \cup \{o_1, \dots, o_K\}$ 上估计回报分布。为避免奖励截断丢弃量级信息，值估计在非线性变换空间 $h(z) = \operatorname{sign}(z)(\sqrt{|z|+1}-1) + \varepsilon z$ 中学习，决策时逆变换回原尺度并采用风险中性均值选择。选中选项后，控制权交由对应技能策略执行，每步以固定概率 $P_{\mathrm{term}}$ 终止（期望长度 $1/P_{\mathrm{term}}$）。局部探索由 NoisyNet 噪声层承担，跨时间步的远距探索由选项承担，两者互补而不会像 $\epsilon$-greedy 那样在不需要时强行触发长时选项。

在线选项值学习的最大难点在于非平稳性：表示在变、选项策略也在变，过去高回报的某个选项未来可能不再执行同样路径。Wayfarer 没有采用复杂的 SMDP 变长更新，而是设计了一种极简的回放蒸馏机制：当主网络发起一个选项时，回放池该步记录的是所选选项；但在该选项持续执行的后续每一步，回放池记录的则是技能实际输出的原始动作。训练时，主网络对选项和原始动作一视同仁地使用相同的固定 $n$ 步自举目标，无论选项是否已经终止。这样一来，选项带回的高价值轨迹会同时训练“何时触发该选项”以及“沿途该做哪些原始动作”。实际训练中智能体呈现出清晰的“前沿用选项、熟区用原始动作”规律：刚进入新房间时优先调用选项快速勾勒粗略策略骨架，随后借由回放规划把有效行为蒸馏为更精细、稳定的原始动作策略。

### 损失函数 / 训练策略
三个网络在同一更新周期内每 4 个环境步各做一次梯度更新，全部使用 Adam 优化器与全局梯度范数裁剪（30）。主网络从优先经验回放（PER，$\alpha=0.2$，$\beta_{\mathrm{PER}}: 0.4 \to 1.0$）采样批大小 $B=32$，以 quantile-Huber 损失（$\kappa=1$）最小化 $n=3$ 步分布 TD 误差，在线/目标/选择分位数数量分别为 $N=64, N'=64, N_{\mathrm{sel}}=32$，目标网络每 10,000 环境步同步一次。技能网络同样采用 $B=32, n=3$，从均匀回放中并行更新 $K=10$ 个选项头（对应 $d=6$ 个特征函数），选项终止概率 $P_{\mathrm{term}}=0.2$（期望步长 5）。表示网络采用更大批大小 $B_{\mathrm{rep}}=512$，逆动力学权重 $w_{\mathrm{aux}}=1.0$、步长几何折扣 $\gamma_{\mathrm{rep}}=0.9$、ALLO 初始对偶变量 $\bm{\beta}_0=-2.0$、固定惩罚系数 $b=0.5$，其学习率从 $3\times 10^{-4}$ 衰减至 $3\times 10^{-5}$，而主网络与技能网络学习率保持 $5\times 10^{-5}$。所有 10 个 Atari 游戏共用同一套超参数，回放池容量 $10^6$，单次完整训练 200M 帧（$5\times 10^7$ 环境步）。

## 实验关键数据

### 主实验
实验在 ALE 的 Atari 2600 高难探索与长视野信用分配基准（10 个游戏，开启 sticky actions、全 18 动作空间、不提供生命数信息）上进行，单次运行 200M 帧，报告最后 10% 训练期的平均回合回报及人类归一化得分（HNS）。整体聚合指标上，Wayfarer 取得 **Mean 0.54 / IQM 0.65 / Median 0.69**，全面超越单流无模型基线 Rainbow 与 IQN，并与并行采样的基于世界模型方法 DreamerV3 持平；若按全 200M 帧学习曲线下面积（AUC）统计，Wayfarer 在所有聚合指标上均达到或超越 DreamerV3。下表汇总 10 个游戏的跨种子 IQM 回报（Table 3，每游戏 5 种子，DreamerV3 为 4–6 种子）：

| 游戏 | Human | DQN | Rainbow | IQN | DreamerV3 | Wayfarer (本文) |
|------|-------|-----|---------|-----|-----------|-----------------|
| Montezuma's Revenge | 4753.3 | 0.0 | 0.0 | 0.0 | 1998.2 | **4326.7** (Median 5107.9) |
| Private Eye | 69571.3 | 119.4 | 100.0 | 171.2 | 28538.7 | **38749.9** (Median 40468.4) |
| Venture | 1187.5 | 48.4 | 0.0 | 471.8 | 0.0 | **1622.5** (Median 1625.2) |
| Beam Rider | 16926.5 | 6059.9 | 17023.1 | 18890.5 | **34681.6** | 5086.0 |
| Freeway | 29.6 | 27.9 | **34.0** | 33.6 | 33.5 | 33.7 |
| Pong | 14.6 | 17.1 | **21.0** | 20.6 | 20.5 | 20.2 |
| Surround | 6.5 | -9.4 | 9.0 | 5.4 | **9.5** | 6.6 |
| Solaris | 12326.7 | 1753.6 | 2091.4 | 1931.6 | **5858.7** | 1933.6 |
| Pitfall! | 6463.7 | -245.6 | **0.0** | -41.7 | -0.1 | -2.9 |
| Skiing | -4336.9 | -18060.3 | **-14708.0** | -15905.6 | -29957.3 | -29723.9 |

需要指出，DQN Zoo 基线（DQN/Rainbow/IQN）沿用了最小动作集、无 sticky actions 和生命数信息等相对宽松的协议，而 Wayfarer 在更严格的 ALE 协议下仍取得显著优势。此外，在附录 I 中作者将 Normalize-and-Project（NaP）引入 Wayfarer 以消除 LayerNorm 带来的隐式步长衰减后，Montezuma's Revenge 在 200M 帧内的平均回合回报进一步突破 **7,000**。

### 消融实验
消融实验在全部 10 个游戏上以 100M 帧、每配置 3 种子运行（原论文以 Figure 7 聚合置信区间图及 Figure 15 曲线呈现），重点检验四个核心设计因素：

| 配置 | 相对表现（100M 帧） | 说明 |
|------|---------------------|------|
| Wayfarer (Full) | 综合最佳（基准） | 完整三网络闭环：选项 + 逆动力学正则 + 选项值学习 + NoisyNet |
| w/o options | Median 仅完整的 $1/2.51$，IQM $1/1.44$，Mean $1/1.21$ | 去掉选项（并单独调优 NoisyNet 噪声尺度），性能大幅下滑，证明增益主要来自选项而非底层 IQN-Rainbow |
| w/o agent-centric | 聚合指标明显低于完整模型 | 移除多步逆动力学正则；Freeway 特征归因显示最平滑特征退化为追踪不受控的慢速车辆而非智能体自身位置 |
| w/o option values (DCEO 风格) | 极难探索游戏有竞争力，整体弱于完整模型 | 改为 $\epsilon$-greedy 下仅用随机选项探索、主网络只学原始动作值，验证选项值学习对信用分配的增益 |
| w/o noisy networks | 整体弱于完整模型 | 保留选项值学习但将 NoisyNet 换为线性衰减 $\epsilon$-greedy（前 4M 帧 $1.0 \to 0.01$），易在非必要时强行执行长时选项 |

### 关键发现
- **选项贡献最大且三效合一**：去掉选项导致 100M 帧下中位数回报暴跌至原来的约 40%（完整版带来 2.51 倍 Median、1.44 倍 IQM、1.21 倍 Mean 提升）。定性诊断同时验证了选项的三大能力：在 Private Eye 中仅用 6% 训练预算，单个最平滑特征选项即可连贯穿行街道与密道并取得关键道具手枪（对应约 600 步精确原始动作）；在 Pitfall! 中 20% 预算即学会跨越致命水坑、跳过地洞攀爬梯子及地下穿行。
- **前沿调用选项、熟区蒸馏原始动作**：在 Montezuma's Revenge 中统计经验选项选择率（EOSR，均匀基准 $10/28 \approx 0.36$）发现，智能体每发现一个新房间便迅速表现出强烈的选项偏好，而在熟悉房间后偏好逐步回落至原始动作；在第一房间仅需寥寥数次高层选项决策即可拿到钥匙，而原始动作需约 70 步。
- **零样本跨房间迁移与瓶颈敏感性**：在仅见过第一房间的 0.4% 训练检查点提取的两个选项，无需任何再训练便能在未见房间中复用（Option #9 向右移动并下梯子，Option #8 向左移动并借助绳索与杆子，且均能躲避致命骷髅）；基于 Hilton 基底不变特征归因分析显示，学到的拉普拉斯表示高度敏感于钥匙、门、骷髅、激光门和 HUD 状态变化等瓶颈特征。
- **场景短板分化明显**：Wayfarer 在需要长视野探索与策略导航的游戏（Montezuma's Revenge、Private Eye、Venture）中遥遥领先，但在高反应速度射击类（Beam Rider）或极端延迟负奖励（Skiing）上明显落后于 Rainbow/IQN 或 DreamerV3，且与所有单流方法一样尚未在 Pitfall! 获得正回报。

## 亮点与洞察
- **在线 ROD 闭环中的极简非平稳解法**：面对选项策略随表示持续演化导致的值估计失稳问题，Wayfarer 并不依赖复杂的 SMDP 变长折扣或冻结阶段，而是在发起步记选项、执行步记原始动作并统一做固定 $n$ 步更新。这一设计天然把选项当成“前沿脚手架”，边用选项开拓新领地边通过回放把行为蒸馏进原始动作策略，极大降低了实现门槛与调参负担。
- **多步逆动力学 + 稳定化 ALLO 解决视觉谱表示两大顽疾**：在线像素域直接学拉普拉斯特征会同时遭遇外生慢变量干扰与非平稳分布梯度爆炸。论文用多步逆动力学把谱空间锚定在可控内生状态上，同时用固定惩罚系数 $b$ 配合对称对数输出变换稳住 ALLO 优化，两处改动都极其干净且有清晰的归因可视化支撑。
- **可迁移的通用设计范式**：将“可控特征提取（多步逆动力学）→ 谱表示（ALLO）→ 并行多头技能学习 → 扩展动作空间回放蒸馏”解耦为三个共享回放池的在线网络，几乎不依赖 Atari 领域先验，可直接迁移到机器人视觉导航、开放世界游戏（如 Minecraft/Crafter）以及需要长程探索的具身交互任务中；其中“NoisyNet 负责局部探索 + 选项负责全局跨步探索”的互补机制也值得在其他层次化 RL 架构中复用。

## 局限与展望
- **缺乏长时记忆与部分可观测处理**：当前仅依赖常规帧堆叠作为输入，无法处理跨房间或长时段状态记忆，这也是在 Pitfall!、Solaris、Skiing 等强部分可观测/极长延迟奖励任务中表现受限的重要原因；作者已明确提出引入循环或序列记忆模块作为后续方向。
- **持续探索中的可塑性衰减**：论文附录 I 指出 LayerNorm 权重范数增长会导致隐式有效步长衰减，使智能体在需要持续开拓新区域的游戏中过早进入平台期；虽然初步引入 NaP 就能将 Montezuma's Revenge 均分推过 7,000，但尚未将其纳入主算法并在全部基准上系统验证。
- **在非探索密集型游戏上存在负迁移与固定终止局限**：在 Beam Rider 等高频反应任务中 Wayfarer（5086.0）大幅落后于 IQN（18890.5）和 Rainbow（17023.1），说明扩展选项集合与固定几何终止概率 $P_{\mathrm{term}}=0.2$ 在不需要粗粒度时间抽象的快节奏环境中反而增加了探索与决策干扰；未来可探索状态相关的自适应终止条件，或结合异步/非对称拉普拉斯目标（如 AGDO）以更好地适配非平稳策略。
- **评估范围与离线消融透明度**：主实验仅覆盖 Atari 10 个高难子集而非完整的 Atari-57，尚不清楚其在标准 57 题上的综合权衡；此外 100M 帧消融结果主要以置信区间图展示而未附逐配置完整数值表。

## 相关工作与启发
- **vs Deep Covering Eigenoptions (DCEO, Klissarov & Machado 2023)**：两者均在线从像素学习拉普拉斯特征函数并实例化 ROD 循环，但 DCEO 仅在 $\epsilon$-greedy 探索时随机调用选项而不学习选项任务价值，且基于 GGDO 和 C51；Wayfarer 改用稳定化 ALLO 叠加多步逆动力学正则，用统一多头技能网络学习选项，并让主网络（IQN-Rainbow）直接学习选项价值与蒸馏原始动作，在长视野任务中全面超越 DCEO 风格消融版。
- **vs Hierarchical Novel Eigen Options (HNEO, Vijayan et al. 2026) 与 NEO**：NEO/HNEO 通过在拉普拉斯或奖励中引入访问计数新颖度并用 SMDP 更新学习选项值，其中 HNEO 依赖 PQN 与大量并行环境实例；Wayfarer 坚持单流在线学习，用多步逆动力学将表示正则向主体可控特征而非计数新颖度，并用更简洁的固定 $n$ 步更新替代 SMDP。
- **vs METRA / Contrastive Successor Features (CSF)**：这类无监督技能发现方法通常分为“先无奖励预训练技能、再训练高层控制器”两个独立阶段；Wayfarer 彻底打通两阶段，在单流在线闭环中让任务导向的选择反过来塑造表示与技能的覆盖分布，无需预先收集全覆盖数据。
- **vs Option-Critic / FeUdal Networks (FuN) / h-DQN**：Option-Critic 与 FuN 依赖任务奖励驱动选项或管理器学习，在稀疏奖励环境下缺乏起步信号；h-DQN 依赖人工定义子目标。Wayfarer 用无奖励的主体中心谱结构在遇到首个任务奖励之前就建立起跨越瓶颈的技能库。

## 评分
- 新颖性: ⭐⭐⭐⭐⭐ 首次在像素级高维单流在线设置下，将主体中心拉普拉斯表示、多选项并行发现与选项值学习/蒸馏闭环打通，同时兑现探索、信用分配与泛化三大承诺。
- 实验充分度: ⭐⭐⭐⭐☆ 在 Atari 高难 10 题上以单套超参完成 200M 帧多种子对比，配齐关键模块消融、EOSR 热力图、零样本跨房间迁移与特征归因分析，若补充 Atari-57 全集与 NaP 全基准实验会更完整。
- 写作质量: ⭐⭐⭐⭐⭐ 叙事主线极度清晰，动机直击痛点，机制阐释与定性可视化（Pitfall!/Private Eye/Montezuma/Freeway）环环相扣。
- 价值: ⭐⭐⭐⭐⭐ 为通用层次化强化学习与在线选项发现树立了强有力的实证里程碑，其主体中心谱正则与回放蒸馏思路具有很高的跨领域复用价值。

<!-- RELATED:START -->

<div class="related-papers" markdown="1">

## 相关论文

- [\[ICLR 2027\] Normal-Form Correlation in Markov Games](normal-form_correlation_in_markov_games.md)
- [\[ICLR 2027\] Independent Reinforcement Learning in Discounted Markov Games](independent_reinforcement_learning_in_discounted_markov_games.md)
- [\[ICLR 2027\] Solving Robust POMDPs with Omega-regular Objectives via Partially Observable Stochastic Games](solving_robust_pomdps_with_omega-regular_objectives_via_partially_observable_sto.md)
- [\[ICLR 2026\] LongWriter-Zero: Mastering Ultra-Long Text Generation via Reinforcement Learning](../../ICLR2026/reinforcement_learning/longwriter-zero_mastering_ultra-long_text_generation_via_reinforcement_learning.md)
- [\[ICML 2025\] Mastering Massive Multi-Task Reinforcement Learning via Mixture-of-Expert Decision Transformer](../../ICML2025/reinforcement_learning/mastering_massive_multi-task_reinforcement_learning_via_mixture-of-expert_decisi.md)

</div>

<!-- RELATED:END -->
