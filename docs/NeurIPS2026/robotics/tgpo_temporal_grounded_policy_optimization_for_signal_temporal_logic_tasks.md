---
title: >-
  [论文解读] TGPO: Temporal Grounded Policy Optimization for Signal Temporal Logic Tasks
description: >-
  [NeurIPS 2026][机器人][信号时序逻辑] TGPO 提出了一种将信号时序逻辑（STL）任务自顶向下解耦为带时间变量的子目标序列与不变量约束的层次化强化学习框架，利用 Critic 指导的贝叶斯 Metropolis-Hastings 采样确定可行时间分配，并依托紧凑增广状态与阶段性密集奖励训练低层时间条件策略，在多类高维长时域机器人控制任务中取得了显著超越基线的成功率。
tags:
  - "NeurIPS 2026"
  - "机器人"
  - "信号时序逻辑"
  - "强化学习"
  - "时间扎根"
  - "层次化策略优化"
  - "马尔可夫决策过程"
---

[![在线阅读](https://img.shields.io/badge/%E5%9C%A8%E7%BA%BF%E9%98%85%E8%AF%BB-papernotes.org-1f6feb?style=flat-square&logo=readthedocs&logoColor=white)](https://papernotes.org/NeurIPS2026/robotics/tgpo_temporal_grounded_policy_optimization_for_signal_temporal_logic_tasks/)  
📖 在 [papernotes.org](https://papernotes.org/NeurIPS2026/robotics/tgpo_temporal_grounded_policy_optimization_for_signal_temporal_logic_tasks/) 阅读本文：支持目录导航、公式/图表渲染与全站搜索。

# TGPO: Temporal Grounded Policy Optimization for Signal Temporal Logic Tasks

**会议**: NeurIPS 2026  
**arXiv**: [2510.00225](https://arxiv.org/abs/2510.00225)  
**代码**: [https://github.com/mengyuest/TGPO](https://github.com/mengyuest/TGPO)  
**领域**: 机器人  
**关键词**: 信号时序逻辑, 强化学习, 时间扎根, 层次化策略优化, 马尔可夫决策过程  
**网页版**: [https://papernotes.org/NeurIPS2026/robotics/tgpo_temporal_grounded_policy_optimization_for_signal_temporal_logic_tasks/](https://papernotes.org/NeurIPS2026/robotics/tgpo_temporal_grounded_policy_optimization_for_signal_temporal_logic_tasks/)  

## 一句话总结
TGPO 提出了一种将信号时序逻辑（STL）任务自顶向下解耦为带时间变量的子目标序列与不变量约束的层次化强化学习框架，利用 Critic 指导的贝叶斯 Metropolis-Hastings 采样确定可行时间分配，并依托紧凑增广状态与阶段性密集奖励训练低层时间条件策略，在多类高维长时域机器人控制任务中取得了显著超越基线的成功率。

## 研究背景与动机
信号时序逻辑（Signal Temporal Logic, STL）因其具备连续信号域表达与显式时区约束能力，成为机器人复杂行为规范（如“在时间段内到达某区域并在另一时间段保持、全程避障”）的形式化规范标准。然而，利用强化学习（RL）直接求解长时域复杂 STL 任务面临两大根本阻碍：一是时序逻辑的满足性依赖全轨迹历史，破坏了标准强化学习的马尔可夫决策过程（MDP）假设；二是基于时序逻辑全轨迹鲁棒度（Robustness score）的判定在长时域下极其稀疏，导致智能体难以获得渐进探索的反馈信号。

现有基于无模型强化学习的 STL 求解方案多依赖启发式状态增广与奖励塑形，例如 $\tau$-MDP 尝试在增广状态中记录历史轨迹切片，而 F-MDP 通过设立布尔标志位跟踪子公式的达成状态。但这类方法通常局限于至多两层时序算子嵌套的简单逻辑片段，无法泛化到多层深度嵌套逻辑。基于模型的强化学习方法虽然在理论上能支持更宽泛的时序结构，但在四足机器人或四旋翼等高维非线性乃至非光滑动力学系统中，累积动力学误差严重，结合蒙特卡洛树搜索（MCTS）或轨迹优化的计算开销也难以承受。

这一困境的核心矛盾在于：STL 公式中的时序算子（例如 $F_{[0, T]}$）只规定了“最终到达”的时间区间，并未指定具体时刻，导致高层逻辑无法直接解构为具备明确阶段性密集奖励的序列化子目标。**本文的核心 idea 是：将时序变量显式“扎根”（Temporal Grounding）为具体时间戳，从而将任意复杂的长时域嵌套 STL 规范还原为一系列按时间排序的阶段目标到达任务与全时段不变量安全约束，并通过 Critic 指导的高层贝叶斯采样与低层时间条件策略的交替优化实现端到端求解。**

## 方法详解

### 整体框架
TGPO 的整体流程分为高层时间扎根（High-level Temporal Grounding）与低层策略优化（Low-level Policy Optimization）两层循环。首先，系统自顶向下将任意嵌套 STL 公式展平为带有未知时间变量的子目标集合（到达或保持目标区域）与安全不变量约束（全程或局部避障）。高层模块利用当前策略的 Critic 价值评估结合 Metropolis-Hastings 采样，为这些时间变量提出有希望的时间分配；低层模块则接收该时间分配作为条件输入，通过跟踪增广状态中的阶段证书与不变量满足标记，在阶段性密集奖励引导下更新 PPO 策略网络与价值网络。

```mermaid
%%{init: {'flowchart': {'rankSpacing': 24, 'nodeSpacing': 28, 'padding': 6, 'wrappingWidth': 400}}}%%
flowchart TD
    A["复杂嵌套 STL 规范 ϕ<br/>含时间区间与逻辑算子"] --> B["自顶向下 STL 子目标解耦<br/>展平为子目标集合与不变量约束"]
    B --> C["高层 Critic 指导贝叶斯时间分配<br/>均匀采样 + M-H 采样 + 精英回放池"]
    C --> D["时序扎根状态增广与阶段证书转换<br/>(x, τ, p_prev, p, r, χ) 离散递推"]
    D --> E["低层时间条件 PPO 策略与奖励驱动<br/>阶段密集奖励 + 鲁棒度终端奖励"]
    E -->|评估反馈 V_ψ(s0, t)| C
```

### 关键设计

**1. 自顶向下 STL 子目标与不变量解耦：将抽象逻辑规范展平为带参时序基元**
为了消除直接对复杂嵌套逻辑算子求解的不可行性，该设计建立了一套形式化展平机制，把任意无析取且无无限时域 $G(F)$ 结构的 STL 公式拆解为两类原子任务：在特定时刻 $\tau$ 满足谓词 $\mu(\sigma(\tau)) \ge 0$ 的到达任务 $\operatorname{Reach}(\mu, \tau)$，以及在区间 $W$ 内持续满足 $\mu$ 的不变量任务 $\operatorname{Inv}(\mu, W)$。对于嵌套时序结构，算法以 $\operatorname{Reach}(\phi, 0)$ 为根节点自顶向下递归展开，每一层祖先算子的时间变量会以累加或区间平移的方式向叶子节点传递，直至所有任务均落在原子命题或其否定上。最终，所有肯定形式的原子命题被归结为 $N_g$ 个按开始时间排序的子目标 $\phi_i^g$（到达或保持），而否定形式的原子命题则直接归结为 $N_c$ 个避障型不变量约束 $\phi_j^c$。通过这种显式解耦，原本无法微分且全局关联的时序约束被彻底离散化为由时序变量向量 $\mathbf{t}$ 参数化控制的序列目标。

**2. 状态增广与两阶段到达-保持证书机制：保持马尔可夫性与时序进度判定**
针对 STL 依赖轨迹历史所造成的非马尔可夫问题，TGPO 构造了极简而信息完备的增广状态向量 $s = (x, \tau, p_{prev}, p, r, \chi)$。其中 $x$ 为原物理状态，$\tau$ 为仿真时间步，$p \in \{0, \dots, N_g\}$ 为当前正在执行的子目标索引，$p_{prev}$ 记录前一步进度，$\chi \in \{0, 1\}^{N_c}$ 记录各不变量是否依然保持未被违背。尤为关键的是引入了标量证书变量 $r \in \{0, 1, 2\}$，用于严谨处理“到达并保持”（$F G$）或单时刻“瞬时到达”两类异构子目标：
$$
h(r, x', \tau', p') = \begin{cases}
0, & \text{若 } r = 2 \\
1, & \text{若 } \underline{t}_{p'}^g \neq \bar{t}_{p'}^g \land \tau' = \underline{t}_{p'}^g \land \mu_{p'}^g(x') \ge 0 \\
2, & \text{若 } (r = 1 \lor \underline{t}_{p'}^g = \bar{t}_{p'}^g) \land (\tau' = \bar{t}_{p'}^g \land \mu_{p'}^g(x') \ge 0) \\
r, & \text{其他情况}
\end{cases}
$$
当目标仅需单点满足（$\underline{t}^g = \bar{t}^g$）时，到达即可直接令证书 $r'=2$ 并将进度推进为 $p'=p+1$；若需在区间 $[\underline{t}^g, \bar{t}^g]$ 持续保持，则智能体必须在区间起点满足谓词使 $r'=1$，并在区间终点再次满足谓词方能将证书置为 2，以此驱动当前子目标平滑切换至下一目标。

**3. 阶段性密集奖励塑造：引导多目标渐进达成与全局安全**
在解耦出当前活跃目标与不变量状态后，算法无需等待到达轨迹终点才计算稀疏反馈，而是能在每个仿真步提供强引导性的阶段奖励函数：
$$
R(s) = \lambda_1 R_{dist} + \lambda_2 R_{progress} + \lambda_3 R_{success} + \lambda_4 R_{inv}
$$
其中 $R_{dist} = \mu_p^g(x)$ 提供了朝向当前第 $p$ 个子目标的局部几何距离引导（并在保持区间内约束智能体稳定驻留）；$R_{progress} = \mathbb{1}(p_{prev} \ne p)$ 在证书满足并完成子目标跃迁时给予跳跃式正奖励；$R_{success} = \mathbb{1}(p = N_g \land \chi = \mathbf{1})$ 对在全时域内无违规达成所有子目标的成功轨迹给予全局完成奖励；$R_{inv} = \mathbb{1}(\chi_k = 0)$ 则对触碰不变量安全禁区施加即时惩罚。在轨迹终点步额外叠加全局 STL 鲁棒度 $\rho(\sigma, 0, \phi)$ 作为修正项，促使 PPO 策略既具备局部导航驱动力，又严格保持全局逻辑正确。

**4. Critic 指导的贝叶斯 Metropolis-Hastings 时间变量分配：聚焦可行探索空间**
高维时序变量的组合搜索空间极其庞大，盲目均匀随机采样会导致大部分时间分配违背物理动力学极限（如要求短时间内穿越过远距离）。TGPO 敏锐地发现低层 PPO 训练中得到的价值网络 $V_\psi(s_0, \mathbf{t})$ 天然充当了时间分配 $\mathbf{t}$ 质量的能量函数。算法利用 $\exp(V_\psi(s_0, \mathbf{t}))$ 作为目标非归一化概率密度，采用 Metropolis-Hastings 算法执行多链马尔可夫随机游走：在离散网格上随机挑选一个时序维度并在邻域进行单步扰动，以新旧 Critic 指数比值决定接受概率 $\alpha = \min(1, \exp(Q_{new} - Q_{current}))$。为了防止训练初期价值网络偏差引起的局部极值陷阱，TGPO 采用了三元混合分配策略：单批次中包含 $\eta_{uniform} = 0.4$ 的均匀探索样本、$\eta_{mcmc} = 0.5$ 的 M-H 采样样本，以及从精选回放池提取的 $\eta_{elite} = 0.1$ 高鲁棒度历史最优样本，兼顾了广度探索、局部利用与历史记忆。

### 一个完整示例
以复合 STL 任务 $\phi = F_{[a, b]}(\mu_1 \land G_{[a_2, b_2]}\mu_2 \land F_{[a_3, b_3]}\mu_3) \land G_{[c, d]}\neg\mu_0$ 为例：
1. **解耦阶段**：首先外层算子引入时间变量 $\tau \in [a, b]$，产生到达要求 $\operatorname{Reach}(\phi_0, \tau)$ 和避障要求 $\operatorname{Inv}(\neg\mu_0, [c, d])$；将 $\tau$ 代入内部子公式，引入次级变量 $\tau' \in [a_3, b_3]$，最终展平为 3 个子目标：在时刻 $\tau$ 到达 $\mu_1$（Subgoal 1）、在时间段 $[\tau+a_2, \tau+b_2]$ 保持在 $\mu_2$ 区域（Subgoal 2）、在时刻 $\tau+\tau'$ 到达 $\mu_3$（Subgoal 3），以及全程在 $[c, d]$ 避开障碍区域 $\mu_0$ 的不变量约束。
2. **时间扎根**：若高层采样给出时序变量组合 $\mathbf{t} = (\tau=35, \tau'=40)$，且各区间设为常数，则子目标序列被具象化为：在 $t=35$ 必须位于 $\mu_1$；在 $t \in [45, 60]$ 必须稳定驻留在 $\mu_2$；在 $t=75$ 必须触碰 $\mu_3$。
3. **低层执行**：智能体从初始点出发，增广状态初始 $p=0$。在 $t \in [0, 35]$ 期间受 $\mu_1$ 的距离奖励驱动；$t=35$ 触碰目标后证书 $r$ 触发进位，进度索引更新为 $p=1$；此时密集奖励立刻切换至 $\mu_2$；至 $t=45$ 证书置 1，在保持区间结束 $t=60$ 证书置 2 并跳至 $p=2$；最后引导向 $\mu_3$ 并在全过程持续惩罚任何侵入 $\mu_0$ 的动作。

### 损失函数 / 训练策略
低层策略采用 Actor-Critic 架构的 PPO 算法进行训练。Policy $\pi_\theta(a|s, \mathbf{t})$ 与 Critic $V_\psi(s, \mathbf{t})$ 均由 3 层 512 隐层维度的 MLP 组成，直接拼接增广状态向量与时间向量作为输入。优化器选用 Adam，学习率固定为 $3 \times 10^{-4}$，梯度裁剪范数设为 0.5，权重衰减为 0.1。环境基于 JAX/Brax 并行模拟 512 条轨迹，训练 1000 至 4000 个 Epoch。在测试阶段，算法直接评估若干候选时间序列在 Critic 下的预测价值，单次选取最高评分的时间分配输入策略执行闭环推演，避免了测试期对真实 STL 鲁棒度验证反馈的反复依赖。

## 实验关键数据

### 主实验
论文在五种动力学系统（2D 点质量线性系统 Linear、4D 单轮车 Unicycle、7-DoF Franka Panda 机械臂、12D 四旋翼 Quadrotor、29D 四足仿生机器人 Ant）上设计了 10 项不同难度的 STL 规范，对比了 RNN、CEM、基于梯度的控制策略 Grad、$\tau$-MDP 以及 F-MDP。所有测试均基于 7 个随机种子（每个种子评估 512 个随机初始状态）。

各环境下的综合任务成功率（Success Rate, %）对比（数据基于原文第 5.1/5.2 节及对应实验图表统计）：

| 评估环境 | 状态/控制维度 | 最优对比基线 | 最优基线成功率(%) | TGPO (基础版) | TGPO* (贝叶斯采样) | TGPO* 相比最优基线提升 |
|---|---|---|---|---|---|---|
| Linear | 2D / 2D | $\tau$-MDP | 84.11 | 80.33 | **87.53** | +3.42% |
| Unicycle | 4D / 2D | $\tau$-MDP | ~52.3 | ~78.0 | **84.20** | +31.9% |
| Franka Panda | 7D / 7D | Grad | ~62.5 | ~71.4 | **79.80** | +17.3% |
| Quadrotor | 12D / 4D | Grad | < 10.0 | ~75.2 | **86.46** | +76.5% |
| Ant | 29D / 8D | CEM | < 10.0 | ~48.6 | **61.57** | +51.6% |
| **平均指标** | - | - | - | - | - | **+31.6% (相对领先)** |

在复杂高维系统（Quadrotor 与 Ant）中，基线方法几乎完全崩溃（成功率低于 10%），原因在于四旋翼的强非线性旋转动力学使得可微梯度求解（Grad）陷入局部奇异点，而四足 Ant 的高度非光滑接触物理使模型基梯度无法穿透，基于稀疏奖励的 CEM 和增广 $\tau$-MDP 则在 29 维空间中遭遇探索维度灾难。TGPO* 凭借密集距离引导与合理的时序分配，在 Quadrotor 和 Ant 上分别取得了 86.46% 和 61.57% 的卓越表现。

### 消融实验
论文在 Linear 环境下对 10 个全部 STL 任务进行了极为详尽的双向消融验证（7 个随机种子均值与标准差）：

1. **时序变量采样策略消融（表 1a）**：

| 采样机制变体 | 均匀随机 (Rand.) | 贝叶斯 M-H (Bay.) | 精英回放 (Elite) | 测试成功率 (%) | 消融分析与机制归因 |
|---|---|---|---|---|---|
| Ours (纯随机) | ✓ | - | - | 80.33 ± 8.84 | 基础均匀随机分布，探索开销大但无先验偏差 |
| OursBay (纯贝叶斯) | - | ✓ | - | 53.79 ± 7.99 | 早期 Critic 不准导致严重近视，陷入局部极值 |
| OursElite (纯精英池) | - | - | ✓ | 61.49 ± 10.02 | 早期样本匮乏时多样性枯竭，策略难以跳出次优 |
| OursmixBay | ✓ | ✓ | - | 81.18 ± 9.72 | 结合探索与局部挖掘，性能稳步回升 |
| OursmixElite | ✓ | - | ✓ | 86.62 ± 8.67 | 均匀探索结合历史优质样本，显著提升策略记忆 |
| OursBayElite | - | ✓ | ✓ | 81.04 ± 11.00 | 欠缺全局均匀随机探索，初期收敛依然存在扰动 |
| **Ours\* (混合全配置)** | **✓** | **✓** | **✓** | **88.99 ± 9.60** | **三元互补：兼顾全局探索、价值爬山与优质保留** |

2. **状态增广与奖励项拆解消融（表 1b）**：

| 状态增广输入 | 奖励设计组件 | 测试成功率 (%) | 相对完整版变化 | 归因说明 |
|---|---|---|---|---|
| $t + \text{flags}$ | 仅 STL 终端鲁棒度 | 11.73 ± 2.67 | -77.26% | 缺乏中间密集引导，稀疏反馈难以收敛 |
| $t + \text{flags}$ | STL + 不变量惩罚 (Inv) | 46.85 ± 10.53 | -42.14% | 学会保守避障，但缺少推进目标的动能 |
| $t + \text{flags}$ | STL + Inv + 进度跳跃奖励 (Prog) | 49.80 ± 7.72 | -39.19% | 目标切换有额外激励，但空间导航仍盲目 |
| $t + \text{flags}$ | STL + Inv + 空间距离引导 (Dist) | 84.59 ± 7.88 | -4.40% | 距离引导是性能跃升的主力，消除梯度盲区 |
| $\emptyset$ (无增广) | STL + Inv + Dist | 11.43 ± 3.48 | -77.56% | 彻底破坏马尔可夫性，智能体无法知晓任务阶段 |
| $t$ (仅时间步) | STL + Inv + Dist | 47.51 ± 7.86 | -41.48% | 缺少标志位证书，智能体在子目标间混淆混乱 |
| **Ours\* (全部增广)** | **完整四元密集奖励** | **88.99 ± 9.60** | **Baseline** | **状态完备性与密集引导协同发挥最大功效** |

### 关键发现
- **阶段距离塑形是成功率的核心驱动引擎**：消融数据显示，单从稀疏 STL 奖励切入阶段距离项使得成功率暴增 72.86 个百分点（从 11.73% 升至 84.59%），证明长时域时序规划的死结本质在于“空间盲目性”。
- **长时域任务韧性极高**：在时域扩展至 $T=50 \sim 1000$ 步的扩展实验中，$\tau$-MDP、F-MDP 和 RNN 随着时域增长成功率急速崩塌至接近 0%，而 TGPO/TGPO* 凭借时间扎根将任务划归为多段短时距子任务，在 $T=1000$ 步下仍能维持超高成功率。
- **训练开销完全可控**：得益于 JAX 并行矢量化环境支持，TGPO* 的训练速度达到 RNN 基线的 1.96 倍至 6.11 倍，且比进化搜索 CEM 节省 20.8% 至 35.8% 的时间，耗时仅与简单的标量增广基线相当。

## 亮点与洞察
- **将连续时间搜索转换为价值引导的随机游走**：利用训练中顺带拟合的 Critic 网络充当能量先验，免去了额外训练高层时序预测代理模型的冗余参数，设计极其轻巧。
- **解耦时序变量赋予策略多模态执行能力**：在 Ant 避障多目标场景的 Heatmap 可视化中，Critic 网络呈现对称双峰分布，分别对应“先去 A1 再去 A2”与“先去 A2 再去 A1”的两套可行时序路径，智能体根据输入时间变量条件自然展现出多样化的绕障轨迹。
- **高度通用的形式化降维视角**：将时序算子（F, G, U）内含的时间量量化为外部控制参数，不仅适用于强化学习，同样可广泛迁移至基于扩散模型（Diffusion Policy）或流匹配（Flow Matching）的时序轨迹生成框架中。

## 局限与展望
- **算子覆盖范围约束**：当前框架仅支持合取式（Conjunction）构成的嵌套结构，尚无法直接处理含析取（$\lor$ 分支选择）或无限时域 $G(F)$ 周期性任务，引入二值选择分支变量会使采样复杂度激增。
- **时间变量维度的可扩展性瓶颈**：实验测试的最大时间变量数为 5 个，当公式深度和时序嵌套进一步扩张时，MCMC 采样的收敛速度和混合效率面临潜在挑战。
- **全局最优性缺乏形式化安全界保障**：虽然通过阶段证书和不变量保证了训练经验的惩罚闭环，但在测试时若 Critic 选出了边界不可行的时间点，策略仍然存在违背时序约束的概率，缺乏确定性的可达性安全屏障拦截。

## 相关工作与启发
- **vs $\tau$-MDP / F-MDP**: $\tau$-MDP 将整段历史拼入状态，F-MDP 利用静态标志位跟踪浅层子公式。两者均仅能处理 2 层以内结构且面临稀疏奖励。TGPO 通过显式时间变量扎根，彻底支持深层嵌套并赋予阶段密集奖励。
- **vs 基于模型的 MCTS 方案**: 现有基于模型的 STL 强化学习依赖高精度的动力学预测与树搜索，在高维接触任务（如 Ant）中由于仿真误差累积迅速失效。TGPO 采用完全无模型的时间条件策略结合轻量高层采样，完美适配复杂高维动力学。
- **vs 可微逻辑优化 (Grad / Leung et al.)**: 可微 STL 方法依赖对平滑鲁棒度通过环境反向传播梯度，在非连续接触或强扰动四旋翼下极易发生梯度弥散或震荡。TGPO 纯粹通过 PPO 样本交互学习，鲁棒性与适用面更广。

## 评分
- 新颖性: ⭐⭐⭐⭐⭐ 首次建立层次化时序扎根强化学习范式，突破了通用嵌套 STL 的长时域求解壁垒。
- 实验充分度: ⭐⭐⭐⭐⭐ 涵盖从 2D 到 29D 的五大动力学实体，对比 5 类基线并包含极细致的采样与组件消融。
- 写作质量: ⭐⭐⭐⭐⭐ 形式化推导清晰严谨，逻辑拆解与状态转移算子定义精确。
- 价值: ⭐⭐⭐⭐⭐ 为时序逻辑形式化控制与现代深度强化学习的高效融合开辟了极具实用性的途径。

<!-- RELATED:START -->

<div class="related-papers" markdown="1">

## 相关论文

- [\[NeurIPS 2026\] SAGAS: Semantic-Aware Graph-Assisted Stitching for Offline Temporal Logic Planning](https://papernotes.org/NeurIPS2026/robotics/sagas_semantic-aware_graph-assisted_stitching_for_offline_temporal_logic_plannin/)
- [\[NeurIPS 2026\] Doob-Based Generative Policy Optimization](https://papernotes.org/NeurIPS2026/robotics/doob-based_generative_policy_optimization/)
- [\[NeurIPS 2026\] Action Chunking Proximal Policy Optimization with Feedback Correction](https://papernotes.org/NeurIPS2026/robotics/action_chunking_proximal_policy_optimization_with_feedback_correction/)
- [\[CVPR 2026\] SRPO: Self-Referential Policy Optimization for Vision-Language-Action Models](../../CVPR2026/robotics/srpo_self-referential_policy_optimization_for_vision-language-action_models.md)
- [\[ICLR 2026\] TPRU: Advancing Temporal and Procedural Understanding in Large Multimodal Models](../../ICLR2026/robotics/tpru_advancing_temporal_and_procedural_understanding_in_large_multimodal_models.md)

</div>

<!-- RELATED:END -->
