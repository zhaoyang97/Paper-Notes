---
title: >-
  [论文解读] Hidden States as Value Gradients: The Pontryagin Structure of Recurrent Policies
description: >-
  [ICLR 2027][强化学习][循环策略] 本文将部分可观测深度强化学习中循环策略的隐藏状态刻画为庞特里亚金极小值原理中的协态（即最优价值函数梯度），据此定义“协态策略”架构家族并提出用 Critic 的价值梯度监督 Actor 隐藏状态的辅助损失，在非线性镇定与人形机器人运动控制任务中同时提升了协态表征质量与策略回报。
tags:
  - "ICLR 2027"
  - "强化学习"
  - "循环策略"
  - "庞特里亚金极小值原理"
  - "协态"
  - "价值梯度"
  - "部分可观测强化学习"
---

[![在线阅读](https://img.shields.io/badge/%E5%9C%A8%E7%BA%BF%E9%98%85%E8%AF%BB-papernotes.org-1f6feb?style=flat-square&logo=readthedocs&logoColor=white)](https://papernotes.org/ICLR2027/reinforcement_learning/hidden_states_as_value_gradients_the_pontryagin_structure_of_recurrent_policies/)  
📖 在 [papernotes.org](https://papernotes.org/ICLR2027/reinforcement_learning/hidden_states_as_value_gradients_the_pontryagin_structure_of_recurrent_policies/) 阅读本文：支持目录导航、公式/图表渲染与全站搜索。

# Hidden States as Value Gradients: The Pontryagin Structure of Recurrent Policies

**会议**: ICLR 2027  
**arXiv**: [2605.05373](https://arxiv.org/abs/2605.05373)  
**OpenReview**: [https://openreview.net/forum?id=LZRD6K72HI](https://openreview.net/forum?id=LZRD6K72HI)  
**代码**: [https://github.com/DavidLeeftink/anonymousfornow](https://github.com/DavidLeeftink/anonymousfornow)  
**领域**: 强化学习  
**关键词**: 循环策略, 庞特里亚金极小值原理, 协态, 价值梯度, 部分可观测强化学习  
**网页版**: [https://papernotes.org/ICLR2027/reinforcement_learning/hidden_states_as_value_gradients_the_pontryagin_structure_of_recurrent_policies/](https://papernotes.org/ICLR2027/reinforcement_learning/hidden_states_as_value_gradients_the_pontryagin_structure_of_recurrent_policies/)  

## 一句话总结
本文将部分可观测深度强化学习中循环策略的隐藏状态刻画为庞特里亚金极小值原理中的协态（即最优价值函数梯度），据此定义“协态策略”架构家族并提出用 Critic 的价值梯度监督 Actor 隐藏状态的辅助损失，在非线性镇定与人形机器人运动控制任务中同时提升了协态表征质量与策略回报。

## 研究背景与动机
在机器人控制与物理系统等部分可观测连续控制任务中，传感器噪声、延迟与缺失使单步观测无法唯一确定系统状态，深度强化学习通常依靠循环策略（如 LSTM、GRU 或结构化状态空间模型 SSM）用隐藏状态压缩历史观测与动作。长期以来，学界对循环策略隐藏状态的主流解释是“信念状态近似”——基于信念充分性原理，隐藏状态被视作对未观测状态后验分布的滤波估计，从而将状态估计与控制决策视为两个可分离的阶段。

然而，从最优控制视角看，决定最优动作的并不需要完整的状态后验分布，而是最优价值函数对状态的敏感度，即价值梯度。传统基于 Hamilton-Jacobi-Bellman（HJB）方程的强化学习理论从全局状态空间刻画最优性，与沿着单条轨迹前向演化的循环隐藏状态之间存在天然错位；而沿着轨迹局部刻画最优性的庞特里亚金极小值原理（PMP）虽然与循环策略的动力学形式高度契合，却很少被用来解释无模型深度强化学习中的循环记忆结构。此外，即便某些现代循环架构在数学上能够表达最优控制结构，仅靠奖励最大化训练也未必能学出这种表征。

本文从控制理论切入，将循环策略的隐藏状态直接与 PMP 中的协态（co-state）建立严格对应关系，并发现沿最优轨迹时协态恰好等于最优价值函数的梯度。**核心 idea：将隐藏状态视为在仿射循环动力学下演化的庞特里亚金协态、将策略读出层视为控制哈密顿量极小化器，并在 Actor-Critic 框架下利用 Critic 对观测的梯度直接监督 Actor 隐藏状态，从而把循环记忆显式塑造成承载最优性结构的价值梯度表征。**

## 方法详解

### 整体框架
本文方法包含“理论刻画”与“算法监督”两层协同工作：在架构层面，作者定义了一类满足仿射隐状态更新与哈密顿量极小化读出的**协态策略（Co-state Policy, CP）**，并在部分可观测的 LQG 及局部线性化非线性系统中证明，状态估计校正项与协态伴随动力学能够以相加形式融入同一个仿射循环算子中；在训练层面，利用最优轨迹上协态与价值梯度重合的性质，在循环 Actor-Critic（基于 PPO）中引入**协态辅助损失**，以 Critic 对当前观测的梯度作为目标，通过可学习的线性投影监督 Actor 隐藏状态。

```mermaid
%%{init: {'flowchart': {'rankSpacing': 24, 'nodeSpacing': 28, 'padding': 6, 'wrappingWidth': 400}}}%%
flowchart TD
    Obs["部分观测 y_t 与历史记忆"] --> CP["协态策略动力学建模<br/>仿射更新 h_t 追踪协态"]
    CP --> Readout["哈密顿量极小化读出<br/>按控制代价映射开关函数到动作 u_t"]
    Obs --> Critic["循环 Critic 估计价值 V_psi<br/>并求观测梯度作为价值梯度代理"]
    Critic -->|stop-gradient 目标| Loss["协态价值梯度监督损失<br/>线性投影对齐 W h_t 与梯度目标"]
    CP --> Loss
    Readout --> Env["环境交互与 PPO 策略优化"]
    Loss --> Env
```

### 关键设计

**1. 协态策略动力学建模：用仿射循环结构对齐庞特里亚金伴随方程**

在控制仿射连续动力学 $\dot{x} = f(x) + g(x)u$ 与运行代价 $\mathcal{L}(x, u) = q(x) + c(u)$ 下，PMP 给出的最优协态方程 $\dot{\lambda}^{\star} = -\nabla_{x} q - (\nabla_{x}\dot{x}^{\star})\lambda^{\star}$ 对协态 $\lambda^{\star}$ 本身是**仿射的**——环境动力学的非线性不会要求协态更新对协态非线性。受此启发，作者将协态策略（CP）定义为满足仿射隐状态演化的循环策略：

$$\dot{h} = -b_{\theta}(y) - F_{\theta}(y, u)h, \qquad u = \arg\min_{u \in \mathcal{U}} \{c(u) + u^{\top}G_{\theta}(y)h\}$$

其中 $b_{\theta}, F_{\theta}, G_{\theta}$ 可任意依赖观测与动作，但不依赖隐藏状态 $h$。作者证明（Proposition 3.3），在全可观测条件下，只要存在列满秩嵌入矩阵 $T \in \mathbb{R}^{d_h \times d_x}$ 使策略算子与哈密顿量项匹配且初值满足 $h(t_0) = T\lambda^{\star}(t_0)$，高维隐藏状态便会在整条轨迹上严格保持在最优协态的线性像 $h(t) = T\lambda^{\star}(t)$ 上。进一步地，在部分可观测的 LQG 设定中，令 $h = P\hat{x}$（$P$ 为 Riccati 解，$\hat{x}$ 为卡尔曼估计），可得 $\dot{h} = PLy + P(A - LC - BR^{-1}B^{\top}P)P^{-1}h$；在非线性系统局部线性化下同样保持仿射形式。这说明“状态估计”与“最优控制”无需拆成两阶段，观测器校正项与伴随动力学直接在协态坐标里叠加。

据此准则对离散化后的循环单元 $h_t = \bar{A}_t h_{t-1} + \bar{b}_t$ 分类可以发现：传统门控单元 LSTM 与 GRU 因门控非线性依赖 $h_{t-1}$ 而不属于 CP 类；但移除隐状态门控依赖的 minGRU、minLSTM，以及 S4D、S5、LRU、S6、Mamba-2 和 DeltaNet 均天然属于 CP 类。尤为巧合的是，让这些现代序列模型支持并行扫描（parallel scan）的“仿射可结合性”，与 PMP 协态方程的仿射结构恰好是同一个数学条件。

**2. 哈密顿量极小化读出：依据控制代价结构设计策略输出头**

传统深度强化学习通常凭经验选取线性层或 MLP 作为策略读出层，而 CP 框架将读出层解释为对控制哈密顿量 $\mathcal{H}(x, \lambda, u)$ 关于动作 $u$ 的极小化。由于动作线性进入控制仿射动力学，最优控制仅通过开关函数 $\sigma(t) = -G_{\theta}(y)h(t)$（在流形上等价于 $-g(x, t)^{\top}\lambda(t)$）依赖隐藏状态，读出形式由控制代价 $c(u)$ 唯一决定：当控制代价为二次型 $\frac{1}{2}u^{\top}Ru$ 时，读出退化为无界线性层 $u = -R^{-1}G_{\theta}(y)h$（若控制影响矩阵与状态相关，则表现为选择性读出 $C_t(y)h$）；当控制代价仅依赖状态（时间最优）时，极小值原理导出带 $\text{sign}(\cdot)$ 激活的 bang-bang 读出；当代价含 $L_1$ 范数（燃料最优）时，则导出带死区的 bang-off-bang 读出。这样在不改变底层循环协态动力学的前提下，即可按任务代价结构匹配读出层。

**3. 协态价值梯度监督损失：以 Critic 观测梯度直接塑造 Actor 隐藏状态**

架构上属于 CP 类并不保证仅靠奖励最大化就能自发学出协态表征。由于沿最优轨迹时只要最优价值函数 $V^{\star}$ 可微便有 $\lambda^{\star}(t) = \nabla_{x}V^{\star}(x^{\star}(t))$，在 Actor-Critic 框架下，循环 Critic $V_{\psi}(y_t, h^c_{t-1})$ 已经近似估计了价值函数。作者将 Critic 隐藏状态 $h^c_{t-1}$ 截断梯度，计算 Critic 对当前观测的梯度 $\hat{\lambda}_t = \nabla_{y_t}V_{\psi}(y_t, h^c_{t-1})$ 作为真值价值梯度的可观测代理，再通过一个可学习线性投影矩阵 $W \in \mathbb{R}^{d_y \times d_h}$ 将 Actor 隐藏状态对齐到该代理目标：

$$\mathcal{L}_{\text{co-state}}(\theta, W) = \mathbb{E}_{t}\left[\,\big\|W h_t - \texttt{sg}\big[\hat{\lambda}_t\big]\big\|^2\,\right]$$

其中 $\texttt{sg}[\cdot]$ 为停止梯度算子，防止该辅助损失反向扭曲 Critic 的价值估计。相比作者早期采用余弦相似度并引入非线性观测编码器的方案，这种线性探针式监督不改动前向网络结构，完全呼应 Proposition 3.3 中“隐藏状态是协态线性像”的几何关系，且因为只依赖 Actor 与 Critic，同样可直接用于 LSTM、GRU 等非 CP 类循环策略。

### 损失函数 / 训练策略
算法在循环 PPO + GAE 框架下训练独立的循环 Actor 与循环 Critic（基于 RSL-RL 扩展实现），使用 BPTT 计算时序梯度，总目标为标准裁剪 PPO 策略损失、裁剪价值损失、熵正则项与加权协态损失 $c_{\text{co-state}}\mathcal{L}_{\text{co-state}}$ 之和。关键超参数包括：Adam 优化器、最大梯度范数裁剪 1.0、GAE $\lambda = 0.95$、PPO 裁剪系数 $\epsilon_{\text{clip}} = 0.2$、价值损失系数 1.0、熵系数 0.01；协态系数 $c_{\text{co-state}}$ 在 FitzHugh-Nagumo 上取 0.2（不截断 500 步完整 BPTT，隐维 64，$\gamma = 1$），在 CheetahRun-V 上取 0.1（隐维 256，$\gamma = 0.99$），在两项人形机器人任务上取 0.05（隐维 256，$\gamma = 0.99$）。

## 实验关键数据

### 主实验
在非线性的部分可观测 FitzHugh-Nagumo 镇定任务上（仅观测缩放电压 $v_t / 2$，共 500 条由间接单打靶法求得的精确最优轨迹，10 个随机种子），作者用岭回归评估隐藏状态对精确最优协态 $\lambda^{\star}$ 与真实状态 $x^{\star}$ 的线性可解码性 $R^2$，并与“从真实最优状态线性回归到最优协态”的理论上限（最优轨迹上为 0.870，表内按各策略实际访问状态逐种子重算差值 $\Delta_{\text{ceil}}$）对比：

| 循环单元 | 属于 CP | PPO 仅奖励：$h \to \lambda^{\star}$ | PPO 仅奖励：$\Delta_{\text{ceil}}$ | PPO 仅奖励：$h \to x^{\star}$ | PPO + $\mathcal{L}_{\text{co-state}}$：$h \to \lambda^{\star}$ | PPO + $\mathcal{L}_{\text{co-state}}$：$\Delta_{\text{ceil}}$ | PPO + $\mathcal{L}_{\text{co-state}}$：$h \to x^{\star}$ |
|---|---|---|---|---|---|---|---|
| LSTM | 否 | 0.727 ± 0.025 | -0.140 | 0.810 ± 0.018 | 0.932 ± 0.024 | **+0.066** | 0.971 ± 0.018 |
| GRU | 否 | 0.870 ± 0.025 | +0.003 | 0.929 ± 0.018 | **0.950 ± 0.004** | **+0.088** | **0.985 ± 0.003** |
| minGRU | 是 | 0.885 ± 0.014 | +0.024 | 0.960 ± 0.010 | 0.915 ± 0.012 | **+0.055** | 0.971 ± 0.007 |
| minLSTM | 是 | 0.864 ± 0.020 | +0.003 | 0.953 ± 0.012 | 0.920 ± 0.010 | **+0.060** | 0.974 ± 0.004 |
| LRU | 是 | 0.865 ± 0.024 | +0.008 | 0.947 ± 0.016 | 0.867 ± 0.025 | +0.033 | 0.932 ± 0.031 |
| S6 | 是 | **0.909 ± 0.003** | **+0.049** | 0.959 ± 0.006 | 0.920 ± 0.004 | **+0.060** | 0.974 ± 0.003 |

在两项高维强部分可观测、含接触不连续性的人形机器人运动控制任务（Berkeley Humanoid 崎岖地形摇杆速度追踪，$d_y=52, d_u=12$；Unitree H1 平地速度与步态追踪，$d_y=113, d_u=19$；均跑 10 个种子，$c_{\text{co-state}}=0.05$）上，论文以学习曲线形式对比了帧堆叠 MLP 基线（$m=8$）与 GRU（线性读出）、LSTM（MLP 读出）、S6 在加与不加协态损失下的表现（曲线未给最终均值数字，以下汇总正文与附录报告的定量基线及相对表现）：

| 任务与策略配置 | 训练步数 | 关键定量结果 / 与无协态损失基线对比 |
|---|---|---|
| Berkeley Humanoid — 帧堆叠 MLP（$m=8$，lr=$5\times 10^{-4}$） | $4\times 10^{8}$ | 最终回报 **24.1 ± 0.6**（高于原文献单帧 MLP 的 $\approx 17$） |
| Berkeley Humanoid — GRU / LSTM / S6 + $\mathcal{L}_{\text{co-state}}$ | $4\times 10^{8}$ | 三种架构平均回报均提升；GRU 原本回报最低且存在长期训练不稳定，加入协态损失后显著提分并消除不稳定性；LSTM 提升明显；S6 基线最高，加损失后小幅提升 |
| Unitree H1 — 帧堆叠 MLP（$m=8$，lr=$5\times 10^{-4}$） | $8\times 10^{8}$ | 最终回报 **99.1 ± 17.2**（单帧 MLP 为 77.9 ± 7.9，高于原文献 $\approx 30$），低于循环策略绘图区间 |
| Unitree H1 — GRU / LSTM / S6 + $\mathcal{L}_{\text{co-state}}$ | $8\times 10^{8}$ | 三种架构平均回报均提升；LSTM 受益最大并取得全场最高回报；S6 仅靠奖励时基线最强，加损失后边际提升较小 |

### 消融实验
作者在去速度观测的 CheetahRun-V（10 个种子，GRU 线性读出）和 Berkeley Humanoid（GRU 线性读出）上对协态损失系数与读出层类型进行了系统消融（结果以学习曲线呈现在 Fig. 3 与 Fig. 7）：

| 消融维度 | 评测配置 | 核心观察与结论 |
|---|---|---|
| 协态系数 $c_{\text{co-state}}$（CheetahRun-V） | $\{0, 0.025, 0.05, 0.1, 0.2\}$ | 所有非零系数均高于纯 PPO 基线，且随系数增大，协态损失单调下降；$c_{\text{co-state}}=0.1$ 综合表现最优 |
| 读出层类型（CheetahRun-V，$c_{\text{co-state}}=0.1$） | 线性 / MLP / 选择性 $C_t(y)h$ | 无协态损失时三种读出层回报相近；加入协态损失后三种读出层全部显著提升，说明即便是 CP 类外的 MLP 读出也能从协态监督获益 |
| 协态系数 $c_{\text{co-state}}$（Berkeley Humanoid） | $\{0, 0.02, 0.05, 0.1\}$ | 所有非零系数均优于 $c=0$，$c_{\text{co-state}}=0.05$ 最终回报最高，且不经重新调参直接迁移到 Unitree H1 依然有效 |

### 关键发现
- **表征由目标函数驱动，而非仅由架构决定**：在 FitzHugh-Nagumo 上，仅靠奖励最大化时，只有 S6 超过纯状态线性解码上限（$\Delta_{\text{ceil}}=+0.049$），其余 CP 类单元（minGRU、minLSTM、LRU）仅停留在上限附近，而 LSTM 远低于上限（$-0.140$）。加入 $\mathcal{L}_{\text{co-state}}$ 后，除 LRU 外所有架构都显著跨过上限，且非 CP 类的 GRU 反而达到最高协态解码度（$R^2=0.950, \Delta_{\text{ceil}}=+0.088$）。
- **协态对齐与下游回报增益高度一致**：在 FitzHugh-Nagumo 中因协态监督获得最大表征提升的架构（LSTM 与 GRU），在 Berkeley 与 H1 人形机器人任务中同样获得了最大的回报提升；原本就自带强协态对齐的 S6 则基线最强但增益相对较小。
- **协态追踪隐含更优的状态估计**：加入协态损失后，几乎所有单元对未观测真实状态 $x^{\star}$ 的解码度 $R^2(h \to x^{\star})$ 也同步大幅上升（例如 LSTM 从 0.810 升至 0.971，GRU 从 0.929 升至 0.985），印证了 LQG 分析中“协态是状态估计的线性映射，但包含超出纯状态线性信息的价值敏感度”的结论。

## 亮点与洞察
- **统一了并行序列模型与最优控制的数学根源**：论文指出 SSM、线性 RNN、minGRU/minLSTM 与 DeltaNet 之所以能通过并行扫描高效计算，根源在于隐状态更新的仿射可结合性，而这恰好与庞特里亚金协态方程对 $\lambda$ 的仿射性一一对应。这为在强化学习与 VLA 策略中采用线性循环/SSM 骨干提供了超越算力效率的控制论依据。
- **提出“信念状态 vs 协态”的嵌套视角**：作者没有否定经典的信念状态解释，而是在 LQG 与局部线性化推导中清晰展示，卡尔曼观测器校正项与最优控制伴随动力学在同一协态坐标系内线性叠加，说明协态是信念中真正为动作所需的充分统计量。
- **即插即用、无前向开销的隐藏状态监督 trick**：$\mathcal{L}_{\text{co-state}}$ 仅在训练期借助已有 Critic 的输入梯度和一层线性投影约束 Actor 隐藏状态，推理时零额外计算开销，且能跨架构泛化到 LSTM、GRU 与非线性 MLP 读出头，可顺畅迁移至任意连续控制 Actor-Critic 或基于 SSM 的机器人 VLA 微调管线。

## 局限与展望
- **价值函数可微性假设与接触不连续性**：核心恒等式 $\lambda^{\star} = \nabla_x V^{\star}(x^{\star})$ 严格要求 $V^{\star}$ 可微；尽管实验证明协态损失在富含接触不连续性的人形机器人任务上依然有效，但非光滑区域中梯度的理论行为与误差界尚待深入分析。
- **全局非线性部分可观测理论仍缺口**：部分可观测下的解析结果目前仅在 LQG 设定下严格成立，并通过局部线性化推广到非线性系统，全局非线性 POMDP 下的理论保证仍主要依赖实证验证。
- **隐状态初始化与观测梯度代理误差**：CP 理论要求初始隐藏状态满足 $h(t_0) = T\nabla_x V^{\star}(x_0)$，但实践中只能零初始化，导致轨迹起初阶段存在误差；此外，训练中用 $\nabla_{y_t}V_{\psi}$ 近似 $\nabla_x V^{\star}$ 在观测维度远低于真实状态或传感器噪声极高时可能丢失不可观测状态维度的梯度方向。
- **后续可扩展方向**：文中讨论了通过随机极大值原理扩展至随机隐藏状态、利用 Critic 集成实现贝叶斯均值哈密顿量极小化以建模认知不确定性（Appendix D），以及将状态安全约束的拉格朗日乘子并入同一隐藏状态以服务安全强化学习。

## 相关工作与启发
- **vs 信念状态循环强化学习（Wierstra et al., 2010; Ni et al., 2021）**：传统方法将循环隐藏状态解读为未观测状态的后验滤波估计，本文将其重新刻画为最优价值梯度（协态）；二者并非对立而是嵌套关系——信念界定了可用信息，协态则提取出决定最优控制的那部分敏感度。
- **vs 双启发式动态规划 DHP（Werbos, 1992）与可微庞特里亚金规划 PDP（Jin et al., 2020）**：DHP 和 PDP 均依赖动力学模型，将价值梯度或 PMP 条件用于无记忆策略或轨迹优化；本文的 CP 框架完全无模型，直接用 PMP 解释并监督循环策略的内部记忆。
- **vs 现代并行序列模型（S4/S5/Mamba-2/minGRU/DeltaNet）**：这些工作主要从长序列建模与并行扫描计算效率出发设计仿射循环，本文从最优控制视角赋予它们“协态策略”的统一理论身份，并说明在 RL 中仅靠架构不够、还需配合价值梯度目标才能激活最优表征。

## 评分
- 新颖性: ⭐⭐⭐⭐⭐ 将循环策略隐藏状态与庞特里亚金协态及现代并行 SSM 架构建立严密对应，视角独特且理论扎实。
- 实验充分度: ⭐⭐⭐⭐☆ 从精确可解的 FitzHugh-Nagumo 探针验证到 CheetahRun 消融再到 H1/Berkeley 复杂人形控制，逻辑闭环清晰，但高维任务结果仅以曲线呈现、缺少汇总数值表。
- 写作质量: ⭐⭐⭐⭐⭐ 数学推导自洽严谨、图文对应清晰，理论与实验之间的因果链条环环相扣。
- 价值: ⭐⭐⭐⭐⭐ 既深化了对循环 RL 内部表征机理的理解，又提供了低成本、跨架构有效的辅助训练目标，对机器人控制与 SSM 策略学习具有直接启发。

<!-- RELATED:START -->

<div class="related-papers" markdown="1">

## 相关论文

- [\[ICLR 2026\] Distributional value gradients for stochastic environments](../../ICLR2026/reinforcement_learning/distributional_value_gradients_for_stochastic_environments.md)
- [\[ICLR 2027\] FoSeRL: Formal Sequential Robustness Certification for Reinforcement Learning Policies](foserl_formal_sequential_robustness_certification_for_reinforcement_learning_pol.md)
- [\[AAAI 2026\] DiffOP: Reinforcement Learning of Optimization-Based Control Policies via Implicit Policy Gradients](../../AAAI2026/reinforcement_learning/diffop_reinforcement_learning_of_optimization-based_control_policies_via_implici.md)
- [\[ICLR 2026\] Recurrent Action Transformer with Memory](../../ICLR2026/reinforcement_learning/recurrent_action_transformer_with_memory.md)
- [\[NeurIPS 2026\] Your Language Model is Its Own Critic: Reinforcement Learning with Value Estimation from Actor’s Internal States](../../NeurIPS2026/reinforcement_learning/your_language_model_is_its_own_critic_reinforcement_learning_with_value_estimati.md)

</div>

<!-- RELATED:END -->
