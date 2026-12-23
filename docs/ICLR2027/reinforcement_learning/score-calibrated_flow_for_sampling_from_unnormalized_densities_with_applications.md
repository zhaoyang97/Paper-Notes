---
title: >-
  [论文解读] Score-Calibrated Flow for Sampling from Unnormalized Densities with Applications to Generative Online Reinforcement Learning
description: >-
  [ICLR 2027][强化学习][得分校准流] 本文提出 Score-Calibrated Flow (SCF)，通过建立流匹配速度场的得分校准自洽不动点条件并用自生成样本构造 stop-gradient 回归目标，无需重要性采样或沿采样轨迹反向传播即可从未知归一化常数的玻尔兹曼密度采样，在连续控制和人形机器人在线强化学习上达到或超越主流生成式策略基线且显著降低每步训练耗时。
tags:
  - "ICLR 2027"
  - "强化学习"
  - "得分校准流"
  - "流匹配"
  - "未归一化密度采样"
  - "生成式在线强化学习"
  - "最大熵强化学习"
---

[![在线阅读](https://img.shields.io/badge/%E5%9C%A8%E7%BA%BF%E9%98%85%E8%AF%BB-papernotes.org-1f6feb?style=flat-square&logo=readthedocs&logoColor=white)](https://papernotes.org/ICLR2027/reinforcement_learning/score-calibrated_flow_for_sampling_from_unnormalized_densities_with_applications/)  
📖 在 [papernotes.org](https://papernotes.org/ICLR2027/reinforcement_learning/score-calibrated_flow_for_sampling_from_unnormalized_densities_with_applications/) 阅读本文：支持目录导航、公式/图表渲染与全站搜索。

# Score-Calibrated Flow for Sampling from Unnormalized Densities with Applications to Generative Online Reinforcement Learning

**会议**: ICLR 2027  
**arXiv**: [2610.04696](https://arxiv.org/abs/2610.04696)  
**OpenReview**: [https://openreview.net/forum?id=RSjldMHjsr](https://openreview.net/forum?id=RSjldMHjsr)  
**领域**: 强化学习  
**关键词**: 得分校准流, 流匹配, 未归一化密度采样, 生成式在线强化学习, 最大熵强化学习  
**网页版**: [https://papernotes.org/ICLR2027/reinforcement_learning/score-calibrated_flow_for_sampling_from_unnormalized_densities_with_applications/](https://papernotes.org/ICLR2027/reinforcement_learning/score-calibrated_flow_for_sampling_from_unnormalized_densities_with_applications/)  

## 一句话总结
本文提出 Score-Calibrated Flow (SCF)，通过建立流匹配速度场的得分校准自洽不动点条件并用自生成样本构造 stop-gradient 回归目标，无需重要性采样或沿采样轨迹反向传播即可从未知归一化常数的玻尔兹曼密度采样，在连续控制和人形机器人在线强化学习上达到或超越主流生成式策略基线且显著降低每步训练耗时。

## 研究背景与动机
扩散模型与流匹配（flow matching）能够表达复杂的多峰分布，因而在模仿学习和离线强化学习（RL）中成为极具吸引力的策略类。但在在线最大熵强化学习中，软策略改进要求策略去逼近由评论家（critic）定义的未归一化玻尔兹曼密度 $\pi^Q(a|s) \propto \exp(\tau Q(s,a))$，环境与评论家只提供 $Q(s,a)$ 及其动作梯度 $\nabla_a Q(s,a)$，并不提供来自目标分布的直接样本，导致条件流匹配（CFM）标准的“采样—插值—回归”范式无法直接套用。

现有生成式在线 RL 方法主要分为四条路线，但各自存在明显瓶颈：直接沿采样轨迹反向传播（如 DACER、FlowRL、DIME）计算与显存开销大且易失稳；值引导采样（如 QSM、QFlex）需要多步动作微调或在含噪动作上查询评论家，且缺少精确恢复目标玻尔兹曼分布的理论保证；加权回归（如 QVPO）依赖提议分布与权重规则，目标分布往往偏离精确的 $\pi^Q$；而直接瞄准玻尔兹曼分布的方法（如 MaxEntDP、SDAC、DQS、RFM）虽在总体最优解上无偏，但实际训练需要多粒子重要性采样来估计目标后验均值，权重集中时会带来高方差与高计算成本。在更一般的未归一化密度采样领域，近期基于匹配的算法（如 AS、ASBS、BMS、FS）大多学习随机微分方程（SDE）的漂移项，不仅推理需要较多步数（NFE），而且若直接去掉扩散噪声，某些方法（如 FS）会丢失目标得分监督信号，退化为对自身分布的平凡拟合。

本文转换视角，将流匹配看作“终端密度”与“理想速度场”之间的一一对应：既然目标得分 $\tau\nabla Q$ 已知，就不必费力去估计未知目标分布的后验均值，而可以要求当前流模型生成的终端分布所诱导的速度场，与其用目标得分重构出的速度场保持自洽。**核心 idea：将未归一化密度采样改写为流匹配速度场的得分校准不动点方程，并用单个自生成终点与单次目标得分查询构造无偏条件期望回归目标，在保留 CFM 简洁训练范式的同时通过奇异性消除系数调度和精确 $\tanh$ 变量变换稳定落地到有界动作空间的在线 RL。**

## 方法详解

### 整体框架
SCF 的目标是仅利用势能梯度 $\tau\nabla Q(x)$（在在线 RL 中为双评论家最小值对潜在动作的梯度），训练一个确定性 ODE 速度场 $v^\theta_t(x_t)$（RL 中以状态 $s$ 为条件），把标准高斯源分布 $p_0=\mathcal{N}(0,I)$ 推前到目标玻尔兹曼密度 $\pi$。在每次更新中，模型先用当前速度场沿 ODE 积分解出单个自生成终点（在有界动作空间中位于无约束潜空间，经 $\tanh$ 映射为动作），将其与独立采样的高斯噪声做线性插值得到中间状态 $X_t$，再结合精确变量变换后的潜空间目标得分与消除了源端奇异性的时间系数构造回归目标，最后用 stop-gradient 均方误差回归速度场。

```mermaid
%%{init: {'flowchart': {'rankSpacing': 24, 'nodeSpacing': 28, 'padding': 6, 'wrappingWidth': 400}}}%%
flowchart TD
    A["输入：状态 s、评论家 Q 与高斯源噪声"] --> B["当前流 ODE 积分生成潜空间终点 X1"]
    B --> C["与独立噪声 X0 线性插值得到中间点 Xt"]
    B --> D["有界域精确变量变换<br/>计算潜空间目标得分 ∇log π̃(X1)"]
    C --> E["广义得分校准不动点目标<br/>融合条件速度、当前速度与目标得分"]
    D --> E
    E --> F["奇异性消除系数调度<br/>λt 与 ζt 抵消 t→0 奇异项并保唯一性"]
    F --> G["Stop-Gradient 速度场回归<br/>更新流策略 vθ 并同步更新双 Critic"]
    G --> H["输出：ODE 采样 + tanh 映射得到有界动作"]
```

### 关键设计

**1. 得分校准最优性条件：把目标后验均值估计转化为速度场自洽不动点**

标准 CFM 的困难在于理想速度场 $v^\pi_t(x_t)$ 是目标后验 $p^\pi_{1|t}(\cdot|x_t)$ 下的条件期望，没有目标样本就很难直接估计。作者首先证明了任意光滑密度 $\rho$ 的理想流速度场与终端得分之间满足恒等式（Proposition 3.1）：只要插值系数满足信噪比单调递增（即 $\kappa_t := \frac{\beta_t}{\alpha_t}(\dot{\alpha}_t\beta_t - \alpha_t\dot{\beta}_t) > 0$），就有 $v^\rho_t(x_t) = \frac{\dot{\alpha}_t}{\alpha_t}x_t + \frac{\kappa_t}{\alpha_t}\mathbb{E}_{X_1\sim p^\rho_{1|t}(\cdot|x_t)}[\nabla\log\rho(X_1)]$。

若把其中的候选得分替换为给定的目标得分 $\tau\nabla Q$，并要求终端密度 $\rho$ 与其诱导的流速度场满足自洽，就得到密度最优性条件（Theorem 3.2）：即使只在单个内部时刻 $t\in(0,1)$ 对所有 $x_t$ 成立，也充要地迫使 $\rho=\pi$。进一步，作者把可训练速度场 $v$ 通过 ODE 推前得到的终端密度 $\rho^v := (\Phi^v_{0\to 1})_\# p_0$ 代入后验，定义得分校准算子 $\mathcal{I}v$ 并建立速度场不动点方程 $v=\mathcal{I}v$（Theorem 3.4）：在温和增长与矩条件下，该方程的唯一解同时满足 $\rho^v=\pi$ 与 $v=v^\pi$。这比仅假设流与密度匹配的既有分析更强，直接排除了虚假不动点，且完全不依赖 SDE 扩散噪声。

**2. 广义得分校准不动点与自生成样本 Stop-Gradient 回归**

为了在不改变唯一解的前提下控制训练信号的数值形态，作者引入两个时间相关系数 $\lambda_t > 0$ 和 $\zeta_t \ge 0$，构造广义得分校准算子 $\mathcal{I}_{\lambda,\zeta}v$，将当前速度预测、条件速度期望和目标得分项线性组合在一起。Theorem 3.5 证明，只要系数满足积分发散条件 $\int_0^{t_0}\frac{\lambda_t}{\lambda_t+\zeta_t}\frac{\kappa_t}{\beta_t^2}\,\mathrm{d}t=\infty$，广义不动点方程 $v=\mathcal{I}_{\lambda,\zeta}v$ 仍唯一锁定 $v=v^\pi$ 与 $\rho^v=\pi$。

关键在于 $\mathcal{I}_{\lambda,\zeta}v$ 具有清晰的条件期望结构。利用当前网络 $v^\theta$ 沿 ODE 生成单个终点 $X_1\sim\rho^\theta$，再抽取独立噪声 $X_0\sim p_0$ 和 $t\sim\operatorname{U}(0,1)$ 构造线性插值 $X_t=\alpha_t X_1+\beta_t X_0$，由贝叶斯公式可知给定 $(t,X_t)$ 时 $X_1$ 恰好服从后验 $p^{\rho^\theta}_{1|t}(\cdot|X_t)$。因此，单样本目标

$$
\mathcal{Y}_{v,\lambda,\zeta}(t,x_t,x_1) := \zeta_t v_{t|1}(x_t|x_1) + (1-\lambda_t-\zeta_t)v_t(x_t) + \lambda_t\left(\frac{\dot{\alpha}_t}{\alpha_t}x_t + \frac{\kappa_t}{\alpha_t}\tau\nabla Q(x_1)\right)
$$

的条件期望恰好等于 $(\mathcal{I}_{\lambda,\zeta}v)_t(x_t)$。训练时对其施加 stop-gradient 并回归 $v^\theta_t(X_t)$，每次更新仅需一次自生成终点采样和一次目标得分计算，彻底免除了多粒子重要性采样以及穿过 ODE 轨迹的反向传播。

**3. 奇异性消除系数调度：抵消源端 $t\to 0$ 发散同时维持唯一性**

在得分项 $\lambda_t\frac{\dot{\alpha}_t}{\alpha_t}x_t + \lambda_t\frac{\kappa_t}{\alpha_t}\tau\nabla Q(x_1)$ 中，由于 $\kappa_t/\alpha_t$ 含有 $1/\alpha_t^2$ 因子而 $\alpha_0=0$，直接取 $\lambda_t=1,\zeta_t=0$ 会在 $t\to 0$ 附近引发严重数值爆炸。作者据此提出解析系数调度（Proposition B.6 与 B.7）：

$$
\lambda_t = \eta\alpha_t^2, \qquad \zeta_t = \eta\min\{C\alpha_t^2, \beta_t^2\}, \qquad \eta > 0.
$$

取 $\lambda_t=\eta\alpha_t^2$ 后，$\lambda_t\dot{\alpha}_t/\alpha_t = \eta\alpha_t\dot{\alpha}_t$ 与 $\lambda_t\kappa_t/\alpha_t = \eta\beta_t(\dot{\alpha}_t\beta_t-\alpha_t\dot{\beta}_t)$ 在整个闭区间 $[0,1]$ 上均连续有界，彻底消除了源端奇异性；同时在 $t$ 充分小时 $\zeta_t \le C\lambda_t$，使得 $\lambda_t/(\lambda_t+\zeta_t) \ge 1/(1+C) > 0$，从而严格满足 Theorem 3.5 的积分发散条件，在工程稳定性与理论唯一性之间取得无损统一。

**4. 有界域精确变量变换：在无约束潜空间保留精确玻尔兹曼目标**

连续控制任务的动作空间通常有界，经仿射缩放后可表示为 $\mathcal{A}=(-1,1)^d$。若直接在流输出端截断或仅套用 $\tanh$ 而不修正密度，诱导出的动作分布会偏离目标 $\pi^Q(a|s)\propto\exp(\tau Q(s,a))$。作者在无约束潜空间 $x\in\mathbb{R}^d$ 上定义流模型，令 $a=\tanh x$，并按变量变换公式把雅可比行列式 $\prod_{i=1}^d(1-\tanh^2 x_i)$ 纳入潜空间目标密度 $\widetilde{\pi}(x)$，推导出简洁的潜空间得分（Proposition 3.6）：

$$
\nabla_x\log\widetilde{\pi}(x) = \tau\nabla_x Q(\tanh x) - 2\tanh x.
$$

注意雅可比修正项 $-2\tanh x$ 不乘以逆温度 $\tau$，且可证明 $Y_1\sim\widetilde{\pi}$ 当且仅当 $\tanh Y_1\sim\pi$。因此在在线 RL 中，SCF 的线性插值、ODE 采样和回归损失都在无约束潜空间中照常进行，仅需把目标得分替换为上述带雅可比修正的潜空间得分（以双评论家最小值 $Q(s,a)=\min_{i\in\{1,2\}} Q^{\omega_i}(s,a)$ 为势能），执行动作时再对终点施加 $\tanh$ 即可。

### 损失函数 / 训练策略
在线 RL 采用标准 off-policy Actor-Critic 框架（Algorithm 1）。双评论家 $Q^{\omega_1},Q^{\omega_2}$ 配合目标网络 $Q^{\bar{\omega}_1},Q^{\bar{\omega}_2}$ 最小化时序差分误差：

$$
\mathcal{L}_Q(\omega_i) := \mathbb{E}_{(s,a,r,s')\sim\mathcal{D},\,a'\sim\pi^\theta(\cdot|s')}\left[\left(Q^{\omega_i}(s,a)-\operatorname{sg}\left(r+\gamma\min_{j\in\{1,2\}}Q^{\bar{\omega}_j}(s',a')\right)\right)^2\right].
$$

策略网络（Actor）使用线性插值 $\alpha_t=t,\beta_t=1-t$ 与系数 $\eta=1,C=10^4$，最小化 stop-gradient 得分校准损失：

$$
\mathcal{L}_{\lambda,\zeta}^{\mathrm{actor}}(\theta) := \mathbb{E}_{s\sim\mathcal{D},\,t\sim\operatorname{U}(0,1),\,X_1\sim\widetilde{\pi}^{\operatorname{sg}(\theta)}(\cdot|s),\,X_t\sim p_{t|1}(\cdot|X_1)}\left[\left\|v_t^\theta(X_t,s)-\operatorname{sg}\left(\mathcal{Y}_{v^\theta,\lambda,\zeta}(t,X_t,X_1;s)\right)\right\|_2^2\right].
$$

实验中，DeepMind Control Suite 使用 2 层 256 单元 MLP（无归一化，Critic 学习率 $10^{-3}$，Actor 学习率 $3\times 10^{-4}$），HumanoidBench 使用 3 层 256 单元 MLP 配合 batch renormalization（Actor/Critic 学习率均为 $3\times 10^{-4}$）；折扣因子 $\gamma=0.99$，目标网络平滑系数 $\nu=0.005$，批量大小 256。SCF 仅用 10 步 ODE 采样（NFE=10），评测时在 DMC 上采用 best-of-32 动作选择、在 HumanoidBench 上采用单样本（$n=1$）。

## 实验关键数据

### 主实验
论文在二维八高斯混合玩具分布（对比 AS、ASBS、BMS、FS）、8 个 DeepMind Control Suite 任务与 6 个 HumanoidBench 高维人形控制任务（对比 SAC 及 DIME、QSM、QFlex、QVPO、MaxEntDP、SDAC、DQS、RFM 共 8 个生成式 RL 基线，均在 5 个随机种子上报告均值与极差）上评估了 SCF。由于论文将回报曲线以折线图形式呈现（正文图 1、图 2 及附录图 3，未附完整数值表），下表汇总了论文明确给出数值的每步训练耗时对比（Table 2，单卡 NVIDIA RTX 5090，batch size 256，1000 步平均）与玩具任务/RL 基准定性结论。

| 算法 | 类别 | walker-run 耗时 (ms/iter) | h1-run 耗时 (ms/iter) | 训练与评测表现摘要 |
|------|------|---------------------------|-----------------------|--------------------|
| SAC | 高斯最大熵基线 | 0.47 | 1.02 | 最快，但高斯策略表达力受限 |
| **SCF (本文)** | **得分校准 ODE 流** | **0.87** | **1.12** | **所有生成式基线中最快；DMC 与 HumanoidBench 均稳居第一梯队** |
| QSM | 值引导采样 | 1.08 | 1.21 | 耗时接近 SCF，但缺乏精确玻尔兹曼不动点表征 |
| QFlex | 值引导采样 | 1.94 | 2.99 | 依赖多步梯度上升引导，h1-run 耗时为 SCF 的 2.67× |
| RFM | 玻尔兹曼目标 | 2.67 | 2.08 | 采用 Stein 控制变量降方差，但仍需重要性采样，耗时 1.86–3.07× |
| SDAC | 玻尔兹曼目标 | 2.43 | 3.15 | 基于 Q 加权噪声估计，耗时约 2.8× |
| DIME | 轨迹反向传播 | 3.24 | 3.33 | 沿采样轨迹反传，耗时约 3.0–3.7× |
| QVPO | 加权回归 | 4.40 | 4.58 | 需采样评估多候选动作，耗时约 4.1–5.1× |
| MaxEntDP | 玻尔兹曼目标 | 6.11 | 6.28 | 多粒子估计开销大，耗时约 5.6–7.0× |
| DQS | 玻尔兹曼目标 | 7.51 | 11.66 | 迭代去噪能量匹配开销最高，耗时达 8.6–10.4× |

在八高斯混合玩具任务（Section 5.1 & Appendix C.1）中，SCF 仅用 50 步 ODE 采样（4 个 SDE 基线均为 100 步），在模式总变差距离（mode TVD）、2-Wasserstein 距离（$W_2$，真值有限样本下界 0.719）和训练耗时三项指标上同时取得最优。

### 消融实验
在 HumanoidBench 的 `h1-run` 任务（5 个随机种子，Appendix D & Figure 4）上，作者针对采样步数（NFE）与回归目标系数调度进行了消融：

| 配置 | 设置说明 | 实验结果 |
|------|----------|----------|
| 默认 SCF | 10 NFE，$\lambda_t=\eta\alpha_t^2,\ \zeta_t=\eta\min\{C\alpha_t^2,\beta_t^2\}$ | 稳定收敛并取得高回报 |
| 减少采样步数 | 6 NFE（其余同默认） | 训练曲线与 10 NFE 接近，性能稳健 |
| 增加采样步数 | 20 NFE（其余同默认） | 训练曲线与 10 NFE 接近，无需高 NFE |
| 去除奇异性消除调度 | $\lambda_t=1,\ \zeta_t=0$，即使截断 $t\sim\operatorname{U}(0.05,1)$ | 所有 5 个种子在前 $2\times 10^6$ 环境步内损失全部超过 $10^{24}$，完全无法学习 |

### 关键发现
- **奇异性消除调度是方法能否工作的决定性因素**：即使把时间截断到 $[0.05,1]$ 避开 $t=0$，不加 $\lambda_t=\eta\alpha_t^2$ 抵消 $1/\alpha_t^2$ 奇异性的版本仍会在全部种子上迅速梯度/损失爆炸（$>10^{24}$），直接印证了理论推导的必要性。
- **极高的计算效率接近传统高斯 SAC**：在 `h1-run` 上，SCF 每步训练仅需 1.12 ms，几乎追平非生成式的 SAC（1.02 ms），比依赖重要性采样的玻尔兹曼基线（RFM 2.08 ms、SDAC 3.15 ms、MaxEntDP 6.28 ms、DQS 11.66 ms）快 1.9× 至 10.4×。
- **对 ODE 采样步数不敏感**：6、10、20 NFE 在高维人形跑步任务上表现相近，意味着确定性流策略在低步数下即可保持高质量动作分布。

## 亮点与洞察
- **用自洽不动点替代未知目标后验均值**：传统玻尔兹曼采样把难点压在“如何无偏估计目标分布的后验均值”上，不得不引入高方差多粒子重要性采样；SCF 反向利用“流诱导密度、密度决定后验”的闭环，把问题变成单样本可构造无偏条件期望的自洽方程，思路非常干净。
- **不靠 SDE 噪声也能保住目标得分监督与唯一不动点**：相比 Flow Sampling 在扩散系数趋零时退化为自复制 CFM，SCF 直接从流匹配与终端得分的精确恒等式出发，不仅严格证明了无预设密度—流一致性时的速度场唯一性，还天然适配低步数确定性 ODE 采样。
- **理论与工程严丝合缝的系数设计**：$\lambda_t=\eta\alpha_t^2$ 与 $\zeta_t=\eta\min\{C\alpha_t^2,\beta_t^2\}$ 的组合既把 $t\to 0$ 的 $1/\alpha_t^2$ 奇异项消成 $[0,1]$ 上的有界光滑函数，又刚好满足唯一性定理所需的积分发散条件，这一思路可直接迁移到其他基于流匹配的能量采样或推理时引导任务。

## 局限与展望
- **理论保证针对不动点而非 stop-gradient 优化收敛性**：论文严格证明了 $v^\pi$ 是 $\mathcal{I}_{\lambda,\zeta}$ 的唯一不动点，但尚未从理论上证明 stop-gradient 半梯度下降在有限步与函数逼近下的全局收敛性或收缩性质。
- **需要目标势能可微且依赖评论家梯度质量**：SCF 每次更新依赖精确的 $\tau\nabla Q(x_1)$，无法直接用于不可微能量或纯黑盒奖励；在在线 RL 早期，若双评论家估计不准或梯度噪声大，可能影响策略拟合质量。
- **实验数值透明度与高维多峰验证仍有提升空间**：正文与附录对八高斯和 14 个 RL 任务均以曲线图/散点图展示，未给出各任务最终回报与玩具指标的完整汇总表，且尚未在更高维物理/分子玻尔兹曼基准或真实机器人任务上验证。

## 相关工作与启发
- **vs RFM / MaxEntDP / SDAC / DQS（玻尔兹曼目标方法）**：它们都在总体最优解上瞄准 $\pi^Q$，但需用多粒子重要性采样估计目标后验均值；SCF 通过自生成单样本与得分校准不动点省去了重要性采样，大幅降低方差与每步耗时（如 h1-run 上比 RFM 快近 2×、比 DQS 快 10×）。
- **vs AS / ASBS / BMS / FS（通用未归一化密度匹配采样器）**：四者均学习 SDE 漂移项且多数缺乏无额外假设下的速度场唯一不动点证明（FS 去掉扩散噪声后甚至丢失得分监督）；SCF 学习确定性 ODE 流，同时给出速度场唯一性定理并在更低 NFE 下取得更优精度。
- **vs DIME / DACER / FlowRL（直接轨迹反传方法）**：它们需要穿过整个采样链反向传播以优化评论家目标，计算与显存负担重；SCF 采用 stop-gradient 回归，仅需一次终点得分求导，训练显著更轻量稳定。

## 评分
- 新颖性: ⭐⭐⭐⭐⭐ 将未归一化密度采样转化为流匹配速度场的得分校准不动点，理论唯一性与单样本无重要性采样实现都很优雅。
- 实验充分度: ⭐⭐⭐⭐☆ 覆盖二维玩具密度与 14 个 DMC/HumanoidBench 任务及 8 个生成式基线和关键消融，但缺少各任务最终指标的汇总数值表及高维科学采样基准。
- 写作质量: ⭐⭐⭐⭐⭐ 理论推导层层递进（密度条件→速度条件→广义系数→有界域变换），附录证明严谨清晰。
- 价值: ⭐⭐⭐⭐⭐ 显著缩小了表达力强的流策略与经典高斯 SAC 之间的训练速度鸿沟，对生成式在线 RL 和基于流的能量采样均有直接实用价值。

<!-- RELATED:START -->

<div class="related-papers" markdown="1">

## 相关论文

- [\[ICML 2026\] Reverse Flow Matching: A Unified Framework for Online Reinforcement Learning with Diffusion and Flow Policies](../../ICML2026/reinforcement_learning/reverse_flow_matching_a_unified_framework_for_online_reinforcement_learning_with.md)
- [\[NeurIPS 2025\] A Theory of Multi-Agent Generative Flow Networks](../../NeurIPS2025/reinforcement_learning/a_theory_of_multi-agent_generative_flow_networks.md)
- [\[ICLR 2026\] Bridging Successor Measure and Online Policy Learning with Flow Matching-Based Representations](../../ICLR2026/reinforcement_learning/bridging_successor_measure_and_online_policy_learning_with_flow_matching-based_r.md)
- [\[AAAI 2026\] Speculative Sampling with Reinforcement Learning](../../AAAI2026/reinforcement_learning/speculative_sampling_with_reinforcement_learning.md)
- [\[ICLR 2027\] Nonstationary Generalized Linear Bandits with Discounted Online Mirror Descent](nonstationary_generalized_linear_bandits_with_discounted_online_mirror_descent.md)

</div>

<!-- RELATED:END -->
