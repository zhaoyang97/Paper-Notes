---
title: >-
  [论文解读] TestBED: An Open-Source Toolkit for Bayesian Experimental Design
description: >-
  [ICLR 2027][优化/理论][贝叶斯实验设计] 本文提出基于 PyTorch 的模块化贝叶斯实验设计（BED）开源工具箱 TestBED，通过解耦任务、设计器、目标函数与优化算法实现了主流方法的统一复现与自由组合，并在 8 个任务上开展大规模受控基准评测，揭示了时间嵌入、策略架构与估计器精度等实现细节往往比算法本身影响更大。
tags:
  - "ICLR 2027"
  - "优化/理论"
  - "贝叶斯实验设计"
  - "开源工具箱"
  - "摊销策略学习"
  - "期望信息增益"
  - "基准评测"
---

[![在线阅读](https://img.shields.io/badge/%E5%9C%A8%E7%BA%BF%E9%98%85%E8%AF%BB-papernotes.org-1f6feb?style=flat-square&logo=readthedocs&logoColor=white)](https://papernotes.org/ICLR2027/optimization/testbed_an_open-source_toolkit_for_bayesian_experimental_design/)  
📖 在 [papernotes.org](https://papernotes.org/ICLR2027/optimization/testbed_an_open-source_toolkit_for_bayesian_experimental_design/) 阅读本文：支持目录导航、公式/图表渲染与全站搜索。

# TestBED: An Open-Source Toolkit for Bayesian Experimental Design

**会议**: ICLR 2027  
**arXiv**: [2611.06633](https://arxiv.org/abs/2611.06633)  
**代码**: [https://github.com/testbed-benchmark/testbed](https://github.com/testbed-benchmark/testbed)  
**领域**: 优化/理论  
**关键词**: 贝叶斯实验设计, 开源工具箱, 摊销策略学习, 期望信息增益, 基准评测  
**网页版**: [https://papernotes.org/ICLR2027/optimization/testbed_an_open-source_toolkit_for_bayesian_experimental_design/](https://papernotes.org/ICLR2027/optimization/testbed_an_open-source_toolkit_for_bayesian_experimental_design/)  

## 一句话总结
本文提出基于 PyTorch 的模块化贝叶斯实验设计（BED）开源工具箱 TestBED，通过解耦任务、设计器、目标函数与优化算法实现了主流方法的统一复现与自由组合，并在 8 个任务上开展大规模受控基准评测，揭示了时间嵌入、策略架构与估计器精度等实现细节往往比算法本身影响更大。

## 研究背景与动机
贝叶斯实验设计（Bayesian Experimental Design, BED）为科学发现与工业决策中的数据采集提供了严谨的理论框架。近年来，随着摊销优化（如 DAD）、变分推断（如 JointVarPost）、强化学习（如 RL-BOED）以及任务驱动决策（如 ActionBED）等技术的引入，序列式策略驱动的 BED 方法进展迅速，并在心理学、量子物理与药物研发等领域崭露头角。然而，前沿方法在实际应用中的渗透率依然很低，领域专家往往不得不在零散的科研代码库之间疲于奔命，甚至从头重造轮子。

这种困境的根源在于 BED 社区长期缺乏标准化的软件基础设施与受控评测基准。一方面，现有开源工具（如 Pyro 的 `contrib.oed`、acebayes 或 PyOED）要么停留在固定设计或线性高斯近似阶段，完全不支持现代摊销策略学习；另一方面，不同论文往往各自搭建整套训练与仿真脚手架，且在离散观测、截断似然、非无记忆动力学系统等特殊设定下各自为战。更棘手的是，各篇论文评测所用的任务子集、实验步长、策略网络架构和算力预算各不相同，导致外界根本无法分辨某个新方法的收益究竟源于核心算法创新，还是仅仅换了一个更好的神经网络或更长的训练时间。

借助 PyTorch 成熟的自动微分与分布变换生态，将 BED 流程抽象为正交、可自由拼装的软件原语已成为可能。**核心 idea：将贝叶斯实验设计解耦为任务（Task）、设计器（Designer）、目标函数（Objective）与优化算法（Algorithm）四个极简抽象接口，并辅以 Hook 扩展机制与通用 REINFORCE 梯度估计器，从而在统一框架下实现全量方法的受控对比与新组合的快速探索。**

## 方法详解

### 整体框架
TestBED 围绕「模块化」与「可扩展性」两大原则组织整个序列实验设计流水线。给定一个定义先验与观测模型的任务，设计器在 $T$ 轮交互中逐步提出实验设计并收集观测历史，形成完整的轨迹（Rollout）；随后目标函数基于轨迹计算期望效用或信息增益界，再由独立的优化算法更新设计器参数。整个流程支持在不同阶段插入轻量 Hook 以记录辅助量（如后验近似或下游动作），从而无需重写循环即可兼容从静态设计到深度强化学习的各类范式。

```mermaid
%%{init: {'flowchart': {'rankSpacing': 24, 'nodeSpacing': 28, 'padding': 6, 'wrappingWidth': 400}}}%%
flowchart TD
    A["Task 抽象与设计先验<br/>定义 p(θ)、p(y|θ,x,h) 与可行设计空间"] --> B["Designer、Rollout 与 Hook<br/>T 步交互采集历史并挂载辅助计算"]
    B --> C["统一效用目标与 REINFORCE<br/>计算 sPCE / BA 界或下游损失及梯度"]
    C --> D["算法解耦与可复现 Recipe<br/>独立优化器更新参数并统一协议评测"]
    D -->|参数更新与迭代训练| B
```

### 关键设计

**1. Task 抽象与设计先验：统一异构概率模型与约束设计空间**

BED 应用横跨连续、离散、显式、隐式以及带状态转移的动力学系统，以往每新增一个任务都不得不重写批处理广播与约束映射逻辑。TestBED 将问题定义收束到 `Task` 基类：用户只需声明参数、设计与观测的事件形状，提供先验分布与观测采样函数（显式模型再补充对数似然），其余的张量广播与安全检查均由基类自动接管。

为了让不同方法都能无缝处理有界或非均匀设计空间，每个 `Task` 还内置了继承自 PyTorch 分布类的设计先验 $p(x)$（如无约束高斯、`Box` 均匀分布或面向有限候选池的 `EmpiricalDistribution`）。它一方面为随机基线提供采样源，另一方面通过双射变换把策略网络输出的无约束潜变量映射到合法物理设计空间，既保留了变量代换雅可比行列式，又避免策略网络直接面对跨任务量纲剧烈变化的问题。

**2. Designer、Rollout 与 Hook：用统一交互循环兼容多元策略范式**

不同 BED 方法在如何生成实验序列上差异显著，但本质上都遵循「依据历史选设计 → 查询环境得观测 → 更新状态」的 $T$ 步循环。TestBED 在 `Designer` 基类中固化了这一通用 Rollout 流程，子类只需实现单步决策函数 `_step_design(state)` 即可派生出随机、静态、逐步序贯或神经网络策略设计器（`PolicyDesigner`），并内置了 Attention（TNP 风格）与 DeepSets 两类即用型策略网络。

为了应对需要额外计算的现代方法，Rollout 循环在关键节点暴露了 Hook 机制，允许外部逻辑在不改写主循环的前提下读写 `RolloutState`。例如，ActionBED 只需在轨迹结束时挂载一个 Hook 调用动作网络输出参数预测，JointVarPost 同样可通过 Hook 挂载变分后验评估，最终打包为干净的 `Rollout` 对象交由下游目标函数消费；只有像 ALINE 这样大幅改动候选池交互机制的方法才需继承自定义子类。

**3. 统一效用目标与非重参数化 REINFORCE：打通离散与截断似然的梯度瓶颈**

TestBED 将所有 BED 目标统一为轨迹上的期望效用形式，即 $\mathcal{U}(\pi) = \mathbb{E}_{p(\theta, h_T \mid \pi)}[U(\theta, h_T)]$，并将期望信息增益（EIG）视作其中的特例。目标模块直接接收 `Rollout` 计算高效可扩展的 sPCE 下界、sNMC 上界、Barber-Agakov 变分下界或下游预测损失，其中与用户配置强相关的辅助量由 Rollout 携带，而像对比样本这类纯估算细节则封装在目标内部。

针对离散观测（如时间折扣任务的二元选择）或带端点截断的观测（如 CES 任务的 Sigmoid 截断），常规路径梯度（pathwise gradient）要么不存在，要么遗漏截断概率对设计的导数项。为此，作者为确定性策略下的 JointVarPost 与 ActionBED 分别推导了新的 REINFORCE 得分函数梯度估计器（附带留一法控制变量基线）。以 ActionBED 为例，当设计策略 $\pi_{\mathcal{X}}^{\phi}$ 确定且观测对数似然对设计可微时，下游损失 $\mathcal{L}(\phi)$ 的梯度可写为：

$$\frac{\mathrm{d}\mathcal{L}}{\mathrm{d}\phi} = \mathbb{E}_{p(\theta)p(h_T \mid \theta, \pi_{\mathcal{X}}^{\phi})}\!\left[\ell\big(\pi_{\mathcal{A}}^{\phi}(h_T), \theta\big)\frac{\mathrm{d}}{\mathrm{d}\phi}\log p(h_T \mid \theta, \pi_{\mathcal{X}}^{\phi}) + \frac{\mathrm{d}}{\mathrm{d}\phi}\ell\big(\pi_{\mathcal{A}}^{\phi}(h_T), \theta\big)\right]$$

类似地，在 JointVarPost 中变分后验参数 $\psi$ 仅走常规路径梯度做摊销极大似然拟合，而设计策略参数 $\phi$ 则结合得分函数项与奖励对设计的全导数更新。这一贡献使 JointVarPost 和 ActionBED 首次在无须松弛观测模型的前提下原生适用于离散与截断任务。

**4. 算法解耦与可复现 Recipe：隔离实现细节并支持公平受控评测**

即便使用相同的静态或神经网络设计器，初始化、学习率调度、约束处理与优化范式（如端到端随机梯度 vs. SAC 强化学习）都会显著改变最终表现。TestBED 将优化算法从设计器中剥离，统一提供检查点、日志记录与超参搜索基础设施，并将完整的组件组合固化为可复现的 Recipe（原生兼容 Hydra 与 Weights & Biases）。

得益于这一解耦，研究者可以在固定策略网络结构、算力预算与随机种子的前提下，精确控制单一变量开展消融（例如给传统的 DeepSets 加上时间嵌入，或将 DAD 与 JointVarPost 置于完全相同的 Attention 编码器下对比），彻底剥离方法本身与工程实现带来的混淆效应。

### 损失函数 / 训练策略
在统一基准评测中，除随机基线外，各方法涵盖三类主流训练目标：一是以 DAD、静态设计和 RL-BOED 为代表的 sPCE 对比下界（其中 RL-BOED 将其拆解为逐步望远镜式稠密奖励并用 SAC 优化，$L=10^5$）；二是以 JointVarPost 为代表的 Barber-Agakov 变分下界 $\mathbb{E}[\log q_\psi(\theta\mid h_T) - \log p(\theta)]$，采用 10 分量（及消融用的 1 分量）条件高斯混合模型配合任务专属支集双射变换，与策略网络从零联合训练；三是以 ActionBED 为代表的下游决策损失，包含均方误差（MSE）以及兼顾原始尺度与对数精细尺度的组合均方误差（CMSE），后者对坐标误差 $e_i$ 定义为 $\frac{1}{d_\Theta}\sum_i (e_i^2 + \log(e_i^2 + \epsilon))$（$\epsilon=10^{-6}$），并在时间折扣与 CES 任务上预测 $\log\theta$（记作 MSE-L / CMSE-L）。

为保证公平，除 ALINE 因专属结构按参数量对齐（策略约 647K）外，所有策略方法共享同一套 3 层 4 头预归一化 Transformer 策略网络（约 646K–663K 参数），并在单块 NVIDIA GH200 Superchip 上统一训练 12 小时（5 个随机种子）。最终评测采用空前规模的 $L=10^9$ 对比样本与 $N=2{,}048$ 条外层轨迹同时计算 sPCE 下界与 sNMC 上界，使上下界之差在多数任务上小于种子间标准误；下游 MSE 则通过在冻结设计器上从零重训一个 3 层 GELU MLP（在 $8{,}192$ 条轨迹上评估）得到。

## 实验关键数据

### 主实验
TestBED 在 8 个涵盖连续/离散、静态/动力学、可交换/非可交换的多样化任务上评测了 7 类方法。下表汇总了各方法在全部 8 个任务上的 EIG 上界（sNMC，$L=10^9, N=2{,}048$，5 种子均值 ± 标准误；sPCE 下界与之高度紧致）：

| 任务 (步长 $T$) | Random | Static | DAD | JointVarPost ($m=10$) | ALINE | RL-BOED | ActionBED (MSE / CMSE*) |
|---|---|---|---|---|---|---|---|
| Location Finding ($30$) | $8.300 \pm 0.019$ | $8.867 \pm 0.013$ | $14.359 \pm 0.228$ | $18.775 \pm 0.298$ | $14.723 \pm 0.034$ | $12.190 \pm 0.022$ | $12.000$ / **$20.034 \pm 0.114$** |
| CES ($10$) | $9.786 \pm 0.101$ | $11.350 \pm 0.148$ | $12.705 \pm 0.853$ | $14.380 \pm 0.295$ | $14.754 \pm 0.042$ | $15.193 \pm 0.183$ | **$16.239 \pm 0.317$** / $13.677$ |
| Temporal Disc. ($20$) | $2.061 \pm 0.018$ | $2.572 \pm 0.011$ | **$4.811 \pm 0.031$** | $4.612 \pm 0.045$ | $4.499 \pm 0.057$ | $4.233 \pm 0.022$ | $3.371$ / $4.712 \pm 0.044$ |
| Pharmacokinetic ($10$) | $3.370 \pm 0.018$ | $4.053 \pm 0.018$ | **$4.079 \pm 0.008$** | $4.041 \pm 0.014$ | $3.808 \pm 0.005$ | $4.005 \pm 0.025$ | $2.754$ / $3.710 \pm 0.058$ |
| Michaelis-Menten ($20$) | $4.975 \pm 0.010$ | $5.978 \pm 0.015$ | **$6.010 \pm 0.009$** | $5.914 \pm 0.073$ | $5.984 \pm 0.017$ | $5.946 \pm 0.007$ | $5.627$ / $5.492 \pm 0.137$ |
| Stoch. Pendulum ($50$) | $2.340 \pm 0.016$ | **$3.982 \pm 0.018$** | $3.952 \pm 0.027$ | $3.890 \pm 0.036$ | $2.633 \pm 0.023$ | $3.891 \pm 0.015$ | $3.939$ / $3.957 \pm 0.015$ |
| Cart Pole ($50$) | $4.728 \pm 0.020$ | $7.148 \pm 0.018$ | **$7.186 \pm 0.017$** | $7.047 \pm 0.021$ | $4.736 \pm 0.043$ | $6.885 \pm 0.092$ | $6.721$ / $6.725 \pm 0.031$ |
| Double Pendulum ($50$) | $8.471 \pm 0.021$ | **$12.317 \pm 0.041$** | $12.050 \pm 0.169$ | $11.572 \pm 0.056$ | $8.070 \pm 0.106$ | $11.594 \pm 0.022$ | $11.332$ / $11.256 \pm 0.071$ |

*注：CES 与 Temporal Discounting 两行中 ActionBED 对应对数尺度目标 MSE-L / CMSE-L。此外，JointVarPost 单分量版本 ($m=1$) 在 Location Finding ($18.879$) 与 CES ($15.276$) 上甚至略高于 $m=10$。*

在下游参数估计 MSE 指标上（冻结设计器后重训独立 MLP，越低越好），EIG 与下游效用的排序出现明显分化。下表节选了 4 个代表性任务的下游 MSE 对比：

| 任务 | Static | DAD | JointVarPost ($m=10$ / $m=1$) | ALINE | ActionBED (MSE*) | ActionBED (CMSE*) |
|---|---|---|---|---|---|---|
| Location Finding | $0.090 \pm 0.001$ | $0.068 \pm 0.015$ | $0.030$ / $0.021 \pm 0.003$ | $0.0512 \pm 0.0005$ | **$0.009 \pm 0.0004$** | $0.019 \pm 0.001$ |
| Pharmacokinetic | $0.624 \pm 0.021$ | $0.734 \pm 0.046$ | $0.523$ / **$0.375 \pm 0.006$** | $0.477 \pm 0.007$ | $0.490 \pm 0.054$ | $0.390 \pm 0.013$ |
| CES ($\log\theta$) | $0.532 \pm 0.032$ | $0.311 \pm 0.035$ | $0.266$ / $0.141 \pm 0.012$ | $0.860 \pm 0.010$ | **$0.053 \pm 0.004$** | $0.178 \pm 0.027$ |
| Double Pendulum | $0.000201$ | $0.000200$ | $0.000218$ / $0.000180$ | $0.0027$ | $0.000146$ | **$0.000128 \pm 0.000005$** |

### 消融实验
在 Location Finding 上固定 12 小时算力预算，对策略网络结构（Attention vs. DeepSets）与是否加入时间嵌入（$+$ time vs. $-$ time）开展受控消融（报告 sPCE 下界 / sNMC 上界）：

| 方法 | Attention ($+$ time) | Attention ($-$ time) | DeepSets ($+$ time) | DeepSets ($-$ time) |
|---|---|---|---|---|
| DAD | $14.334$ / $14.359$ | $5.654$ / $5.654$ | **$15.423$ / $15.587$** | $12.051$ / $12.052$ |
| RL-BOED | $12.188$ / $12.190$ | $12.121$ / $12.122$ | $12.017$ / $12.018$ | $12.058$ / $12.059$ |
| ActionBED (CMSE) | **$18.563$ / $20.034$** | $9.418$ / $9.418$ | $15.818$ / $16.144$ | $9.579$ / $9.579$ |

针对 sPCE 训练中「对比样本数 $L$ 带来的估计精度 vs. 更新步数」权衡，在 Location Finding 上固定 3 小时预算训练 DAD：

| 对比样本数 $L$ | EIG 下界 (sPCE) | EIG 上界 (sNMC) | 平均梯度更新步数 | 说明 |
|---|---|---|---|---|
| $256$ | $12.568 \pm 0.084$ | $12.571 \pm 0.085$ | $28{,}355.8$ | 严重饱和，低于平台约 $2$ nats |
| $1{,}024$ | $13.683 \pm 0.184$ | $13.691 \pm 0.186$ | $27{,}448.0$ | 估计信号明显改善 |
| $2{,}048$ | $13.982 \pm 0.125$ | $13.992 \pm 0.127$ | $24{,}954.6$ | 仍未完全饱和消除 |
| $4{,}096$ | **$14.615 \pm 0.175$** | **$14.637 \pm 0.179$** | $20{,}571.2$ | 进入性能平台期 |
| $16{,}384$ | $14.600 \pm 0.059$ | $14.623 \pm 0.060$ | $10{,}216.6$ | 步数减半但性能与 $L=4{,}096$ 持平且方差更低 |

此外，在 Temporal Discounting 上针对 JointVarPost 变分族支集变换的消融（表 15）显示，将高斯混合定义在无约束空间 $(\log k, \alpha)$ 并经指数映射推前到 $k>0$ 后，训练出的策略 EIG 从 $4.327 \pm 0.081$ 显著提升至 $4.561 \pm 0.057$ nats。

### 关键发现
- **时间嵌入至关重要且有理论根基**：即便在观测可交换的 Location Finding 任务上，移除时间嵌入也会让 Attention 架构下的 ActionBED 从 $20.034$ 暴跌至 $9.418$ nats，DAD 从 $14.359$ 跌至 $5.654$ nats；而给传统的 DeepSets 补上时间嵌入即可让 DAD 提升超过 $3.5$ nats。其本质在于有限步长序列 BED 是有限时域 MDP，最优策略天然依赖剩余步数，而池化与层归一化会阻碍网络隐式计数。RL-BOED 因使用逐步稠密奖励与独立 Critic 做时间信用分配，故对显式时间嵌入不敏感。
- **没有通吃所有任务的「万能算法」，且简单基线不容小觑**：精调后的静态设计（Static）在 Stochastic Pendulum 与 Double Pendulum 上分别拿到 $3.982$ 与 $12.317$ nats 的最高 EIG，在 Pharmacokinetic、Michaelis-Menten 和 Cart Pole 上也逼近最优自适应策略，暴露出部分流行动力学基准在区分自适应策略方面的局限性。
- **EIG 与下游效用存在显著背离，且间接目标有时反超直接目标**：在 Pharmacokinetic 上，直接最小化 MSE 的 ActionBED (MSE) 下游 MSE 为 $0.490$，反而逊于用 CMSE 训练的 ActionBED ($0.390$) 以及以 EIG 为目标的单分量 JointVarPost ($0.375$)；而在 Location Finding 上，ActionBED (CMSE) 以 $20.034$ nats 拿到最高 EIG，却在下游 MSE 上低于 ActionBED (MSE)。
- **对比样本数 $L$ 存在显著不对称性**：在固定算力预算下，$L$ 选得过小导致的 sPCE 上界饱和（$\log(L+1)$）危害远大于 $L$ 过大导致的步数减少；即便 $L=16{,}384$ 使更新步数减半，最终策略质量也未出现退化，说明训练期应优先保障 EIG 估计器精度而非盲目堆叠迭代次数。
- **ALINE 在连续高维动力学任务上表现挣扎**：尽管复现精度与原论文完全一致（表 11），但受限于有限候选设计池采样以及策略梯度仅以单步即时奖励加权的短视特性，ALINE 在三项动力学系统任务上均大幅落后，甚至在 Double Pendulum 上低于随机基线。

## 亮点与洞察
- **「架构与实现细节即方法定义」的实证揭示**：文章利用模块化工具箱把原本混杂在各篇论文里的架构、时间嵌入、预算与算法彻底剥离，证明一个简单的时间嵌入或支集双射变换带来的收益常常压过算法范式的切换。这一洞察直接提醒研究者：未来评估 BED 新方法时，必须将策略架构、估计器精度和算力分配纳入方法规范而非视作无关细枝末节。
- **面向非重参数化似然的通用 REINFORCE 推导**：针对 ActionBED 与 JointVarPost 在离散/截断观测上无法直接反传路径梯度的痛点，作者给出了确定性策略下的严格得分函数梯度公式，使两类强基线得以在不破坏原模型似然的前提下完整覆盖全量基准。
- **Hook 驱动的 Rollout 扩展范式**：通过在不修改主交互循环的前提下于关键时间步暴露 Hook 接口，TestBED 巧妙化解了「既要统一评测接口、又要容纳动作头/后验头/中间奖励等异构需求」的工程矛盾，该设计可直接迁移至离线/在线强化学习及主动学习评测框架中。
- **JointVarPost 的重新发现**：这一在既有文献中常被忽视的变分下界方法，在配齐现代 Attention 架构、正确支集变换与同等算力后展现出极强竞争力（且单分量 $m=1$ 在多项任务的下游 MSE 上甚至优于 $m=10$），同时避免了 sPCE 的对比轴显存瓶颈。

## 局限与展望
- **部分方法需修改任务边界且无法完全对齐总参数量**：由于 RL-BOED 在无界设计空间上训练不稳定、ALINE 依赖有限候选池，评测时不得不为二者人为加上有界设计盒；此外，JointVarPost、RL-BOED 与 ActionBED 均需训练额外辅助网络（后验网/Critic/动作网），只能对齐策略网络容量而无法严格对齐总参数量。
- **基准任务尚未覆盖隐式无似然模型与高维复杂场景**：虽然 `Task` 接口支持无似然隐式模型，但本文 8 个基准任务全部拥有显式可微的对数似然（且参数维度 $\le 4$），未能对隐式 BED 方法（如 iDAD）或高维物理场/大语言模型交互实验设计进行受控评测。
- **现有流行动力学基准的区分度不足**：静态设计在三个动力学任务上的强势表现表明，现有基准的初始设定或步长可能不足以充分考验长期闭环适应能力，社区亟需设计真正依赖多步探索与信念更新的高区分度新基准任务。
- **训练目标与下游效用之间的理论桥梁有待建立**：为什么 CMSE 或单分量 JointVarPost 在下游 MSE 指标上能反超直接优化 MSE 的模型，以及变分族复杂度如何影响策略优化的动态过程，均值得后续深入分析。

## 相关工作与启发
- **vs Pyro (`pyro.contrib.oed`)**：Pyro 作为通用概率编程语言仅提供了若干固定设计的 EIG 估计器且自 2020 年起几乎停止维护，缺乏任务、设计策略与序列 Rollout 的一等抽象；TestBED 专为现代摊销与序列 BED 打造，支持端到端策略训练、强化学习与跨方法受控基准测试。
- **vs PyOED / acebayes / Optbayesexpt**：这些工具分别局限于高斯/线性化反问题、坐标交换算法或传统非摊销序贯更新；TestBED 全面覆盖深度神经网络摊销策略，同时保留对静态和序贯设计器的统一兼容。
- **vs DAD / RL-BOED / ALINE / ActionBED 单篇科研代码库**：既有单篇工作各自绑定特定网络与任务变体，难以横向归因；TestBED 不仅忠实复现了这些代表方法，还通过模块化组合和新的 REINFORCE 估计器填补了既有文献中的方法-任务评测空白。

## 评分
- 新颖性: ⭐⭐⭐⭐ [工程抽象与受控消融极具穿透力，并为 JointVarPost 与 ActionBED 补齐了非重参数化 REINFORCE 梯度估计，虽非全新算法范式但方法论洞见扎实]
- 实验充分度: ⭐⭐⭐⭐⭐ [覆盖 8 类异构任务、7 类方法、12 小时 GH200 等算力对齐及 $L=10^9$ 超高精度 EIG 上下界评测，附带严谨的架构、时间嵌入与对比样本消融]
- 写作质量: ⭐⭐⭐⭐⭐ [结构清晰克制，正文与附录的数学推导、超参细节及负向结果分析极其透明详尽，堪称基准与工具箱论文的典范]
- 价值: ⭐⭐⭐⭐⭐ [填补了现代摊销 BED 领域长期缺失的标准化开源基础设施空白，其关于时间嵌入、静态基线与目标背离的结论对社区后续研究具有直接指导意义]

<!-- RELATED:START -->

<div class="related-papers" markdown="1">

## 相关论文

- [\[ICLR 2026\] DiffBED: Scaling Bayesian Experimental Design to High-Dimensions](../../ICLR2026/optimization/diffbed_scaling_bayesian_experimental_design_to_high-dimensions.md)
- [\[ICLR 2027\] Online Automated Algorithm Design with Large Language Models](online_automated_algorithm_design_with_large_language_models.md)
- [\[ICLR 2027\] Search Hardness-Aware LLM-Based Problem Formulation for Expensive Simulation-Driven Design](search_hardness-aware_llm-based_problem_formulation_for_expensive_simulation-dri.md)
- [\[ICLR 2027\] Agentic Bayesian Optimization through Surrogate-Augmented Autoresearch](agentic_bayesian_optimization_through_surrogate-augmented_autoresearch.md)
- [\[ICLR 2027\] HapBO: Harnessed α–π Bayesian Optimization via Expert Natural Language Priors](hapbo_harnessed_απ_bayesian_optimization_via_expert_natural_language_priors.md)

</div>

<!-- RELATED:END -->
