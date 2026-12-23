---
title: >-
  [论文解读] An analysis of Mirror-Descent Soft Actor-Critic
description: >-
  [ICLR 2027][强化学习][Soft Actor-Critic] 本文首次对连续有界动作空间中采用压缩高斯策略、且每步仅做单步投影梯度更新的种群级 Soft Actor-Critic（SAC）给出了有限时间收敛保证，证明当目标策略由策略镜像下降（PMD）而非经典 Gibbs 分布生成时，在由勒让德微分算子刻画的 Critic 曲率条件下可获得 $\mathcal{O}(N^{-1/5})$ 最佳迭代收敛率，且镜像下降步长 $\lambda$ 能直接压制 Actor 追踪误差。
tags:
  - "ICLR 2027"
  - "强化学习"
  - "Soft Actor-Critic"
  - "策略镜像下降"
  - "熵正则化"
  - "压缩高斯策略"
  - "收敛性分析"
---

[![在线阅读](https://img.shields.io/badge/%E5%9C%A8%E7%BA%BF%E9%98%85%E8%AF%BB-papernotes.org-1f6feb?style=flat-square&logo=readthedocs&logoColor=white)](https://papernotes.org/ICLR2027/reinforcement_learning/an_analysis_of_mirror-descent_soft_actor-critic/)  
📖 在 [papernotes.org](https://papernotes.org/ICLR2027/reinforcement_learning/an_analysis_of_mirror-descent_soft_actor-critic/) 阅读本文：支持目录导航、公式/图表渲染与全站搜索。

# An analysis of Mirror-Descent Soft Actor-Critic

**会议**: ICLR 2027  
**arXiv**: [2609.35466](https://arxiv.org/abs/2609.35466)  
**OpenReview**: [https://openreview.net/forum?id=QIsLeS9PxV](https://openreview.net/forum?id=QIsLeS9PxV)  
**领域**: 强化学习  
**关键词**: Soft Actor-Critic, 策略镜像下降, 熵正则化, 压缩高斯策略, 收敛性分析  
**网页版**: [https://papernotes.org/ICLR2027/reinforcement_learning/an_analysis_of_mirror-descent_soft_actor-critic/](https://papernotes.org/ICLR2027/reinforcement_learning/an_analysis_of_mirror-descent_soft_actor-critic/)  

## 一句话总结
本文首次对连续有界动作空间中采用压缩高斯策略、且每步仅做单步投影梯度更新的种群级 Soft Actor-Critic（SAC）给出了有限时间收敛保证，证明当目标策略由策略镜像下降（PMD）而非经典 Gibbs 分布生成时，在由勒让德微分算子刻画的 Critic 曲率条件下可获得 $\mathcal{O}(N^{-1/5})$ 最佳迭代收敛率，且镜像下降步长 $\lambda$ 能直接压制 Actor 追踪误差。

## 研究背景与动机
Soft Actor-Critic（SAC）是连续动作空间熵正则化强化学习中最具代表性的离策略方法之一。在实际实现中，SAC 往往采用带 $\tanh$ 压缩变换的高斯策略（squashed Gaussian）来强制满足有界动作空间约束，并通过反向 KL 散度将策略投影到由 Critic 诱导的 Gibbs 目标分布上；而且每次策略更新并不会精确求解该投影子问题，而是只对不断变化的目标做一步或少数几步梯度下降。

这种实用形态与现有理论分析之间存在明显鸿沟。一方面，现有策略镜像下降（Policy Mirror Descent, PMD）的指数收敛结果大多建立在抽象策略空间或精确投影之上，难以直接覆盖参数化压缩高斯策略和单步不精确更新；另一方面，反向 KL 目标本身通常非凸，加上 $\tanh$ 变换会导致策略对数密度在动作空间边界 $(-1,1)^M$ 附近无界，使依赖有界对数密度的经典性能差分引理和常规策略梯度正则性假设直接失效。此外，经典的 Gibbs 目标随 Critic 变化可能剧烈跳变，导致只做单步梯度的 Actor 难以紧跟目标。

本文从种群级（population-level）形式化切入，用带近端 KL 惩罚的策略镜像下降目标替换经典 Gibbs 目标，系统研究单步投影梯度 Actor 更新的几何性质与动态追踪行为。**核心 idea：利用推前测度下反向 KL 的不变性，将压缩高斯 Actor 目标的 Hessian 曲率刻画为熵曲率与 Critic 经勒让德微分算子作用后的对抗曲率之差，从而导出强凸与光滑的充分条件，并证明 PMD 步长 $\lambda$ 能直接控制目标漂移与追踪误差，在权衡策略改进速度与追踪精度后建立 $\mathcal{O}(N^{-1/5})$ 有限时间收敛率。**

## 方法详解

### 整体框架
本文在无限期折扣熵正则化 MDP $(S, A, P, c, \gamma)$ 上展开分析，其中状态空间 $S$ 为任意 Polish 空间，动作空间为有界开立方体 $A = (-1,1)^M$，熵正则化温度为 $\tau > 0$。Actor 策略类 $\Pi_\Sigma$ 定义为固定对角协方差 $\Sigma$、线性均值参数化 $m_w(s) = x(s)^\top w$（$w \in \mathfrak{B}(\mathrm{R})$）的高斯分布经逐分量 $\tanh$ 推前（push-forward）得到的压缩高斯策略。

算法每轮迭代 $n$ 包含三个环节：首先由误差至多为 $\varepsilon_{\mathrm{crit}}$ 的 Critic 预言机给出当前策略的 $Q$ 函数估计 $\widehat{Q}^n$；接着按指数滑动平均方式更新回放分布 $\rho_{n+1} = (1-\chi\lambda)\rho_n + \chi\lambda d_\rho^{\pi_{w^n}}$；同时构造递推演化的镜像下降目标策略 $\pi^{n+1}$，并在欧氏球 $\mathfrak{B}(\mathrm{R})$ 上对反向 KL 目标 $J_{n+1}(w, \pi^{n+1})$ 执行单步投影梯度下降得到 $w^{n+1}$。整个理论分析由四块环环相扣的结论组成：先建立无界对数密度下的性能差分与误差分解，再通过勒让德算子给出目标强凸光滑条件，随后定量对比 PMD 目标与 Gibbs 目标的 Actor 追踪误差，最终联合优化 $\lambda$ 得到全局有限时间收敛率。

```mermaid
%%{init: {'flowchart': {'rankSpacing': 24, 'nodeSpacing': 28, 'padding': 6, 'wrappingWidth': 400}}}%%
flowchart TD
    A["当前 Actor 参数 w^n<br/>与 Critic 估计 Q̂^n"] --> B["策略镜像下降目标与回放演化<br/>递推生成 π^{n+1} 与 ρ_{n+1}"]
    B --> C["单步投影梯度 Actor 更新<br/>反向 KL 目标 J_{n+1}(w, π^{n+1})"]
    C --> D["勒让德算子曲率条件<br/>保证强凸与光滑"]
    D --> E["Actor 追踪误差界与收敛权衡<br/>选 λ ∝ N^{-4/5} 得 O(N^{-1/5})"]
```

### 关键设计

**1. 压缩高斯策略的推前形式化与有界熵处理：绕开边界对数密度无界障碍**

压缩高斯策略在动作边界 $\pm 1$ 附近会出现 Jacobian 行列式趋近于 0 的现象，导致对数密度 $\log(d\pi_w/d\Lambda)$ 无界，从而让标准熵正则化 MDP 的性能差分引理无法直接套用。作者通过推前测度 $\pi_w = (\tanh)_\# q_w$ 对 SAC 策略类进行严格测度论建模，并证明尽管对数密度在边界发散，但只要参数位于有界球 $w \in \mathfrak{B}(\mathrm{R})$ 且特征算子范数有界，策略微分熵 $\mathrm{H}(\pi_w(\cdot|s))$ 在整个状态空间上一致有下界 $-K_{\Sigma,\mathrm{R}}$。

基于这一一致有界熵性质，作者重新证明了适用于无界对数密度策略的性能差分引理，并结合 Pinsker 不等式证明目标策略与压缩高斯 Actor 之间的熵差可由它们反向 KL 散度的平方根控制（$|\mathrm{H}(\pi_{w^n}) - \mathrm{H}(\pi^n)| \le C_{\mathrm{KL}}\sqrt{\mathrm{KL}(\pi_{w^n}|\pi^n)}$）。由此，定理 1 将最佳迭代价值次优度分解为底层镜像下降进度项 $\mathcal{O}(\frac{1}{\lambda n} + \lambda)$、Actor 追踪误差均方根项，以及由 Critic 误差与压缩高斯表示误差共同构成的不可约近似误差 $\varepsilon_{\mathrm{approx}}(n)$。

**2. 策略镜像下降目标与指数滑动回放分布：用步长 $\lambda$ 联控策略与数据漂移**

经典 SAC 直接以 Gibbs 分布 $\pi_{\mathrm{G}}^{n+1} \propto \exp(-\widehat{Q}^n/\tau)$ 作为反向 KL 投影目标，而本文研究的镜像下降目标 $\pi^{n+1}$ 在每次迭代中对前一个目标施加 $\frac{1}{\lambda}\mathrm{KL}(m|\pi^n)$ 近端惩罚。从均匀初始策略 $\pi^0 = \Lambda$ 递推展开后，其密度形式等价于对历史所有 Critic 估计做指数衰减加权平均的 Boltzmann 分布，权重由 $1-\tau\lambda$ 控制，当 $\lambda = 1/\tau$ 时精确退化为经典 Gibbs 目标。

为刻画离策略经验回放缓冲区的缓慢演化，作者将状态采样分布 $\rho_n$ 建模为历史策略占用测度 $d_\rho^{\pi_{w^j}}$ 的指数滑动混合，混合系数与 $\chi\lambda$ 成正比。这一耦合设计保证在任意时刻都有 $\rho_n \ge (1-\gamma)\rho$，既维持了初始特征协方差正定性在所有迭代中的下界传递，又使相邻两轮回放分布的变化量受控于 $\mathcal{O}(\chi\lambda)$。

**3. 勒让德微分算子刻画的强凸与光滑条件：驯服非凸反向 KL 目标**

即便策略均值是参数 $w$ 的线性函数，由于 $\tanh$ 非线性和一般 Critic 函数的存在，反向 KL 目标 $w \mapsto J_n(w, \pi^n)$ 在一般情况下仍然是非凸的。作者利用双射推前保持 KL 不变的性质，将反向 KL 损失从动作空间 $A$ 拉回无约束高斯空间 $\mathbb{R}^M$，发现损失函数关于高斯变量 $u$ 的 Hessian 恰好拆成两部分：来自 $\tanh$ 变换与微分熵的正定项 $2D(a)$，以及来自加权 Critic 经非线性算子 $\mathcal{T}$ 作用后的曲率项。

$$
(\mathcal{T}f)(a) := D(a)^{\frac{1}{2}}\nabla_a^2 f(a) D(a)^{\frac{1}{2}} - 2\operatorname{diag}\bigl(a_1\partial_{a_1}f(a), \ldots, a_M\partial_{a_M}f(a)\bigr)
$$

其中 $D(a) = \operatorname{diag}(1-a_1^2, \ldots, 1-a_M^2)$。在一维动作空间 $M=1$ 时，$\mathcal{T}f$ 正好退化为经典的勒让德微分算子 $\frac{d}{da}((1-a^2)f'(a))$。定理 2 证明，只要 Critic 估计经 $\mathcal{T}$ 作用后的最大算子范数 $R_{\widehat{Q}}$ 满足 $R_{\widehat{Q}}/2 < \tau$，熵曲率便能压制最坏情况下的 Critic 负曲率，从而保证无论使用 PMD 目标还是 Gibbs 目标，$J_n$ 在任意半径 $\mathrm{R}>0$ 的球 $\mathfrak{B}(\mathrm{R})$ 上均一致强凸且 $(2 + R_{\widehat{Q}}/\tau)$-光滑。

**4. Actor 追踪误差分离与 $\mathcal{O}(N^{-1/5})$ 收敛权衡：PMD 相对 Gibbs 的本质优势**

在强凸光滑条件下，单步投影梯度下降对当前极小值 $w_*^n$ 具有线性收缩性，但目标策略和回放分布每轮都在移动，产生最优参数漂移 $|w_*^{n+1} - w_*^n|_2^2$。引理 2 与推论 1 分别刻画了两种目标下的平均追踪误差：对 PMD 目标，由于相邻目标的对数密度差和回放分布差均与 $\lambda$ 成正比，追踪误差上界为 $\mathcal{O}\bigl((\frac{1}{hn} + \frac{\lambda}{h^2})^{1/4}\bigr)$；而对经典 Gibbs 目标，由于 $\widehat{Q}^k$ 与 $\widehat{Q}^{k-1}$ 之间缺乏平滑过渡，其追踪误差界为 $\mathcal{O}\bigl((\frac{1}{hn} + \frac{1}{h^2}(\frac{1}{\tau} + \chi\lambda))^{1/4}\bigr)$，包含无法随步长或迭代次数消去的常项 $1/\tau$。

PMD 因此暴露出一个清晰的理论权衡：$\lambda$ 越小，目标移动越慢、单步梯度 Actor 追踪越准；但 $\lambda$ 过小会拖慢底层镜像下降的改进项 $1/(\lambda N)$。定理 3 通过令 $\lambda = \frac{\vartheta}{2} N^{-4/5}$（其中 $\vartheta = \min\{1/\tau, 1/\chi\}$）并取 $0 < h < \frac{\tau}{2\tau + R_{\widehat{Q}}}$，使 $1/(\lambda N)$ 与 $\lambda^{1/4}$ 同阶平衡，最终得到最佳迭代价值收敛界：

$$
\min_{0 \le r \le N-1} V_\tau^{\pi_{w^r}}(\rho) - V_\tau^{\pi^*}(\rho) \le C\left(N^{-\frac{1}{5}} + \varepsilon_{\mathrm{approx}}(N)\right)
$$

### 损失函数 / 训练策略
算法 1 在每轮迭代 $n$ 中仅对反向 KL 目标 $J_{n+1}(w, \pi^{n+1}) = \int_S \mathrm{KL}(\pi_w(\cdot|s) | \pi^{n+1}(\cdot|s))\rho_{n+1}(ds)$ 执行单步投影梯度更新 $w^{n+1} = \mathcal{P}_{\mathfrak{B}(\mathrm{R})}(w^n - h\nabla_w J_{n+1}(w^n, \pi^{n+1}))$。分析依赖三个核心假设：其一，Critic 预言机满足二次连续可微、一致有界且与真实 $Q_\tau^{\pi_{w^n}}$ 的一致误差不超过 $\varepsilon_{\mathrm{crit}}$；其二，最优策略占用测度相对于初始分布的密度满足 $L^2(\rho)$ 可积的集中性条件 $|dd_\rho^{\pi^*}/d\rho|_{L^2(\rho)} \le A_2$（弱于常见的 $L^\infty$ 或全轨迹集中性假设）；其三，初始分布下的特征协方差矩阵最小特征值 $\lambda_P > 0$。

## 实验关键数据
本文是一篇以理论分析为主的论文，作者在附录 J 构造了一个可精确求解 Critic 的连续动作合成 MDP（二次代价函数 + 关于动作仿射的转移核，表格状态空间配合标准基特征，$A=(-1,1)^M$，$\tau=1, \gamma=0.9, h=0.01, \chi=1, \Sigma=0.15^2 I_M, \mathrm{R}=\sqrt{|S|M}$），通过两组对照数值实验验证核心定理（原文以曲线图 Figure 1 和 Figure 2 呈现，未给出数值表格）。

### 主实验
下表汇总了本文在理论上对 Mirror-Descent SAC 与经典 Gibbs-target SAC 的核心对比结论（对应 Theorem 2、Lemma 2、Corollary 1 与 Theorem 3）：

| 对比维度 | Mirror-Descent SAC（本文分析主对象） | 经典 Gibbs-target SAC | 核心差异说明 |
|---|---|---|---|
| 目标策略形式 | 递推 PMD 目标 $\pi^{n+1} \propto (\pi^n)^{1-\tau\lambda}\exp(-\lambda\widehat{Q}^n)$ | 直接 Gibbs 目标 $\pi_{\mathrm{G}}^{n+1} \propto \exp(-\widehat{Q}^n/\tau)$ | 当 $\lambda = 1/\tau$ 时前者退化为后者 |
| 强凸与光滑条件 | $R_{\widehat{Q}}/2 < \tau$ | $R_{\widehat{Q}}/2 < \tau$ | 两者共享由勒让德算子 $\mathcal{T}$ 决定的曲率阈值 |
| 目标最优参数单步漂移 $\|w_*^{n+1}-w_*^n\|_2^2$ | $\mathcal{O}(\lambda)$ | $\mathcal{O}(1/\tau + \chi\lambda)$ | Gibbs 目标存在与 $\lambda$ 无关的 $1/\tau$ 跳变下界 |
| 平均 Actor 追踪误差 $e_n$ | $\mathcal{O}\bigl((\frac{1}{hn} + \frac{\lambda}{h^2})^{1/4}\bigr)$ | $\mathcal{O}\bigl((\frac{1}{hn} + \frac{1}{h^2}(\frac{1}{\tau} + \chi\lambda))^{1/4}\bigr)$ | PMD 可借调小 $\lambda$ 任意压低追踪误差，Gibbs 存在非零误差底 |
| 有限时间全局收敛率 | $\mathcal{O}(N^{-1/5}) + \mathcal{O}(\varepsilon_{\mathrm{approx}}(N))$（取 $\lambda \propto N^{-4/5}$） | 未获消去追踪误差底的收敛保证 | PMD 通过 $\lambda$ 平衡进度项与追踪项实现收敛 |

### 消融实验
作者通过两组受控数值对照实验（Figure 1 与 Figure 2）分别隔离验证了「勒让德曲率条件」和「镜像下降步长 $\lambda$」的作用：

| 实验配置（Appendix J 合成 MDP） | 控制变量与设定 | 观察到的现象与理论对应 |
|---|---|---|
| Figure 1：曲率条件对照（绿 vs 橙） | 固定相同的 Critic 近似误差 $\varepsilon_{\mathrm{crit}}$，叠加不同频率余弦扰动 $r=(0.6,0.8,1,1.2)$（满足 $R_{\widehat{Q}}/2 < \tau$）与 $r=(6,7,8,9)$（违反条件）；跨多组 $\|S\|$ 与 $M$、9 组配对初始化 | 仅改变 Critic 曲率而不改变 $\varepsilon_{\mathrm{crit}}$ 即可显著改变训练曲线；满足 Theorem 2 曲率条件时收敛稳定，违反条件时优化动态明显恶化 |
| Figure 2：追踪误差 vs $\lambda$ 对照（实线 vs 虚线） | 使用精确 Critic（$\varepsilon_{\mathrm{crit}}=0$），在 4 种 Actor 迭代预算 $n$ 下扫描 $\lambda$，对比 PMD 目标（实线）与 Gibbs 目标（虚线，其中 $\lambda$ 仅影响回放分布 $\rho_n$） | 随 $\lambda$ 减小，PMD 目标的平均追踪误差 $e_n$ 持续下降，印证 Lemma 2；Gibbs 目标即使在 $\lambda$ 很小且预算增大时仍受制于非零追踪误差平台，印证 Corollary 1 |

### 关键发现
- **Critic 误差大小之外，曲率同样决定 Actor 能否收敛**：Figure 1 表明，即便两个 Critic 与真实 $Q$ 函数的上确界误差 $\varepsilon_{\mathrm{crit}}$ 完全相同，高频震荡带来的大勒让德曲率 $R_{\widehat{Q}}$ 仍会破坏反向 KL 目标的强凸性，进而恶化训练动态。
- **PMD 步长 $\lambda$ 是连接策略改进与 Actor 追踪的直接旋钮**：Figure 2 验证了理论预测——在单步梯度更新设定下，经典 Gibbs 目标会留下由 $1/\tau$ 主导的追踪误差平台，而 PMD 目标通过平滑目标演化允许 Actor 在不同迭代预算下有效压低追踪误差。
- **傅里叶 Critic 的显式可行域**：附录 D 的 Remark 1 给出了线性傅里叶 Critic 的显式曲率界，表明只要频率权重满足 $(\sum_j (|\omega_j|_2^2 + 2|\omega_j|_2)^2)^{1/2} < 2\tau/\mathrm{C}$，强凸条件即可自动成立，说明高温度 $\tau$ 或低频平滑 Critic 更有利于稳定优化。

## 亮点与洞察
- **勒让德微分算子的自然出现**：通过将压缩高斯策略的反向 KL 损失拉回无约束高斯空间，原本看似繁杂的 $\tanh$ 链式法则二阶导数被优雅地归结为广义勒让德微分算子 $\mathcal{T}$。这不仅给出了清晰可检验的强凸阈值 $R_{\widehat{Q}}/2 < \tau$，还直观揭示了「熵正则化温度 $\tau$ 对抗 Critic 局部非凸性」的几何机制。
- **精准建模 SAC 的「不精确单步更新」与「有界动作压缩」**：相比以往只在抽象策略空间或假设精确 KL 投影的理论工作，本文将 $\tanh$ 推前策略、无界对数密度下的有界熵、单步投影梯度更新以及指数滑动回放分布整合进同一分析框架，真正触及了实用 SAC 的核心难点。
- **为「慢目标/近端正则化」提供严格的理论解释**：证明经典 Gibbs 目标在单步梯度追踪下必然残留 $1/\tau$ 误差项，而镜像下降目标能把目标漂移压到 $\mathcal{O}(\lambda)$，这一分析思路可迁移至其他需要用不精确参数化 Actor 追踪非平稳能量/Boltzmann 目标的离策略算法（如扩散策略或能量模型策略优化）。

## 局限与展望
- **仅限种群级分析，未考虑有限样本噪声**：作者明确指出，本文所有梯度和期望均在种群级（exact expectation）计算，随机梯度采样方差、马尔可夫采样相关性以及有限回放缓冲区大小带来的统计误差尚未纳入。
- **Critic 被抽象为预言机，缺乏双时间尺度耦合分析**：假设每步都能获得满足一致误差 $\varepsilon_{\mathrm{crit}}$ 且一致满足曲率界 $R_{\widehat{Q}}/2 < \tau$ 的 Critic，未联合建模 TD 学习的动态演化，也未讨论真实深度神经网络 Critic 在训练过程中如何维持低曲率。
- **策略类与收敛率仍有改进空间**：Actor 采用固定协方差矩阵 $\Sigma$ 与线性均值参数化 $m_w(s) = x(s)^\top w$，未涵盖学习状态依赖方差或非线性神经网络 Actor 的情形；同时 $\mathcal{O}(N^{-1/5})$ 的收敛率相对偏慢（且是最佳迭代而非末次迭代），作者提到可通过限制投影半径使最优点落入内部，或联合分析 Critic 动态来追求更快的收敛率。

## 相关工作与启发
- **vs Haarnoja et al. (2018a/b, SAC)**：经典 SAC 以 Gibbs 分布为反向 KL 投影目标，在表格与精确投影假设下证明软策略迭代收敛；本文将其推进到连续有界动作空间、压缩高斯参数化和单步投影梯度更新，并揭示了 Gibbs 目标在单步追踪下的固有误差底。
- **vs Tomar et al. (2021, MDPO) 与 Lan (2023, PMD)**：MDPO 在经验上验证了用镜像下降目标替代 SAC 目标的有效性，而 Lan 等人及 Zorba et al. (2026) 在抽象策略空间中建立了 PMD 的指数收敛性；本文补上了从策略空间 PMD 到参数化压缩高斯单步梯度 SAC 的理论桥梁。
- **vs Barakat et al. (2022) / Olshevsky & Gharesifard (2023, 单时间尺度 Actor-Critic)**：这些工作多针对无正则化或标准线性/自然策略梯度设定分析耦合追踪误差；本文则专门攻克了熵正则化下反向 KL 非凸目标与 $\tanh$ 边界奇异性的难题。

## 评分
- 新颖性: ⭐⭐⭐⭐☆ 首次在压缩高斯策略与单步投影梯度设定下建立 SAC 的有限时间收敛保证，用勒让德微分算子刻画强凸条件颇具巧思。
- 实验充分度: ⭐⭐⭐☆☆ 作为理论论文，合成 MDP 对照实验干净地验证了核心定理，但缺少数值汇总表与真实连续控制基准上的实证检验。
- 写作质量: ⭐⭐⭐⭐⭐ 测度论建模严谨，主文叙事与附录证明衔接清晰，核心权衡与直觉阐释到位。
- 价值: ⭐⭐⭐⭐☆ 为理解实用 SAC 中熵温度、Critic 平滑度与近端目标策略的作用提供了坚实的理论基石，对后续样本复杂度与深度 Critic 分析具有启发意义。

<!-- RELATED:START -->

<div class="related-papers" markdown="1">

## 相关论文

- [\[ICLR 2026\] Chunking the Critic: A Transformer-based Soft Actor-Critic with N-Step Returns](../../ICLR2026/reinforcement_learning/chunking_the_critic_a_transformer-based_soft_actor-critic_with_n-step_returns.md)
- [\[ICLR 2027\] Nonstationary Generalized Linear Bandits with Discounted Online Mirror Descent](nonstationary_generalized_linear_bandits_with_discounted_online_mirror_descent.md)
- [\[ICLR 2027\] Regret Analysis of Retry-Based Bandits](regret_analysis_of_retry-based_bandits.md)
- [\[ICLR 2026\] DR-SAC: Distributionally Robust Soft Actor-Critic for Reinforcement Learning under Uncertainty](../../ICLR2026/reinforcement_learning/dr-sac_distributionally_robust_soft_actor-critic_for_reinforcement_learning_unde.md)
- [\[ICLR 2027\] A Finite-Sample Analysis of Quantile Temporal-Difference Learning](a_finite-sample_analysis_of_quantile_temporal-difference_learning.md)

</div>

<!-- RELATED:END -->
