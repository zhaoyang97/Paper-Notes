---
title: >-
  [论文解读] Taylor Representations for Model-Free RL in Networked MDPs
description: >-
  [ICLR 2027][强化学习][网络化 MDP] 本文证明了网络化 MDP 中局部 $Q$ 函数的泰勒导数系数会随图距离指数衰减，据此构建出仅依赖局部邻域与全局状态质心的无模型线性/神经泰勒评论家（LTC/NTC）及可扩展 Actor-Critic 算法，在不依赖转移模型先验的情况下在 LQR、隐藏模态切换 LQR 和非线性 Kuramoto 控制基准上追平或超越谱表示基线，并可线性扩展至 $N=1000$ 智能体。
tags:
  - "ICLR 2027"
  - "强化学习"
  - "网络化 MDP"
  - "无模型强化学习"
  - "泰勒表示"
  - "Actor-Critic"
  - "多智能体控制"
---

[![在线阅读](https://img.shields.io/badge/%E5%9C%A8%E7%BA%BF%E9%98%85%E8%AF%BB-papernotes.org-1f6feb?style=flat-square&logo=readthedocs&logoColor=white)](https://papernotes.org/ICLR2027/reinforcement_learning/taylor_representations_for_model-free_rl_in_networked_mdps/)  
📖 在 [papernotes.org](https://papernotes.org/ICLR2027/reinforcement_learning/taylor_representations_for_model-free_rl_in_networked_mdps/) 阅读本文：支持目录导航、公式/图表渲染与全站搜索。

# Taylor Representations for Model-Free RL in Networked MDPs

**会议**: ICLR 2027  
**arXiv**: [2610.05456](https://arxiv.org/abs/2610.05456)  
**OpenReview**: [https://openreview.net/forum?id=XZVJs2x43N](https://openreview.net/forum?id=XZVJs2x43N)  
**领域**: 强化学习  
**关键词**: 网络化 MDP, 无模型强化学习, 泰勒表示, Actor-Critic, 多智能体控制  
**网页版**: [https://papernotes.org/ICLR2027/reinforcement_learning/taylor_representations_for_model-free_rl_in_networked_mdps/](https://papernotes.org/ICLR2027/reinforcement_learning/taylor_representations_for_model-free_rl_in_networked_mdps/)  

## 一句话总结
本文证明了网络化 MDP 中局部 $Q$ 函数的泰勒导数系数会随图距离指数衰减，据此构建出仅依赖局部邻域与全局状态质心的无模型线性/神经泰勒评论家（LTC/NTC）及可扩展 Actor-Critic 算法，在不依赖转移模型先验的情况下在 LQR、隐藏模态切换 LQR 和非线性 Kuramoto 控制基准上追平或超越谱表示基线，并可线性扩展至 $N=1000$ 智能体。

## 研究背景与动机
网络化马尔可夫决策过程（Networked MDP）是通信网络、交通调度与信息物理系统等大规模协同控制的经典建模框架，但其面临两大难题：环境转移核通常未知，且联合状态—动作空间随智能体数量 $N$ 急剧膨胀。在离散空间中，已有研究（Qu et al., 2020b; 2022）利用局部 $Q$ 函数的指数衰减性质将策略梯度和值函数局域化；但进入连续状态—动作空间后，仅靠图局域化并不够，每个局部评论家仍是未知的连续函数，必须找到可扩展且可学习的函数表示。

现有连续网络化控制方法主要沿两条路线推进，却各自卡在关键瓶颈上。一类是基于谱表示与随机傅里叶特征的方法（Ren et al., 2025b; Wang et al., 2026），它们给出理论保证的前提是已知局部动力学映射并附加高斯噪声，一旦遇到转移核未知或含不可观测全局模态的系统（例如隐藏模态切换 LQR，其边际化噪声既依赖状态与动作又跨智能体相关），构造性谱特征就无法直接适用；Ren et al. 的无模型变体 Spectral-SAC 则失去了相应的理论保证。另一类是利用平滑性构造泰勒多项式表示（Maran et al., 2024a），但传统泰勒展开是各向同性的，对 $N$ 个智能体做 $n$ 阶展开需要 $\Theta(N^n)$ 个系数，维度灾难直接摧毁可扩展性；而且其依赖的 Bellman 算子整体平滑假设在带离散/跳跃全局上下文的切换系统上也不成立。

本文的切入角度是把「期望未来局部奖励的平滑性」与「图上的有限传播速度及折扣因子」结合起来：既然远处智能体对当前局部奖励的影响必须经过多跳传播才能到达，那么涉及远端智能体的高阶偏导数同样会随图距离指数衰减。**核心 idea：利用评论家导数的图距离指数衰减，将全局泰勒展开截断到 $\kappa$-跳邻域并对远端变量边际化，再以全局状态空间的 $K$-medians 质心作为展开点，构建线性（LTC）与神经（NTC）局部泰勒评论家，驱动完全无模型且复杂度对 $N$ 呈线性的局部化 Actor-Critic 算法。**

## 方法详解

### 整体框架
系统由无向图 $G=(V,E)$ 上的 $N$ 个智能体组成，允许存在可观测、部分观测或完全隐藏的全局上下文 $z$；转移核与策略均按图邻域分解（策略观测半径为 $\kappa_\pi$，评论家局部半径为 $\kappa$）。在每个训练轮次中，算法先基于历史访问状态在全局状态空间重拟合 $K$-medians 质心以追踪策略更新带来的分布漂移；接着采样评论家轨迹，各智能体并行将自身 $Q$ 函数在最近质心处做 $\kappa$-跳局部 $n$ 阶泰勒展开，用 LSTD（LTC）或半梯度 TD（NTC）拟合系数；最后再采样演员轨迹，用局部单步 TD 残差构造仅汇总 $(\kappa+\kappa_\pi)$-跳邻域优势的截断策略梯度并更新策略。

```mermaid
%%{init: {'flowchart': {'rankSpacing': 24, 'nodeSpacing': 28, 'padding': 6, 'wrappingWidth': 400}}}%%
flowchart TD
    A["策略采样轨迹<br/>全局物理状态与局部奖励"] --> B["全局质心重拟合<br/>K-medians 追踪状态分布"]
    B --> C["图局部泰勒截断与边际化<br/>仅保留 κ-跳内 n 阶单项式"]
    C -->|线性 LSTD 拟合| D["LTC / NTC 系数参数化<br/>共享系数映射拟合局部 Q"]
    C -->|神经半梯度 TD| D
    D --> E["局部单步 TD 截断策略梯度<br/>聚合 κ+κ_π 邻域优势"]
    E --> F["更新各智能体策略参数 θ"]
    F -->|下一轮迭代| A
```

### 关键设计

**1. 图局部泰勒截断与边际化：用导数指数衰减消除 $\Theta(N^n)$ 维数灾难**

朴素 $n$ 阶全局泰勒展开需要 $\Theta(N^n)$ 个单项式系数，且展开点与动作均处在全局维数空间中。本文首先提出更贴近物理轨迹的「期望奖励正则性」假设（Assumption 1）：对初始物理状态 $s$ 的微小扰动，各智能体在任意时刻 $t$ 的期望局部奖励 $\mathbb{E}_\pi[r_i(S_{i,t},A_{i,t})\mid Z_0=z,S_0=s,A_0=a]$ 具有一致有界的 $q$ 阶偏导（附录 E 进一步放宽为折扣可和条件，并证明强于该假设的 Mild Smoothness 在切换 LQR 中不成立）。结合图上一步传播至多扩展 $1+\kappa_\pi$ 跳的有限传播性质与折扣因子 $\gamma$，引理 1 证明任何涉及最远图距离为 $d_i(\beta)$ 的偏导数都按几何速率 $\rho=\gamma^{1/(1+\kappa_\pi)}$ 衰减：

$$\left|\partial_s^\beta Q_i^\pi(z,s,a)\right| \le \frac{\bar{L}}{1-\gamma}\rho^{d_i(\beta)}$$

基于这一各向异性衰减，算法直接丢弃所有支集超出 $\kappa$-跳邻域 $\mathcal{N}_i^\kappa$ 的单项式，并对保留下来的导数系数就远端状态与动作 $\mathcal{N}_{-i}^\kappa$ 取任意参考测度 $\nu_{i,\mathrm{far}}$ 下的边际化积分 $\mathscr{D}_{i,\beta}$。这样得到的局部泰勒评论家 $\widehat{Q}_i^\pi$ 恰好等价于局域化真值 $\bar{Q}_i^\pi$ 在展开点处的 $n$ 阶泰勒展开，状态单项式数量从 $\Theta(N^n)$ 降至 $\Theta(|\mathcal{N}_i^\kappa|^n)=O(\Delta^{n\kappa})$（与 $N$ 无关）。定理 1 给出的 $L_\infty$ 逼近误差界把经典 $O(\rho^{\kappa+1})$ 局域化误差与各向异性泰勒余项 $\frac{L_Q}{(n+1)!}\mathcal{R}_{n+1}$ 分离，其中远跳坐标的误差贡献自动乘上 $\rho^d$ 权重。

**2. 全局质心重拟合：以 $L_1$ 聚类缩小泰勒半径并隐式恢复隐藏全局模态**

即使截断到 $\kappa$-跳邻域，若只在单个全局原点展开，局部状态偏移过大仍会导致泰勒余项失控。受平均半径误差界（推论 F.1）启发，算法在**全局物理状态空间**运行 $K$-medians 聚类得到 $K$ 个展开质心 $\mu_1,\dots,\mu_K$，推理时为每个状态 $s$ 挑选 $L_1$ 距离最近的质心索引 $k(s)$，并在该质心的局部切片 $\mu_{k(s),\mathcal{N}_i^\kappa}$ 周围计算泰勒基向量 $T_i(s)$。

把聚类定义在全局状态空间而非各自局部邻域有一个关键好处：尽管每个评论家只读入局部状态差和局部动作，但质心编号 $k(s)$ 本身携带了全局运行工况的摘要信息。在全局模态 $\sigma_t$ 完全不可观测的切换 LQR 中，仅靠物理状态拟合的 $K$-medians 质心能够自动落入不同隐藏模态对应的常返状态区域，从而把潜在全局上下文注入局部评论家。此外，由于策略更新会显著改变状态访问分布，算法在每轮迭代开始时重拟合质心，避免旧质心失效。

**3. LTC / NTC 系数参数化：在可证明有限样本保证与非线性表达力间切换**

边际化泰勒系数 $\mathscr{D}_{i,\beta}$ 仍依赖展开质心、局部动作和可见上下文 $y_i=h_i(z)$，因此作者定义了系数上下文特征 $\psi_i(k,y_i,a_{\mathcal{N}_i^\kappa})=[1;\mu_{k,\mathcal{N}_i^\kappa};a_{\mathcal{N}_i^\kappa};y_i]$，并设计了两种参数化形式。线性版本 **LTC（Linear Taylor Centroid）** 用关于 $\psi_i$ 的仿射函数拟合每个泰勒系数，使整个评论家关于参数 $w_i$ 线性（等价于特征 $\Phi_i=\psi_i\otimes T_i$），从而可直接用 LSTD 闭式求解。关键在于所有质心共享同一套系数映射权重 $w_i$，而不是为每个簇单独拟合权重，避免低频访问簇数据稀疏导致估计崩坏；簇间差异仍由 $\psi_i$ 中的质心向量 $\mu_k$ 与全局索引 $k(s)$ 表达。单智能体参数量 $p_i=\Theta(|\mathcal{N}_i^\kappa|^{n+1})=O(\Delta^{\kappa(n+1)})$ 与 $N$ 无关，定理 2 在 LSTD 矩阵良态条件下给出了涵盖泰勒误差、线性错配 $\bar{\varepsilon}_{\mathrm{lin}}$ 与 $O((M_c T)^{-1/2})$ 统计误差的高概率有限样本界。

当真实系数关于动作或工况高度非线性（线性错配占主导）时，神经版本 **NTC（Neural Taylor Centroid）** 保持完全相同的局部泰勒单项式基 $T_i(s)$，仅将仿射系数映射替换为两层宽 64 的 $\tanh$ MLP $f_{\xi_i}(\psi_i)$，输出各单项式的系数并与 $T_i(s)$ 做内积：

$$\widetilde{Q}_i^{\mathrm{NTC}}(y_i,s,a_{\mathcal{N}_i^\kappa};\xi_i) = \left\langle f_{\xi_i}\!\left(\psi_i(k(s),y_i,a_{\mathcal{N}_i^\kappa})\right),\, T_i(s)\right\rangle$$

原始当前状态 $s$ 不直接输入神经网络，而是通过显式多项式基 $T_i(s)$ 注入，因此提高泰勒阶数 $n$ 只改变网络输出维度而非输入维度。NTC 保留了定理 1 的结构性局域化优势，大幅降低了线性错配，代价是不再享有 LTC 的闭式有限样本证明。

**4. 局部单步 TD 截断策略梯度：去中心化低方差更新与更紧的截断界**

拿到局部评论家 $\widetilde{Q}_{\ell,m}$ 后，算法先通过当前策略对动作边际化得到状态值函数 $\widetilde{V}_{\ell,m}$（LTC 因对动作仿射只需代入期望动作，NTC 用 16 个动作样本做无偏蒙特卡洛估计），再用单步 TD 残差 $\widehat{A}_{\ell,t}=r_{\ell,t}+\gamma\widetilde{V}_{\ell,m}(Z_{t+1},S_{t+1})-\widetilde{V}_{\ell,m}(Z_t,S_t)$ 估计局部优势。与直接用局部 $Q$ 值估计梯度相比，单步 TD 优势有助于降低方差；更新智能体 $i$ 时，截断策略梯度仅汇总距离不超过 $\kappa+\kappa_\pi$ 跳的邻居优势：

$$\widehat{g}_{i,m}=\frac{1}{N M_s}\sum_{j=1}^{M_s}\sum_{t=0}^{T-1}\gamma^t \nabla_{\theta_i}\log\pi_{i,\theta_i}\!\left(A_{i,t}^{(j)}\mid O_{i,t}^{(j)}\right)\sum_{\ell\in\mathcal{N}_i^{\kappa+\kappa_\pi}}\widehat{A}_{\ell,t}^{(j)}$$

在理论分析上（定理 3），作者将梯度误差显式拆分为截断误差 $\mathcal{T}$、评论家误差 $\Delta_Q^{(m)}$、有限时域截断与采样误差，证明采用步长 $\eta_m=\eta(m+1)^{-1/2}$ 可收敛至显式误差底界的近似平稳点。尤为重要的是，本文对每个被丢弃智能体 $\ell$ 按其真实图距离衰减 $\rho^{d_G(i,\ell)}$ 加权，而非像 Ren et al. (2025b) 那样统一用最坏边界 $\rho^{\kappa+\kappa_\pi}$ 放缩；当 $\sum_\ell \rho^{d_G(i,\ell)}=O(1)$ 时，截断项 $\mathcal{T}$ 从 $O(\sqrt{N})$ 锐减至 $O(N^{-1/2})$。

### 损失函数 / 训练策略
- **LTC 拟合**：在每轮收集 $M_c$ 条长度为 $T$ 的独立评论家轨迹后，各智能体并行构建 $p_i\times p_i$ 的 LSTD 线性系统并用岭正则求解（LQR 与切换 LQR 取 $\lambda=10^{-6}$，Kuramoto 取 $10^{-3}$ 或 $10^{-1}$）。每轮总时间复杂度为 $O(N[\Delta^{3\kappa(n+1)}+\Delta^{\kappa(n+2)+\kappa_\pi}])$，对 $N$ 呈线性且高度可并行。
- **NTC 拟合**：采用在策略 SARSA 半梯度 TD 回归，目标值 $\tau_{i,t}=r_{i,t}+\gamma\widetilde{Q}_i^{\mathrm{NTC}}(h_i(Z_{t+1}),S_{t+1},A_{t+1,\mathcal{N}_i^\kappa};\bar{\xi}_i)$ 由周期同步的目标网络生成；使用 Adam（LQR/切换 LQR 学习率 $2\times 10^{-3}$，每 25 步同步目标网，按阶数 $n=1,2,3$ 分别执行 50/200/200 步更新；Kuramoto 学习率 $10^{-3}$，批大小 1024，每 50 步同步）。
- **策略优化**：每轮另采 $M_s$ 条独立演员轨迹（LQR/切换 LQR 共 2500 条轨迹对半分配，Kuramoto 取 300 条评论家轨迹与 2000 条演员轨迹），采用局部线性/仿射均值高斯策略，LQR 与 Kuramoto 对梯度做单位范数归一化，切换 LQR 裁剪至范数 1，步长按 $\eta/\sqrt{m+1}$ 衰减。

## 实验关键数据

### 主实验
论文在三个难度递进的环形网络基准上评估 LTC/NTC：网络化 LQR（$N=50,\gamma=0.75,T=20$，真值精确为二次函数且满足谱方法假设）、隐藏模态切换 LQR（$N=50$，5 个马尔可夫切换模态对演员和评论家完全不可见，每条轨迹平均切换 2 次，构造性 RF 与 CDCPG 不可直接适用）、以及非线性 Kuramoto 振荡器同步（$N=40,\gamma=0.99,T=500$，非二次评论家）。测试覆盖 $(\kappa,\kappa_\pi)\in\{(1,1),(2,1),(2,2),(3,2),(2,3)\}$。由于原文以曲线图（Figure 1–3）和参数量表（Table 2）呈现主结果，下表汇总各基准的定性对比与关键定量指标（单智能体评论家参数量取自 Table 2 中 $(\kappa,\kappa_\pi)=(2,2)$ 配置）：

| 基准与任务 | 指标与参考线 | LTC / NTC 表现 | 对比基线（RF / CDCPG / Spectral-SAC / MLP / GNN） | 单智能体参数量（$\kappa=2$） |
|---|---|---|---|---|
| 网络化 LQR ($N=50$) | 相对最优间隙 $\|J-J^\star\|/\|J^\star\|$（对比 Riccati 与 $\kappa_\pi$ 类局部最优） | LTC ($n=2$) 与 NTC ($n=2$) 在几乎全部 $(\kappa,\kappa_\pi)$ 上收敛至 $\kappa_\pi$ 类最优参考线，追平或超越所有基线 | RF/CDCPG 处在其理想已知动力学假设内仍被无模型 LTC/NTC 追平或超越；MLP 表现相近但参数多 75 倍 | LTC($n=2$): **231**；NTC($n=2$): 6,293；RF: 800；MLP: 17,409；Spectral-SAC: 201,216 |
| 隐藏模态切换 LQR ($N=50$) | 相对最优间隙与隐藏模态条件值函数归一化 MSE | LTC ($n=2$) 系统性超越 MLP/GNN/Spectral-SAC；NTC 在评论家 MSE 上显著优于 LTC，两者均能稳定恢复模态跳变后的控制 | RF 与 CDCPG 因缺少已知单峰高斯动力学模型无法直接应用；Spectral-SAC 与 MLP 明显落后或参数庞大 | LTC($n=2$): **231**；NTC($n=2$): 6,293；MLP: 17,409；GNN(总): 33,409；Spectral-SAC: 201,216 |
| 非线性 Kuramoto ($N=40$) | 无折扣回报（对比近视贪心控制器）与 MC 评论家归一化 MSE | NTC 追平或超越 LTC 及全部谱/神经网络基线，收敛接近贪心控制器水平；评论家误差随 $n$ 几乎单调下降 | 在非线性非二次动力学下，NTC 相比 LTC 与 RF-SAC / Spectral-SAC 展现更强的表达优势 | LTC($n=2$): **1,056**；NTC($n=2$): 9,538；RF-SAC: 4,096；MLP: 4,929；Spectral-SAC: 202,496 |
| 大规模扩展性 ($N\le 1000$) | 单轮 H200 GPU 耗时与相对最优间隙（$\kappa=\kappa_\pi=2$） | 运行时间严格呈 $O(N)$ 线性增长且快于 RF；在 $N=1000$ 的 LQR 与切换 LQR 上保持接近参考线性能 | RF 在大规模图上的每轮运行时间高于 LTC，且不支持切换 LQR | 与网络规模 $N$ 无关（单智能体固定） |

### 消融实验
论文在正文 Figure 1 与附录 D 围绕导数衰减规律、泰勒阶数 $n$、质心数量 $K$ 及隐藏模态恢复做了系统验证：

| 消融/验证维度 | 实验设置与指标 | 关键定量与趋势结论 |
|---|---|---|
| 导数图距离衰减（App. D.1） | LQR / 切换 LQR（$\kappa_\pi\in\{0,1,2,3\}$）与 Kuramoto（$N=20,\gamma=0.75,\kappa_\pi=1$），拟合经验速率 $\hat{\rho}_p$ | 全部阶数导数均呈几何衰减且远快于保守理论界 $\rho$：LQR $\hat{\rho}\in[0.19,0.44]$，切换 LQR $\hat{\rho}\in[0.34,0.54]$；Kuramoto $\hat{\rho}_{1,2,3}=0.0332/0.0345/0.0377$（$R^2\ge 0.987$，理论界为 $0.866$） |
| 泰勒阶数 $n\in\{1,2,3\}$（Fig. 1, App. D.3） | LQR / 切换 LQR / Kuramoto 评论家 MSE 与策略收敛间隙 | LQR 与切换 LQR 在 $n=1\to 2$ 时大幅改善、$n=3$ 饱和（契合真值二次结构，且 $\kappa_\pi\ge 2$ 时策略收益尤为显著）；Kuramoto 非二次值函数随 $n$ 增大近乎系统性提升 |
| 质心数 $K$ 权衡（App. D.2） | Kuramoto ($N=6$) 留出集 $R^2$ 随 $K$ 变化；LQR ($N=40$) 误差随到质心距离变化 | LTC 随 $K$ 增大呈先升后降（局部半径 $\mathcal{R}_p$ 减小与共享仿射映射错配 $\bar{\varepsilon}_{\mathrm{lin}}$ 增大博弈，且高阶 $n$ 更早拐头）；NTC 在大 $K$ 时无明显退化。误差随到质心距离单调上升，提高 $n$ 可缓解 |
| 全局质心与隐藏模态对齐（App. D.5） | 切换 LQR 状态轨迹 PCA 投影的模态分离度（$K=5$） | 隐藏模态 $\sigma_t$ 全程不可见，但训练后模态分离度从无控制时的 **0.35** 提升至 **0.62**，说明 $K$-medians 质心自发对齐到不同隐含运行工况且分布漂移显著，验证了每轮重拟合质心的必要性 |

### 关键发现
- **结构先验极大压缩样本与参数成本**：在 LQR 与切换 LQR 上，LTC ($n=2$) 每个智能体仅需 231 个参数即可追平或显著击败 17,409 参数的局部 MLP 与 20 万参数的 Spectral-SAC，说明显式多项式基把局部光滑性直接编码进了归纳偏置。
- **理论衰减率偏保守，实际局域性更强**：实测导数衰减率 $\hat{\rho}$ 远小于 $\gamma^{1/(1+\kappa_\pi)}$（在 Kuramoto 上相差 20 倍以上），且 1–3 阶导数的衰减速率几乎一致，这解释了为何很小的局部半径（$\kappa=1,2$）就能获得高精度评论家。
- **LTC 与 NTC 的适用边界清晰**：在接近低阶多项式结构的系统（如标准 LQR）上，LTC 凭借闭式 LSTD 求解既快又稳；一旦遇到隐藏模态或强非线性动力学（切换 LQR、Kuramoto），NTC 凭借非线性系数网络显著缓解共享线性映射在大 $K$ 时的错配。

## 亮点与洞察
- **从「值函数衰减」推进到「高阶导数衰减」**：以往网络化 RL 理论只利用 $Q$ 值本身随图距离的指数衰减，本文发现只要期望未来局部奖励平滑，连高阶混合偏导数也会按 $\rho^{d_i(\beta)}$ 指数衰减，直接打破了传统泰勒表示 $\Theta(N^n)$ 的各向同性诅咒。
- **全局聚类索引与局部多项式基的巧妙解耦**：在全局状态空间做 $K$-medians 并将质心编号 $k(s)$ 传入局部评论家，既保持了评论家输入维度与 $N$ 无关，又为不可观测全局工况（如切换模态）提供了一条低成本的隐式状态摘要通道，这一设计可直接迁移到部分可观测多智能体控制或带隐藏环境参数的分布式系统。
- **更紧的逐节点策略梯度截断分析**：定理 3 按每个被截断节点的实际图距离 $\rho^{d_G(i,\ell)}$ 累加误差而非统一套用最坏距离 $\rho^{\kappa+\kappa_\pi}$，将截断项从 $O(\sqrt{N})$ 压到 $O(N^{-1/2})$，该证明技巧可复用于其他图局部化 MARL 算法的理论收紧。

## 局限与展望
- **LSTD 矩阵良态条件依赖经验保障**：定理 2 的有限样本保证以各智能体 LSTD 矩阵最小奇异值一致下界为前提，实践中需要通过足够多的评论家轨迹和岭正则来维持，缺乏从策略探索到良态性的闭环理论刻画。
- **系数特征错配 $\bar{\varepsilon}_{\mathrm{lin}}$ 先验未知且 NTC 缺少有限样本保证**：LTC 中系数函数族未知，特征 $\psi_i$ 的选取依赖经验；NTC 虽大幅缓解线性错配，但尚未建立对应的有限样本收敛证明。
- **高维状态空间中的全局 $K$-medians 瓶颈与局部平稳点**：策略优化只保证收敛到 $J(\theta)$ 的近似平稳点而非全局最优；此外，当全局状态维度 $N d_s$ 极大或图拓扑高度异质时，全状态 $L_1$ 聚类可能遭遇高维距离集中效应，未来可探索图分区聚类或基于表征空间的质心学习。
- **实验图拓扑与噪声结构较单一**：三个基准均采用稀疏环形图（最大度 $\Delta=2$），尚未在高度不规则图、大度节点或真实多智能体交通/电力网格基准上检验 $\Delta^{\kappa(n+1)}$ 项的实际开销。

## 相关工作与启发
- **vs Ren et al. (2025b)（RF / Spectral-SAC）与 Wang et al. (2026)（CDCPG）**：这两类工作用谱分解与随机傅里叶特征构造可扩展局部评论家，但带理论保证的版本要求已知局部动力学映射及加性高斯噪声（CDCPG 还要求 $\kappa \ge \kappa_\pi+1$）；本文完全无模型、仅靠轨迹即可给出有限样本与近似平稳性保证，覆盖隐藏模态切换 LQR 等非标准动力学，且截断梯度界更紧。
- **vs Maran et al. (2024a, 2024b)（Smooth MDPs 泰勒表示）**：他们用 Bellman 算子 Mild Smoothness 论证连续 MDP 的泰勒表示，但在多智能体网络中面临 $\Theta(N^n)$ 系数爆炸，且算子级平滑假设在带离散/跳跃上下文的切换 LQR 上失效；本文以更弱、可用轨迹实测压力测试的期望奖励正则性取而代之，并借助图局域性将单项式数降为与 $N$ 无关的 $\Theta(|\mathcal{N}_i^\kappa|^n)$。
- **vs Qu et al. (2020b, 2022) 与 Olsson et al. (2024)**：Qu et al. 奠定了网络化 MDP 指数衰减与截断策略梯度框架但局限于离散表格空间；Olsson et al. 将局部二次表示用于连续网络控制但专用于 LQR；本文的局部泰勒质心表示则统一覆盖线性与一般非线性连续网络化系统。

## 评分
- 新颖性: ⭐⭐⭐⭐⭐ 首次将图局域性引入连续 MDP 的高阶泰勒导数衰减分析，兼顾无模型、可扩展与隐藏模态处理。
- 实验充分度: ⭐⭐⭐⭐☆ 覆盖 LQR、隐藏模态切换 LQR 与非线性 Kuramoto 及 $N=1000$ 扩展性，附有详尽导数衰减与质心消融；但均基于环形稀疏图且正文缺少汇总数值表。
- 写作质量: ⭐⭐⭐⭐⭐ 理论假设、直观物理含义、误差分解与实验验证环环相扣，附录中对假设边界与压力测试的剖析非常扎实。
- 价值: ⭐⭐⭐⭐☆ 为未知动力学下的大规模连续网络化控制提供了兼具理论保证与工程可扩展性的无模型表示范式。

<!-- RELATED:START -->

<div class="related-papers" markdown="1">

## 相关论文

- [\[ICLR 2027\] Three Steps at a Time: Learning Representations from Action Sequences in Contrastive RL](three_steps_at_a_time_learning_representations_from_action_sequences_in_contrast.md)
- [\[ICLR 2027\] From Dueling Bandits to Episodic MDPs: Learning with Adversarial Preference Feedback](from_dueling_bandits_to_episodic_mdps_learning_with_adversarial_preference_feedb.md)
- [\[NeurIPS 2025\] Deep RL Needs Deep Behavior Analysis: Exploring Implicit Planning by Model-Free Agents](../../NeurIPS2025/reinforcement_learning/deep_rl_needs_deep_behavior_analysis_exploring_implicit_planning_by_model-free_a.md)
- [\[ICML 2026\] From Reward-Free Representations to Preferences: Rethinking Offline Preference-Based Reinforcement Learning](../../ICML2026/reinforcement_learning/from_reward-free_representations_to_preferences_rethinking_offline_preference-ba.md)
- [\[NeurIPS 2025\] Parameter-Free Algorithms for the Stochastically Extended Adversarial Model](../../NeurIPS2025/reinforcement_learning/parameter-free_algorithms_for_the_stochastically_extended_adversarial_model.md)

</div>

<!-- RELATED:END -->
