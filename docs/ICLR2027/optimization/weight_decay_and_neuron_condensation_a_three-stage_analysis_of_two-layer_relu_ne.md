---
title: >-
  [论文解读] Weight Decay and Neuron Condensation: A Three-Stage Analysis of Two-Layer ReLU Networks
description: >-
  [ICLR 2027][优化/理论][权重衰减] 本文围绕大初始化下的两层 ReLU 回归网络，通过分析残差相关场的演化，将权重衰减驱动神经元凝聚的动力学完整拆解为快速拟合、幅值压缩与神经元凝聚三个阶段，证明了权重衰减不仅压缩参数范数，还能通过放大残差相关场并抑制极值漂移，促使神经元方向以指数速率收敛到离散吸引极值。
tags:
  - "ICLR 2027"
  - "优化/理论"
  - "权重衰减"
  - "神经元凝聚"
  - "训练动力学"
  - "两层 ReLU 网络"
  - "神经正切核"
---

[![在线阅读](https://img.shields.io/badge/%E5%9C%A8%E7%BA%BF%E9%98%85%E8%AF%BB-papernotes.org-1f6feb?style=flat-square&logo=readthedocs&logoColor=white)](https://papernotes.org/ICLR2027/optimization/weight_decay_and_neuron_condensation_a_three-stage_analysis_of_two-layer_relu_ne/)  
📖 在 [papernotes.org](https://papernotes.org/ICLR2027/optimization/weight_decay_and_neuron_condensation_a_three-stage_analysis_of_two-layer_relu_ne/) 阅读本文：支持目录导航、公式/图表渲染与全站搜索。

# Weight Decay and Neuron Condensation: A Three-Stage Analysis of Two-Layer ReLU Networks

**会议**: ICLR 2027  
**arXiv**: [2610.04533](https://arxiv.org/abs/2610.04533)  
**OpenReview**: [https://openreview.net/forum?id=Gsk2rxmUh6](https://openreview.net/forum?id=Gsk2rxmUh6)  
**领域**: 优化/理论  
**关键词**: 权重衰减, 神经元凝聚, 训练动力学, 两层 ReLU 网络, 神经正切核  
**网页版**: [https://papernotes.org/ICLR2027/optimization/weight_decay_and_neuron_condensation_a_three-stage_analysis_of_two-layer_relu_ne/](https://papernotes.org/ICLR2027/optimization/weight_decay_and_neuron_condensation_a_three-stage_analysis_of_two-layer_relu_ne/)  

## 一句话总结
本文围绕大初始化下的两层 ReLU 回归网络，通过分析残差相关场的演化，将权重衰减驱动神经元凝聚的动力学完整拆解为快速拟合、幅值压缩与神经元凝聚三个阶段，证明了权重衰减不仅压缩参数范数，还能通过放大残差相关场并抑制极值漂移，促使神经元方向以指数速率收敛到离散吸引极值。

## 研究背景与动机
过参数化神经网络之所以能够良好泛化，一个重要视角是梯度训练倾向于寻找远比网络宽度本身更简洁的解。在结构上，这种简洁性常体现为**神经元凝聚**（neuron condensation）：大量隐藏神经元的输入权重向量（含偏置）向少数几个方向聚集，使宽网络在功能上退化为窄网络。已知小初始化能够自然诱发凝聚，但代价是训练初期需要很长时间才能逃离原点邻域；相反，大初始化（神经正切核 NTK 区域）虽然能极快拟合训练数据，却容易陷入特征几乎不动的惰性训练（lazy training），无法自发形成凝聚表示。

尽管已有静态变分理论证明带范数正则的优化问题存在稀疏极小值，且平滑齐次网络在弱权重衰减下已被证明会出现从核区域到最大间隔偏置的相变（并与顿悟 grokking 现象相关），但这些结论仍未回答一个核心动力学问题：在非平滑的两层 ReLU 网络中，权重衰减本身并不直接对神经元方向施加切向力，它究竟如何在大初始化下把已经完成拟合的分散神经元推向凝聚状态？

本文从极坐标下的幅值-角度动力学切入，发现虽然权重衰减在切向上的投影恒为零，但它通过改变训练残差与经验核的演化，间接塑造并放大了决定角度运动的「残差相关场」。**核心 idea：将大初始化两层 ReLU 网络在权重衰减下的训练过程分解为「快速残差平衡 → 核衰减与相关场放大 → 极值慢漂移与角度指数收缩」三个时间尺度分离的阶段，从而在动力学层面建立权重衰减与神经元凝聚之间的直接因果链。**

## 方法详解

### 整体框架
本文研究一维回归任务上宽度为 $m$ 的两层 ReLU 网络在全参数 $L_2$ 权重衰减下的梯度流动力学。整体分析以输入权重与偏置的极坐标分解为起点，提炼出同时支配神经元幅值与方向演化的标量场——残差相关场 $q_e(\theta)$，随后按时间尺度分离依次刻画三个阶段的定量规律：第一阶段在极短时间内完成数据拟合，使残差锁定在由权重衰减维持的非零准静态平衡附近；第二阶段随权重衰减压低经验 NTK，残差与相关场被同步指数级放大，其离散吸引极值加深为候选凝聚方向；第三阶段当神经元幅值趋于稳定、层间尺度趋于平衡时，吸引极值的漂移速度被严格压低，使落入吸引带内的神经元群体发生指数级角度收缩。

```mermaid
%%{init: {'flowchart': {'rankSpacing': 24, 'nodeSpacing': 28, 'padding': 6, 'wrappingWidth': 400}}}%%
flowchart TD
    A["大初始化两层 ReLU 梯度流<br/>(γ < 1/2, λ > 0)"] --> B["极坐标分解与残差相关场<br/>离散吸引极值 ≤ 4n"]
    B --> C["阶段一：快速残差平衡<br/>核近不变，e → e_qs"]
    C --> D["阶段二：核衰减与相关场放大<br/>K_t 衰减，q_t 指数放大"]
    D --> E["阶段三：极值慢漂移与角度收缩<br/>幅值趋稳，组角直径指数收敛"]
    E --> F["神经元凝聚表示"]
```

### 关键设计

**1. 极坐标分解与残差相关场：揭示权重衰减间接操控方向的通道**

将第 $k$ 个隐藏神经元的输入参数写为极坐标形式 ${\bm v}_k = (w_k, b_k)^\top = r_k(\cos\theta_k, \sin\theta_k)^\top$，利用 ReLU 的正齐次性可将网络改写为幅值 $A_k = |a_k|r_k$ 与方向特征 $\phi_\theta(x) = \operatorname{ReLU}(x\cos\theta + \sin\theta)$ 的加权和。在此表示下，定义残差相关场及其角导数：

$$q_e(\theta) = \langle {\bm e}, {\bm \phi}_\theta({\bm X}) \rangle_n, \qquad p_e(\theta) = \partial_\theta q_e(\theta) = \langle {\bm e}, {\bm \psi}_\theta({\bm X}) \rangle_n$$

其中 ${\bm e}(t) = f_{\Theta(t)}({\bm X}) - {\bm y}$ 为训练残差，$\psi_\theta$ 是 $\phi_\theta$ 在激活边界外的角导数。命题 1 给出三条关键动力学事实：第一，角度速度 $\dot{\theta}_k = -2(a_k/r_k)p_k$ 中**完全不含 $\lambda$**，说明权重衰减不直接扭转方向，而是通过改变残差进而重塑 $q_e$ 来驱动转向；第二，层间尺度不平衡量 $B_k(t) = a_k(t)^2 - r_k(t)^2 = e^{-2\lambda t} B_k(0)$ 以指数速率消逝，为后期采用精确平衡假设 $|a_k| = r_k$ 提供了动力学依据；第三，命题 3 证明对任意非退化残差，$q_e(\theta)$ 在每个由训练样本划分出的非死激活单元内均为正弦函数，因此整个圆周上只存在有限个孤立的严格局部极值，总数满足 $1 \le |\mathcal{E}({\bm e})| \le 4n$（单元内部光滑极值与激活边界极值各不超过 $2n$ 个）。正输出神经元被吸引至负极小值点（$q_e(\theta_*) < 0$），负输出神经元被吸引至正极大值点，从而限定了凝聚方向的离散候选集。

**2. 阶段一：快速残差平衡——在 NTK 几乎冻结时锁定非零准静态残差**

若没有权重衰减，大初始化网络在拟合完成后残差趋于零，残差相关场随之消失，神经元失去继续演化的动力。在权重衰减 $\lambda > 0$ 下，残差遵循 $\dot{\bm e} = -2(K_t + \lambda I_n){\bm e} - 2\lambda {\bm y}$，由此引出瞬时准静态参考残差：

$${\bm e}_{\mathrm{qs}}(t) := -\lambda(K_t + \lambda I_n)^{-1}{\bm y}$$

定理 2 在 $1/4 \le \gamma < 1/2$ 且输入样本互异的条件下证明：初始经验核的特征值量级为 $\rho_m = m^{1-2\gamma} \to \infty$（记 $\varepsilon_m = \lambda/\rho_m$），在极短时间 $T_{\mathrm{I}} = O_p(\rho_m^{-1}\log(\rho_m/\lambda)) = o_p(1)$ 内，经验核的相对变化仅为 $O_p(\rho_m^{-1}(\log m)^{3/2}) = o_p(1)$，几乎停留在初始值 $K_0$；与此同时，实际残差迅速弛豫并紧密跟踪准静态平衡，满足 ${\bm e}(T_{\mathrm{I}}) = -\varepsilon_m \bar{K}^{-1}{\bm y} + o_p(\varepsilon_m)$ 且跟踪误差 $\|{\bm e}(T_{\mathrm{I}}) - {\bm e}_{\mathrm{qs}}(T_{\mathrm{I}})\|_2 = o_p(\varepsilon_m)$。这一结果解释了为何训练误差会极快下降、此时神经元方向仍高度分散，但系统并未死寂，而是保留了一个由 $-2\lambda{\bm y}$ 强迫项维持的非零主导残差。

**3. 阶段二：核衰减与相关场放大——权重衰减通过压低 NTK 深化吸引势阱**

进入幅值压缩初期后，由于相关性 $|q_k| + |p_k|$ 相对于 $\lambda$ 仍较小，参数演化由权重衰减主导，神经元幅值开始系统性收缩。定理 4 指出，在激活掩码保持不变、尺度比 $|a_k/r_k|$ 有界且初始核最小特征值远大于 $\lambda$ 的时间区间 $[t_0, t_1]$（$\tau = t - t_0$）上，经验 NTK 近似按指数规律衰减：

$$\|K_t - e^{-2\lambda\tau} K_{t_0}\|_{\mathrm{op}} \le C\varepsilon e^{-2\lambda\tau}\|K_{t_0}\|_{\mathrm{op}}$$

与此同时，实际残差持续紧跟缓慢移动的 ${\bm e}_{\mathrm{qs}}(t) \approx -\lambda K_t^{-1}{\bm y}$。由于 $K_t$ 呈 $e^{-2\lambda\tau}$ 衰减，其逆矩阵驱动准静态残差及整个残差相关场反向按 $e^{2\lambda\tau}$ 指数级放大，即 $\sup_\theta |q_t(\theta) - e^{2\lambda\tau}q_{t_0}(\theta)| \le C(\varepsilon + \delta_0)e^{2\lambda\tau}C_\phi\|{\bm e}_{\mathrm{qs}}(t_0)\|_n$。正因如此，虽然首阶缩放不改变极值位置，但吸引极小值点的深度 $-q_t(\theta_*)$ 大幅加深，对附近神经元产生愈发强烈的向心角加速度，把原本平坦无力的相关场变成了能够收拢方向的势阱。

**4. 阶段三：极值慢漂移与角度收缩——幅值趋稳如何触发指数级凝聚**

真实动力学中，吸引极值 $\theta_*(t)$ 并非静止不动，如果极值漂移过快，神经元就无法完成汇聚。为了刻画后期汇聚条件，作者在精确平衡假设（$a_k^2 = r_k^2 = A_k > 0$）下引入非死神经元的总幅值变化率 $\mathcal{V}_A(t) = \sum_{k\in\mathcal{N}(t)}|\dot{A}_k(t)|$ 与角能量 $P(t) = \sum_{k\in\mathcal{N}(t)} A_k p_k^2$。定理 5 证明了二者之间的耦合控制链：$\mathcal{V}_A(t)$ 通过指数衰减核上界约束 $P(t)$，进而共同约束残差变化率 $\|\dot{\bm e}\|_n$ 与深度不低于 $R_0 > 0$ 的光滑负向极小值分支的漂移速度：

$$\left|\frac{\mathrm{d}\theta_*(t)}{\mathrm{d}t}\right| \le \frac{C_\psi}{R_0}\left[C_\phi \mathcal{V}_A(t) + 2C_\psi\sqrt{\overline{\mathcal{A}}_T P(t)}\right]$$

当训练进入第三阶段、幅值基本稳定（$\mathcal{V}_A(t) \le \nu_A$ 很小）且初始角能量指数衰减后，极值漂移速度被压低至任意小。定理 6 进一步证明，只要漂移速度满足 $\sup_{t \ge T}|\dot{\theta}_*(t)| < 2R_0\sin d$（其中 $0 < d < \pi/2$ 且吸引带 $[\theta_*(t)-d, \theta_*(t)+d]$ 位于同一开激活单元内），带内任意正神经元群体 $G$ 都会被永久锁在吸引带中，其角直径 $\operatorname{diam}_\theta G(t) = \max_{i,j\in G}|\theta_i(t) - \theta_j(t)|$ 以速率 $c_d = 2R_0\cos d > 0$ 指数级收缩：

$$\operatorname{diam}_\theta G(t) \le e^{-c_d(t-T)}\operatorname{diam}_\theta G(T)$$

即使极值本身仍在缓慢移动，群体内部神经元依然会彼此收拢并实现凝聚；若进一步有 $\dot{\theta}_*(t) \to 0$，则每个神经元直接收敛到该极值方向。对负输出神经元与正极大值点同理成立。

### 损失函数 / 训练策略
理论分析围绕连续时间梯度流 $\dot{\Theta}(t) = -\nabla_\Theta \Phi(\Theta(t))$ 展开，总目标为均方误差与全参数 $L_2$ 权重衰减之和：

$$\Phi(\Theta) = \frac{1}{n}\sum_{i=1}^n (f_\Theta(x_i) - y_i)^2 + \frac{\lambda}{2}\sum_{k=1}^m (a_k^2 + w_k^2 + b_k^2)$$

参数独立初始化为 $\mathcal{N}(0, m^{-2\gamma})$，其中 $\gamma < 1/2$ 对应大初始化（NTK 区域）。主数值实验采用宽度 $m = 200$、$\gamma = 0.4$、全批量 SGD（学习率 $\eta = 0.1$，权重衰减 $\lambda = 10^{-3}$，共 80,000 步）进行验证；文末的 Transformer 锚点函数实验采用 2 层单头解码器模型（$d_{\mathrm{model}} = 400$，$d_{\mathrm{ff}} = 1200$，$d_k = 64$，初始化率 $\gamma = 0.48$）与 AdamW（对所有参数施加解耦权重衰减 $\lambda \in \{0, 0.8\}$，400 epoch，含 40 epoch 线性预热与 360 epoch 余弦退火）。

## 实验关键数据

### 主实验
本文以理论机理分析为主，核心实验在 4 点一维 ReLU 回归任务 $f_\star(x) = 0.2\operatorname{ReLU}(x - 1/3) + 0.2\operatorname{ReLU}(-x - 1/3)$（训练点 ${\bm X}=(-1, -1/3, 1/3, 1)^\top$，测试集为 $[-1,1]$ 上 10,000 个等距点）上精细追踪三阶段诊断量，并在 3 折点复杂目标函数与 2 层 Transformer 锚点复合任务上验证现象普适性。

| 实验阶段 / 场景 | 典型时间窗口 / 配置 | 核心动力学观测量 | 神经元方向与泛化表现 |
|---|---|---|---|
| 阶段一：快速拟合（主实验） | 0 → 447 epoch（$m=200, \gamma=0.4, \lambda=10^{-3}$） | 训练 MSE 极快降至极小值；$\|{\bm e}\|_2$ 贴合 $\|{\bm e}_{\mathrm{qs}}\|_2$；NTK 4 个特征值近乎不变 | 神经元方向保持高度分散；测试 MSE 尚未明显下降 |
| 阶段二：幅值压缩（主实验） | 447 → ~16,000 epoch | 神经元幅值持续下降；NTK 特征值同步衰减（始终高于 $\lambda=10^{-3}$）；$-q_t(\theta_*)/(\lambda/2)$ 显著加深 | 方向开始向极值收拢但仍分散；测试 MSE 出现延迟下降（grokking） |
| 阶段三：神经元凝聚（主实验） | 16,000 → 80,000 epoch | 总幅值变化率 $\mathcal{V}_A(t)$ 维持低位；归一化极值深度在 $-2q_t(\theta_*)/\lambda \approx 1$ 附近形成平台 | 两组神经元角直径近似指数收缩；非死神经元高度凝聚，拟合函数逼近 $f_\star$ |
| Transformer 锚点复合任务 | 2 层 1 头，AdamW，400 epoch，$\lambda=0.8$ vs $\lambda=0$ | $\lambda=0.8$ 使第 1、2 层 $W_Q, W_K$ 的 Frobenius 范数显著收缩 | 50→300 epoch 出现清晰的行向量余弦相似度分块凝聚；留出组合 $(3,4),(4,3)$ 泛化准确率大幅高于 $\lambda=0$ |

### 消融实验
附录 F.1 与 F.2 通过改变初始化尺度 $\gamma$、权重衰减 $\lambda$ 与目标函数结构，系统对比了大初始化+权重衰减与经典路径的异同：

| 配置 | 拟合速度（前 1,000 步） | 80,000 步凝聚状态 | 说明 |
|---|---|---|---|
| 大初始化 + 权重衰减（$\gamma=0.4, \lambda=10^{-3}$） | 快（数百步内即达低训练 MSE） | 全部非死神经元完全凝聚（含 $90^\circ$ 附近低幅值组） | 呈现清晰「先快速拟合、后凝聚」的时间尺度分离；死神经元分散但幅值归零 |
| 大初始化 + 无权重衰减（$\gamma=0.4, \lambda=0$） | 快（数百步内即达低训练 MSE） | 无凝聚，方向保持分散 | 停留在经典 NTK 惰性区域，验证 $\lambda>0$ 是大初始化凝聚的必要驱动 |
| 小初始化 + 无权重衰减（$\gamma=1.0, \lambda=0$） | 慢（需更久逃离原点邻域） | 形成两个主导凝聚组，但部分低幅值非死神经元仍分散 | 拟合与凝聚耦合发生，缺乏大初始化的快速拟合阶段 |
| 三折点目标 $f_A, f_B, f_C$（$\gamma=0.4, \lambda=10^{-3}$） | 快（早期输出已跟踪目标但方向弥散） | 80,000 步均形成窄角凝聚组 | 无论目标为凸（$f_A$）或非凸（$f_B, f_C$），三阶段演化均成立，但凝聚方向数可多于目标折点数 |

### 关键发现
- **准静态平衡与核衰减的精确对应**：主实验图 3(b) 与图 4 中，由实际残差 ${\bm e}(t)$ 计算的 $q_t(\theta)$ 与由准静态近似 ${\bm e}_{\mathrm{qs}}(t)$ 计算的曲线在压缩与凝聚阶段几乎完全重合，且第三阶段归一化极值深度 $-2q_t(\theta_*)/\lambda \approx 1$ 恰好吻合附录 A.2 平衡幅值动力学 $\dot{A}_k = -2A_k(\lambda + 2s_k q_k) \approx 0$ 的稳态预言。
- **大初始化+权重衰减兼具速度与简洁性**：相比小初始化的缓慢起步，大初始化配合权重衰减先借 NTK 快速拟合数据，再借助延迟的幅值压缩实现更彻底的凝聚（连低幅值非死神经元也被收拢），同时自然复现了训练损失早已见底、测试误差后期才骤降的 grokking 曲线。
- **超出两层 ReLU 的经验延伸**：在 2 层 Transformer 的锚点复合任务上，仅将 AdamW 权重衰减从 $\lambda=0$ 调至 $\lambda=0.8$（其余数据与初始化完全一致），即可在两层注意力的 $W_Q, W_K$ 矩阵中同时诱发范数收缩与行向量方向凝聚，并显著提升未见锚点组合 $(3,4)$ 与 $(4,3)$ 的组合泛化能力。

## 亮点与洞察
- **抓住「无切向力却能聚方向」的间接杠杆**：权重衰减在极坐标角方程中投影严格为零，作者没有停留在静态范数极小值分析，而是通过残差方程找到准静态残差 ${\bm e}_{\mathrm{qs}} = -\lambda(K_t + \lambda I_n)^{-1}{\bm y}$ 这一桥梁，清楚揭示了「压低 NTK → 放大残差相关场 → 加深角度势阱」的完整动力链。
- **用幅值变化率 $\mathcal{V}_A(t)$ 打通动态极值与指数收缩**：在相关场随时间演化的非线性系统中，传统固定势场分析失效；定理 5 利用 $\dot{P}$ 中的神奇抵消项（幅值导数与角链式法则项精确相消）将角能量与极值漂移全部归约到 $\mathcal{V}_A(t)$，进而让定理 6 对「移动中的极小值」也能证出严格指数收缩，技术处理非常干净。
- **对理解 grokking 与实用调参的迁移启发**：该三阶段图景说明，大初始化训练配合适度权重衰减时，训练损失见底并不代表表征演化结束；在结构化推理或组合泛化任务中，适当延长后拟合训练并保持非零权重衰减，有助于网络从核插值过渡到低维凝聚特征。

## 局限与展望
- **理论对象仍限于一维输入的两层 ReLU 网络**：高维输入下激活单元几何与球面上的残差相关场极值分布远比一维圆周复杂，多维推广与多层深度网络（尤其是 Transformer 中的注意力与 LayerNorm 耦合）的动力学理论仍属开放问题。
- **阶段衔接依赖部分经验驱动条件**：定理 4 假设激活掩码固定且 $|q_k|+|p_k| \le \varepsilon\lambda$，定理 5 与 6 假设神经元已达精确平衡、停留在固定开单元且 $\mathcal{V}_A(t)$ 足够小；论文坦承核心贡献在于建立机制联系，而非从 $t=0$ 到 $t=\infty$ 无条件打通全过程证明。
- **凝聚方向与真实目标特征未必一一对应**：正如作者在讨论与附录 F.2 中指出的，理论仅保证神经元向残差相关场的吸引极值凝聚，并不保证这些方向与目标函数的真实折点完全重合，实验中也观察到凝聚组数多于目标神经元数以及正则化偏置现象。

## 相关工作与启发
- **vs 小初始化凝聚研究（Maennel et al., 2018; Luo et al., 2021; Zhou et al., 2022; Boursier & Flammarion, 2025）**：已有工作主要刻画极小初始化在原点附近发生的「早期方向对齐」，训练起步慢；本文证明大初始化下权重衰减同样能诱发凝聚，但呈现「先快速核拟合、再压缩、后凝聚」的全新三阶段时序。
- **vs 弱权重衰减下的核-最大间隔相变（Lyu et al., 2024; Kumar et al., 2024）**：Lyu et al. 针对平滑齐次模型在极弱权重衰减下证明了向参数空间最大间隔偏置的转变；本文聚焦非平滑 ReLU 回归与固定 $\lambda > 0$，直接给出单个神经元方向角直径的定量指数收缩率，而非仅停留在全局隐式偏置层面。
- **vs 静态凸重构与神经网络坍塌（Pilanci & Ergen, 2020; Jacot et al., 2025; Kuzborskij & Abbasi-Yadkori, 2026）**：静态凸理论与稳态低秩/神经坍塌分析关注最优解或驻点的几何性质，无法说明梯度流如何动态到达凝聚解；本文补上了从 NTK 惰性拟合通往神经元方向聚集的动态演化机制。

## 评分
- 新颖性: ⭐⭐⭐⭐☆ 首次在大初始化两层 ReLU 回归中通过残差相关场与三阶段动力学，清晰解释了权重衰减诱发神经元凝聚的间接机制。
- 实验充分度: ⭐⭐⭐☆☆ 围绕理论诊断设计了详尽的合成 ReLU 实验并延伸至 2 层 Transformer 锚点任务，但整体仍以小规模受控实验为主，缺少定量汇总表与高维真实数据集验证。
- 写作质量: ⭐⭐⭐⭐☆ 物理直觉与数学推导结合紧密，图示诊断与各阶段定理一一呼应，行文克制且诚实交代假设边界。
- 价值: ⭐⭐⭐⭐☆ 为理解权重衰减超越范数约束的表征简化效应及 grokking 现象提供了极具启发性的动力学框架。

<!-- RELATED:START -->

<div class="related-papers" markdown="1">

## 相关论文

- [\[NeurIPS 2026\] The Symmetries of Three-Layer ReLU Networks](../../NeurIPS2026/optimization/the_symmetries_of_three-layer_relu_networks.md)
- [\[ICLR 2027\] Mapping the Emergence of Regularization-Driven Dynamics in Grokking](mapping_the_emergence_of_regularization-driven_dynamics_in_grokking.md)
- [\[ICLR 2026\] Cautious Weight Decay](../../ICLR2026/optimization/cautious_weight_decay.md)
- [\[ICML 2026\] Sharp Description of Local Minima in the Loss Landscape of High-Dimensional Two-Layer ReLU Networks](../../ICML2026/optimization/sharp_description_of_local_minima_in_the_loss_landscape_of_high-dimensional_two-.md)
- [\[ICLR 2027\] Diffusion Removes Langevin's Conditioning Dependence: A Sharp Gaussian Analysis](diffusion_removes_langevins_conditioning_dependence_a_sharp_gaussian_analysis.md)

</div>

<!-- RELATED:END -->
