---
title: >-
  [论文解读] Continuous-Time Trajectory Generation from Discrete Observations with Stochasticity
description: >-
  [ICLR 2027][物理/科学计算][连续时间轨迹生成] 本文提出无模型、无得分的连续时间轨迹生成框架 PhiBE-Flow，利用离散观测的短时增量与 Fokker–Planck 方程分部积分直接估计未知 SDE 诱导的概率速度场，在给出时间离散与有限样本收敛界的同时，在随机动力系统、2D 随机 Navier–Stokes 涡量演化与 KTH 视频生成上均显著优于 MCVD 和 PFI（KTH 标准 FVD 从 280.1 降至 227.5）。
tags:
  - "ICLR 2027"
  - "物理/科学计算"
  - "连续时间轨迹生成"
  - "随机微分方程"
  - "概率流"
  - "PhiBE"
  - "无得分变分目标"
---

[![在线阅读](https://img.shields.io/badge/%E5%9C%A8%E7%BA%BF%E9%98%85%E8%AF%BB-papernotes.org-1f6feb?style=flat-square&logo=readthedocs&logoColor=white)](https://papernotes.org/ICLR2027/physics/continuous-time_trajectory_generation_from_discrete_observations_with_stochastic/)  
📖 在 [papernotes.org](https://papernotes.org/ICLR2027/physics/continuous-time_trajectory_generation_from_discrete_observations_with_stochastic/) 阅读本文：支持目录导航、公式/图表渲染与全站搜索。

# Continuous-Time Trajectory Generation from Discrete Observations with Stochasticity

**会议**: ICLR 2027  
**arXiv**: [2609.32026](https://arxiv.org/abs/2609.32026)  
**OpenReview**: [https://openreview.net/forum?id=2xgXkok1NY](https://openreview.net/forum?id=2xgXkok1NY)  
**代码**: [https://github.com/R1fe/PhiBE-Flow](https://github.com/R1fe/PhiBE-Flow)  
**领域**: 物理/科学计算  
**关键词**: 连续时间轨迹生成, 随机微分方程, 概率流, PhiBE, 无得分变分目标  
**网页版**: [https://papernotes.org/ICLR2027/physics/continuous-time_trajectory_generation_from_discrete_observations_with_stochastic/](https://papernotes.org/ICLR2027/physics/continuous-time_trajectory_generation_from_discrete_observations_with_stochastic/)  

## 一句话总结
本文提出无模型、无得分的连续时间轨迹生成框架 PhiBE-Flow，利用离散观测的短时增量与 Fokker–Planck 方程分部积分直接估计未知 SDE 诱导的概率速度场，在给出时间离散与有限样本收敛界的同时，在随机动力系统、2D 随机 Navier–Stokes 涡量演化与 KTH 视频生成上均显著优于 MCVD 和 PFI（KTH 标准 FVD 从 280.1 降至 227.5）。

## 研究背景与动机
真实世界的物理系统在物理时间上连续演化且常带有随机性或混沌特征，但在流体力学、刚体动力学以及视频观测中，我们能拿到的通常只是离散时间点上的采样状态。主流生成模型要么采用自回归方式（如 RNN、Transformer）只拟合相邻采样帧之间的离散转移映射，要么采用桥接式方法（如扩散模型、流匹配、随机插值与 Föllmer 过程）在相邻状态间构造人为的加噪—去噪或输运路径。这些方法虽然能刻画预测不确定性，但它们学习的辅助过程并不对应真实物理时间上的连续演化，在视频或物理场预测中容易出现单帧逼真却违背多尺度物理统计与连续运动一致性的问题。

为了直接建模物理时间上的连续演化，神经 ODE/SDE 及其潜空间变体尝试用神经网络显式拟合随机微分方程（SDE）的漂移项与扩散项。然而在数据驱动的随机系统中，底层 SDE 的漂移与扩散系数均未知；即便想退而求其次只学习具有相同时间边际分布的确定性概率流 ODE，其速度场还依赖于同样未知的时变密度得分 $\nabla_x \log \rho(x, t)$。显式拟合漂移、扩散与得分不仅在高维空间难以扩展，训练期数值积分 SDE 的代价也极高。

本文借助 PhiBE（PDE-based Bellman Equation）从短时观测增量中提取局部漂移与扩散信息的思想，绕开了「先辨识 SDE 系数、再估计密度得分」的两步难题。**核心 idea：将 Fokker–Planck 方程等价改写为概率流连续性方程，先通过分部积分消去未知的密度得分项，再用离散相邻状态增量构造一阶 PhiBE 局部矩估计替代未知漂移与扩散协方差，从而得到一个可直接从离散观测优化的无模型、无得分变分目标（PhiBE-Flow），训练出确定性概率速度场用于任意时间点的连续轨迹生成。**

## 方法详解

### 整体框架
PhiBE-Flow 的目标是：仅给定来自未知 Itô SDE 的离散观测轨迹集合，学习一个确定性时变概率速度场 $v_\theta(x, t)$，使得从初始分布出发按 ODE $\dot{X}_t = v_\theta(X_t, t)$ 积分得到的轨迹在任意时刻 $t$ 都与原随机系统保持一致的边际分布 $\rho(x, t)$。整体流程分为两个阶段：训练阶段对每对相邻观测计算一阶和二阶短时增量，在低维状态空间直接优化（或在图像/视频等高维场景下先经自编码器压缩到潜空间再优化）无得分 PhiBE-Flow 经验目标，全程无需 SDE 数值仿真；推理阶段给定初始状态，通过前向欧拉等 ODE 积分器沿学到的速度场生成连续时间轨迹，高维视觉任务再由解码器映射回图像空间。

```mermaid
%%{init: {'flowchart': {'rankSpacing': 24, 'nodeSpacing': 28, 'padding': 6, 'wrappingWidth': 400}}}%%
flowchart TD
    A["离散观测轨迹<br/>(状态空间 / 编码器潜空间)"] --> B["无得分概率流变分重构<br/>Fokker-Planck → 连续性方程 + 分部积分消得分"]
    B --> C["基于短时增量的 PhiBE 经验目标<br/>用局部一阶/二阶增量替代未知漂移与扩散"]
    C --> D["训练确定性概率速度场<br/>无 SDE 仿真 · 单次前向与雅可比计算"]
    D --> E["ODE 轨迹积分生成<br/>给定初值前向积分（视觉任务经解码器还原）"]
```

### 关键设计

**1. 无得分概率流变分重构：通过分部积分彻底消去未知密度得分**

对于由未知漂移 $b(x)$ 与扩散协方差 $\Sigma(x)=\sigma(x)\sigma(x)^\top$ 驱动的 Itô SDE，其边际密度 $\rho(x,t)$ 满足 Fokker–Planck 方程。作者利用 $\nabla_x \rho = \rho \nabla_x \log \rho$ 将其等价改写为连续性方程 $\partial_t \rho + \nabla_x \cdot (\rho v) = 0$，由此导出与原随机系统边际分布完全一致的确定性概率速度场：

$$v(x, t) = b(x) - \frac{1}{2}\Sigma(x)\nabla_x \log \rho(x, t) - \frac{1}{2}\nabla_x \cdot \Sigma(x)$$

直接最小化参数化速度场 $v_\theta$ 与真实速度场 $v$ 的 $L^2$ 距离需要已知 $\nabla_x \log \rho(x,t)$，这在无模型场景下不可行。作者展开平方误差、舍去与 $\theta$ 无关的项，并对含密度得分的交叉项做空间分部积分，将作用在未知密度上的梯度转移到可微神经网络 $v_\theta$ 的空间雅可比矩阵 $\nabla_x v_\theta$ 上，得到等价的无得分总体目标：

$$\min_{\theta} \int_0^T \mathbb{E}_{X_t \sim \rho(\cdot, t)} \Big[\|v_\theta(X_t, t)\|^2 - 2 v_\theta(X_t, t)\cdot b(X_t) - \Sigma(X_t) : \nabla_x v_\theta(X_t, t)\Big]\,dt$$

这样就无需单独训练 score network 或引入人为噪声调度，从根源上避免了得分估计误差与两阶段误差累积。

**2. 基于短时增量的 PhiBE 经验目标：无模型替代未知漂移与扩散协方差**

消去密度得分后，上式仍然依赖未知的漂移 $b(x)$ 和扩散协方差 $\Sigma(x)$。借鉴 PhiBE 理论，当采样间隔 $\Delta t$ 足够小时，条件一阶增量 $\frac{1}{\Delta t}\mathbb{E}[X_{t+\Delta t}-X_t\mid X_t=x]$ 与条件二阶增量外积 $\frac{1}{\Delta t}\mathbb{E}[(X_{t+\Delta t}-X_t)(X_{t+\Delta t}-X_t)^\top\mid X_t=x]$ 分别以 $O(\Delta t)$ 的一致误差逼近 $b(x)$ 和 $\Sigma(x)$。将其代入无得分总体目标并用观测到的相邻状态差 $\Delta x_i^{(k)} = x_{t_{i+1}}^{(k)} - x_{t_i}^{(k)}$ 替换条件期望，即可得到仅依赖离散观测的经验损失：

$$\widehat{\mathcal{J}}(\theta) = \frac{1}{N N_t}\sum_{i=0}^{N_t - 1}\sum_{k=1}^{N}\left[\|v_\theta(x_{t_i}^{(k)}, t_i)\|^2 - 2 v_\theta(x_{t_i}^{(k)}, t_i)\cdot \frac{\Delta x_i^{(k)}}{\Delta t_i} - \frac{1}{\Delta t_i}\Delta x_i^{(k)\top}\nabla_x v_\theta(x_{t_i}^{(k)}, t_i)\Delta x_i^{(k)}\right]$$

这一构造完全是无模型（model-free）且无仿真（simulation-free）的：训练只需遍历相邻观测对计算速度与空间雅可比，无需知道 SDE 解析形式，也无需像神经 SDE 那样在训练循环内做随机伴随积分。对于高维系统，若已知扩散为常各向同性 $\sigma^2 I_d$，第三项还可进一步简化为散度项 $\sigma^2 \nabla_x \cdot v_\theta$ 以降低计算开销。

**3. 潜空间适配与 ODE 连续轨迹生成：打通低维物理系统到高维视觉序列**

在高维图像与视频空间中直接计算雅可比二次型代价高昂，且像素空间并非良态的动力学流形。为此，PhiBE-Flow 将上述目标自然迁移到紧凑的潜空间：在双摆图像任务中，作者采用保几何编码器（geometry-preserving encoder）将 $32\times 32$ 图像映射到 3 维潜位置，并用有限差分拼接 3 维潜速度构成 6 维动力学状态（解码器训练时对潜变量注入高斯噪声 $\sigma=0.3$ 以增强自回归滚动鲁棒性）；在 KTH 视频任务中，则复用预训练 VQGAN 将 $64\times 64$ 视频帧压缩为 $4\times 8\times 8$ 潜表示。推理时只需对学到的确定性速度场执行前向欧拉等 ODE 数值积分，即可生成任意中间时刻的连续状态并解码回像素空间。

**4. 双误差源收敛保障：刻画时间步长与有限样本量的权衡**

作者在理论上将速度场估计误差分解为「离散采样引起的 PhiBE 总体逼近误差」和「有限轨迹数引起的统计误差」。在局部光滑与半群展开条件下，一阶 PhiBE 带来的总体速度误差为 $O(\Delta t)$，并通过 Grönwall 不等式导出确定性轨迹的指数级误差界；对于固定线性基模型 $\mathcal{V}_p$（含冻结特征层的网络），利用独立轨迹上的 Bernstein 集中不等式给出 $O\big(\sqrt{p\log(2p/\delta)/(N\Delta t)}\big)$ 的有限样本界，合并后得到总收敛界：

$$\|v_N - v\|_{L^2(\mu_L;\Omega)} \le L_v \Delta t + C_{\mathcal{V}}\sqrt{\frac{p\log(2p/\delta)}{N\Delta t}} + o(\Delta t)$$

该界清晰揭示了 $\Delta t$ 的偏差—方差权衡：$\Delta t$ 越小，一阶增量逼近误差越低，但除以 $\Delta t$ 会放大有限样本方差，需要更多独立轨迹 $N$ 来抵消。

### 损失函数 / 训练策略
针对不同复杂度的任务，速度场参数化与训练策略保持统一目标 $\widehat{\mathcal{J}}(\theta)$ 而灵活选择网络结构：在不可逆 OU 过程中采用逐时刻仿射参数化 $v_{\theta_i}(x)=A_i x + \mu_i$，可直接通过正规方程求得闭式最小二乘解；可逆 OU 过程使用 5 层隐藏宽度 50 的 MLP；双摆状态空间使用 2 个残差块、隐藏维度 256 的残差 MLP（Adam，学习率 $10^{-3}$，50 epochs），潜空间动力学学习率调为 $10^{-4}$；KTH 视频则复用 RIVER 发布的预训练 VQGAN 编码器/解码器并在潜空间直接优化 PhiBE-Flow 目标。

## 实验关键数据

### 主实验
在 KTH 人类动作视频预测基准（$64\times 64$，80/20 划分，共 2,391 条视频）上，与扩散模型基线 MCVD 和随机插值/Föllmer 过程基线 PFI 的定量对比如下（标准指标与原始真实帧比较，调整后指标与自编码器重建真实帧比较）：

| 方法 | 标准 MSE ($\times 10^{-2}$) ↓ | 标准 FVD ↓ | 标准 PSNR ↑ | 标准 SSIM ↑ | 调整后 MSE ($\times 10^{-2}$) ↓ | 调整后 FVD ↓ | 调整后 PSNR ↑ | 调整后 SSIM ↑ |
|------|------|------|------|------|------|------|------|------|
| MCVD | 0.8550 | 307.3 | 20.68 | 0.6986 | – | – | – | – |
| PFI | 0.6637 | 280.1 | 21.78 | 0.7254 | 0.6576 | 247.1 | 21.82 | 0.7372 |
| **PhiBE-Flow** | **0.4405** | **227.5** | **23.56** | **0.7663** | **0.4305** | **192.7** | **23.66** | **0.7800** |

### 多系统验证与收敛分析
原文未设置模块移除消融表，而是通过 4 个复杂度递增的系统与标度律实验验证理论与方法有效性：

| 实验系统 | 状态/表征维度 | 速度场模型 | 核心观测结果 |
|----------|--------------|------------|-------------|
| 2D OU 过程（不可逆 / 可逆） | $\mathbb{R}^2$ | 逐时刻仿射闭式解 / 5 层 MLP | 精确复现破缺细致平衡下的稳态环形概率流；可逆情形全局 $L^2$ 速度误差随观测点数 $N_t$ 按 $O(N_t^{-1})$ 衰减、随轨迹数 $N$ 按 $O(N^{-1/2})$ 衰减，与理论标度一致 |
| 随机双摆（Acrobot） | 4D 状态 / 6D 保几何潜状态（$32\times 32$ 图像） | 残差 MLP（2 残差块，宽 256） | 状态空间与视觉潜空间均紧密跟踪双关节角度/角速度的非线性演化并保持双连杆几何结构 |
| 2D 随机 Navier–Stokes | $128\times 128$ 涡量场（1,000 条轨迹，$\Delta t=0.5$） | 神经网络速度场 | 预测误差图显著小于 MCVD 和 PFI；在涡量拟能谱（enstrophy spectrum）上跨宽波数范围（尤其高频小尺度结构）最贴近真值，避免 MCVD 的高频能量耗散 |
| KTH 视频生成 | $64\times 64$ 帧 → $4\times 8\times 8$ VQGAN 潜空间 | 潜空间概率速度场 | 标准 FVD 较 PFI 降低 52.6（-18.8%），标准 MSE 降低 33.6%，长时序滚动中人体结构与运动漂移明显更小 |

### 关键发现
- **理论标度律在神经网络上得到印证**：在可逆 2D OU 过程中，固定 $N_x=30{,}000$ 改变时间步数 $N_t \in [10, 2560]$ 时，全局 $L^2$ 速度误差近似按 $O(N_t^{-1})$ 下降；固定 $N_t=3{,}000$ 改变轨迹数 $N_x \in [100, 51200]$ 时按 $O(N^{-1/2})$ 下降，与 Corollary 1 给出的 $O(\Delta t) + O(N^{-1/2})$ 趋势高度吻合。
- **非平衡稳态概率流的可恢复性**：在漂移与扩散矩阵不对易的不可逆 OU 系统中，尽管边际分布已收敛至稳态高斯，但细致平衡破缺导致存在持续的非零概率环流；PhiBE-Flow 成功还原了闭合椭圆轨道上的稳态概率流，而仅匹配边际分布的静态方法难以刻画这一动力学特征。
- **多尺度物理统计与高维长时稳定性**：在 2D 随机 Navier–Stokes 涡量场预测中，MCVD 在高波数区出现严重的高频能量损失，PFI 在小尺度上偏差较大，而 PhiBE-Flow 更好地守恒了全谱段拟能谱；迁移到 KTH 视频潜空间后，同样表现出更低的运动漂移与更高的 PSNR/SSIM。

## 亮点与洞察
- **「分部积分消得分 + 短时增量代系数」的一步直达设计**：传统概率流方法要么需要已知物理方程，要么需要额外估计时变 score function；本文把 Fokker–Planck 连续性方程的分部积分与 PhiBE 局部一/二阶矩估计拼在一起，直接把未知漂移、扩散和密度得分全部替换为观测数据上的相邻差分，公式极简却数学严密。
- **物理时间演化替代人为桥接时间**：扩散模型和随机插值引入的是人为构造的伪时间轴（从噪声到下一帧），而 PhiBE-Flow 直接在真实物理时间 $t$ 上学习连续概率速度场，使得单次 ODE 积分即可输出任意中间时刻状态，天然契合科学计算与物理一致视频生成。
- **可迁移的潜空间动力学包装范式**：在双摆图像实验中，作者用「保几何编码器 + 有限差分速度拼接 + 含噪潜变量解码器」把静态视觉帧提升为二阶物理相空间，这一组合可直接迁移到其他无状态标注的视觉物理控制或世界模型潜动力学学习中。

## 局限与展望
- **SDE 马尔可夫假设限制**：方法假设观测动力学背后存在一个 Itô SDE，对于存在强非马尔可夫长程记忆、突发外部控制输入或离散跳变（jump process）的真实世界过程（如复杂开放域视频）并不一定成立。
- **高维雅可比计算与自编码器瓶颈**：经验损失中的 $\Delta x^\top \nabla_x v_\theta \Delta x$ 在高维空间直接计算代价较大（虽可用方向导数/JVP 加速，但论文正文仅提及常各向同性扩散简化），导致高维视觉任务强依赖预训练自编码器的潜空间几何保真度，编解码器本身的重建误差构成性能上限（从 KTH 标准与调整后 FVD 差值约 35 可见一斑）。
- **实验覆盖面与消融深度不足**：KTH 是分辨率仅 $64\times 64$、背景单一的经典小规模视频数据集，尚未在现代高分辨率复杂物理视频基准（如 PHYRE、VideoPhy 等）上验证；同时 Navier–Stokes 与 KTH 均缺少详细的网络结构超参、计算耗时对比以及关于时间步长 $\Delta t$ 敏感性/扩散项去除的消融实验。
- **理论界的适用范围**：有限样本收敛界（Theorem 2）仅针对固定线性基函数空间，尚未覆盖端到端联合训练的深度神经网络，且总收敛界仅针对观测时刻的速度场误差，未直接给出学到速度场在长时序积分后的全局轨迹误差界。

## 相关工作与启发
- **vs 扩散视频预测（如 MCVD）**：MCVD 通过条件扩散在人为加噪—去噪时间轴上逐帧或分块生成，擅长视觉采样但不显式建模物理时间连续演化，在流体高频能谱与长时运动一致性上明显弱于 PhiBE-Flow；不过扩散模型在开放域复杂纹理生成上仍具更强表达力。
- **vs 随机插值与 Föllmer 过程（如 PFI）**：PFI 在相邻离散观测之间构造随机桥进行概率预测，同样能处理随机流体与视频，但其插值路径并非真实物理 SDE 的概率流；PhiBE-Flow 直接估计底层 SDE 诱导的概率速度场，在 Navier–Stokes 高频拟能谱与 KTH 全指标上全面领先 PFI。
- **vs 神经 SDE / 潜 SDE（如 Stochastic Adjoint、SDE Matching）**：神经 SDE 显式参数化漂移与扩散并在训练时进行随机轨迹积分或变分推断，高维扩展性受限；PhiBE-Flow 放弃辨识单独的漂移/扩散系数，直接以无仿真、无得分方式拟合等价的确定性概率流，显著简化了训练流程，但代价是推理输出的是确定性概率流轨迹而非单条随机样本路径。

## 评分
- 新颖性: ⭐⭐⭐⭐☆ 将 PhiBE 局部矩估计与 Fokker–Planck 分部积分结合，提出极简且理论自洽的无模型、无得分概率流目标，思路非常优雅。
- 实验充分度: ⭐⭐⭐☆☆ 覆盖了从解析 OU、双摆、2D 随机 Navier–Stokes 到 KTH 视频的递进验证，但视频基准规模偏小且缺乏细粒度消融与高维网络细节。
- 写作质量: ⭐⭐⭐⭐☆ 数学推导严谨清晰，动机与方法衔接自然，附录证明完整。
- 价值: ⭐⭐⭐⭐☆ 为从离散观测学习连续时间随机动力学提供了一条无需得分估计与 SDE 仿真的新路径，对科学计算与物理一致生成建模具有较高启发价值。

<!-- RELATED:START -->

<div class="related-papers" markdown="1">

## 相关论文

- [\[ICLR 2027\] Walking the Score Manifold: Continuous-time Generative Dynamics on Learned Data Manifolds](walking_the_score_manifold_continuous-time_generative_dynamics_on_learned_data_m.md)
- [\[AAAI 2027\] Q-REM: Hybrid Quantum-Conditioned Physics-Aware Latent Diffusion for Continuous Radio Map Generation](../../AAAI2027/physics/q-rem_hybrid_quantum-conditioned_physics-aware_latent_diffusion_for_continuous_r.md)
- [\[ICLR 2027\] OxiGen: Oxidation-State-Aware Crystal Generation](oxigen_oxidation-state-aware_crystal_generation.md)
- [\[ICLR 2027\] Generative Forecasting from Coarse Observations: Does Cascading Help?](generative_forecasting_from_coarse_observations_does_cascading_help.md)
- [\[ICLR 2026\] CFO: Learning Continuous-Time PDE Dynamics via Flow-Matched Neural Operators](../../ICLR2026/physics/cfo_learning_continuous-time_pde_dynamics_via_flow-matched_neural_operators.md)

</div>

<!-- RELATED:END -->
