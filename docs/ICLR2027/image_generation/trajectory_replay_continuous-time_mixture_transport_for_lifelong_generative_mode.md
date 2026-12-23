---
title: >-
  [论文解读] Trajectory Replay: Continuous-Time Mixture Transport for Lifelong Generative Models
description: >-
  [ICLR 2027][图像生成][持续学习] 本文提出面向连续时间生成模型（流匹配/扩散模型）的轨迹回放框架，通过在历史生成轨迹的中间时刻直接回归冻结的历史速度场而非生成完整样本，在理论上精确恢复历史与新任务概率路径的密度加权混合，并在类增量图像生成与单细胞/显微扰动建模中显著优于生成回放与扩散蒸馏基线。
tags:
  - "ICLR 2027"
  - "图像生成"
  - "持续学习"
  - "流匹配"
  - "轨迹回放"
  - "概率路径混合"
  - "平均速度蒸馏"
---

[![在线阅读](https://img.shields.io/badge/%E5%9C%A8%E7%BA%BF%E9%98%85%E8%AF%BB-papernotes.org-1f6feb?style=flat-square&logo=readthedocs&logoColor=white)](https://papernotes.org/ICLR2027/image_generation/trajectory_replay_continuous-time_mixture_transport_for_lifelong_generative_mode/)  
📖 在 [papernotes.org](https://papernotes.org/ICLR2027/image_generation/trajectory_replay_continuous-time_mixture_transport_for_lifelong_generative_mode/) 阅读本文：支持目录导航、公式/图表渲染与全站搜索。

# Trajectory Replay: Continuous-Time Mixture Transport for Lifelong Generative Models

**会议**: ICLR 2027  
**arXiv**: [2610.26749](https://arxiv.org/abs/2610.26749)  
**OpenReview**: [https://openreview.net/forum?id=q3ecauFvlI](https://openreview.net/forum?id=q3ecauFvlI)  
**代码**: [https://github.com/valence-labs/trajectory_replay](https://github.com/valence-labs/trajectory_replay)  
**领域**: 图像生成  
**关键词**: 持续学习, 流匹配, 轨迹回放, 概率路径混合, 平均速度蒸馏  
**网页版**: [https://papernotes.org/ICLR2027/image_generation/trajectory_replay_continuous-time_mixture_transport_for_lifelong_generative_mode/](https://papernotes.org/ICLR2027/image_generation/trajectory_replay_continuous-time_mixture_transport_for_lifelong_generative_mode/)  

## 一句话总结
本文提出面向连续时间生成模型（流匹配/扩散模型）的轨迹回放框架，通过在历史生成轨迹的中间时刻直接回归冻结的历史速度场而非生成完整样本，在理论上精确恢复历史与新任务概率路径的密度加权混合，并在类增量图像生成与单细胞/显微扰动建模中显著优于生成回放与扩散蒸馏基线。

## 研究背景与动机
以流匹配（flow matching）和扩散模型（diffusion model）为代表的连续时间生成模型已在图像合成和科学建模中展现出强大能力。然而在真实应用中，新数据往往按任务流持续到达，而由于计算成本、隐私或数据许可限制，将历史数据与新数据合并后重新训练往往不可行。在无历史数据存储约束下，生成回放（generative replay）是持续生成学习中最主流的方案：它利用上一阶段冻结的旧模型生成合成样本，与当前新任务的真实样本混合后再训练新模型，从而缓解灾难性遗忘。

这种样本级生成回放放在连续时间生成模型上存在一个结构性瓶颈：每构造一条回放样本，都必须把常微分方程（ODE）从 $t=0$ 完整积分到 $t=1$，不仅每步训练的推理开销极高，而且数值离散化误差会沿整条轨迹不断放大。更糟糕的是，最终生成的含噪终端样本 $\tilde{\bm{x}}_1$ 会被直接当作“真实历史数据”喂给学生模型，导致最优解学到的是退化后的合成分布而非真实历史分布。即便近期有方法（如 Generative Distillation）对生成样本再加噪后回归教师预测，仍无法绕开完整样本生成；同时，现有持续生成方法大多停留在经验层面，缺乏对序贯更新所诱导分布的严格理论刻画。

本文跳出“先生成完整样本、再构造训练数据”的范式，从连续时间传输与概率路径混合的视角重新审视持续学习：既然历史知识已经完整编码在冻结模型的速度场中，就可以在轨迹中途直接对齐速度场，而不必把粒子送到终点 $t=1$。**核心 idea：将持续流匹配更新表述为轨迹级速度场回归（Trajectory Replay），在历史轨迹随机截断的中间时刻对齐冻结历史速度场、同时在新任务条件路径上做流匹配，并配套提出平均速度（MeanFlow）的持续更新规则，使每次更新只需极少步网络评估即可学得历史与新任务概率路径的精确混合。**

## 方法详解

### 整体框架
给定已累积前 $k$ 个任务的冻结历史速度场 $b^{\theta_{\leq k}}$（以及可选的冻结平均速度场 $V^{\theta_{\leq k}}$）和第 $k+1$ 个新任务的数据集 $\mathcal{D}_{k+1}$，轨迹回放以热启动方式复制参数初始化新的联合速度场 $v^{\theta_{\leq k+1}}$。每个优化步中，先采样一个中间时刻 $t \sim \mathcal{U}(\varepsilon, 1]$，随后两条分支并行计算监督信号：历史分支从先验噪声出发，只沿历史模型推进到中间时刻 $t$ 得到探测状态 $\bm{x}_t$，让新速度场直接拟合冻结历史速度场在该处的输出；新任务分支则对真实样本构造标准条件流匹配（CFM）损失。两项损失由稳定性-可塑性系数 $\lambda_k \in (0, 1)$ 加权求和。若启用 MeanFlow 后端，还会在同一轮更新中同步迭代联合平均速度场 $V^{\theta_{\leq k+1}}$，供下一次任务更新时用 1~4 步流映射直接跳到中间时刻。

```mermaid
%%{init: {'flowchart': {'rankSpacing': 24, 'nodeSpacing': 28, 'padding': 6, 'wrappingWidth': 400}}}%%
flowchart TD
    A["输入：冻结历史模型 + 新任务数据"] --> B["采样共享时刻 t"]
    B --> C["历史分支：部分轨迹推进<br/>ODE 积分或 MeanFlow 少步跳跃至 x_t"]
    B --> D["新任务分支：条件流匹配<br/>采样条件状态与条件速度"]
    C --> E["轨迹级速度场回归<br/>λ 权重对齐历史场，1-λ 对齐新任务场"]
    D --> E
    E --> F["稳定性-可塑性权重调度<br/>等任务权重或验证集自适应选择"]
    F --> G["MeanFlow 平均速度持续更新<br/>联合残差学习 V_s,t 供下轮少步回放"]
    G --> H["输出：更新后的联合速度场与平均速度场"]
```

### 关键设计

**1. 轨迹级速度场回归：跳过终点样本生成，直接混合概率路径**

传统生成回放必须把历史粒子完整积分到 $t=1$ 并把产物当作训练数据，导致计算量翻倍且积分误差直接污染监督目标。轨迹回放改为在任意时刻 $t \in (0,1]$ 上，将待更新的联合速度场 $v_t$ 同时向冻结历史速度场 $b_t$ 和新任务速度场 $b'_t$ 回归：

$$\mathcal{J}(v; b, b') := \int_0^1 \Big( \lambda \, \mathbb{E}_{p_t}\big[\|v_t(\bm{x}) - b_t(\bm{x})\|_2^2\big] + (1-\lambda)\, \mathbb{E}_{p'_t}\big[\|v_t(\bm{x}) - b'_t(\bm{x})\|_2^2\big] \Big)\, \mathrm{d}t$$

在实践更新中，新任务边际速度项可无偏替换为标准条件流匹配项，而历史分支只需用冻结模型从先验噪声积分到随机时刻 $t$ 得到中间状态 $\bm{x}_t$，再读取冻结模型在 $\bm{x}_t$ 处的速度作为监督目标。

这样设计带来三重收益。首先，理论证明（Proposition 3.1 与 Theorem 3.2）该目标存在唯一全局最优解，其形式恰好是两个任务速度按各自即时密度与 $\lambda$ 加权的逐点平均，所诱导的概率路径 $\rho_t^\star = \lambda p_t + (1-\lambda) p'_t$ 在终点精确恢复混合分布 $\tilde{q} = \lambda q + (1-\lambda) q'$；且带时间正权重 $\kappa_t$ 的轨迹目标严格等于终端加权前向 KL 散度 $\lambda D_{\mathrm{KL}}(p_1 \parallel \rho_1) + (1-\lambda) D_{\mathrm{KL}}(p'_1 \parallel \rho_1)$，前向 KL 的模式覆盖性质天然抑制任务坍塌。其次，期望积分步数从 $\lceil 1/h \rceil$ 降为 $\lceil t/h \rceil + 1 \approx \frac{1}{2h} + 1$，几乎砍半计算成本，同时 Euler 全局误差上界在期望意义下缩减至不足完整生成的一半。最关键的是误差落点发生了质变：即使数值求解器在中间时刻 $\bm{x}_t$ 存在轻微偏移，冻结教师在 $\bm{x}_t$ 处给出的速度依然是教师自身的精确取值，误差只会轻微改变学生被监督的探测位置，而不会像生成回放那样把错误标签写进训练集。

**2. MeanFlow 平均速度持续更新：把历史轨迹回放压缩到极少步评估**

尽管截断积分减半了 ODE 求解成本，但当教师步长较细或模型较大时，每步训练仍需多次前向传播。为此，作者引入平均速度场 $V_{s,t}(\bm{x}_s) = \frac{1}{t-s}\int_s^t b_\tau(\bm{x}_\tau)\,\mathrm{d}\tau$ 及其诱导的流映射 $\bm{X}_{s,t}(\bm{x}_s) = \bm{x}_s + (t-s)V_{s,t}(\bm{x}_s)$，使模型能在 $N$ 步（如 $N=1$ 或 $4$）内直接从 $0$ 跳到任意中间时刻 $t$，完全摆脱 ODE 步数依赖。

为了在持续学习流中保持平均速度场不断演进，作者将轨迹回放推广到 MeanFlow 恒等式残差 $\mathcal{R}_{s,t}(V, b)$ 上，构建了双任务加权残差目标：

$$\mathcal{K}(V; b, b') := \int_0^1 \!\! \int_s^1 \Big( \lambda \, \mathbb{E}_{p_s}\big[\|\mathcal{R}_{s,t}(V, b)(\bm{x})\|_2^2\big] + (1-\lambda)\, \mathbb{E}_{p'_s}\big[\|\mathcal{R}_{s,t}(V, b')(\bm{x})\|_2^2\big] \Big)\, \mathrm{d}t\,\mathrm{d}s$$

理论证明（Proposition 3.3），该目标的半梯度（stop-gradient）为零当且仅当 $V$ 满足混合速度场 $v^\star$ 的 MeanFlow 恒等式，其唯一解正是混合路径的平均速度 $V^\star_{s,t}$。由于该目标只依赖两个任务的瞬时速度场（历史冻结场和新任务条件速度），联合平均速度场 $V^{\theta_{\leq k+1}}$ 可以与瞬时速度场 $v^{\theta_{\leq k+1}}$ 在同一训练步内并行学习，复用同一批历史探测状态 $\bm{x}_t$，无需先显式构造出完整的 $v^\star$，随后成对传递给下一轮任务更新。

**3. 稳定性-可塑性权重调度：控制跨任务流的全局质量分配**

展开多轮序贯更新后，系数 $\lambda_k$ 不仅影响单次更新的折中，还直接决定所有历史任务在终端混合分布中的质量占比。如果每轮都固定常数 $\lambda$，第 $m$ 轮前的任务权重会按 $\lambda^m(1-\lambda)$ 呈几何衰减，导致早期任务被逐渐稀释。

本文分析并提供了两种调度策略。一是免调参的等任务权重（equal-task）策略 $\lambda_k = k/(k+1)$，保证前 $k$ 个累积任务与第 $k+1$ 个新任务在终端获得完全均匀的 $1/(k+1)$ 质量分配；二是自适应权重（adaptive）策略，在每次更新时扫描候选 $\lambda$ 网格，依据新旧任务验证集指标（如验证集 FID 或能量距离）挑选稳定性与可塑性的最优折中点。实验表明，轨迹回放在免调参的等任务调度下即非常稳健，而传统生成回放往往因为合成样本质量低而被迫在自适应选择中压低 $\lambda$。

### 损失函数 / 训练策略
在第 $k+1$ 次任务更新时，模型参数从上一阶段 $\theta_{\leq k}$ 热启动复制，旧模型参数完全冻结。每个训练步采样共享时刻 $t \sim \mathcal{U}(\varepsilon, 1]$，采用线性条件路径 $\alpha_t=t, \sigma_t=1-t$ 与条件速度 $b_{t|1}(\bm{x}\mid\bm{x}_1)=\bm{x}_1-\bm{x}_0$。瞬时速度场按 $\mathcal{J}^{k+1} = \lambda_k \mathcal{L}_{\mathrm{hist}} + (1-\lambda_k)\mathcal{L}_{\mathrm{inc}}$ 更新；若使用 MeanFlow 后端，在首次任务后先由第一阶段速度场蒸馏初始化 $V^{\theta_1}$，此后每步按 $N$ 次均匀跳跃生成 $\bm{x}_t$，并在 $s=t$ 处采样终点 $\tau_{\mathrm{o}}, \tau_{\mathrm{n}}$（以概率 $p_{\mathrm{diag}}$ 置为对角点 $s$），利用半梯度更新 $V^{\theta_{\leq k+1}}$ 的参数 $\theta^V$。

## 实验关键数据

### 主实验
在三个类增量图像生成基准（Fashion-MNIST 5 任务、CIFAR-10 5 任务、ImageNet-100 潜空间 3 任务，3 个随机种子均值）上，轨迹回放在所有非联合训练方法中均取得最优 FID 和类别分布 KL 散度（KLD）：

| 方法 | Fashion-MNIST FID↓ | Fashion-MNIST KLD↓ | CIFAR-10 FID↓ | CIFAR-10 KLD↓ | ImageNet-100 FID↓ |
|------|--------------------|--------------------|---------------|---------------|-------------------|
| Joint training（全数据上界） | 12.5 (±0.5) | 0.040 (±0.010) | 25.9 (±0.1) | 0.100 (±0.020) | 50.7 (±0.7) |
| Flow matching 朴素微调 | 64.6 (±11.4) | 5.427 (±2.446) | 51.2 (±4.0) | 1.189 (±0.172) | 103.4 (±2.6) |
| LoRA 最佳配置（r=32, α=64） | 66.2 (±11.2) | 5.107 (±2.146) | 50.0 (±3.0) | 1.069 (±0.115) | 104.6 (±2.3) |
| Generative replay (扩散) | 184.9 (±12.6) | 3.680 (±1.320) | 84.3 (±9.1) | 0.590 (±0.110) | 106.3 (±2.5) |
| Generative distillation (扩散) | 25.5 (±1.1) | 0.290 (±0.040) | 38.5 (±4.4) | 0.230 (±0.080) | 85.5 (±3.4) |
| Generative replay (ODE, adaptive λ) | 35.0 (±2.4) | 0.493 (±0.131) | 43.3 (±2.3) | 0.501 (±0.046) | 88.4 (±1.3) |
| Generative replay (MF-1, adaptive λ) | 52.2 (±2.7) | 0.748 (±0.280) | 55.8 (±7.7) | 0.531 (±0.081) | 151.0 (±25.7) |
| **Trajectory replay (ODE, adaptive λ)** | 21.1 (±3.6) | 0.190 (±0.090) | **31.4** (±0.9) | 0.272 (±0.055) | **70.0** (±5.8) |
| **Trajectory replay (MF-1, adaptive λ)** | 20.2 (±2.2) | 0.140 (±0.008) | 33.3 (±0.5) | 0.332 (±0.066) | 70.7 (±5.3) |
| **Trajectory replay (MF-4, equal-task λ)** | **18.0** (±1.7) | 0.090 (±0.030) | 35.1 (±3.1) | **0.211** (±0.023) | 75.3 (±6.8) |

在两个生物学真实场景中，轨迹回放同样展现出领先的无存储持续学习能力：
- **单细胞转录组扰动建模（Parse-PBMC，5 个供体序贯流，Pearson Δ 越高越好）**：朴素微调旧任务保留率崩塌至 0.064、未见扰动泛化（Held-out）仅 0.154；ODE 生成回放（等任务 λ）取得 Fit 0.471 / Retention 0.403 / Held-out 0.330；**ODE 轨迹回放（等任务 λ）达到 Fit 0.515 / Retention 0.450 / Held-out 0.348**，逼近存储全部真实细胞的 Real Replay（Fit 0.496 / Retention 0.500 / Held-out 0.355），且 MF-1 单步跳跃版本几乎无损（0.514 / 0.449 / 0.349）。
- **显微表型持续建模（RxRx1，U2OS-01→02→03 三批次 6 通道图像流）**：ODE 轨迹回放（adaptive λ）将汇集流 FID 降至 **16.8**、DINOv2 FDD 降至 **96.1**，明显优于 ODE 生成回放（FID 22.0 / FDD 119.0）与扩散蒸馏（FID 46.4 / FDD 218.2），最旧批次 U2OS-01 的 FID 从生成回放的 71.4 改善至 39.6。

### 消融实验
以下汇总 RxRx1 显微图像流（3 批次）与图像基准上针对回放后端（ODE vs MeanFlow 步数）和权重策略（adaptive vs equal-task）的对比分析：

| 配置 | RxRx1 U2OS-01 FID↓ | RxRx1 汇集 FID↓ | RxRx1 DINOv2 FDD↓ | 说明 |
|------|--------------------|-----------------|-------------------|------|
| Joint training（全数据上界） | 29.7 (±0.2) | 12.3 (±0.2) | 66.4 (±1.4) | 联合训练参考上界 |
| Real replay（存储真实数据） | 29.7 (±0.4) | 12.2 (±0.3) | 66.1 (±1.0) | 保留历史图像的参考上界 |
| Generative replay (ODE, adaptive λ) | 71.4 (±0.3) | 22.0 (±0.1) | 119.0 (±1.6) | 最旧批次遗忘严重 |
| Generative replay (ODE, equal-task λ) | 70.9 (±1.1) | 22.2 (±0.2) | 121.4 (±1.7) | 换权重策略无法弥补样本退化 |
| Trajectory replay (ODE, adaptive λ) | 39.6 (±0.3) | **16.8** (±0.2) | **96.1** (±1.9) | 平均约 11.5 次教师评估/步，最优无存储结果 |
| Trajectory replay (ODE, equal-task λ) | 40.5 (±0.4) | 17.2 (±0.4) | 99.5 (±2.9) | 免调参仅略差 0.4 FID |
| Trajectory replay (MF-4, equal-task λ) | 46.4 (±3.4) | 18.9 (±0.7) | 101.7 (±2.4) | 4 步流映射，仍显著优于生成回放 |
| Trajectory replay (MF-1, equal-task λ) | 48.9 (±4.5) | 19.4 (±1.2) | 102.2 (±3.2) | 仅 2 次评估（近 6 倍省算力），仅损 ~2.2 FID |

### 关键发现
- **对少步近似的鲁棒性呈现明显不对称**：将 ODE 后端替换为 1 步 MeanFlow（MF-1）时，轨迹回放在 CIFAR-10（31.4→33.3）、ImageNet-100（70.0→70.7）和 Parse-PBMC（Held-out 0.348→0.349）上几乎保持无损；而生成回放在 MF-1 下严重退化（ImageNet-100 FID 从 88.4 飙升至 151.0，Parse-PBMC 掉点约 10%），因为后者必须先产出高质量终端样本，而前者只需中间探测点。
- **自适应权重揭示了生成回放的质量折扣现象**：在 Fashion-MNIST、CIFAR-10 与 RxRx1 上，轨迹回放的自适应权重紧贴理论等任务曲线 $\lambda_k = k/(k+1)$，而生成回放选出的 $\lambda_k$ 明显偏低——验证集准则为了保住画质不得不主动压低低保真合成样本的权重。
- **端到端速度与 MeanFlow 收益边界**：相比 ODE 生成回放，ODE 轨迹回放端到端训练提速 $1.22\times$（FMNIST）至 $1.65\times$（ImageNet-100，节省 25.5 小时）。MeanFlow 并非在所有尺度都更省时：在 ODE 仅需 ~10 步即饱和的小任务（FMNIST）上 ODE 更划算，但在教师积分昂贵的高维任务（ImageNet-100、RxRx1）上 MeanFlow 的摊销成本优势显著。
- **非回放无存储方法普遍失效**：LoRA（即使增大秩到 $r=32$）与渐进微调（GFT）在图像和单细胞基准上均无法保留历史任务，因为它们只限制参数漂移或短暂锚定旧模型，在更新结束时缺乏对旧分布的持久监督目标。

## 亮点与洞察
- **误差落点转移的洞察极具启发性**：生成回放的数值求解误差直接污染了“训练数据”，训练再久也只能拟合有偏分布；而轨迹回放把求解器输出仅仅当作“查询坐标”，标签由冻结教师在该坐标精确给出，将误差从监督目标转移到了采样支撑的轻微偏移，这一视角的转换非常干净。
- **理论与算法高度统一**：从静态前向 KL 极小化出发，推导出连续时间概率路径混合的密度加权最优速度场，再将同一混合结构无缝抬升至 MeanFlow 平均速度残差，使稳定性-可塑性系数 $\lambda$ 从经验超参变成了具有明确概率含义的混合质量权重。
- **可迁移到多模态与科学基础模型的持续更新**：任何基于流匹配或随机插值（stochastic interpolants）的连续时间生成模型（如蛋白质结构生成、分子构象生成、视频流模型）都可以直接套用这套“中途截断 + 速度场回归”的持续微调范式，且无需保留历史训练数据。

## 局限与展望
- **历史模型自身的近似误差仍会累积**：截断轨迹虽然缓解了 ODE 数值求解误差，但无法消除冻结历史速度场本身的建模误差；本文实验最长仅包含 5 个任务，在更长任务流（如数十个阶段）下误差累积与早期类别偏移（KLD 仍高于联合训练）有待进一步检验。
- **MeanFlow 的 JVP 显存开销与自适应扫参成本**：MeanFlow 残差计算涉及 Jacobian-vector product（JVP），在高分辨率多通道状态（如 RxRx1 显微图像）下显存与计算开销显著上升；同时，自适应 $\lambda$ 策略在每次更新都要对多个候选权重完整训练并验证，带来高额超参搜索成本。
- **依赖流匹配框架**：当前方法严格依托连续时间流匹配/概率路径混合框架，如何推广到离散自回归模型或混合模态自回归-流模型仍是开放问题；未来也可结合无需 JVP 的更轻量一步蒸馏方法降低持续更新开销。

## 相关工作与启发
- **vs Generative Replay（Shin et al., 2017; Gao & Liu, 2023）**：生成回放把旧模型完整积分到 $t=1$ 生成合成数据再参与训练，而本文在中间时刻 $t$ 截断并直接回归旧速度场；本文省去近半求解步数且避免合成样本误差污染最优解。
- **vs Generative Distillation（Masip et al., 2025）**：该方法同样用冻结教师提供预测监督，但仍需先生成完整样本再重新加噪，而本文跳过样本生成与再加噪两步；在自然图像与 RxRx1 显微图像流上本文均显著领先（后者 FID 16.8 vs 46.4）。
- **vs Feature Replay（Liu et al., 2020）**：两者都意识到像素级回放昂贵且易出错，但特征回放在固定网络层用生成器合成替代激活，仍受限于生成器保真度；轨迹回放从神经 ODE 连续深度视角看是在每步随机重采样的“时间前缀”上直接查询冻结残差分支，不构造任何替代特征。
- **vs 推理期混合与退火微调（Liu, 2022; Thorkelsdottir & Banerjee, 2026）**：已有概率路径混合多用于冻结模型的推理期组合，或将旧模型单向退火到新任务；本文首次将概率路径混合用于持续学习训练目标，同时保留旧任务并吸收新任务。

## 评分
- 新颖性: ⭐⭐⭐⭐⭐ 将持续生成回放转化为轨迹级速度场回归与概率路径混合，并推广至 MeanFlow 平均速度持续更新，视角统一且巧妙。
- 实验充分度: ⭐⭐⭐⭐⭐ 覆盖可控高斯模拟、三套类增量图像基准以及单细胞转录组与细胞显微两大真实生物场景，消融和成本分析详实。
- 写作质量: ⭐⭐⭐⭐⭐ 理论推导清晰、动机与实验呼应紧密，对误差机制、权重调度和适用边界的分析诚实透彻。
- 价值: ⭐⭐⭐⭐☆ 为流匹配与科学生成模型的无数据持续学习提供了高性价比且理论扎实的实用范式，但长任务流扩展与 JVP 开销仍需后续优化。

<!-- RELATED:START -->

<div class="related-papers" markdown="1">

## 相关论文

- [\[ICLR 2027\] One-Step Generative Modeling via Unbalanced Optimal Transport](one-step_generative_modeling_via_unbalanced_optimal_transport.md)
- [\[ICLR 2026\] JointDiff: Bridging Continuous and Discrete in Multi-Agent Trajectory Generation](../../ICLR2026/image_generation/jointdiff_bridging_continuous_and_discrete_in_multi-agent_trajectory_generation.md)
- [\[ICLR 2026\] AlignFlow: Improving Flow-based Generative Models with Semi-Discrete Optimal Transport](../../ICLR2026/image_generation/alignflow_improving_flow-based_generative_models_with_semi-discrete_optimal_tran.md)
- [\[ICCV 2025\] SANA-Sprint: One-Step Diffusion with Continuous-Time Consistency Distillation](../../ICCV2025/image_generation/sana-sprint_one-step_diffusion_with_continuous-time_consistency_distillation.md)
- [\[CVPR 2026\] Expand and Prune: Maximizing Trajectory Diversity for Effective GRPO in Generative Models](../../CVPR2026/image_generation/expand_and_prune_maximizing_trajectory_diversity_for_effective_grpo_in_generativ.md)

</div>

<!-- RELATED:END -->
