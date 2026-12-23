---
title: >-
  [论文解读] Walking the Score Manifold: Continuous-time Generative Dynamics on Learned Data Manifolds
description: >-
  [ICLR 2027][物理/科学计算][连续时间生成动力学] 本文利用预训练分数模型诱导的黎曼几何先验构造流形感知插值路径，将时间序列、PDE 时空场、分子动力学和自然视频的连续时间生成转化为无需 ODE 求解器反传的局部速度回归问题，并通过路径相对横向指数稳定目标与潜在变量 CVAE 框架实现长时稳定且多模态的连续时间演化。
tags:
  - "ICLR 2027"
  - "物理/科学计算"
  - "连续时间生成动力学"
  - "分数流形"
  - "无模拟训练"
  - "横向指数稳定性"
  - "时空物理建模"
---

[![在线阅读](https://img.shields.io/badge/%E5%9C%A8%E7%BA%BF%E9%98%85%E8%AF%BB-papernotes.org-1f6feb?style=flat-square&logo=readthedocs&logoColor=white)](https://papernotes.org/ICLR2027/physics/walking_the_score_manifold_continuous-time_generative_dynamics_on_learned_data_m/)  
📖 在 [papernotes.org](https://papernotes.org/ICLR2027/physics/walking_the_score_manifold_continuous-time_generative_dynamics_on_learned_data_m/) 阅读本文：支持目录导航、公式/图表渲染与全站搜索。

# Walking the Score Manifold: Continuous-time Generative Dynamics on Learned Data Manifolds

**会议**: ICLR 2027  
**arXiv**: [2609.17901](https://arxiv.org/abs/2609.17901)  
**OpenReview**: [https://openreview.net/forum?id=PtLnLKwE1k](https://openreview.net/forum?id=PtLnLKwE1k)  
**领域**: 物理/科学计算  
**关键词**: 连续时间生成动力学, 分数流形, 无模拟训练, 横向指数稳定性, 时空物理建模  
**网页版**: [https://papernotes.org/ICLR2027/physics/walking_the_score_manifold_continuous-time_generative_dynamics_on_learned_data_m/](https://papernotes.org/ICLR2027/physics/walking_the_score_manifold_continuous-time_generative_dynamics_on_learned_data_m/)  

## 一句话总结
本文利用预训练分数模型诱导的黎曼几何先验构造流形感知插值路径，将时间序列、PDE 时空场、分子动力学和自然视频的连续时间生成转化为无需 ODE 求解器反传的局部速度回归问题，并通过路径相对横向指数稳定目标与潜在变量 CVAE 框架实现长时稳定且多模态的连续时间演化。

## 研究背景与动机
时间演化数据的生成建模（涵盖自然视频、偏微分方程驱动的时空物理场及分子动力学轨迹）长期建立在固定离散时间网格之上，无论是早期循环随机预测模型还是视频扩散模型（如 Video Diffusion Models、Make-A-Video），都将学到的动力学绑定在训练数据的采样分辨率上。以 Neural ODE、Latent ODE 和 Vid-ODE 为代表的连续时间模型试图通过学习向量场打破时间网格限制，支持任意时刻查询与时间超分辨率；但即便采用连续时间参数化，训练监督仍然只在离散观测时刻注入。在两个观测帧之间状态究竟该如何演化，模型缺乏直接约束——若借用流匹配（Flow Matching）或 Rectified Flow 中常见的欧氏直线插值，中间轨迹极易穿过脱离真实数据流形的非物理区域，导致视频帧出现重影伪影，或在分子动力学中产生化学键骤缩等不合理构型。

更棘手的问题来自长时外推的误差累积与未来多模态性。一方面，如果采用类似流匹配的局部回归实现无模拟（simulation-free）训练、避免昂贵且不稳定的 ODE 伴随反传，模型在训练阶段从未见过自身长时积分产生的偏移状态，微小局部误差会在 rollout 中不断放大并偏离流形；另一方面，部分可观测系统（如仅观测单一化学物种的 Gray-Scott 反应扩散系统，或给定前几帧的视频外推）在同一历史条件下对应多条合理未来，直接学习确定性向量场是病态的，且普通局部收缩正则会在分叉处把不同模态强行拉向错误分支。

本文的切入角度在于：预训练分数模型（score-based model）不仅编码数据分布，其分数雅可比矩阵还刻画了数据流形的局部切空间与法空间结构，能够自然诱导一条“贴着流形走”的测地线插值先验。**核心 idea：将连续时间生成建模表述为在预训练分数流形上的随机行走——先用冻结的分数模型和摊销测地插值器将稀疏观测转化为稠密的流形感知局部速度目标，再通过历史条件潜变量 CVAE 与路径相对横向收缩目标，无模拟地训练兼具多模态生成能力与长时滚动稳定性的步长条件向量场。**

## 方法详解

### 整体框架
整个方法分两阶段完成：首先利用预训练的流匹配/分数模型在轻度加噪的提升空间（lifted space）构造分数诱导黎曼度量，并训练一个摊销神经插值器来快速近似相邻观测帧之间的测地线，从而将离散观测序列转化为任意连续时刻与任意步长下的局部演化目标；随后冻结该几何先验，训练由全轨迹后验编码器、历史条件先验编码器与步长条件向量场构成的随机连续时间生成模型，并在训练中注入正交扰动与横向回归校正，使推理时既可用 $h=0$ 做连续时间 ODE 积分，也可用 $h>0$ 做大步长快速前推。对于高维自然视频，整个流程可直接运行在预训练帧自编码器的潜空间中。

```mermaid
%%{init: {'flowchart': {'rankSpacing': 24, 'nodeSpacing': 28, 'padding': 6, 'wrappingWidth': 400}}}%%
flowchart TD
    A["离散观测序列<br/>相邻帧对"] --> B["分数流形摊销插值先验<br/>提升→测地能量→去噪"]
    B --> C["多尺度局部演化目标<br/>切线 h=0 与割线 h>0"]
    C --> D["路径相对横向收缩稳定化<br/>正交扰动与指数回归校正"]
    A --> E["潜变量条件随机动力学<br/>后验编码与历史先验对齐"]
    D --> F["步长条件向量场训练<br/>无模拟局部速度回归"]
    E --> F
    F -->|h=0 ODE积分 / h>0 直接步进| G["任意时刻连续生成与长时外推"]
```

### 关键设计

**1. 分数流形摊销插值先验：用冻结分数模型的黎曼度量替代欧氏直线插值**

在离散观测帧之间直接做欧氏线性插值会穿越低密度非流形区，而每次训练在线求解黎曼测地线边值问题又过于昂贵。本文基于预训练的流匹配/分数模型，利用其在固定去噪时刻 $r_m < 1$（规避干净数据端 $r=1$ 的奇异性）处的分数雅可比 $J_\psi(x, r_m) = D_x s_\psi(x, r_m)$ 构造半正定黎曼度量 $G(x) = J_x^\top J_x$（或加少量 Tikhonov 正则 $\lambda_G I$）。因为分数沿流形切向变化缓慢、沿法向剧烈变化，该度量天然赋予切向运动低代价、法向偏移高代价。

为实现高效复用，方法先通过预训练概率流 ODE 将相邻干净端点逆向提升至 $r_m$ 时刻，在提升空间里用轻量网络 $\varphi_\omega$ 学习带边界零点因子的桥接修正项 $\bar{\gamma}_t = (1-t)\bar{x}_0 + t\bar{x}_1 + \alpha t(1-t)\varphi_\omega(\bar{x}_0, \bar{x}_1, t)$，通过自动微分与 JVP 最小化点态度量能量 $\frac{1}{2}\|J_{\bar{\gamma}_t}\dot{\bar{\gamma}}_t\|_2^2$（训练前期将权重 $\alpha$ 从 0 渐增至 1），最后再沿正向概率流去噪回干净空间。理论分析（Proposition 4）还表明，度量能量可分解为“测地长度平方 × 相位速度方差”，因此最小化能量不仅找到最短流形路径，还自动选定均匀度量速率的参数化；若有领域先验（如完整观测的 PDE 残差或分子轨迹的段间速度连续性与欧氏速度下界），也可直接叠加到插值器目标中而不破坏端点精确性。

**2. 多尺度局部演化目标：将连续时间 ODE 学习转化为无模拟的步长条件回归**

传统 Neural ODE 需要对整个时间区间做数值积分并通过伴随法反传梯度，计算昂贵且易在刚性动力学下失稳。有了冻结的流形插值路径 $x_t = \gamma(t)$ 后，模型可在任意连续时刻 $t$ 和预测步长 $h \ge 0$ 上构造局部演化目标：当 $h=0$ 时取通过去噪流 JVP 计算的瞬时切速度 $\dot{x}_t$，当 $h>0$ 时取有限步割线平均速度 $(x_{t+h}-x_t)/h$。向量场 $v_\theta(x_t, z, h)$ 以步长 $h$ 为显式条件，在训练批次中按一定比例（如 KTH 实验中 $p_{\text{tan}}=0.2$）混合采样切线与割线目标。这样既彻底免去了训练期 ODE 求解器反传，又让同一模型在推理时兼顾两种模式：$h=0$ 切片可交给 RK4 或自适应 Dormand-Prince 求解器执行任意时刻精确积分，$h>0$ 切片则支持单步或粗步长快速 rollout。

**3. 潜变量条件随机动力学：用 CVAE 变分下界解耦历史多模态未来**

当系统存在不可观测状态（如 Gray-Scott 中隐藏的第二个化学物种，或二维环形流形上的未观测分叉选择）时，同一历史前缀对应多个合法未来。直接回归确定性向量场会导致预测均值化，并让横向收缩目标在分叉处产生矛盾标签。本文引入序列级潜变量 $z$，假设给定 $z$ 后局部演化条件独立于历史细节，即 $p_\theta(\Delta_h x_t \mid x_{\le t}, z) = p_\theta(\Delta_h x_t \mid x_t, z)$，从而将每个 $(t, h)$ 上的条件局部演化建模为条件变分自编码器（CVAE）。

训练时引入接收完整序列的摊销后验 $q_\phi(z \mid x)$ 与仅看截至时刻 $t$ 历史的因果先验 $p_\vartheta(z \mid x_{\le t})$：高斯似然使重构项直接退化为潜变量条件速度匹配，而 KL 项迫使历史先验对齐全轨迹后验。Proposition 1 进一步证明，在固定离散化设置下，对所有局部 $(t, h)$ 平均后的局部 ELBO 在缩放与常数意义下仍是整条序列对数似然的下界。推理时只需按已观测历史从先验 $p_\vartheta(z \mid x_{\le t})$ 采样不同的 $z$，即可生成多条彼此区分但均贴合流形的未来轨迹。

**4. 路径相对横向收缩稳定化：将控制论指数稳定转化为法向去噪分数匹配**

无模拟局部回归的最大隐患是推理漂移：训练只在参考路径 $\Gamma$ 上监督向量场，一旦积分误差把状态推离路径，模型缺乏将其拉回的机制。本文从参考路径周围的管状邻域 $U_\rho$ 出发，定义了理想路径相对场 $v^\star(x) = \tau(\pi(x)) - \lambda e(x)$，其中 $\pi(x)$ 是到参考路径的最近点投影，$e(x)=x-\pi(x)$ 为横向位移，$\tau$ 为切向速度。Proposition 2 与 Corollary 2.1 证明该理想场不仅满足横向位移的指数衰减 $\|e(y_t)\| \le e^{-\lambda(t-t_0)}\|e(y_{t_0})\|$，也满足 Manchester & Slotine 的无穷小横向收缩准则；Proposition 3 进一步给出逼近误差界：只要学习到的向量场横向误差 $\varepsilon_\perp < \lambda \rho$，所有轨迹都会指数收缩进半径为 $\varepsilon_\perp / \lambda$ 的稳定管道内。

为了在有限步长 $h \ge 0$ 下把这一几何结构落成可计算的回归目标，训练时在状态 $x_t$ 上沿正交于局部目标 $\Delta_h x_t$ 的单位方向 $\eta$ 注入多尺度扰动 $\tilde{x}_t = x_t + \sigma_k \eta$，并推导出距离原始目标最近的精确指数衰减修正目标：

$$
\tilde{\Delta}_h x_t = \Delta_h x_t + c(h, \lambda)\sigma_k \eta, \qquad c(h, \lambda) = \begin{cases} \dfrac{e^{-\lambda h} - 1}{h}, & h > 0, \\ -\lambda, & h = 0. \end{cases}
$$

正交于割线（而非仅正交于切线）确保修正项不篡改纵向推进步幅；而在 $h=0$ 极限下，当 $\lambda = \sigma_k^{-2}$ 时，$-\lambda e$ 恰好等于法向高斯扰动下的条件去噪分数 $\nabla^\perp_{\tilde{x}}\log p(\tilde{x}\mid x)$。因此该目标兼具切向速度匹配与法向去噪分数匹配的双重含义，在无需昂贵雅可比正则项的情况下直接教导模型如何纠偏。

### 损失函数 / 训练策略
最终阶段仅优化向量场 $v_\theta$、后验编码器 $q_\phi$ 与先验编码器 $p_\vartheta$（分数模型与插值器保持冻结），最小化期望损失：

$$
\mathcal{L}(x) = \frac{1}{2\sigma^2}\mathbb{E}_{t, h, k, \eta}\,\mathbb{E}_{q_\phi(z\mid x)}\!\left[\|\tilde{\Delta}_h x_t - v_\theta(x_t + \sigma_k \eta, z, h)\|^2\right] + \mathbb{E}_t\!\left[\mathrm{KL}\!\left(q_\phi(z\mid x)\,\|\,p_\vartheta(z\mid x_{\le t})\right)\right]
$$

噪声尺度 $\sigma_k$ 按对数几何网格采样（如 2D 实验在 $[0.001, 0.05]$、KTH 在 $[0.01, 0.5]$、分子动力学在 $[0.01, 0.1]\,\text{\AA}$）。实践中的一个关键训练细节是在多数实验中对 KL 项向后验参数截断梯度（stop-gradient），仅让后验接受重构梯度，使 KL 起到类似 posterior matching 的先验对齐作用，避免后验坍塌。主干网络按数据模态适配：2D 轨迹用残差 MLP + 因果膨胀 TCN，PDE 时空场用带潜变量交叉注意力的 2D U-Net，分子动力学用 12 层等变图神经网络 EGNN，KTH 视频则在 55.3M 参数 KL 自编码器的 $4\times 32\times 32$ 潜空间内使用 AdaGN U-Net。优化器统一采用 AdamW 配合学习率预热，单张 L40S/A6000/A100 即可在 1–3 天内完成各实验。

## 实验关键数据

### 主实验
论文在 2D 分叉流形、Navier-Stokes 涡度场、Gray-Scott 反应扩散 PDE、MD17 乙醇分子动力学以及 KTH 自然视频（$128\times 128$）五个场景下验证了中间态合理性、随机长时分布匹配与视频生成性能。

| 任务与数据集 | 指标 | 本文 (Ours) | 对比基线 | 变化 / 结论 |
|---|---|---|---|---|
| Gray-Scott 冻结插值先验（细粒度真值，$w=10$） | rel-L2 ↓ / spectral ↓ | **0.019** / **0.134** | 线性插值：0.055 / 0.471 | 误差降至 1/2.9，频谱失真降至 1/3.5 |
| Gray-Scott 2× 稀疏帧距生成场（$w=20$） | rel-L2 ↓ / spectral ↓ | 0.115 / **0.335** | 线性目标：0.177 / 0.439；Neural ODE：**0.060** / 0.482 | 频谱物理合理性最优，Neural ODE 频谱最差 |
| Gray-Scott 部分观测随机分布外推（归一化 SWD，近 1 为佳） | $T=64$ / $T=128$ / $T=256$ | **0.98** / **0.75** / **0.75** | 确定性 FNO：5.70 / 5.72 / 6.49 | 4× 训练时域外推仍保持仿真器级分布匹配 |
| KTH Actions 视频外推（1–5 帧预测 6–10 帧） | SSIM ↑ / PSNR ↑ / LPIPS ↓ | **0.868** / **29.46** / **0.099** | Vid-ODE：0.859 / 29.21 / 0.125 | 三项指标全面超越 Vid-ODE |
| KTH Actions 视频插值（奇数帧预测偶数帧） | SSIM ↑ / PSNR ↑ / LPIPS ↓ | 0.904 / 31.86 / 0.090 | Vid-ODE：0.912 / 33.08 / 0.049；Ours (linear)：0.890 / 29.59 / 0.086 | 插值指标显著优于线性目标，且半帧无重影 |

在全观测双物种 Gray-Scott 实验中（真值 PDE 残差下界为 $1.79\times 10^{-5}$），仅靠分数几何（V-score）即可将 rel-L2 从线性插值的 0.0768 降至 0.0283、残差从 $7.9\times 10^{-4}$ 降至 $3.5\times 10^{-4}$；若将 PDE 残差直接加入插值器监督（V-phys），rel-L2 进一步降至 0.0035、残差达 $5.4\times 10^{-5}$；即使在推理期对路径做 2000 步纯 FFT 物理精修，从分数路径出发仍能降到 $5.6\times 10^{-5}$，远优于从线性路径出发的 $1.6\times 10^{-4}$。在 MD17 乙醇分子动力学中，加入段间速度连续性与欧氏速度下界惩罚后，段间速度折角从无惩罚的 $92.5^\circ$ 降至 $28.0^\circ$（真值 $8.9^\circ$），且生成的 O-H 键长与 C-O-H 键角在观测帧之间保持物理稳定，而线性目标与 Neural ODE 在中间时刻出现键长骤缩至约 1/3 和剧烈键角尖峰。

### 消融实验
下表汇总了 2D 分叉流形（表 13）与 2D/Navier-Stokes 横向收缩测量（表 1）的核心消融结果，检验分数先验、潜变量与横向目标校正各自的作用：

| 实验与配置 | 偏离流形误差 ↓ / 分支准确率 ↑ | 实测横向衰减率 ↓ | 收缩比例 ↑ / 说明 |
|---|---|---|---|
| 2D 完整模型（score + corrected + latent，$\lambda=10$） | **0.007** / **1.000** | **-5.4** | 中位点态特征值 $\lambda_\perp=-8.28$，98% 管域收缩 |
| 2D 去掉潜变量（-latent） | 0.009 / 0.047 | -4.0 | 接近随机猜测 $1/16$，无法区分支路导致模态混淆 |
| 2D 仅加输入噪声、去掉目标校正（-correction） | 0.024 / 1.000 | +0.0 | $\lambda_\perp=-0.31$，偏离状态原地环绕无法回拉 |
| 2D 分数目标换线性目标（-score → linear） | 0.036 / 1.000 | -3.6 | 偏离流形误差增大 5 倍以上 |
| Navier-Stokes 完整模型（$\lambda=1$） | — | **-0.90** | **100%** 扰动收缩，64 帧 LPIPS 在粗步长下最稳 |
| Navier-Stokes 仅输入噪声（input noise） | — | +0.00 | 47% 扰动收缩，粗步长 rollout 严重失真 |
| Navier-Stokes 无噪声基线（vanilla） | — | -0.13 | 75% 扰动收缩，误差随步数累积崩坏 |

### 关键发现
- **仅加输入噪声不等于横向稳定**：在 2D 和 Navier-Stokes 实验中，只做正交输入扰动而不改回归目标（`-correction` / `input noise`）反而使实测横向衰减率退化为 `+0.0`，甚至比无噪声基线更差；只有配合 $c(h,\lambda)\sigma_k\eta$ 目标校正，才能实现 98%–100% 区域的强横向收缩，并在直接割线步进、固定步长 RK4 和自适应 Dormand-Prince 三种推理求解器下全面降低 LPIPS 累积误差。
- **观测点高精度不代表中间态合理**：在 $w=20$ 的 Gray-Scott 与 MD17 分子动力学实验中，端到端训练的 Neural ODE 虽然在离散观测端点拟合极准（端点误差仅 0.003），但其中间状态频谱失真最严重（0.482），并在乙醇分子中产生完全违背化学常识的键长塌缩；而分数监督场忠实继承了教师插值器的流形合理性（rel-L2 0.115 vs 教师 0.116，spectral 0.335 vs 0.331）。
- **KTH 插值与外推呈现差异化表现**：在 KTH 10 帧外推上本文全面胜出；在奇数帧插值上，定量指标略低于 Vid-ODE，但半帧可视化揭示 Vid-ODE 在未监督中间时刻存在明显手臂双曝光重影，且在 4× 时间超采样的外推阶段更易漂离流形。

## 亮点与洞察
- **用分数雅可比替代人工几何先验**：将 Saito & Matsubara 的分数诱导度量与 Metric Flow Matching 的摊销桥接网络结合，无需知道显式流形方程即可自动获得均匀度量速率的测地插值监督。这一设计使“无模拟流匹配”首次从静态噪声-数据分布传输自然推广到任意时刻的时间动力学学习。
- **控制论收缩稳定与去噪分数匹配的统一**：从管状邻域指数回归 $v^\star(x)=\tau(\pi(x))-\lambda e(x)$ 出发，不仅给出了带显式误差管半径 $\varepsilon_\perp/\lambda$ 的理论保证，还推导出统一的有限步长闭式系数 $c(h,\lambda)=(e^{-\lambda h}-1)/h$，并揭示其在 $h\to 0$ 时就是法向去噪分数匹配。这种“几何纠偏即局部去噪”的视角可直接迁移到各类自回归神经 PDE 仿真器、机器人连续轨迹策略或扩散/流视频生成器的抗漂移训练中。
- **几何与相位解耦且可叠加物理先验**：Proposition 4 指出时间重参数化只改变切向相位、不破坏法向管状收缩保证；实验也证明当物理定律（PDE 残差）或动力学光滑性（MD 速度连续性）已知时，可无缝叠加到插值器目标中，形成数据驱动几何先验与机理物理先验的统一接口。

## 局限与展望
- **继承分数几何估计的固有局限**：方法依赖预训练分数模型在提升时刻 $r_m$ 处雅可比矩阵的质量，受限于数据驱动黎曼几何的规范自由度与噪声水平选择；且仅凭分数先验无法保证精确恢复真实的底层物理动力学（例如无法还原分子的热涨落抖动或无物理先验下的精确中段演化）。
- **分辨率、规模与潜变量表达受限**：当前所有实验均在低分辨率（$64\times 64$ PDE、$128\times 128$ 灰度视频、9 原子乙醇分子）和中等训练时窗下完成；同时随机框架仅用单个序列级潜变量 $z$ 概括整条轨迹，难以表征长视频或复杂物理系统中跨多时间尺度的层次化随机事件。
- **工程流程多阶段且存在可改进空间**：KTH 等高维任务需依次训练自编码器、流匹配分数模型、摊销插值器和步长条件向量场共四个模块，前置成本较高。未来方向包括引入分层/多尺度潜变量、改进局部回归下的潜变量可辨识性，以及探索分数先验与物理方程在更高分辨率时空系统中的联合缩放。

## 相关工作与启发
- **vs Vid-ODE / Neural ODE (Chen et al., 2018; Park et al., 2021)**：两者都学习连续时间向量场支持任意时刻采样，但 Neural ODE/Vid-ODE 只在离散观测点计算损失并通过求解器反传，训练慢且中间态无流形约束易产生重影与非物理构型；本文通过冻结分数流形插值器提供稠密中间监督并实现无模拟训练，缺点是需额外预训练分数模型与插值器。
- **vs Flow Matching / Metric Flow Matching (Lipman et al., 2023; Kapuśniak et al., 2024)**：流匹配系列利用直线或摊销测地插值实现静态源分布到目标分布的无模拟传输；本文借用 Metric Flow Matching 的摊销测地构造，但将其作为监督信号去学习历史条件随机时间动力学，并补充了针对长时 rollout 的路径相对横向收缩目标。
- **vs Neural ODE 稳定性正则 (Finlay et al., 2020; Zakwan et al., 2025)**：既往方法多通过全局雅可比范数、动能惩罚或一般性收缩正则约束向量场平滑度，计算开销大且与轨迹几何无关；本文则直接沿参考路径法向监督指数回拉目标，既避免二阶导反传，又能精确适配数据流形的局部切法分解。

## 评分
- 新颖性: ⭐⭐⭐⭐⭐ 将分数流形黎曼几何、无模拟多尺度回归、CVAE 随机动力学与路径相对横向收缩自然融合，理论洞见深刻。
- 实验充分度: ⭐⭐⭐⭐ 覆盖 2D、两类 PDE、分子动力学与自然视频，诊断指标（特征值、频谱、化学键、SWD）设计扎实，但分辨率与规模仍偏中等。
- 写作质量: ⭐⭐⭐⭐⭐ 动机清晰，数学推导与附录实现细节极其完备，直观几何解释与理论证明相得益彰。
- 价值: ⭐⭐⭐⭐⭐ 为连续时间物理仿真与视频生成的“中间态合理性”和“长时抗漂移”提供了通用且可组合的新范式。

<!-- RELATED:START -->

<div class="related-papers" markdown="1">

## 相关论文

- [\[ICLR 2027\] Continuous-Time Trajectory Generation from Discrete Observations with Stochasticity](continuous-time_trajectory_generation_from_discrete_observations_with_stochastic.md)
- [\[ICLR 2027\] Test-Time Forecasting: Recurrent Depth Enables In-Context Dynamics Prediction](test-time_forecasting_recurrent_depth_enables_in-context_dynamics_prediction.md)
- [\[ICLR 2026\] CFO: Learning Continuous-Time PDE Dynamics via Flow-Matched Neural Operators](../../ICLR2026/physics/cfo_learning_continuous-time_pde_dynamics_via_flow-matched_neural_operators.md)
- [\[ICLR 2027\] Generative Forecasting from Coarse Observations: Does Cascading Help?](generative_forecasting_from_coarse_observations_does_cascading_help.md)
- [\[ICLR 2026\] LD-EnSF: Synergizing Latent Dynamics with Ensemble Score Filters for Fast Data Assimilation with Sparse Observations](../../ICLR2026/physics/ld-ensf_synergizing_latent_dynamics_with_ensemble_score_filters_for_fast_data_as.md)

</div>

<!-- RELATED:END -->
