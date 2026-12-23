---
title: >-
  [论文解读] Interacting Particle Guidance for Sampling Reward-tilted Generative Priors
description: >-
  [ICLR 2027][优化/理论][交互粒子引导] 本文提出免训练的交互粒子引导（IPG）方法，通过在再生核希尔伯特空间（RKHS）中闭式求解修正漂移以抵消 Feynman-Kac PDE 中的重加权项，用无权重粒子输运替代序贯蒙特卡洛（SMC）重采样，在几乎不增加推理开销的前提下消除粒子坍缩并在高维高斯混合模型、图像修复与蛋白质结构推断任务上显著超越现有方法。
tags:
  - "ICLR 2027"
  - "优化/理论"
  - "交互粒子引导"
  - "奖励倾斜先验"
  - "扩散与流模型"
  - "偏微分方程"
  - "再生核希尔伯特空间"
---

[![在线阅读](https://img.shields.io/badge/%E5%9C%A8%E7%BA%BF%E9%98%85%E8%AF%BB-papernotes.org-1f6feb?style=flat-square&logo=readthedocs&logoColor=white)](https://papernotes.org/ICLR2027/optimization/interacting_particle_guidance_for_sampling_reward-tilted_generative_priors/)  
📖 在 [papernotes.org](https://papernotes.org/ICLR2027/optimization/interacting_particle_guidance_for_sampling_reward-tilted_generative_priors/) 阅读本文：支持目录导航、公式/图表渲染与全站搜索。

# Interacting Particle Guidance for Sampling Reward-tilted Generative Priors

**会议**: ICLR 2027  
**arXiv**: [2609.37227](https://arxiv.org/abs/2609.37227)  
**OpenReview**: [https://openreview.net/forum?id=uVnBtqEgSk](https://openreview.net/forum?id=uVnBtqEgSk)  
**领域**: 优化/理论  
**关键词**: 交互粒子引导, 奖励倾斜先验, 扩散与流模型, Feynman-Kac PDE, 再生核希尔伯特空间  
**网页版**: [https://papernotes.org/ICLR2027/optimization/interacting_particle_guidance_for_sampling_reward-tilted_generative_priors/](https://papernotes.org/ICLR2027/optimization/interacting_particle_guidance_for_sampling_reward-tilted_generative_priors/)  

## 一句话总结
本文提出免训练的交互粒子引导（IPG）方法，通过在再生核希尔伯特空间（RKHS）中闭式求解修正漂移以抵消 Feynman-Kac PDE 中的重加权项，用无权重粒子输运替代序贯蒙特卡洛（SMC）重采样，在几乎不增加推理开销的前提下消除粒子坍缩并在高维高斯混合模型、图像修复与蛋白质结构推断任务上显著超越现有方法。

## 研究背景与动机
扩散模型与流匹配模型已成为高维数据建模的主流范式。在实际应用中，人们往往不满足于从无条件数据分布中采样，而是希望在测试阶段直接复用预训练生成先验，引导采样过程生成满足特定属性或观测条件的样本。这一推理时引导问题可以统一刻画为从指数奖励倾斜先验（reward-tilted generative prior）$p_1(x) \propto q_1(x)\exp(R(x))$ 中采样。现有免训练引导方法（如 DPS 等）通常在采样动力学中启发式地加入奖励梯度，虽易于实现但存在系统性偏差，无法保证采样分布收敛到目标倾斜先验。

为了消除引导偏差，近期工作（如 Feynman-Kac correctors, FKC）基于序贯蒙特卡洛（SMC）框架，沿中间插值密度路径为粒子维护自归一化重要性权重，并通过重采样修正分布偏差。然而，当先验是高维深度生成模型时，受显存限制，系统只能并行维护极少数粒子（例如 $N=16$）。在高维小粒子数条件下，重要性权重迅速退化，频繁重采样导致粒子坍缩为几乎相同的副本，使 SMC 在实践中退化为局部的 best-of-$N$ 搜索。另一方面，若尝试用神经网络学习额外输运场来抵消权重变化（如 NETS），又会破坏推理时引导免训练的优势；而基于预定义有限基函数的线性修正漂移（如 DriftLite）不仅无法彻底消除重加权项，还需用 Hutchinson 迹估计器近似散度，带来高昂计算开销且仍依赖重采样。

本文从连续时间下的 Feynman-Kac PDE 出发，用粒子间的输运相互作用替代容易退化的权重重采样。**核心 idea：在再生核希尔伯特空间（RKHS）中通过最小化 Feynman-Kac PDE 的 Stein 算子残差，闭式求解一个交互式修正漂移来抵消粒子重加权项，从而在极小计算开销下实现无权重的奖励倾斜先验采样。**

## 方法详解

### 整体框架
给定预训练扩散或流模型的速度场 $v_t(x)$ 与先验分数 $\nabla \log q_t(x)$，以及满足 $r(x,0)=0$、$r(x,1)=R(x)$ 的奖励调度 $r(x,t)$，IPG 在 $t \in [0,1]$ 上同步演化 $N$ 个等权粒子。每个时间步中，算法先汇总目标中间密度分数与奖励随轨迹的变化率，再基于粒子间的 Stein 核矩阵闭式求解交互修正漂移 $u_t$（可选带 Stein 控制变量的中心化投影版本 IPG-CV），最后将先验流、Langevin 扩散引导与修正漂移叠加更新粒子位置，全程无需重加权或重采样。

```mermaid
%%{init: {'flowchart': {'rankSpacing': 24, 'nodeSpacing': 28, 'padding': 6, 'wrappingWidth': 400}}}%%
flowchart TD
    A["初始化 N 个等权粒子<br/>从基分布采样"] --> B["计算倾斜分数与奖励变化率<br/>先验流场 + 奖励梯度"]
    B --> C["修正漂移抵消重加权项<br/>构造 Stein 算子 PDE 残差"]
    C -->|标准 IPG| D["RKHS 闭式求解交互漂移<br/>解 N×N Stein 核线性方程组"]
    C -->|IPG-CV 变体| E["Stein 控制变量变体<br/>中心化投影联合估计期望"]
    D --> F["无权重粒子 SDE 更新<br/>先验流 + Langevin + 修正漂移"]
    E --> F
    F -->|下一时间步| B
    F -->|t = 1| G["输出 N 个多样化目标样本"]
```

### 关键设计

**1. 修正漂移抵消重加权项：把权重变化转化为空间输运**

在标准的奖励倾斜插值路径 $p_t(x) \propto q_t(x)\exp(r(x,t))$ 上，中间密度演化遵循 Feynman-Kac PDE，其中源项 $g_t(x) = \partial_t r(x,t) + \langle v_t(x), \nabla r(x,t) \rangle$ 驱动粒子对数权重持续增长。即便像 FKC 那样加入保持 $p_t$ 不变的 Langevin 漂移与扩散项，也只改变粒子位置而不改变权重更新，因此无法根治高维下的权重退化。

为此，作者在 PDE 中显式引入一个待求的修正漂移场 $u_t(x)$，利用恒等式 $\nabla \cdot (u_t p_t) = p_t S_{p_t} u_t$（其中 $S_{p_t} u_t = \nabla \cdot u_t + \langle u_t, \nabla \log p_t \rangle$ 为 Stein 算子），把原 PDE 改写为带有联合漂移 $v_t + u_t$ 的输运项以及被 $S_{p_t} u_t$ 抵消后的新重加权项。只要 $u_t$ 满足以下残差方程，所有粒子的对数权重更新便恒为零：

$$S_{p_t} u_t(x) + g_t(x) - \mathbb{E}_{p_t}[g_t] = 0$$

这样一来，原本只能通过淘汰低权重粒子并复制高权重粒子来维持的分布演化，被直接转化为推动粒子在状态空间中协同移动的确定性漂移。与扩散项重加权不同，作者还在附录中证明二阶扩散重加权本质上只是特定形式的一阶漂移重加权，因此直接构造漂移场 $u_t$ 已具备完备的表达能力。

**2. RKHS 闭式求解交互漂移：免训练、免迹估计的精确近似**

在高维连续空间中精确求解上述 PDE 不可行，因此 IPG 借鉴 Stein transport 思路，在每个时间步将 $u_t$ 限制在由核函数 $k$ 生成的向量值再生核希尔伯特空间 $\mathcal{H}_k^d$ 内，最小化带 Tikhonov 正则项的经验平方残差。利用当前 $N$ 个粒子构造经验分布后，该变分问题具有唯一闭式解：

$$u_t(x) = \frac{1}{N} \sum_{j=1}^{N} \phi_j \left[ k(x, X_t^j) \nabla \log p_t(X_t^j) + \nabla_{X_t^j} k(x, X_t^j) \right], \quad \left(\frac{1}{N}\xi + \lambda I_N\right)\phi = -\mathrm{g}_t$$

其中 $\xi \in \mathbb{R}^{N \times N}$ 是 Stein 核 Gram 矩阵，其元素由粒子间的核值、核梯度与倾斜分数内积直接拼装而成，$\mathrm{g}_t$ 是去中心化后的源项向量。这一形式带来两个直接好处：其一，整个计算完全不涉及对神经网络速度场 $v_t$ 或分数求散度，彻底摆脱了 DriftLite 所需的昂贵且高方差的 Hutchinson 迹估计；其二，由于生成模型采样时 $N$ 通常不大（如 16 到 256），求解 $N \times N$ 线性方程组的代价与一次深度网络前向传播相比几乎可以忽略。进一步推导可知，残余的对数权重更新简化为 $\mathrm{d}\omega_t^i = -\lambda \phi_i \mathrm{d}t$，只要取较小的正则系数 $\lambda$，权重波动即可忽略不计，从而直接运行无权重粒子系统。

**3. Stein 控制变量变体：联合优化归一化常数变化率**

在标准 IPG 中，目标残差里的期望项 $\mathbb{E}_{p_t}[g_t]$（即对数配分函数的时间导数 $\partial_t \log Z_t$）直接用当前粒子的样本均值近似，在粒子数较少时估计方差较大。受 Stein control variate 启发，IPG-CV 将该标量期望 $\mu_t$ 视为自由变量，与漂移场 $u_t$ 在正则化残差目标中联合最小化。

消去最优标量 $\mu_t = \frac{1}{N}\sum_{i=1}^N (S_{p_t} u_t(X_t^i) + g_t(X_t^i))$ 后，闭式解只需在标准 IPG 的线性系统与系数向量中插入中心化投影矩阵 $\Pi = I_N - \frac{1}{N}\mathbf{1}\mathbf{1}^\top$：

$$u_t(x) = \frac{1}{N}\sum_{j=1}^{N}(\Pi\phi)_j \left[ k(x, X_t^j)\nabla\log p_t(X_t^j) + \nabla_{X_t^j} k(x, X_t^j) \right], \quad \left(\frac{1}{N}\Pi\xi\Pi + \lambda I_N\right)\phi = -\mathrm{g}_t$$

该变体在固定时刻与 NETS 的神经网络训练目标在无正则极限下等价，但完全保持闭式求解与零训练成本，在极小粒子数（如蛋白质推断 $N=16$）下进一步改善了样本质量与稳定性。

### 损失函数 / 训练策略
IPG 与 IPG-CV 均为完全免训练的推理时采样算法，在每个离散时间步通过求解 $N \times N$ 线性方程组最小化局部经验残差目标 $\hat{\mathcal{L}}(u_t) = \|P S_{p_t,N} u_t + \mathrm{g}_t\|_{w_t}^2 + \lambda \|u_t\|_{\mathcal{H}_k^d}^2$（其中 IPG 取 $P=I_N$，IPG-CV 取 $P=\Pi$）。所有实验均采用径向基函数（RBF）核，带宽在每一步按粒子成对距离的中位数启发式自适应设定为 $\sigma_k^2 = \text{median}^2 / \log N$。对于 256 维高斯混合模型实验，时间步数 $K=500$、粒子数 $N=256$、恒定 Langevin 噪声 $\sigma_t=3$、正则系数 $\lambda=10^{-3}$；对于高维图像修复（AFHQ Cat，$K=200$）和蛋白质骨架推断（Proteina，$K=500$），粒子数受显存限制取 $N=16$，采用在 $t \to 1$ 时衰减的噪声调度 $\sigma_t = 1 - t$，正则系数分别取 $\lambda=10^{-1}$ 与 $\lambda=10^{-2}$（作者验证即便开启加权，对应最终 $\text{ESS}/N$ 也高达 $0.999$）。

## 实验关键数据

### 主实验
在具有解析真实后验的 256 维 10 分量高斯混合模型（线性高斯观测 $y \in \mathbb{R}^{128}$，$N=256$，5 组随机先验与观测均值 $\pm$ 标准差）上，IPG 与 IPG-CV 在不进行任何重采样的情况下全面大幅领先 FKC 与 DriftLite：

| 方法 | 重采样策略 | ESS/N ↑ | 均值误差 ↓ | MMD ↓ | SWD ↓ |
|------|------------|---------|------------|-------|-------|
| FKC | None | 0.006 ± 0.002 | 7.593 ± 1.337 | 0.876 ± 0.165 | 0.682 ± 0.112 |
| FKC | Adaptive | 0.771 ± 0.203 | 4.485 ± 0.872 | 0.184 ± 0.042 | 0.311 ± 0.055 |
| FKC | Every step | 1.000 ± 0.000 | 3.685 ± 0.741 | 0.148 ± 0.021 | 0.260 ± 0.043 |
| DriftLite | None | 0.011 ± 0.004 | 5.691 ± 1.194 | 0.619 ± 0.139 | 0.509 ± 0.092 |
| DriftLite | Adaptive | 0.864 ± 0.169 | 2.178 ± 0.357 | 0.097 ± 0.007 | 0.168 ± 0.021 |
| DriftLite | Every step | 1.000 ± 0.000 | 2.483 ± 0.243 | 0.085 ± 0.004 | 0.182 ± 0.012 |
| IPG | None | – | **0.841 ± 0.051** | **0.012 ± 0.002** | **0.093 ± 0.002** |
| IPG-CV | None | – | 0.842 ± 0.031 | 0.013 ± 0.002 | **0.093 ± 0.002** |

在基于 1-Rectified Flow 的 $256\times 256$ AFHQ Cat 图像修复任务（$N=16$，50 张测试图，右半遮挡 Half 与中心方块遮挡 Box）上，FKC 与 DriftLite 出现严重粒子坍缩，而 IPG 与 IPG-CV 在维持极高多样性的同时显著提升了 best-of-$N$ 指标，且单图耗时与 FKC 几乎持平（122.9s vs 122.1s），远快于 DriftLite（444.3s）：

| 遮挡 | 方法 | PSNR Avg/Best ↑ | SSIM Avg/Best ↑ | LPIPS Avg/Best ↓ | Cov. trace ↑ | LPIPS div. ↑ | 单图耗时 |
|------|------|-----------------|-----------------|------------------|--------------|--------------|----------|
| Half | FKC | 15.99 / 15.99 | 0.4534 / 0.4537 | 0.3352 / 0.3341 | 24.61 | 0.0041 | 122.1s |
| Half | DriftLite | 15.51 / 15.52 | 0.4392 / 0.4401 | 0.3466 / 0.3443 | 70.56 | 0.0125 | 444.3s |
| Half | IPG | 15.74 / **17.98** | 0.4427 / **0.4894** | 0.3455 / **0.3058** | **7990.21** | 0.2307 | 122.9s |
| Half | IPG-CV | 15.68 / 17.79 | 0.4418 / 0.4889 | 0.3462 / 0.3060 | 7742.43 | **0.2311** | 122.9s |
| Box | FKC | 24.53 / 24.53 | 0.6737 / 0.6739 | 0.1866 / 0.1859 | 14.02 | 0.0020 | 122.1s |
| Box | DriftLite | 24.45 / 24.45 | 0.6742 / 0.6750 | 0.1884 / 0.1863 | 46.97 | 0.0065 | 444.3s |
| Box | IPG | 24.29 / 25.22 | 0.6624 / 0.6708 | 0.1981 / 0.1830 | 1005.08 | 0.0957 | 122.9s |
| Box | IPG-CV | 24.26 / **25.28** | 0.6622 / 0.6711 | 0.1994 / **0.1819** | **1028.86** | **0.0964** | 122.9s |

在基于 60M 参数流模型 Proteina 的蛋白质主链结构推断任务（15 个 PDB 蛋白，观测 3% 含噪残基对距离，$N=16$）上，由于距离观测具有旋转不变性，真实后验朝向均匀分布（理论期望旋转多样性为 $126.5^\circ$）。IPG-CV 不仅准确恢复了接近理论值的旋转多样性，还将 best-of-$N$ 的 $\text{RMSD}_{\text{gt}}$ 从 6.84–8.06 Å 降至 1.23 Å，并在全部 15 个测试蛋白上生成了可设计结构：

| 方法 | $\text{RMSD}_{\text{obs}}$ Avg/Best (Å) ↓ | $\text{RMSD}_{\text{gt}}$ Avg/Best (Å) ↓ | Rot. div. (°) ↑ | RMSD div. (Å) ↑ | Any designable ↑ | 单蛋白耗时 |
|------|-------------------------------------------|------------------------------------------|-----------------|-----------------|------------------|------------|
| FKC | 1.225 / 1.200 | 8.119 / 8.060 | 0.6 | 0.677 | 7/15 | 125.7s |
| DriftLite | 1.188 / 1.163 | 6.907 / 6.840 | 0.7 | 0.756 | 8/15 | 460.6s |
| IPG | 1.308 / 1.053 | 7.881 / 1.298 | 122.1 | **7.981** | 13/15 | 126.0s |
| IPG-CV | 1.290 / **1.048** | 7.543 / **1.232** | **126.9** | 7.800 | **15/15** | 126.0s |

### 消融实验
作者在 256 维 GMM 上进一步验证了两类关键设计选择（附录 D.1 与 D.2）：（1）将粒子更新中的过阻尼 Langevin 项替换为带噪 SVGD 交互校正项；（2）将 RKHS 闭式漂移替换为每步迭代优化 50 次的神经网络修正漂移（2 层 512 宽 MLP 或 2 层无位置编码 Transformer，借助 Hutchinson 迹估计器且不做重采样）。

| 配置（256D GMM） | 重采样 | ESS/N ↑ | 均值误差 ↓ | MMD ↓ | SWD ↓ | 说明 |
|------------------|--------|---------|------------|-------|-------|------|
| FKC + Noisy SVGD | Every step | 1.000 ± 0.000 | 0.867 ± 0.070 | 0.184 ± 0.018 | 0.173 ± 0.011 | 仅靠 SVGD 排斥力仍大幅落后于 IPG |
| DriftLite + Noisy SVGD | Every step | 1.000 ± 0.000 | 1.226 ± 0.117 | 0.124 ± 0.009 | 0.146 ± 0.007 | 均值误差下降但分布级 MMD 仍差一个量级 |
| IPG + Noisy SVGD | None | – | 0.850 ± 0.054 | 0.013 ± 0.003 | 0.093 ± 0.002 | 与 Langevin 配合 IPG 表现基本一致 |
| IPG-CV + Noisy SVGD | None | – | 0.850 ± 0.047 | **0.011 ± 0.002** | 0.092 ± 0.002 | MMD 略优，证明核心收益来自修正漂移 |
| Neural Drift (MLP-CV) | None | 0.983 ± 0.004 | 0.697 ± 0.035 | 0.019 ± 0.004 | 0.089 ± 0.001 | 均值误差略低但 MMD 更差且每步需内循环训练 |
| Neural Drift (Transformer-CV) | None | 0.985 ± 0.001 | 0.687 ± 0.020 | 0.021 ± 0.003 | **0.089 ± 0.002** | 计算开销显著增加而整体分布精度未优于 RKHS |

### 关键发现
- **从根本上消除粒子坍缩**：在图像修复（Half 遮挡 LPIPS 多样性 0.231 vs 0.004/0.013）和蛋白质推断（旋转多样性 $126.9^\circ$ vs $0.6^\circ/0.7^\circ$）中，FKC 与 DriftLite 即使每步重采样仍几乎坍缩成单一粒子，而 IPG 系列通过无权重输运忠实保留了后验多模态与对称性。
- **极低推理开销**：IPG/IPG-CV 复用主循环已算好的倾斜分数与简单核梯度，在 $N=16$ 时单样本耗时仅比 FKC 多出不足 0.7%（122.9s vs 122.1s，126.0s vs 125.7s）；反观 DriftLite 因反复做中心差分 Hutchinson 迹估计，耗时暴涨至 3.6 倍以上。
- **SVGD 排斥力不能替代 Feynman-Kac 修正漂移**：把 Langevin 换成带噪 SVGD 后，FKC 和 DriftLite 的均值误差虽有所改善，但 MMD（0.184 / 0.124）依然比 IPG（0.011–0.013）差一个数量级，说明准确抵消 PDE 源项才是核心。
- **IPG-CV 在小粒子高难度后验上更具优势**：在 GMM 和图像修复上 IPG 与 IPG-CV 接近，但在仅 16 个粒子的蛋白质骨架推断上，引入 Stein 控制变量的 IPG-CV 实现了 15/15 全部生成可设计结构（IPG 为 13/15），且旋转多样性更贴近 $126.5^\circ$ 理论值。

## 亮点与洞察
- **用 RKHS 闭式输运取代 SMC 重采样**：将 Stein transport 的核方法精准嵌入生成模型的 Feynman-Kac PDE 框架，既保留了理论一致性方向，又把原本需要神经网络拟合的 PDE 求解变成一个小规模线性方程组，实现了真正的免训练、低开销无权重采样。
- **绕开深度模型散度估计瓶颈**：相比 DriftLite 需要对大型生成网络 $v_t$ 与分数 $\nabla \log q_t$ 做高方差的 Hutchinson 迹估计，IPG 将 Stein 算子作用转移到解析可微的核函数 $k(\cdot,\cdot)$ 上，仅依赖前向传播已获得的梯度即可构造 Gram 矩阵，这一技巧可直接迁移到其他基于扩散/流模型的逆问题与可控生成管线。
- **可调节的连续平滑权衡机制**：正则化超参数 $\lambda$ 在纯无权重输运（小 $\lambda$）与带方差缩减的加权 SMC（大 $\lambda$）之间建立了连续桥梁，残余权重更新精确等于 $-\lambda \phi_i \mathrm{d}t$，为未来在强多模态任务中混合使用输运与重采样提供了清晰接口。

## 局限与展望
- **跨越强能量壁垒的能力受限**：作者明确指出，当目标后验高度多模态且中间奖励梯度 $\|\nabla r(x,t)\|$ 远弱于先验分数 $\|\nabla \log q_t(x)\|$ 时，纯局部输运可能难以把粒子推过高势垒；后续可通过设计更优插值路径 $p_t$，或增大 $\lambda$ 在保留方差缩减漂移的同时适度恢复加权与重采样来缓解。
- **数据无关的固定 RBF 核局限**：本文统一使用像素或坐标空间中的中位数带宽 RBF 核，在高维语义空间中表征几何距离的能力有限；探索可学习核函数（如深度特征核）或在预训练潜空间（latent space）中计算核矩阵是自然的改进方向。
- **高粒子数扩展性与先验偏差依赖**：线性求解复杂度为 $O(N^3)$，虽然在 $N \le 256$ 时开销极小，但若扩展至数千粒子需引入低秩近似或共轭梯度求解；此外，方法受限于预训练先验本身的质量（如 Proteina 无噪声缩减时可设计率低于 20%，导致平均 $\text{RMSD}_{\text{gt}}$ 依然偏高）。

## 相关工作与启发
- **vs FKC (Skreta et al., 2025)**：两者基于完全相同的奖励倾斜 Feynman-Kac PDE，但 FKC 仅用 Langevin 动力学配合 SMC 重加权与重采样，在小粒子数高维场景下迅速坍缩；IPG 通过增加 RKHS 修正漂移抵消重加权项，以几乎相同的计算时间彻底避免了坍缩并显著提升后验覆盖。
- **vs DriftLite (Ren et al., 2026)**：DriftLite 将修正漂移限制在 $v_t$、$\nabla \log q_t$、$\nabla r$ 三个预定义基函数的线性组合中，虽只需解 $3\times 3$ 方程组，但表达能力不足导致仍需重采样，且计算散度必须做 Hutchinson 迹估计而慢了 3.6 倍；IPG 在 RKHS 中闭式求解，免迹估计且无需重采样。
- **vs NETS (Albergo & Vanden-Eijnden, 2025) 与 Stein Transport (Nüsken, 2024)**：NETS 用神经网络在模拟轨迹上训练漂移与对数配分函数，破坏了推理时引导的免训练特性；Stein Transport 仅针对解析已知先验做纯漂移输运（$v_t=0, \sigma_t=0$）。IPG 将二者桥接，让闭式 RKHS 漂移专门补偿预训练生成流模型残余的奖励重加权项。

## 评分
- 新颖性: ⭐⭐⭐⭐⭐ 将 Stein transport 与生成模型 Feynman-Kac PDE 结合，推导出免训练、免迹估计的 RKHS 闭式交互修正漂移，直击 SMC 粒子坍缩痛点。
- 实验充分度: ⭐⭐⭐⭐☆ 覆盖解析后验高维 GMM、256×256 图像修复、蛋白质主链推断及 SVGD/神经漂移消融，指标兼顾精度、多样性与耗时，若能补充文本到图像等非高斯似然奖励实验会更全面。
- 写作质量: ⭐⭐⭐⭐⭐ 数学推导清晰严密、结构紧凑，与 FKC、DriftLite、NETS 及 Stein transport 的理论联系交代得非常透彻。
- 价值: ⭐⭐⭐⭐⭐ 即插即用且几乎零额外耗时，为扩散与流模型的测试时缩放与贝叶斯逆问题采样提供了极具潜力的无权重替代方案。

<!-- RELATED:START -->

<div class="related-papers" markdown="1">

## 相关论文

- [\[ICLR 2027\] HapBO: Harnessed α–π Bayesian Optimization via Expert Natural Language Priors](hapbo_harnessed_απ_bayesian_optimization_via_expert_natural_language_priors.md)
- [\[ICLR 2027\] Multi-Objective Generative Optimization via Expected Hypervolume Fine-Tuning](multi-objective_generative_optimization_via_expected_hypervolume_fine-tuning.md)
- [\[ICML 2025\] Tilted Sharpness-Aware Minimization](../../ICML2025/optimization/tilted_sharpness-aware_minimization.md)
- [\[ICLR 2026\] Generative Bayesian Optimization: Generative Models as Acquisition Functions](../../ICLR2026/optimization/generative_bayesian_optimization_generative_models_as_acquisition_functions.md)
- [\[ICML 2026\] RACO: Reward-free Alignment for Conflicting Objectives](../../ICML2026/optimization/reward-free_alignment_for_conflicting_objectives.md)

</div>

<!-- RELATED:END -->
