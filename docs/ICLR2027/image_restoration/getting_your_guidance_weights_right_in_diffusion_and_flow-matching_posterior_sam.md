---
title: >-
  [论文解读] Getting Your Guidance Weights Right in diffusion and flow-matching posterior sampling
description: >-
  [ICLR 2027][图像恢复][扩散模型] 本文提出了一种离线贪心引导权重校准策略 SIMCA，将免训练扩散模型与流匹配逆问题求解中每步的先验与观测引导权重优化归约为 $2\times 2$ 线性最小二乘问题，仅需单个小批量轨迹即可显著超越现有 SOTA 方法，并支持扩散采样步数从 1000 步降至 50 步而不明显掉点。
tags:
  - "ICLR 2027"
  - "图像恢复"
  - "扩散模型"
  - "流匹配"
  - "后验采样"
  - "逆问题"
  - "引导权重校准"
---

[![在线阅读](https://img.shields.io/badge/%E5%9C%A8%E7%BA%BF%E9%98%85%E8%AF%BB-papernotes.org-1f6feb?style=flat-square&logo=readthedocs&logoColor=white)](https://papernotes.org/ICLR2027/image_restoration/getting_your_guidance_weights_right_in_diffusion_and_flow-matching_posterior_sam/)  
📖 在 [papernotes.org](https://papernotes.org/ICLR2027/image_restoration/getting_your_guidance_weights_right_in_diffusion_and_flow-matching_posterior_sam/) 阅读本文：支持目录导航、公式/图表渲染与全站搜索。

# Getting Your Guidance Weights Right in diffusion and flow-matching posterior sampling

**会议**: ICLR 2027  
**arXiv**: [2610.03503](https://arxiv.org/abs/2610.03503)  
**OpenReview**: [https://openreview.net/forum?id=eD7cww8QVc](https://openreview.net/forum?id=eD7cww8QVc)  
**领域**: 图像恢复  
**关键词**: 扩散模型, 流匹配, 后验采样, 逆问题, 引导权重校准  
**网页版**: [https://papernotes.org/ICLR2027/image_restoration/getting_your_guidance_weights_right_in_diffusion_and_flow-matching_posterior_sam/](https://papernotes.org/ICLR2027/image_restoration/getting_your_guidance_weights_right_in_diffusion_and_flow-matching_posterior_sam/)  

## 一句话总结
本文提出了一种离线贪心引导权重校准策略 SIMCA，将免训练扩散模型与流匹配逆问题求解中每步的先验与观测引导权重优化归约为 $2\times 2$ 线性最小二乘问题，仅需单个小批量轨迹即可显著超越现有 SOTA 方法，并支持扩散采样步数从 1000 步降至 50 步而不明显掉点。

## 研究背景与动机
扩散模型（diffusion models）和流匹配（flow matching）模型已成为主流的迭代式生成先验，但在图像超分、修复、去模糊、去噪等逆问题（inverse problems）中，观测算子与噪声水平常随采集设置变化，针对每种配置重新训练或微调生成模型代价过高。因此，实践中普遍采用免训练（training-free）或即插即用（Plug-and-Play）的后验采样方法，如 DPS、$\Pi$GDM、TMPD、FlowDPS 和 PnP-Flow：在每一步逆向采样中，将无条件预训练分数/速度网络的输出与测量一致性引导项（如基于 Tweedie 估计的似然梯度）加权融合，从而将轨迹拉向与观测一致的后验样本。

然而，现有方法几乎都回避了一个最影响落地效果的瓶颈——随时间步变化的引导权重如何设定。DPS 和流匹配类求解器多依赖启发式残差归一化或人工设定曲线；$\Pi$GDM、TMPD 和 OT-ODE 虽然借助高斯后验假设推导出解析权重，但并未根据真实数据分布校准，且所有方法都将无条件网络先验项的权重硬固定为 1。一旦传感器数量、位置或噪声强度发生变化，就必须重新进行耗时的网格搜索调参；而如果采用基于梯度下降的迭代优化器，又需要反复穿透 ODE/SDE 轨迹求导，开销远超实际部署可接受的“数秒级”预算。

本文从条件去噪分数匹配（DSM）与条件流匹配（CFM）的统一目标函数出发，发现只要将条件预测场表示为无条件网络输出与测量引导项的二元线性组合，每一步的权重寻优本身就是一个闭式可解的二维线性最小二乘问题。进一步考虑不完美网络与近似似然项导致的轨迹偏移（exposure bias），**核心 idea：提出基于仿真的贪心离线校准算法 SIMCA，沿真实采样器逐步推进一个小批量轨迹，在每个时间步用当前近似后验样本求解一个 $2\times 2$ 线性方程组，同时校准无条件先验权重 $w_{u,t}$ 与观测引导权重 $w_{f,t}$。**

## 方法详解

### 整体框架
SIMCA 面向线性高斯逆问题 $\mathbf{y} = \mathcal{A}\mathbf{x}_0 + \mathbf{n}$，给定任意预训练的无条件扩散分数网络或流匹配速度网络 $\mathbf{u}_{\bm{\theta}}$、任意加性测量一致性引导项 $\mathbf{f}(\mathbf{x}_t, \mathbf{y}, t)$（实验中主要使用标准 DPS 的 Tweedie 梯度项）、指定采样器 $\Phi$ 及离散步数 $K$，离线输出整条时间网格上的最优标量权重序列 $\{(w_{u,t_k}^*, w_{f,t_k}^*)\}_{k=1}^K$。整个校准过程只需一次前向遍历一个极小校准集（甚至 1 张图像即可），完成后权重冻结，推理阶段引入零额外开销。

```mermaid
%%{init: {'flowchart': {'rankSpacing': 24, 'nodeSpacing': 28, 'padding': 6, 'wrappingWidth': 400}}}%%
flowchart TD
    A["输入：预训练网络 + 引导项<br/>+ 校准小批量 + 采样器与步数 K"] --> B["初始化纯高斯噪声轨迹 x_tK"]
    B --> C["统一加性条件场建模<br/>两参数线性组合 u_theta 与 f"]
    C --> D["闭式二维最小二乘求解<br/>累计 2x2 矩阵 H 与向量 b"]
    D --> E["基于仿真的贪心轨迹推进<br/>用当前最优权重调用采样器步进"]
    E -->|继续下一时间步 k-1| C
    E -->|k = 1 完成| F["输出离线校准权重序列<br/>冻结用于零开销后验采样"]
```

### 关键设计

**1. 统一加性条件场建模：把扩散与流匹配的权重调节归入同一线性回归框架**

为了同时覆盖扩散模型和（高斯）流匹配，论文将两者的插值边际统一写作 $\mathbf{x}_t = \alpha_t \mathbf{x}_0 + \sigma_t \bm{\epsilon}$，并将监督目标统一记为 $\bm{\psi}_t(\mathbf{x}_0, \bm{\epsilon})$（扩散对应 $-\bm{\epsilon}/\sigma_t$，流匹配对应 $\dot{\alpha}_t \mathbf{x}_0 + \dot{\sigma}_t \bm{\epsilon}$）。在此基础上，条件向量场被近似为无条件网络输出与测量引导项的双权重线性组合：

$$\mathbf{c}_{\bm{\theta}}(\mathbf{x}_t, \mathbf{y}, t) \approx w_{u,t}\,\mathbf{u}_{\bm{\theta}}(\mathbf{x}_t, t) + w_{f,t}\,\mathbf{f}(\mathbf{x}_t, \mathbf{y}, t)$$

与以往所有方法默认令 $w_{u,t} \equiv 1$ 不同，同时放开先验权重 $w_{u,t}$ 至关重要：当预训练网络存在误差或采样步数大幅压缩时，自由缩放无条件场能够直接补偿暴露偏差（exposure bias），相当于为无条件项自动学出最优缩放日程。

**2. 闭式二维最小二乘求解：无需迭代优化，单步精确解出最优权重**

直接把上述双权重近似代入条件 DSM 或条件 CFM 的 $L_2$ 回归目标，可以得到关于 $\mathbf{w}_t = [w_{u,t}, w_{f,t}]^\top$ 的二次凸目标：

$$\mathcal{L}_{t}(\mathbf{w}_{t}) = \mathbb{E}\left[\left\|w_{u,t}\,\mathbf{u}_{\bm{\theta}}(\mathbf{x}_t, t) + w_{f,t}\,\mathbf{f}(\mathbf{x}_t, \mathbf{y}, t) - \bm{\psi}_t\!\left(\mathbf{x}_0, \frac{\mathbf{x}_t - \alpha_t \mathbf{x}_0}{\sigma_t}\right)\right\|^2\right]$$

由于每个时间步只有 2 个标量未知数，而每张高维图像提供完整的像素维内积统计，优化无需任何梯度下降或超参搜索：只需在校准小批量上累加 $2\times 2$ 格拉姆矩阵 $\mathtt{H}$（由 $\mathbf{u}_i^\top \mathbf{u}_i$、$\mathbf{u}_i^\top \mathbf{f}_i$、$\mathbf{f}_i^\top \mathbf{f}_i$ 组成）和二维右端向量 $\mathbf{b}$（由 $\mathbf{u}_i^\top \bm{\psi}_i$、$\mathbf{f}_i^\top \bm{\psi}_i$ 组成），直接解 $\mathtt{H}\mathbf{w}_t = \mathbf{b}$ 即可得到全局最优闭式解。如果采样态 $\mathbf{x}_t$ 直接取自前向加噪分布 $p(\mathbf{x}_t \mid \mathbf{x}_0)$，就得到完全不跑轨迹的免仿真版本（simulation-free calibration）。

**3. 基于仿真的贪心轨迹推进：对齐推理时的真实近似后验分布**

免仿真校准虽有理论依据，但隐含了一个在低参数 regime 下不成立的前提：只有当条件场表达能力足够强（如完整神经网络）时，在前向边际上最小化回归误差才等价于逼近真实后验轨迹。由于此处只调节 2 个标量，且 Tweedie 似然项与无条件网络本身都有近似误差，推理时第 $k$ 步实际访问的状态来自受前面所有步骤影响的近似后验 $\widetilde{p}(\mathbf{x}_{t_k} \mid \mathbf{y})$，而非前向真值分布 $p(\mathbf{x}_{t_k} \mid \mathbf{x}_0)$。

SIMCA 因此把目标函数中的状态分布替换为真实采样器生成的近似后验 $\widetilde{p}(\mathbf{x}_{t_k} \mid \mathbf{y})$，并采用从噪声到数据的顺序贪心策略：固定先前已校准的权重 $\{\mathbf{w}_{t_i}^*\}_{i=k+1}^K$，用当前小批量轨迹上的状态 $\mathbf{x}_{t_k}^{(i)}$ 反推出等效噪声 $\bm{\epsilon}_i = (\mathbf{x}_{t_k}^{(i)} - \alpha_{t_k}\mathbf{x}_{0,i}) / \sigma_{t_k}$ 并构造目标 $\bm{\psi}_i$，解出当前步最优 $\mathbf{w}_{t_k}^*$ 后，立刻把加权场送入实际采样器 $\Phi$ 推进到下一步 $\mathbf{x}_{t_{k-1}}^{(i)}$。这样不仅消除了分布偏移，还让校准权重天然适配具体的采样器 $\Phi$（如 DDPM、Euler-Maruyama、DDIM、Flower renoising 等）与离散步数 $K$，从而在低步数离散化下依然保持高精度。

## 实验关键数据

### 主实验
在扩散模型评测协议（遵循 DAPS，FFHQ 与 ImageNet $256\times 256$ 各 100 张测试图，噪声 $\sigma_m=0.05$）下，SIMCA 仅使用最基础的 DPS Tweedie 引导项即可全面超越原版 DPS，并在多数任务上击败更复杂的 SOTA 方法 DAPS；此外，将步数从 1000 步降至 500 步几乎全指标提升，降至 50 步（$20\times$ 加速）仍能在 FFHQ 四项任务上拿到最高 PSNR/SSIM：

| 数据集 / 任务 | 指标 | DPS | DAPS (强基线) | SIMCA-1k | SIMCA-500 | SIMCA-50 |
|--------------|------|-----|---------------|----------|-----------|----------|
| FFHQ SR$\times 4$ | PSNR↑ / LPIPS↓ / FID↓ | 25.86 / 0.269 / 81.07 | 29.07 / 0.177 / 51.44 | 29.12 / 0.145 / 46.39 | 29.26 / **0.143** / **43.14** | **30.00** / 0.144 / 49.02 |
| FFHQ Box Inpainting | PSNR↑ / SSIM↑ / LPIPS↓ | 22.51 / 0.792 / 0.209 | **24.07** / 0.814 / 0.133 | 22.90 / 0.846 / 0.106 | 23.28 / 0.850 / **0.105** | 23.42 / **0.855** / 0.110 |
| FFHQ Random Inpainting | PSNR↑ / LPIPS↓ / FID↓ | 25.46 / 0.203 / 69.20 | 31.12 / 0.098 / 32.17 | 32.91 / 0.069 / 19.16 | 33.07 / **0.068** / **18.31** | **33.76** / 0.072 / 24.88 |
| FFHQ Motion Deblur | PSNR↑ / SSIM↑ / LPIPS↓ | 24.52 / 0.801 / 0.246 | 29.66 / 0.847 / 0.157 | 30.55 / 0.850 / 0.122 | **30.64** / 0.855 / **0.121** | 30.29 / **0.863** / 0.131 |
| ImageNet Random Inpainting | PSNR↑ / LPIPS↓ / FID↓ | 23.52 / 0.297 / 87.53 | 28.44 / 0.135 / 54.25 | 29.22 / **0.109** / **32.08** | 29.30 / 0.110 / 33.69 | **29.46** / 0.132 / 46.08 |
| ImageNet Gaussian Deblur | PSNR↑ / LPIPS↓ / FID↓ | 20.31 / 0.397 / 116.42 | **26.15** / **0.253** / **75.68** | 25.28 / 0.281 / 121.85 | 25.19 / 0.272 / 120.68 | 25.02 / 0.294 / 141.21 |

在流匹配评测协议（遵循 Flower，CelebA $128\times 128$ 与 AFHQ-Cat $256\times 256$ 各 100 张测试图）下，SIMCA 原封不动迁移到速度场网络，在 CelebA 上 15 项指标中拿下 14 项第一：

| 数据集 / 任务 | 指标 | OT-ODE | PnP-Flow | Flower-OT | SIMCA (ren.) | SIMCA (eul.) |
|--------------|------|--------|----------|-----------|--------------|--------------|
| CelebA Denoising | PSNR↑ / LPIPS↓ | 30.54 / 0.032 | 31.80 / 0.044 | 32.28 / 0.034 | **32.64** / **0.020** | 31.83 / 0.026 |
| CelebA Deblurring | PSNR↑ / LPIPS↓ | 33.01 / 0.029 | 34.48 / 0.040 | 34.98 / 0.026 | **35.17** / **0.023** | 33.30 / 0.031 |
| CelebA SR | PSNR↑ / LPIPS↓ | 31.46 / 0.025 | 31.09 / 0.045 | 32.36 / 0.034 | **33.02** / **0.021** | 31.45 / 0.025 |
| CelebA Random Inp. | PSNR↑ / LPIPS↓ | 28.68 / 0.051 | 33.05 / 0.018 | 33.08 / 0.018 | **34.80** / **0.012** | 31.10 / 0.022 |
| CelebA Box Inp. | PSNR↑ / LPIPS↓ | 29.40 / 0.038 | 30.47 / 0.037 | 31.19 / 0.022 | **32.40** / **0.018** | 29.45 / 0.026 |
| AFHQ-Cat Random Inp. | PSNR↑ / LPIPS↓ | 29.40 / 0.090 | 33.00 / 0.037 | 32.97 / 0.040 | **33.53** / **0.031** | 31.57 / 0.039 |
| AFHQ-Cat Box Inp. | PSNR↑ / LPIPS↓ | 24.62 / 0.085 | 26.00 / 0.103 | 26.19 / 0.063 | **27.46** / **0.049** | 24.85 / 0.055 |

### 消融实验
在 FFHQ Random Inpainting 上对比免仿真与基于仿真的校准效果，并测试三种不同复杂度的测量一致性引导项（DPS、$\Pi$GDM、TMPD）：

| 配置 | PSNR↑ | SSIM↑ | LPIPS↓ | FID↓ | 说明 |
|------|-------|-------|--------|------|------|
| DPS（未校准） | 25.46 | 0.823 | 0.203 | 69.20 | 各向同性高斯似然基线 |
| DPS + sim.-free | 31.69 | 0.897 | 0.103 | 33.71 | 免仿真校准即带来 +6.23 dB 跃升 |
| DPS + SIMCA | 32.91 | 0.916 | 0.069 | 19.16 | 仿真校准使 FID 再降 43% |
| $\Pi$GDM（未校准） | 25.10 | 0.719 | 0.248 | 67.93 | 伪逆协方差修正基线 |
| $\Pi$GDM + sim.-free | 32.12 | 0.903 | 0.096 | 30.68 | 免仿真校准 |
| $\Pi$GDM + SIMCA | **32.97** | **0.916** | **0.069** | **18.35** | 校准后与 DPS 几乎无差异 |
| TMPD（未校准） | 27.89 | 0.835 | 0.156 | 56.43 | 未校准时领先 DPS 2.43 dB |
| TMPD + sim.-free | 32.02 | 0.879 | 0.115 | 30.72 | 免仿真校准 |
| TMPD + SIMCA | 32.84 | 0.915 | 0.070 | 20.21 | 校准后与 DPS 差距缩至 0.07 dB |

校准集大小 $N$ 消融（FFHQ Random / Box Inpainting，含每时间步耗时）：

| 校准图像数 $N$ | Random LPIPS↓ / FID↓ | Box LPIPS↓ / FID↓ | 单步校准耗时 (s) |
|---------------|---------------------|-------------------|------------------|
| 1 | 0.069 / **19.03** | 0.107 / 44.13 | **0.11** |
| 5 | 0.069 / 19.18 | **0.106** / **43.61** | 0.38 |
| 20 | 0.069 / 19.20 | **0.106** / 43.62 | 1.35 |
| 100 | 0.069 / 19.16 | **0.106** / 43.68 | 6.76 |

### 关键发现
- **更复杂的似然代理优势主要来自“有效尺度”而非表达能力**：未校准时 TMPD 比 DPS 高 2.43 dB，但经 SIMCA 校准后 DPS、$\Pi$GDM、TMPD 三者的 PSNR（32.91 / 32.97 / 32.84 dB）与 LPIPS（0.069 / 0.069 / 0.070）几乎重合，说明过去很多复杂协方差近似的收益本质上是隐式调好了引导权重尺度。
- **极低样本需求与极低开销**：因为每步只拟合 2 个标量，仅用 $N=1$ 张校准图像即可达到与 $N=100$ 相当的 LPIPS/FID，且单步仅需 0.11 秒（50 步全程校准仅需约 5.5 秒）。
- **随机采样器显著优于确定性采样器，且 DDPM 在低步数下最稳健**：在 4 种采样器与 7 种步数（1000 到 10）的完整扫描中，随机采样器（DDPM、Euler-SDE、Flower renoising）全面压制确定性采样器（DDIM、Euler-ODE）；其中 DDPM 降到 50 步时 PSNR 反而升至最高，仅在低于 20 步才崩塌，而 Euler-SDE 在低于 100 步时因显式离散不稳定迅速失真。
- **失真与感知指标的步数权衡**：从 1000 步降到 50 步，采样轨迹累积的随机性减少，输出更接近后验均值，因而 PSNR/SSIM 升高而 LPIPS/FID 轻度回落；在后验最宽的 Box Inpainting 上，SIMCA 倾向于生成上下文连贯的真实后验样本而非均值糊图，故 SSIM/LPIPS 最佳但 PSNR 低于偏向均值的 DDNM/FPS-SMC。
- **失效边界明确**：在 ImageNet 高斯去模糊（SIMCA 25.28 dB vs DDNM 28.06 dB）以及 AFHQ-Cat 去模糊/去噪上，SIMCA 虽然比原版 DPS 暴涨近 5 dB，但仍落后于 DDNM/Flower 等方法，说明各向同性高斯似然项本身对这类病态卷积算子的表达力存在上限。

## 亮点与洞察
- **把“玄学调参”还原为闭式 2×2 线性方程**：利用 DSM/CFM 损失的最小二乘本质，彻底避免了穿透采样链反向传播的昂贵控制优化，让每套新观测算子的权重标定在秒级完成且推理零开销。
- **揭示了固定先验权重 $w_{u,t}=1$ 的隐藏盲区**：放开无条件先验项的标量权重不仅缓解了暴露偏差，还让不同算子、不同离散步数自动学出截然不同的非单调权重曲线，这解释了为何人工设计的通用日程很难在低步数下工作。
- **给逆问题社区提供了一个极具启发性的诊断结论**：通过 SIMCA 控制变量后发现 DPS、$\Pi$GDM 和 TMPD 表现几乎一致，提醒后续研究在提出新型似然近似时应区分“结构表达增益”与“隐式步长缩放增益”。
- **高可迁移性**：凡是能写成“预训练场 + 加性引导项”的推理期控制范式（如分类器引导、能量引导、物理约束生成或不同模态的科学成像逆问题），只要能构造出对应的条件回归目标 $\bm{\psi}_t$，都可以直接套用这套贪心闭式校准框架。

## 局限与展望
- **依赖观测配置重标定**：校准得到的权重与具体算子 $\mathcal{A}$、噪声水平 $\sigma_m$、引导项 $\mathbf{f}$、采样器 $\Phi$ 和步数 $K$ 强绑定，任一组件变更都需要离线重跑一次校准（好在单图校准耗时仅数秒，且论文尚未探讨跨算子或未知噪声的盲逆问题）。
- **仅限于线性已知算子与同分布少量校准图**：实验全部基于已知线性退化算子与加性高斯白噪声，且需要至少 1 张来自目标分布的干净样本（与对应退化观测）进行离线校准；在非线性逆问题（如相位恢复）或完全无参考样本场景下仍需扩展。
- **受限于底层引导项的表达天花板**：如 ImageNet 高斯去模糊所示，若测量一致性项 $\mathbf{f}$ 本身对算子频谱结构刻画不足，仅靠调节两个标量权重无法抹平与频域/零空间类方法（如 DDNM）之间的差距；未来可尝试将标量权重推广为按频率或通道分组的轻量线性权重。

## 相关工作与启发
- **vs DPS / $\Pi$GDM / TMPD / OT-ODE**：这些方法要么用启发式残差归一化，要么依赖高斯后验协方差推导解析步长，且全部把先验权重固定为 1；本文不改引导项形式，而是用数据驱动的闭式最小二乘同时标定双权重，把最简单的 DPS 推到了与甚至超越复杂代理的水平。
- **vs DAPS / Flower**：DAPS 通过解耦噪声退火、Flower 通过流匹配专用 renoising 框架取得强结果，但仍需网格搜索超参；SIMCA 既可在扩散侧用更简化的加性结构击败 DAPS，也可直接接入 Flower 的 renoising 采样器进一步提点。
- **vs Analytic-DPM / SAIP / Diffusion Optimal Control**：方法论上与 Analytic-DPM 类似，都是用蒙特卡洛矩求闭式最优解，但本文用于条件引导双权重而非无条件逆向方差；相比需要全维度穿透动力学求导的最优控制方法（Li & Pereira, 2024）或仅在线估计单参数的 SAIP，SIMCA 在计算成本与精度之间取得了更好的平衡。

## 评分
- 新颖性: ⭐⭐⭐⭐☆ 洞察非常简洁锋利，把免训练后验采样的权重调参转化为贪心闭式 $2\times 2$ 最小二乘，并统一打通扩散与流匹配。
- 实验充分度: ⭐⭐⭐⭐⭐ 覆盖 4 个数据集、扩散与流匹配双范式、4 种采样器与 7 种步数扫描，以及详尽的似然项与样本量消融。
- 写作质量: ⭐⭐⭐⭐⭐ 问题定义清晰、推导干脆利落、分析诚实克制（主动剖析了高斯去模糊上的局限与指标权衡）。
- 价值: ⭐⭐⭐⭐⭐ 即插即用、秒级校准、零推理开销且支持 $20\times$ 减步，对逆问题与科学成像实践极具实用价值。

<!-- RELATED:START -->

<div class="related-papers" markdown="1">

## 相关论文

- [\[ICML 2026\] Triadic Dynamics Aware Diffusion Posterior Sampling for Inverse Problems: Optimizing Guidance and Stochasticity Schedules](../../ICML2026/image_restoration/triadic_dynamics_aware_diffusion_posterior_sampling_for_inverse_problems_optimiz.md)
- [\[ICLR 2026\] Flower: A Flow-Matching Solver for Inverse Problems](../../ICLR2026/image_restoration/flower_a_flow-matching_solver_for_inverse_problems.md)
- [\[ICLR 2026\] A Statistical Benchmark for Diffusion-Posterior-Sampling Algorithms](../../ICLR2026/image_restoration/a_statistical_benchmark_for_diffusion-posterior-sampling_algorithms.md)
- [\[ICLR 2027\] Super-Resolution in the Right Latent Space: A Frozen Vision-Foundation Substrate](super-resolution_in_the_right_latent_space_a_frozen_vision-foundation_substrate.md)
- [\[ICLR 2027\] Reconstruction-Aware Distribution Matching for Inverse Problems with Unpaired Data](reconstruction-aware_distribution_matching_for_inverse_problems_with_unpaired_da.md)

</div>

<!-- RELATED:END -->
