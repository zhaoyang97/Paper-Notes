---
title: >-
  [论文解读] BAM! Bayesian Anything Model: a foundation model for generative computational imaging
description: >-
  [ICLR 2027][图像恢复][计算成像] 本文提出仅 36M 参数的物理感知计算成像基础模型 BAM，将算子条件化的 RAM 骨干升级为条件流映射，在推理时直接输入物理前向算子即可用 3 步完成高质量贝叶斯后验采样，在多个线性与弱非线性逆问题上以极低计算成本超越专用模型与零样本扩散求解器。 计算成像中的诸多核心任务（去…
tags:
  - "ICLR 2027"
  - "图像恢复"
  - "计算成像"
  - "逆问题"
  - "条件流映射"
  - "后验采样"
  - "基础模型"
---

[![在线阅读](https://img.shields.io/badge/%E5%9C%A8%E7%BA%BF%E9%98%85%E8%AF%BB-papernotes.org-1f6feb?style=flat-square&logo=readthedocs&logoColor=white)](https://papernotes.org/ICLR2027/image_restoration/bam_bayesian_anything_model_a_foundation_model_for_generative_computational_imag/)  
📖 在 [papernotes.org](https://papernotes.org/ICLR2027/image_restoration/bam_bayesian_anything_model_a_foundation_model_for_generative_computational_imag/) 阅读本文：支持目录导航、公式/图表渲染与全站搜索。

# BAM! Bayesian Anything Model: a foundation model for generative computational imaging

**会议**: ICLR 2027  
**arXiv**: [2609.39660](https://arxiv.org/abs/2609.39660)  
**OpenReview**: [https://openreview.net/forum?id=yOjWFGknrm](https://openreview.net/forum?id=yOjWFGknrm)  
**论文**: [Project Page](https://bayesian-anything-model.github.io/)  
**领域**: 图像恢复  
**关键词**: 计算成像, 逆问题, 条件流映射, 后验采样, 基础模型  
**网页版**: [https://papernotes.org/ICLR2027/image_restoration/bam_bayesian_anything_model_a_foundation_model_for_generative_computational_imag/](https://papernotes.org/ICLR2027/image_restoration/bam_bayesian_anything_model_a_foundation_model_for_generative_computational_imag/)  

## 一句话总结
本文提出仅 36M 参数的物理感知计算成像基础模型 BAM，将算子条件化的 RAM 骨干升级为条件流映射，在推理时直接输入物理前向算子即可用 3 步完成高质量贝叶斯后验采样，在多个线性与弱非线性逆问题上以极低计算成本超越专用模型与零样本扩散求解器。

## 研究背景与动机
计算成像中的诸多核心任务（去模糊、超分辨率、压缩感知、稀疏视角 CT 重建等）均可抽象为从含噪观测中恢复未知图像的病态逆问题。相比只输出单个点估计的传统重建，贝叶斯后验采样不仅能恢复高频纹理、避免均方误差估计带来的过平滑，还能直接支撑像素级不确定性量化与可信区间分析。然而，当前生成式贝叶斯成像陷入了明显的两难分裂：一派以即插即用（PnP）和零样本扩散求解器为代表（如 DPS、TReg、LATINO-PRO），借助十亿级参数的预训练扩散或潜空间一致性模型作为先验，并在采样时引入近似似然引导；这不仅带来难以消除的似然近似偏差和繁琐的引导权重调参，还往往需要数十至数百次网络评估。另一派则是端到端物理感知生成模型（如条件扩散桥 I2SB 或展开蒸馏模型 UD2M），虽避免了似然近似偏差，却通常绑定在单一退化算子、噪声水平与数据集上，换一个成像仪器就得重新训练。

这一分裂背后的核心矛盾在于：既然观测量本身已经携带了关于目标图像的大量物理结构信息，后验采样本不需要像无条件图像生成那样依赖十亿级参数的庞大先验；但现有方法要么为了跨算子泛化而付出高昂的零样本近似与算力代价，要么为了物理保真而牺牲了通用性。此前出现的 Reconstruct Anything Model（RAM）已证明仅 36M 参数的算子条件化 DRUNet 就能在推理时接收任意线性前向算子并泛化到多种成像问题，但它本质上仍是确定性 MMSE 点估计器，无法生成多样化的后验样本。

本文顺着这一突破口切入：与其用外部引导去强行改造庞大的无条件生成先验，不如直接把轻量级、物理感知的通用重建骨干升级为条件生成传输映射。**核心 idea：以 36M 参数的 RAM 骨干为基础，通过噪声感知的归一化测量条件化与拉格朗日自蒸馏训练，将其转化为算子条件化的少步条件流映射，在推理时动态注入物理前向算子，无需似然近似与引导调参即可 3 步抽取高质量后验样本。**

## 方法详解

### 整体框架
BAM 针对观测模型 $y = A x^\star + \sigma_y w$（其中前向算子 $A$ 与高斯噪声水平 $\sigma_y$ 在推理时给定），目标是学习一个条件流映射，将标准高斯参考分布传输到目标后验 $p(\bm{x} \mid y, A, \sigma_y)$。整个方法由四个顺次衔接的环节组成：先将原始观测与噪声水平映射为尺度一致的随机插值条件，再送入保留物理展开更新并新增图像流状态分支的双分支主干网络预测平均速度场；训练阶段结合对角流匹配与非对角拉格朗日自蒸馏将单步漂移推广到大步长跳跃，推理阶段则通过与训练分布对齐的三步重加噪调度直接输出独立后验样本。

```mermaid
%%{init: {'flowchart': {'rankSpacing': 24, 'nodeSpacing': 28, 'padding': 6, 'wrappingWidth': 400}}}%%
flowchart TD
    A["输入：观测 y、前向算子 A、噪声 σ_y"] --> B["噪声感知测量条件化<br/>构造缩放观测 y_σ 与算子 α_σ A"]
    B --> C["物理感知双分支主干<br/>RAM 物理特征 + 流状态特征 1×1 融合"]
    C --> D["拉格朗日自蒸馏训练<br/>对角流匹配 + 离线 EMA 教师 JVP 蒸馏"]
    D --> E["噪声对齐三步后验采样<br/>3 次 NFE 重加噪并跳回 s=0"]
    E --> F["输出：独立后验样本与不确定性估计"]
```

### 关键设计

**1. 噪声感知测量条件化：消除跨尺度数值脆弱性**

如果直接把原始观测、前向算子、噪声水平以及流时间 $(t, s)$ 喂给一个 36M 参数的小网络，由于观测噪声与流时间跨越多个数量级而算子谱范数固定，网络各输入通道的相对尺度会剧烈波动，导致训练极不稳定。为此，BAM 构造了一个与观测噪声对齐的随机插值测量：

$$\bm{y}_\sigma = \alpha_\sigma A\bm{x} + \varsigma_\sigma \bm{w}, \qquad \frac{\varsigma_\sigma}{\alpha_\sigma} = \sigma$$

在推理时只需将观测缩放为 $y_\sigma = \alpha_\sigma y$ 并把缩放后的算子 $\alpha_\sigma A$ 传入网络即可。值得注意的精巧之处在于，网络不再显式接收 $\sigma_y$ 的条件嵌入——噪声信息已经隐含在 $y_\sigma$ 的缩放幅度与信噪比中，既省去了一条嵌入支路保持模型轻量，又让模型对噪声水平具备天然的尺度稳健性。训练时进一步将 $\sigma$ 绑定到流时间 $t$ 上，通过单调映射 $\sigma(t) = \sigma_{\max}\gamma t / (1 - (1-\gamma)t)$ 把网络容量集中在观测与当前流状态噪声量级相当的关键区间，逼迫流场同时利用物理观测与生成先验。

**2. 物理感知双分支主干：在 RAM 展开骨架中引入独立流状态通路**

BAM 沿用了 RAM 的 DRUNet 编码器-解码器结构，保留其通过近端初始化（基于 $A^\top y$）与多尺度 Krylov 子空间模块在网络内部直接调用前向算子 $A$ 及其伴随算子 $A^\top$ 的物理感知能力，同时把 RAM 原有的两个噪声水平嵌入槽复用为流时间 $t$ 与目标时间 $s$ 的输入。但若直接把当前流状态 $x_t$ 和测量 $y_\sigma$ 堆叠进同一个算子块，网络在修复等强欠定任务中容易顾此失彼、产生伪影。

因此，BAM 在最终的测量条件残差块中将两路信息显式拆开：一路保留从 $y_\sigma$ 与物理算子提取的特征，另一路专门编码流状态 $x_t$ 与时间对 $(s, t)$，再通过可学习的标量增益加权拼接并经 $1\times 1$ 卷积融合：

$$\bm{h}_{x_t y_\sigma} = C_{1\times 1}\big([\theta_y \bm{h}_{y_\sigma},\, \theta_x \bm{h}_{x_t}]\big)$$

网络输出取反后即为平均速度场 $\bm{v}_\theta$，并据此构造满足恒等边界条件 $\bm{X}_{t,t}^\theta(x) = x$ 的条件流映射 $\bm{X}_{t,s}^\theta(x \mid y_\sigma, \alpha_\sigma A) = x + (s - t)\bm{v}_\theta(x, t, s, y_\sigma, \alpha_\sigma A)$。这种轻量级双分支改动几乎不增加参数量，却能在高遮挡、强退化任务中明显稳住精细结构。

**3. 拉格朗日自蒸馏训练：免雅可比计算与无对抗的跨库学习**

为了用极少步数从纯噪声跳到清晰后验样本，流映射必须在对角线（$s=t$）上匹配条件概率流的瞬时速度，并在非对角线（$s<t$）上满足轨迹一致性。相比欧拉形式需要计算高维空间雅可比矩阵，BAM 采用拉格朗日刻画：固定起点 $(x_t, t)$，仅对终点时间 $s$ 求偏导 $\partial_s \bm{X}_{t,s}^\theta$，通过沿全 1 时间方向的自动微分雅可比-向量积（JVP）即可低成本获得，再与 EMA 教师网络（衰减率 0.9999）在落点处给出的对角速度对齐。

在跨数据集、跨算子联合预训练时，不同数据集的强度分布和不同算子的动态范围差异容易导致生成图像过饱和。BAM 没有引入不稳定且耗时的判别器对抗损失（消融证明加 GAN 判别器对 LPIPS 几乎无增益），而是设计了一个仅在 $s \approx 0$ 附近生效的单侧局部/全局对比度惩罚项，在多窗口（$16\times 16$、$32\times 32$、$64\times 64$）及全局尺度上只惩罚超出真实图像标准差的部分，并在单数据集微调阶段直接关闭该项，既稳住了预训练色彩动态，又保持了整个训练管线的简洁稳定。

**4. 噪声对齐三步后验采样：匹配训练轨迹并处理高噪声截断**

由于训练时 $\sigma(t)$ 与 $t$ 绑定，推理采样在每个时间步 $1 = t_1 > t_2 > t_3$ 也必须为当前流状态匹配对应噪声水平 $\sigma_k = \sigma(t_k)$ 的缩放观测。当 $\sigma_k > \sigma_y$ 时，BAM 通过向原始观测补充缺失方差的高斯噪声来构造一致的插值观测：

$$\bm{y}_{\sigma_k} = \alpha_{\sigma_k} y + \sqrt{\varsigma_{\sigma_k}^2 - \alpha_{\sigma_k}^2 \sigma_y^2}\,\bm{\varepsilon}, \qquad \bm{\varepsilon} \sim \mathcal{N}(\bm{0}, \mathrm{Id})$$

每一步先将上一步预测出的干净图像按 $t_k$ 重新加噪，再用一次网络前向评估直接通过 $\bm{X}_{t_k, 0}^\theta$ 跳回 $s=0$，而非串行拼接相邻时间段的短跳。当真实观测噪声 $\sigma_y$ 较小时，最后一步正好落在 $\sigma_3 = \sigma_y$ 无需额外加噪；当 $\sigma_y$ 较大时，若止步于 $\sigma_y$ 会留下过长的最后一步跳跃从而引入采样偏差，因此 BAM 改为在第二步到达 $\sigma_2 = \sigma_y$，最后一步则用布朗桥在 $A\hat{\bm{x}}^{(2)}$ 与缩放观测之间抽取更低噪声 $\sigma_3 < \sigma_y$ 的条件插值。初始噪声、观测补噪与步间重加噪共同注入随机性，使独立运行自然产生独立后验样本。

### 损失函数 / 训练策略
完整训练目标由对角流匹配损失 $\ell_b$、非对角拉格朗日自蒸馏损失 $\ell_{\mathrm{LSD}}$，以及只在 $s$ 较小时由 $g(s) = \exp(-4s)$ 激活的感知损失与对比度正则项组成：

$$\mathcal{L}(\theta) = \mathbb{E}\Big[\lambda_b \ell_b + \lambda_L \ell_{\mathrm{LSD}} + g(s)\big\{\lambda_p \ell_{\mathrm{LPIPS}}(\hat{\bm{x}}_{t,s}, \bm{x}_0) + \lambda_c \ell_{\mathrm{ctr}}(\hat{\bm{x}}_{t,s}, \bm{x}_0)\big\}\Big]$$

其中前 5,000 步仅优化对角流匹配热身，之后以概率 $p_D = 0.25$ 采样非对角分支，且终点时间按 $s = U^4(t - 10^{-4})$ 偏向清晰端点。超参设置为 $\lambda_b = \lambda_L = 10^{-2}$、$\lambda_p = 10^{-1}$（第 100 步起平滑爬坡，使用 SqueezeNet LPIPS），优化器为 AdamW（学习率 $10^{-5}$、权重衰减 $10^{-3}$、梯度裁剪 1.5）。基础模型从公开 RAM 权重初始化，在 8 张 H100 上联合所有逆问题预训练 170 小时；面向特定数据分布的微调版 $\text{BAM}^\star$ 只需在 2 张 H100 上继续联合微调 16 小时（此时置 $\lambda_c = 0$）。

## 实验关键数据

### 主实验
在 DIV2K、FFHQ、AFHQ、LSUN 四个数据集、五类线性逆问题与两种噪声水平（$\sigma_y \in \{0.025, 0.05\}$）共 40 组评测配置中，3 步 BAM 变体在 **38/40** 组上取得最佳 LPIPS，在 **36/40** 组上取得最佳 CMMD。下表列出原文表 1 中 DIV2K 与 FFHQ 在高噪声 $\sigma_y = 0.05$ 下的核心对比（`–` 表示原方法无法在对应高分辨率/任务上直接运行）：

| 任务 | 方法 | NFEs | DIV2K PSNR↑ | DIV2K LPIPS↓ | DIV2K CMMD↓ | FFHQ PSNR↑ | FFHQ LPIPS↓ | FFHQ CMMD↓ |
|------|------|------|-------------|--------------|-------------|------------|-------------|------------|
| 高斯去模糊 | **BAM** | 3 | 24.48 | **0.35** | 0.06 | 29.63 | 0.25 | 0.10 |
| 高斯去模糊 | **$\text{BAM}^\star$** | 3 | 24.44 | **0.35** | **0.04** | 30.16 | 0.25 | 0.08 |
| 高斯去模糊 | $\text{RAM}^\star$ | 1 | **26.00** | 0.42 | 0.34 | **31.53** | 0.34 | 1.07 |
| 高斯去模糊 | LATINO-PRO | 65 | 23.55 | 0.54 | 0.49 | 23.40 | 0.46 | 1.17 |
| 高斯去模糊 | SILO | 200 | 17.20 | 0.62 | 1.84 | 24.92 | 0.38 | 0.25 |
| 高斯去模糊 | I2SB | 50 | – | – | – | 30.24 | **0.24** | **0.02** |
| 高斯去模糊 | UD2M | 12 | – | – | – | 29.30 | 0.29 | 0.72 |
| 超分辨率 ($\times 4$) | **BAM** | 3 | 24.30 | **0.36** | **0.08** | 28.84 | **0.27** | **0.19** |
| 超分辨率 ($\times 4$) | **$\text{BAM}^\star$** | 3 | 23.56 | 0.37 | 0.09 | 29.37 | **0.27** | **0.19** |
| 超分辨率 ($\times 4$) | $\text{RAM}^\star$ | 1 | **25.88** | 0.42 | 0.27 | 31.01 | 0.35 | 1.52 |
| 超分辨率 ($\times 4$) | LATINO-PRO | 65 | 22.82 | 0.54 | 0.59 | 23.18 | 0.53 | 0.90 |
| 超分辨率 ($\times 4$) | SILO | 200 | 16.53 | 0.64 | 2.04 | 25.04 | 0.37 | 0.20 |
| 超分辨率 ($\times 4$) | UD2M | 12 | – | – | – | 28.16 | 0.31 | 0.30 |
| 图像修复 (80% 掩码) | **BAM** | 3 | 26.61 | **0.27** | **0.02** | 31.50 | 0.23 | 0.08 |
| 图像修复 (80% 掩码) | **$\text{BAM}^\star$** | 3 | 25.66 | **0.27** | 0.03 | 31.57 | **0.20** | **0.05** |
| 图像修复 (80% 掩码) | $\text{RAM}^\star$ | 1 | **27.61** | 0.32 | 0.18 | **32.40** | 0.29 | 1.12 |
| 图像修复 (80% 掩码) | LATINO-PRO | 65 | 11.25 | 0.71 | 2.01 | 13.44 | 0.79 | 2.63 |
| 图像修复 (80% 掩码) | SILO | 200 | 12.92 | 0.73 | 2.91 | 17.46 | 0.52 | 1.00 |
| 图像修复 (80% 掩码) | UD2M | 12 | – | – | – | 29.29 | 0.25 | 0.21 |

在跨模态与扩展任务上，BAM 同样表现亮眼：在 FFHQ 含噪 JPEG（$Q=10$）非线性恢复上，微调后的 $\text{BAM}^\star$ 达到 PSNR 30.95 dB、LPIPS 0.236、CMMD 0.12，显著优于 UD2M（30.95 / 0.283 / 0.42）和 $\text{RAM}^\star$（30.44 / 0.424 / 0.63）；在未见过的空间变化盲运动去模糊（搭配预训练 KPN 估计算子）上，BAM 在 DIV2K 达到 PSNR 23.37 dB、LPIPS 0.340，全面优于 RAM（22.85 / 0.388），且在真实 Köhler 相机抖动照片上视觉锐利度更佳；在 51 视角 LIDC-IDRI 稀疏视角 CT 上微调 10 小时即可恢复 RAM 平滑掉的肺部血管，且 64 次采样的标准差图在空间分布和量级上均与真实误差 $|\mathrm{GT}-\mathrm{mean}|$ 高度吻合。此外，经 TensorRT INT8 量化与 PhysicsBlock 算子重构后，$512\times 512$ 图像在 A40 上的推理延迟从 280.56 ms 降至 79.91 ms（提速 $3.51\times$），且无需量化感知微调。

### 消融实验
下表汇总 FFHQ（64 张图像）上采样步数消融（表 2、表 3）及关键组件消融（附录 D.1–D.4、表 10）：

| 消融维度 | 配置 / 任务 | PSNR↑ | LPIPS↓ | CMMD↓ | 说明 |
|----------|-------------|-------|--------|-------|------|
| 测量条件化 (LSDIR 去模糊, $\sigma_y=0.05$) | 原始观测 $y$ | 22.22 | – | – | 未缩放条件，跨尺度学习困难 |
| 测量条件化 (LSDIR 去模糊, $\sigma_y=0.05$) | 噪声感知 $y_\sigma$ | **26.23** | – | – | 提升约 +4.0 dB |
| 采样步数 (FFHQ 去模糊, $\sigma_y=0.025$) | BAM 1-step | 26.56 | 0.323 | 0.334 | 单步生成偏模糊 |
| 采样步数 (FFHQ 去模糊, $\sigma_y=0.025$) | BAM 2-step | 29.68 | 0.249 | 0.149 | 2 步即带来大幅跃升 |
| 采样步数 (FFHQ 去模糊, $\sigma_y=0.025$) | BAM 3-step | **30.63** | **0.232** | **0.089** | 3 步各项指标全面最优 |
| 采样步数 (FFHQ 修复, $\sigma_y=0.05$) | BAM 1-step | 26.66 | 0.372 | 0.276 | 高噪单步重建欠佳 |
| 采样步数 (FFHQ 修复, $\sigma_y=0.05$) | BAM 2-step | 31.06 | **0.214** | 0.126 | 高噪下 2 步 LPIPS 略优 |
| 采样步数 (FFHQ 修复, $\sigma_y=0.05$) | BAM 3-step | **31.50** | 0.228 | **0.078** | 3 步 PSNR 与 CMMD 最优 |
| 后验均值 vs MMSE (FFHQ 压缩感知, $\sigma_y=0.025$) | BAM 单样本均值 | 34.58 | – | – | 单个样本锐利但失真略高 |
| 后验均值 vs MMSE (FFHQ 压缩感知, $\sigma_y=0.025$) | BAM 64 样本平均 | **36.18** | – | – | 超越专用 $\text{RAM}^\star$ 的 33.74 dB |

### 关键发现
- **噪声感知缩放条件 $y_\sigma$ 是轻量级多算子流映射成败的头号因素**：仅将条件从原始 $y$ 改为随机插值缩放后的 $y_\sigma$，在 LSDIR 高斯去模糊上就把均值 PSNR 从 22.22 dB 拉升到 26.23 dB（+4.0 dB），验证了统一多量级噪声与算子尺度的必要性。
- **单样本保感知、多样本均值保失真**：对 64 个独立 BAM 样本取蒙特卡洛平均后，在 FFHQ 五个任务中有四个（去模糊 32.49 vs 32.31 dB、修复 34.20 vs 33.36 dB、去马赛克 38.10 vs 37.36 dB、压缩感知 36.18 vs 33.74 dB）的 PSNR 反超了专门优化均方误差的 $\text{RAM}^\star$，说明样本既具备足够的多样性与高频细节，又没有系统性偏离真实后验均值。
- **2 步与 3 步存在轻微软硬权衡，且无需对抗损失**：在 $\sigma_y = 0.05$ 高噪设置下，3 步始终拿下最高 PSNR 与最低 CMMD，而 2 步在超分、修复、去马赛克、压缩感知上的 LPIPS 略低；同时在 FFHQ 超分微调中引入 UD2M 同款判别器后，LPIPS 训练曲线与无对抗版本几乎重合，证明纯流映射 + 感知损失已足够驱动锐利纹理。
- **跨分布微调呈现数据多样性权衡**：在域外特定分布（AFHQ、LSUN、FFHQ）上短时微调显著提升 LPIPS 与 FID，但在本身多样且高分辨率的 DIV2K 上微调反而略有小幅波动，说明大规模多源预训练权重本身已具备极强的通用泛化力。

## 亮点与洞察
- **“轻量物理先验足以支撑后验采样”的范式反转**：作者精准指出观测量 $y$ 已极大收窄了解空间，后验采样并不需要十亿级无条件扩散模型；仅 36M 参数、3 步前向的 BAM 就大幅外推了质量-计算成本帕累托前沿，把生成式贝叶斯成像拉回普通实验室单卡可训练、可部署的门槛。
- **将噪声水平编码进观测缩放而非独立嵌入**：通过 $\bm{y}_\sigma = \alpha_\sigma A\bm{x} + \varsigma_\sigma \bm{w}$ 把 $\sigma_y$ 的数值动态转化为统一的信噪比轨迹，既避免小网络跨数量级条件化的数值崩溃，又通过 $\sigma(t)$ 绑定让采样时的观测补噪和布朗桥回退有清晰的概率解释。
- **物理展开架构与现代流映射蒸馏的无缝嫁接**：将 RAM 的 Krylov/近端物理块与拉格朗日自蒸馏（JVP）结合，并仅靠一个 1×1 双分支融合块就把确定性 MMSE 重建器升级为多步后验采样器；这套“现成物理展开骨干 + 双分支状态融合 + 拉格朗日自蒸馏”的配方可直接迁移到 MRI、地震反演、光学衍射成像等任意已有展开网络的科学逆问题。

## 局限与展望
- **噪声与算子假设受限**：当前方法严格限定在加性高斯噪声与线性或弱非线性前向算子（如将 JPEG 舍入松弛为线性色度子采样），尚未原生覆盖泊松散粒噪声、散斑噪声或强非线性物理成像（如相位恢复、光学层析）。
- **非盲设定与失配检测缺失**：推理时必须由外部提供前向算子 $A$（盲运动去模糊仍需外挂预训练 KPN），且模型缺乏模型失配或严重分布偏移的自动告警机制，在算子估计严重错误或强 OOD 场景下可能静默输出不可靠后验。
- **理论收敛保证与量化后微调尚属空白**：条件流映射在多算子摊销下的后验采样误差上界尚无形式化理论保证；此外，INT8 量化目前带来约 1.3 dB 的 PSNR 损失，后续结合量化感知微调、更丰富的物理算子库以及与盲算子估计器的端到端联合训练是清晰的推进方向。

## 相关工作与启发
- **vs RAM (ICLR 2026)**: RAM 同样采用 36M 算子条件化 DRUNet 跨任务求解线性逆问题，但只做确定性 MMSE 点估计导致高频纹理模糊且无不确定性信息；BAM 复用其物理感知骨架并升级为 3 步条件流映射，保留通用性的同时获得高感知质量样本与不确定性量化能力。
- **vs 零样本扩散/一致性求解器 (TReg, LATINO-PRO, SILO)**: 这些方法依赖十亿级预训练潜空间扩散模型并在推理时外挂近似似然引导，动辄需要 65–200 NFEs 且易产生伪影或幻觉；BAM 直接将物理算子融入轻量级流映射内部，无需似然近似和引导超参，3 步即可全面领先。
- **vs 任务专用条件扩散/流映射 (I2SB, UD2M, FlowMapSR)**: I2SB 和 UD2M 需针对每个数据集、任务与噪声水平分别训练或蒸馏，FlowMapSR 则从低清潜变量做确定性图像到图像映射且不支持外部算子输入；BAM 以单一 36M 模型同时实现跨算子摊销与随机源驱动的真后验采样。

## 评分
- 新颖性: ⭐⭐⭐⭐⭐ 将轻量级算子条件化展开网络升级为拉格朗日自蒸馏条件流映射，打破了“跨算子零样本偏差大 vs 物理感知不通用”的长期割裂。
- 实验充分度: ⭐⭐⭐⭐⭐ 覆盖 4 个自然图像库、5 类线性逆问题、盲运动去模糊、非线性 JPEG、稀疏视角 CT 不确定性量化及 TensorRT INT8 部署，消融详实。
- 写作质量: ⭐⭐⭐⭐⭐ 数学推导清晰克制，从问题矛盾、方法动机到局限讨论层层递进，图表信息密度高。
- 价值: ⭐⭐⭐⭐⭐ 36M 参数、3 步采样且易微调的特性极大降低了生成式贝叶斯计算成像的门槛，对医学与科学成像具有极高的直接复用价值。

<!-- RELATED:START -->

<div class="related-papers" markdown="1">

## 相关论文

- [\[ICLR 2026\] Reconstruct Anything Model: A Lightweight General Model for Computational Imaging](../../ICLR2026/image_restoration/reconstruct_anything_model_a_lightweight_general_model_for_computational_imaging.md)
- [\[ICLR 2027\] Getting Your Guidance Weights Right in diffusion and flow-matching posterior sampling](getting_your_guidance_weights_right_in_diffusion_and_flow-matching_posterior_sam.md)
- [\[ICLR 2027\] LyapuFlow: Controlling Generative Flows with Lyapunov Feedback for Inverse Problems](lyapuflow_controlling_generative_flows_with_lyapunov_feedback_for_inverse_proble.md)
- [\[ICLR 2027\] MambaVF: State Space Model for Efficient Video Fusion](mambavf_state_space_model_for_efficient_video_fusion.md)
- [\[ICLR 2027\] RelayVSR: Large-Small Model Collaboration for Efficient Real-World Video Super-Resolution](relayvsr_large-small_model_collaboration_for_efficient_real-world_video_super-re.md)

</div>

<!-- RELATED:END -->
