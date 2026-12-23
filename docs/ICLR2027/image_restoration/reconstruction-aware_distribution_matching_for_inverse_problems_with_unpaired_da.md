---
title: >-
  [论文解读] Reconstruction-Aware Distribution Matching for Inverse Problems with Unpaired Data
description: >-
  [ICLR 2027][图像恢复][图像逆问题] 本文在非配对数据的显式前向算子学习中引入基于可微即插即用重建器（DPIR）的干净侧分布匹配损失，弥补了纯退化侧匹配对强衰减频率不敏感的理论缺陷，在空间均匀模糊、实测色差 PSF 场标定、盲超分辨率和真实镜头标定上显著提升了算子估计与重建质量。 在图像逆问题 $y = A_{\…
tags:
  - "ICLR 2027"
  - "图像恢复"
  - "图像逆问题"
  - "非配对数据"
  - "分布匹配"
  - "前向算子估计"
  - "即插即用图像恢复"
---

[![在线阅读](https://img.shields.io/badge/%E5%9C%A8%E7%BA%BF%E9%98%85%E8%AF%BB-papernotes.org-1f6feb?style=flat-square&logo=readthedocs&logoColor=white)](https://papernotes.org/ICLR2027/image_restoration/reconstruction-aware_distribution_matching_for_inverse_problems_with_unpaired_da/)  
📖 在 [papernotes.org](https://papernotes.org/ICLR2027/image_restoration/reconstruction-aware_distribution_matching_for_inverse_problems_with_unpaired_da/) 阅读本文：支持目录导航、公式/图表渲染与全站搜索。

# Reconstruction-Aware Distribution Matching for Inverse Problems with Unpaired Data

**会议**: ICLR 2027  
**arXiv**: [2610.06297](https://arxiv.org/abs/2610.06297)  
**OpenReview**: [https://openreview.net/forum?id=XSUChuUG9R](https://openreview.net/forum?id=XSUChuUG9R)  
**代码**: [https://github.com/inria-thoth/reco-aware-ddm](https://github.com/inria-thoth/reco-aware-ddm)  
**领域**: 图像恢复  
**关键词**: 图像逆问题, 非配对数据, 分布匹配, 前向算子估计, 即插即用图像恢复  
**网页版**: [https://papernotes.org/ICLR2027/image_restoration/reconstruction-aware_distribution_matching_for_inverse_problems_with_unpaired_da/](https://papernotes.org/ICLR2027/image_restoration/reconstruction-aware_distribution_matching_for_inverse_problems_with_unpaired_da/)  

## 一句话总结
本文在非配对数据的显式前向算子学习中引入基于可微即插即用重建器（DPIR）的干净侧分布匹配损失，弥补了纯退化侧匹配对强衰减频率不敏感的理论缺陷，在空间均匀模糊、实测色差 PSF 场标定、盲超分辨率和真实镜头标定上显著提升了算子估计与重建质量。

## 研究背景与动机
在图像逆问题 $y = A_{\theta^\star}x + \varepsilon$ 中，获取精确的前向算子 $A_{\theta^\star}$ 或成对的干净/退化训练样本在现实中往往极为困难：光学镜头的点扩散函数（PSF）标定通常依赖专用标定板或显微荧光微球且每换一套光学系统都要重做，而真实成对数据又容易受曝光变化与亚像素错位困扰。为此，近年来的非配对方法（如 CycleGAN 类隐式网络或基于条件流匹配的显式分布匹配方法 Meanti et al., 2025）尝试仅利用两组无逐图对应关系的干净图像集 $X$ 与退化图像集 $Y$ 来学习退化模型。其中，显式估计前向算子 $A_\theta$ 的路线尤为实用，因为学到的算子既可以直接作为光学标定结果，也能无缝接入任意非盲求解器（如 DPIR、DiffPIR）。

然而，现有基于分布匹配的显式算子学习方法只从「退化侧」评估候选算子，即要求干净图像经 $A_\theta$ 退化后的分布与真实观测 $Y$ 一致。这里存在一个根本性的不对称矛盾：凡是被真实前向算子强烈衰减的图像分量（例如高频细节或广角镜头边缘的大尺度模糊分量），在观测图像 $Y$ 中本就几乎被噪声淹没，因此退化侧分布匹配几乎无法约束算子在这些分量上的行为；但下游的逆问题重建恰恰是要把这些被压制的分量恢复出来。作者通过理论敏感度分析（Theorem 1）精确刻画了这一现象：当某一分量的观测信噪比 $\rho \ll 1$ 时，退化侧匹配损失的曲率（Fisher 信息）以 $\Theta(\rho^2)$ 迅速衰减，而算子误差导致的重建超额均方误差曲率仅以 $\Theta(\rho)$ 衰减，从而出现「两个在退化侧几乎不可区分的算子，拿去做重建却表现天差地别」的现象。

面对这一矛盾，本文的切入角度是从逆问题的另一端补充监督信号：用同一个候选算子 $A_\theta$ 去恢复真实退化图像 $Y$，并要求恢复结果的分布与干净图像分布一致。作者证明，干净侧匹配损失在低信噪比区间的梯度和曲率量级为 $\Theta(\sqrt{\rho})$，即便点估计重建器本身存在一定偏差，它依然能在退化侧损失几乎平坦的区域提供强约束，起到精选算子的先验作用。**核心 idea：将非配对前向算子估计扩展为「测量侧前向匹配 + 重建侧干净匹配」的双侧分布匹配框架，通过单步截断反向传播穿过可微 DPIR 重建器并结合非对称梯度范数平衡，在无需配对数据与逆网络的前提下直接优化出重建友好的显式前向算子。**

## 方法详解

### 整体框架
给定相互独立的干净图像集 $X \sim P_X$ 与真实退化图像集 $Y \sim P_Y$，本文的目标是直接优化共享的显式前向算子参数 $\theta$（如卷积核或空间变化 PSF 网格）。整个训练流程分为两条并行支路：前向支路将 $A_\theta$ 作用于干净图像块并加噪生成合成观测，与真实观测分布做测量侧匹配，得到梯度 $g_F$；重建支路将同一个 $A_\theta$ 嵌入固定的可微即插即用求解器 DPIR 中对真实退化图像进行恢复，再将恢复结果与干净图像分布做重建侧匹配，得到梯度 $g_G$。随后，两条支路的随机梯度通过非对称梯度范数平衡机制融合，更新 $\theta$ 并执行核中心化约束。

```mermaid
%%{init: {'flowchart': {'rankSpacing': 24, 'nodeSpacing': 28, 'padding': 6, 'wrappingWidth': 400, 'subGraphTitleMargin': {'top': 8, 'bottom': 16}}}}%%
flowchart TD
    X["非配对干净图像 X"] --> F["测量侧 IKL 匹配 F(θ)<br/>A_θX + ε 对齐 P_Y → g_F"]
    Y["真实退化观测 Y"] --> R["可微即插即用重建<br/>DPIR (K=8, 截断 K_bp=1)"]
    R --> G["重建侧 IKL 匹配 G(θ)<br/>R_θ(Y) 对齐 P_X → g_G"]
    subgraph Dual["双侧分布匹配"]
        direction TB
        F
        G
    end
    F --> B["非对称梯度范数平衡<br/>g_k = g_F + λ c_k g_G"]
    G --> B
    B --> P["显式算子参数化与核中心化<br/>Softplus 归一化 + 局部均值漂移对齐"]
    P -.->|更新共享算子 A_θ| F
    P -.->|更新共享算子 A_θ| R
```

### 关键设计

**1. 双侧分布匹配：在退化侧几乎平坦的低信噪比频段补充强约束**

仅在退化空间做分布匹配 $F(\theta) = D(P_{Y,\theta} \| P_Y)$ 时，强衰减频率被测量噪声掩盖，导致测量侧信息量随信噪比按 $\Theta(\rho^2)$ 衰减。本文在同一候选算子 $A_\theta$ 上增加重建侧分布匹配 $G(\theta) = D(Q_\theta \| P_X)$，其中 $Q_\theta$ 是真实观测经重建器 $R_\theta(Y)$ 恢复后的分布，总目标为 $L(\theta) = F(\theta) + \lambda G(\theta)$。两条支路采用完全一致的积分 KL（IKL）分布匹配估计器：通过条件流匹配预先在目标分布（$P_Y$ 或 $P_X$）上训练并冻结教师速度场 $v^{\mathrm{tc}}$，训练期间在线更新辅助速度场 $v^{\mathrm{aux}}$ 以追踪当前模型分布（合成退化或当前重建结果），利用两者的速度场差值反传梯度。

$$\nabla_\theta \mathrm{IKL}(P_\theta \| Q) = \int_0^1 \mathbb{E}\!\left[(J_\theta Z_1)^\top \big(v_{P_\theta}(Z_t, t) - v_Q(Z_t, t)\big)\right] dt$$

其中 $Z_t = (1-t)Z_0 + t Z_1(\theta)$，$Z_0 \sim \mathcal{N}(0, I)$，两条支路分别取 $Z_1(\theta) = A_\theta X + \varepsilon$ 和 $Z_1(\theta) = R_\theta(Y)$。从机理上看，$F$ 负责锚定前向物理模型（真值算子 $\theta^\star$ 是 $F$ 的极小值点），而 $G$ 虽然因点估计重建器无法完全复原丢失信息而带有一定偏差，但其在低信噪比区间的灵敏度高达 $\Theta(\sqrt{\rho})$（Theorem 1），因此能作为精准先验，在 $F$ 认为等价的众多候选算子中筛选出重建结果最接近真实干净分布的解。作者在附录 E.7 中还对比了去偏版本 $\tilde{G}(\theta) = D(Q_\theta \| \mathrm{Law}(R_\theta(A_\theta X + \varepsilon)))$，发现效果与默认 $G$ 几乎持平（均值差 $-0.01\text{ dB}$）但计算开销翻倍，验证了 $G$ 的偏差在实践中无害。

**2. 可微即插即用重建：用单步截断反传穿过固定 DPIR 求解器**

为了把重建质量直接回传给前向算子，且避免像 CycleGAN 那样引入可独立补偿误差的逆网络，本文采用固定去噪先验的即插即用半二次分裂算法 DPIR 作为重建器 $R_\theta$。DPIR 在每次迭代中交替执行显式依赖 $A_\theta$ 的数据保真步和固定的预训练去噪器（DRUNet）步，因此 $R_\theta$ 仅通过 $A_\theta$ 依赖待学参数 $\theta$。

直接对 $K=8$ 步迭代全程反向传播需要保存全部去噪器中间激活，显存开销大且梯度容易经多步放大。本文采用截断反向传播策略，仅对最后 $K_{\mathrm{bp}} = 1$ 步（即单步微分 one-step differentiation）保留梯度，将前 $K - K_{\mathrm{bp}}$ 步的状态从计算图分离。这不仅将激活显存从 $O(K)$ 降至 $O(K_{\mathrm{bp}})$（均匀模糊任务峰值显存仅 2.2 GB），而且实验表明，在固定学习率和平衡策略下，增大 $K_{\mathrm{bp}}$ 到 2 或 4 反而会放大重建梯度范数并使估计核变差。此外，为节省开销，前向计算得到的 $R_\theta(Y)$ 在分离梯度后直接复用为干净侧辅助流 $v_X^{\mathrm{aux}}$ 的训练样本，每步更新只需调用一次重建器。

**3. 非对称梯度范数平衡：防止重建支路因迭代放大而主导优化**

测量支路只对 $A_\theta$ 求一次导，而重建支路需要穿过迭代求解器，导致两者的随机梯度 $g_F$ 和 $g_G$ 在训练过程中尺度差异剧烈且随退化核形态变化，固定权重极难调参（小权重削弱收益，大权重在复杂运动模糊上直接发散）。为此，本文引入非对称梯度范数平衡规则来合成更新方向：

$$g_k = g_F + \lambda c_k g_G, \qquad c_k = \min\!\left(1,\; \frac{\|g_F\|_2}{\|g_G\|_2 + \epsilon}\right)$$

当重建梯度范数超过测量梯度时，缩放因子 $c_k$ 将其压缩至与 $\|g_F\|_2$ 同量级；当重建梯度较小时，则保持原尺度而不强行放大。在所有实验中统一设定 $\lambda = 1$，这使得 $c_k \|g_G\|_2 \le \|g_F\|_2$，从而严格保证 $\langle g_F + c_k g_G, g_F \rangle \ge 0$——重建支路永远不会逆着测量匹配梯度方向破坏前向数据拟合，而只在其允许的方向上引导算子向重建友好的解收敛。训练初期由于随机初始化的算子重建极差，还会对 $\lambda$ 施加线性预热（前 $K_{\mathrm{warm}}$ 步从 0 升至 1）。

**4. 显式算子参数化与核中心化：在消除平移歧义的同时保留色差信息**

所有卷积核均通过对无约束张量 $\theta$ 施加 softplus 并归一化来原生保证非负性与和为 1；对于空间变化 PSF，则在规则网格（如 $8\times 8$ 或 $9\times 12$）上参数化局部核，并对任意图像块中心位置做双线性插值。在非配对盲去模糊中，卷积核整体平移不改变观测分布，会引发平移歧义。本文不采用容易受远端残余权重干扰的全局质心惩罚，而是每次更新后基于局部窗口（$w=10$ 像素，迭代 5 次）的均值漂移计算稳健质心：整数位移部分直接对 $\theta$ 做无插值的循环移位，并同步平移 Adam 的一二阶动量缓冲与 EMA 参数；亚像素残差位移则在每次前向传播时以无梯度的双线性平移实时施加，避免插值误差累积。针对多通道色差算子，只从绿色通道估计共享位移并同步应用于 RGB 三通道，从而在不破坏通道间相对色差偏移的前提下消除公共平移歧义。

### 损失函数 / 训练策略
- **教师与辅助速度场**：采用带空间位置条件 $v(z_t, t, \ell)$（盲超分除外）的条件流匹配 U-Net（32 基础通道，倍率 $(1,2,3,4)$，在 $32\times 32$ 分辨率带注意力）；教师流在 $8\times 10^6$ 张图像块上预训练一次后冻结，辅助流直接从对应教师权重初始化，每更新一次算子同步更新一次辅助流。
- **优化器与超参**：统一使用 Adam 优化器，算子学习率 $3\times 10^{-3}$（余弦退火），辅助流学习率 $10^{-4}$，批大小 32，图像块尺寸 $64\times 64$，DPIR 迭代步数 $K=8$、截断步数 $K_{\mathrm{bp}}=1$，$\lambda=1$，算子参数维护 $\beta=0.999$ 的指数移动平均（EMA）用于最终评估。
- **任务配置**：均匀模糊、实测 PSF 场与真实镜头标定的训练预算均为 $4\times 10^6$ 图像块（$K_{\mathrm{warm}}=1/4$）；单图盲超分采用跨尺度块复现协议（$32^2$ 与 $64^2$ 裁剪块分别充当退化与干净集），预算为 $5\times 10^5$（$K_{\mathrm{warm}}=1/2$）。噪声水平 $\sigma$ 在合成任务中固定为已知值（也可通过噪声估计器以 $<1\%$ 误差估计），在真实镜头任务中从相机 RAW 文件标定为 $8\times 10^{-3}$。

## 实验关键数据

### 主实验
下表汇总了本文在空间均匀模糊（FFHQ-256，9 种核均值）、实测色差 PSF 场（Canon EF 24mm f/1.4L USM $8\times 8$ 网格，DPDD 76 张测试图）以及单图盲超分辨率（DIV2KRK $\times 2$，100 张图，经统一高斯先验后处理并用 DPIR 恢复）上的核心定量对比（核误差为对齐后的 MAE $\times 10^{-4}$）。

| 任务与数据集 | 方法 | 核误差 ↓ | PSNR / PSNR-Y ↑ | LPIPS ↓ |
|---|---|---|---|---|
| 均匀模糊（FFHQ-256，9 核均值） | Measurement-only (Meanti et al., 2025) | 2.16 | 31.57 | 0.110 |
| 均匀模糊（FFHQ-256，9 核均值） | **Ours** | **1.56** | **32.02** | **0.106** |
| 均匀模糊（FFHQ-256，9 核均值） | True operator（参考上限） | — | 32.18 | 0.105 |
| 实测色差 PSF 场（DPDD 76 图） | Restormer（监督直接恢复） | — | 28.57 | 0.205 |
| 实测色差 PSF 场（DPDD 76 图） | OmniLens（镜头库监督恢复） | — | 29.06 | 0.203 |
| 实测色差 PSF 场（DPDD 76 图） | Measurement-only | 8.68 | 23.85 | 0.207 |
| 实测色差 PSF 场（DPDD 76 图） | **Ours** | **5.52** | **32.41** | **0.132** |
| 实测色差 PSF 场（DPDD 76 图） | True operator（参考上限） | — | 35.52 | 0.111 |
| 盲超分 $\times 2$（DIV2KRK 100 图） | KernelGAN | 3.42 | 34.22 (Y) / 32.46 | 0.2714 |
| 盲超分 $\times 2$（DIV2KRK 100 图） | DCLS | 6.97 | 33.59 (Y) / 31.84 | 0.3129 |
| 盲超分 $\times 2$（DIV2KRK 100 图） | DIP-DKP | 2.57 | 34.54 (Y) / 32.77 | **0.2599** |
| 盲超分 $\times 2$（DIV2KRK 100 图） | Measurement-only | 2.96 | 33.95 (Y) / 32.20 | 0.2677 |
| 盲超分 $\times 2$（DIV2KRK 100 图） | **Ours** | **2.15** | **34.99 (Y) / 33.21** | **0.2601** |
| 盲超分 $\times 2$（DIV2KRK 100 图） | True operator（参考上限） | — | 35.62 (Y) / 33.81 | 0.2435 |

在真实镜头标定验证中（Panasonic Lumix GX9 + 25mm 镜头，7 张 f/16 衍射模糊图与 8 张 f/5.6 中心锐利裁剪图，学习 $9\times 12$ 网格的 $13\times 13$ RGB 核），本文方法恢复的绿通道平均 MTF50 为 **0.191 cycles/pixel**，与物理衍射理论预测值（0.194）误差在 2% 以内，89% 的局部核落在理论值 20% 范围内；而 Measurement-only 的 MTF50 仅为 0.079（严重过度平滑，仅 26% 达标）。

### 消融实验
下表综合了循环一致性替代干净侧匹配（均值/PSF 场）以及截断反传步数 $K_{\mathrm{bp}}$ 与梯度平衡策略（高斯 $\sigma=1$ 与复杂运动模糊 `mbcomplex`）的关键消融结果。

| 配置 | 关键指标（核误差 ↓ / PSNR ↑） | 说明 |
|---|---|---|
| **Ours（默认：$G$，$K_{\mathrm{bp}}=1$，梯度平衡）** | 均匀均值 `1.56 / 32.02`；PSF 场 `5.52 / 32.41` | 完整模型，显存 2.2 GB（均匀）/ 3.2 GB（PSF） |
| w/o 重建支路（Measurement-only，$\lambda=0$） | 均匀均值 `2.16 / 31.57`；PSF 场 `8.68 / 23.85` | 复杂空间变化 PSF 场严重退化（掉 8.56 dB） |
| 用循环一致性 $\|A_\theta R_\theta(Y)-Y\|^2$ 替代 $G$ | 均匀均值 `9.29 / 30.06`；PSF 场 `10.99 / 32.30` | 核误差暴增 2–11 倍，PSF 场 LPIPS 恶化至 0.186 |
| 去偏重建损失 $\tilde{G}$ 替代 $G$ | 10 项去模糊平均 PSNR `32.04`（vs 默认 `32.06`） | 均值变化仅 $-0.01\text{ dB}$，但计算耗时约翻倍 |
| $K_{\mathrm{bp}} = 2$（保持其余超参不变） | $\sigma=1$: `1.34 / 34.34`；`mbcomplex`: `2.20 / 32.13` | 相对 $K_{\mathrm{bp}}=1$（`0.87 / 34.75`, `1.71 / 32.18`）显存升至 3.4 GB、耗时 1.4× 且核变差 |
| $K_{\mathrm{bp}} = 4$（保持其余超参不变） | $\sigma=1$: `1.56 / 33.96`；`mbcomplex`: `3.76 / 32.28` | 显存升至 5.8 GB、耗时 1.8×，高斯核 PSNR 掉 0.79 dB |
| 固定权重替代梯度平衡（$0.3\times$ 中位 $c_k$） | $\sigma=1$: `1.64 / 34.08`；`mbcomplex`: `3.02 / 31.91` | 权重偏小导致失去大部分重建侧增益 |
| 固定权重替代梯度平衡（$1\times$ 或 $3\times$ 中位 $c_k$） | $\sigma=1$: `1.18 / 34.66`；`mbcomplex`: `17.30 / 13.57` | 复杂运动模糊上直接发散，验证自适应平衡的必要性 |

### 关键发现
- **算子越复杂、衰减越强，重建侧增益越大**：在 9 种均匀模糊上本文闭合了与真实算子间 74% 的 PSNR 差距（0.61 → 0.16 dB，8/9 项提升，$p=0.008$）；而在包含强边缘色差与宽模糊核的实测 $8\times 8$ PSF 场上，纯测量匹配几乎失效（23.85 dB，边缘 PSF 严重过度平滑），引入重建侧后跃升至 32.41 dB，并大幅超过监督网络 Restormer（28.57 dB）和 OmniLens（29.06 dB）。
- **循环一致性不是干净侧匹配的替代品**：用 $\|A_\theta R_\theta(Y)-Y\|^2$ 替代 $G$ 在全部设置上核误差扩大 2–11 倍，原因是循环损失会奖励「连噪声一起复现观测」的欠模糊算子，使去卷积不足、图像残留模糊，而干净侧分布匹配 $G$ 会直接惩罚这种残留模糊。
- **跨求解器泛化与鲁棒性良好**：用 8 步 DPIR 学出的显式算子无需重训，直接换用 4/16 步 DPIR 或 100 步 DiffPIR（如 PSF 场上 DiffPIR 达 30.11 vs 22.74 dB，+7.4 dB）仍保持一致优势；3 个随机种子间 PSNR 标准差不超过 0.08 dB，且对随机弥散与近脉冲初始化均不敏感。
- **噪声误设呈非对称敏感性**：高估噪声 $2\times$ 时训练依然稳健，本文结果仍逼近真实算子上限（差距 0.41 dB）；但低估噪声 $0.5\times$ 会使 DPIR 正则化不足、放大噪声，迫使 $G$ 偏向欠模糊核来抑制噪声，导致核误差上升（但最终恢复 PSNR 仍优于纯测量匹配）。

## 亮点与洞察
- **用低信噪比渐近分析精确解释「前向等价、逆向分叉」现象**：Theorem 1 从 Fisher 信息（$\Theta(\rho^2)$）、重建超额风险（$\Theta(\rho)$）到干净侧 Wasserstein-2 灵敏度（$\Theta(\sqrt{\rho})$）构建了清晰的量级阶梯，直接证明了为什么单靠退化侧分布匹配无法学好宽 PSF，而有偏的干净侧损失反而能充当有效先验。
- **无逆网络的可微 PnP 耦合与非对称梯度锚定**：通过把共享算子直接嵌入固定 DPIR 求解器，避免学习独立逆网络掩盖算子误差；再配合 $c_k = \min(1, \|g_F\|_2/(\|g_G\|_2+\epsilon))$ 与 $\lambda=1$，以极简洁的几何保证 $\langle g_k, g_F \rangle \ge 0$ 解决了跨分支梯度尺度失衡问题，这一非对称锚定技巧可直接迁移到任意「主物理约束 + 辅助可微求解器正则」的双目标优化中。
- **极低采集门槛的真实镜头标定范式**：仅用 15 张非配对自然风景照（通过换光圈、重构图和旋转消除配对与朝向偏差）即可恢复符合衍射物理理论的 $9\times 12$ 空间变化 PSF 场，为无专用标定实验室条件下的计算摄影与显微光学标定提供了极具启发性的实用思路。

## 局限与展望
- **标定阶段计算开销较大**：每次算子更新需额外调用一次迭代重建器并更新干净侧辅助流，使算子学习时间增加 5.7×–6.6×（尽管测试期恢复速度与纯测量匹配完全一致）。未来可探索更轻量的单步近似反演或蒸馏重建器以降低标定耗时。
- **依赖已知或预先标定的高斯噪声水平**：当前框架不联合估计噪声参数，且低估噪声会诱导 $G$ 学出欠模糊的补偿核；同时模型假设加性高斯白噪声，在极低光或强信号相关散粒噪声场景下需要结合泊松-高斯噪声模型或联合噪声估计。
- **空间变化 PSF 缺乏跨位置结构先验与几何畸变建模**：当前将 $8\times 8$ 或 $9\times 12$ 网格中的每个局部核视为完全独立自由参数，未利用相邻视场 PSF 的平滑相关性或径向色差物理模型，且逐块中心化会移除空间几何畸变；引入低维光学基函数或空间平滑正则有望进一步缩小与真实 PSF 场之间残余的 3.1 dB 差距。

## 相关工作与启发
- **vs Measurement-only DDM (Meanti et al., 2025)**：两者共享基于条件流匹配与 IKL 的非配对显式算子学习框架，但 Meanti et al. 仅在退化空间对齐分布；本文补充了重建侧干净匹配、截断反传 DPIR 与非对称梯度平衡，在强衰减与高维空间变化算子上实现了从失效到可用的跃升。
- **vs 显式核 CycleGAN / 循环一致性方法 (Lim et al., 2020; Sanghvi et al., 2022)**：Lim et al. 使用独立逆网络生成重建图像，逆网络容易掩盖糟糕的前向核估计；而直接用循环损失 $\|A_\theta R_\theta(Y)-Y\|^2$ 替代 $G$ 又会偏向欠模糊算子以拟合观测噪声。本文通过固定 PnP 求解器加干净侧分布匹配，同时规避了逆网络补偿与噪声过拟合两大陷阱。
- **vs 单图盲超分与镜头矫正专用方法 (DIP-DKP, KernelGAN, OmniLens)**：专用盲超分方法往往依赖紧凑高斯核先验，镜头矫正网络依赖合成镜头库泛化；本文以完全通用的非配对算子学习目标，在 DIV2KRK 盲超分上以更小误差超越 DIP-DKP（+0.45 dB），在实测镜头 PSF 场上以 32.41 dB 大幅领先 OmniLens（29.06 dB），展示了显式系统级标定的优势。

## 评分
- 新颖性: ⭐⭐⭐⭐⭐ 理论与方法高度统一，首次将可微 PnP 重建侧分布匹配引入非配对显式算子学习，洞见深刻且机制简洁。
- 实验充分度: ⭐⭐⭐⭐⭐ 涵盖 9 种均匀模糊、实测色差 PSF 场、盲超分与 15 张真实镜头照片标定（含衍射 MTF 物理验证），消融与鲁棒性测试极其扎实。
- 写作质量: ⭐⭐⭐⭐⭐ 问题切入精准，理论分析（Theorem 1）与工程直觉衔接顺畅，附录对细节与失败边界交代透明。
- 价值: ⭐⭐⭐⭐⭐ 为无标定硬件与无配对数据下的光学系统标定和盲图像恢复提供了通用、可插拔且性能逼近真值算子的实用范式。

<!-- RELATED:START -->

<div class="related-papers" markdown="1">

## 相关论文

- [\[ICLR 2026\] Flower: A Flow-Matching Solver for Inverse Problems](../../ICLR2026/image_restoration/flower_a_flow-matching_solver_for_inverse_problems.md)
- [\[ICLR 2027\] Livin' on a Prior: Likelihood Score Approximation for Inverse Problems](livin_on_a_prior_likelihood_score_approximation_for_inverse_problems.md)
- [\[ICLR 2027\] LyapuFlow: Controlling Generative Flows with Lyapunov Feedback for Inverse Problems](lyapuflow_controlling_generative_flows_with_lyapunov_feedback_for_inverse_proble.md)
- [\[ICLR 2027\] Getting Your Guidance Weights Right in diffusion and flow-matching posterior sampling](getting_your_guidance_weights_right_in_diffusion_and_flow-matching_posterior_sam.md)
- [\[CVPR 2026\] Edit-aware RAW Reconstruction](../../CVPR2026/image_restoration/edit-aware_raw_reconstruction.md)

</div>

<!-- RELATED:END -->
