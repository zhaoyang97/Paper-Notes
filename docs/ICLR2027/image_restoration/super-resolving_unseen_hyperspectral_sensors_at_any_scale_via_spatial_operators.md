---
title: >-
  [论文解读] Super-Resolving Unseen Hyperspectral Sensors at Any Scale via Spatial Operators
description: >-
  [ICLR 2027][图像恢复][高光谱超分辨率] 本文提出 OmniHSR，放弃直接预测高分辨率光谱值，转而利用跨光谱映射与连续算子场重建预测波段共享的局部空间算子，仅在 31 波段 ARAD 数据集上训练 0.538M 参数即可在 6 个未见传感器与 $\times 2$ 至 $\times 48$ 任意尺度上实现零样本 SOTA，推理速度最高提升 36.5 倍。
tags:
  - "ICLR 2027"
  - "图像恢复"
  - "高光谱超分辨率"
  - "跨传感器泛化"
  - "任意尺度超分辨率"
  - "空间算子"
  - "2D 高斯泼溅"
---

[![在线阅读](https://img.shields.io/badge/%E5%9C%A8%E7%BA%BF%E9%98%85%E8%AF%BB-papernotes.org-1f6feb?style=flat-square&logo=readthedocs&logoColor=white)](https://papernotes.org/ICLR2027/image_restoration/super-resolving_unseen_hyperspectral_sensors_at_any_scale_via_spatial_operators/)  
📖 在 [papernotes.org](https://papernotes.org/ICLR2027/image_restoration/super-resolving_unseen_hyperspectral_sensors_at_any_scale_via_spatial_operators/) 阅读本文：支持目录导航、公式/图表渲染与全站搜索。

# Super-Resolving Unseen Hyperspectral Sensors at Any Scale via Spatial Operators

**会议**: ICLR 2027  
**arXiv**: [2609.39926](https://arxiv.org/abs/2609.39926)  
**OpenReview**: [https://openreview.net/forum?id=7X5bkYR9dA](https://openreview.net/forum?id=7X5bkYR9dA)  
**领域**: 图像恢复  
**关键词**: 高光谱超分辨率, 跨传感器泛化, 任意尺度超分辨率, 空间算子, 2D 高斯泼溅  
**网页版**: [https://papernotes.org/ICLR2027/image_restoration/super-resolving_unseen_hyperspectral_sensors_at_any_scale_via_spatial_operators/](https://papernotes.org/ICLR2027/image_restoration/super-resolving_unseen_hyperspectral_sensors_at_any_scale_via_spatial_operators/)  

## 一句话总结
本文提出 OmniHSR，放弃直接预测高分辨率光谱值，转而利用跨光谱映射与连续算子场重建预测波段共享的局部空间算子，仅在 31 波段 ARAD 数据集上训练 0.538M 参数即可在 6 个未见传感器与 $\times 2$ 至 $\times 48$ 任意尺度上实现零样本 SOTA，推理速度最高提升 36.5 倍。

## 研究背景与动机
高光谱图像（HSI）包含几十到上百个连续光谱波段，但受硬件成像限制往往空间分辨率偏低，因此单图高光谱超分辨率（HSR）一直是遥感与计算成像的重要基础任务。近年来，研究虽已从固定倍率（如 $\times 2, \times 4, \times 8$）演进到基于隐式神经表示或 2D 高斯泼溅的任意尺度方法（如 LIIF、LTE、CiaoSR、SRNO、GaussianSR），但跨传感器部署依然困难重重：不同传感器的波段数量差异极大（从近景 31 波段到星载 145 波段以上），且遥感传感器的公开数据往往只有单景图像，很难为每个新传感器收集足够训练样本。

现有 HSR 网络的根本症结在于输出范式——无论采用哪种骨干网络或上采样解码器，网络最终都直接输出每个波段的光谱数值，其输出通道数与训练传感器的波段数强绑定。面对新传感器时，这些方法要么沿波段轴做滑动窗口推理（导致计算耗时随波段数成倍膨胀，且跨波段域偏移严重），要么必须借助目标域数据从头训练或微调适配器；而在超出训练范围的放大倍率下，直接解码光谱值的网络也极易退化甚至劣于双三次插值。

本文从一个被忽视的物理事实切入：当低分辨率观测由高分辨率图像在各波段上经历相同的空间退化（模糊与下采样）得到时，目标传感器的光谱信息其实已经完整保留在低分辨率观测中，真正决定高分辨率像素如何由邻域像素线性组合的，是所有波段共享的空间几何结构。**核心 idea：让网络不再预测与传感器绑定的光谱值，而是仅预测无波段维度的局部空间算子及其 2D 高斯空间支撑，将其合成为连续算子场并直接作用于新传感器的全部原始波段，从而用一个轻量模型实现零样本跨传感器、任意尺度超分。**

## 方法详解

### 整体框架
OmniHSR 的目标是从任意波段数 $B$ 的低分辨率高光谱图像 $X \in \mathbb{R}^{h \times w \times B}$ 出发，在任意倍率 $s$ 下重建高分辨率图像 $\hat{Y} \in \mathbb{R}^{sh \times sw \times B}$。整个流水线由跨光谱映射（CSM）和连续算子场重建（COFR）两部分衔接：CSM 将输入按波段顺序重采样到固定通道数以提取尺度调制特征，并在每个低分辨率像素处预测一个 2D 高斯原语及其 $5\times 5$ 零和局部空间算子；COFR 则绕过网络直接读取原始 $B$ 个波段，利用抗混叠高斯权重在间距为 $1/s$ 的目标网格上合成连续算子场，并将算子响应叠加到双三次上采样结果上完成重建。

```mermaid
%%{init: {'flowchart': {'rankSpacing': 24, 'nodeSpacing': 28, 'padding': 6, 'wrappingWidth': 400}}}%%
flowchart TD
    A["低分辨率输入 X (h×w×B) + 尺度 s"] --> B["跨光谱映射与尺度调制<br/>按归一化波段序插值至 M=31，ESSAformer 编码 + log₂s 调制"]
    B --> C["波段共享零和局部算子与 2D 高斯原语<br/>逐像素预测 (μ, Σ, α) 与 5×5 零和算子 k"]
    A -->|原始 B 波段与双三次上采样 UsX| D["连续算子场重建与仿射光谱等变性<br/>算子作用于原始 B 波段，抗混叠高斯权重合成并叠加 UsX"]
    C --> D
    D --> E["高分辨率输出 Ŷ (sh×sw×B)"]
```

### 关键设计

**1. 跨光谱映射与尺度调制：消除输入端对波段数与波长先验的依赖**

不同高光谱传感器的波段数量、采样间隔与光谱覆盖范围（如 400–700 nm 可见光到 400–2500 nm 短波红外）各不相同，网络必须接受固定通道输入才能实现单模型通用。CSM 将输入 $X$ 的 $B$ 个波段按波长递增排列，用归一化位置 $(b-1)/(B-1) \in [0,1]$ 表示波段序号，通过无参数的线性插值矩阵将每个像素的光谱重采样到 $M=31$ 个等距参考位置上，得到固定通道的中间表示 $Z$。随后，轻量级 ESSAformer 编码器（通道宽 $C=32$）从 $Z$ 提取空间结构特征，并由两层感知机根据 $\log_2 s$ 生成仿射调制参数进行逐通道缩放与平移。

之所以仅凭波段顺序、无需真实波长值即可跨传感器工作，是因为 $Z$ 的唯一职责是为网络提供估计空间边缘与纹理结构的线索，而非重建光谱本身。由于多波段共享同一套空间结构，将任意波段数压缩到固定参考位不会丢失空间几何信息，且编码器在多尺度推理时只需前向运行一次。

**2. 波段共享零和局部算子与 2D 高斯原语：用空间组合系数替代光谱值预测**

直接预测光谱值迫使网络记忆训练传感器的光谱分布，一旦切换到未见波段就会产生严重色偏或光谱失真。基于「波段共享算子先验」——同一传感器各波段经历相同的空间退化，高分辨率像素可由局部邻域低分辨率像素按波段共享的权重线性组合逼近——CSM 在每个低分辨率像素 $q_n$ 处不输出光谱，而是预测一个 2D 高斯原语（中心 $\mu_n$、各向异性协方差 $\Sigma_n$、不透明度 $\alpha_n$）以及一个 $5\times 5$ 的局部空间算子 $\mathbf{k}_n \in \mathbb{R}^{25}$。

为了在双三次插值基础上学习纯细节残差，预测头对每个 $5\times 5$ 算子减去自身均值，严格强制其满足零和约束：

$$\sum_{q \in \mathcal{N}_n} k_{n,q} = 0$$

其中 $\mathcal{N}_n$ 是以 $q_n$ 为中心的 $5\times 5$ 低分辨率邻域。零和约束保证了该算子叠加到权重和为 1 的双三次插值核上后，总组合权重依然恒为 1（满足插值核的单位分解性质），平坦区域不会发生亮度漂移；同时，输出头在初始化时权重与偏置置零，使网络从无损的双三次插值平滑起步。各向异性高斯支撑则允许原语沿边缘方向拉长，精准刻画亚像素边界。

**3. 连续算子场重建与仿射光谱等变性：任意尺度采样与无损保留目标光谱**

局部算子定义在低分辨率网格上，若仅在低分辨率端滤波后再做双三次上采样，会丢失亚像素级高频锐度。COFR 将离散的 $hw$ 个原语合成为定义在整个连续图像平面上的算子场：在间距为 $1/s$ 的任意目标网格位置 $p$，先以包含解析抗混叠下界 $\sigma_{\mathrm{eff}} = \sqrt{\sigma^2 + (0.5/s)^2}$ 的各向异性高斯响应计算归一化权重 $\omega_n(p)$，再将邻近原语的算子加权混合为位置 $p$ 的连续算子 $A_s(p,q) = \sum_{n:q\in\mathcal{N}_n} \omega_n(p) k_{n,q}$。实际计算时可交换求和次序：先用零和算子直接作用于原始 $B$ 波段输入得到像素差残差 $\mathbf{r}_n = \sum_{q\in\mathcal{N}_n} k_{n,q}[\mathbf{x}(q) - \mathbf{x}(q_n)]$，再以 $\omega_n(p)$ 泼溅到目标网格并叠加双三次上采样结果：

$$\hat{Y} = W_s X, \qquad W_s = U_s + R_{Z,s} K_{Z,s}, \qquad W_s \mathbf{1} = \mathbf{1}$$

这一线性算子形式带来两项关键优势。首先，对于给定算子 $W_s$，重建过程与任意逐像素仿射光谱变换（如波段子采样、相邻波段合并、逐波段增益与偏置）严格可交换，即 $W_s(XP^\top + \mathbf{1}\mathbf{c}^\top) = (W_s X)P^\top + \mathbf{1}\mathbf{c}^\top$，这意味着新传感器的辐射定标和波段定义几乎不干扰重建精度。其次，整个前向过程中唯一随波段数 $B$ 增长的步骤只是稀疏矩阵乘 $W_s X$，复杂度仅与 $B$ 呈线性关系，彻底摆脱了基线方法在多波段传感器上必须多次滑动窗口前向推理的开销。

### 损失函数 / 训练策略
模型仅在 31 波段 ARAD 数据集的 900 张训练图上训练 2000 个 epoch，总参数量仅 0.538M（明显小于基线的 2.03M–6.97M）。训练采用 Adam 优化器，batch size 为 2，裁剪 $256\times 256$ 图块，放大倍率 $s$ 在 $[1.5, 8]$ 内均匀采样；初始学习率 $2\times 10^{-4}$，分别在第 600、1200、1600 epoch 减半，单卡 RTX 4090D 完成训练。

总损失函数由四项组成：主项为逐像素逐波段的 Charbonnier 重建损失 $\sqrt{(\hat{Y}-Y)^2 + 10^{-6}}$，辅以权重 0.1 的退化一致性损失（将 $\hat{Y}$ 经抗混叠双三次下采样后与 $X$ 计算 Charbonnier 损失）、权重 0.1 的光谱角（SAM）损失，以及权重 0.05 的光谱曲率损失（沿波段轴二阶差分的平均绝对误差）。

## 实验关键数据

### 主实验
所有模型仅在 31 波段 ARAD 上训练 2000 epoch，未见传感器（CAVE、Harvard、Pavia U、Pavia C、Chikusei、Botswana，覆盖 31–145 波段及 363–2500 nm 光谱范围）完全零样本测试；基线在超过 31 波段的传感器上采用 31 波段滑动窗口推理。下表汇总了表 1 中 12 个尺度（涵盖训练内整数、小数及 $\times 12$–$\times 48$ 外推）的代表倍率 PSNR（dB）与平均推理耗时，以及表 4 中全部 7 个数据集在 $\times 4$ 下的零样本对比。

| 数据集（波段数） | 指标 / 倍率 | 双三次插值 | 最强基线（SRNO / LTE） | OmniHSR（本文） | 提升 |
|---|---|---|---|---|---|
| ARAD (31，域内) | PSNR @ $\times 2$ / $\times 4$ / $\times 8$ | 44.04 / 37.50 / 33.37 | 45.58 / 38.49 / 33.92 | **48.41 / 40.33 / 35.24** | +2.83 / +1.84 / +1.32 dB |
| ARAD (31，域内) | PSNR @ $\times 16$ / $\times 48$（外推） | 30.50 / 27.05 | 30.67 / 26.87 | **31.71 / 27.42** | +1.04 / +0.55 dB |
| Pavia U (103，未见) | PSNR @ $\times 2$ / $\times 4$ / $\times 8$ | 32.64 / 28.13 / 25.04 | 33.24 / 28.44 / 25.19 | **34.29 / 28.94 / 25.62** | +1.05 / +0.50 / +0.43 dB |
| Pavia U (103，未见) | PSNR @ $\times 16$ / $\times 48$（外推） | 22.93 / 21.54 | 22.91 / 21.47 | **23.12 / 21.57** | +0.21 / +0.10 dB |
| Chikusei (128，未见) | PSNR @ $\times 2$ / $\times 4$ / $\times 8$ | 33.04 / 27.60 / 24.50 | 33.81 / 27.96 / 24.62 | **35.44 / 28.95 / 25.20** | +1.63 / +0.99 / +0.58 dB |
| Chikusei (128，未见) | PSNR @ $\times 16$ / $\times 48$（外推） | 22.53 / 20.66 | 22.57 / 20.58 | **22.93 / 20.67** | +0.36 / +0.09 dB |
| 7 数据集汇总 ($\times 4$) | CAVE (31) PSNR / SAM | 34.88 / 3.12° | 35.59 / 2.93° | **37.66 / 2.53°** | +2.07 dB / -0.40° |
| 7 数据集汇总 ($\times 4$) | Harvard (31) PSNR / SAM | 43.09 / 2.38° | 43.53 / 2.41° | **44.85 / 2.28°** | +1.32 dB / -0.13° |
| 7 数据集汇总 ($\times 4$) | Pavia C (102) PSNR / SAM | 30.05 / 6.39° | 30.43 / 6.19° | **31.11 / 5.97°** | +0.68 dB / -0.22° |
| 7 数据集汇总 ($\times 4$) | Botswana (145) PSNR / SAM | 53.07 / 2.38° | 52.94 / 2.44° | **53.26 / 2.34°** | +0.32 dB / -0.10° |

在 Pavia U 与 Chikusei 的全部 12 个倍率上，OmniHSR 相比最强基线平均提升 **0.55 dB**；在 145 波段的 Botswana 上（$\times 16$，NVIDIA A40），OmniHSR 耗时 135.1 ms，相比 CiaoSR（4934.4 ms）提速 **36.5×**，相比 SRNO（1142.5 ms）提速 **8.5×**。即便允许基线在 Pavia U 和 Chikusei 目标场景上从头训练或微调双层 $1\times 1$ 波段适配器，零样本 OmniHSR 在 $\times 3.5$ 至 $\times 16$ 的 7 个倍率上平均仍高出最强适配基线 0.21 dB（Pavia U）和 0.60 dB（Chikusei）。

### 消融实验
下表对应原文表 3（$\times 4$，时间与显存在 Chikusei 上测量），逐项检验核心输出范式与模块设计的贡献：

| 配置 | Pavia U PSNR / SAM | Chikusei PSNR / SAM | 耗时 (ms) | 显存 (MiB) | 说明 |
|---|---|---|---|---|---|
| OmniHSR（完整模型） | **28.94 / 4.70°** | **28.95 / 3.38°** | 32.2 | 716 | 完整算子场重建框架 |
| w/o raw bands | 28.92 / 4.75° | 28.79 / 3.62° | 13.9 | 651 | 算子作用于重采样的 31 波段而非原始波段，Chikusei 降 0.16 dB |
| w/o zero-sum | 28.82 / 4.89° | 28.68 / 3.55° | 16.4 | 524 | 取消零和约束，两数据集分别降 0.12 / 0.27 dB |
| w/o COFR | 28.41 / 5.09° | 27.86 / 3.89° | 14.2 | 344 | 仅在低分网格滤波后双三次上采样，大幅下降 0.53 / 1.09 dB |
| Spectral values | 27.84 / 6.86° | 25.31 / 8.59° | 14.8 | 441 | 同骨干改为直接输出光谱值，在两传感器上均劣于双三次插值 |
| Bicubic | 28.13 / 5.16° | 27.60 / 3.95° | – | – | 双三次插值基线 |

### 关键发现
- **输出范式是跨传感器成败的决定性因素**：在完全相同的骨干和训练配方下，把输出从空间算子换成直接光谱值后，Pavia U 暴跌 1.10 dB、Chikusei 暴跌 3.64 dB，甚至比双三次插值低 2.29 dB；连续算子场重建（COFR）是第二大贡献项，去掉后在 Chikusei 上损失 1.09 dB。
- **极端尺度外推不崩溃**：所有 6 个基线在 ARAD（$\ge \times 36$）、Chikusei（$\ge \times 24$）和 Pavia U（$\ge \times 12$）上都会跌破双三次插值，而 OmniHSR 得益于零和残差算子与连续高斯场，在所有 12 个倍率下始终优于双三次插值。
- **参考波段数与窗口尺寸鲁棒且支持双向迁移**：参考位置数 $M \ge 8$ 时性能波动不超过 0.1 dB，窗口从 $5\times 5$ 增至 $7\times 7$ 仅差 0.04 dB；将训练集从 31 波段 ARAD 换成 128 波段 Chikusei 后，同样能零样本反向迁移到 31 波段近景数据集。
- **强噪声下存在权衡**：附录测试时退化实验显示，当输入叠加较大高斯噪声（$\sigma = 0.03$）时，基于局部像素线性组合的 OmniHSR 抑制噪声的能力弱于直接解码光谱值的基线，PSNR 会低于最优基线。

## 亮点与洞察
- **「保留观测光谱、只学空间组合」的范式转换**：传统 HSR 网络把大量容量消耗在记忆特定传感器的光谱先验上，反而成了跨传感器泛化的枷锁。OmniHSR 将学习目标收束到无波段维度的零和空间算子，用 0.538M 参数就击败了参数量大 4–13 倍的基线，直击问题本质。
- **连续高斯场与动态滤波的优雅融合**：以往动态滤波（如 KPN、DKN）绑定在固定网格，而 2D 高斯泼溅超分（GaussianSR 等）仍输出固定通道的颜色/光谱值。本文让每个各向异性高斯原语携带一个 $5\times 5$ 零和算子而非像素值，同时获得了连续任意尺度渲染能力、边缘自适应拉长特性以及精确的仿射光谱等变性。
- **可迁移至其他多通道物理成像任务**：只要多通道信号共享空间几何退化（如多光谱遥感、多波段天文观测、多通道显微成像或物理场多变量超分），都可以复用「通道重采样编码 → 共享零和空间算子预测 → 连续场作用于原始通道」这一框架，实现零样本跨仪器迁移。

## 局限与展望
- **波段一致退化假设**：波段共享算子前提是所有波段具有相同的空间模糊核与配准精度；当不同波段存在明显色差模糊或波段间微配准偏移时，单一共享算子会受限，未来需要引入轻量级波段调制算子。
- **合成退化与噪声鲁棒性不足**：本文全部训练与主测试输入均由抗混叠双三次下采样合成，尚未在真实退化高光谱图像上验证；附录也暴露出在强加性噪声（$\sigma=0.03$）下，纯空间线性组合无法像特征解码器那样强力去噪，可考虑在前端结合盲去噪或噪声感知算子正则化。
- **高倍率下的显存与带宽开销**：虽然在 145 波段下推理比滑动窗口基线快 8–36 倍，但随着倍率增至 $\times 16$ 及以上，将 $B$ 波段残差泼溅到高分网格的显存开销（如 Botswana $\times 16$ 占 927 MiB）仍随输出像素数与波段数增长，底层自定义 CUDA 融合算子可进一步降低显存峰值。

## 相关工作与启发
- **vs SRNO / CiaoSR / LIIF（隐式坐标查询任意尺度超分）**：这些方法在每个查询坐标处从特征直接解码固定通道数的光谱值，跨传感器必须滑动窗口运行多次或微调适配器，且外推倍率易退化；OmniHSR 仅预测波段共享算子并单次前向作用于全部原始波段，零样本精度与推理速度全面占优。
- **vs GaussianSR / ContinuousSR（2D 高斯泼溅任意尺度超分）**：两者都利用各向异性 2D 高斯实现连续空间表示，但 GaussianSR 仍由原语携带固定通道的光谱/RGB 值，无法跨波段数迁移；OmniHSR 让高斯原语携带零和空间算子，彻底解耦通道维度并显著压缩模型参数量（0.538M vs 6.97M）。
- **vs DKN / KPN（动态核预测网络）**：动态滤波同样通过预测局部核对输入加权组合，但通常限定在固定网格且多通道需逐通道独立处理；OmniHSR 借助波段共享先验与 COFR 连续算子场，将零和动态滤波推广到了任意尺度与任意波段数。

## 评分
- 新颖性: ⭐⭐⭐⭐⭐ 将波段共享空间算子与 2D 高斯连续场结合，从输出范式层面优雅解决了跨传感器与任意尺度两大难题。
- 实验充分度: ⭐⭐⭐⭐⭐ 覆盖 7 个数据集、6 种传感器、12 个倍率（至 $\times 48$），含目标域训练/适配对比、无网络先验验证、波段重定义等变性测试及多类退化分析，非常扎实。
- 写作质量: ⭐⭐⭐⭐⭐ 动机清晰、数学推导简洁自洽、实验对照严谨，几乎没有冗余表述。
- 价值: ⭐⭐⭐⭐⭐ 仅 0.538M 参数即可零样本通用且提速高达 36.5 倍，对遥感与通用高光谱成像的实际部署具有很强的启发与实用价值。

<!-- RELATED:START -->

<div class="related-papers" markdown="1">

## 相关论文

- [\[CVPR 2026\] Enhancing Unregistered Hyperspectral Image Super-Resolution via Unmixing-based Abundance Fusion Learning](../../CVPR2026/image_restoration/enhancing_unregistered_hyperspectral_image_super-resolution_via_unmixing-based_a.md)
- [\[ECCV 2026\] Fidelity- and Perception-Aware Local Implicit Attention for Arbitrary-Scale Image Super-Resolution](../../ECCV2026/image_restoration/fidelity-_and_perception-aware_local_implicit_attention_for_arbitrary-scale_imag.md)
- [\[ECCV 2024\] Seeing the Unseen: A Frequency Prompt Guided Transformer for Image Restoration](../../ECCV2024/image_restoration/seeing_the_unseen_a_frequency_prompt_guided_transformer_for_image_restoration.md)
- [\[CVPR 2025\] Complexity Experts are Task-Discriminative Learners for Any Image Restoration](../../CVPR2025/image_restoration/complexity_experts_are_task-discriminative_learners_for_any_image_restoration.md)
- [\[CVPR 2026\] VoDaSuRe: A Large-Scale Dataset Revealing Domain Shift in Volumetric Super-Resolution](../../CVPR2026/image_restoration/vodasure_a_large-scale_dataset_revealing_domain_shift_in_volumetric_super-resolu.md)

</div>

<!-- RELATED:END -->
