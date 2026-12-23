---
title: >-
  [论文解读] Gaussian Stippling: Efficient Sorting-Free 3D Gaussian Rendering through Hybrid Sampling and Spatiotemporal Reconstruction
description: >-
  [ICLR 2027][重建与渲染][3D 高斯泼溅] 本文提出无需修改已有 3DGS 资产的免排序渲染与重建框架 Gaussian Stippling，通过代价感知的混合随机采样将 1080p 渲染吞吐量提升至标准 3DGS 的 7.2–9.2 倍，再结合轻量级高斯感知时空网络抑制低采样噪声，在 1-spp 下实现 2.3–2.7 倍端到端加速与移动端 73.2 FPS 交互渲染。
tags:
  - "ICLR 2027"
  - "重建与渲染"
  - "3D 高斯泼溅"
  - "免排序渲染"
  - "随机透明度"
  - "时空神经重建"
  - "移动端渲染"
---

[![在线阅读](https://img.shields.io/badge/%E5%9C%A8%E7%BA%BF%E9%98%85%E8%AF%BB-papernotes.org-1f6feb?style=flat-square&logo=readthedocs&logoColor=white)](https://papernotes.org/ICLR2027/3d_reconstruction/gaussian_stippling_efficient_sorting-free_3d_gaussian_rendering_through_hybrid_s/)  
📖 在 [papernotes.org](https://papernotes.org/ICLR2027/3d_reconstruction/gaussian_stippling_efficient_sorting-free_3d_gaussian_rendering_through_hybrid_s/) 阅读本文：支持目录导航、公式/图表渲染与全站搜索。

# Gaussian Stippling: Efficient Sorting-Free 3D Gaussian Rendering through Hybrid Sampling and Spatiotemporal Reconstruction

**会议**: ICLR 2027  
**arXiv**: [2609.38488](https://arxiv.org/abs/2609.38488)  
**OpenReview**: [https://openreview.net/forum?id=QeRq8zo3fu](https://openreview.net/forum?id=QeRq8zo3fu)  
**领域**: 重建与渲染  
**关键词**: 3D 高斯泼溅, 免排序渲染, 随机透明度, 时空神经重建, 移动端渲染  
**网页版**: [https://papernotes.org/ICLR2027/3d_reconstruction/gaussian_stippling_efficient_sorting-free_3d_gaussian_rendering_through_hybrid_s/](https://papernotes.org/ICLR2027/3d_reconstruction/gaussian_stippling_efficient_sorting-free_3d_gaussian_rendering_through_hybrid_s/)  

## 一句话总结
本文提出无需修改已有 3DGS 资产的免排序渲染与重建框架 Gaussian Stippling，通过代价感知的混合随机采样将 1080p 渲染吞吐量提升至标准 3DGS 的 7.2–9.2 倍，再结合轻量级高斯感知时空网络抑制低采样噪声，在 1-spp 下实现 2.3–2.7 倍端到端加速与移动端 73.2 FPS 交互渲染。

## 研究背景与动机
3D 高斯泼溅（3DGS）凭借显式高斯基元的高效光栅化实现了实时新视角合成，但它在渲染重叠基元时必须执行视角相关的深度排序与有序 alpha 混合。随着场景基元规模扩大或部署到算力受限的移动设备，排序与有序合成迅速成为吞吐量瓶颈。近期不少加速工作通过重构渲染范式（如加权和 OIT、深度剥离、MobileGS）或压缩重训练基元表示来绕过排序，但它们普遍需要修改高斯表示或重新优化场景，难以直接复用于现有的海量未修改 3DGS 资产。

随机透明度（Stochastic Transparency）提供了一种不改动 3DGS 资产的免排序路径：它把连续高斯泼溅转化为离散的不透明可见性采样点（本文称为 stipples），直接借由硬件深度测试完成无偏蒙特卡洛估计。然而，现有的两类随机采样实现——片元级采样（StochasticSplats）与基元级采样（Gaussian Point Splatting）——存在截然不同的开销区段：片元级在投影面积大时受益于硬件光栅化，但覆盖范围扩大后受限于 quad overdraw；基元级省去了片元光栅化，对小基元极快，但其生成采样点数量随不透明度和投影面积增长而暴涨。更棘手的是，单靠加速采样远不足以实用：低采样率（如 1 spp）会带来剧烈的空间噪点、遮挡边界抖动与时间闪烁，而提高采样数又会吞噬免排序带来的速度红利。

本文同时从采样与重建两端切入：既然两类采样流具有互补的效率区段，就可以在渲染前按基元属性动态分流，并用统一深度测试合并；既然每个可见采样点都直接绑定源高斯基元，就能在颜色之外免费附带局部几何与不透明度线索，并借助历史帧前向重投影补足低采样信息。**核心 idea：构建「代价感知混合高斯点画 + 高斯感知时空神经重建」两阶段管线，在不修改任何 3DGS 资产的前提下，自适应融合基元级与片元级随机可见性采样，并利用当前帧与前向重投影历史帧的 10 通道高斯局部描述符实时重建高质量图像。**

## 方法详解

### 整体框架
给定固定的已训练 3DGS 场景与当前帧相机位姿，方法分为渲染采样与神经重建两个阶段。第一阶段先用代价感知路由函数将每个高斯基元分流至片元级或基元级随机采样流，两路生成的离散不透明候选点通过共享硬件深度测试竞争选出最近样本，构成当前帧的稀疏点画观测；第二阶段为每个命中像素附带 10 通道高斯局部描述符，将当前帧观测与前向重投影而来的 $K=3$ 个历史帧观测拼接为 40 通道特征图，送入轻量级双分支 U-Net 重建最终 RGB 图像。

```mermaid
%%{init: {'flowchart': {'rankSpacing': 24, 'nodeSpacing': 28, 'padding': 6, 'wrappingWidth': 400}}}%%
flowchart TD
    A["固定 3DGS 资产 + 当前相机位姿"] --> B["代价感知混合路由<br/>按不透明度 o 与投影面积 A 分流"]
    B -->|S(o,A) > 0| C["双流随机点画生成与共享深度合并<br/>片元级流（大投影） / 基元级流（小投影）"]
    B -->|S(o,A) <= 0| C
    C --> D["高斯局部描述符与前向时序重投影<br/>10 通道属性 + K=3 历史帧前向最近邻重投影"]
    D --> E["轻量级双分支时空重建网络<br/>逐像素 MLP 旁路 + 无归一化 U-Net"]
    E --> F["重建 RGB 图像<br/>（移动端可选时序累积）"]
```

### 关键设计

**1. 代价感知混合路由：按不透明度与投影面积动态选择更快采样流**

单一随机采样流在真实场景中总会出现性能退化：大面积高斯基元会让基元级采样生成海量点，而大量微小基元会让片元级光栅化陷入 quad overdraw 瓶颈。本文用高斯基元投影 2D 协方差的一倍标准差椭圆面积 $A = \pi \sqrt{|\boldsymbol{\Sigma}|}$ 刻画屏幕覆盖范围，并在合成基准上测量不同不透明度 $o$ 与面积 $A$ 下的两路耗时比 $\ln(t_{\mathrm{primitive}} / t_{\mathrm{fragment}})$，通过最小二乘拟合出一个仅含 4 个参数的路由判别函数：

$$S(o, A) = \beta_0 + \beta_1 \log_2 A + \beta_2 o + \beta_3 o \log_2 A$$

当 $S(o, A) > 0$ 时将该基元路由至片元级采样流，否则送入基元级采样流。合成实验表明，在层数 $L \in \{1, \dots, 8\}$ 变化时，两路耗时相等的分界曲线（$S(o, A)=0$）几乎完全重合，说明层间遮挡和深度复杂度对两路相对开销影响极小，因此一套统一路由规则即可泛化到不同复杂度的场景。

**2. 双流随机点画生成与共享深度合并：无偏融合两路可见性候选**

两个采样流分别复用了各自最优的随机采样构造，但统一输出离散不透明的可见性候选点。片元级流遵循 StochasticSplats，在有限投影支撑域 $\Omega$ 内光栅化片元，并以截断后的有效概率 $\alpha_F^{\mathrm{eff}}(\mathbf{x}) = \alpha(\mathbf{x})\mathbf{1}_{\{\mathbf{x}\in\Omega\}}\mathbf{1}_{\{\alpha(\mathbf{x})>\tau_F\}}$ 执行伯努利接受判断。基元级流遵循 Gaussian Point Splatting，将单基元采样建模为不透明度校正的非齐次泊松点过程：先从 $\operatorname{Poisson}(\lambda)$（其中 $\lambda = 2A\operatorname{Li}_2(o)$）抽取采样点数，再用基于反双对数函数 $\operatorname{Li}_2^{-1}$ 的校正 Box–Muller 变换与协方差 Cholesky 分解生成屏幕坐标。相比原版 GPS 预分配固定数组（总点数上限 $2.5 \times 10^8$，近距离视角易触发强制剔除导致渲染崩溃），本文改用前缀和二分查找定位基元 ID，消除了硬性显存上限且实测延迟开销可忽略。

由于每个基元仅分配到其中一路，且两路都以独立伯努利接受产生不透明候选点，所有候选点最终直接进入同一个硬件深度测试，取深度最小的候选基元作为该像素的命中样本。在两路有效 alpha 函数与支撑域一致的理想条件下，该合并过程构成标准有序 alpha 混合的无偏估计器（需注意无偏性仅针对随机渲染阶段，不延伸至后续神经网络重建）。

**3. 高斯局部描述符与前向时序重投影：用几何属性和历史帧补足低采样信息**

在 1 spp 下仅靠带噪 RGB 难以区分采样随机波动与真实几何边界，且由于相邻帧同一像素命中的高斯基元可能完全不同，传统基于稳定表面运动矢量的反向重投影会产生明显的结构化伪影。本文利用「命中样本即指向唯一高斯基元」的特性，为每次观测提取 10 通道高斯局部描述符：

$$s_t(\mathbf{x}) = \left[\mathbf{c}(\mathbf{x}), \alpha(\mathbf{x}), \delta^2(\mathbf{x}), o, \mathbf{q}, z^{-1}\right]$$

其中包括 RGB 颜色 $\mathbf{c}$、有效 alpha 值 $\alpha$、像素到投影中心的平方马氏距离 $\delta^2(\mathbf{x}) = (\mathbf{x}-\boldsymbol{\mu})^\top \boldsymbol{\Sigma}^{-1}(\mathbf{x}-\boldsymbol{\mu})$、基元基础不透明度 $o$、2D 投影协方差矩阵的三个独立分量 $\mathbf{q}=(\Sigma_{0,0},\Sigma_{0,1},\Sigma_{1,1})^\top$ 以及逆深度 $z^{-1}$。不透明度与马氏距离帮助网络区分随机丢点与基元边缘，协方差与逆深度则提供各向异性与遮挡关系线索。当每帧采样 $M$ spp 时，对 $M$ 次独立观测的描述符按通道求平均，得到固定维度的观测图 $\mathcal{O}_t^M$。

在时序对齐上，本文将前 $K=3$ 帧的观测图通过**前向最近邻重投影**映射至当前视角，与当前帧拼接为 $(K+1)\times 10 = 40$ 通道输入。之所以选用前向最近邻而非反向重投影或双线性插值，是因为反向采样在随机可见性下容易拉出结构伪影，而双线性插值会把分属不同高斯基元的描述符混在一起破坏物理语义；前向最近邻虽会留下少量空洞，却能保持离散观测的纯净性，空洞则交由后续网络填补。

**4. 轻量级双分支时空重建网络：分辨率相关而与基元数解耦**

重建网络采用无归一化层的全卷积架构，由一条逐像素 $1\times 1$ 卷积 MLP 旁路与一条多尺度 U-Net 主干并联组成，最后经融合头直接回归 RGB 颜色（不做残差相加）。U-Net 使用 $2\times 2$ 最大池化下采样、最近邻上采样和拼接跳跃连接。为覆盖速度优先与画质优先两种需求，论文设计了两个规格：紧凑版 Ours-S 仅含 3 级下采样、恒定 16 通道、共 14 层卷积和 34,179 个参数（FP16 权重仅 0.0648 MiB），在 1080p 下 TensorRT 推理仅需 1.78 ms；大容量版 Ours-L 采用 4 级下采样、通道宽度 64–256、3.88M 参数（FP16 7.397 MiB），1080p 推理耗时 11.31 ms。

这一设计的关键优势在于重建计算量完全取决于屏幕分辨率和网络规模，与场景中 3D 高斯基元数量无关。在移动端交互部署时，GPU（Vulkan）渲染当前帧的同时，NPU 以 FP16 并行推理重建网络，并在重建结果之后叠加一层带深度竞争的轻量前向时序累积（静止相机上限 $N_t=12$，运动时 $N_t=2$）进一步稳固画面。

### 损失函数 / 训练策略
重建网络在原始训练集视角上以真实图像 $I_t^{\mathrm{GT}}$ 监督训练，损失函数结合 Charbonnier 重建损失与一阶空间梯度 $L_1$ 损失，以兼顾像素精度与边缘锐度：

$$\mathcal{L} = \mathcal{L}_{\mathrm{char}} + \lambda_{\mathrm{grad}} \mathcal{L}_{\mathrm{grad}}$$

其中 $\mathcal{L}_{\mathrm{char}}$ 对像素欧氏误差加平滑项 $\epsilon$ 开方，$\mathcal{L}_{\mathrm{grad}}$ 约束水平与垂直方向的一阶差分一致。训练时在相邻数据集视角之间至少插入 $K=3$ 个插值相机视角（相邻位移 $\le 0.05$ 场景单位、旋转 $\le 3^\circ$），这些插值视角仅由固定 3DGS 渲染作为历史输入，不施加真值监督。单场景网络使用 AdamW 训练 2,000 个 epoch，每轮每张训练图随机采 7 个 $256\times 256$ 裁片，前 100 epoch 线性预热，随后余弦退火从 $1\times 10^{-4}$ 降至 $5\times 10^{-6}$。跨场景泛化模型使用相同的 Ours-S 结构与损失在多源场景联合训练后直接零样本部署到未见场景。

## 实验关键数据

### 主实验
表 1 在 Mip-NeRF 360（不含 Flower 与 Treehill）、Tanks & Temples 和 Deep Blending 共 11 个场景上比较渲染质量（训练分辨率下相对真值）与 1080p 吞吐量（FPS）。前三行为纯渲染器吞吐量，其余包含重建网络开销。

| 方法 | Mip-NeRF360 PSNR / SSIM / LPIPS / FPS | Tanks & Temples PSNR / SSIM / LPIPS / FPS | Deep Blending PSNR / SSIM / LPIPS / FPS |
|------|----------------------------------------|-------------------------------------------|-----------------------------------------|
| StochasticSplats (1-spp) | 17.29 / 0.2427 / 0.8942 / 664.95 | 13.30 / 0.1754 / 0.9961 / 843.08 | 21.61 / 0.3562 / 0.8063 / 556.03 |
| Gaussian Point Splatting (1-spp) | 17.28 / 0.2413 / 0.8947 / 620.56 | 13.30 / 0.1749 / 0.9961 / 440.99 | 21.60 / 0.3559 / 0.8065 / 438.95 |
| Ours (1-spp, 纯渲染) | 17.28 / 0.2407 / 0.8947 / **880.07** | 13.29 / 0.1738 / 0.9965 / **1001.78** | 21.61 / 0.3559 / 0.8065 / **1024.15** |
| 3DGS | 28.90 / 0.8708 / 0.1856 / 122.18 | 23.39 / 0.8421 / 0.1837 / 113.19 | 29.52 / 0.9038 / 0.2459 / 111.18 |
| MobileGS† | 28.20 / 0.8570 / 0.2103 / 234.97 | -* | **30.07** / 0.9109 / 0.2486 / 292.26 |
| MiniSplatting + Ours (1-spp + S) | 26.92 / 0.8055 / 0.2607 / **345.31** | 22.31 / 0.7723 / 0.2830 / **343.51** | 29.48 / 0.8983 / 0.2703 / **344.11** |
| Ours (1-spp + S) | 27.72 / 0.8120 / 0.1949 / 283.17 | 22.72 / 0.7780 / 0.2075 / 305.32 | 29.33 / 0.8952 / 0.1895 / 301.10 |
| Ours (4-spp + S) | 28.23 / 0.8344 / 0.2321 / 159.59 | 22.98 / 0.7904 / 0.2656 / 173.77 | 29.48 / 0.8999 / 0.2591 / 160.01 |
| Ours (16-spp + L) | **29.08** / 0.8606 / **0.1561** / 40.43 | **23.68** / 0.8252 / **0.1570** / 40.36 | 29.70 / 0.9065 / **0.1735** / 38.05 |

*注：\* MobileGS 在 Tanks & Temples 上优化出现 NaN；† MobileGS 的 FPS 计入了其视角相关 MLP（TensorRT）与光栅化总耗时。*

在跨场景零样本评测（表 3，5 个未见 DL3DV 场景）中，在源场景训练好的单个 Ours-S（1-spp）取得平均 **21.53 dB**（353.43 FPS），显著优于同速甚至更慢的 4-spp StochasticSplats（17.63 dB / 353.32 FPS）与 4-spp GPS（17.66 dB / 282.91 FPS），距标准 3DGS（22.29 dB）仅差 0.76 dB。在移动端实测中（表 4，vivo X300 Pro / 天玑 9500，540p），Ours (1-spp + S) 借助 Vulkan 与 NPU FP16 推理达到平均 **73.2 FPS**，约为 3DGS-GL（7.15 FPS）的 10.2 倍，也高于 SortfreeGS（38.2 FPS）与 MobileGS（30.4 FPS）。

### 消融实验
表 2 在 Bonsai、Counter、Train 三个代表性场景上以 1-spp Ours-S 评估历史帧与高斯局部描述符的贡献（PSNR 相对标准 3DGS 目标计算）：

| 配置 | Bonsai | Counter | Train | 平均 PSNR (dB) | 说明 |
|------|--------|---------|-------|----------------|------|
| Full descriptor | 30.749 | 28.263 | 21.450 | **26.820** | 完整 10 通道描述符 + 3 历史帧 |
| RGB only | 30.376 | 28.093 | 21.117 | 26.529 | 仅保留颜色通道，平均下降 0.291 dB |
| w/o conic | 30.653 | 28.197 | 21.373 | 26.741 | 去掉投影 2D 协方差，单项降幅最大（-0.079 dB） |
| w/o alpha / opacity / $d_M^2$ / inv. depth | 30.710–30.758 | 28.249–28.263 | 21.421–21.453 | 26.808–26.811 | 单独去除任一项影响较小，存在一定信息冗余 |
| w/ 1 history frame | 30.398 | 28.105 | 21.351 | 26.618 | 仅用 1 帧历史，下降 0.202 dB |
| w/o history | 29.999 | 27.883 | 21.160 | 26.347 | 去掉全部历史帧，掉点最严重（-0.473 dB） |

此外，附录表 A5 对比了四种时序传输方式：前向最近邻（26.83 dB）优于反向双线性（26.78 dB）、反向最近邻（26.73 dB）与前向双线性（26.72 dB），验证了在随机可见性下避免跨基元插值和反向结构伪影的必要性。

### 关键发现
- **历史帧与整体描述符集合是重建质量的两大支柱**：去掉全部历史帧导致平均 PSNR 骤降 0.473 dB，仅保留 RGB 下降 0.291 dB；而单个非颜色通道的独立消融掉点很小（最大为去掉 2D 协方差的 -0.079 dB），说明各几何属性之间存在互补冗余，需要作为一个整体共同提供边界与覆盖线索。
- **混合路由不仅提速还显著平滑视角延迟抖动**：纯渲染阶段 1-spp 混合流比标准 3DGS 快 7.2–9.2 倍，且在近景/远景切换轨迹上消除了纯基元级流（GPS）剧烈的视角相关延迟波动。
- **速度与画质可沿采样率与网络规模连续调节**：1-spp + Ours-S 在 1080p 达到 283–305 FPS（较 3DGS 提速 2.3–2.7 倍，PSNR 略低于 3DGS 约 0.2–1.2 dB）；而 16-spp + Ours-L 虽然降至 38–40 FPS，但在全部三个基准上的平均 PSNR 与 LPIPS 均反超标准 3DGS（例如 Mip-NeRF360 上 PSNR 29.08 vs 28.90，LPIPS 0.1561 vs 0.1856）。
- **跨资产与跨硬件可组合性好**：与 MiniSplatting 压缩资产直接结合时，1-spp + Ours-S 吞吐量进一步提升至 343–345 FPS；在手机端利用 GPU+NPU 异构并行，可在 540p 下稳定超过 73 FPS。

## 亮点与洞察
- **从硬件性能剖析出发的轻量分流规则**：仅用 $(o, A)$ 的四参数回归就准确刻画了片元级与基元级采样流的交叉边界，并且发现该边界几乎不受深度复杂度影响，用极低判定开销同时吃下两路的最优区间。
- **把蒙特卡洛去噪的 G-buffer 思想原生适配到半透明高斯基元**：传统表面法线/反照率无法描述重叠半透明泼溅，本文直接把命中基元的协方差、马氏距离与不透明度作为 10 通道描述符送入网络，为 3DGS 神经后处理提供了干净通用的表征范式。
- **用 GPU 渲染 + NPU 重建的异构流水线破局移动端 3DGS**：把原本随基元数线性甚至超线性增长的排序开销，转化为固定分辨率、0.065 MiB 权重的屏幕空间 NPU 推理，这一思路可直接迁移到移动端的神经点云、体素或大场景 LoD 渲染管线。
- **用前缀和二分查找替代固定采样池**：在不引入显著延迟的前提下彻底规避了 GPS 因硬性显存上限导致的近景裁切崩溃，对任意未知视角部署至关重要。

## 局限与展望
- **低采样下高频细节过平滑**：作者指出，在细长结构、锐利遮挡边缘及强视角相关外观上，稀疏随机观测加 Charbonnier/梯度损失容易产生过平滑。
- **单场景最优质量仍需额外训练，跨场景与 3DGS 仍有小幅差距**：16-spp + Ours-L 反超 3DGS 的结果依赖单场景 2,000 epoch 训练且帧率降至 ~40 FPS；跨场景零样本模型（21.53 dB）虽远超原始随机采样，但仍低于 3DGS（22.29 dB），且未报告大跨度视角跳变或快速相机运动下的时序稳定性退化。
- **两路截断不一致的理论小缺口**：作者坦承，片元级流存在有限支撑域 $\Omega$ 与 alpha 阈值 $\tau_F$ 截断，而基元级泊松过程基于连续近似，两者在极端边缘处的有效接受函数并非严格等价。
- **改进方向**：探索端到端联合优化高斯基元、采样策略与重建网络以缓解高频模糊，以及面向大视角位移引入更鲁棒的遮挡检测与自适应时序融合权重。

## 相关工作与启发
- **vs StochasticSplats (ICCV 2025) / Gaussian Point Splatting (TOG 2026)**：两者分别提出片元级与基元级随机透明度渲染，但各自在极端面积/不透明度区间存在明显性能短板且低 spp 噪声严重；本文通过代价感知路由融合两路优势，并以高斯感知时空网络从 1 spp 观测中恢复可用画质。
- **vs MobileGS / SortFreeGS**：它们通过近似 OIT 或加权和渲染消除排序，但要求修改高斯表示或重新优化场景；本文直接渲染未修改的标准 3DGS 资产，且在移动端实测中凭借 GPU+NPU 并行取得更高吞吐量（73.2 vs 30.4 / 38.2 FPS）。
- **vs 路径追踪蒙特卡洛去噪（SVGF / SBMC / KPCN）**：传统去噪依赖稳定刚体表面的深度、法线与反向运动矢量；本文针对半透明重叠高斯在重复渲染间可见性跳变的特性，改用高斯局部描述符与前向最近邻重投影，避免了反向重投影伪影。

## 评分
- 新颖性: ⭐⭐⭐⭐ 将双流混合随机采样与高斯局部属性时空神经重建有机结合，问题切入点精准且面向未修改 3DGS 资产。
- 实验充分度: ⭐⭐⭐⭐⭐ 覆盖三大标准基准、跨场景 DL3DV 泛化、多维度消融与真机移动端 GPU+NPU 实测，并如实交代了与基线实现细节的差异。
- 写作质量: ⭐⭐⭐⭐ 逻辑清晰、数学推导与边界条件交代诚实克制（明确区分渲染无偏性与重建有偏性），附录细节完整。
- 价值: ⭐⭐⭐⭐⭐ 工程实用性极强，为大规模场景与移动端实时渲染现存 3DGS 资产提供了极具落地潜力的异构加速方案。

<!-- RELATED:START -->

<div class="related-papers" markdown="1">

## 相关论文

- [\[ICLR 2027\] LoCoSplat: Real-Time Feed-Forward 3D Gaussian Splatting with Minimal 3D Reasoning](locosplat_real-time_feed-forward_3d_gaussian_splatting_with_minimal_3d_reasoning.md)
- [\[ICLR 2027\] RLSplat: Resource-Linear Budget Control for Feed-forward 3D Gaussian Splatting](rlsplat_resource-linear_budget_control_for_feed-forward_3d_gaussian_splatting.md)
- [\[ICLR 2027\] VolS-GS: Relightable Gaussian Splatting With Volumetric Subsurface Scattering](vols-gs_relightable_gaussian_splatting_with_volumetric_subsurface_scattering.md)
- [\[AAAI 2027\] GaussFlaw: Fine-Grained Perceptual Diagnosis for 3D Gaussian Splatting](../../AAAI2027/3d_reconstruction/gaussflaw_fine-grained_perceptual_diagnosis_for_3d_gaussian_splatting.md)
- [\[NeurIPS 2026\] GHOST: Geometry-Hierarchical Online Streaming Token Eviction for Efficient 3D Reconstruction](../../NeurIPS2026/3d_reconstruction/ghost_geometry-hierarchical_online_streaming_token_eviction_for_efficient_3d_rec.md)

</div>

<!-- RELATED:END -->
