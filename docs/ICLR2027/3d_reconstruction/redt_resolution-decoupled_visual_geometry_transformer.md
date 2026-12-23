---
title: >-
  [论文解读] ReDT: Resolution-Decoupled Visual Geometry Transformer
description: >-
  [ICLR 2027][重建与渲染][多视角三维重建] ReDT 通过自适应四叉树分块、面积加权基向量投影（DIVA）与隐空间测试时训练（TTT），将视觉几何 Transformer 的内部特征交互与输入分辨率解耦，在 ETH3D 2K 上相对 VGGT-$\Omega$ 实现 16.17 倍加速、34% 峰值显存下降和 33% 倒角距离降低。
tags:
  - "ICLR 2027"
  - "重建与渲染"
  - "多视角三维重建"
  - "Transformer"
  - "高分辨率缩放"
  - "离散化不变注意力"
  - "测试时训练"
---

[![在线阅读](https://img.shields.io/badge/%E5%9C%A8%E7%BA%BF%E9%98%85%E8%AF%BB-papernotes.org-1f6feb?style=flat-square&logo=readthedocs&logoColor=white)](https://papernotes.org/ICLR2027/3d_reconstruction/redt_resolution-decoupled_visual_geometry_transformer/)  
📖 在 [papernotes.org](https://papernotes.org/ICLR2027/3d_reconstruction/redt_resolution-decoupled_visual_geometry_transformer/) 阅读本文：支持目录导航、公式/图表渲染与全站搜索。

# ReDT: Resolution-Decoupled Visual Geometry Transformer

**会议**: ICLR 2027  
**arXiv**: [2610.25517](https://arxiv.org/abs/2610.25517)  
**OpenReview**: [https://openreview.net/forum?id=JW6zLHoJTp](https://openreview.net/forum?id=JW6zLHoJTp)  
**领域**: 重建与渲染  
**关键词**: 多视角三维重建, 视觉几何 Transformer, 高分辨率缩放, 离散化不变注意力, 测试时训练  
**网页版**: [https://papernotes.org/ICLR2027/3d_reconstruction/redt_resolution-decoupled_visual_geometry_transformer/](https://papernotes.org/ICLR2027/3d_reconstruction/redt_resolution-decoupled_visual_geometry_transformer/)  

## 一句话总结
ReDT 通过自适应四叉树分块、面积加权基向量投影（DIVA）与隐空间测试时训练（TTT），将视觉几何 Transformer 的内部特征交互与输入分辨率解耦，在 ETH3D 2K 上相对 VGGT-$\Omega$ 实现 16.17 倍加速、34% 峰值显存下降和 33% 倒角距离降低。

## 研究背景与动机
近年来，以 DUSt3R、VGGT、$\pi^3$、DepthAnything3 和 VGGT-$\Omega$ 为代表的前馈式视觉几何 Transformer，已能在单次前向传播中直接从多视角图像联合预测三维点云、深度图和相机位姿，摆脱了传统 SfM/MVS 迭代优化在视角数增长时的扩展瓶颈。随后的高效变体（如 FastVGGT、FlashVGGT、VGG-T3、ZipMap）进一步通过 token 合并或测试时训练（TTT）将跨视角全局注意力的复杂度压到关于视角数的线性级。然而，这些模型几乎都在固定低分辨率（标清 SD）下训练与评测；一旦面对高清（1K–4K）输入，其图像编码器（DINO ViT）和帧内注意力（Frame Attention）仍依赖缩放点积注意力（SDPA），计算量和显存随单帧 token 数呈二次爆炸。

更反直觉的是，高清图像带来的丰富空间细节不仅没有帮现有模型提升精度，反而导致重建质量明显退化。作者在 ETH3D 上做了控制变量实验：先把图像降采样到基础分辨率再上采样回 1K、2K、4K（不引入任何新的高频信息），VGGT-$\Omega$ 和 ZipMap 的倒角距离（CD）仍出现与原生高清输入几乎一致的持续恶化，且聚合器越往后，特征分布与基础分辨率之间的 1D Wasserstein 距离越大。这说明问题源于标准 SDPA 对空间采样密度的强依赖——高分辨率下候选匹配激增会引发注意力稀释（attention dilution），大量弱匹配分走了正确匹配的权重，从而破坏跨视角几何对应关系。

与此同时，作者对 VGGT-$\Omega$ 各层特征做逐视角奇异值分解（SVD）后发现，无论是 DINO 编码器、帧内注意力还是全局注意力，解释 99% 能量所需的有效秩（effective rank）在不同数据集、分辨率和视角数下几乎保持恒定。这一实证规律揭示了破局切入点：空间 token 数量可以随分辨率增长以保留局部几何细节，但特征交互所需的隐空间自由度并不需要随分辨率扩张。**核心 idea：用自适应四叉树编码器压缩空间冗余，并在离散化不变的固定大小基向量空间内完成基于 TTT 的几何对应推理，再投影回原分辨率解码，从而同时消除高分辨率下的二次计算开销与注意力稀释。**

## 方法详解

### 整体框架
ReDT 以 VGGT 系列（主模型 ReDT-$\Omega$ 基于 VGGT-$\Omega$，对照模型 ReDT 基于原始 VGGT）为骨架，输入一组任意分辨率的多视角 2D 图像，输出稠密三维点云、深度图与相机位姿。整体流水线分为三个核心阶段：首先通过可变块大小编码器按图像局部信息熵做四叉树合并，生成带空间面积权重的不等长 token 序列；接着在图像编码器和交替注意力聚合器中用离散化不变视觉注意力（DIVA）块替换标准自注意力，把空间 token 面积加权投影到固定数量 $K$ 的基向量上，并在该紧凑隐空间中用测试时训练（TTT）计算跨视角对应关系；最后将基向量特征转置映射回空间 token，按四叉树区域广播并经卷积平滑后送入原有的 DPT 稠密预测头和相机头完成三维几何预测。

```mermaid
%%{init: {'flowchart': {'rankSpacing': 24, 'nodeSpacing': 28, 'padding': 6, 'wrappingWidth': 400}}}%%
flowchart TD
    A["多视角高清图像"] --> B["可变块大小编码器<br/>按局部熵四叉树合并低熵块"]
    B --> C["离散化不变视觉注意力 DIVA<br/>面积加权投影至 K 个基向量"]
    C --> D["隐空间测试时训练与稠密特征恢复<br/>K 维基空间 TTT 推理 + 广播平滑"]
    D --> E["DPT 稠密预测头与相机头<br/>输出三维点云、深度与位姿"]
```

### 关键设计

**1. 可变块大小编码器：按局部信息熵削减高清图像的空间冗余**

高清图像往往包含大片纹理平滑的天空、墙面或地面，若一律按固定 $16 \times 16$ 网格切块，会把大量算力浪费在低信息密度区域。ReDT 先在编码器原生块网格上提取特征并计算每个图像块的图像空间熵，随后用四叉树递归合并相邻的低熵块，将其聚合成 $2\times$、$4\times$ 或 $8\times$ 的大块区域，而边缘、前景轮廓等高熵区域则保留原生分辨率。

对应的块特征按该四叉树划分进行聚合，在进入 ViT 编码之前就显著缩短了 token 序列长度。同时，每个合并后的 token 都会记录其对应的空间面积作为求积权重，使后续注意力模块能够感知不同 token 所覆盖的真实物理像素面积，避免大块区域在特征聚合时被低估。

**2. 离散化不变视觉注意力 DIVA：用求积加权基投影解耦分辨率与特征交互**

为了解决 SDPA 的二次复杂度以及分辨率变化引发的特征分布漂移，ReDT 将图像编码器（基向量数 $K_{\mathrm{enc}}=512$）和主干聚合器（基向量数 $K_{\mathrm{agg}}=64$）中除 register attention 之外的全部自注意力层替换为 DIVA 块。受有效秩恒定现象和神经算子离散化一致性的启发，DIVA 在每个注意力头中先通过线性投影预测空间 token 到 $K$ 个输入相关基向量的软分配矩阵 $A^Q = \operatorname{softmax}_K(f_Q(Q))$ 与 $A^{KV} = \operatorname{softmax}_K(f_{KV}(K))$，再利用各 token 的空间面积权重 $c_i$ 将 $Q, K, V$ 压缩到固定大小的隐空间：

$$\widetilde{Q}_{k}=\frac{\sum_{i=1}^{N}c_{i}A^{Q}_{ik}Q_{i}}{\sum_{i=1}^{N}c_{i}A^{Q}_{ik}+\epsilon},\qquad\widetilde{K}_{k}=\frac{\sum_{i=1}^{N}c_{i}A^{KV}_{ik}K_{i}}{\sum_{i=1}^{N}c_{i}A^{KV}_{ik}+\epsilon},\qquad\widetilde{V}_{k}=\frac{\sum_{i=1}^{N}c_{i}A^{KV}_{ik}V_{i}}{\sum_{i=1}^{N}c_{i}A^{KV}_{ik}+\epsilon}$$

CLS、register 和 camera 等特殊 token 不对应明确的空间面积，因此绕过面积加权压缩，直接与 $K$ 个基向量拼接参与后续计算。当推理在隐空间完成后，DIVA 直接用分配矩阵的转置将结果映射回原 $N$ 个空间 token（作者验证其重建效果与伪逆相当但开销更低）。从理论上看，随着采样网格加密，面积加权求和会收敛到连续域上的积分，使主干网络具备渐近离散化一致性——模型即便主要在低分辨率或混合分辨率下训练，推理时直接扩展到 2K/4K 也能近似同一个连续几何算子，从而避免注意力稀释。

**3. 隐空间测试时训练与稠密特征恢复：线性复杂度跨视角推理与局部细节还原**

在 DIVA 构造出的 $K$ 维基向量空间内，ReDT 采用 ZipMap 的测试时训练（TTT）机制替代传统点积注意力来建立跨视角与帧内对应关系：每次前向传播内部执行 5 步 Muon 优化（TTT 学习率 0.01）。由于所有对应关系计算都被限制在固定维度 $K$ 上，每层 DIVA 的计算复杂度从标准注意力的 $\mathcal{O}(nD^2 + n^2D)$ 降为 $\mathcal{O}(nD^2 + nDk + (\tau+1)kD^2/h)$，整个主干相对视角数 $N$ 与单帧块数 $P$ 呈严格的线性复杂度 $\mathcal{O}(NP)$（完整模型为 $\mathcal{O}(NP + N^2)$，二次项仅来自未改动的 DPT 头）。

解码阶段沿用 VGGT-$\Omega$ 的多尺度特征缓存策略，取第 5、12、18、24 层特征送入 DPT 头，相机 token 送入相机头。为了把不规则的四叉树 token 无缝对接到稠密预测头，ReDT 先将每个 token 广播回其覆盖的空间网格区域以恢复规则特征图，再额外经过一层卷积对块边界进行平滑并注入局部空间变化，使 DPT 能够从平滑后的稠密特征中还原细粒度的低幅值几何细节。

### 损失函数 / 训练策略
训练总目标由几何监督损失与分配矩阵的正交正则项组成：

$$\mathcal{L} = \mathcal{L}_{\mathrm{geometry}} + \lambda_o \mathcal{L}_{\mathrm{orthonormal}}, \qquad \mathcal{L}_{\mathrm{orthonormal}} = \|AA^\top - I_N\|_F^2$$

其中 $\mathcal{L}_{\mathrm{geometry}}$ 在第一视角坐标系并按多视角场景尺度归一化后，联合监督相机坐标系三维点、深度 $z$、符号不变的相对旋转四元数（取 $q$ 与 $-q$ 的最小误差）、尺度归一化相对平移，以及相邻三维点构造的表面法线角度误差和多尺度（步长 1、2、4、8）对数深度梯度匹配损失。正交正则项等价于（差常数 $N-K$）$\|A^\top A - I_K\|_F^2$，作为软约束抑制不同隐基向量列之间的相关性。

模型从公开预训练权重出发，在 7 个合成与真实数据集（ASE、ParallelDomain4D、UnrealStereo4K、MPSD、BlendedMVS、DL3DV、MegaDepth，每 epoch 共 160,250 样本）上微调 10 个 epoch。训练采用混合分辨率与混合视角采样：每个分布式 batch 要么采高清 2–4 视角，要么采标清 10–20 视角，以兼顾局部高精细节与长序列跨视角推理。优化器使用 AdamW（基础学习率 $1\times 10^{-5}$，预训练编码器 $5\times 10^{-7}$，权重衰减 0.05，第 1 epoch 线性预热后余弦衰减，梯度累积 6 步，BF16 前向与 FP32 几何/损失计算）。所有对比基线均在同一协议下微调以确保公平对比。

## 实验关键数据

### 主实验
在 4 个高清点云重建数据集上的主结果如下（CD、耗时与峰值显存均越低越好）：

| 方法 | SAIL-VOS 3D (1K) CD / Time / Mem | ScanNet++ (1K) CD / Time / Mem | UnrealStudios4K (2K) CD / Time / Mem | ETH3D (2K) CD / Time / Mem |
|------|----------------------------------|--------------------------------|--------------------------------------|----------------------------|
| VGGT | 23.0525 / 59.00s / 47.25 GB | 1.0481 / 58.90s / 43.25 GB | 9.8623 / 116.88s / 101.72 GB | 2.5660 / 118.02s / 102.24 GB |
| VGGT-$\Omega$ | 11.8681 / 28.67s / 36.77 GB | 0.1362 / 28.67s / 38.42 GB | 1.0299 / 102.66s / 93.24 GB | 0.1702 / 102.70s / 98.09 GB |
| $\pi^3$ | 12.7053 / 55.52s / 37.94 GB | 0.3649 / 55.45s / 33.56 GB | 3.5208 / 109.46s / 98.57 GB | 0.7768 / 108.79s / 101.54 GB |
| DepthAnything3 | 14.3069 / 20.90s / 46.77 GB | 0.1081 / 20.89s / 39.44 GB | 2.5909 / 80.91s / 97.82 GB | 0.3158 / 80.88s / 102.80 GB |
| FlashVGGT | 32.0492 / 9.15s / 40.06 GB | 0.9762 / 9.13s / 33.78 GB | 8.4182 / 36.63s / 100.96 GB | 2.7161 / 36.46s / 105.22 GB |
| ZipMap | 13.9967 / 7.83s / 48.93 GB | 0.6663 / 7.84s / 44.18 GB | 9.3427 / 28.84s / 119.82 GB | 1.7539 / 28.83s / 121.56 GB |
| ReDT (Ours) | 12.6891 / 6.27s / 36.38 GB | 0.1388 / 5.59s / 30.68 GB | 1.5524 / 12.21s / 67.20 GB | 0.5476 / 12.49s / 71.07 GB |
| **ReDT-$\Omega$ (Ours)** | **11.0931 / 3.05s / 30.98 GB** | **0.0501 / 3.16s / 25.68 GB** | **0.9575 / 6.84s / 61.63 GB** | **0.1140 / 6.35s / 64.47 GB** |

在高清相机位姿估计与深度估计上（固定高清评测协议），ReDT-$\Omega$ 同样全面领先：

| 任务与数据集 | 指标 | ReDT-$\Omega$ (Ours) | 最强基线 | 提升 |
|--------------|------|----------------------|----------|------|
| MVS-Synth (2K) 位姿 | AUC@30 $\uparrow$ | **92.72** | 83.46 (VGGT-$\Omega$) | +9.26 |
| ScanNet++ (2K) 位姿 | AUC@30 $\uparrow$ | **93.65** | 79.22 (DepthAnything3) | +14.43 |
| DynamicReplica (1K) 深度 | AbsRel $\downarrow$ / $\delta<1.25 \uparrow$ | **0.0133 / 0.9959** | 0.0246 / 0.9938 (VGGT-$\Omega$) | -45.9% AbsRel |
| Spring (2K) 深度 | AbsRel $\downarrow$ / $\delta<1.25 \uparrow$ | **0.0600 / 0.9661** | 0.0692 / 0.9457 (VGGT-$\Omega$) | -13.3% AbsRel |

此外，在标清基准（ScanNet 100/300/500 帧与 7-Scenes 稀疏/稠密采样）上，ReDT-$\Omega$ 同样保持最优或接近最优的 CD（ScanNet-100/300/500 分别为 0.416 / 0.431 / 0.451，耗时 1.5s / 4.2s / 6.7s；7-Scenes 稀疏/稠密为 0.033 / 0.032），在 500 帧长序列上比 VGGT-$\Omega$ 快 5 倍以上，且精度与速度均优于 ZipMap。处理 100 帧 2K 输入时，ReDT 仅需 8.2 秒与 61 GB 峰值显存。

### 消融实验
在 ETH3D 三个分辨率（1K / 2K / 4K）上的组件消融结果如下：

| 配置 | ETH3D (1K) CD / AbsRel / AUC@30 | ETH3D (2K) CD / AbsRel / AUC@30 | ETH3D (4K) CD / AbsRel / AUC@30 | 说明 |
|------|---------------------------------|---------------------------------|---------------------------------|------|
| ReDT-$\Omega$ (Full) | **0.1137 / 0.0356 / 86.09** | **0.1140 / 0.0332 / 86.82** | **0.1249 / 0.0425 / 85.75** | 完整模型，跨分辨率最稳定 |
| w/o 自适应分块器 | 0.1239 / 0.0644 / 84.16 | 0.1241 / 0.0627 / 84.74 | 0.1455 / 0.0943 / 83.77 | 4K 下 AbsRel 恶化超 2 倍 |
| w/o 基向量投影 | 0.1344 / 0.0859 / 82.99 | 0.1631 / 0.1236 / 78.87 | OOM / OOM / OOM | 1K/2K 掉点最大，4K 直接显存溢出 |
| w/o 测试时训练 | 0.1195 / 0.0373 / 81.93 | 0.1198 / 0.0348 / 82.30 | 0.1313 / 0.0447 / 81.50 | 位姿 AUC@30 稳定下降 4.16–4.52 点 |

基向量数量消融（ETH3D 1K）：默认 $K_{\mathrm{enc}}=512, K_{\mathrm{agg}}=64$ 达到 CD 0.1137、AbsRel 0.0356、AUC@30 86.09；将编码器基数减半至 $K_{\mathrm{enc}}=256$ 时，CD 骤升至 0.3737、AUC@30 崩塌至 36.18；而将聚合器基数翻倍至 $K_{\mathrm{agg}}=128$ 时，三项指标反而全部退化（CD 0.1420、AbsRel 0.0430、AUC@30 81.79）。

### 关键发现
- **基向量投影是同时决定精度上限与高分辨率可行性的核心**：移除基向量投影后，1K/2K 的 CD 与 AbsRel 退化幅度最大，4K 直接 OOM；这印证了固定维度隐空间既是降显存的钥匙，也是抑制注意力稀释的关键。
- **自适应分块在高分辨率深度估计上收益递增**：去掉自适应分块器后，1K 下 AbsRel 从 0.0356 升至 0.0644，而 4K 下直接从 0.0425 翻倍至 0.0943，说明四叉树合并不仅是加速手段，还能通过减少冗余背景 token 改善深度预测。
- **编码器与聚合器对基向量容量的需求呈不对称结构**：编码器需要足够大的基数（$K_{\mathrm{enc}}=512$）来保住单帧空间几何细节，减半会直接摧毁位姿估计；而聚合器过大的基数（$K_{\mathrm{agg}}=128$）反而会引入冗余自由度、削弱跨视角对应质量，与有效秩分析相互呼应。
- **动态场景与细结构恢复优势明显**：在《漫威蜘蛛侠》动态高清序列的定性对比中，VGGT 点云发散，ZipMap 丢失纤细蛛丝且轨迹局部抖动，而 ReDT 完整保留了人物轮廓、纤细蛛丝与平滑相机轨迹。

## 亮点与洞察
- **用控制变量与有效秩分析定位“高分反降”的根因**：论文没有把高清推理慢和精度差笼统归咎于算力不足，而是通过“先降采样再上采样”实验剥离出纯采样密度变化导致的注意力稀释，再用 SVD 有效秩恒定为固定大小基空间提供坚实的实证依据。
- **面积加权求积投影打通可变分块与神经算子理论**：将四叉树可变块大小产生的物理像素面积直接作为 DIVA 投影的求积权重 $c_i$，既修正了不等大 token 的空间占比偏差，又使注意力在数学上收敛到分辨率无关的连续积分算子。
- **编码器与聚合器全链路线性化**：相比仅加速全局注意力的 ZipMap/VGG-T3，ReDT 将 DIVA + TTT 贯穿到 DINO 编码器与帧内注意力，彻底消除了单帧分辨率的二次瓶颈，且框架可即插即用地迁移到不同 VGGT 骨架（VGGT 与 VGGT-$\Omega$ 均获显著提升）。
- **可迁移的设计范式**：这种“熵驱动四叉树分块 + 面积加权低秩基投影 + 隐空间线性注意力”的组合，可直接迁移到高分辨率视频理解、遥感/医学大图分割以及任意需要跨分辨率泛化的稠密视觉 Transformer 中。

## 局限与展望
- **预测头尚未实现分辨率与视角数完全解耦**：如附录 §6.4 与 §6.5 所指出，DPT 稠密预测头保持原样未改，完整模型仍保留 $\mathcal{O}(N^2)$ 项，且离散化一致性证明不自动覆盖下游预测头，也不保证对视角数剧增的不变性。
- **四叉树合并策略依赖手工图像空间熵**：当前分块在进入编码器前基于低层图像熵静态决定，在弱纹理但几何关键（如倾斜白墙、反光平面）的区域可能过早合并，导致细微深度梯度损失；未来可探索端到端可学习的语义-几何联合自适应分块。
- **基向量数与 TTT 步数为全局固定超参**：不同场景复杂度差异很大，当前固定 $K_{\mathrm{enc}}=512, K_{\mathrm{agg}}=64$ 与 5 步 Muon TTT 更新，且在 4K 下的 CD（0.1249）相比 1K/2K（0.1137/0.1140）仍有轻微上升，未来可研究按场景复杂度动态分配基数或联合重设计离散化不变解码头。

## 相关工作与启发
- **vs VGGT / VGGT-$\Omega$**：这两类基础视觉几何 Transformer 在标清和 1K 下精度高，但编码器与帧内/帧间注意力仍受分辨率二次复杂度和注意力稀释制约；ReDT 在其骨架上用自适应分块和 DIVA+TTT 替换标准注意力，在 2K 上速度提升高达 16 倍且精度反而进一步提高。
- **vs ZipMap / VGG-T3**：它们同样引入 TTT 将跨视角全局注意力降为线性复杂度，但在单帧编码器与帧内注意力上仍用标准 SDPA，因此在高清输入下依旧面临二次显存/耗时增长与精度退化；ReDT 通过固定大小基投影把分辨率维度也一并解耦，2K 下比 ZipMap 快 4.5 倍且 CD 显著更低。
- **vs HD-VGGT / FastVGGT / FlashVGGT**：这些方法通过局部高分特征抽取、token 合并或压缩描述符来减负，但仍未解决注意力算子对采样密度的敏感性；ReDT 从离散化不变算子视角引入面积加权基投影与正交正则，兼顾了标清长序列与高清重建。

## 评分
- 新颖性: ⭐⭐⭐⭐⭐ 从有效秩恒定与注意力稀释出发，将四叉树可变分块、求积加权基投影与隐空间 TTT 融为一体，思路简洁且有理论支撑。
- 实验充分度: ⭐⭐⭐⭐⭐ 覆盖 7 个高清数据集与 2 个标清基准，统一微调协议下的点云、位姿、深度与多分辨率消融非常扎实。
- 写作质量: ⭐⭐⭐⭐⭐ 问题诊断（先降后升采样、Wasserstein 距离、SVD 有效秩）到方法设计的逻辑链条严密清晰，图表信息密度高。
- 价值: ⭐⭐⭐⭐⭐ 真正打通了前馈三维重建走向 2K/4K 高清输入的计算与精度双瓶颈，对后续高分辨率视觉几何基础模型具有很强启发意义。

<!-- RELATED:START -->

<div class="related-papers" markdown="1">

## 相关论文

- [\[NeurIPS 2026\] RegimeVGGT: Layer-Wise Spatially Preserving Redundancy Removal for Visual Geometry Grounded Transformer](../../NeurIPS2026/3d_reconstruction/regimevggt_layer-wise_spatially_preserving_redundancy_removal_for_visual_geometr.md)
- [\[ICLR 2027\] T3lescope: Arbitrary-Resolution High-Fidelity Generative Surface Reconstruction from Images](t3lescope_arbitrary-resolution_high-fidelity_generative_surface_reconstruction_f.md)
- [\[NeurIPS 2026\] TurboVGGT: Fast Visual Geometry Reconstruction with Adaptive Alternating Attention](../../NeurIPS2026/3d_reconstruction/turbovggt_fast_visual_geometry_reconstruction_with_adaptive_alternating_attentio.md)
- [\[ICLR 2027\] VolS-GS: Relightable Gaussian Splatting With Volumetric Subsurface Scattering](vols-gs_relightable_gaussian_splatting_with_volumetric_subsurface_scattering.md)
- [\[ICLR 2027\] USDCraft: Geometrically Grounded Programmatic Modeling of Articulated 3D Assets for Simulation](usdcraft_geometrically_grounded_programmatic_modeling_of_articulated_3d_assets_f.md)

</div>

<!-- RELATED:END -->
