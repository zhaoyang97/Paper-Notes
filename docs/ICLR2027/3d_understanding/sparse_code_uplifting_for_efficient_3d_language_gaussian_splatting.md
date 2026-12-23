---
title: >-
  [论文解读] Sparse Code Uplifting for Efficient 3D Language Gaussian Splatting
description: >-
  [ICLR 2027][3D表示与场景理解][3D语言高斯泼溅] 本文提出 SCOUP，将 3D 语言高斯泼溅中的码本与稀疏系数学习前移到 2D SAM 区域空间，再借助预训练 3DGS 的渲染权重将稀疏码无训练地提升到 3D 高斯并做 Top-K 滤波去噪，在 LERF-OVS 上以超过 400 倍的语义重建加速、1/3 的训练显存实现与 LangSplatV2 同等的渲染速度与存储开销，并将 mIoU 提升 4.5 个百分点。
tags:
  - "ICLR 2027"
  - "3D表示与场景理解"
  - "3D语言高斯泼溅"
  - "稀疏编码"
  - "特征提升"
  - "开放词汇3D场景理解"
  - "码本学习"
---

[![在线阅读](https://img.shields.io/badge/%E5%9C%A8%E7%BA%BF%E9%98%85%E8%AF%BB-papernotes.org-1f6feb?style=flat-square&logo=readthedocs&logoColor=white)](https://papernotes.org/ICLR2027/3d_understanding/sparse_code_uplifting_for_efficient_3d_language_gaussian_splatting/)  
📖 在 [papernotes.org](https://papernotes.org/ICLR2027/3d_understanding/sparse_code_uplifting_for_efficient_3d_language_gaussian_splatting/) 阅读本文：支持目录导航、公式/图表渲染与全站搜索。

# Sparse Code Uplifting for Efficient 3D Language Gaussian Splatting

**会议**: ICLR 2027  
**arXiv**: [2605.13600](https://arxiv.org/abs/2605.13600)  
**OpenReview**: [https://openreview.net/forum?id=JdWL12Zoib](https://openreview.net/forum?id=JdWL12Zoib)  
**领域**: 3D表示与场景理解  
**关键词**: 3D语言高斯泼溅, 稀疏编码, 特征提升, 开放词汇3D场景理解, 码本学习  
**网页版**: [https://papernotes.org/ICLR2027/3d_understanding/sparse_code_uplifting_for_efficient_3d_language_gaussian_splatting/](https://papernotes.org/ICLR2027/3d_understanding/sparse_code_uplifting_for_efficient_3d_language_gaussian_splatting/)  

## 一句话总结
本文提出 SCOUP，将 3D 语言高斯泼溅中的码本与稀疏系数学习前移到 2D SAM 区域空间，再借助预训练 3DGS 的渲染权重将稀疏码无训练地提升到 3D 高斯并做 Top-K 滤波去噪，在 LERF-OVS 上以超过 400 倍的语义重建加速、1/3 的训练显存实现与 LangSplatV2 同等的渲染速度与存储开销，并将 mIoU 提升 4.5 个百分点。

## 研究背景与动机
3D 语言高斯泼溅（3D Language Gaussian Splatting, 3DLGS）在预训练 3D Gaussian Splatting（3DGS）的几何与外观基础上，为数百万个 3D 高斯赋予与文本对齐的视觉语言特征（如 SAM 分割区域配合 OpenCLIP 提取的 512 维特征），从而支持机器人导航、AR/VR 交互等场景中的开放词汇 3D 定位与分割。围绕如何将 2D 高维语义特征高效迁移到 3D 高斯并在查询时快速渲染，现有工作分化为两条路线：一类是免训练的直接特征提升（如 LUDVIG、Dr. Splat、VALA、Occam's LGS），利用 3DGS 的像素-高斯可见性先验直接把 2D 特征聚合到 3D，虽然构建快，但在每个高斯上存放完整 512 维特征会带来数 GB 的存储负担，并使渲染阶段因直接光栅化高维向量而明显变慢；另一类是基于优化的压缩路线（如 LangSplat、Feature 3DGS、LangSplatV2），通过自编码器或共享码本降低每高斯的存储维度，却必须在 3D 空间中反复执行可微特征光栅化以拟合 2D 监督，导致单场景语义重建动辄耗时数小时。

这一领域的核心矛盾在于：快速 3D 语义重建、紧凑存储与高速渲染三者始终无法兼得。即使像 LangSplatV2 那样用共享码本加稀疏系数替换昂贵的神经解码器，把渲染阶段简化为稀疏系数光栅化加一次矩阵乘法，它依然在 3D 高斯空间联合优化码本与系数，训练极其耗时且显存开销巨大。如果试图折中——先将稠密 2D 特征提升到 3D 再在 3D 高斯上做稀疏编码——又会触发新的类别失衡：大物体占据的高斯数量远多于小物体，导致码本更新被大物体主导，小物体的语义表征质量大幅退化。

本文的切入角度是将语言表征压缩与 3D 高斯优化彻底解耦：既然查询阶段最终比对的就是 2D CLIP 特征，而单个场景经 SAM 分割后的 2D 区域数量远少于数百万个 3D 高斯，完全可以直接在 2D 区域层面学好场景专属码本与稀疏系数，再利用预训练 3DGS 的 alpha-blending 权重把稀疏系数直接搬运到 3D。**核心 idea：先在 2D 图像区域空间联合学习共享码本与每区域的 Top-K 稀疏系数图，再通过加权稀疏聚合将非零系数无训练地提升至 3D 高斯，并把跨视角累积后的 Top-K 截断当作多视角语义投票去噪器，从而一步同时实现极速语义重建、极简存储与高速渲染。**

## 方法详解

### 整体框架
SCOUP 以已用 RGB 图像训练好的 3DGS 场景和多视角 2D 图像为输入，最终输出每个 3D 高斯仅保存 $K$ 个非零系数及其码本索引的轻量 3DLGS 表示。整个流水线在 SAM 的细、中、粗三个语义粒度上独立执行，包含三个阶段：首先在 2D 端对 SAM 掩码区域的 CLIP 特征做稀疏编码，得到场景共享码本与 2D 稀疏系数图；随后利用预训练 3DGS 的渲染贡献权重，仅对非零系数做加权聚合提升到 3D 高斯，并以 Top-K 投票滤波恢复严格稀疏性；推理查询时直接光栅化稀疏系数并通过一次矩阵乘法还原 512 维 CLIP 特征图。

```mermaid
%%{init: {'flowchart': {'rankSpacing': 24, 'nodeSpacing': 28, 'padding': 6, 'wrappingWidth': 400}}}%%
flowchart TD
    A["多视角 RGB 图像 + 预训练 3DGS"] --> B["SAM 多尺度掩码 + OpenCLIP 特征提取"]
    B --> C["2D 区域稀疏编码<br/>联合优化场景码本与每区域稀疏系数"]
    C --> D["加权稀疏系数提升与 Top-K 投票滤波<br/>按 3DGS 渲染权重聚合非零系数并去噪"]
    D --> E["稀疏系数渲染与码本解码<br/>光栅化 K 维稀疏码后矩阵乘还原 CLIP 特征"]
    E --> F["开放词汇文本相关性查询与分割"]
```

### 关键设计

**1. 2D 区域稀疏编码：在图像空间解耦码本学习并平衡大小物体**

LangSplatV2 在 3D 高斯空间联合训练码本与稀疏系数时，不仅每步都要做昂贵的 3D-to-2D 光栅化，而且如果改为在提升后的 3D 高斯上直接做稀疏编码，大物体对应的高斯数量会压倒小物体，导致小物体特征学不好。SCOUP 利用单场景语义高度冗余、仅占据 CLIP 特征空间极小子空间的性质，把码本学习完全留在 2D 图像域：对每张图像提取 SAM 不重叠掩码并用 CLIP 编码得到区域特征，然后学习一个包含 $L$ 个基向量的场景码本 $\mathbf{C}\in\mathbb{R}^{L\times D}$，让每个区域的特征表示为至多 $K$ 个码本原子的稀疏凸组合：

$$\mathbf{F}_v(p) \approx \mathbf{W}_v(p)\mathbf{C}, \quad \text{s.t.}\quad \|\mathbf{W}_v(p)\|_0 \le K,\ \mathbf{W}_v(p)\ge \mathbf{0},\ \mathbf{1}^\top\mathbf{W}_v(p)=1$$

因为同一 SAM 掩码内所有像素共享完全相同的 CLIP 向量，模型按「区域」而非按「像素」参数化可学习 logits，并通过归一化的软 Top-K softmax 满足非负、和为 1 且至多 $K$ 项非零的约束，再以余弦重建损失联合优化 logits 与码本。由于每场景的 SAM 区域总数远小于数百万个 3D 高斯，优化规模急剧缩小且彻底省去了训练期光栅化；同时按区域监督天然让小物体与大物体在码本更新中拥有更均衡的权重，而且实验证明相比 LangSplat 的 MLP 自编码器，2D 稀疏编码不仅提速超过 10 倍，还能保持更高的跨视角特征余弦一致性。

**2. 加权稀疏系数提升与 Top-K 投票滤波：将提升复杂度降至 $O(K)$ 并实现跨视角去噪**

传统的免训练特征提升（如 LUDVIG）需要沿每个视角与像素将完整的 $D=512$ 维 CLIP 向量按 3DGS 的 alpha-blending 权重 $e_i(v,p)$ 累加到各高斯上，时间复杂度与维度 $D$ 成正比，且会消耗大量显存。SCOUP 把提升对象替换为 2D 稀疏系数向量 $\mathbf{W}_v(p)$：由于每个像素最多只有 $K$ 个非零项，CUDA 内核在遍历像素及其覆盖的高斯集合时，只需把这 $K$ 个活跃码本索引对应的系数乘以渲染权重 $e_i(v,p)$ 累加到高斯 $i$ 的长度为 $L$ 的系数向量 $\mathbf{w}_i$ 中，使单高斯聚合复杂度从 $\mathcal{O}(|\mathcal{S}_i|D)$ 降为 $\mathcal{O}(|\mathcal{S}_i|K)$，实现与原始特征维度 $D$ 无关的 $D/K$ 倍理论加速。

不同视角下的 SAM 分割偶有偏差，一个高斯在多视角聚合后可能在超过 $K$ 个码本原子上出现非零值。作者将多视角加权聚合后的 $\mathbf{w}_i$ 视作一场跨视角语义投票：在多数视角中被一致支持的码本原子会累积高权重，而来自误分割或遮挡的噪声原子权重很小。因此，对每个非零高斯仅保留总权重最大的前 $K$ 个原子并做 $L_1$ 归一化：

$$\hat{\mathbf{w}}_i = \frac{\text{Top}_K(\mathbf{w}_i)}{\|\text{Top}_K(\mathbf{w}_i)\|_1}$$

这一步的 $L_1$ 归一化直接吸收了传统特征提升中的逐高斯权重归一化因子 $Z_i$，实践上无需额外维护 $Z_i$；最终每个 3D 高斯只需存储 $K$ 个非零权重和对应索引，在大幅压缩存储的同时显著抑制了多视角语义噪声。附录中基于系数分布熵的消融进一步印证了这一机制：移除熵最低（分布最集中）的 50% 高斯会让 LERF-OVS mIoU 从 64.4% 暴跌至 33.1%，而移除熵最高（分布最分散）的 50% 高斯仅使 mIoU 微降至 61.0%。

**3. 稀疏系数渲染与码本解码：复用稀疏光栅化实现高速开放词汇查询**

在推理与文本查询阶段，SCOUP 无需像 VALA 那样光栅化 512 维稠密特征，也无需像 LangSplat 那样逐像素运行 MLP 解码器。它直接复用 LangSplatV2 的稀疏系数光栅化管线，按 3DGS 的渲染权重 $e_i(v,p)$ 仅对每个高斯存储的 $K$ 个非零系数及其索引做加权混合，生成目标视角下的 2D 稀疏系数图 $\hat{\mathbf{W}}_v(p) = \sum_{i\in\mathcal{N}_{v,p}} \hat{\mathbf{w}}_i e_i(v,p)$；随后将其与第一阶段学得的场景码本 $\mathbf{C}$ 做一次矩阵乘法 $\mathbf{F}_v(p) \approx \hat{\mathbf{W}}_v(p)\mathbf{C}$，即可瞬间还原 512 维 CLIP 特征图。三个 SAM 语义粒度共享同一并行渲染流程，还原后的特征直接与 CLIP 文本嵌入及规范短语（“object”、“things”、“stuff”、“texture”）计算温度系数为 10 的相关性得分，完成开放词汇定位与分割。

### 损失函数 / 训练策略
底层几何来自仅使用 RGB 图像训练 30,000 步的标准 3DGS。语言特征提取沿用 LangSplat / LangSplatV2 配置，采用 SAM ViT-H 在细、中、粗三层生成掩码，并用 OpenCLIP ViT-B/16 提取 512 维特征。2D 稀疏编码在每个语义层级上独立进行：码本大小默认设为 $L=64$、稀疏度 $K=4$，码本用区域 CLIP 特征的 k-means 聚类中心初始化；区域 logits 与码本以余弦重建损失联合优化，使用 Adam 优化器训练 4,000 个 epoch，学习率设为 $7\times 10^{-4}$。3D 提升阶段完全免训练，由定制的稀疏 CUDA 内核单次遍历多视角完成。查询后处理沿用 LangSplatV2，平均池化核大小统一为 7，LERF-OVS、Mip-NeRF360 与 3D-OVS 的相关性掩码阈值分别设为 0.6、0.45 和 0.3。

## 实验关键数据

### 主实验
所有实验均在单张 NVIDIA RTX A6000 GPU 上运行，时间与显存均在本地用同步 CUDA 时钟统一重测，覆盖 LERF-OVS（4 场景）、Mip-NeRF360（4 场景）和 3D-OVS（5 场景）三个开放词汇 3D 场景理解基准。

表 1：LERF-OVS 开放词汇 3D 目标定位（mAcc %）与 3D 语义分割（mIoU %）对比。

| 方法 | 类型 | Ramen (mAcc / mIoU) | Teatime (mAcc / mIoU) | Kitchen (mAcc / mIoU) | Figurines (mAcc / mIoU) | Overall mAcc (%) | Overall mIoU (%) |
|------|------|---------------------|-----------------------|-----------------------|-------------------------|------------------|------------------|
| GS-Grouping | 优化 | 32.4 / 26.4 | 69.5 / 54.0 | 50.0 / 31.3 | 44.6 / 34.6 | 49.1 | 36.6 |
| LEGaussian | 优化 | 69.0 / 20.2 | 79.7 / 32.3 | 63.6 / 22.3 | 57.1 / 23.4 | 67.4 | 24.6 |
| GOI | 优化 | 56.3 / 33.7 | 67.8 / 55.8 | 68.2 / 54.5 | 44.6 / 23.9 | 59.2 | 42.0 |
| GAGS | 优化 | 69.0 / 46.8 | 88.1 / 60.3 | 90.9 / 55.8 | 78.6 / 53.6 | 81.7 | 54.1 |
| LangSplat | 优化 | 73.2 / 51.2 | 88.1 / 65.1 | 95.5 / 44.5 | 80.4 / 44.7 | 84.3 | 51.4 |
| LangSplatV2 | 优化 | 74.7 / 51.8 | 93.2 / 72.2 | 86.4 / 59.1 | 82.1 / 56.4 | 84.1 | 59.9 |
| Occam's LGS | 免训练提升 | 74.7 / 51.0 | 93.2 / 70.2 | 81.8 / 65.3 | 80.4 / 58.6 | 82.5 | 61.3 |
| VALA | 免训练提升 | 75.6 / 51.5 | 91.5 / 70.2 | 86.4 / 65.1 | 82.1 / 59.9 | 83.9 | 61.7 |
| **SCOUP (Ours)** | 2D 编码 + 稀疏提升 | **74.7 / 57.6** | **91.5 / 75.3** | **95.5 / 64.4** | **85.7 / 60.4** | **86.9** | **64.4** |

表 2：Mip-NeRF360 与 3D-OVS 上的 3D 语义分割（mIoU %）及三层级效率对比（RTX A6000）。

| 方法 | Mip-NeRF360 Overall mIoU (%) | 3D-OVS Overall mIoU (%) | 2D→3D 重建耗时 (Mip / 3D-OVS, min) | 峰值训练显存 (Mip / 3D-OVS, GB) | 3D→2D 渲染速度 (Mip / 3D-OVS, FPS) |
|------|-------------------------------|-------------------------|------------------------------------|----------------------------------|------------------------------------|
| LEGaussian | 29.1 | 88.5 | - | - | - |
| GOI | 58.5 | 90.6 | - | - | - |
| LangSplat | 57.3 | 93.4 | - | - | - |
| LangSplatV2 | 69.4 | 94.6 | 684 / 570 | 37.7 / 28.5 | 15 / 15 |
| Occam's LGS | - | 95.0 | - | - | - |
| **SCOUP (Ours)** | **69.5** | 92.6 | **1.4 / 0.5** | **10.4 / 4.4** | **15 / 15** |

在 LERF-OVS 上，SCOUP 三层级并行渲染达到 29 FPS（与 LangSplatV2 持平，比过滤掉约 90% 高斯的 VALA 仍快至少 3 倍），语义重建时间控制在 1 分钟以内，相比 LangSplatV2 实现超过 400 倍的训练加速与约 3 倍的显存节省（在 Mip-NeRF360 与 3D-OVS 上加速比更是分别约达 488 倍与 1140 倍，显存降至约 1/3.6 与 1/6.5）。

### 消融实验
表 3：LERF-OVS 上稠密特征提升、稀疏系数提升与 Top-K 滤波的消融对比（三语义层级）。

| 配置 | mIoU (%) | mAcc (%) | 2D→3D 耗时 (min) | 3D→2D 速度 (FPS) | 存储占用 (GB) | 说明 |
|------|----------|----------|------------------|------------------|---------------|------|
| 稠密特征提升（Full CLIP） | 60.5 | 82.0 | 21.3 | 0.5 | 7.8 | 直接提升 512 维特征，慢且占显存 |
| 稀疏系数提升（无 Top-K） | 60.0 | 81.2 | 0.7 | 22.0 | 1.0 | 提升提速 30×，渲染提速 44×，精度基本持平 |
| **稀疏系数提升 + Top-K（Full）** | **64.4** | **86.9** | **0.7** | **29.3** | **0.1** | 存储再降 10×，mIoU +4.4%、mAcc +5.7% |

表 4：LERF-OVS 上码本大小 $L$ 与稀疏度 $K$ 的敏感性分析（默认 $L=64, K=4$）。

| 超参设置 | mAcc (%) | mIoU (%) | 说明 |
|----------|----------|----------|------|
| $L=32$ ($K=4$) | 77.2 | 60.6 | 码本容量不足，表达受限 |
| **$L=64$ ($K=4$)** | **86.9** | **64.4** | 精度与解码开销的最佳平衡 |
| $L=128$ ($K=4$) | 85.1 | 65.5 | mIoU 略涨 1.1%，但定位下降且解码变慢 |
| $K=2$ ($L=64$) | 82.9 | 62.5 | 过稀疏，组合表征能力不足 |
| $K=8$ ($L=64$) | 78.1 | 63.8 | 稀疏度放宽引入语义歧义，定位明显掉点 |

### 关键发现
- **Top-K 滤波不仅省存储，更是核心涨点来源**：相比未做 Top-K 的稀疏提升，加上 Top-K 后存储从 1.0 GB 压缩到 0.1 GB、渲染从 22.0 FPS 提到 29.3 FPS，同时 mIoU 暴涨 +4.4%、mAcc 暴涨 +5.7%，甚至比直接提升完整 512 维 CLIP 特征还要高出 +3.9% mIoU 与 +4.9% mAcc，证明跨视角投票截断确实有效过滤了多视角噪声。
- **2D 稀疏编码占总耗时约 80%，提升本身极快**：在 LERF-OVS 的 Teatime 和 Ramen 场景中，稀疏系数提升每个语义层级仅需 2.5 秒和 1.5 秒，且耗时与原始特征维度无关；真正占大头的是 2D 稀疏编码，但整体仍控制在 1 分钟以内，且比 LangSplat 的 MLP 自编码器快 10 倍以上。
- **小物体表现突出，单查询预处理失败对小基准敏感**：在定性对比中，SCOUP 对 LERF-OVS Kitchen 的“spatula”和 Mip-NeRF360 Counter 的“knife”等小物体分割边界更清晰，印证了按 2D 区域学习码本对大小物体的均衡效应；而在 3D-OVS 的“Bed”场景中，mIoU 略低于基线（87.7% vs 93.0%）是因为 SAM 在预处理阶段未能把“black leather shoe”从白色床单中分离，剔除该单一查询后该场景 mIoU 升至 96.4%。

## 亮点与洞察
- **“先在 2D 降维压缩，再无训练搬运到 3D”的范式反转**：以往工作要么在 3D 做耗时优化，要么先搬运高维稠密特征再想办法在 3D 压缩。SCOUP 抓住 SAM 区域数远少于 3D 高斯数这一结构特点，先在 2D 区域空间完成稀疏码本学习，再用免训练的稀疏提升把系数搬到 3D，同时避开了 3D 光栅化优化开销和大物体主导码本的问题。
- **把 Top-K 稀疏截断重新诠释为多视角共识投票**：常规视角下 Top-K 往往被视为有损压缩，但本文指出跨视角加权聚合后的稀疏权重天然编码了多视角一致性，截断低权重原子反而起到去噪作用，并用熵过滤实验提供了扎实的定量支撑。
- **强可迁移性**：这一“2D 区域稀疏编码 + 渲染权重稀疏提升 + Top-K 投票”框架不局限于 CLIP，原则上可直接推广到 DINOv2、SigLIP 或任意高维 2D 视觉基础模型特征向 3DGS / 4DGS 的高效注册与渲染。

## 局限与展望
- **预处理瓶颈与 VLM 偏见继承**：作者明确指出，虽然 2D→3D 语义重建已压至 1 分钟以内，但前置的 SAM 多尺度分割与 CLIP 特征提取仍占据显著开销；同时，SAM 的分割失误（如 3D-OVS Bed 场景中鞋与床单粘连）和 CLIP 的语义偏见会直接传导至最终 3D 查询结果。
- **依赖视觉外观先验，透明物体表现受限**：稀疏提升直接借用 RGB 训练得到的 3DGS 不透明度与渲染权重，对于玻璃等高透明物体，对应高斯的低不透明度会导致聚合信号弱、语义热图置信度偏低。
- **面向 3D 几何与动态场景的扩展空间**：当前三个 SAM 粒度彼此独立学习码本且仅针对静态 3DGS；后续可探索跨粒度共享/层次化码本以进一步压缩存储，或结合可见性/透明度感知权重改进透明与反光物体的提升质量，以及将该极速提升范式拓展到动态 4DGS 场景。

## 相关工作与启发
- **vs LangSplatV2**：两者在推理端共享相同的「每高斯 $K$ 个稀疏系数 + 场景码本矩阵乘法」表示，因此拥有相同的存储 footprint 与渲染速度；核心区别在于 LangSplatV2 在 3D 高斯空间通过反复光栅化联合优化码本和系数，而 SCOUP 将码本与稀疏码学习完全前移到 2D SAM 区域空间并采用免训练稀疏提升，实现了 400× 以上加速、1/3 显存，且在 LERF-OVS 上 mIoU 高出 +4.5%。
- **vs VALA / Occam's LGS / LUDVIG**：同属利用预训练 3DGS 渲染权重做 2D→3D 提升的路线，构建速度都在分钟级以内；但 LUDVIG 和 VALA 直接提升并存储完整 512 维 CLIP 特征（VALA 甚至要剪掉约 90% 高斯来换速度），导致渲染速度仍比 SCOUP 慢至少 3 倍且存储远高于 0.1 GB，而 Occam's LGS 若配合自编码器又会引入解码开销。SCOUP 在保留全量高斯几何的前提下，以稀疏码提升补齐了免训练路线在存储与渲染吞吐上的最后短板。
- **vs LangSplat**：LangSplat 用 2D MLP 自编码器压缩 CLIP 特征再在 3D 蒸馏，解码慢且有损；SCOUP 用 2D 稀疏编码替代 MLP 自编码器，不仅 2D 编码快 10 倍以上、跨视角一致性更高，还用单次矩阵乘法取代逐像素神经解码，并省去了耗时的 3D 蒸馏训练。

## 评分
- 新颖性: ⭐⭐⭐⭐☆ 把稀疏码本学习从 3D 高斯空间前移至 2D SAM 区域并结合免训练稀疏提升与 Top-K 投票，切入点非常精准巧妙。
- 实验充分度: ⭐⭐⭐⭐☆ 覆盖三大基准，统一同步时钟重测时间、显存与 FPS，消融和熵分析扎实，但 3D-OVS 上略逊于部分基线且缺少代码开源链接。
- 写作质量: ⭐⭐⭐⭐⭐ 动机梳理清晰，问题、方法与实验数据环环相扣，公式简洁且附录补充分析详尽。
- 价值: ⭐⭐⭐⭐⭐ 将 3DLGS 单场景重建从数小时降到 1 分钟以内且不牺牲存储、渲染速度和精度，工程落地价值极高。

<!-- RELATED:START -->

<div class="related-papers" markdown="1">

## 相关论文

- [\[AAAI 2027\] GEC: Graph-Guided Evidence Chain for Zero-Shot 3D Understanding](../../AAAI2027/3d_understanding/gec_graph-guided_evidence_chain_for_zero-shot_3d_understanding.md)
- [\[AAAI 2027\] ParS3R: Feed-Forward Part-Aware Hierarchical Semantic 3D Scene Reconstruction](../../AAAI2027/3d_understanding/pars3r_feed-forward_part-aware_hierarchical_semantic_3d_scene_reconstruction.md)
- [\[AAAI 2027\] CrossSeg3D: Segment 3D Instances Online across Embodiments via Nonlinear Spatiotemporal State Estimation](../../AAAI2027/3d_understanding/crossseg3d_segment_3d_instances_online_across_embodiments_via_nonlinear_spatiote.md)
- [\[NeurIPS 2026\] Instruct-Particulate: Scaling Feed-Forward 3D Object Articulation with Kinematic Control](../../NeurIPS2026/3d_understanding/instruct-particulate_scaling_feed-forward_3d_object_articulation_with_kinematic_.md)
- [\[ICLR 2027\] Argos: Adapt Rich Geometric Priors for Generalizable Online Scene-Change-Detection](argos_adapt_rich_geometric_priors_for_generalizable_online_scene-change-detectio.md)

</div>

<!-- RELATED:END -->
