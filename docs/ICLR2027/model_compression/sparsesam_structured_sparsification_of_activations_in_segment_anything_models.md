---
title: >-
  [论文解读] SparseSAM: Structured Sparsification of Activations in Segment Anything Models
description: >-
  [ICLR 2027][模型压缩][结构化稀疏] 本文提出免训练结构化激活稀疏框架 SparseSAM，通过一次性确定性重排驱动的条纹排序注意力（Stripe-Sort Attention）与残差一致性 MLP（Residual-Consistency MLP）联合加速 SAM 的注意力层与 MLP 层，在保持完整 token 空间网格的前提下实现约 2× 推理加速与 2.8× 显存降低，40% 密度下仅损失 0.004 mIoU。
tags:
  - "ICLR 2027"
  - "模型压缩"
  - "结构化稀疏"
  - "稀疏注意力"
  - "激活压缩"
  - "Segment Anything Model"
  - "推理加速"
---

[![在线阅读](https://img.shields.io/badge/%E5%9C%A8%E7%BA%BF%E9%98%85%E8%AF%BB-papernotes.org-1f6feb?style=flat-square&logo=readthedocs&logoColor=white)](https://papernotes.org/ICLR2027/model_compression/sparsesam_structured_sparsification_of_activations_in_segment_anything_models/)  
📖 在 [papernotes.org](https://papernotes.org/ICLR2027/model_compression/sparsesam_structured_sparsification_of_activations_in_segment_anything_models/) 阅读本文：支持目录导航、公式/图表渲染与全站搜索。

# SparseSAM: Structured Sparsification of Activations in Segment Anything Models

**会议**: ICLR 2027  
**arXiv**: [2605.17633](https://arxiv.org/abs/2605.17633)  
**OpenReview**: [https://openreview.net/forum?id=B30R0qi7Dj](https://openreview.net/forum?id=B30R0qi7Dj)  
**领域**: 模型压缩  
**关键词**: 结构化稀疏、稀疏注意力、激活压缩、Segment Anything Model、推理加速  
**网页版**: [https://papernotes.org/ICLR2027/model_compression/sparsesam_structured_sparsification_of_activations_in_segment_anything_models/](https://papernotes.org/ICLR2027/model_compression/sparsesam_structured_sparsification_of_activations_in_segment_anything_models/)  

## 一句话总结
本文提出免训练结构化激活稀疏框架 SparseSAM，通过一次性确定性重排驱动的条纹排序注意力（Stripe-Sort Attention）与残差一致性 MLP（Residual-Consistency MLP）联合加速 SAM 的注意力层与 MLP 层，在保持完整 token 空间网格的前提下实现约 2× 推理加速与 2.8× 显存降低，40% 密度下仅损失 0.004 mIoU。

## 研究背景与动机
Segment Anything Model（SAM）凭借零样本开放词汇分割能力被广泛用于各类下游视觉任务，但其模块化结构中基于 ViT 的图像编码器占据了超过 99% 的参数与计算量，成为边缘部署与高吞吐服务的瓶颈。现有加速路线各自面临明显障碍：替换轻量编码器（如 MobileSAM、FastSAM、EfficientSAM、EdgeSAM）以及结构化剪枝（如 SlimSAM）需要昂贵的重训练或蒸馏且常伴随精度退化；而直接将面向长序列 LLM 或扩散模型设计的免训练稀疏注意力（如 SpargeAttention、PISA）迁移到 SAM 时，会遭遇严重的架构错配——SAM 编码器中局部窗口块远多于全局块（例如 SAM-L 包含 20 个局部块与 4 个全局块），每个局部窗口注意力头仅有不到 200 个 token，在线动态构造稀疏掩码与重要性估计的开销往往抵消甚至反超计算节省，且完全没有压缩同样占大头的局部块 MLP 计算。

另一方面，试图同时压缩注意力与 MLP 的激活压缩方案同样难以适配高保真分割任务。后训练量化（如 PTQ4SAM、Mix-QSAM、AHCPTQ）受限于 SAM 较小的矩阵分块尺寸（通常 64 到 1024），缩放因子计算与小矩阵核函数启动开销使低比特难以在 GPU 上兑现实测加速；而基于 token 合并的方法（如 ToMe、StructSAM）虽然能缩短序列长度，但密集分割的掩码解码器要求输出保留完整空间分辨率，因此每层必须执行合并与还原（merge-unmerge）循环，频繁的 scatter-gather 访存开销经常让端到端延迟反而更慢，同时激进合并会抹平细粒度边缘特征，导致高压缩率下掩码质量断崖式下跌。

作者通过三项实证分析找到了破局切入点：其一，分割精度更依赖保持全图范围的空间覆盖多样性而非局部连续前景，确定性重排可将稠密注意力分解为空间均匀分布的块稀疏结构；其二，对编码器输出做 $k$-means 聚类替换实验表明，即使将 4096 个 token 压缩至 $k=128$ 个聚类中心（约 3%），COIFT 上仍保留 93% 的基线 mIoU，说明解码器更依赖区域间的特征对比度而非每个 patch 的精确表示；其三，SAM 的 MLP 更新幅度 $\|\Delta_{\mathrm{MLP}}\|_2$ 高度偏斜且与 token 特征独特性强正相关（$\rho \approx 0.62\text{--}0.78$），大多数平滑背景 token 几乎只沿残差支路传播。**核心 idea：在首层利用无参数的 Sobel 梯度排序与确定性 Z-order / 条纹交错重排一次性构建跨层复用的静态 token 序列，据此同步驱动融合 CUDA 核函数的静态块稀疏注意力（Stripe-Sort Attention）以及仅对高信息量前缀执行前馈计算、其余 token 走残差旁路的残差一致性 MLP（Residual-Consistency MLP），在不丢失 token 空间身份且零动态掩码开销的条件下联合加速注意力与 MLP。**

## 方法详解

### 整体框架
SparseSAM 面向预训练 SAM 图像编码器执行免训练推理加速：输入图像经首层特征提取后，仅需执行一次轻量级梯度显著性排序与确定性条纹交错重排，生成跨所有编码器层复用的静态置换索引。随后在每一个 Transformer 块（涵盖局部窗口块与全局注意力块）中，特征沿该固定排列分别进入条纹排序注意力（以静态 A 形块稀疏模式与自定义多尺寸分块 CUDA 核函数完成融合相对位置偏置的稀疏注意力）和残差一致性 MLP（仅将高重要度前缀 token 送入 MLP 更新，其余低重要度 token 沿残差支路直接前传），最后保持完整空间 token 网格送入原始掩码解码器输出分割掩码。

```mermaid
%%{init: {'flowchart': {'rankSpacing': 24, 'nodeSpacing': 28, 'padding': 6, 'wrappingWidth': 400}}}%%
flowchart TD
    A["输入图像与首层特征"] --> B["梯度显著性排序与条纹交错重排<br/>首层一次性生成跨层复用静态置换"]
    B --> C["条纹排序注意力<br/>静态 A 形块稀疏 + 融合相对位置偏置 CUDA 核"]
    C --> D["残差一致性 MLP<br/>高信息前缀进 MLP，其余走残差旁路"]
    D -->|逐层复用同一静态置换| C
    D --> E["完整空间分辨率特征 → SAM 掩码解码器"]
```

### 关键设计

**1. 梯度显著性排序与条纹交错重排：一次性构建兼顾信息密度与全图覆盖的静态置换**

动态稀疏注意力在 SAM 局部窗口（每头 $\le 196$ 个 token）上失效的根源在于每层在线选块和建掩码的管理开销过高，而单纯按显著性排序又容易让前景区域聚集在序列开头，导致截断或分块后丢失全图空间覆盖。SparseSAM 在首层引入完全确定、无参数的排序与交错流程：先利用 Z-order（Morton）空间填充曲线保持二维邻域局部性，并用固定 $3\times 3$ 水平/垂直 Sobel 卷积核在通道维度求和计算单通道梯度幅值图作为信息密度代理：

$$\mathbf{M}[i,j] = \sqrt{(\mathbf{S}_x * \mathbf{X})^2[i,j] + (\mathbf{S}_y * \mathbf{X})^2[i,j]}$$

高梯度位置对应物体边界与复杂纹理，低梯度位置对应平滑背景。按 $\mathbf{M}$ 降序排列得到基础置换 $\pi$ 后，作者进一步将其重塑为 $(N/G)\times G$ 矩阵 $\mathbf{T}$（满足 $\mathbf{T}[t,g] = \pi[t\cdot G + g]$）并取转置展平得到最终扫描序 $\sigma = \operatorname{flatten}(\mathbf{T}^\top)$。这种条纹交错方式每隔 $G$ 个元素取样一次，使重排后的每个子块都包含均匀覆盖整幅图像的半分辨率相位偏移视图，既避免前景扎堆，又只需在首层计算一次并在整个编码器所有层静态复用，几乎消除逐层调度成本。

**2. 条纹排序注意力：以静态 A 形块稀疏与自定义灵活分块 CUDA 核加速局部与全局注意力**

在 $\sigma$ 重排后的序列上，原本稠密的 $N\times N$ 注意力矩阵自然呈现出由高显著性全局前缀列与局部带状对角线组成的静态 A 形块稀疏结构（对第 $i$ 个查询块，仅计算前 $\lfloor r T_{\text{col}} \rfloor$ 个全局键块及自身对角块 $j=i$，其中 $r$ 为密度比），无需任何运行时动态掩码搜索、语义聚类或在线排序。由于每个子视图仍保持全图空间分布且完整保留了所有键值 token 的身份，即使在 25% 密度（75% 稀疏率）下也能维持接近稠密模型的上下文表达。

针对 SAM 特有的工程瓶颈，作者将条纹排序注意力实现为完全融合的自定义 FlashAttention-2 风格 CUDA 核函数。一方面，标准 FlashAttention / FlashInfer 采用固定 $128\times 128$ 分块，在 SAM 局部窗口（最多 196 个 token）上利用率极低，因此该核函数采用灵活分块策略：局部层使用 $32\times 32$ 分块、全局层使用 $128\times 128$ 分块，同时保持 `mma.sync.aligned.m16n16k16` Tensor Core 高效执行；另一方面，核函数将 SAM 必需的分解式二维相对位置偏置 $\mathbf{B}[q,k] = \mathbf{B}^H[q, k_{\text{row}}] + \mathbf{B}^W[q, k_{\text{col}}]$ 通过置换索引 $\sigma_Q, \sigma_K$ 直接融合进在线 softmax 累加循环中，避免中间张量 scatter 写回与额外核函数启动。

**3. 残差一致性 MLP：按复用排序路由高信息前缀并由残差支路保持背景特征几何**

在 SAM 占多数的局部块中，MLP 与注意力共同构成双瓶颈，仅稀疏化注意力无法释放全部端到端加速潜力；而传统 token 合并在进出 MLP 时反复执行 merge-unmerge，既增加访存开销又破坏细粒度边缘。基于“解码器更看重区域间对比度、且 SAM 的 MLP 更新幅度高度集中在高独特性前景/边界 token 上”的观察，残差一致性 MLP 直接复用基础排序 $\pi$，将重排后的序列切分为保留集 $\mathbf{X}_k$（高秩前缀）与残差集 $\mathbf{X}_r$，仅对保留集执行昂贵的 MLP 变换，其余 token 跳过 MLP 沿轻量化残差通路前传：

$$\mathbf{Y}_k = \mathbf{X}_k + \mathrm{MLP}(\mathrm{LN}(\mathbf{X}_k)), \quad \mathbf{Y}_r = \mathrm{LN}(\mathbf{X}_r)$$

该设计保留了全部 token 的空间位置与低秩信息流，使处理后的 token 间相似度几何结构与稠密基线高度一致，同时免除了 token 合并所需的相似度匹配与还原开销。作者还指出，这种空间选择性源于密集预测预训练的归纳偏置——在采用图像级对比学习训练的 Perception Encoder（PE-Core-L14-336）中，深层 MLP 更新趋于全图均匀，因此该机制专为密集分割骨干设计。

### 损失函数 / 训练策略
SparseSAM 主体为完全免训练（training-free）推理框架，无需任何权重微调即可直接部署在官方 SAM-B、SAM-L、SAM-H 及 SAM2（HQ-Hiera-L）权重上。此外，在极低密度（25% 或 50%）场景下，作者验证了可选的轻量级恢复策略：冻结其余参数，仅对 SparseSAM 的 MLP 层进行约 15 分钟微调，即可在不改变推理延迟的前提下进一步收窄与稠密基线的精度差距。

## 实验关键数据

### 主实验

下表汇总了 MS-COCO（DINO 检测框提示）上不同压缩方案在 SAM-B、SAM-L、SAM-H 的零样本分割精度（mAP）与单卡 NVIDIA A100 推理加速比（$\circ$ 表示仅压缩注意力，$\bullet$ 表示联合压缩注意力与 MLP）：

| 方法 | 密度 | SAM-B mAP | SAM-B 加速 | SAM-L mAP | SAM-L 加速 | SAM-H mAP | SAM-H 加速 |
|------|------|-----------|------------|-----------|------------|-----------|------------|
| Base（稠密基线） | 100% | 0.468 | ×1.00 | 0.495 | ×1.00 | 0.499 | ×1.00 |
| $\circ$ SpargeAttention | 25% | 0.447 | ×1.25 | 0.461 | ×1.23 | – | – |
| $\circ$ SpargeAttention | 50% | 0.463 | ×1.24 | 0.491 | ×1.21 | – | – |
| $\circ$ PISA | 25% | 0.455 | ×0.73 | 0.483 | ×0.68 | 0.486 | ×0.69 |
| $\circ$ PISA | 50% | 0.465 | ×0.72 | 0.494 | ×0.67 | 0.498 | ×0.65 |
| $\circ$ SparseSAM（本文） | 25% | 0.459 | ×1.63 | 0.487 | ×1.64 | 0.494 | ×1.28 |
| $\circ$ SparseSAM（本文） | 50% | 0.467 | ×1.55 | 0.494 | ×1.57 | 0.499 | ×1.22 |
| $\bullet$ ToMe | 25% | 0.403 | ×0.83 | 0.425 | ×0.86 | 0.430 | ×0.80 |
| $\bullet$ ToMe | 50% | 0.467 | ×0.74 | 0.494 | ×0.75 | 0.498 | ×0.64 |
| $\bullet$ StructSAM | 25% | 0.306 | ×0.86 | 0.318 | ×0.89 | 0.318 | ×0.94 |
| $\bullet$ StructSAM | 50% | 0.422 | ×0.71 | 0.445 | ×0.74 | 0.451 | ×0.79 |
| $\bullet$ SparseSAM（本文） | 25% | 0.451 | ×2.15 | 0.468 | ×2.05 | 0.472 | ×1.59 |
| $\bullet$ SparseSAM（本文） | 50% | 0.459 | ×1.89 | 0.482 | ×1.83 | 0.487 | ×1.40 |

在细粒度高保真分割基准 HQ-44K（DIS5K-VD、COIFT、ThinObject5K-TE、HRSOD）上，SparseSAM 在高压缩比下同样显著领先动态稀疏与 token 合并基线：

| 方法 | 密度 | DIS5K-VD mIoU | COIFT mIoU | ThinObject5K mIoU | HRSOD mIoU | 平均加速范围 |
|------|------|---------------|------------|-------------------|------------|--------------|
| Base Model | 100% | 78.63 | 94.55 | 89.56 | 92.91 | ×1.00 |
| $\circ$ SpargeAttn | 25% | 73.48 | 91.67 | 84.94 | 90.99 | ×1.24–1.26 |
| $\circ$ PISA | 25% | 76.79 | 93.37 | 87.74 | 92.18 | ×0.70–0.72 |
| $\circ$ SparseSAM（本文） | 25% | 77.13 | 93.83 | 88.68 | 92.41 | ×1.63–1.75 |
| $\circ$ SparseSAM（本文） | 50% | 78.38 | 94.44 | 89.40 | 92.83 | ×1.56–1.67 |
| $\bullet$ ToMe | 50% | 69.69 | 90.33 | 84.17 | 87.98 | ×0.81–0.84 |
| $\bullet$ GradToMe | 25% | 54.97 | 75.22 | 69.76 | 76.19 | ×0.74–0.77 |
| $\bullet$ SparseSAM（本文） | 25% | 74.79 | 91.79 | 85.95 | 91.29 | ×2.02–2.12 |
| $\bullet$ SparseSAM（本文） | 50% | 77.56 | 93.12 | 87.82 | 92.40 | ×1.81–1.89 |
| $\bullet$ SparseSAM (+15m FT) | 25% | 76.92 | 93.01 | 88.05 | 91.96 | ×2.02–2.12 |
| $\bullet$ SparseSAM (+15m FT) | 50% | 78.28 | 93.97 | 89.41 | 92.71 | ×1.81–1.89 |

### 消融实验

下表整理了轻量级 MLP 微调恢复（表 3）以及迁移至 SAM2 HQ-Hiera-L 骨干（表 4）的定量结果：

| 实验维度与配置 | 密度 | DIS5K-VD | COIFT | HRSOD | ThinObject5K | 延迟 / 说明 |
|----------------|------|----------|-------|-------|--------------|-------------|
| SAM Base（表 3） | 100% | 78.63 | 94.55 | 92.91 | – | 50.23–55.02 ms |
| SparseSAM 免训练 | 25% | 74.79 | 91.79 | 91.29 | – | 24.90–26.69 ms |
| SparseSAM + 15 分钟 MLP 微调 | 25% | 76.92 | 93.01 | 91.96 | – | 24.90–26.69 ms（延迟不变） |
| SparseSAM + 15 分钟 MLP 微调 | 50% | 78.28 | 93.97 | 92.71 | – | 27.79–29.31 ms（近基线） |
| SAM2 HQ-Hiera-L（表 4） | 100% | 75.3 mIoU | 95.1 mIoU | 90.9 mIoU | 90.3 mIoU | 稠密基线 |
| SAM2 + SparseSAM | 50% | 76.1 mIoU | 95.1 mIoU | 91.6 mIoU | 91.3 mIoU | 精度持平或小幅超越基线 |
| SAM2 + SparseSAM | 30% | 76.7 mIoU | 94.6 mIoU | 92.5 mIoU | 91.2 mIoU | 仅 COIFT 微降 0.5 |

### 关键发现
- **内容感知排序是极端压缩下的主因，条纹交错保障细长目标**：在 SAM-HQ ViT-L 的置换消融中（图 9），高密度（$r=0.75$）下各变体相近；但在低密度（$r=0.25$）下，去掉内容感知排序（`w/o sort`）导致 ThinObject5K 暴跌 0.038 mIoU、COIFT 下降 0.022 mIoU；去掉条纹交错（`w/o interleave`）则导致细长结构集 DIS5K-VD 下降多达 0.020 mIoU。
- **动态掩码与 token 合并在 SAM 上均出现负加速**：PISA（×0.65–0.73）、ToMe（×0.51–0.86）与 StructSAM（×0.71–0.94）在多数设定下比稠密基线更慢，直接印证了 SAM 局部窗口小、分辨率需逐层还原的架构敏感性；SparseSAM 凭借静态置换与灵活分块融合核成为唯一在全密度区间稳定实现 1.4×–2.16× 加速的方法，同时降低 2.8× 峰值显存。
- **不同 GPU 与批大小的扩展性良好**：附录 A.4 显示在 A100 与 RTX 3090 上、批大小从 1 增至 8 时，联合压缩均显著快于仅压缩注意力，A100 上吞吐加速随批大小增至 ×2.05，RTX 3090 上达 ×1.57。
- **向非分割对比学习骨干迁移存在明确边界**：在 PE-Core-L14-336 上可视化每层 $\|\Delta_{\mathrm{MLP}}\|_2$ 发现，其除第 0 层外中深层 MLP 更新在全图趋于均匀，导致残差一致性 MLP 失效；但在 ImageNet 分类上保留 Stripe-Sort Attention 并改配传统 token merging 仍可获得 1.4× 加速并保持接近 0.835 的 Top-1 准确率。

## 亮点与洞察
- **针对 SAM 架构痛点的精准“去动态化”设计**：与照搬 LLM 稀疏注意力不同，作者先通过延迟画像发现 SAM 局部块占比高且单头仅 <200 token，从而放弃在线搜索、改用首层一次性 Sobel 排序 + 条纹交错驱动全网静态块稀疏，把管理开销压到近乎为零。
- **面向小窗口的融合 CUDA 核与位置偏置内嵌**：在算法与系统协同上，针对局部窗口（$\le 196$ token）定制 $32\times 32$ 分块并将分解式二维相对位置偏置直接融合进 FlashAttention-2 在线 softmax 流程，解决了常规 FlashAttention 在视觉局部窗口上“有理论稀疏无实测加速”的顽疾。
- **从解码器几何需求反推 MLP 稀疏化**：通过 $k$-means 聚类替换与更新范数相关性分析揭示“SAM 解码器依赖区域间对比而非逐 token 精细更新”，使无需 merge-unmerge 的残差旁路路由顺理成章；该思路可迁移至其他密集预测 ViT（如深度估计、全景分割、视频分割 SAM2）。

## 局限与展望
- **静态排序内容感知能力有限且不随层演化**：排序仅在第一层基于低级图像梯度（Sobel）一次性计算，无法捕捉深层语义变化；作者在结论中也指出，探索轻量级混合动态策略以及面向不同层级的自适应 MLP 路由比例（layer-adaptive routing）是重要后续方向。
- **对预训练归纳偏置有依赖**：残差一致性 MLP 依赖密集预测模型在深层保持空间前景选择性，对全局对比学习预训练骨干（如 Perception Encoder）不适用，跨任务通用性需要针对性替换 MLP 压缩模块。
- **硬件后端与细节覆盖有限**：当前自定义核函数主要面向 NVIDIA CUDA GPU（A100 / RTX 3090）评测，尚未覆盖移动端 OpenCL、Metal 或专用 DSP；此外，正文部分表述存在细节口径不一致（例如 Table 2 中 ToMe 50% 密度对应数值与正文叙述略有出入，附录 Table 7 标题将密度记作 Sparsity，引用时需结合原文核对）。

## 相关工作与启发
- **vs SpargeAttention / PISA（动态稀疏注意力）**：两者在每层在线估计块重要度或用泰勒展开近似，且仅压缩注意力层；SparseSAM 用首层静态重排与 A 形掩码消除逐层搜索开销，并通过残差一致性 MLP 补齐局部块 MLP 瓶颈，在 SAM 上实测速度与低密度精度全面占优。
- **vs ToMe / StructSAM（Token 合并）**：两者通过合并冗余 token 同时缩短注意力与 MLP 序列，但在分割任务中每层必须做 unmerge 恢复空间分辨率，导致 scatter-gather 开销反超收益且细长目标掉点严重；SparseSAM 始终保留完整 token 空间网格，以残差旁路替代合并，避免了还原开销与结构失真。
- **vs MobileSAM / FastSAM / SlimSAM / PTQ4SAM（轻量重训与量化）**：轻量替代与剪枝需要重新训练或蒸馏且改变原模型权重，后训练量化在 SAM 小矩阵上难以换取实测 GPU 加速；SparseSAM 完全免训练即可即插即用于官方 SAM/SAM2 权重，同时支持 15 分钟轻量微调进一步恢复精度。

## 评分
- 新颖性: ⭐⭐⭐⭐☆ 从 SAM 局部窗口与解码器对比度机制出发提出静态条纹重排与残差一致性 MLP，算法-系统协同思路清晰巧妙。
- 实验充分度: ⭐⭐⭐⭐☆ 覆盖 MS-COCO（三检测器×三模型规模）、HQ-44K、SAM2、多 GPU 吞吐与反例骨干分析，实证扎实。
- 写作质量: ⭐⭐⭐⭐☆ 动机剖析与方法逻辑连贯易懂，但文中有少数表格与正文数字口径的小瑕疵（如 Table 2 与正文引用、Table 7 列名）。
- 价值: ⭐⭐⭐⭐⭐ 免训练即可在官方 SAM / SAM2 权重上获得约 2× 实测加速与 2.8× 显存节省，工程落地与后续研究参考价值很高。

<!-- RELATED:START -->

<div class="related-papers" markdown="1">

## 相关论文

- [\[ECCV 2024\] PQ-SAM: Post-training Quantization for Segment Anything Model](../../ECCV2024/model_compression/pq-sam_post-training_quantization_for_segment_anything_model.md)
- [\[CVPR 2026\] CAR-SAM: Cross-Attention Reconstruction for Post-Training Quantization of the Segment Anything Model](../../CVPR2026/model_compression/car-sam_cross-attention_reconstruction_for_post-training_quantization_of_the_seg.md)
- [\[ICLR 2027\] ReCal: Calibrating Structured Pruning for On-Policy Distillation Recovery](recal_calibrating_structured_pruning_for_on-policy_distillation_recovery.md)
- [\[ICML 2025\] SepLLM: Accelerate Large Language Models by Compressing One Segment into One Separator](../../ICML2025/model_compression/sepllm_accelerate_large_language_models_by_compressing_one_segment_into_one_sepa.md)
- [\[ICLR 2026\] INSTANT: Compressing Gradients and Activations for Resource-Efficient Training](../../ICLR2026/model_compression/instant_compressing_gradients_and_activations_for_resource-efficient_training.md)

</div>

<!-- RELATED:END -->
