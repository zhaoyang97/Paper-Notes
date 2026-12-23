---
title: >-
  [论文解读] Do Vision Transformers Need All-to-All Attention? Global Communication Through Elastic Learned Cores
description: >-
  [ICLR 2027][模型压缩][Transformer] 本文提出 VECA（Visual Elastic-Core Attention），通过一小组可学习的弹性「核心（core）」token 替代全连接的 patch-to-patch 自注意力，在保留并逐层更新全部稠密 patch 表征的同时将注意力复杂度从 $O(N^2)$ 降至 $O(N)$，在 7 项全局分类与稠密预测基准中的 6 项超越所有受控线性复杂度基线，并支持推理期无需重训的弹性算力调节。
tags:
  - "ICLR 2027"
  - "模型压缩"
  - "Transformer"
  - "线性注意力"
  - "核心-外围架构"
  - "弹性推理"
  - "视觉表征学习"
---

[![在线阅读](https://img.shields.io/badge/%E5%9C%A8%E7%BA%BF%E9%98%85%E8%AF%BB-papernotes.org-1f6feb?style=flat-square&logo=readthedocs&logoColor=white)](https://papernotes.org/ICLR2027/model_compression/do_vision_transformers_need_all-to-all_attention_global_communication_through_el/)  
📖 在 [papernotes.org](https://papernotes.org/ICLR2027/model_compression/do_vision_transformers_need_all-to-all_attention_global_communication_through_el/) 阅读本文：支持目录导航、公式/图表渲染与全站搜索。

# Do Vision Transformers Need All-to-All Attention? Global Communication Through Elastic Learned Cores

**会议**: ICLR 2027  
**arXiv**: [2605.12491](https://arxiv.org/abs/2605.12491)  
**OpenReview**: [https://openreview.net/forum?id=oYxVTGVK6I](https://openreview.net/forum?id=oYxVTGVK6I)  
**领域**: 模型压缩  
**关键词**: 视觉 Transformer, 线性注意力, 核心-外围架构, 弹性推理, 视觉表征学习  
**网页版**: [https://papernotes.org/ICLR2027/model_compression/do_vision_transformers_need_all-to-all_attention_global_communication_through_el/](https://papernotes.org/ICLR2027/model_compression/do_vision_transformers_need_all-to-all_attention_global_communication_through_el/)  

## 一句话总结
本文提出 VECA（Visual Elastic-Core Attention），通过一小组可学习的弹性「核心（core）」token 替代全连接的 patch-to-patch 自注意力，在保留并逐层更新全部稠密 patch 表征的同时将注意力复杂度从 $O(N^2)$ 降至 $O(N)$，在 7 项全局分类与稠密预测基准中的 6 项超越所有受控线性复杂度基线，并支持推理期无需重训的弹性算力调节。

## 研究背景与动机
标准视觉 Transformer（ViT）依靠所有图像 patch 之间的全连接自注意力，在每一层都能建立全局感受野，从而学到兼具语义与空间对齐的高质量视觉表征。然而，这种全对全（all-to-all）交互会带来 $O(N^2)$ 的计算与显存开销，在 $512 \times 512$ 乃至 $1024 \times 1024$ 等高分辨率稠密预测场景下迅速成为瓶颈。过去为了降低复杂度，研究者主要走两条路线：一类是线性注意力近似（如 Efficient Attention、Flowformer、PolaFormer）或地标近似（如 Nyströmformer），它们通过核技巧或低秩分解绕开精确 softmax，往往损失表达精度或需要额外局部卷积补救；另一类是隐变量中介架构（如 Perceiver IO、Set Transformer），通过少量 latent token 汇集信息，但像 Perceiver IO 那样把图像压缩进固定容量的 latent 瓶颈后再在末端解码，会破坏逐层空间对齐的稠密特征，分辨率一高反而掉点。

由此引出一个根本问题：ViT 之所以强大，究竟是因为任意两个 patch 之间必须直接两两交互，还是只需要某种高效的全局信息交换机制？现有方案的核心矛盾在于「全局通信效率」与「稠密空间表征保真度」难以兼得——去掉全连接交互通常会牺牲高分辨率下的细粒度空间结构，而保留逐层稠密更新似乎又离不开昂贵的 patch-to-patch 矩阵运算。此外，传统骨干网络一旦训练完成，推理计算预算就被固定，无法根据不同分辨率或下游任务的难易程度动态权衡精度与速度。

本文从网络科学中的「核心-外围（core-periphery）」拓扑切入：如果把全部图像 patch 当作外围节点，只引入少量可学习的核心 token 构成全连接团（clique），让所有全局信息都经由核心中转，同时每一层都保留并同步更新全部稠密 patch，就能在保留精确 softmax 注意力的前提下彻底移除 $N \times N$ 的 patch-to-patch 交互。**核心 idea：构建由有序可学习核心 token 介导的块稀疏核心-外围注意力（VECA），配合逐层演化的动态 2D 核心坐标与前缀嵌套采样训练，以线性复杂度保留高质量稠密视觉表征并实现推理期无损弹性计算。**

## 方法详解

### 整体框架
VECA 的目标是在完全移除直接 patch-to-patch 注意力的前提下，让单个视觉骨干同时输出高质量的全局语义特征与空间对齐的稠密 patch 特征，并支持推理期按需调整核心数量。输入 RGB 图像首先经步长卷积切分为 $N = (H/P) \times (W/P)$ 个 $16 \times 16$ patch token（附带固定 2D 网格坐标），随后与从有序核心库中截取的前 $C$ 个激活核心拼接为序列 $X = [R_C; Z]$ 送入 $L$ 层 VECA 编码器块。在每一层中，核心先根据自身特征残差更新连续 2D 坐标并参与 2D 轴向 RoPE 调制，再通过核心-外围块稀疏注意力与 SwiGLU 前馈网络同步更新核心与全部 patch；最终输出首个核心 token $r_1^L$ 作为全局表征（替代 `[CLS]`），并输出全部最终层 patch $Z^L$ 用于分割、深度估计等稠密任务。

```mermaid
%%{init: {'flowchart': {'rankSpacing': 24, 'nodeSpacing': 28, 'padding': 6, 'wrappingWidth': 400, 'subGraphTitleMargin': {'top': 8, 'bottom': 16}}}%%
flowchart TD
    A["输入 RGB 图像<br/>分块嵌入得 N 个 Patch"] --> B["前缀嵌套核心采样<br/>从有序核心库取前 C 个核心<br/>拼接序列 X = [R_C; Z]"]
    subgraph S1["VECA 编码器块（重复 L 层）"]
        direction TB
        C["可学习动态核心坐标<br/>由核心特征残差更新 2D 坐标<br/>联合 Patch 网格做 2D RoPE"] --> D["核心-外围块稀疏注意力<br/>核心看全序列 / Patch 仅看核心<br/>接 SwiGLU FFN 同步更新双流"]
    end
    B --> C
    D --> E["输出表征<br/>首核心 r_1^L（全局）+ Z^L（稠密）"]
```

### 关键设计

**1. 前缀嵌套核心采样：让单一骨干原生支持推理期弹性算力调节**

标准 ViT 和多数隐变量骨干在推理时无法灵活缩放注意力开销，而传统弹性网络（如宽度可调网络）通常要改动通道维度或额外训练路由模块。VECA 维护一个最大容量为 $M=64$ 的有序可学习核心库，按每块 8 个 token 划分为 8 个 chunk；每次前向传播时只需指定激活预算 $C \in \{8, 16, 24, 32, 40, 48, 56, 64\}$，截取前 $C$ 个核心前缀 $R_C = R_M[:C]$ 与全部 $N$ 个 patch 拼接。训练时每个优化步按权重 $(1, 1, 2, 2, 3, 3, 4, 4)$ 随机采样一个 $C$ 并广播到所有分布式进程。

由于激活核心永远是同一个有序库的前缀，靠前的核心在几乎所有预算下都会被激活，因此被迫编码最通用的全局语义与粗粒度场景结构（其中第一个核心 $r_1$ 直接承担 `[CLS]` 角色）；靠后的核心仅在较大预算下启用，自然分工去刻画更局部的物体部件与细粒度边界。这种由粗到细的信息分层使得单个模型在测试时只需切分前缀长度就能平滑权衡速度与精度，且在满预算 $C=64$ 下不损失任何性能（甚至略高于固定预算训练）。

**2. 可学习动态核心坐标：让抽象核心拥有随层演化的空间锚点**

DINOv3 等现代 ViT 依赖 2D 轴向旋转位置编码（2D axial RoPE）来在多分辨率下保持几何一致性，但核心 token 并不对应图像上的固定网格位置——如果干脆不给核心位置编码（如 Perceiver IO），核心在跨分辨率聚合空间信息时就会缺乏几何感知；如果给核心写死静态坐标，又会限制核心追踪不同图像中灵活分布的物体。VECA 为每个核心赋予一组连续的图像与层相关平面坐标：初始坐标在归一化平面 $[-1, 1]^2$ 上通过最远点采样均匀覆盖全图，从第 2 层（$\ell > 0$）开始，每层利用一个轻量线性头 $f_\ell$ 根据核心当前语义特征预测坐标残差，经可学习层标量 $\alpha_\ell$ 缩放后更新无约束坐标并用 $\tanh$ 映射回 $[-1, 1]^2$：

$$\rho_i^{\ell+1} = \rho_i^{\ell} + \alpha_{\ell} f_{\ell}(r_i^{\ell}), \qquad u_i^{\ell+1} = \tanh(\rho_i^{\ell+1})$$

随后，核心动态坐标与 patch 的固定网格坐标拼接在一起，共同输入 2D 轴向 RoPE 调制查询与键向量。这相当于让每个核心既携带语义状态、又维护一个可移动的空间锚点，随网络加深逐步聚焦到特定物体或区域；消融实验表明，固定核心坐标会导致 ADE20K 下降 0.89 mIoU、ImageNet-1K 下降 0.47%。

**3. 核心-外围块稀疏注意力：以线性复杂度保留精确 Softmax 与逐层稠密更新**

以往隐变量方法（如 Perceiver IO）把 patch 压缩进 latent 后就不再在中间层更新 patch，导致高分辨率稠密任务严重退化；而核函数线性注意力又放弃了精确 softmax 的尖锐选择能力。VECA 保留标准 PyTorch SDPA 精确 softmax 算子，仅对注意力连接图施加块稀疏约束：激活核心 $R_C$ 作为查询关注完整序列 $X = [R_C; Z]$（实现核心间全连接与对全图的全局汇总），而全部 $N$ 个 patch $Z$ 作为查询只关注激活核心 $R_C$（彻底置零 $N \times N$ 的 patch-to-patch 块）：

$$R' = \mathrm{Attn}(R_C, X, X), \qquad Z' = \mathrm{Attn}(Z, R_C, R_C)$$

两路输出重新拼接为 $X' = [R'; Z']$ 并通过共享的 SwiGLU 前馈网络，使核心流与完整稠密 patch 流在每一层双向耦合、共同演化。从图论看，该核心-外围网络的交互次数从 $N^2$ 降至 $2NC + C^2$（固定 $C$ 时对 $N$ 严格线性），图直径仅为 2（任意两个 patch 经由两层即可通过核心完成间接通信）。相比 Set Transformer 等每层重置诱导 token 的设计，VECA 的核心跨层持久存在并共享同一套投影与注意力算子，从而在反复交互中自发涌现出按物体与部件分工的语义聚类结构。

### 损失函数 / 训练策略
为严格隔离注意力架构本身的影响，VECA 及所有受控基线均在无标注的 Objects365 图像上，从冻结的同规模 DINOv3 教师模型（`facebook/*-pretrain-lvd1689m` 系列，涵盖 S / S+ / B / L 四档）进行特征蒸馏，不使用任何类别标签。对采样预算 $C$，总损失由首个核心的全局余弦距离损失与全部 patch 的稠密损失（余弦距离加权均方误差，权重 $\lambda_{\mathrm{dense}} = 1.0, \beta_{\mathrm{mse}} = 1.0$）组成，其余核心不施加任何显式教师监督：

$$\mathcal{L}(x, C) = \mathcal{L}_{\mathrm{global}}\!\left(y^{(C)}(x), y^{\star}(x)\right) + \lambda_{\mathrm{dense}}\mathcal{L}_{\mathrm{dense}}\!\left(Z^{(C)}(x), Z^{\star}(x)\right)$$

训练分两阶段在 6 张 NVIDIA L40S GPU（`bfloat16` 混合精度）上完成：第一阶段在 $256 \times 256$ 单分辨率下训练 135 个 epoch（有效批大小 128，学习率 $4 \times 10^{-4}$）；第二阶段在 $\{256, 384, 512, 768\}$ 多分辨率下继续微调 50,000 步（学习率 $8 \times 10^{-5}$）。优化器采用双优化器方案：大部分二维线性层权重使用 NorMuon（$\mu = 0.95$，5 步 Polar Express 正交化，搭配 cautious weight decay），而核心 token、核心坐标、坐标更新层、patch 嵌入与归一化层等参数使用 AdamW。

## 实验关键数据

### 主实验
所有下游评估均采用**冻结骨干 + 线性预测头（linear probing）**协议。ImageNet-1K 在 $256 \times 256$（patch-14 模型为 $252 \times 252$）评估，语义分割（VOC / Context / ADE / Stuff）与单目深度估计（NYUv2 / KITTI）在 $512 \times 512$（patch-14 为 $518 \times 518$）评估。表 1 展示了 ~86M 参数量下的核心对比（受控基线与 VECA 使用完全相同的 DINOv3 蒸馏与多分辨率训练配方）：

| 方法 | 参数量 (M) | IN1K Top-1 ↑ | VOC mIoU ↑ | Context mIoU ↑ | ADE mIoU ↑ | Stuff mIoU ↑ | NYUv2 RMSE ↓ | KITTI RMSE ↓ |
|------|-----------|--------------|------------|----------------|------------|--------------|--------------|--------------|
| DINOv3-B/16（教师） | 85.6 | 83.56 | 87.50 | 57.74 | 51.35 | 48.41 | 0.3684 | 2.6915 |
| ViT-B/16（受控二次基线） | 85.7 | 82.30 | 87.60 | 58.01 | 50.94 | 48.49 | 0.3683 | 2.6121 |
| Set Transformer（64 诱导） | 85.7 | 80.15 | 85.87 | 56.07 | 48.34 | 46.28 | 0.3958 | 2.8072 |
| Perceiver IO（256 隐变量） | 86.1 | 79.49 | 79.05 | 51.18 | 42.50 | 41.23 | 0.4418 | 3.5240 |
| Efficient Attention | 85.7 | 81.24 | 86.40 | 56.85 | 49.47 | 47.13 | 0.3836 | 2.7087 |
| Flowformer | 85.7 | 81.11 | 86.69 | 56.60 | 50.01 | 46.94 | 0.3857 | 2.7355 |
| Hydra Attention | 85.7 | 79.12 | 83.59 | 53.46 | 43.60 | 43.20 | 0.4362 | 2.9828 |
| PolaFormer | 85.7 | 81.85 | 86.74 | 57.27 | 50.07 | 47.54 | 0.3792 | **2.6718** |
| Nyströmformer | 85.7 | 81.34 | 86.48 | 56.86 | 50.08 | 47.26 | 0.3843 | 2.7949 |
| **VECA-B/16 ($C=64$)** | 85.7 | **82.18** | **87.07** | **57.46** | **50.69** | **47.92** | **0.3705** | 2.7252 |

在高分辨率效率方面（表 S.14，$1024 \times 1024$ 单层注意力，L40S 48GB GPU，`bfloat16`，batch size 8），VECA-S / B / L 的 FLOPs 分别比 DINOv3 降低 $5.36\times$、$3.34\times$、$2.79\times$，实测 GPU 延迟分别加速 $2.19\times$（1.57ms → 0.72ms）、$1.86\times$（4.08ms → 2.20ms）和 $1.80\times$（6.07ms → 3.37ms）。扩展到 Large 规模后，VECA-L 在 $768 \times 768$ 下于 Context（60.23 vs 59.70）、ADE（55.54 vs 55.52）和 NYUv2（0.3382 vs 0.3445）上甚至追平或小幅超越教师 DINOv3-L。

### 消融实验
下表汇总了表 2 与图 5 的核心架构及训练策略消融（FLOPs 为 $256 \times 256$ 整网前向开销）：

| 配置 | IN1K Top-1 ↑ | ADE mIoU ↑ | NYUv2 RMSE ↓ | FLOPs (G) | 说明 |
|------|--------------|------------|--------------|-----------|------|
| **VECA-B ($C=64$，嵌套弹性)** | **82.18** | **50.69** | **0.3705** | 28.01 | 完整模型，满预算下无精度代价 |
| 固定预算训练（$C=64$） | 82.14 | 50.66 | 0.3713 | 28.01 | 弹性训练不弱于固定预算训练 |
| 固定核心坐标（$C=64$） | 81.71 | 49.80 | 0.3771 | 28.01 | 去掉动态坐标更新，ADE 掉 0.89 |
| VECA-B ($C=8$) | 80.45 | 44.51 | 0.4330 | 22.65 | 仅用 1/8 核心，分类仍保持 80.45% |
| VECA-CoreOnly ($C=256$) | 80.30 | 49.10 | 0.3857 | 27.13 | 中间层不更新 patch，256 核仍不及完整模型 |
| VECA-CoreOnly ($C=64$) | 71.08 | 40.49 | 0.4584 | 9.39 | 中间层不更新 patch，各项指标断崖式下跌 |
| Perceiver IO (256 latents) | 79.49 | 42.50 | 0.4418 | 23.36 | 固定隐变量瓶颈，稠密任务落后 8.19 mIoU |

此外，在 DAVIS-2017 视频目标分割的跨帧标签传播测试中（表 3，仅用首帧压缩表征作为参考键向后续帧检索传播标签），VECA 的 64 个核心（$25.3\times$ 压缩）取得 49.6 $\mathcal{J}\&\mathcal{F}$，保留了完整 1,620 个稠密 patch 基线（61.2）81.0% 的性能，明显超过同预算的后处理 K-means 聚类中心（44.7，73.0%）与均匀采样（35.5，58.0%）；而中间层不更新 patch 的 VECA-CoreOnly 即使给 256 个核心也几乎完全失效（仅 1.3 $\mathcal{J}\&\mathcal{F}$）。

### 关键发现
- **持续更新稠密 patch 是成败关键**：去掉中间层 patch 更新与核心-patch 交互（VECA-CoreOnly）造成最大跌幅（$C=64$ 时 IN1K 暴跌 11.10%、ADE 掉 10.20 mIoU）；即便只给 8 个核心的完整 VECA-B（80.45%），其分类精度也超过 256 核的 VECA-CoreOnly（80.30%）。
- **高分辨率下优势单调扩大**：从 $256 \times 256$ 升至 $768 \times 768$，VECA 在 ADE20K 上提升 5.37 mIoU、NYUv2 上降低 0.0216 RMSE，在 $768 \times 768$ 全线领先所有线性复杂度基线；相反，Perceiver IO 随分辨率上升出现性能倒退（VOC 从 80.81 降至 78.40）。
- **弹性预算对分类与稠密任务的敏感度不同**：VECA-B 在 ImageNet-1K 上将核心从 64 减半至 32 仅掉 0.16%，降至 $C=8$ 仍保留 80.45%；在 $512 \times 512$ 的 VOC 上，$C=8$ 仅用全注意力 1.6% 的交互次数即可保留 ViT-B/16 95.7% 的 mIoU（83.84 vs 87.60），但 ADE20K 与 NYUv2 等细粒度稠密任务对核心数量更敏感，需要更多核心刻画局部空间细节。
- **无监督涌现语义分工**：在 PartImageNet 测试集上，核心对 patch 的值加权注意力图随深度迅速语义化——$C=64$ 时多对一（M2O）IoU 从第 1 层的 22.08 飙升至第 10 层的 72.98，且 M2O 增幅远超一对一（O2O，17.94 → 26.70），说明增加核心数会让核心自发把物体进一步细分为局部部件。

## 亮点与洞察
- **把「信息瓶颈」改造成「通信枢纽」**：Perceiver 等传统方案把隐变量当作压缩容器，导致空间细节在中间层丢失；VECA 则保留全部稠密 patch 流并把核心纯粹当作图直径为 2 的全局交换机，既保留精确 softmax 又不牺牲高分辨率对齐精度。
- **可微动态 2D 坐标桥接抽象 token 与 RoPE**：用最远点采样初始化 + 每层基于语义特征的残差更新 $\tanh(\rho)$，使没有固定网格位置的 latent token 也能自然接入 2D 轴向 RoPE，这一设计可直接迁移到视频关键帧摘要、3D 多视角融合或任意带有 register/memory token 的视觉架构中。
- **受控公平对比与涌现机制验证**：作者在相同 DINOv3 教师、相同数据与多分辨率协议下重训了 8 个主流高效注意力/二次基线，排除训练配方干扰；并进一步通过 PartImageNet 部件 IoU 和 DAVIS 跨帧传播证明核心不是无意义的缓冲槽，而是具备可复用语义的紧凑物体表征。

## 局限与展望
- **低分辨率下无加速优势**：在 $256 \times 256$（$N=256$）下，额外引入的 $C=64$ 个核心导致投影与 kernel 开销略高于标准注意力，VECA 的 FLOPs 优势从 $384 \times 384$ 起显现，实测 GPU 延迟优势则要到 $512 \times 512$（Base/Large）或 $768 \times 768$（Small）才开始反超。
- **强依赖预训练教师蒸馏**：本文所有主实验均基于冻结 DINOv3 教师在 Objects365 上蒸馏得到，尚未验证从零开始（from scratch）在 ImageNet 监督训练或原生自监督（如 DINO/MAE 目标）下，核心-外围拓扑是否能独立收敛到同等表征质量。
- **下游评测局限于线性探测与静态图像**：目前评测主要覆盖冻结骨干的线性探测，端到端微调（如目标检测、实例分割）以及将核心跨帧/跨视角共享扩展到长视频和多视角 3D 理解，仍是极具潜力的后续方向。

## 相关工作与启发
- **vs Perceiver IO / Set Transformer**：Perceiver IO 将图像压缩进固定 latent 并在末端才解码，分辨率升高后容量瓶颈暴露、稠密任务严重掉点；Set Transformer 的诱导 token 仅限于单层局部存在，缺少跨层持久化语义。VECA 在每一层同时更新核心与全部 patch，且核心跨层持久演化，兼顾了线性复杂度与高分辨率空间保真度。
- **vs PolaFormer / Efficient Attention / Nyströmformer**：这类线性注意力通过核分解或低秩近似替代 softmax（PolaFormer 还需额外 $5 \times 5$ 深度卷积补救局部性），而 VECA 保持精确 softmax 算子并通过稀疏拓扑降复杂度，在 6/7 个基准（及 8 项扩展分类中的 6 项）上超越它们，且原生具备推理期弹性缩放能力。
- **vs MatFormer / MQT（Matryoshka Query Transformer）**：MatFormer 通过切片网络宽度实现弹性推理，MQT 仅在冻结的二次复杂度 CLIP 顶层加单层弹性查询；VECA 将嵌套前缀直接融入主干注意力核心，在全骨干层面同时实现线性复杂度与无损弹性推理。

## 评分
- 新颖性: ⭐⭐⭐⭐☆ 核心-外围稀疏拓扑、动态 2D 核心坐标与前缀嵌套弹性训练的组合简洁有力，直击 ViT 必须全连接交互的默认假设。
- 实验充分度: ⭐⭐⭐⭐⭐ 在严格受控的同教师协议下系统对比了 8 类基线，覆盖 4 种模型规模、4 种分辨率、多任务线性探测、硬件延迟基准与跨帧语义涌现分析。
- 写作质量: ⭐⭐⭐⭐⭐ 问题提出清晰、图示直观、附录给出了完整的 PyTorch 实现与超参细节，可读性与可复现性极强。
- 价值: ⭐⭐⭐⭐☆ 对高分辨率视觉骨干及未来视频/多视角高效全局通信提供了非常干净且可直接落地的架构范式。

<!-- RELATED:START -->

<div class="related-papers" markdown="1">

## 相关论文

- [\[ICLR 2027\] Does the VGGT Family Need All Its Layers?](does_the_vggt_family_need_all_its_layers.md)
- [\[ICLR 2027\] Do We Really Need KL Divergence for On-Policy Distillation of Large Language Models?](do_we_really_need_kl_divergence_for_on-policy_distillation_of_large_language_mod.md)
- [\[NeurIPS 2025\] Uni-LoRA: One Vector is All You Need](../../NeurIPS2025/model_compression/uni-lora_one_vector_is_all_you_need.md)
- [\[NeurIPS 2025\] All You Need is One: Capsule Prompt Tuning with a Single Vector](../../NeurIPS2025/model_compression/all_you_need_is_one_capsule_prompt_tuning_with_a_single_vector.md)
- [\[CVPR 2026\] ThinkingViT: Matryoshka Thinking Vision Transformer for Elastic Inference](../../CVPR2026/model_compression/thinkingvit_matryoshka_thinking_vision_transformer_for_elastic_inference.md)

</div>

<!-- RELATED:END -->
