---
title: >-
  [论文解读] Rethinking Generative Image Compression at Extremely Low Bitrates
description: >-
  [ICLR 2027][图像生成][生成式图像压缩] 本文揭示了现有生成式图像压缩编解码器在推向极低码率（逼近 0 bit）时普遍出现的「语义坍缩」现象及其根源，提出构建在冻结 DINOv3 表征自编码器（RAE）空间、并直接对压缩条件做语义对齐的扩散编解码器 RAE-CoD，在 MSCOCO-30K 的 0.001–0.008 bpp 区间将五模型 VFM 相对特征 MSE 与 Fréchet 距离比分别降低至少 25.7% 和 69.1%，甚至在 16 bit 下仍能保持高语义可识别性与自然结构。
tags:
  - "ICLR 2027"
  - "图像生成"
  - "生成式图像压缩"
  - "极低码率"
  - "表征自编码器"
  - "扩散模型"
  - "语义坍缩"
---

[![在线阅读](https://img.shields.io/badge/%E5%9C%A8%E7%BA%BF%E9%98%85%E8%AF%BB-papernotes.org-1f6feb?style=flat-square&logo=readthedocs&logoColor=white)](https://papernotes.org/ICLR2027/image_generation/rethinking_generative_image_compression_at_extremely_low_bitrates/)  
📖 在 [papernotes.org](https://papernotes.org/ICLR2027/image_generation/rethinking_generative_image_compression_at_extremely_low_bitrates/) 阅读本文：支持目录导航、公式/图表渲染与全站搜索。

# Rethinking Generative Image Compression at Extremely Low Bitrates

**会议**: ICLR 2027  
**arXiv**: [2609.39315](https://arxiv.org/abs/2609.39315)  
**OpenReview**: [https://openreview.net/forum?id=FoWmPowLwj](https://openreview.net/forum?id=FoWmPowLwj)  
**代码**: [https://github.com/LuizScarlet/RAE-CoD](https://github.com/LuizScarlet/RAE-CoD)  
**领域**: 图像生成  
**关键词**: 生成式图像压缩, 极低码率, 表征自编码器, 扩散模型, 语义坍缩  
**网页版**: [https://papernotes.org/ICLR2027/image_generation/rethinking_generative_image_compression_at_extremely_low_bitrates/](https://papernotes.org/ICLR2027/image_generation/rethinking_generative_image_compression_at_extremely_low_bitrates/)  

## 一句话总结
本文揭示了现有生成式图像压缩编解码器在推向极低码率（逼近 0 bit）时普遍出现的「语义坍缩」现象及其根源，提出构建在冻结 DINOv3 表征自编码器（RAE）空间、并直接对压缩条件做语义对齐的扩散编解码器 RAE-CoD，在 MSCOCO-30K 的 0.001–0.008 bpp 区间将五模型 VFM 相对特征 MSE 与 Fréchet 距离比分别降低至少 25.7% 和 69.1%，甚至在 16 bit 下仍能保持高语义可识别性与自然结构。

## 研究背景与动机
基于学习的图像压缩虽然能通过熵编码不断逼近率失真极限，但在极低码率下最小化像素失真只会导致过度平滑的模糊图像。近年来，生成式图像压缩引入对抗训练或扩散先验（如 HiFiC、PerCo、CoD、AEIC-ME、ResULIC 等）以在低码率下合成视觉逼真的重建结果。然而，现有研究几乎都停留在各自方法设定的最低工作码率之上，对于「工作码率下限到 0 bit」这段极限区间的行为缺乏系统性探索。理论上，随着码率趋近于零，编解码器必然丢失源图像的实例级细节，但一个具备生成先验的解码器仍应能从自然图像分布中采样出结构完整、语义可辨的画面，理想曲线应表现为语义可识别性与自然度保持高位，而与源图像的一致性平滑下降。

当作者将代表性生成式编解码器推向常规码率之下时，却观察到了完全不同的失效模式——**语义坍缩（semantic collapse）**：在码流尚未归零之前，物体就发生严重畸变、显著实体消失、画面彻底退化为既不忠实于原图也无法辨认的怪异结构。作者将现有方法按主导监督信号拆为「重建驱动」与「扩散驱动」两类进行剖析，定位出两个根源。一方面，重建驱动方法（GAN 编解码器与一步扩散编解码器）高度依赖 MSE 和 LPIPS 等重建损失，作者在 AEIC-ME 解码器特征上的梯度几何分析表明，MSE 与 LPIPS 彼此一致，但它们的梯度方向与 CLIP、DINOv2 等五个视觉基础模型（VFM）的语义目标几乎正交，且码率越低、出现负梯度夹角的频率越高，微调极端测试中 MSE 倾向模糊、LPIPS 产生结构性伪影，都在与语义保持背道而驰。另一方面，在扩散驱动方法中，作者用零样本反向信道编码协议 DiffC 公平对比了像素空间（Pixel-DiT）、重建导向 VAE 空间（VAE-DiT）与表征自编码器空间（RAE-DiT）的同规模 DDT-XL 模型，发现像素与 VAE 扩散空间分别擅长高码率失真与中等码率感知，但在极低码率下语义保持效率很差（ImageNet 线性探测显示 SD2.1 VAE 潜变量 Top-1 仅 5.62%，而五个 VFM 均在 77.7%–86.5% 之间），唯有 RAE 空间能将语义结构维持到极低码率。

基于上述诊断，既然极低码率下的核心瓶颈在于「目标函数与语义冲突」以及「扩散所在空间缺乏语义结构」，解决之道就不应再在像素或重建 VAE 空间里堆叠像素/感知损失。**核心 idea：将面向压缩的扩散模型直接构建在冻结 DINOv3 表征自编码器（RAE）的语义潜空间中，用融合表征与像素特征的深度潜编解码器产出极低码率条件，并舍弃重建损失、直接在表征空间内用余弦对齐目标监督压缩条件，从而用「源一致性平滑退化、语义质量始终稳定」取代突兀的语义坍缩。**

## 方法详解

### 整体框架
RAE-CoD 由三个核心部分串联而成：冻结的表征自编码器（RAEv2，基于 DINOv3-L/16 编码器与 28 层 Transformer 解码器）、深度压缩潜编解码器（Deep Compression Latent Codec），以及条件解耦扩散 Transformer（Conditional DDT）。编码端将冻结 RAEv2 提取的干净表征特征与轻量卷积像素编码器提取的像素特征拼接，经深度下采样得到主潜变量与 4-bit 向量量化的超潜变量；解码端先由潜解码器恢复 $1/16$ 分辨率的条件特征，再驱动条件 DDT 在表征空间内通过流匹配采样生成干净表征，最后由冻结的 RAEv2 解码器映射回 RGB 像素图像。所有训练目标均在表征空间内完成，不引入像素 MSE 或 LPIPS 重建损失。

```mermaid
%%{init: {'flowchart': {'rankSpacing': 24, 'nodeSpacing': 28, 'padding': 6, 'wrappingWidth': 400}}}%%
flowchart TD
    I["输入图像 256×256"] --> E1["冻结 RAEv2 编码器<br/>DINOv3-L/16 提取干净表征"]
    I --> E2["卷积像素编码器<br/>补充像素级空间特征"]
    E1 --> C["深度压缩潜编解码器<br/>双编码器融合 + 1/32主潜变量 + 4-bit VQ超潜变量"]
    E2 --> C
    C --> Cond["解码压缩条件<br/>1/16 分辨率 256 tokens"]
    Cond -->|训练期直接语义对齐| Aux["表征空间流匹配与直接语义对齐<br/>全层 FM + 早层 REPA + 辅助余弦对齐"]
    Cond --> DDT["条件解耦扩散 Transformer<br/>DDT 编码器自条件 + x-prediction 解码"]
    DDT -->|100步 Euler + 内部引导| Xhat["预测干净表征 1024×16×16"]
    Xhat --> Dec["冻结 RAEv2 解码器<br/>重建 256×256 RGB 图像"]
```

### 关键设计

**1. 表征自编码器潜空间（RAE Space）：用预训练语义表征取代像素与重建 VAE 空间**

作者在 DiffC 分析中发现，传统像素空间和重建导向的 VAE 潜空间本身并不按语义组织信息，一旦码率被压到 0.01 bpp 以下，扩散去噪器很难仅靠微弱条件维持物体身份和场景合理性。为此，RAE-CoD 直接沿用预训练的 RAEv2 框架作为工作空间：利用冻结的 DINOv3-L/16 编码器，抽取第 $\{11, 13, 15, 17, 19, 21, 23\}$ 层 patch token 做平均并叠加末层全局均值，再经通道标准化得到 $1/16$ 分辨率（对 $256\times 256$ 输入即 $1024\times 16\times 16$）的干净表征目标 $x_0$。

在推理生成阶段，扩散模型只需在这个紧凑且高度语义化的表征空间中预测 $\hat{x}_0$，再交给冻结的 28 层 Transformer RAEv2 解码器还原为像素。这种设计让扩散模型天然享有强语义先验：即便条件码流极短甚至几乎退化为无条件采样，生成出的表征依然落在自然图像语义流形内，从根本上避免了重建空间里的畸变与坍缩。

**2. 深度压缩潜编解码器（Deep Compression Latent Codec）：双编码器互补与 4-bit VQ 超潜变量**

常规神经图像编解码器的熵瓶颈层较浅，难以把码率稳定压到 $0.001$ bpp 附近，且在极低码率下传统的分解式超先验（factorized hyperprior）本身就会吃掉大量比特。RAE-CoD 将熵瓶颈大幅加深：在输入侧同时接收冻结 RAEv2 编码器的语义特征和四阶段卷积像素编码器（Inception 风格深度卷积与门控通道混合）的像素特征，拼接后经一次下采样产生 $1/32$ 分辨率的主潜变量 $y$（$256\times 8\times 8$），再经两次下采样产生 $1/128$ 分辨率的超潜变量 $z$（$256\times 2\times 2$）。

为防止超潜变量在极低码率下喧宾夺主，作者放弃了连续分解熵模型，转而用 4-bit（16 项）向量量化码本对 $z$ 编码，使 $2\times 2$ 空间位置上的超潜变量固定只占 16 bit（对 $256\times 256$ 图像恰好是 $0.000244$ bpp）。主潜变量 $y$ 则采用标量量化配合四步四叉树空间上下文高斯熵模型编码，解码时将 $\hat{y}$ 与 $\hat{z}$ 融合并上采样回 $1/16$ 分辨率（$1152\times 16\times 16$，展平为 256 个条件 token）。当进一步推到极限的 16-bit 工作点时，甚至可以直接丢弃主潜变量 $y$，仅靠这 16 bit 的超潜变量条件来引导场景级语义。

**3. 条件解耦扩散 Transformer（Conditional DDT）：复用预训练表征扩散先验与内部引导**

从头训练一个覆盖极低码率的扩散解码器成本高且难以习得强自然图像先验。RAE-CoD 直接从预训练的 RAEv2 DDT（约 875.4M 参数，含 28 层宽度 1440 的编码器与 2 层宽度 2048 的宽解码头）初始化，将原有的类别条件接口替换为上述潜编解码器输出的 256 个条件 token。噪声表征 token、时间步 token 与投影后的条件 token 拼接后送入深层 Transformer 编码器，生成低频自条件 $c_{\mathrm{low}}$，再由浅而宽的解码头通过 $x$-prediction 直接预测干净表征 $\hat{x}_0$。

在采样阶段，RAE-CoD 不使用常规的无分类器引导（CFG），而是复用训练期早层 REPA 头输出的较弱预测 $x_{\mathrm{base}}$，在 100 步时间偏移 Euler 采样（time shift 为 8）的 $t\in[0.1,1]$ 区间执行内部引导 $x_{\mathrm{base}}+1.78\cdot(x_{\mathrm{full}}-x_{\mathrm{base}})$。由于编解码器条件只在采样前解码一次并在全部 100 步复用，整个解码过程既保留了强生成质量，又避免了额外条件重算开销。

**4. 表征空间流匹配与直接语义对齐（Direct Semantic Alignment）：消除重建损失的梯度冲突**

如果仅依赖扩散流匹配损失 $\mathcal{L}_{\mathrm{FM}}$ 和挂在 DDT 编码器第 8 层后的早层表征对齐损失 $\mathcal{L}_{\mathrm{REPA}}$ 向潜编解码器回传梯度，由于两者都经过随机加噪的扩散状态 $x_t=(1-t)x_0+t\epsilon$，在极强码率瓶颈下提供给编解码器的学习信号会变得模糊、高方差。若按传统做法给条件加像素 MSE 重建辅助损失，又会重新引入前文发现的梯度冲突。

因此，作者在训练期给解码条件 $c$ 接上一个轻量 token 级辅助 MLP（$1152\to 1024\to 1024$），直接最小化其输出与冻结 DINOv3 干净目标 $x_0$ 之间的余弦距离 $\mathcal{L}_{\mathrm{aux}}$（推理期丢弃该头）。这一确定性监督迫使受熵约束的紧凑条件直接编码高层语义，不经过像素空间绕路，彻底规避了重建目标对语义的干扰。

**5. 两级极低码率评测协议（VFM + 盲评 VLM）：解耦「画得像自然图」与「像不像原图」**

在极低码率下，单一指标（如 PSNR、LPIPS 或单纯的特征相似度）无法区分「画面虽然不再像原图，但本身自然清晰」与「画面彻底坍缩成乱码」。作者设计了两级评测框架：特征级聚合五个不同架构与预训练范式的冻结 VFM（Inception-v3、ConvNeXt-v2、DINOv2、SigLIP2、CLIP），计算平均相对特征 MSE（$\mathrm{RelMSE}^{5}$）、平均余弦相似度（$\mathrm{COS}^{5}$），以及相对于锚点编解码器归一化后的 Fréchet 距离比：

$$\mathrm{FDr}^{5}(\hat{\mathcal{X}})=\frac{1}{5}\sum_{m=1}^{5}\frac{\mathrm{FD}_{\phi_{m}}(\mathcal{X},\hat{\mathcal{X}})}{\mathrm{FD}_{\phi_{m}}(\mathcal{X},\hat{\mathcal{X}}_{\mathrm{A}})}$$

感知与语义级则引入元数据盲评的 Qwen3.5-9B，通过三阶段调用把**语义可识别性（SR）**、**语义质量（SQ）**和**语义一致性（SC）**彻底解耦：先分别独立盘点原图与重建图的非冗余语义单元（最多 12 个，附带重要性权重 $w_c$、身份置信度 $p_c$ 以及由清晰度/结构完整性/自然度/无伪影加权得到的固有质量 $q_c$），再用单图原图上界与最低质量 JPEG（Q=1）下界做逐图归一化得到 SR 与 SQ；最后仅输入两份文本清单做纯文本双向匹配，计算语义召回 $\rho$、语义精确率 $\pi$ 的调和均值 $F$，并与全局场景相似度 $G$ 组合成 $\mathrm{SC}=0.4\cdot G+0.6\cdot F$。

### 损失函数 / 训练策略
端到端联合优化的总损失函数为：

$$\mathcal{L}=\lambda_{\mathrm{rate}}\mathcal{R}_{y}+\lambda_{\mathrm{vq}}\mathcal{L}_{\mathrm{VQ}}+\mathcal{L}_{\mathrm{FM}}+\lambda_{\mathrm{repa}}\mathcal{L}_{\mathrm{REPA}}+\lambda_{\mathrm{aux}}\mathcal{L}_{\mathrm{aux}}$$

其中 $\mathcal{R}_y$ 为主潜变量 $y$ 的熵估计，$\mathcal{L}_{\mathrm{VQ}}$ 为超潜变量码本承诺损失，$\mathcal{L}_{\mathrm{FM}}$ 与 $\mathcal{L}_{\mathrm{REPA}}$ 均为 $x$-prediction 流匹配损失，$\mathcal{L}_{\mathrm{aux}}$ 为条件特征到干净表征 $x_0$ 的余弦距离。固定权重为 $\lambda_{\mathrm{repa}}=1$、$\lambda_{\mathrm{vq}}=0.25$、$\lambda_{\mathrm{aux}}=0.5$。

为防止一开始施加过大的码率惩罚破坏预训练 DDT 先验，作者采用两阶段渐进式训练（数据为 ImageNet-21K 与 CC12M 共 23.2M 张 $256\times 256$ 图像，AdamW、有效 batch size 128、BF16 混合精度、EMA 0.9995，四张 A100）：
- **阶段 I（LoRA 渐进剪码率）**：冻结 RAEv2 编解码器与 DDT 基座参数，仅训练潜编解码器、条件投影和 rank-32 LoRA，学习率 $10^{-4}$；$\lambda_{\mathrm{rate}}$ 从第 0 步的 0.1、第 20K 步的 2，再到第 30K 步起每 30K 步依次递增至 $\{12, 16, 24, 32, 48\}$，逐步压缩 $y$ 的信息量。
- **阶段 II（全参数分支微调）**：从对应码率的阶段 I 检查点分支，固定 $\lambda_{\mathrm{rate}}\in\{12, 16, 24, 32, 48\}$，合并 LoRA 权重后以学习率 $10^{-5}$ 联合微调编解码器与全部 DDT 参数 100K 步。此外，训练期以 0.1 概率随机丢弃条件，时间步通过 $u=\operatorname{sigmoid}(\xi)$ 与 $t=8u/(1+7u)$ 采样。

## 实验关键数据

### 主实验
在 MSCOCO-30K（$256\times 256$）与 Kodak（$256\times 256$）上，作者将 RAE-CoD 与五种代表性生成式编解码器（PerCo-SD、ResULIC、CoD、AEIC-ME、DiT-IC，均从最低码率官方权重微调至极低码率）以及同框架换空间的对照模型（Pixel-CoD、VAE-CoD）进行对比。由于原文主结果主要以率-语义曲线和胜率柱状图（Fig. 7, 8, 10）呈现，下表汇总了论文正文明确给出的核心定量结论与典型工作点指标：

| 评测基准与协议 | 核心指标 | RAE-CoD 表现 | 对比基线 / 说明 |
|---|---|---|---|
| MSCOCO-30K（VFM 聚合，~0.008 bpp） | $\mathrm{RelMSE}^{5}$ ($\downarrow$) | 较最优竞品降低 **25.7%** | 涵盖 PerCo-SD / ResULIC / CoD / AEIC-ME / DiT-IC 及 Pixel-CoD / VAE-CoD；近 0.001 bpp 时优势进一步扩大 |
| MSCOCO-30K（VFM 聚合，~0.008 bpp） | $\mathrm{FDr}^{5}$ ($\downarrow$) | 较最优竞品降低 **69.1%** | 以最高码率 AEIC-ME 为归一化锚点；在 0.001–0.008 bpp 全区间保持最低 |
| MSCOCO-30K（盲评 VLM 全曲线） | SR / SQ / SC | SR: **86.7–87.2**，SQ: **69.2–70.7**，SC: **61.5 → 17.2** | SR 与 SQ 几乎恒定、SC 平滑下降，实现向无条件生成的优雅过渡，无语义坍缩 |
| Kodak 人工偏好评测（10 人 × 120 票/对） | 两两胜率 ($\uparrow$) | **64.2%–90.8%** | 在相近码率下对 ResULIC、PerCo-SD、AEIC-ME 及 CoD 变体全部 5 组对比均占优 |
| 单例对比（Fig. 12，MSCOCO-30K） | SR / SQ / SC | 0.00826 bpp: 95.9 / 100.0 / 70.2；16-bit (0.000244 bpp): 95.2 / 100.0 / 26.5 | AEIC-ME 在 0.00348 bpp（超 14 倍码率）下坍缩至 53.0 / 24.4 / 5.0 |

### 消融实验
作者在 0.001–0.008 bpp 区间选取四个工作点，用 BD-rate（负值表示在同等语义质量下节省的码率百分比，越低越好）对辅助对齐目标与编码器输入进行了消融：

| 消融维度 | 配置 | $\mathrm{RelMSE}^{5}$ BD-rate ($\downarrow\%$) | $\mathrm{COS}^{5}$ BD-rate ($\downarrow\%$) | $\mathrm{FDr}^{5}$ BD-rate ($\downarrow\%$) | 说明 |
|---|---|---|---|---|---|
| 辅助对齐目标（相对无辅助损失） | None | 0 | 0 | 0 | 仅靠扩散流匹配与 REPA 回传 |
| 辅助对齐目标 | Pixel MSE only | -43.38 | -41.75 | -73.20 | 引入像素重建辅助有一定帮助，但显著弱于语义对齐 |
| 辅助对齐目标 | **Semantic only（默认）** | **-76.87** | **-77.18** | **-87.49** | 单纯表征余弦对齐最优，大幅节省码率 |
| 辅助对齐目标 | Both（Pixel MSE + Semantic） | -65.58 | -64.90 | -81.98 | 叠加像素 MSE 反而比纯语义对齐退化约 5.5–12.3 个百分点 |
| 编码器选择（相对仅 RAE 编码器） | RAE encoder only | 0 | 0 | 0 | 仅输入冻结 DINOv3 表征 |
| 编码器选择 | Pixel encoder only | +50.65 | +49.47 | +37.35 | 仅用像素编码器在同等质量下需多耗至少 37.35% 码率 |
| 编码器选择 | **Both（默认）** | **-32.10** | **-32.92** | **-66.34** | 像素特征与 RAE 表征互补，FDr 码率再省 66.34% |

### 关键发现
- **重建损失确实会拖累语义对齐**：在辅助损失消融中，纯表征余弦对齐将 $\mathrm{RelMSE}^{5}$、$\mathrm{COS}^{5}$、$\mathrm{FDr}^{5}$ 的 BD-rate 分别推到 -76.87%、-77.18% 和 -87.49%；一旦额外加入像素 MSE（Both），三项指标全部回撤（-65.58%、-64.90%、-81.98%），直接印证了前文梯度冲突分析。
- **表征编码器是主力，但像素编码器提供关键互补**：单独使用像素编码器比单独使用 RAE 编码器多耗 37.35%–50.65% 的码率，说明预训练表征是极低码率下更高效的语义基座；但将两者拼接后又能比纯 RAE 编码器再省 32.10%–66.34% 码率，表明灵活的卷积像素特征能补足冻结表征丢失的局部空间线索。
- **空间选择本身决定极低码率上限**：在相同深度潜编解码器和训练策略下，RAE-CoD 持续拉开与 Pixel-CoD 和 VAE-CoD 的差距；线性探测也显示 SD2.1 VAE 潜变量在 ImageNet-1K 上仅 5.62% Top-1，而五个 VFM 均在 77.73%–86.47%，从表征可分性层面解释了为何 RAE 空间更抗极端压缩。
- **16-bit 极限点与单步 DiffC 稳定化**：丢弃主潜变量 $y$、仅用 16-bit 超潜变量 $z$ 即可控制宏观场景语义，但不同初始噪声会导致物体身份与布局波动；在纯噪声端追加单步 DiffC 反向信道编码（理论约 4 bit，总计约 20 bit / 0.000305 bpp）即可明显收紧采样方差、提升语义稳定性。

## 亮点与洞察
- **用「语义坍缩」精准命名并解剖了极低码率失效机制**：本文没有停留在泛泛的视觉对比，而是通过梯度余弦分布与零样本 DiffC 空间对照实验，把问题拆解为「目标冲突」和「空间低效」两条清晰因果链，分析本身极具启发价值。
- **把 RAE 引入神经图像压缩并做到全链路去像素重建损失**：RAE-CoD 证明了在极低码率下，彻底告别 MSE/LPIPS、只在语义表征空间内做条件对齐与流匹配，不仅不会失控，反而能实现 SR/SQ 恒定、SC 平滑衰减的理想率-语义过渡。
- **可复用的盲评 VLM 语义解耦协议**：通过「独立盘点原图/重建图 → 逐图 JPEG/原图双锚点归一化 → 纯文本双向清单匹配」的三阶段流程，解决了 VLM 评分尺度漂移以及可识别性、自然度与一致性混为一谈的老难题，这套评测框架可直接迁移到图像编辑、超分恢复、极低码率视频压缩等需要区分「画质好不好」与「忠不忠实」的任务中。
- **4-bit VQ 超潜变量 + 单步 DiffC 混合思路**：在极低码率下用固定长度小码本替代传统超先验，再在需要时用少量反向信道编码比特约束初始扩散噪声，为极低码率通信与渐进式生成压缩提供了很实用的工程范式。

## 局限与展望
- **分辨率与模型规模受限**：正如作者所言，全部实验局限于 $256\times 256$ 分辨率与约 0.9B 参数的 DDT，尚未验证高分辨率（如 $1024\times 1024$ 及以上）图像能否以相近甚至更低 bpp 保持语义，也未探索更大表征扩散模型的缩放规律。
- **推理开销与部署完备性**：解码端需要执行 100 步 Euler 扩散采样（加冻结 RAEv2 解码），与单步扩散或常规神经编解码器相比延迟较高；此外 20-bit 单步 DiffC 目前仅在内存中验证理论 KL 比特数，尚未实现包含算术编码终止与容器头开销的实际码流封装。
- **评价指标的潜在偏好**：尽管评测使用了 5 个 VFM（不含模型训练用的 DINOv3）并辅以 Qwen3.5-9B 盲评与 Kodak 人工偏好实验，但训练与推理基于 DINOv3 空间，与 DINOv2 等自监督 VFM 在归纳偏置上仍有一定相近性，未来可补充下游识别/检测任务评测及更大规模人工评估。
- **改进方向**：结合近期一步/少步 RAE 蒸馏方法加速 RAE-CoD 解码，将框架扩展到任意分辨率与视频语义压缩，以及把 DiffC 反向信道编码工程化封装为可渐进传输的实用码流格式，都是值得推进的方向。

## 相关工作与启发
- **vs CoD / Pixel-CoD（Jia et al., 2026b）**：CoD 在像素空间构建面向压缩的扩散模型，擅长高码率失真上限与端到端像素建模，但在极低码率下像素空间语义保持效率低；RAE-CoD 将扩散迁移到冻结 RAE 表征空间并改用熵模型与直接语义对齐，在 0.001–0.008 bpp 显著胜出，代价是受限于 RAE 解码器的高码率像素重建上限。
- **vs AEIC-ME / StableCodec（Zhang et al., 2025; 2026b）**：这类一步扩散编解码器解码速度快，但仍依赖像素 MSE 与 LPIPS 重建监督，在常规码率之下容易发生梯度冲突与语义坍缩；RAE-CoD 借鉴了其深层熵瓶颈与渐进剪码率训练思路，但舍弃像素重建目标，换取极低码率下的稳定语义与自然度（解码步数更多）。
- **vs PerCo-SD / ResULIC（Körber et al., 2024; Ke et al., 2025）**：它们依托重建导向的 VAE 潜扩散先验（如 Stable Diffusion）加压缩条件或语义残差编码，但重建 VAE 潜空间线性语义可分性极低（SD2.1 VAE 仅 5.62%），极低码率下易畸变；RAE-CoD 通过 DINOv3 RAE 空间与辅助余弦对齐克服了这一结构短板。
- **vs DiffC（Liu et al., 2025）**：DiffC 通过反向信道编码把任意预训练扩散模型零样本变成渐进压缩器，无需重训但编码搜索成本高；本文既把 DiffC 用作隔离扩散空间效应的诊断探针，又巧妙地将其单步形式叠加到 16-bit RAE-CoD 上，用约 4 bit 额外信息显著降低采样随机性。

## 评分
- 新颖性: ⭐⭐⭐⭐⭐ 首次系统剖析极低码率生成式图像压缩的「语义坍缩」成因，并将 RAE 空间与去重建损失的直接语义对齐引入压缩扩散框架，思路清晰且直击要害。
- 实验充分度: ⭐⭐⭐⭐☆ 结合梯度几何分析、DiffC 空间对照、五 VFM 聚合指标、三阶段盲评 VLM 协议、人工偏好与严谨消融，论证扎实；主要受限于 256×256 分辨率与未给完整数值主表。
- 写作质量: ⭐⭐⭐⭐⭐ 问题定义、成因诊断、方法设计与评测协议层层递进，逻辑闭环严谨，附录细节详尽透明。
- 价值: ⭐⭐⭐⭐☆ 为极低码率语义图像压缩树立了新的范式与评测标准，对语义通信、生成式编解码器设计以及极低码率下的 VLM 诊断评测均有较高参考价值。

<!-- RELATED:START -->

<div class="related-papers" markdown="1">

## 相关论文

- [\[ICLR 2026\] Quasi-Monte Carlo Methods Enable Extremely Low-Dimensional Deep Generative Models](../../ICLR2026/image_generation/quasi-monte_carlo_methods_enable_extremely_low-dimensional_deep_generative_model.md)
- [\[ICLR 2026\] Autoregressive-based Progressive Coding for Ultra-Low Bitrate Image Compression](../../ICLR2026/image_generation/autoregressive-based_progressive_coding_for_ultra-low_bitrate_image_compression.md)
- [\[ICCV 2025\] Learning to See in the Extremely Dark](../../ICCV2025/image_generation/learning_to_see_in_the_extremely_dark.md)
- [\[CVPR 2026\] OntoAug: Rethinking Generative Data Augmentation via Ontology Guidance](../../CVPR2026/image_generation/ontoaug_rethinking_generative_data_augmentation_via_ontology_guidance.md)
- [\[NeurIPS 2025\] Diff-ICMH: Harmonizing Machine and Human Vision in Image Compression with Generative Prior](../../NeurIPS2025/image_generation/diff-icmh_harmonizing_machine_and_human_vision_in_image_compression_with_generat.md)

</div>

<!-- RELATED:END -->
