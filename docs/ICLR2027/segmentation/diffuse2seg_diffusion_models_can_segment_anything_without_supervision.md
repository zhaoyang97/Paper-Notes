---
title: >-
  [论文解读] Diffuse2Seg: Diffusion Models Can Segment Anything Without Supervision
description: >-
  [ICLR 2027][语义分割][无监督实例分割] Diffuse2Seg 首次利用冻结的文生图扩散模型自注意力矩阵，通过保边非线性 $p$-Laplacian 点提示传播与层级凝聚聚类，在无需任何人工标注与微调的情况下自动生成稠密多粒度实例伪标签，并结合两轮自训练将其蒸馏至轻量 Mask2Former，在五个跨域伪标签基准上领先 UnSAM 4.3-7.1 p.p.，且在零样本与半监督开放世界实体分割中均刷新无监督 SOTA。
tags:
  - "ICLR 2027"
  - "语义分割"
  - "无监督实例分割"
  - "开放世界实体分割"
  - "扩散模型"
  - "自注意力图传播"
  - "多粒度伪标签"
---

[![在线阅读](https://img.shields.io/badge/%E5%9C%A8%E7%BA%BF%E9%98%85%E8%AF%BB-papernotes.org-1f6feb?style=flat-square&logo=readthedocs&logoColor=white)](https://papernotes.org/ICLR2027/segmentation/diffuse2seg_diffusion_models_can_segment_anything_without_supervision/)  
📖 在 [papernotes.org](https://papernotes.org/ICLR2027/segmentation/diffuse2seg_diffusion_models_can_segment_anything_without_supervision/) 阅读本文：支持目录导航、公式/图表渲染与全站搜索。

# Diffuse2Seg: Diffusion Models Can Segment Anything Without Supervision

**会议**: ICLR 2027  
**arXiv**: [2609.06491](https://arxiv.org/abs/2609.06491)  
**OpenReview**: [https://openreview.net/forum?id=JOTNFTxGnP](https://openreview.net/forum?id=JOTNFTxGnP)  
**领域**: 语义分割  
**关键词**: 无监督实例分割, 开放世界实体分割, 扩散模型, 自注意力图传播, 多粒度伪标签  
**网页版**: [https://papernotes.org/ICLR2027/segmentation/diffuse2seg_diffusion_models_can_segment_anything_without_supervision/](https://papernotes.org/ICLR2027/segmentation/diffuse2seg_diffusion_models_can_segment_anything_without_supervision/)  

## 一句话总结
Diffuse2Seg 首次利用冻结的文生图扩散模型自注意力矩阵，通过保边非线性 $p$-Laplacian 点提示传播与层级凝聚聚类，在无需任何人工标注与微调的情况下自动生成稠密多粒度实例伪标签，并结合两轮自训练将其蒸馏至轻量 Mask2Former，在五个跨域伪标签基准上领先 UnSAM 4.3-7.1 p.p.，且在零样本与半监督开放世界实体分割中均刷新无监督 SOTA。

## 研究背景与动机
开放世界实体分割要求在不限定固定类别词表的前提下，将整张图像划分为覆盖可数物体（things）、无定形背景区域（stuff）乃至物体部件（parts）的多粒度视觉实体。SAM 借助包含 1100 万张图像与超 10 亿高质量掩码的 SA-1B 数据引擎实现了强大的零样本泛化，但这种依赖多轮人工精标的构建范式成本极高、难以持续扩展。为摆脱人工标注，无监督实例分割方法（如 CutLER、SOHES 与 UnSAM）主要基于 DINO 等自监督 ViT 特征进行图割或层次聚类，但自监督判别特征天然偏向显著前景物体（things）；例如当前最强基线 UnSAM 依赖在 ImageNet 上预训练的 CutLER 检测器先发现粗粒度目标再向下细分部件，一旦检测器漏检或给背景区域打低物体性分数，整片区域及其子部件就会彻底缺失。

与此同时，文生图扩散模型在去噪生成整幅画面的过程中必须显式建模全局场景布局、物体间上下文以及精细空间边界，其内部自注意力矩阵天然同时覆盖 stuff 与 things。然而，现有免训练扩散分割方法仍无法胜任自动多粒度实体标注：DiffSeg、DiffCut 等方法侧重语义聚类，跨领域稳定性弱且难以同时保留不同粒度的实例层次；M2N2 虽能通过扩散注意力直接提取实例掩码，却依赖人工点击提示且每次仅输出单一粒度，无法实现类似 SAM 的全图自动稠密掩码生成。

本文的切入角度是把 SAM 的「网格点提示自动生成 + 多轮自训练」范式整体迁移到纯无监督的扩散特征空间，充分利用冻结 Stable Diffusion 2 (SD2) 高分辨率自注意力中的语义一致性与边缘不连续性。**核心 idea：将 SD2 单步去噪提取的多层高分辨率自注意力聚合为图亲和矩阵，用保边非线性 $p$-Laplacian 传播把均匀网格点提示扩散为软目标图，经多阈值凝聚聚类、连通域分离与去重生成稠密多粒度伪标签，再通过「初始训练 + 父目标裁剪精炼」两轮自训练蒸馏为轻量 Mask2Former，并可直接作为高效半监督微调的初始化。**

## 方法详解

### 整体框架
Diffuse2Seg 完全不重新训练扩散模型，整体流程由三个连续阶段构成：首先利用冻结的 SD2 VAE 编码器与 UNet 执行单步去噪，聚合解码器最高分辨率多层自注意力得到图像 token 间的图亲和矩阵；接着在潜空间均匀布置 one-hot 点提示网格，通过保边非线性 $p$-Laplacian 传播生成连续软目标图，再经多粒度层次聚类、连通域实例分离、面积降序 NMS 去重与边界细化产出图像分辨率的伪标签；最后用这些伪标签分两轮训练轻量 Mask2Former（ResNet-50 骨干），第二轮引入基于父目标裁剪的预测精炼以弥补潜空间分辨率受限带来的小目标与细节缺失。此外，训练好的无监督模型冻结编码器、仅微调解码器即可扩展为半监督模型 Diffuse2Seg-Semi。

```mermaid
%%{init: {'flowchart': {'rankSpacing': 24, 'nodeSpacing': 28, 'padding': 6, 'wrappingWidth': 400}}}%%
flowchart TD
    A["输入图像 (1120×1120)"] --> B["单步去噪自注意力提取<br/>SD2 VAE 编码 + t=150 单步去噪<br/>聚合最高分辨率多层亲和矩阵"]
    B --> C["保边非线性 p-Laplacian 提示传播<br/>等距网格点提示并行扩散为软目标图"]
    C --> D["多粒度层次聚类与实例后处理<br/>对称 KL 凝聚聚类→连通域→面积降序 NMS"]
    D --> E["两轮自训练与裁剪精炼<br/>R1 初始训练 → R2 父目标裁剪补充子掩码"]
    E --> F["轻量 Mask2Former<br/>零样本实体分割 / 半监督微调"]
```

### 关键设计

**1. 单步去噪自注意力提取：零训练获取兼顾语义与边界的图亲和矩阵**

直接对图像做多步逆向扩散采样计算开销极大，而扩散 Transformer（DiT）的 VAE 下采样率过高，容易丢失小实例细节。为此，Diffuse2Seg 选用下采样更温和的 UNet 架构 SD2，将输入图像缩放到超出其原生训练尺寸的 $1120\times 1120$（潜空间分辨率 $140\times 140$），经 VAE 编码得到无加噪潜变量后，仅传入空文本嵌入（null text embeddings）并在固定时间步 $t=150$ 运行一次 UNet 前向去噪。选择较早时间步是因为早期去噪特征更关注精细纹理与局部边界，有利于多粒度实例划分，而非仅保留粗粒度全局语义。

为避免低分辨率层引入模糊，方法只缓存 UNet 解码器最高分辨率的前两层自注意力矩阵，先对每层跨注意力头取平均，再按权重 $w_1=0.85, w_2=0.15$ 线性加权融合为单一的 $N\times N$ 亲和矩阵 $\mathbf{A}$，并施加温度缩放 $\tau_{\mathrm{att}}=0.55$ 锐化亲和分布。相比跨注意力只响应文本提示中的已知类别，纯图像到图像的自注意力天然是类别无关的，能够同时刻画前景物体与背景区域的空间分组关系。

**2. 保边非线性 $p$-Laplacian 提示传播：将稀疏自注意力转化为稠密软目标图**

扩散自注意力虽然在语义相似区域集中且在物体边缘处衰减，但矩阵本身高度稀疏，直接对注意力图做阈值截断（如 ProMerge 的做法）会得到破碎、不完整的掩码。Diffuse2Seg 将亲和矩阵 $\mathbf{A}$ 视为加权图，在潜空间按固定步长 $s=6$ 放置均匀网格 one-hot 点提示 $\mathbf{f}^0 \in \mathbb{R}_+^N$，并对所有提示并行求解非局部 $p$-Laplacian 图正则化能量最小化问题：

$$E_A^p(\mathbf{f}, \mathbf{f}^0, \lambda) = \frac{1}{p}\sum_{i=1}^{N}\left(\sum_{j=1}^{N} A_{ij}(f_j - f_i)^2\right)^{p/2} + \frac{\lambda}{2}\|\mathbf{f} - \mathbf{f}^0\|_2^2$$

第一项沿高亲和度邻边平滑信号，第二项以微弱的锚定系数 $\lambda = 1\times 10^{-5}$ 保持与初始点提示的联系。当指数 $p=2$ 时退化为普通线性传播，信号容易跨越弱边界泄漏到相邻区域；而取 $p < 2$（本文经权衡精度与召回选定 $p=1.6$）时，梯度较大的物体边界处扩散权重会被非线性抑制，从而在物体内部充分扩散、在边缘处自动「刹车」。求解过程采用向量化的 Gauss-Jacobi 迭代，直至相邻两步更新的平方范数满足 $\|\mathbf{f}^{t+1} - \mathbf{f}^t\|_2^2 \le \tau_{\mathrm{prop}} = 10^{-4}$，即可在单次并行计算中把稀疏注意力转化为边界清晰的连续软目标图。

**3. 多粒度层次聚类与实例后处理：从冗余软图构建互补的层级伪标签**

网格上相邻点提示传播出的软目标图存在大量重叠，且单个提示难以显式控制分割粒度（部件、局部还是整体）。作者先将每张软目标图归一化为概率分布 $\mathbf{p}_k = \mathbf{f}_k / \sum_i f_{k,i}$，以对称 KL 散度度量任意两个点提示分布之间的距离：

$$d_{\mathrm{KL}}(\mathbf{p}_{(k)}, \mathbf{p}_{(k')}) = \frac{1}{2}\Big(D_{\mathrm{KL}}(\mathbf{p}_{(k)} \parallel \mathbf{p}_{(k')}) + D_{\mathrm{KL}}(\mathbf{p}_{(k')} \parallel \mathbf{p}_{(k)})\Big)$$

随后在所有提示的两两距离矩阵上执行平均链接凝聚层次聚类（average-linkage agglomerative clustering），并在 $[0.186, 2.99]$ 区间内按对数间隔选取 $L=6$ 个阈值切分聚类树：较小阈值切出更多细粒度簇以分离部件与小物体，较大阈值合并为粗粒度簇以覆盖完整实例与大片背景。对每个阈值下的每个簇，将簇内所有软图求平均、双线性上采样至原图分辨率并取逐像素 $\arg\max$ 得到离散分割图，再通过连通域分析（Connected Components）将同语义但空间分离的实例切分开来，滤除面积小于 $100$ 像素的噪声碎片。最后将全部 6 个层级的候选掩码合并，执行按面积降序排列的非极大值抑制（IoU 阈值 $\tau_{\mathrm{IoU}}=0.9$，每图最多保留 $N_{\max}=1000$ 个掩码）以消除跨层重复同时保留多粒度嵌套关系，并可选地使用 CascadePSP（最大裁剪边长限制在 $L_{\max}=480$ 以提速）细化掩码边缘。

**4. 两轮自训练与裁剪精炼：突破潜空间分辨率瓶颈并实现轻量部署**

直接用扩散模型在线推理生成掩码计算成本较高，且潜空间分辨率有限导致极小物体与精细部件容易漏标。受 SAM 多轮数据引擎启发，Diffuse2Seg 在生成的伪标签上分两轮训练基于 ResNet-50（DINO 初始化）的轻量 Mask2Former（2,000 个查询，输入分辨率 $1024\times 1024$）。第一轮直接在扩散伪标签上训练，并配合层级 copy-paste 增强（尤其以 0.8 概率粘贴面积小于 4096 像素的小目标）弥补小实例稀缺；在可选的检测器增强配置中，还会以固定概率混合预训练 CutLER 提议（50% 两者混合、20% 仅 CutLER、30% 仅 Diffuse2Seg），兼顾前景物体召回。

第二轮引入「预测并征服（Predict-and-Conquer）」裁剪精炼：先用第一轮模型在整图上推理并筛选置信度不低于 $\theta$ 的预测，保留面积占比落在 $[0.003, 0.30]$、两两 IoU 不超过 0.30 的 top-$k$ 父目标，将其外扩 5% 裁剪并缩放到 $1024\times 1024$ 后重新送入第一轮模型推理以发掘精细子部件。只有满足包含度条件 $\mathrm{area}(\mathrm{child}\cap\mathrm{parent}) / \mathrm{area}(\mathrm{child}) \ge 0.70$ 的子预测才会被保留，避免重复检出父目标本身；随后将全图与裁剪得到的新预测并入初始伪标签池（与旧掩码 IoU 超过 $\tau_{\mathrm{merge}}=0.5$ 时直接替换，其余追加），在 0.1M 精炼图像上微调得到最终模型。该裁剪精炼机制完全不依赖外部检测器，在纯无检测器与检测器增强两种设定下均带来显著增益。

### 损失函数 / 训练策略
Mask2Former 采用类别无关的实例分割损失函数：

$$\mathcal{L} = \lambda_{\mathrm{dice}}\,\mathcal{L}_{\mathrm{dice}} + \lambda_{\mathrm{bce}}\,\mathcal{L}_{\mathrm{bce}} + \lambda_{\mathrm{cls}}\,\mathcal{L}_{\mathrm{cls}}$$

其中 $\mathcal{L}_{\mathrm{dice}}$ 与 $\mathcal{L}_{\mathrm{bce}}$ 优化掩码质量，$\mathcal{L}_{\mathrm{cls}}$ 学习二元物体性概率，权重设为 $\lambda_{\mathrm{cls}}=2$、$\lambda_{\mathrm{dice}}=\lambda_{\mathrm{bce}}=5$。优化器采用 AdamW（学习率 $5\times 10^{-5}$，骨干倍率 0.1，权重衰减 0.05，梯度裁剪 0.01，batch size 为 16，4 张 A100 训练约 8 个 epoch）。在半监督扩展 Diffuse2Seg-Semi 中，直接加载 4% SA-1B 预算训练得到的第二轮无监督权重，**冻结 ResNet-50 编码器以保留开放世界泛化能力，仅在少量 SAM 人工真值图像（100 至 10k 张）上微调 Mask2Former 解码器**。

## 实验关键数据

### 主实验
所有伪标签生成超参数仅在 SA-1B 的 1k 留出验证集上确定一次，随后冻结并跨域评估于 SA-1B、ADE20K、EntitySeg、UVO 和 PACO 五个基准（无后处理，评测指标为 $\mathrm{AR}_{1000}$）。在无须任何训练的伪标签生成方法中，Diffuse2Seg 在全部五个领域均排名第一，领先先前的无监督 SOTA UnSAM 4.3-7.1 p.p.，甚至在 SA-1B、EntitySeg 与 PACO 上超过了在 130 万张 ImageNet 图像上训练过的 CutLER。

| 方法 | 骨干网络 | SA-1B | ADE20K | EntitySeg | UVO | PACO |
|------|----------|-------|--------|-----------|-----|------|
| CutLER（训练式参考） | DINO R50 | 17.0 | 24.8 | 22.1 | 32.3 | 10.7 |
| SOHES（DINO） | DINO ViT-B/8 | 11.0 | 11.6 | 11.6 | 19.3 | 5.2 |
| UnSAM（DINO） | DINO ViT-B/8 | 16.4 | 16.0 | 19.3 | 22.8 | 9.3 |
| DiffSeg（扩散） | SD2 | 16.0 | 14.1 | 17.5 | 18.9 | 9.8 |
| M2N2（扩散） | SD2 | 9.7 | 18.9 | 19.7 | 29.7 | 9.6 |
| **Diffuse2Seg（本文）** | **SD2** | **20.7** | **22.5** | **23.8** | **29.9** | **13.6** |

将伪标签蒸馏到 Mask2Former 后，在 SA-1B 子集上训练并零样本迁移至 Things（COCO/LVIS）、Stuff+Things（ADE20K/EntitySeg/SA-1B）和 Parts（PACO）三大类基准（指标 $\mathrm{AR}_{1000}$）：

| 方法 | 外部检测器 | 训练图像数 | Things (COCO / LVIS / Avg.) | Stuff+Things (ADE / Entity / SA-1B / Avg.) | Parts (PACO) |
|------|------------|------------|-----------------------------|--------------------------------------------|--------------|
| SAM（全监督参考） | 无 | 11M | 49.6 / 46.1 / 47.9 | 45.8 / 45.9 / 60.8 / 50.8 | 18.1 |
| CutLER | 无 | 1.3M | 28.1 / 20.2 / 24.2 | 26.3 / 23.1 / 17.0 / 22.1 | 8.9 |
| SOHES | 无 | 0.2M | 30.5 / 29.1 / 29.8 | 31.1 / 33.5 / 33.3 / 32.6 | 17.1 |
| **Diffuse2Seg（本文）** | **无** | **0.1M** | **37.4 / 36.9 / 37.2** | **37.6 / 39.7 / 43.5 / 40.3** | **27.1** |
| UnSAM | 有 (CutLER) | 0.1M | 40.5 / 37.7 / 39.1 | 35.7 / 39.6 / 41.9 / 39.1 | 27.5 |
| **Diffuse2Seg（本文）** | **有 (CutLER)** | **0.1M** | **41.0 / 38.7 / 39.9** | **39.8 / 42.2 / 45.5 / 42.5** | **28.9** |
| UnSAM | 有 (CutLER) | 0.4M | 42.0 / 40.5 / 41.3 | 39.1 / 41.1 / 44.8 / 41.7 | 29.7 |
| **Diffuse2Seg（本文）** | **有 (CutLER)** | **0.4M** | **42.2 / 40.0 / 41.1** | **40.5 / 43.2 / 47.8 / 43.8** | **29.8** |

在半监督设定下，以 100k 全标注 SA-1B 从头训练的强监督参考模型为基准（全领域均值 51.1 mAR，高于 SAM 的 44.4 mAR），仅冻结骨干微调解码器的 Diffuse2Seg-Semi 在 **100 张**标注图上即可恢复 93.5% 的全监督性能（同条件下 UnSAM 为 90.7%），在 **5k 张**标注图上追平 100k 全监督模型，并在 **10k 张**标注图上反超全监督基线 +1.4 p.p.。

### 消融实验
在 0.1M 图像预算下对标签来源与两轮自训练策略进行消融（表格报告 $\mathrm{AR}_{1000}$）：

| 配置 | Things (COCO / LVIS) | Stuff+Things (ADE / Entity / SA-1B) | Parts (PACO) | 说明 |
|------|----------------------|-------------------------------------|--------------|------|
| 仅 Diffuse2Seg 全局伪标签 | 35.6 / 35.0 | 36.0 / 38.2 / 39.8 | 25.8 | 仅用第一轮扩散伪标签即大幅领先 SOHES |
| + Crop 裁剪精炼标签 | 37.4 / 36.9 | 37.6 / 39.7 / 43.5 | 27.1 | SA-1B 提升 +3.7 p.p.，PACO 提升 +1.3 p.p. |
| + CutLER 混合提议 | 41.0 / 38.7 | 39.8 / 42.2 / 45.5 | 28.9 | COCO 提升 +3.6 p.p.，EntitySeg 提升 +2.5 p.p. |

针对伪标签后处理与第二轮自训练机制的关键消融：

| 消融维度 | 关键配置对比 | SA-1B / 零样本 $\mathrm{AR}_{1000}$ | 说明 |
|----------|--------------|--------------------------------------|------|
| 聚类层级数 $L$ | 3 层 → 5 层 → 6 层 | 16.3 → 17.7 → 18.1 | 层级越多，多粒度召回越高 |
| 跨层 NMS 阈值 $\tau_{\mathrm{IoU}}$ | 0.5 → 0.7 → 0.8 → 0.9 | 15.4 → 17.0 → 17.8 → 18.5 | 较保守的 0.9 阈值避免误删嵌套子掩码 |
| 第二轮自训练（含 CutLER，0.1M） | Stage 1 → Stage 2（仅全图）→ Stage 2（+裁剪） | Stuff+Things: 40.3 → 40.7 → 42.5 | 仅合并全图预测增益微弱（+0.4），裁剪精炼带来主要提升（+2.2） |

### 关键发现
- **无检测器设定下效率与性能双赢**：纯靠扩散伪标签训练的 Diffuse2Seg 仅用 SOHES 一半的训练图像（0.1M vs. 0.2M）和更小的骨干（ResNet-50 vs. ViT-B），却在 Things、Stuff+Things 和 Parts 上分别领先 +7.4、+7.7 和 +10.0 p.p.；即使在 EntitySeg 上与 1100 万图像全监督训练的 SAM 相比也仅差 2.7 p.p.。
- **非对称优势与互补性**：在 SA-1B 伪标签尺度细分中，Diffuse2Seg 的大目标召回（$\mathrm{AR}_L=38.9$）大幅碾压 UnSAM（26.0），但受限于潜空间分辨率，小目标召回（$\mathrm{AR}_S=2.6$）弱于依赖 CutLER 的 UnSAM（5.7）；一旦与 CutLER 提议混合，两者高度互补，在 1%/2%/4% 三档数据量上均在 Stuff+Things 稳定领先 UnSAM +3.4/+2.6/+2.1 p.p.。
- **超参数存在精度-召回权衡**：时间步 $t$ 越靠后，小目标召回衰减越快，选 $t=150$ 可兼顾 mAP 峰值与高 mAR；传播指数 $p$ 越接近 1 召回越高（$p=1.2$ 达 mAR 峰值）但会引入边界噪点，选 $p=1.6$ 使 mAP 达到峰值，为下游学生模型提供更干净的监督信号。

## 亮点与洞察
- **用非局部 $p$-Laplacian 图正则化释放稀疏自注意力的保边分割潜能**：传统方法要么直接聚类原始注意力（跨领域不稳），要么简单阈值化（掩码破碎）；本文把扩散自注意力转化为图亲和度，利用 $p<2$ 的非线性保边扩散自动沿物体边界止步，优雅地实现了无训练、全自动的网格点提示软掩码生成。
- **第二轮「父目标裁剪 + 包含度过滤」直击扩散模型潜空间分辨率软肋**：消融表明直接沿用 UnSAM 的全图自训练几乎无增益（+0.4 p.p.），而把第一轮模型预测的父目标放大裁剪再推理，并用 $\tau_{\mathrm{cont}}=0.70$ 严格约束子掩码归属，在不引入任何外部检测器的前提下就补回了潜空间丢失的精细部件与小目标。
- **冻结骨干 + 仅微调解码器的半监督范式极具实用价值**：无监督阶段学到的通用表征通过冻结编码器得以完整保留，仅用 100 张标注图就能达到 100k 全监督参考的 93.5%，5k 张即反超全监督，说明高质量无监督多粒度伪标签对垂直领域冷启动具有极强迁移价值。
- **可迁移的设计思路**：这套「单步特征提取 → $p$-Laplacian 网格传播 → 对称 KL 层次聚类」框架与具体模态解耦，可直接迁移到视频扩散模型（跨帧时空亲和矩阵实现无监督视频实体分割）或结合文本交叉注意力实现开放词表多粒度分割。

## 局限与展望
- **小目标召回受限于潜空间分辨率**：由于 SD2 VAE 存在空间下采样，伪标签生成阶段对极小物体的召回仍显著低于检测器方案（SA-1B 上 $\mathrm{AR}_S$ 为 2.6 vs. UnSAM 的 5.7），必须依赖后续的 copy-paste 增强、裁剪精炼或 CutLER 混合来补足。
- **纹理敏感导致大面积背景过分割**：作者指出早期去噪步提取的扩散特征同时编码了语义与纹理，容易把天空、墙面等大块同质区域按光照或纹理过度切分；未来可引入类似 SSL 文献中的物体性排序（objectness ranking）或由粗到细的合并策略缓解。
- **尚未探索更强的现代生成骨干与推理成本量化**：论文出于下采样率和参数量考虑仅采用 SD2 UNet，未在 DiT（如 SD3/FLUX）或视频生成模型上验证实际效果；此外，正文未给出单张图像伪标签生成的具体耗时统计与与 UnSAM/SOHES 的端到端时间对比。

## 相关工作与启发
- **vs UnSAM (NeurIPS 2024)**：UnSAM 基于 DINO 特征并深度绑定 ImageNet 预训练的 CutLER 检测器做「先粗检再细分」，因此在 Things 和小目标上很强，但漏检前景或低物体性背景区域时召回明显受损；Diffuse2Seg 改用文生图扩散模型自注意力，无需检测器即可实现全局稠密 Stuff+Things 覆盖，与 CutLER 结合后在 Stuff+Things 上进一步领先 2.1-3.4 p.p.。
- **vs DiffSeg (CVPR 2024) & M2N2 (CVPR 2025)**：两者同样免训练利用 SD2 注意力，但 DiffSeg 缺少保边图传播步骤，在跨领域场景下表现大幅波动（如 UVO 上落后本文 11.0 p.p.）；M2N2 面向人工点击的交互式分割且单次只产出一个粒度，无法自动覆盖部件到整体的层次结构。Diffuse2Seg 将保边 $p$-Laplacian 传播与多阈值对称 KL 层次聚类结合，首次打通扩散模型的自动多粒度实体标注。
- **vs SOHES (ICLR 2024)**：SOHES 同样不依赖预训练检测器，但在 DINO ViT-B 特征上做全局与局部重聚类；Diffuse2Seg 以更小的 ResNet-50 骨干和一半训练图像量在全部三类基准上取得 +7.4 至 +10.0 p.p. 的全面超越，印证了生成式先验在开放世界实体分割中的表征优势。

## 评分
- 新颖性: ⭐⭐⭐⭐☆ 首次将冻结扩散模型自注意力与保边 $p$-Laplacian 网格点传播结合，实现无监督多粒度自动实体标注与两轮裁剪自训练。
- 实验充分度: ⭐⭐⭐⭐⭐ 覆盖 5 个跨域伪标签基准、6 个零样本分割数据集及半监督数据效率曲线，并配有详尽的超参数与模块消融。
- 写作质量: ⭐⭐⭐⭐☆ 动机清晰、方法公式与伪代码完备、消融分析扎实，略缺伪标签生成阶段的计算耗时对比。
- 价值: ⭐⭐⭐⭐⭐ 证明生成式扩散先验在无监督开放世界分割（尤其是 Stuff+Things 与极低标注半监督微调）中具备极高的实用与研究价值。

<!-- RELATED:START -->

<div class="related-papers" markdown="1">

## 相关论文

- [\[ICCV 2025\] Can Generative Geospatial Diffusion Models Excel as Discriminative Geospatial Foundation Models?](../../ICCV2025/segmentation/can_generative_geospatial_diffusion_models_excel_as_discriminative_geospatial_fo.md)
- [\[ECCV 2024\] Diffusion Models for Open-Vocabulary Segmentation](../../ECCV2024/segmentation/diffusion_models_for_open-vocabulary_segmentation.md)
- [\[ICLR 2026\] SAM 3: Segment Anything with Concepts](../../ICLR2026/segmentation/sam_3_segment_anything_with_concepts.md)
- [\[ICML 2026\] Segment Anything with Robust Uncertainty-Accuracy Correlation](../../ICML2026/segmentation/segment_anything_with_robust_uncertainty-accuracy_correlation.md)
- [\[AAAI 2026\] Segment Anything Across Shots: A Method and Benchmark](../../AAAI2026/segmentation/segment_anything_across_shots_a_method_and_benchmark.md)

</div>

<!-- RELATED:END -->
