---
title: >-
  [论文解读] Scaling Transformer Energy-Based Models for High Quality Image Synthesis
description: >-
  [ICLR 2027][图像生成][能量模型] 本文提出在潜在空间运行的 Transformer 能量模型（TEM），通过多层能量头求和与仅针对正样本的正向表示对齐（PRA），首次将纯对比训练的能量模型扩展至 ImageNet $256\times 256$（无 CFG 下 FID-50K 达到 3.82）与 $512\times 512$（FID 8.24），同时完整保留了组合生成、零样本图像补全与单次前向 OOD 检测等原生优势。
tags:
  - "ICLR 2027"
  - "图像生成"
  - "能量模型"
  - "Transformer"
  - "表示对齐"
  - "推理时扩展"
---

[![在线阅读](https://img.shields.io/badge/%E5%9C%A8%E7%BA%BF%E9%98%85%E8%AF%BB-papernotes.org-1f6feb?style=flat-square&logo=readthedocs&logoColor=white)](https://papernotes.org/ICLR2027/image_generation/scaling_transformer_energy-based_models_for_high_quality_image_synthesis/)  
📖 在 [papernotes.org](https://papernotes.org/ICLR2027/image_generation/scaling_transformer_energy-based_models_for_high_quality_image_synthesis/) 阅读本文：支持目录导航、公式/图表渲染与全站搜索。

# Scaling Transformer Energy-Based Models for High Quality Image Synthesis

**会议**: ICLR 2027  
**arXiv**: [2610.31889](https://arxiv.org/abs/2610.31889)  
**OpenReview**: [https://openreview.net/forum?id=ujTYHWhC7t](https://openreview.net/forum?id=ujTYHWhC7t)  
**领域**: 图像生成  
**关键词**: 能量模型, 视觉 Transformer, 图像生成, 表示对齐, 推理时扩展  
**网页版**: [https://papernotes.org/ICLR2027/image_generation/scaling_transformer_energy-based_models_for_high_quality_image_synthesis/](https://papernotes.org/ICLR2027/image_generation/scaling_transformer_energy-based_models_for_high_quality_image_synthesis/)  

## 一句话总结
本文提出在潜在空间运行的 Transformer 能量模型（TEM），通过多层能量头求和与仅针对正样本的正向表示对齐（PRA），首次将纯对比训练的能量模型扩展至 ImageNet $256\times 256$（无 CFG 下 FID-50K 达到 3.82）与 $512\times 512$（FID 8.24），同时完整保留了组合生成、零样本图像补全与单次前向 OOD 检测等原生优势。

## 研究背景与动机
能量模型（Energy-Based Models, EBMs）通过标量能量函数隐式定义数据分布，将概率建模与生成过程彻底解耦。与依赖预设时间步调度和固定去噪轨迹的扩散模型或流匹配模型不同，EBM 在推理阶段可以自由选择采样算法并随时增加 MCMC 步数来扩展推理时计算，还能通过简单的能量相加实现零样本组合生成。然而，尽管具备这些理论优势，纯对比训练的 EBM 长期停留在 CIFAR-10 等低分辨率基准上：一方面，高维像素空间中的 Langevin MCMC 采样极易遭遇维度灾难，混合缓慢且容易模式坍塌；另一方面，传统卷积架构在加深网络时训练极不稳定，往往依赖谱归一化等专用约束却依然难以扩展模型容量。

近期的扩展尝试（如结合扩散轨迹的 EGC、借助外部图像库初始化的对抗 EBM，或结合最优传输目标的 Energy Matching）虽然提升了分辨率，但都引入了偏离纯能量框架的辅助机制，削弱了从高斯噪声出发的单一标量能量建模范式。本质矛盾在于：纯对比 EBM 每次训练仅向网络提供一个标量能量信号，在高分辨率下既难以驱动深层网络学到语义丰富的内部表示，又容易因短程 MCMC 采样器偏离真实模型分布而导致能量地形畸变。

本文的切入点是把现代视觉 Transformer 的可扩展结构引入预训练自编码器的潜在空间，并针对对比 EBM 的训练瓶颈补齐层级能量约束与稠密语义监督。**核心 idea：在冻结 VAE 潜在空间中构建现代 ViT 能量骨干，于多个深度挂载能量头求和以组合从局部纹理到全局语义的约束，并引入仅作用于真实正样本的正向表示对齐（PRA）与采样器匹配正则化，使纯对比 EBM 在高分辨率图像合成中同时实现可扩展性与推理时可控性。**

## 方法详解

### 整体框架
TEM 的目标是在冻结的 Stable Diffusion VAE 潜在空间中学习单一标量能量函数 $E_\theta(z, c)$，使其为真实数据潜变量赋予低能量、为自身 MCMC 采样器生成的负样本赋予高能量。训练时，真实图像经 VAE 编码为正样本潜变量，同时从持久回放缓冲区或高斯噪声初始化负样本链并执行短程 Langevin 更新；网络在多个 Transformer 深度提取标量能量并求和得到总能量，结合对比能量损失、采样器匹配损失以及仅作用于正样本的特征对齐损失进行端到端优化。推理时，仅需从噪声与持久缓冲链出发，通过调整 Langevin 采样步数与步长即可在保真度与多样性之间连续调节，并可直接支持多类别能量相加组合生成、局部掩码补全以及单次前向 OOD 评分。

```mermaid
%%{init: {'flowchart': {'rankSpacing': 24, 'nodeSpacing': 28, 'padding': 6, 'wrappingWidth': 400}}}%%
flowchart TD
    A["输入图像 x+ / 噪声或缓冲初始化 z0"] --> B["潜在空间现代 Transformer 能量骨干<br/>SD-VAE 潜空间 + RoPE/QK-Norm/SwiGLU/AdaLN"]
    B --> C["多层能量提取与层级组合<br/>浅/中/深层能量头求和输出标量 E(z, c)"]
    B -->|正样本中间层特征| D["正向表示对齐（PRA）<br/>轻量 CNN 投影对齐冻结 DINOv2-L"]
    C --> E["采样器匹配与推理时扩展<br/>对比+KL 采样匹配 / 推理期调 T 与 η"]
    D --> E
    E --> F["高保真生成 / 组合生成 / 零样本补全 / OOD 检测"]
```

### 关键设计

**1. 潜在空间现代 Transformer 能量骨干：用紧凑潜空间与现代归一化解决高维采样与深层失稳**

直接在 $256\times 256\times 3$ 像素空间运行 MCMC 不仅计算开销巨大，而且采样链极难混合。TEM 将全部建模与采样转移至预训练 Stable Diffusion VAE 的潜在空间（$32\times 32\times 4$），正样本从编码器后验分布中采样获得，同时对潜变量施加范数裁剪（$256\times 256$ 为 100，$512\times 512$ 为 200，覆盖超过 99.99% 的真实潜变量）以防止采样链发散到无界区域。

在网络架构上，TEM 采用 $2\times 2$ 图像块切分的 ViT 骨干，将最终词元做全局平均池化后经两层 SiLU MLP 输出标量能量。为替代传统 EBM 常用的谱归一化并支撑深层扩展，模型引入了旋转位置编码（RoPE）、用于稳定大规模注意力 logit 的 QK-Norm、SwiGLU 前馈层，以及基于 RMSNorm 的 AdaLN 条件注入机制。实验表明，这套现代 Transformer 配置无需任何 EBM 专用结构约束即可在 33M 至 609M 参数规模上稳定收敛。

**2. 多层能量提取与层级组合：在单一网络内部按深度拆解并组合多尺度能量约束**

以往的能量组合通常需要分别训练多个独立模型再相加，而 Transformer 不同深度天然编码了从底层结构到高层语义的渐进抽象。对于总深度为 $L$ 的 TEM，作者在最接近 $L/k, 2L/k, \dots, L$ 的 $k$ 个模块后各挂载一个能量头（默认 $k=3$），并将所有头的标量输出相加作为总能量。

这种单网络多头设计不仅在同等步数下带来更低的 FID，还实现了生成约束的层级解耦：可视化单头采样结果发现，浅层头主要约束局部纹理细节，中层头主导物体布局，深层头把握全局粗粒度语义；三者在采样初期梯度方向高度一致，随后在后期逐步分化以各自负责对应尺度的细化。

**3. 正向表示对齐（PRA）：为标量对比监督补齐仅限正样本的稠密语义引导**

对比 EBM 每张图仅回传一个标量能量，极难在高分辨率下独自学出判别力强的语义特征。受扩散模型 REPA 启发，TEM 在网络约 $1/3$ 深度处挂载一个带空间归一化的轻量 CNN 投影器 $P_\phi$，将内部 patch 特征与冻结的 DINOv2-large 视觉基础模型（VFM）的归一化特征做逐 patch 余弦相似度最大化：

$$\mathcal{L}_{\mathrm{PRA}}(\theta, P_\phi) = -\frac{1}{N}\sum_{n=1}^{N}\mathrm{sim}\!\left(\bar{h}_{\mathrm{VFM}}(x^+)_{[n]},\, P_\phi\big(h_\theta(z^+)\big)_{[n]}\right)$$

关键之处在于 PRA **只作用于真实正样本，绝不作用于 MCMC 负样本**。原因有二：一是从对比学习角度，主损失正在把负样本推向高能量，若同时对齐负样本的语义特征，反而会将其拉回数据流形内部，直接抵消对比推力；二是从流形角度，MCMC 负样本在训练初期和采样中间步大多远离自然图像流形，VFM 对其提取的特征本身不可靠。与扩散模型将含噪输入对齐干净目标以引导去噪轨迹不同，PRA 中双方看到的都是同一张干净正样本，它不干涉采样轨迹，而是直接塑形低能量区域的语义几何结构。

**4. 采样器匹配与推理时扩展：对齐短程采样分布并在推理期无重训调节质量与多样性**

有限步短程 Langevin 采样得到的分布 $q_\theta$ 与真实模型分布 $p_\theta$ 存在偏差，容易导致能量函数把地形塑造成自身采样器无法下降的形态。为此，TEM 沿用 $\mathrm{KL}(q_\theta \| p_{\mathrm{sg}(\theta)})$ 导出的采样器匹配损失：利用停梯度冻结能量参数，仅经由最后一步采样反向传播二阶梯度，压低采样器输出能量（$\mathcal{L}_{\mathrm{opt}}$），同时通过计算样本到回放缓冲区的最近邻 $L_2$ 对数距离作为非参数熵正则（$\mathcal{L}_{\mathrm{ent}}$）来维持多样性。

在推理阶段，TEM 将 Langevin 更新中的步长 $\eta$ 与固定噪声尺度 $\sigma$ 解耦：增大步长 $\eta$ 或将采样步数 $T$ 延长至训练期（40 步）之外，会放大确定性能量梯度项相对于随机噪声的比重，从而持续锐化图像并提升类别典型性，产生类似扩散模型 CFG 的保真度-多样性权衡曲线，且无需训练无条件分支或额外网络评估。此外，评估采用持久链协议时，即使采样链运行超过 40 步，也只将第 40 步的状态写回缓冲区，保证缓冲区分布始终与训练动力学一致。

### 损失函数 / 训练策略
总训练目标由对比能量损失、采样器匹配损失和正向表示对齐损失三部分加权组成：

$$\mathcal{L}_{\mathrm{total}} = \mathcal{L}_{\mathrm{contrast}} + \lambda_1 \mathcal{L}_{\mathrm{sampler\text{-}match}} + \lambda_2 \mathcal{L}_{\mathrm{PRA}}$$

其中 $\mathcal{L}_{\mathrm{contrast}} = E(z^+) - E(q_\theta(z_0)) + \lambda\{E(z^+)^2 + E(q_\theta(z_0))^2\}$，能量 $L_2$ 正则项（$\lambda=1$）用于消除能量绝对幅度的漂移；$\lambda_1=1$、$\lambda_2=0.6$。训练使用 bfloat16 混合精度、Adam 优化器（学习率 $2\times 10^{-4}$、$\beta_1=0, \beta_2=0.999$、无权重衰减）、批大小 256、EMA 衰减 0.9999，共训练 50K 步（TEM-XL 在 4 张 H200 上耗时约 6 天）。训练期采样采用 40 步、步长 $\eta=500$、噪声尺度 $\sigma=0.05$，回放缓冲区容量 16,000、回放概率 0.99，且以 0.15 的概率将类别标签替换为 null token 以支持无条件能量推理与 OOD 检测。

## 实验关键数据

### 主实验
在 ImageNet $256\times 256$ 和 $512\times 512$ 类别条件生成基准上（评估指标为 FID-50K，所有 TEM 结果均无 CFG，采用 60 步推理），TEM-XL 在无引导设定下超越同规模扩散 Transformer，并展现出显著更低的总训练计算量：

| 模型 | 参数量 | 256 NFE/步数 | 256 FID↓ (无 CFG) | 256 FID↓ (有 CFG) | 512 FID↓ (无 CFG) | 256 训练 FLOPs |
|------|--------|--------------|-------------------|-------------------|-------------------|----------------|
| BigGAN-deep | 112M | 1 | 6.95 | – | 8.43 | – |
| GigaGAN | 569M | 1 | 3.45 | – | – | – |
| MaskGIT | 227M | 8 / 12 | 6.18 | – | 7.32 | – |
| DiT-XL/2 | 675M | 250 | 9.62 | 2.27 | 12.03 | 638 E |
| SiT-XL/2 | 675M | 250 | 8.30 | 2.06 | – | 638 E |
| SiT-XL/2+REPA | 675M | 250 | 5.90 | 1.42 | – | 393 E |
| **TEM-L (Ours)** | 415M | 60 | **4.74** | – | – | – |
| **TEM-XL (Ours)** | 609M | 60 | **3.82** | – | **8.24** | **146 E** |

在 EBM 原生下游能力验证上，TEM 同样表现突出：CLEVR $256\times 256$ 位置条件组合生成（下采样至 $128\times 128$ 统一评估）中，TEM 在 1/2/3 物体组合准确率上分别达到 **0.956 / 0.766 / 0.274**，全面领先 Composable Diffusion（0.863 / 0.598 / 0.262）；在以 ImageNet-1k 验证集为 ID 的四个标准 OOD 基准上，TEM-XL 单次前向输出的标量能量平均 AUROC 达到 **0.717**（iNaturalist 0.904、Textures 0.687、Places365 0.636、SUN 0.640），明显高于 DiT-XL/2（0.598）、SiT-XL/2（0.573）与同样使用 DINOv2 对齐的 SiT-XL/2+REPA（0.549）。

### 消融实验
以下为 TEM-B 在 ImageNet $256\times 256$ 上训练 50K 步的损失项、表示对齐方式与多头数量消融，以及 TEM-XL 的推理时步数权衡分析：

| 配置 | 模型 | FID-50K ↓ | IS ↑ | Precision / Recall | 说明 |
|------|------|-----------|------|--------------------|------|
| 仅 $\mathcal{L}_{\mathrm{contrast}}$（3 头） | TEM-B | 121.11 | – | – | 采样器与模型分布失配，难以收敛 |
| $+\mathcal{L}_{\mathrm{opt}}$ | TEM-B | 46.30 | – | – | 采样器能量最小化带来大幅跃升 |
| $+\mathcal{L}_{\mathrm{ent}}$（无对齐） | TEM-B | 42.76 | – | – | 熵正则缓解模式坍塌 |
| $+\mathcal{L}_{\mathrm{PRA}}$（正+负样本对齐） | TEM-B | 36.60 | – | – | 对齐负样本抵消大部分表示监督收益 |
| $+\mathcal{L}_{\mathrm{PRA}}$（完整 3 头） | TEM-B | **19.86** | – | – | 仅对齐正样本使 FID 下降超一半 |
| 完整损失（1 头 / 2 头） | TEM-B | 20.95 / 20.50 | – | – | 单头与双头均弱于三头层级组合 |
| 推理 40 步（训练步数） | TEM-XL | 7.63 | 106.0 | 0.65 / 0.65 | 残留噪声较多，多样性最高 |
| 推理 60 步（主结果） | TEM-XL | **3.82** | 176.2 | 0.76 / 0.57 | FID 与 IS 同步改善，综合最优 |
| 推理 80 步 | TEM-XL | 4.72 | 221.1 | 0.81 / 0.51 | 精度继续上升但召回下降，类 CFG 权衡 |

### 关键发现
- **采样器匹配与正向表示对齐是最核心的两个杠杆**：去掉 $\mathcal{L}_{\mathrm{opt}}$ 会让 TEM-B 的 FID 从 46.30 恶化到 121.11，去掉 PRA 则会从 19.86 退化到 42.76；而若把对齐错误地扩展到负样本（Pos+Neg RA），FID 仅停留在 36.6，直接印证了「负样本远离数据流形、不能作为 VFM 对齐目标」的理论分析。
- **计算效率并非纯对比 EBM 的绝对短板**：尽管每步训练因 40 步 Langevin 采样和二阶梯度开销更高，但 TEM-XL 仅需 50K 步即可收敛，总训练量 146 EFLOPs 显著低于 SiT-XL/2+REPA（393 EFLOPs）与 DiT-XL/2（638 EFLOPs）；推理时单张图像 60 步耗费 14.48 TFLOPs，也低于 250 步无引导 DiT/SiT 的 29.66 TFLOPs。
- **OOD 检测优势来自标量能量本身而非 VFM 对齐**：同样接受 DINOv2-L 特征对齐的 SiT-XL/2+REPA 在 OOD 基准上平均 AUROC 仅为 0.549，反而略低于未对齐的 SiT（0.573），说明真正拉开差距的是 EBM 直接输出未归一化密度标量的范式优势。
- **扩展律清晰且单调**：从 TEM-S（33M）扩展到 TEM-XL（609M），FID 随训练步数与累计 GFLOPs 均呈平滑下降趋势，且在相同计算预算下的下降斜率陡于无引导扩散基线。

## 亮点与洞察
- **把「只对齐正样本」讲透了**：将扩散模型的表示对齐迁移到对比 EBM 并不是简单照搬，作者从对比推力冲突与流形偏离两个视角精准指出对齐负样本为何有害，并用 19.9 vs 36.6 的清晰消融给出了极有说服力的验证。
- **单网络多层能量头把 EBM 组合性内化到了架构里**：无需训练多个模型，直接在单一 Transformer 的浅/中/深层挂载能量头求和，既提升了生成质量，又自然分解出了纹理、布局与语义三层可解释的能量成分。
- **无 CFG 的推理时质量-多样性连续调节**：通过把 Langevin 步长与固定噪声解耦并延长采样步数，单次网络配置就能复现类似 CFG 的 Precision-Recall / FID-IS 权衡曲线，避免了双倍网络评估的额外开销。
- **可迁移的设计思路**：PRA 的「仅对流形内正样本做基础模型对齐」原则可直接迁移到对比学习、异常检测或基于奖励/能量的后训练验证器中，避免对离群负样本施加错误的语义约束。

## 局限与展望
- **迭代采样仍是主要效率瓶颈**：训练与推理都依赖多步输入梯度（每步约 $2F$），在 $512\times 512$ 分辨率下耗时是 $256\times 256$ 的 3–4 倍；作者指出未来可引入前馈提议网络（proposal model）先生成低能量候选，再用少量 MCMC 步数精修。
- **延长采样会损失多样性并依赖持久缓冲**：采样步数超过 60 步后 Recall 明显下滑、FID 回升，且评估阶段依赖 5,000 条初始化后的持久回放链；设计自适应噪声调度或跨模式跳转提议有助于同时兼顾高保真与高覆盖。
- **有引导（CFG）上限与高分辨率细节仍有差距**：虽然 TEM-XL 在无 CFG 下大幅领先 DiT/SiT，但相比开启 CFG 的 SiT-XL/2+REPA（FID 1.42）和 VAR-d30（1.92）仍有一定距离，且 $512\times 512$ 下的 FID（8.24）仍有较大优化空间。

## 相关工作与启发
- **vs DiT / SiT / REPA**：扩散与流匹配模型绑定预设时间步与去噪轨迹，配合 CFG 后绝对 FID 极低，但缺乏单一全局标量能量且难以原生组合或单步 OOD 评分；TEM 以更少的训练计算量在无 CFG 下取得更低 FID，同时保留组合生成、零样本补全与单次前向 OOD 检测能力。
- **vs 早期短程 MCMC 对比 EBM（Du & Mordatch 2019 / IGEBM 2020）**：早期工作依赖卷积网络与谱归一化，在像素空间局限于 $32\times 32$ 级别；TEM 继承了短程 Langevin、持久回放缓冲区与采样器匹配思想，但通过潜在空间、现代 ViT、多层能量头与 PRA 真正突破了高分辨率扩展瓶颈。
- **vs 混合式扩展 EBM（EGC / 对抗 EBM / Energy Matching / EqM）**：这些工作要么借道扩散去噪轨迹、外部图像初始化或最优传输损失，要么只隐式建模梯度场（EqM 显式标量能量版 FID 高达 73+）；TEM 证明仅靠纯对比训练和自身 MCMC 负样本，显式标量能量模型同样能在 ImageNet 高分辨率上具备竞争力。

## 评分
- 新颖性: ⭐⭐⭐⭐⭐ 首次将纯对比训练的显式标量 EBM 稳定扩展到 ImageNet 256/512，多层能量头与正样本专属 PRA 切中要害。
- 实验充分度: ⭐⭐⭐⭐⭐ 涵盖主实验、计算量核算、缩放曲线、细致消融，以及组合生成、补全和 OOD 检测三类原生应用验证。
- 写作质量: ⭐⭐⭐⭐⭐ 问题定位精准，理论动机与实验设计前后呼应，附录的超参与 FLOP 核算透明详尽。
- 价值: ⭐⭐⭐⭐⭐ 为非扩散/非自回归生成范式重新打开了高分辨率扩展路径，对推理时计算扩展与统一生成-判别建模极具启发。

<!-- RELATED:START -->

<div class="related-papers" markdown="1">

## 相关论文

- [\[CVPR 2025\] 3DTopia-XL: Scaling High-Quality 3D Asset Generation via Primitive Diffusion](../../CVPR2025/image_generation/3dtopia-xl_scaling_high-quality_3d_asset_generation_via_primitive_diffusion.md)
- [\[ICLR 2026\] Scaling Group Inference for Diverse and High-Quality Generation](../../ICLR2026/image_generation/scaling_group_inference_for_diverse_and_high-quality_generation.md)
- [\[ICLR 2026\] PQGAN: Product-Quantised Image Representation for High-Quality Image Synthesis](../../ICLR2026/image_generation/pqgan_product-quantised_image_representation_for_high-quality_image_synthesis.md)
- [\[ICLR 2027\] AReA: Adaptive Receptive-Field Attention for Efficient High-Resolution Diffusion Transformers](area_adaptive_receptive-field_attention_for_efficient_high-resolution_diffusion_.md)
- [\[NeurIPS 2025\] UltraHR-100K: Enhancing UHR Image Synthesis with A Large-Scale High-Quality Dataset](../../NeurIPS2025/image_generation/ultrahr-100k_enhancing_uhr_image_synthesis_with_a_large-scale_high-quality_datas.md)

</div>

<!-- RELATED:END -->
