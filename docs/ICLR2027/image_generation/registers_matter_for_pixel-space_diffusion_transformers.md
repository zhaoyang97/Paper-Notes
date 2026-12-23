---
title: >-
  [论文解读] Registers Matter for Pixel-Space Diffusion Transformers
description: >-
  [ICLR 2027][图像生成][像素空间扩散模型] 本文揭示了像素空间 Diffusion Transformer（DiT）虽然不像 ViT 那样存在 patch token 高范数异常点，却依然显著受益于深层注入的 register token（用于吸收范数、平滑高噪声特征并编码全局语义），并据此提出 Register Guidance（RG），在 ImageNet 256×256 和 512×512 上显著超越原有 CFG 基线（如 JiT-H/16 达到 FID 1.80，超越参数量翻倍的 2B JiT-G/16）。
tags:
  - "ICLR 2027"
  - "图像生成"
  - "像素空间扩散模型"
  - "Transformer"
  - "Register Token"
  - "Register Guidance"
  - "特征平滑性"
---

[![在线阅读](https://img.shields.io/badge/%E5%9C%A8%E7%BA%BF%E9%98%85%E8%AF%BB-papernotes.org-1f6feb?style=flat-square&logo=readthedocs&logoColor=white)](https://papernotes.org/ICLR2027/image_generation/registers_matter_for_pixel-space_diffusion_transformers/)  
📖 在 [papernotes.org](https://papernotes.org/ICLR2027/image_generation/registers_matter_for_pixel-space_diffusion_transformers/) 阅读本文：支持目录导航、公式/图表渲染与全站搜索。

# Registers Matter for Pixel-Space Diffusion Transformers

**会议**: ICLR 2027  
**arXiv**: [2605.16147](https://arxiv.org/abs/2605.16147)  
**OpenReview**: [https://openreview.net/forum?id=D4LqhTwVzh](https://openreview.net/forum?id=D4LqhTwVzh)  
**领域**: 图像生成  
**关键词**: 像素空间扩散模型, Diffusion Transformer, Register Token, Register Guidance, 特征平滑性  
**网页版**: [https://papernotes.org/ICLR2027/image_generation/registers_matter_for_pixel-space_diffusion_transformers/](https://papernotes.org/ICLR2027/image_generation/registers_matter_for_pixel-space_diffusion_transformers/)  

## 一句话总结
本文揭示了像素空间 Diffusion Transformer（DiT）虽然不像 ViT 那样存在 patch token 高范数异常点，却依然显著受益于深层注入的 register token（用于吸收范数、平滑高噪声特征并编码全局语义），并据此提出 Register Guidance（RG），在 ImageNet 256×256 和 512×512 上显著超越原有 CFG 基线（如 JiT-H/16 达到 FID 1.80，超越参数量翻倍的 2B JiT-G/16）。

## 研究背景与动机
在视觉 Transformer（ViT，如 DINOv2）中，特征图常出现集中在低信息背景区域的高范数 patch token 异常点（outliers），破坏注意力图和稠密预测质量；引入不参与损失计算的额外可学习 register token，已被证明可以吸收这些异常点并净化特征图。随着图像扩散模型广泛转向 Transformer 架构（DiT / SiT）并重新探索摆脱预训练自编码器的像素空间端到端训练（如 JiT、PixelDiT、pMF），像素空间 DiT 在形式上越来越接近标准 ViT，自然引出两个问题：DiT 是否也存在类似 ViT 的高范数 patch 异常点？register token 对扩散生成是否有效？

作者的系统性分析给出了一个反直觉的答案：无论在像素空间还是潜空间，DiT 的 patch token 范数分布都高度均匀，注意力图也没有背景异常点——原因在于判别式 ViT 只需聚合全局表征，而扩散模型中每一个 patch token 都直接参与去噪损失计算，客观上没有空间去承载高范数异常点。然而，当向 DiT 注入不参与损失的 register token 后，register 内部却会自发涌现出高范数异常点，且像素空间模型的生成质量（FID）大幅提升，而 VAE 潜空间增益有限、DINOv2 特征空间（RAE）甚至出现性能下降。进一步剖析表明，像素空间去噪面对更高维、噪声更强的目标，其 patch 特征范数远高于潜空间、中间特征图空间噪声（Total Variation）极大；register 的作用不是“转移已有异常点”，而是分担全局语义与范数压力，在高噪声阶段显著平滑图像 patch 特征。同时，近期像素空间 DiT（如 JiT）中效果惊人的 in-context 类别条件 token，其主要增益也正是来源于这种隐式 register 机制。

既然 register token 能在保持图像主体内容不变的前提下显著改善物体结构连贯性与视觉细节，作者进一步借鉴 AutoGuidance 的思想，将同一模型在“无 register”条件下的预测视为天然且对齐良好的弱模型（weak counterpart）。**核心 idea：通过在训练或微调阶段以小概率整批丢弃 register token，使单个像素空间 DiT 同时具备有无 register 两种前向能力，并在采样时以二者预测之差构造 Register Guidance（RG），与 CFG 互补叠加，在不改变主体内容的前提下进一步放大 register 带来的结构与细节增益。**

## 方法详解

### 整体框架
本文方法建立在像素空间流匹配（Flow Matching）Transformer（以 JiT 为主，采用 $x$-prediction 与前向插值 $x_t = t x + (1-t)\epsilon$，其中 $t=1$ 为干净图像、$t=0$ 为纯噪声）之上。输入带噪像素图像经分块后先通过前 4 层标准单流 Transformer，从第 4 层起将 32 个 register token（由复制的类别嵌入或可学习参数初始化，不参与去噪损失）拼接到 patch 序列中共同进行自注意力交互，使深层特征在高噪声阶段更平滑且语义结构更清晰。在训练或微调阶段，模型按概率 $p$ 整批丢弃 register token 以统一学习“有/无 register”两种推理模式；在采样阶段，同时前向计算有 register、无 register 以及无条件三种预测，将 Register Guidance 与 CFG 线性叠加驱动去噪轨迹。此外，作者还在附录中探索了面向深层阶段的紧凑双流架构扩展，在零额外 GFLOPs 下进一步解耦 register 与 patch 的参数处理。

```mermaid
%%{init: {'flowchart': {'rankSpacing': 24, 'nodeSpacing': 28, 'padding': 6, 'wrappingWidth': 400}}}%%
flowchart TD
    A["带噪像素图像 z_t + 类别标签 y<br/>前 4 层单流处理图像 Patch Token"] --> B["深层延迟注入与双角色分化<br/>第 4-11 层拼接 32 个 Register Token<br/>分化为范数汇点与全局语义载体"]
    B -.->|可选架构扩展| F["紧凑双流 Register 处理架构<br/>解耦 RMSNorm / MLP / LoRA-adaLN<br/>共享 Self-Attention（+0 GFLOPs）"]
    B --> C["统一模型的 Register Dropout 训练<br/>训练或微调时以概率 p 整批丢弃 Register<br/>对齐有无 Register 的前向预测"]
    C --> D["Register Guidance 与 CFG 联合采样<br/>以无 Register 预测为弱模型构造引导项<br/>与无条件 CFG 叠加更新速度场"]
    D --> E["高质量像素空间生成图像"]
```

### 关键设计

**1. 深层延迟注入与双角色分化：解决早期低语义干扰与高噪声像素特征混乱问题**

与 ViT 通常在首层注入 4 个 register 不同，像素空间 DiT（如 12 层的 pDiT-B/16）在早期层尚未形成有效语义结构；若从第 0 层就引入 register，线性探测表明大量非汇点 register 捕获不到有效语义，反而向后续层传播弱信号，导致性能退化至与无 register 持平。因此，本文采用深层延迟注入策略：前 4 层（blocks 0–3）仅处理图像 patch token，从第 4 层起（blocks 4–11）才拼接多达 32 个 register token，且这些 token 不参与最终去噪损失。

进入深层后，register token 会在 MLP 子层之后自发分化为两类角色（block 5 的 MLP 输出处范数放大最高可达 $\times 499$）：一部分演化为高范数“范数汇点（norm sinks）”，线性探测分类精度仅约 $0.02$，负责吸收图像 patch 的幅值压力；另一部分保持中低范数但具备高语义线性探测精度（最高约 $0.9$），分别关注前景部位与背景等不同语义区域，充当全局语义载体。这种分工在所有时间步一致降低了 patch token 的特征范数，并显著降低了高噪声阶段（$t \in [0, 0.2]$）中间特征图的空间 Total Variation（TV），从而在流匹配决定图像主体的关键高噪声区间提供更平滑、更具空间组织性的表征。对于 JiT 等使用 in-context 类别条件的模型，用复制的类别嵌入初始化这 32 个深层 token 还能提供更好的初始表示，进一步略微优于纯可学习 register。

**2. 统一模型的 Register Dropout 训练：消除双模型引导的预测失配与视觉伪影**

如果直接拿两个独立训练的“有 register”和“无 register”模型来做差值引导，尽管两者生成的图像主体相似，但隐式轨迹存在细微失配，一旦增大引导强度就会引入明显伪影。为此，本文采用单一网络统一支持两种推理模式：在原有流匹配训练流程中，引入 register 丢弃概率 $p$，每次训练迭代按概率 $p$ 整批移除所有 register token（实现上通过区分有无 register 的独立 batch 完成，也可等价地通过自注意力掩码实现）。

这种统一训练强制同一套主干权重在有无 register 两种条件下共享表征空间，使两种预测高度对齐，高引导强度下的伪影完全消失。从零训练（600 epochs）时，极小的 $p=0.03$ 即可在不损害原模型 CFG 基线（3.71 → 3.69）的前提下解锁强效 RG；更重要的是，该方法支持对已预训练好的 JiT 权重进行低成本微调（仅 50 epochs、学习率 $2\times 10^{-5}$、较大丢弃率 $p=0.3$），无需从头重训即可赋予现有像素空间模型 RG 能力。

**3. Register Guidance 与 CFG 联合采样：将无 Register 预测转化为无需人工设计的弱模型引导**

AutoGuidance 证明用弱版本模型替代无条件模型做引导可以同时提升质量与多样性，但在 JiT 这类像素空间设定下如何挑选合适的弱模型颇具挑战，且已有工作发现直接套用标准 AutoGuidance 在 JiT 上无效。本文利用“无 register 预测保留图像主体但结构较弱、细节较糙”的特性，天然获得了与强模型精准对齐的弱模型。推理时在每个采样步分别计算有 register 的预测速度场 $v_r$ 和无 register 的预测速度场 $v_{nr}$（由 $x$-prediction 换算为 $v = (x_{\text{pred}} - z)/(1-t)$），单独使用 RG 时以 $v_{\text{rg}} = v_{nr} + w_{\text{rg}}(v_r - v_{nr})$ 更新样本。

由于 register 编码的全局结构与空间连贯性信息独立于类别标签信号，RG 与 CFG 高度互补。联合采样时只需额外计算一次带 register 的无条件预测 $v_u$（输入空类别标签 $y_0$），并将两个引导方向线性叠加：

$$v = v_u + w_{\text{cfg}}(v_r - v_u) + w_{\text{rg}}(v_r - v_{nr})$$

采样阶段同样配合区间引导（interval guidance）策略：单独 RG 作用在 $t \in [0.03, 0.9]$，RG+CFG 联合模式作用在 $t \in [0.1, 1.0]$，在不同模型尺寸下通过调节 $(w_{\text{rg}}, w_{\text{cfg}})$ 实现最佳 FID 与结构保真度。

**4. 紧凑双流 Register 处理架构：针对异质 Token 角色的参数高效解耦（附录扩展）**

既然 register 与 patch token 的范数尺度和功能截然不同，完全共享单流参数存在次优性，但像 MM-DiT 那样全量复制双流参数会让 JiT-B/16 参数量暴涨约 77%（131M → 230M）。作者通过逐模块消融发现，在 RMSNorm、adaLN、Attention 和 MLP 四个组件中，MLP 与 adaLN 的解耦贡献最大，而解耦 Attention 几乎无益甚至略差于共享。

因此，紧凑双流设计在前 4 层保持单流，仅在引入 register 的第 4–11 层切换为选择性双流：对参数极少的 RMSNorm 直接独立双份；对 SwiGLU MLP 共享前段线性投影与 SiLU 门控，仅将输出投影拆分为 patch 与 register 两支；对 adaLN 保留共享调制主干，仅给 register 分支叠加秩为 128 的轻量 LoRA 修正；对 Self-Attention 保持全共享。该设计仅增加约 14% 参数量（131M → 149M）且 **GFLOPs 零增加**（23.8 GFLOPs），在 256×256 和 512×512 分辨率下均稳定改善 JiT 基线，且与 PixelREPA 等表征对齐方法正交互补。

### 损失函数 / 训练策略
- **训练目标**：沿用 JiT 的像素空间流匹配 $x$-prediction 设定，前向加噪为 $z = t x + (1-t)\epsilon$，目标速度场为 $v = (x - z)/(1-t)$，预测速度场为 $v_{\text{pred}} = (x_{\text{pred}} - z)/(1-t)$，损失函数为速度场均方误差 $\mathcal{L} = \|v - v_{\text{pred}}\|_2^2$。register token 不参与损失计算。
- **从零训练配置**：ImageNet 256×256（patch size 16）与 512×512（patch size 32），训练 600 epochs，B/L 模型 batch size 为 1024（512 分辨率 H 模型因算力受限用 512），register 丢弃概率 $p = 0.03$。
- **预训练微调配置（主表最优结果）**：加载官方预训练 JiT 权重，以更小学习率 $2\times 10^{-5}$ 和更高丢弃率 $p = 0.3$ 仅微调 50 epochs。
- **推理引导超参**：RG+CFG 在 $t \in [0.1, 1.0]$ 启用，JiT-B/16 与 B/32 取 $w_{\text{rg}}=1.8, w_{\text{cfg}}=2.0$；L/16 与 L/32 取 $w_{\text{rg}}=1.4, w_{\text{cfg}}=1.6$；H/16 与 H/32 取 $w_{\text{rg}}=1.1, w_{\text{cfg}}=1.4$。

## 实验关键数据

### 主实验
在 ImageNet 256×256 与 512×512 类别条件生成基准上，对预训练 JiT 权重进行 50 epoch 的 register-dropout 微调并启用 CFG+RG，各项模型尺寸均取得稳定显著的 FID 下降（表 6、表 7）：

| 分辨率 | 模型 | 参数量 | 原版 JiT (FID↓ / IS↑) | 本文 CFG+RG (FID↓ / IS↑) | FID 提升 |
|---|---|---|---|---|---|
| ImageNet 256×256 | JiT-B/16 | 131M | 3.66 / 275.1 | **2.96** / 251.1 | -0.70 |
| ImageNet 256×256 | JiT-L/16 | 459M | 2.36 / 298.5 | **2.00** / 274.5 | -0.36 |
| ImageNet 256×256 | JiT-H/16 | 953M | 1.86 / 303.4 | **1.80** / 270.1 | -0.06（优于 2B JiT-G/16 的 1.82） |
| ImageNet 512×512 | JiT-B/32 | 133M | 4.02 / 271.0 | **3.34** / 255.9 | -0.68 |
| ImageNet 512×512 | JiT-L/32 | 462M | 2.53 / 299.9 | **2.23** / 283.5 | -0.30 |
| ImageNet 512×512 | JiT-H/32 | 956M | 1.94 / 309.1 | **1.87** / 286.9 | -0.07 |

不同训练空间（RAE 潜空间 / VAE 潜空间 / 像素空间）下引入 register token 的对比（表 2，ImageNet 256×256 FID↓）：

| 训练空间 | 骨干网络 | Base (w/o → w/ reg) | Large (w/o → w/ reg) | 效果总结 |
|---|---|---|---|---|
| RAE 空间（DINOv2） | DiT$^{\text{DH}}$ | 6.58 → 7.48 (+0.90) | 3.91 → 4.44 (+0.53) | 性能退化 |
| VAE 空间 | SiT | 10.40 → 9.40 (-1.00) | 2.53 → 2.38 (-0.15) | 小幅增益 |
| 像素空间 | pDiT | 7.39 → **5.30** (-2.09) | 3.52 → **2.69** (-0.83) | 增益最大 |

### 消融实验
在 pDiT-B/16（12 层）上消融 register 数量与注入层范围（表 3，ImageNet 256×256 FID↓）：

| 配置（数量 / 起止层） | Epoch 40 | Epoch 80 | Epoch 120 | 说明 |
|---|---|---|---|---|
| 32 / 层 4–11 | 37.7 | **9.59** | **6.45** | 最优配置，深层注入 + 充足 token 数 |
| 32 / 层 4–9 | **36.9** | 9.95 | 6.65 | 最末两层贡献较小 |
| 16 / 层 4–11 | 40.4 | 10.2 | 6.80 | 减少数量后性能略降 |
| 4 / 层 4–11 | 46.3 | 12.8 | 8.37 | 沿用 ViT 常用的 4 个 token 明显不足 |
| 32 / 层 0–11 | 59.7 | 19.3 | 11.9 | 从首层注入反而略差于无 register |
| 32 / 层 0–4 | 62.4 | 19.6 | 12.3 | 仅早期注入完全无效 |
| 无 register | 60.6 | 18.4 | 11.1 | 基线 |

在 JiT-B/16（从零训练 600 epochs）上消融 register 丢弃概率 $p$（表 4，ImageNet 256×256 FID↓）：

| 丢弃概率 $p$ | CFG | RG | RG+CFG | 说明 |
|---|---|---|---|---|
| 0.0 | 3.71 | 13.13 | 8.02 | 原版 JiT，不具备无 register 预测能力，RG 失效 |
| 0.1 | 3.96 | 4.55 | 3.85 | 丢弃率偏高，损害原 CFG 基线 |
| 0.05 | 3.80 | 3.60 | 3.47 | RG 已超过原版 CFG |
| **0.03** | **3.69** | **3.46** | **3.32** | 最优折中，不损 CFG 且 RG+CFG 最优 |
| 0.01 | 3.86 | 3.77 | 3.64 | 无 register 分支训练不足 |

### 关键发现
- **深层注入是像素空间 DiT 发挥 register 效力的决定性因素**：将 32 个 register 从第 4 层移回第 0 层，120 epoch 的 FID 直接从 6.45 恶化至 11.9（甚至不如无 register 的 11.1），与 ViT 的经验完全相反。
- **纯粹的 register 机制解释了 JiT 中 in-context 条件的大部分增益**：以 600 epoch 的 pDiT-H/16 为例，无 register 为 2.35，加入纯可学习 register 降至 2.02，换用 in-context 类别 token 进一步降至 1.90；在 PixelDiT-XL/16 上两者更是打平（120 epoch 均为 2.12 vs. 无 register 的 2.25）。
- **跨骨干与跨方法正交性**：即便统一换用 pDiT 骨干跑 RAE/VAE/像素空间，依然复现“像素收益最大、VAE 微弱、RAE 退化”的规律（表 10）；紧凑双流架构（+14% 参数，+0 GFLOPs）可将 JiT-B/16 从 3.71 降至 3.41、JiT-L/16 从 2.47 降至 2.32，并与 PixelREPA 叠加进一步降至 3.23。
- **RG 与 CFG 的互补性及 IS 权衡**：RG 单独使用就能在所有从零训练尺寸上击败 CFG（如 L/16 上 RG 2.18 vs. CFG 2.47），RG+CFG 进一步取得最低 FID；但在微调主表中，启用 CFG+RG 后 FID 显著下降的同时，Inception Score（IS）有一定回落（如 JiT-H/16 从 303.4 降至 270.1），反映出样本多样性与类条件锐度之间的典型权衡。

## 亮点与洞察
- **打破 ViT 到 DiT 的惯性直觉**：论文没有止步于“DiT 没有 patch 异常点所以不需要 register”的表面结论，而是指出全 patch 参与去噪损失压制了异常点形成，进而发现 register 实际上是通过降低 patch 范数、平滑高噪声阶段特征和分化双角色来起作用的。
- **把经验技巧统一到机制解释下**：对 JiT 的 in-context 类别 token 和 SD3.5/FLUX/Qwen-Image 等文生图模型的文本序列做范数与线性探测分析，揭示这些不直接参与去噪损失的附加 token 都在隐式扮演 register 角色，把此前看似孤立的架构现象串联了起来。
- **极简且可迁移的弱模型构造范式**：Register Guidance 用“丢弃 register 的同一模型”给出了一种零额外架构设计成本、天然对齐的 AutoGuidance 弱模型，且只需 50 epoch 低学习率微调即可适配已有 checkpoint；这一思路很有潜力迁移至带有隐式 register（如文生图中的 padding/附加文本 token 或视频 DiT 的 sink 帧）的更大规模生成模型。

## 局限与展望
- **评测范围仍集中在 ImageNet 类条件像素模型**：虽然附录分析了若干开源文生图模型（FLUX、SD3.5、Qwen-Image、Z-Image）的文本 token 异常点，但 Register Guidance 本身尚未在文生图或视频生成任务上进行端到端训练与评测。
- **推理计算开销增加与超参敏感**：RG+CFG 联合模式在区间内每步需要三次前向传播（有 register 有条件、无 register 有条件、有 register 无条件），相比标准 CFG 增加了约 50% 的 NFE，且微调和采样需针对不同规模调节 $p$、$w_{\text{rg}}$ 与引导区间。
- **底层理论解释与 IS 回落仍待深挖**：作者坦承尚未给出“为什么像素空间更需要高范数汇点来平滑特征”的完整理论推导，同时 RAE 空间加 register 反而退化的深层原因、以及如何在提升 FID 的同时保持高 IS，都是值得继续探索的方向。

## 相关工作与启发
- **vs ViT Registers (Darcet et al., 2023)**：ViT 引入 register 是为了从首层开始吸收已有背景 patch 异常点，通常 4 个即够且不降低普通 patch 范数；本文发现像素空间 DiT 本身无 patch 异常点，需要深层延迟注入（第 4 层起）和更多 token（32 个），通过整体压低 patch 范数和平滑高噪声特征来提升生成质量。
- **vs AutoGuidance (Karras et al., 2024)**：AutoGuidance 用较小或欠训练的坏模型引导主模型，但在 JiT 像素空间框架下难以挑选有效弱模型甚至失效；本文通过 register dropout 在单一模型内构造对齐良好的“无 register”弱分支，既免去外部弱模型搜索又消除双模型失配伪影。
- **vs JiT (Li & He, 2025) & 通道异常点引导 (Gan et al., 2025)**：JiT 提出深层注入重复类别嵌入作为 in-context 条件，本文证明其主要增益源于隐式 register 行为；与同期移除特征通道异常点做弱模型引导的工作相比，移除整组 register token 提供的弱模型差异更强，不仅改善局部细节，还显著提升全局物体结构与连贯性。

## 评分
- 新颖性: ⭐⭐⭐⭐⭐ 揭示了像素空间 DiT 中 register 的反直觉机制，统一解释了 in-context token 的成功并自然引出 Register Guidance。
- 实验充分度: ⭐⭐⭐⭐☆ 覆盖像素/VAE/RAE 多空间、多尺寸、两分辨率、从零训练与微调、双流架构及 REPA 互补性，仅缺文生图端到端 RG 验证。
- 写作质量: ⭐⭐⭐⭐⭐ 分析层层递进，从现象观察到特征平滑度/线性探测归因再到方法落地，逻辑清晰且图表证据扎实。
- 价值: ⭐⭐⭐⭐⭐ 对像素空间扩散 Transformer 的架构设计（延迟注入、数量、双流解耦）与推理引导提供了直接可用的工程与理论参考。

<!-- RELATED:START -->

<div class="related-papers" markdown="1">

## 相关论文

- [\[CVPR 2026\] PixelDiT: Pixel Diffusion Transformers for Image Generation](../../CVPR2026/image_generation/pixeldit_pixel_diffusion_transformers_for_image_generation.md)
- [\[ICLR 2027\] GeoShrink: Accelerating Diffusion Transformers with Two Lines of Code](geoshrink_accelerating_diffusion_transformers_with_two_lines_of_code.md)
- [\[CVPR 2026\] DiP: Taming Diffusion Models in Pixel Space](../../CVPR2026/image_generation/dip_taming_diffusion_models_in_pixel_space.md)
- [\[ICLR 2027\] AReA: Adaptive Receptive-Field Attention for Efficient High-Resolution Diffusion Transformers](area_adaptive_receptive-field_attention_for_efficient_high-resolution_diffusion_.md)
- [\[NeurIPS 2026\] PixelDiT2: Representation-Grounded Pixel Diffusion Transformers](../../NeurIPS2026/image_generation/pixeldit2_representation-grounded_pixel_diffusion_transformers.md)

</div>

<!-- RELATED:END -->
