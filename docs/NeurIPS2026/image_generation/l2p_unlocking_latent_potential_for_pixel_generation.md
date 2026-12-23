---
title: >-
  [论文解读] L2P: Unlocking Latent Potential for Pixel Generation
distinctions: [Spotlight]
description: >-
  [NeurIPS 2026][图像生成][像素扩散模型] L2P 提出了 Latent-to-Pixel 知识迁移范式，通过舍弃 VAE、采用大 Patch 图像分块与轻量级 Detailer Head 解码，并冻结预训练 LDM 核心 Transformer 骨干，仅需 8 张 GPU 和源模型自身合成的数据即可低成本构建高性能像素级扩散模型，原生解锁 4K 超高清生成。
tags:
  - "NeurIPS 2026"
  - "图像生成"
  - "像素扩散模型"
  - "潜在扩散模型"
  - "知识迁移"
  - "4K图像生成"
  - "零真实数据微调"
---

[![在线阅读](https://img.shields.io/badge/%E5%9C%A8%E7%BA%BF%E9%98%85%E8%AF%BB-papernotes.org-1f6feb?style=flat-square&logo=readthedocs&logoColor=white)](https://papernotes.org/NeurIPS2026/image_generation/l2p_unlocking_latent_potential_for_pixel_generation/)  
📖 在 [papernotes.org](https://papernotes.org/NeurIPS2026/image_generation/l2p_unlocking_latent_potential_for_pixel_generation/) 阅读本文：支持目录导航、公式/图表渲染与全站搜索。

# L2P: Unlocking Latent Potential for Pixel Generation

**会议**: NeurIPS 2026  
**arXiv**: [2605.12013](https://arxiv.org/abs/2605.12013)  
**OpenReview**: [https://openreview.net/forum?id=KJ3CT9VwVV](https://openreview.net/forum?id=KJ3CT9VwVV)  
**代码**: [https://nju-pcalab.github.io/projects/L2P/](https://nju-pcalab.github.io/projects/L2P/)  
**领域**: 图像生成  
**关键词**: 像素扩散模型, 潜在扩散模型, 知识迁移, 4K图像生成, 零真实数据微调  
**网页版**: [https://papernotes.org/NeurIPS2026/image_generation/l2p_unlocking_latent_potential_for_pixel_generation/](https://papernotes.org/NeurIPS2026/image_generation/l2p_unlocking_latent_potential_for_pixel_generation/)  

## 一句话总结
L2P 在 8 张 GPU 上用源模型合成的图像训练像素接口、保留扩散主干，在 1K 上取得 86.00 的 DPG-Bench 分数（源模型为 84.86），并用真实高分辨率数据训练原生 4K 版本。

## 研究背景与动机
潜在扩散模型（LDM）依靠变分自编码器（VAE）把图像压缩后再做去噪，降低了主干的计算开销。但有损压缩会丢掉部分细节，高分辨率下的 VAE 解码本身也会消耗大量显存。JiT、PixelGen、Deco 和 DiP 等方法绕过 VAE，直接在像素空间建模，但从头训练仍要重新学习成熟 LDM 已掌握的文本对齐与场景组合能力。

L2P 因此不要求主干从头学习如何生成图像，而是让它学会读写不同的表示。**核心 idea：用大图块和 Detailer Head 替换潜在空间的输入输出接口，冻结中间层，并在 1K 迁移阶段用源模型自己的图文对训练新接口。**

## 方法详解

### 整体框架
L2P 把去噪过程从潜在空间搬到 RGB 空间，但保留预训练扩散 Transformer（DiT）的内部结构。训练时，训练数据构造为 1K 提供源模型合成图文对；4K 改用真实图文数据，并通过 4K 分块与噪声偏移调整输入。每一步都由大图块与选择性微调适配输入、用文本条件建模全局结构，再由轻量 Detailer Head 融合 DiT 特征和带噪像素的局部特征，预测 RGB 速度场。采样从高斯噪声出发，用预测的速度逐步更新像素，不经过 VAE。

```mermaid
%%{init: {'flowchart': {'rankSpacing': 24, 'nodeSpacing': 28, 'padding': 6, 'wrappingWidth': 400}}}%%
flowchart TD
    T["训练数据构造<br/>1K 同源合成 / 4K 真实"] -.->|仅训练| X["加噪 RGB 与文本"]
    T -.->|仅 4K 训练| R["4K 分块与噪声偏移"]
    R -.->|训练噪声调度| X
    X --> B["大图块与选择性微调<br/>投影 → DiT → 特征"]
    N["采样：从高斯噪声开始<br/>每步输入当前 RGB 与文本"] --> B
    R -->|4K 图块尺寸| B
    B --> D["轻量 Detailer Head"]
    X -->|带噪 RGB| D
    N -->|当前 RGB| D
    D --> V["RGB 速度场"]
    V -.->|仅训练| L["流匹配损失"]
    V -->|仅采样| O["反复更新 RGB → 输出图像"]
```

### 关键设计
**1. 训练数据构造：1K 迁移先拟合源模型的输出分布**

1K 迁移不收集真实图像。作者从 4 个大类、17 个子类扩展出超过 1,000 个细类，用大语言模型生成结构化提示词，自动过滤不合格文本，再交给源模型 Z-Image 生成图像。提示词长度主要集中在 200–350 字符；实际训练用 10k 条提示词，变更随机种子生成 20k 张图。作者认为这比让少量可训练层直接适配自然图像分布更容易；图 9(a) 支持同源数据在所测配置下更易迁移，并未直接测量流形曲率。

**2. 4K 分块与噪声偏移：控制序列长度，避免靠局部信号重建**

4K 将图块边长从 16 增到 64，以压低送入自注意力的词元数，不改变 DiT 内部结构。像素密度升高后，相邻像素在加噪后仍可能保留足够信息，让模型只学会局部重建，因此训练时增大噪声偏移，让噪声调度更偏向高噪声区间。附录图 12 显示，在训练 100k 步后的对比中，偏移从 1 增到 4 时 FID 下降，增到 5 时略变差。由于源模型不能可靠地产生原生 4K 样本，该版本用 UltraHR-100K 训练，不属于 1K 的纯合成设定。

**3. 大图块与选择性微调：换输入接口，不重训中间层**

在 1K 上，$1024 \times 1024$ 的 RGB 输入按 $16 \times 16$ 分块，得到 $64 \times 64$ 的网格，即 4,096 个空间词元。这个数量与源模型压缩后的空间序列对齐，让原有主干不用承担逐像素注意力。训练只更新输入投影、30 个 DiT 块中前后各 $n$ 个块（默认 $n=5$）和新加的 Detailer Head；中间块仍参与前向计算，但不更新权重。相比全层微调，这把参数改动限制在最靠近像素输入和输出的部分。

**4. 轻量 Detailer Head：把全局语义映射为逐像素速度**

大图块给 DiT 留下紧凑的全局视野，但单靠每个词元的输出难以恢复块内局部结构。L2P 用受 DiP 启发的轻量 U-Net 替换最终投影：在 1K 配置中，局部带噪 RGB 图块从 $16 \times 16$ 下采样到 $1 \times 1$，通道从 3 增至 512；瓶颈拼接对应的 3,840 维 DiT 特征，再投影回 512 通道。解码端逐级上采样，利用多尺度跳跃连接补回局部信息，最终输出三通道速度，而不是用独立的 VAE 把潜变量解码成成品图像。

### 损失函数 / 训练策略
目标形式沿用源模型的流匹配（flow matching），但速度回归发生在像素空间。给干净 RGB 样本 $\mathbf{x}_0$ 加噪得到 $\mathbf{x}_t$，在文本条件下回归噪声 $\epsilon$ 与干净样本之差（式 5 中省略了文本条件）：

$$\mathcal{L}_{\mathrm{L2P}} = \mathbb{E}_{\mathbf{x}_{0}, \epsilon, t} \left[ \left\| (\epsilon - \mathbf{x}_{0}) - v_{\theta}(\mathbf{x}_{t}, t) \right\|^{2} \right]$$

附录表 3 报告 AdamW、学习率 $5 \times 10^{-5}$、权重衰减 0.01、批大小 8，梯度累积步数为 1。

## 实验关键数据

### 主实验
在 1024×1024 文本生成图像基准上，L2P 与主流潜在模型及先进纯像素扩散模型在 DPG-Bench 与 GenEval 上的对比如下：

| 模型分类 | 方法 | DPG 全局 | DPG 实体 | DPG 属性 | DPG 关系 | DPG 均分↑ | GenEval 总分↑ |
|:---|:---|:---:|:---:|:---:|:---:|:---:|:---:|
| 潜在模型 (LDM) | FLUX.1 [Dev] | 74.35 | 90.00 | 88.96 | 90.87 | 83.84 | 0.66 |
| 潜在模型 (LDM) | SD3 Medium | 87.90 | 91.01 | 88.83 | 80.70 | 84.08 | 0.62 |
| 潜在模型 (LDM) | Qwen-Image | 91.32 | 91.56 | 92.02 | 94.31 | 88.32 | 0.87 |
| 潜在模型 (LDM) | Z-Image-turbo (源模型) | 91.29 | 89.59 | 90.14 | 92.16 | 84.86 | 0.82 |
| 纯像素模型 | PixelFlow | - | - | - | - | 77.93 | 0.60 |
| 纯像素模型 | PixelGen | 85.61 | 86.84 | 89.35 | 85.69 | 80.01 | 0.79 |
| 纯像素模型 | Deco | 84.91 | 88.58 | 87.61 | 89.70 | 81.25 | **0.86** |
| 纯像素模型 | PixNerd | 87.16 | 89.53 | 88.94 | 89.26 | 82.65 | 0.73 |
| 纯像素模型 | PixelDiT | - | - | - | - | 83.50 | 0.74 |
| **纯像素模型** | **L2P (本文)** | **92.02** | **90.84** | **89.48** | **93.00** | **86.00** | 0.76 |

在原生 4K 超高清图像生成（UltraHR-eval4k 基准）上，L2P 与免训练及基于训练的代表性高分辨率方法对比如下：

| 方法类型 | 模型 | FID↓ | $\text{FID}_{\text{patch}}$↓ | IS↑ | Long-CLIP↑ | FG-CLIP↑ |
|:---|:---|:---:|:---:|:---:|:---:|:---:|
| 免训练方法 | I-Max | 37.12 | 34.42 | 11.78 | 31.53 | 27.90 |
| 免训练方法 | HiFlow | 38.54 | 22.74 | 10.62 | 31.49 | 27.84 |
| 基于训练方法 | PixArt-$\sigma$ | 35.60 | 23.63 | 12.23 | 31.76 | 28.74 |
| 基于训练方法 | SANA | 37.26 | 28.94 | 12.05 | 31.79 | **29.31** |
| 基于训练方法 | Diffusion4K | 41.69 | 39.67 | 12.06 | 31.44 | 27.03 |
| **纯像素迁移** | **L2P (本文)** | **33.46** | **21.77** | **12.28** | **31.88** | 28.22 |

### 消融实验
缓存中的图 9 文字说明给出趋势，未提供可核对的曲线数值。

| 消融维度 | 配置对比 | 原文报告的趋势 |
|:---|:---|:---|
| 训练数据源 | 同源合成 / UltraHR 随机 20k 真实图像 / GLM-Image 合成 | 同源数据收敛快、表现最好；跨模型数据居中；真实图像子集收敛较慢、表现较差 |
| 可微调深度 | $n=5$ / $n=10$ / 全层 | $n=5$ 稳步改善；全层微调出现停滞和质量退化 |
| 合成数据规模 | 10k / 20k / 100k | 从 10k 增到 20k 有明显收益，继续增到 100k 后趋于饱和 |

### 关键发现
- **对齐指标并非全面提升**：DPG-Bench 均分由源模型的 84.86 升至 86.00，但属性子项从 90.14 降至 89.48，GenEval 也由 0.82 降至 0.76。这是不同模型配置的整体对比，不能单独归因于去掉 VAE。
- **对齐分数不等于多样性**：Deco 和 PixelGen 的 GenEval 分数更高，但图 5 报告其同一提示词下不同随机种子的样本更相似，跨样本 LPIPS 更低。
- **4K 保真度与文本对齐要分开看**：在表 2 的对比中，L2P 的 FID 和分块 FID 最低，FG-CLIP 则低于 SANA 和 PixArt-$\sigma$。

## 亮点与洞察
- **训练分布可作为迁移接口**：用源模型产出的图文对做适配，不必让少量可训练层同时处理输入输出表示变化和训练分布变化。图 9(a) 支持这个经验判断，但不能排除数据多样性或筛选过程带来的影响。
- **4K 效率取决于比较口径**：相对源潜在模型，图 4 报告单步推理延迟下降 97.67%、峰值显存下降 38.81%；这不是端到端生成耗时的降幅，也未隔离各项改动的贡献。
- **少量数据迁移后仍可见未训练文字**：图 6 给出了用英文和中文合成样本迁移后渲染韩文的案例；这是保留部分源模型能力的定性证据，不是完整的多语言评估。

## 局限与展望
- **1K 迁移受源模型先验约束**：纯合成训练没有直接提供源模型未能生成的语义与组合样本，因此不能指望仅靠换像素接口就修正源模型的系统性缺陷。
- **4K 训练阶段对真实数据集的妥协**：由于常规 LDM 无法直接原生生成高质量 4K 合成图，在 4K 阶段论文不得不引入 UltraHR-100K 真实数据，打破了 1024 阶段纯合成数据的优雅闭环。
- **未充分挖掘直接像素空间专用损失**：目前仅采用了标准的 Flow Matching 目标，尚未探索像素空间特有的感知损失、频域小波约束或物理可微分正则化项。

## 相关工作与启发
- **vs PixelGen / Deco**: PixelGen 和 Deco 均尝试构建无 VAE 的像素扩散模型，但都强制从头在大规模自然数据集上进行代价高昂的预训练，且跨 Seed 多样性出现严重崩塌；L2P 采用轻量迁移路线，仅用 8 张 GPU 即可复现甚至超越前者的综合生成质量。
- **vs PixArt-$\sigma$ / SANA**: 后两者仍属于潜在扩散范式，在 4K 超高清时必须依赖深层压缩自编码器（如 DC-AE），在高倍压缩率下难以完全避免文字与边缘边缘模糊；L2P 在像素空间直接通过大 Patch 处理，解耦了解码显存制约。

## 评分
- 新颖性: ⭐⭐⭐⭐☆ 巧妙利用合成流形与浅层冻结微调打通 Latent 到 Pixel 的鸿沟，范式新颖实用。
- 实验充分度: ⭐⭐⭐⭐⭐ 涵盖 1K 与 4K 两个维度，消融细致，基准对比全面。
- 写作质量: ⭐⭐⭐⭐⭐ 逻辑严密，图文对照自洽，论证直击痛点。
- 价值: ⭐⭐⭐⭐⭐ 为算力受限的研究者探索像素空间生成与原生 4K 生成提供了极低成本的全新工程途径。

<!-- RELATED:START -->

<div class="related-papers" markdown="1">

## 相关论文

- [\[NeurIPS 2026\] PiD: Fast and High-Resolution Latent Decoding with Pixel Diffusion](pid_fast_and_high-resolution_latent_decoding_with_pixel_diffusion.md)
- [\[NeurIPS 2026\] PixelDense: Dense Prediction as Representation Alignment for Pixel Diffusion](https://papernotes.org/NeurIPS2026/image_generation/pixeldense_dense_prediction_as_representation_alignment_for_pixel_diffusion/)
- [\[ICCV 2025\] Unlocking the Potential of Diffusion Priors in Blind Face Restoration](../../ICCV2025/image_generation/unlocking_the_potential_of_diffusion_priors_in_blind_face_restoration.md)
- [\[NeurIPS 2026\] Parallel Rollout Approximation for Pixel-Space Autoregressive Image Generation](https://papernotes.org/NeurIPS2026/image_generation/parallel_rollout_approximation_for_pixel-space_autoregressive_image_generation/)
- [\[ECCV 2026\] Hi-DiT: Hybrid Latent-Pixel Diffusion Transformer for Image Generation](https://papernotes.org/ECCV2026/image_generation/hi-dit_hybrid_latent-pixel_diffusion_transformer_for_image_generation/)

</div>

<!-- RELATED:END -->
