---
title: >-
  [论文解读] Better Tokens for Better 3D: Advancing Vision-Language Modeling in 3D Medical Imaging
description: >-
  [NeurIPS 2025][多模态VLM][3D medical VLM] 提出 BTB3D，一种基于因果卷积编解码器 + 3D Haar 小波压缩 + 三阶段渐进训练的 3D CT tokenizer，在放射报告生成和文本条件 CT 合成两大下游任务上大幅刷新 SOTA，证明"更好的 token 比更大的语言模型更重要"。
tags:
  - "NeurIPS 2025"
  - "多模态VLM"
  - "3D medical VLM"
  - "CT tokenization"
  - "causal convolution"
  - "wavelet transform"
  - "report generation"
  - "text-to-CT synthesis"
---

[![在线阅读](https://img.shields.io/badge/%E5%9C%A8%E7%BA%BF%E9%98%85%E8%AF%BB-papernotes.org-1f6feb?style=flat-square&logo=readthedocs&logoColor=white)](https://papernotes.org/NeurIPS2025/multimodal_vlm/better_tokens_for_better_3d_advancing_vision-language_modeling_in_3d_medical_ima/)  
📖 在 [papernotes.org](https://papernotes.org/NeurIPS2025/multimodal_vlm/better_tokens_for_better_3d_advancing_vision-language_modeling_in_3d_medical_ima/) 阅读本文：支持目录导航、公式/图表渲染与全站搜索。

# Better Tokens for Better 3D: Advancing Vision-Language Modeling in 3D Medical Imaging

**会议**: NeurIPS 2025  
**arXiv**: [2510.20639](https://arxiv.org/abs/2510.20639)  
**代码**: [ibrahimethemhamamci/BTB3D](https://github.com/ibrahimethemhamamci/BTB3D)  
**领域**: 多模态VLM  
**关键词**: 3D medical VLM, CT tokenization, causal convolution, wavelet transform, report generation, text-to-CT synthesis  
**网页版**: [https://papernotes.org/NeurIPS2025/multimodal_vlm/better_tokens_for_better_3d_advancing_vision-language_modeling_in_3d_medical_ima/](https://papernotes.org/NeurIPS2025/multimodal_vlm/better_tokens_for_better_3d_advancing_vision-language_modeling_in_3d_medical_ima/)  

## 一句话总结

提出 BTB3D，一种基于因果卷积编解码器 + 3D Haar 小波压缩 + 三阶段渐进训练的 3D CT tokenizer，在放射报告生成和文本条件 CT 合成两大下游任务上大幅刷新 SOTA，证明"更好的 token 比更大的语言模型更重要"。

## 研究背景与动机

**3D 医学影像 VLM 的瓶颈不在 LLM、而在视觉编码器**：现有方法（CT-CHAT、Merlin）依赖 CLIP 风格对比预训练获得视觉表征，但 3D CT 体积巨大，受限于显存只能用小 batch、浅模型，编码质量差。

**对比学习的假设在放射科不成立**：对比学习假设非配对样本语义不相关，但不同放射科医生对同一病灶的描述风格差异很大，强制推开会损害语义理解。

**切片级 tokenization 丢失空间连续性**：现有方法按 2D 切片编码再拼接，导致细粒度解剖结构（小结节、纹理）丢失，跨层一致性差。

**2D ↔ 3D 表征不互通**：大量 2D 预训练模型无法直接处理体积数据，3D 标注数据又极度稀缺，迁移困难。

**文本条件 3D 生成的编解码瓶颈**：GenerateCT 用级联 2D 上采样，导致层间不连续；MedSyn 用轻量 3D 架构，保真度不足。

**核心洞察**：需要一个能 (a) 扩展到任意长序列、(b) 统一 2D/3D 训练、(c) 高保真解码的编解码 tokenizer，而非仅在 LLM 侧做文章。

## 方法详解

### 整体框架

BTB3D = **3D Haar 小波压缩** → **因果 3D 卷积编码器** → **Lookup-Free 量化 (LFQ)** → **因果解码器** → **逆小波重建**。训练采用三阶段渐进策略，从短片段到完整 CT 体积。

### 三大核心设计

#### 1. 3D Haar 小波压缩

- 对输入 $x \in \mathbb{R}^{D \times H \times W}$ 施加 3D Haar 小波变换，得到 $\mathbb{R}^{D/2 \times H/2 \times W/2 \times 8}$（1 低频 + 7 高频子带）
- 在每个轴上降 2× 分辨率，同时保留频率信息，体积缩小 8 倍，大幅降低后续计算开销
- 对 2D 切片（D=1）同样适用，z 轴高频接近零，保持架构一致性

#### 2. 因果卷积编解码器

- 空间卷积 $1 \times k \times k$（矢状-冠状面）+ 时间卷积 $k \times 1 \times 1$（轴方向），因果 padding 仅在过去方向补零
- 第 $t$ 个 token 仅依赖 $\leq t$ 的切片，无未来泄漏，天然支持自回归生成
- **8×8×8 变体**：2 次 stride-2 空间 + 2 次 stride-2 时间下采样，结合小波的 2× 压缩，总计 8× 全方向压缩——适合精细生成任务
- **16×16×8 变体**：额外增加 1 次空间 stride-2，空间 16× 压缩——适合显存受限的语义任务（报告生成）

#### 3. Lookup-Free 量化 (LFQ)

- 对编码器输出按维度取 sign 得到二值向量 $b \in \{-1, 1\}^d$，码本大小 $K = 2^d$（$d=18$ 时 $K = 262144$）
- 无需显式码本查找，速度和显存效率极高
- 配合熵正则化 $\mathcal{L}_{\text{entropy}}$ 防止码本坍缩

### 三阶段训练策略

| 阶段 | 训练对象 | 输入长度 | 核心目的 |
|------|---------|---------|---------|
| Stage 1 | 编码器 + 解码器 + 量化器 | 单切片 / 9 层子体积 | 学习局部空间和短程时序特征 |
| Stage 2 | 编码器 + 解码器 | 201 层（重叠窗口 tiling） | 扩展到长序列，保持时间一致性 |
| Stage 3 | 仅解码器（冻结编码器 + 码本） | 241 层 | 增强长程解剖依赖建模 |

**重叠窗口 tiling 机制**：每个 9 层窗口编码产生 2 个 token，第一个窗口保留两个 token，后续窗口丢弃第 1 个 token（仅覆盖重叠切片），保留第 2 个 token（覆盖全部 9 层），最终拼成 $[z_1^1, z_2^1, z_2^2, \ldots, z_2^T]$。

### 损失函数

$$\mathcal{L} = \underbrace{\|x - \hat{x}\|_1}_{\text{重建 (L1)}} + \lambda_{\text{adv}} \underbrace{(-\log D(\hat{x}))}_{\text{对抗}} + \underbrace{\|sg[y] - e\|_2^2 + \beta\|y - sg[e]\|_2^2}_{\text{量化}}$$

- L1 重建损失（比 L2 更锐利）
- 3D 判别器在 CT 域而非小波域上施加对抗监督
- 不使用 VGG 感知损失（自然图像与灰度医学图像域差异大，实验证明会降低性能）

## 实验

### 重建质量：三阶段渐进提升

| 阶段 | 压缩率 | PSNR ↑ | SSIM ↑ | MSE ↓ |
|------|--------|--------|--------|-------|
| Stage 1 | 8³ | 9.35 | 0.206 | 0.117 |
| Stage 2 | 8³ | 23.98 | 0.697 | 0.005 |
| **Stage 3** | **8³** | **28.17** | **0.760** | **0.001** |
| Stage 1 | 16²×8 | 11.07 | 0.353 | 0.079 |
| Stage 2 | 16²×8 | 23.81 | 0.700 | 0.005 |
| **Stage 3** | **16²×8** | **26.75** | **0.749** | **0.002** |

**关键发现**：Stage 2 带来最大跃升（PSNR +14 dB，SSIM 翻 3 倍），Stage 3 精修层间细节。

### 放射报告生成（CT-RATE 数据集）

| 模型 | F1 ↑ | Precision ↑ | Recall ↑ | CRG ↑ | BLEU-1 ↑ | BLEU-mean ↑ | METEOR ↑ |
|------|------|------------|----------|-------|----------|-------------|----------|
| CT2Rep | 0.160 | 0.435 | 0.128 | 0.359 | 0.372 | 0.280 | 0.197 |
| Merlin | 0.160 | 0.295 | 0.112 | 0.352 | 0.231 | 0.154 | 0.148 |
| CT-CHAT | 0.184 | 0.450 | 0.158 | 0.368 | 0.373 | 0.272 | 0.215 |
| **BTB3D-16** | **0.258** | 0.260 | **0.260** | **0.370** | **0.439** | **0.305** | **0.223** |

- 临床 F1 相比 CT-CHAT **提升 40%**，BLEU-1 提升 18%
- 在 OOD 数据集 RadChestCT 上 F1 达 0.266，**相比最强基线提升 46%**
- Merlin 高精度低召回（漏报），CT2Rep/CT-CHAT 高召回低精度（幻觉），BTB3D 取得最佳平衡

### 文本条件 CT 合成

| 模型 | FID-mean ↓ | FVD (CT-Net) ↓ | FVD (I3D) ↓ | CLIP Text-Img ↑ |
|------|-----------|----------------|-------------|-----------------|
| GenerateCT | 9.51 | 7.66 | 1512.5 | 23.63 |
| MedSyn | 12.59 | 13.93 | 725.8 | 23.57 |
| **BTB3D-8** | **2.24** | **3.96** | **325.5** | **24.27** |

- FID 下降 **76.5%**（9.51 → 2.24），FVD 下降 **48.3%**
- 生成 512×512×241 全分辨率体积，解剖结构清晰、层间一致
- 8³ 变体在生成任务更优，16²×8 在报告任务更优，体现压缩率与任务的 trade-off

### 实验设置

- 数据集：CT-RATE（25,692 例胸部 CT，20,000 训练 / 1,304 测试）
- 训练资源：64×H100 GPU (Stage 1-3)，40×H100 (报告生成)，16×H100 (CT 合成)
- LLM：LLaMA 3.1-8B（LoRA 微调），与 CT-CHAT 使用相同配置以公平对比

## 亮点

1. **核心洞察深刻**："更好的 token，而非更大的 LLM"——通过高质量 3D tokenization 而非扩大语言骨干来提升 VLM，在两大任务上统一验证
2. **因果卷积设计精巧**：统一 2D/3D 训练推理，支持任意长度 CT 扫描，天然兼容自回归生成
3. **三阶段训练务实高效**：从 9 层短片段训练到 241 层全体积推理，解决"短训练→长推理"的泛化难题
4. **重叠窗口 tiling 方案简洁有效**：丢弃重叠 token、保留全覆盖 token，显存开销低且保持时间一致性
5. **实验全面且提升幅度大**：报告生成 F1 +40%、CT 合成 FID -76.5%，两个截然不同的下游任务均大幅超越

## 局限性

1. **仅在胸部 CT 上验证**：所有实验基于 CT-RATE（胸部 CT），未测试腹部、头颈等其他解剖区域的泛化能力
2. **计算资源门槛极高**：三阶段训练共需 64 块 H100，普通实验室难以复现
3. **未考虑分割等密集预测任务**：仅评估报告生成和图像合成，未验证 token 对分割、检测等像素级任务的效果
4. **LFQ 码本大小固定**：$d=18$ 对应 262K 码字，未探索不同码本规模的影响
5. **推理效率未充分讨论**：tiled inference 需多次窗口编码，对实时临床部署的延迟影响未分析

## 相关工作

| 方法 | 视觉编码方式 | 预训练策略 | 局限 |
|------|------------|-----------|------|
| CT2Rep | CT-ViT | 无预训练 | 无预训练模型，生成能力弱 |
| CT-CHAT | CLIP 对比预训练 | 对比学习 | 对比学习假设不适配放射科 |
| Merlin | I3D-ResNet | 掩码 + 对比 | 高精度低召回，原始权重不公开 |
| GenerateCT | 低分辨率 3D AE + 2D 扩散级联 | 自监督 | 层间不一致，级联引入伪影 |
| MedSyn | 轻量 3D Transformer | 自监督 | 保真度不足 |
| **BTB3D** | **因果 3D CNN + 小波 + LFQ** | **三阶段重建** | **统一编解码，直接端到端** |

## 评分

- 新颖性: ⭐⭐⭐⭐ — 因果卷积 + 小波 + 三阶段训练的组合在 3D 医学 VLM 中首创，设计动机清晰
- 实验充分度: ⭐⭐⭐⭐ — 两大下游任务 + 重建消融 + OOD 验证，基线对比充分，定量定性兼备
- 写作质量: ⭐⭐⭐⭐ — 结构清晰，图表丰富，动机→方法→实验逻辑链完整
- 价值: ⭐⭐⭐⭐ — 揭示 tokenization 质量对 3D 医学 VLM 的关键性，有望改变领域范式；代码开源进一步提升影响力

<!-- RELATED:START -->

<div class="related-papers" markdown="1">

## 相关论文

- [\[NeurIPS 2025\] Learning from Videos for 3D World: Enhancing MLLMs with 3D Vision Geometry Priors](learning_from_videos_for_3d_world_enhancing_mllms_with_3d_vision_geometry_priors.md)
- [\[NeurIPS 2025\] Are Vision Language Models Ready for Clinical Diagnosis? A 3D Medical Benchmark for Tumor-centric Visual Question Answering](are_vision_language_models_ready_for_clinical_diagnosis_a_3d_medical_benchmark_f.md)
- [\[CVPR 2026\] Grounded 3D-Aware Spatial Vision-Language Modeling](../../CVPR2026/multimodal_vlm/grounded_3d-aware_spatial_vision-language_modeling.md)
- [\[CVPR 2025\] VisionZip: Longer is Better but Not Necessary in Vision Language Models](../../CVPR2025/multimodal_vlm/visionzip_longer_is_better_but_not_necessary_in_vision_language_models.md)
- [\[NeurIPS 2025\] Text to Robotic Assembly of Multi Component Objects using 3D Generative AI and Vision Language Models](text_to_robotic_assembly_of_multi_component_objects_using_3d_generative_ai_and_v.md)

</div>

<!-- RELATED:END -->
