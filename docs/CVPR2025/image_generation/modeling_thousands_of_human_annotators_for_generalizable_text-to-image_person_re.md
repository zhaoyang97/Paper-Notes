---
title: >-
  [论文解读] Modeling Thousands of Human Annotators for Generalizable Text-to-Image Person Re-identification
description: >-
  [CVPR 2025][图像生成][文本到图像行人重识别] 提出 Human Annotator Modeling (HAM) 方法，通过对人类标注描述进行风格特征提取和聚类，用可学习提示让 MLLM 模拟数千种人类标注风格，再结合 Uniform Prototype Sampling (UPS) 进一步增加风格多样性，自动构建大规模高质量文本-图像行人 ReID 数据集，在多个基准上大幅提升了 ReID 模型的泛化能力。
tags:
  - "CVPR 2025"
  - "图像生成"
  - "文本到图像行人重识别"
  - "人类标注者建模"
  - "描述风格多样性"
  - "提示学习"
  - "大规模数据集构建"
---

[![在线阅读](https://img.shields.io/badge/%E5%9C%A8%E7%BA%BF%E9%98%85%E8%AF%BB-papernotes.org-1f6feb?style=flat-square&logo=readthedocs&logoColor=white)](https://papernotes.org/CVPR2025/image_generation/modeling_thousands_of_human_annotators_for_generalizable_text-to-image_person_re/)  
📖 在 [papernotes.org](https://papernotes.org/CVPR2025/image_generation/modeling_thousands_of_human_annotators_for_generalizable_text-to-image_person_re/) 阅读本文：支持目录导航、公式/图表渲染与全站搜索。

# Modeling Thousands of Human Annotators for Generalizable Text-to-Image Person Re-identification

**会议**: CVPR 2025  
**arXiv**: [2503.09962](https://arxiv.org/abs/2503.09962)  
**代码**: [https://github.com/sssaury/HAM](https://github.com/sssaury/HAM)  
**领域**: 自动驾驶 / 行人重识别  
**关键词**: 文本到图像行人重识别, 人类标注者建模, 描述风格多样性, 提示学习, 大规模数据集构建  
**网页版**: [https://papernotes.org/CVPR2025/image_generation/modeling_thousands_of_human_annotators_for_generalizable_text-to-image_person_re/](https://papernotes.org/CVPR2025/image_generation/modeling_thousands_of_human_annotators_for_generalizable_text-to-image_person_re/)  

## 一句话总结
提出 Human Annotator Modeling (HAM) 方法，通过对人类标注描述进行风格特征提取和聚类，用可学习提示让 MLLM 模拟数千种人类标注风格，再结合 Uniform Prototype Sampling (UPS) 进一步增加风格多样性，自动构建大规模高质量文本-图像行人 ReID 数据集，在多个基准上大幅提升了 ReID 模型的泛化能力。

## 研究背景与动机

**领域现状**：文本到图像行人重识别（Text-to-Image ReID）是通过文本描述从图像库中检索目标行人。该任务的核心瓶颈在于大规模数据集的标注成本极高，导致现有手工标注数据集规模有限，模型泛化能力不足。

**现有痛点**：为解决标注成本问题，近期工作利用 MLLM 自动生成行人描述。但 MLLM 生成的文本存在严重的风格同质化问题——句式和用词偏好趋同。现有的多样性增强方法依赖人工设计的描述模板（如 46 个或 456 个模板），但这些模板只覆盖有限的句式变化，且忽略了用词层面的风格差异（比如"齐肩黑发"和"黑色头发"表述上的风格差异）。

**核心矛盾**：人类标注者的描述风格天然多样（不同人对同一行人有不同描述偏好），而 MLLM 的输出单一。模板方法是启发式的、有限的、无法学习用词风格的，根本无法逼近人类标注的多样性。

**本文目标** 如何让 MLLM 学会并模拟数千种不同的人类描述风格，从而生成真正多样化的行人描述，用于构建高质量大规模 ReID 数据集。

**切入角度**：作者观察到，虽然不知道每条描述的具体标注者是谁，但可以从描述文本中提取"风格特征"，然后通过聚类找到风格相似的描述群组，每个群组代表一种标注偏好。再用提示学习让 MLLM 学会各群组的风格。

**核心 idea**：通过风格特征聚类 + 可学习提示实现 MLLM 对人类标注风格的大规模建模，替代启发式模板方法。

## 方法详解

### 整体框架
整个方法分三个阶段：(1) 从已有人类标注数据中提取风格特征，用聚类将相似风格的描述分组；(2) 为每组训练一个可学习的风格提示，使 MLLM 能按不同风格生成描述；(3) 用训练好的 MLLM 为大规模行人图像数据库自动生成多样化描述，构建 HAM-PEDES 数据集，用于训练泛化能力更强的 ReID 模型。

### 关键设计

1. **风格特征提取与聚类**:

    - 功能：从人类标注文本中提取与具体行人身份无关的"风格"表示
    - 核心思路：先用 LLM（Qwen2.5-7B）将描述中的行人属性词（衣服颜色、发型等）替换为模糊的通用词，消除身份信息，只保留描述风格。然后将处理后的文本送入 CLIP 文本编码器，输出作为风格特征。最后对所有风格特征进行 KMeans 聚类得到 $K_1$ 个簇，每个簇代表一种描述偏好。
    - 设计动机：直接对原始描述聚类会受行人外观内容影响，替换属性词后聚类才能真正捕捉"怎么说"而非"说什么"。这种解耦方式比手工模板能捕获更完整的风格信息（包括句式和用词）。

2. **基于提示学习的标注者建模 (HAM)**:

    - 功能：让 MLLM 学会模拟不同聚类对应的描述风格
    - 核心思路：为每个风格簇分配一个可学习的提示向量 $\mathbf{P}_i \in \mathbb{R}^{M \times D}$（$M=10$ 个 token），将其与图像 token 和文本指令 token 拼接后输入 MLLM 的 LLM 部分。训练时冻结 LLM 和视觉编码器，只优化 $K_1$ 个提示向量和视觉-语言适配器，使用标准自回归损失。每条训练样本只更新其所属簇的提示。推理时随机选择一个风格提示即可生成该风格的描述。
    - 设计动机：提示学习的参数量极小，既能保留 MLLM 原有能力，又能以低成本学习大量风格。冻结主体参数避免了过拟合，同时微调适配器有助于更好地整合风格提示。

3. **均匀原型采样 (UPS)**:

    - 功能：弥补 KMeans 聚类中心分布不均匀的问题，捕获更广泛的风格
    - 核心思路：定义一个风格特征空间，范围为 $[\boldsymbol{\mu}_s - \beta \boldsymbol{\sigma}_s, \boldsymbol{\mu}_s + \beta \boldsymbol{\sigma}_s]$（$\beta=7$），在该空间中均匀随机采样 $K_2$ 个向量作为新的聚类中心，然后为每个中心分配最近的 $Q=200$ 个样本。一个样本可以属于多个簇，也可能不属于任何簇。最终将 KMeans 的 $K_1$ 个簇和 UPS 的 $K_2$ 个簇合并，共 $K_1 + K_2$ 个风格提示。
    - 设计动机：KMeans 和 DBSCAN 等传统聚类方法的中心会集中在样本密集区域，而 UPS 与样本密度无关，能覆盖到稀疏区域的风格特征，与 KMeans 互补。

### 损失函数 / 训练策略
使用标准自回归交叉熵损失训练风格提示：$\mathcal{L}_{\text{HAM}} = -\mathbb{E}[\sum_m \log p(\mathbf{y}_{i,m} | \mathbf{x}_i, \mathbf{P}_{s_i}, \mathbf{y}_{i,<m})]$。ReID 模型采用 SDM (Similarity Distribution Matching) 损失训练。

## 实验关键数据

### 主实验

| 预训练数据集 | 数据量 | CUHK-PEDES R1 | ICFG-PEDES R1 | RSTPReid R1 |
|---|---|---|---|---|
| None | - | 12.65 | 6.67 | 13.45 |
| SYNTH-PEDES | 1.0M | 57.58 | 57.08 | 42.69 |
| LuPerson-MLLM | 1.0M | 57.61 | 38.36 | 51.50 |
| **HAM-PEDES (Ours)** | **0.1M** | **60.74** | **50.96** | **49.80** |
| **HAM-PEDES (Ours)** | **1.0M** | **70.15** | **59.63** | **58.85** |

在直接迁移设置下，仅用 0.1M 数据即超越 1.0M 规模的竞品数据集；1.0M 规模时 CUHK-PEDES R1 达到 70.15%，比 LuPerson-MLLM 高 12.54%。

### 消融实验

| 配置 | CUHK-PEDES R1 | ICFG-PEDES R1 | RSTPReid R1 |
|---|---|---|---|
| 静态描述（无模板） | 36.60 | 21.38 | 39.75 |
| 动态描述（46模板） | 39.73 | 23.51 | 39.95 |
| 微调适配器+6.8K模板 | 42.99 | 24.59 | 38.55 |
| HAM+KMeans (K₁=1000) | 52.19 | 28.26 | 44.65 |
| HAM+UPS (K₂=1000) | 54.53 | 30.57 | 45.40 |
| HAM+KMeans+UPS (各1000) | **55.34** | **31.89** | **46.05** |

### 关键发现
- HAM+KMeans 相比纯模板方法（微调适配器+6.8K模板）在 CUHK-PEDES R1 上提升 9.2%，说明学习风格远优于手工模板
- UPS 单独使用比 KMeans 效果更好（+2.34% on CUHK-PEDES），因其覆盖了稀疏区域的风格
- KMeans 和 UPS 结合效果最佳，证实二者互补；DBSCAN 因密度敏感对稀疏风格特征不友好，效果最差
- 仅在 CUHK-PEDES 上学习风格，生成的多样化描述可以泛化到 ICFG-PEDES 和 RSTPReid

## 亮点与洞察
- **从"模板到学习"的范式转变**：以往通过设计更多模板来增加多样性，本文用提示学习直接从数据中学习风格，彻底突破了模板数量的瓶颈。这个"数据驱动替代启发式"的思路可迁移到其他需要多样化生成的场景。
- **风格解耦的巧妙设计**：用 LLM 替换属性词来分离身份信息和风格信息，简单但非常有效。这个解耦思路可以用于任何需要从标注文本中提取非内容特征的场景。
- **UPS 对聚类方法的改进**：定义特征空间后均匀采样原型的想法简洁优雅，解决了传统聚类中心分布偏移的通病，可推广到其他需要均匀覆盖特征空间的任务。

## 局限与展望
- 风格学习依赖于已有的人类标注数据集（CUHK-PEDES），如果初始数据集的标注者不够多样，学到的风格范围也可能受限
- 仅在行人 ReID 场景验证，是否能推广到其他图像描述任务（如一般 image captioning）未做验证
- 未探讨不同 MLLM 之间学到的风格是否可以互相迁移
- 推理时随机选择风格提示，没有根据输入图像自适应选择最合适的风格

## 相关工作与启发
- **vs LuPerson-MLLM**: 用 46 个人工模板增强多样性，本文用数千个学习到的风格提示替代，多样性和质量均大幅提升
- **vs SYNTH-PEDES**: 用属性识别+模板填充生成描述，受限于模板的句式，无法学习用词风格
- **vs 一般 MLLM 多样性增强方法**: 现有方法（如 character-driven、retrieval augmentation）关注内容多样性，而本文关注的是同一语义内容的风格多样性，视角新颖

## 评分
- 新颖性: ⭐⭐⭐⭐ 从风格建模角度解决描述多样性问题，提示学习+UPS 组合新颖
- 实验充分度: ⭐⭐⭐⭐⭐ 消融实验非常完整，覆盖两种 MLLM、多种聚类方法、不同数据规模
- 写作质量: ⭐⭐⭐⭐ 动机清晰，方法描述完整，图示直观
- 价值: ⭐⭐⭐⭐ 对行人 ReID 领域的数据构建有重要参考价值，思路可迁移

<!-- RELATED:START -->

<div class="related-papers" markdown="1">

## 相关论文

- [\[CVPR 2025\] Comprehensive Relighting: Generalizable and Consistent Monocular Human Relighting and Harmonization](comprehensive_relighting_generalizable_and_consistent_monocular_human_relighting.md)
- [\[CVPR 2025\] Community Forensics: Using Thousands of Generators to Train Fake Image Detectors](community_forensics_using_thousands_of_generators_to_train_fake_image_detectors.md)
- [\[CVPR 2025\] Learning Flow Fields in Attention for Controllable Person Image Generation](learning_flow_fields_in_attention_for_controllable_person_image_generation.md)
- [\[CVPR 2025\] Multi-focal Conditioned Latent Diffusion for Person Image Synthesis](multi-focal_conditioned_latent_diffusion_for_person_image_synthesis.md)
- [\[NeurIPS 2025\] GeneMAN: Generalizable Single-Image 3D Human Reconstruction from Multi-Source Human Data](../../NeurIPS2025/image_generation/geneman_generalizable_single-image_3d_human_reconstruction_from_multi-source_hum.md)

</div>

<!-- RELATED:END -->
