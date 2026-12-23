---
title: >-
  [论文解读] The Triangle of Similarity: A Multi-Faceted Framework for Comparing Neural Network Representations
description: >-
  [AAAI 2026][多模态VLM][神经网络表征比较] 本文提出"相似性三角"（Triangle of Similarity）框架，整合静态表征相似性（CKA/Procrustes）、功能相似性（线性模式连接/预测分布相似性）和稀疏性相似性（剪枝鲁棒性）三个互补视角来全面比较神经网络，发现架构家族是表征相似性的主要决定因素，且模型的表征结构比任务准确率在剪枝下更为鲁棒。
tags:
  - "AAAI 2026"
  - "多模态VLM"
  - "神经网络表征比较"
  - "CKA"
  - "线性模式连接"
  - "网络剪枝"
  - "模型相似性"
---

[![在线阅读](https://img.shields.io/badge/%E5%9C%A8%E7%BA%BF%E9%98%85%E8%AF%BB-papernotes.org-1f6feb?style=flat-square&logo=readthedocs&logoColor=white)](https://papernotes.org/AAAI2026/multimodal_vlm/the_triangle_of_similarity_a_multi-faceted_framework_for_comparing_neural_networ/)  
📖 在 [papernotes.org](https://papernotes.org/AAAI2026/multimodal_vlm/the_triangle_of_similarity_a_multi-faceted_framework_for_comparing_neural_networ/) 阅读本文：支持目录导航、公式/图表渲染与全站搜索。

# The Triangle of Similarity: A Multi-Faceted Framework for Comparing Neural Network Representations

**会议**: AAAI 2026  
**arXiv**: [2601.17093](https://arxiv.org/abs/2601.17093)  
**代码**: 无  
**领域**: 多模态VLM  
**关键词**: 神经网络表征比较, CKA, 线性模式连接, 网络剪枝, 模型相似性  
**网页版**: [https://papernotes.org/AAAI2026/multimodal_vlm/the_triangle_of_similarity_a_multi-faceted_framework_for_comparing_neural_networ/](https://papernotes.org/AAAI2026/multimodal_vlm/the_triangle_of_similarity_a_multi-faceted_framework_for_comparing_neural_networ/)  

## 一句话总结

本文提出"相似性三角"（Triangle of Similarity）框架，整合静态表征相似性（CKA/Procrustes）、功能相似性（线性模式连接/预测分布相似性）和稀疏性相似性（剪枝鲁棒性）三个互补视角来全面比较神经网络，发现架构家族是表征相似性的主要决定因素，且模型的表征结构比任务准确率在剪枝下更为鲁棒。

## 研究背景与动机

### 领域现状
随着深度学习在科学发现中的广泛应用（医学影像、粒子物理等），一个核心的可解释性问题日益重要：**不同模型是否学到了相似的底层概念？** 回答这个问题对理解模型本质、指导模型选择和迁移学习具有重要意义。

现有的模型比较方法各自关注不同侧面：
- **CKA（居中核对齐）**: 比较表征空间的几何结构——"表征长什么样"
- **线性模式连接（LMC）**: 探测两个模型是否处于损失景观的同一功能盆地——"模型在权重空间中是否等价"
- **网络剪枝**: 通过参数移除测试模型的鲁棒性——"相似性是否经得起压力测试"

### 现有痛点

**单一视角的局限**: 每种方法只提供有限的视角。CKA 衡量几何对齐但忽略功能等价性；LMC 探测权重空间但不直接揭示表征结构；剪枝实验通常只用于模型压缩而非比较分析

**指标间可能不一致**: 不同指标在同一模型对上可能给出矛盾的结论（如 CKA 高但 Procrustes 低），依赖单一指标存在得出错误结论的风险

**缺乏系统整合框架**: 尽管这些方法各自成熟，但缺少一个统一框架将它们整合，提供模型关系的"全息画像"

### 核心矛盾
现有每种比较方法都有盲区——**静态**方法忽略功能等价性，**功能**方法忽略表征几何，两者都将模型视为静态实体而忽略**在压力下的动态行为**。如何综合多个视角得到更可靠的结论？

### 本文核心 idea
类比三角测量——用三个互补的"观测站"（静态、功能、稀疏性）交叉验证模型相似性。特别创新性地将网络剪枝作为"压力测试工具"而非压缩工具，观察模型关系在参数移除下的动态变化。

## 方法详解

### 整体框架
对于任意模型对 $(M_A, M_B)$，构建三面板分析：
- **面板 1（静态表征视角）**: 提取逐层激活，用 CKA 和 Procrustes 计算完整相似性矩阵
- **面板 2（功能视角）**: 同架构用 LMC，异架构用预测分布相似性（JSD）
- **面板 3（稀疏性视角）**: 渐进剪枝，追踪准确率和跨模型相似性的变化

### 关键设计

1. **面板 1 — 静态表征视角**:

    - **CKA（居中核对齐）**: 衡量关系几何相似性，对正交变换不变。标准方法来自 Kornblith et al. 2019
    - **Procrustes 分析**: 衡量几何对齐，寻找最优正交变换使两组表征对齐。与 CKA 互补——CKA 关注关系模式，Procrustes 关注几何形状
    - **评估数据**: 使用 CIFAR-10 测试集 5000 张图像（上采样到模型分辨率），双重目的：测试架构聚类在分布外数据上的鲁棒性 + 快速原型验证
    - **设计动机**: 建立模型层次结构的基线相似性图谱

2. **面板 2 — 功能视角**:

    - **同架构（LMC）**: 计算线性插值路径 $\theta(\alpha) = (1-\alpha)\theta_A + \alpha\theta_B$ 上的准确率。低误差路径 = 功能等价解
    - **异架构（预测相似性）**: 计算两模型在测试集上 softmax 预测分布的 Jensen-Shannon 散度（JSD）。JSD ≈ 0 = 相似预测
    - **设计动机**: 表征几何相似不意味着功能等价——两个模型可能有相似的中间表征但输出截然不同

3. **面板 3 — 稀疏性视角（创新性最强）**:

    - **剪枝方法**: 全局幅度剪枝（Global Magnitude Pruning），在不同稀疏度水平 s 下渐进剪枝
    - **跟踪两个关键趋势**: (1) 各模型在不同稀疏度下的准确率 $\text{acc}(M_A^{(s)})$；(2) 跨模型相似性随稀疏度的变化 $\text{sim}(M_A^{(s)}, M_B^{(s)})$
    - **揭示的信息**: 如果模型共享一个鲁棒的稀疏计算核心，相似性在剪枝下应保持稳定；如果相似性只是过参数化的产物，则会在剪枝下快速崩塌
    - **设计动机**: 将剪枝从"压缩工具"重新定义为"比较分析工具"——通过观察模型在"压力"下的表现来推断其共享表征的本质

### 模型覆盖范围
- **CNN 家族**: ResNet18, ResNet50（含 ImageNet/CIFAR-10 训练版本和随机初始化版本）
- **ViT 家族**: ViT-Tiny-Patch16, DeiT-Tiny-Patch16
- **VLM 家族**: DINOv2-Base, CLIP-ViT-B/32, BLIP-ViT-B/16, LLaVA-1.5-7B（仅视觉塔）

## 实验关键数据

### 主实验（跨视角统计验证）

| 分析维度 | 指标/发现 | 数值 |
|---------|----------|------|
| 静态-稀疏性相关性 | Pearson 相关系数 | r = 0.882 (p < 0.0001) |
| 指标不一致率 | CKA 与 Procrustes 高分歧对 | 4/21 对 (19.0%) |
| 分歧阈值 | CKA-Procrustes 差异 > 0.15 | 定义为高分歧 |

### 消融实验（剪枝对准确率 vs 自相似性的影响）

| 模型 | 40%稀疏度下 CKA 自相似性 | 40%稀疏度下准确率下降 | 说明 |
|------|------------------------|--------------------|----- |
| ResNet18 | > 0.85 | 中等下降 | 表征鲁棒，准确率下降温和 |
| ResNet50 | > 0.85 | 中等下降 | CNN 整体表现类似 |
| DeiT-TP16 | > 0.80 | **急剧下降** | 准确率骤降但 CKA 保持高位 |
| ViT-TP16 | > 0.70 | **急剧下降** | Transformer 更脆弱 |
| LMC Barrier (ViT) | > 40% 准确率下降 | CKA > 0.7 | 功能等价性远比表征结构脆弱 |

### 关键发现

1. **架构家族主导表征相似性**: CKA 和 Procrustes 热图显示明确的块状结构——Transformer 系列（ViT、DeiT、DINO、CLIP、BLIP、LLaVA）形成高度一致的聚类，CNN 形成独立但松散的聚类，跨家族相似性始终低于家族内相似性
2. **OOD 数据下聚类仍然鲁棒**: 即使使用 CIFAR-10（分布外数据）评估，架构聚类模式依然稳定，说明这是架构的内在特性而非数据驱动
3. **准确率比表征结构更脆弱**: 在 40% 稀疏度下，CKA 自相似性通常保持 0.8 以上，但准确率（尤其是 ViT）可能骤降。这意味着许多权重对最终准确率至关重要，但模型的核心表征结构更分布式、更鲁棒
4. **功能等价性极度脆弱**: LMC Barrier 在远低于 CKA 下降的稀疏度水平就开始急剧上升——功能解（高性能的特定权重配置）被限制在极窄的盆地中，而表征结构是更鲁棒的分布式属性
5. **静态相似性与稀疏性鲁棒性强相关**: Pearson r = 0.882 表明初始表征更相似的模型对在剪枝压力下也更可能保持相似——暗示它们可能共享更深层的计算核心
6. **单一指标不可靠**: 19% 的模型对在 CKA 和 Procrustes 之间存在显著分歧（> 0.15），依赖单一指标可能导致错误结论

## 亮点与洞察

1. **框架思维而非方法创新**: 本文不提出新的相似性指标，而是创造性地整合三种已有方法形成互补的分析框架——"三角测量"类比精彩
2. **剪枝作为分析工具的新用法**: 将网络剪枝从传统的模型压缩领域"搬运"到模型比较领域，作为压力测试工具使用，视角新颖
3. **功能脆弱性 vs 表征鲁棒性的洞察深刻**: 揭示了一个重要发现——模型的"做什么"远比"内部表征长什么样"脆弱，这对理解神经网络的本质有启发
4. **实证发现的实用价值**: 高静态相似性但低稀疏性鲁棒性 = 模型可能不适合迁移，这对实际模型选择有指导意义
5. **广泛的模型覆盖**: 从 CNN 到 ViT 到 VLM，涵盖 8 种不同架构，提供了初始基线

## 局限与展望

1. **计算成本高**: CKA 对样本数呈 $O(N^2)$，LMC 需要沿高维路径多次评估，对大型基础模型不友好
2. **仅使用全局幅度剪枝**: 结构化剪枝、彩票假说的回退方法、学习型稀疏模式可能揭示不同的相似性动态
3. **缺乏对大型模型的验证**: 实验仅使用较小模型（最大为 LLaVA-1.5-7B 的视觉塔），未在 GPT/LLaMA 等大型 LLM 上验证
4. **异架构功能比较有限**: 异架构间只能用 JSD 做预测相似性比较，丢失了权重空间的信息
5. **因果关系不明**: 观察到的相关性（r=0.882）不一定代表因果关系，更深入的理论分析缺失
6. **静态评估数据选择**: 用 CIFAR-10 评估原本在 ImageNet 上训练的模型，虽然论文论证了这的合理性，但完全的分布内评估可能给出不同结果

## 相关工作与启发

- **CKA (Kornblith et al. 2019)**: 表征相似性分析的标准方法，对正交变换不变，是面板1的核心工具
- **线性模式连接 (Draxler et al. 2018)**: 发现同架构独立训练的网络通常可以通过高精度路径在权重空间连接
- **彩票假说 (Frankle & Carlin 2019)**: 揭示稠密网络中存在可训练的稀疏子网络，本文将此思路用于比较分析
- **柏拉图表征假说 (Huh et al. 2024)**: 提出不同模型可能收敛到共同的"柏拉图"表征，本文的稀疏性视角暗示剪枝可能揭示这种共享计算核心
- **启发**: (1) 综合多个互补视角比依赖单一指标更可靠，这一原则可推广到其他模型分析任务; (2) 将已有工具"跨界"使用（如剪枝→分析工具）是产生新洞察的有效途径; (3) 表征的鲁棒性可能是一个比准确率更根本的模型属性

## 评分
- 新颖性: ⭐⭐⭐⭐
- 实验充分度: ⭐⭐⭐⭐
- 写作质量: ⭐⭐⭐⭐⭐
- 价值: ⭐⭐⭐⭐

<!-- RELATED:START -->

<div class="related-papers" markdown="1">

## 相关论文

- [\[AAAI 2026\] Large Language Models Meet Extreme Multi-label Classification: Scaling and Multi-modal Framework](large_language_models_meet_extreme_multi-label_classification_scaling_and_multi-.md)
- [\[CVPR 2026\] Relational Visual Similarity](../../CVPR2026/multimodal_vlm/relational_visual_similarity.md)
- [\[CVPR 2026\] VideoFusion: A Spatio-Temporal Collaborative Network for Multi-modal Video Fusion](../../CVPR2026/multimodal_vlm/videofusion_a_spatio-temporal_collaborative_network_for_multi-modal_video_fusion.md)
- [\[CVPR 2026\] Beyond Global Similarity: Multi-Conditional Retrieval for Fine-Grained Cross-Modal Understanding](../../CVPR2026/multimodal_vlm/beyond_global_similarity_multi-conditional_retrieval_for_fine-grained_cross-moda.md)
- [\[AAAI 2026\] See, Symbolize, Act: Grounding VLMs with Spatial Representations for Better Gameplay](see_symbolize_act_grounding_vlms_with_spatial_representations_for_better_gamepla.md)

</div>

<!-- RELATED:END -->
