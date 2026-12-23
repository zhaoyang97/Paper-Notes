---
title: >-
  [论文解读] ABC Easy as 123: A Blind Counter for Exemplar-Free Multi-Class Class-Agnostic Counting
description: >-
  [ECCV 2024][class-agnostic counting] 提出首个无需样例图像即可同时计数图像中多类未知物体的方法ABC123，通过ViT回归多通道密度图+匈牙利匹配训练+SAM示例发现机制，在自建合成数据集MCAC上大幅超越需要样例的方法，且能泛化到FSC-147真实数据集。 类别无关计数（class-ag…
tags:
  - "ECCV 2024"
  - "class-agnostic counting"
  - "exemplar-free"
  - "multi-class"
  - "density map regression"
  - "Hungarian matching"
---

[![在线阅读](https://img.shields.io/badge/%E5%9C%A8%E7%BA%BF%E9%98%85%E8%AF%BB-papernotes.org-1f6feb?style=flat-square&logo=readthedocs&logoColor=white)](https://papernotes.org/ECCV2024/others/abc_easy_as_123_a_blind_counter_for_exemplar-free_multi-class_class-agnostic_cou/)  
📖 在 [papernotes.org](https://papernotes.org/ECCV2024/others/abc_easy_as_123_a_blind_counter_for_exemplar-free_multi-class_class-agnostic_cou/) 阅读本文：支持目录导航、公式/图表渲染与全站搜索。

# ABC Easy as 123: A Blind Counter for Exemplar-Free Multi-Class Class-Agnostic Counting

**会议**: ECCV 2024  
**arXiv**: [2309.04820](https://arxiv.org/abs/2309.04820)  
**代码**: [https://ABC123.active.vision](https://ABC123.active.vision)  
**领域**: 目标计数 / 类别无关计数  
**关键词**: class-agnostic counting, exemplar-free, multi-class, density map regression, Hungarian matching  
**网页版**: [https://papernotes.org/ECCV2024/others/abc_easy_as_123_a_blind_counter_for_exemplar-free_multi-class_class-agnostic_cou/](https://papernotes.org/ECCV2024/others/abc_easy_as_123_a_blind_counter_for_exemplar-free_multi-class_class-agnostic_cou/)  

## 一句话总结
提出首个无需样例图像即可同时计数图像中多类未知物体的方法ABC123，通过ViT回归多通道密度图+匈牙利匹配训练+SAM示例发现机制，在自建合成数据集MCAC上大幅超越需要样例的方法，且能泛化到FSC-147真实数据集。

## 背景与动机
类别无关计数（class-agnostic counting）旨在计数任意类别的物体，不需要针对特定类别重新训练。现有方法有两大痛点：（1）大多数方法需要用户提供待计数类别的样例图像（exemplar）来定义"数什么"，增加人工干预；（2）即使近期出现的零样本方法（如RCC、CounTR零样本模式），也只能处理图像中仅含单一类别的情况。当图像中存在多类物体时，这些方法要么性能急剧下降，要么无法工作。根本原因在于缺乏一个包含多类物体的计数数据集来训练和评估多类场景。

## 核心问题
如何在完全不使用样例图像的情况下，自动识别并分别计数图像中同时存在的多种未知类别的物体？这个问题的难点在于：（1）"数什么"完全没有外部指引，模型需自主决定如何分组；（2）预测的多个计数与GT标注之间没有预定义的对应关系，需要某种匹配机制；（3）物体类别在训练和测试间不重叠，要求泛化能力。

## 方法详解
ABC123的核心思路是"先盲数，再解释"——先不依赖任何样例，通过网络直接回归出每种物体类别对应的密度图和计数值，然后再通过示例发现找到每个计数对应的是什么物体，帮助用户理解结果。

### 整体框架
输入一张图像，经过ViT-Small骨干网络提取全局特征（patch-wise），然后通过$\hat{m}$个并行的卷积上采样头（每个头3层Conv-ReLU-Upsample），将低分辨率特征上采样为$\hat{m}$张像素级密度图（224×224），每张密度图对积分得到一个计数值。训练时用匈牙利匹配将预测与GT配对计算损失；推理时合并相似预测、去除零计数即可输出。可选的示例发现阶段用SAM定位并裁剪出被计数物体的示例图，帮助用户理解"数的是什么"。

### 关键设计
1. **多头密度图回归**: 设置$\hat{m}=5$个并行输出头（多于MCAC中最大4类），每个头独立回归一张密度图。多余的头允许网络发现"合理但未标注"的计数（valid-but-unknown counts），如把同一语义类别细分为子类。不对未匹配的头施加损失，让网络可以自由探索多粒度的分组方式。

2. **匈牙利匹配训练策略**: 由于多类无样例设置下预测与GT没有预定义配对关系，作者将其建模为二分匹配问题。代价矩阵定义为归一化密度图之间的L2距离（归一化消除计数量级影响，使匹配基于空间分布而非计数大小），用Jonker-Volgenant算法求解最优匹配。这借鉴了新类发现（Novel Class Discovery）和DETR的匹配思想。

3. **示例发现（Example Discovery）**: 翻转了传统"用样例指导计数"的范式——改为"先盲数，再找样例"。具体做法：在每个密度图中找高响应且在其他密度图中低响应的点，选取特征空间距离最大的多个点以增加多样性，将这些点作为prompt输入预训练的SAM进行分割，最后将分割区域裁剪展示给用户。

4. **MCAC合成数据集**: 首个多类类别无关计数数据集，用Blender基于ShapeNetSem渲染，1-4类/图、1-300实例/类，训练287类、验证37类、测试19类（类别互斥）。提供实例标签、类别标签、bounding box、中心点和遮挡百分比。合成数据避免了自然图像难以满足的类别互斥约束。

### 损失函数 / 训练策略
- **损失函数**: 匹配后的所有配对密度图L1损失之和：$\mathcal{L} = \sum_{i,j} \|d_i - \hat{d}_j\|_1 \cdot \mathcal{X}_{i,j}$，未匹配的头不参与损失计算
- **骨干初始化**: DINO自监督预训练的ViT-Small（21M参数），减少在小数据集上过拟合风险
- **训练配置**: Adam优化器，batch-size=2，学习率$3 \times 10^{-5}$每35轮减半，共100轮；两块1080Ti训练不到8小时
- **输入分辨率**: 224×224（受ViT-S限制，低于对比方法的384+）
- **密度图生成**: 使用标准伪密度图（Object中心点处放置高斯核），与对比方法保持公平

## 实验关键数据

| 数据集 | 指标 | ABC123 | LOCA (3-shot) | CounTR (3-shot) | BMNet+ (3-shot) |
|--------|------|--------|---------------|-----------------|-----------------|
| MCAC Val | MAE | **8.96** | 10.45 | 15.07 | 15.83 |
| MCAC Val | RMSE | **15.93** | 20.81 | 26.26 | 27.07 |
| MCAC Test | MAE | **9.52** | 10.91 | 16.12 | 17.29 |
| MCAC Test | NAE | **0.28** | 0.37 | 0.67 | 0.75 |
| FSC-147 Val | MAE | **11.13** | 25.70 | 21.22 | 29.47 |
| FSC-147 Test | MAE | **11.75** | 29.93 | 21.09 | 30.74 |

注：FSC-147上ABC123使用sum方式合并子类密度图，排除>300计数的图像（Val 3%，Test 1.1%）。

### 消融实验要点
- **头数量的影响**: 从4头到100头，MAE持续下降（4头9.43→100头7.11），但头利用率从100%降至39%——多余的头在训练中很少被匹配到。作者选择$\hat{m}=5$作为平衡点，避免匹配阶段带来的"不公平"量化优势。
- **冻结骨干 vs 全微调**: ABC123❄（冻结骨干）MAE=14.64 vs 全微调ABC123 MAE=8.96，说明端到端微调ViT骨干显著提升性能。
- **单头 vs 多头**: 单头（$\hat{m}=1$）在MCAC-M1上与5头性能相近，表明匹配机制本身未给方法带来不公平的量化优势。
- **MCAC vs MCAC-M1训练**: ABC123在两种训练集上性能差距很小，说明方法对类间/类内变化的鲁棒性强，不会错误合并不同类别。

## 亮点
- **范式翻转**: "先盲数再找例子"这一思路非常巧妙——将exemplar从输入端移到输出端，彻底消除了对人工样例的依赖，同时还保留了可解释性（展示数的是什么）
- **匹配训练策略**: 将多类无标注配对的计数问题优雅地转化为二分匹配，并允许valid-but-unknown counts，这种设计既实用又有理论支撑
- **合成→真实的泛化**: 在纯合成数据MCAC上训练，直接迁移到FSC-147上超越所有对比方法，说明合成数据在计数任务上的有效性
- **轻量高效**: ViT-Small 21M参数，两块1080Ti即可训练，推理同时生成所有类别的计数（而非逐类调用）

## 局限与展望
- **合成与真实的语义鸿沟**: MCAC按"相同mesh+texture"定义同类，但真实场景中人类按高级语义分组（如不同颜色的椅子仍算同类），导致在FSC-147上出现"过度细分"（把一类拆成多个子类），需要后处理合并
- **输入分辨率受限**: 224×224的输入分辨率在密集小物体、高计数场景下可能丢失细节，排除了>300计数的图像进行评估
- **最大类别数固定**: $\hat{m}$硬编码为5，无法适应更多类别共存的场景
- **依赖SAM的示例发现**: 示例发现阶段需要额外的SAM模型推理，计算开销增加
- **潜在方向**: (1) 用更大backbone或更高分辨率适应高密度场景；(2) 用自然语言引导替代纯盲计数以减少歧义；(3) 将matching思想扩展到open-world检测/分割

## 与相关工作的对比
- **vs RCC (CVPR 2023)**: 同为exemplar-free，但RCC只输出单个标量计数（仅适用于单类场景），无法处理多类。ABC123通过多头+匹配解决了这一根本限制。
- **vs CounTR**: CounTR主要是few-shot方法，零样本时性能下降；且每次只输出一个计数。ABC123在零样本下同时处理多类，且无需exemplar。
- **vs LOCA**: LOCA在3-shot MCAC上MAE=10.91，ABC123零样本就达到9.52。LOCA同样依赖exemplar定义类型，多类场景需多次独立调用，效率低。ABC123一次前向就生成所有类别计数。

## 启发与关联
- 匈牙利匹配训练策略与DETR中的做法异曲同工（将预测与GT的无序集合进行最优匹配），思路可迁移到需要处理"无序预测集"的其他任务
- "先预测、再用匹配对齐、不惩罚多余预测"的训练范式对open-world感知任务有启发价值
- 合成数据+类别互斥训练/测试的范式验证了在计数任务上的可行性，可能适用于其他低级视觉任务的数据构建

## 评分
- 新颖性: ⭐⭐⭐⭐ 首次提出多类无样例计数的完整方案，范式翻转有创意，但核心技术（ViT+密度图+匈牙利匹配）各自不新
- 实验充分度: ⭐⭐⭐⭐ MCAC和FSC-147双数据集验证，消融实验覆盖头数/骨干/训练集，但缺少真实多类场景的评估
- 写作质量: ⭐⭐⭐⭐ 问题动机清晰，方法描述流畅，图示丰富直观
- 价值: ⭐⭐⭐⭐ 开辟了多类无样例计数这一新赛道，MCAC数据集有持续影响力，但实际部署价值受限于合成-真实gap

<!-- RELATED:START -->

<div class="related-papers" markdown="1">

## 相关论文

- [\[ECCV 2024\] Rebalancing Using Estimated Class Distribution for Imbalanced Semi-Supervised Learning under Class Distribution Mismatch](rebalancing_using_estimated_class_distribution_for_imbalanced_semi-supervised_le.md)
- [\[ECCV 2024\] Rethinking Data Bias: Dataset Copyright Protection via Embedding Class-Wise Hidden Bias](rethinking_data_bias_dataset_copyright_protection_via_embedding_class-wise_hidde.md)
- [\[CVPR 2026\] Drainage: A Unifying Framework for Addressing Class Uncertainty](../../CVPR2026/others/drainage_a_unifying_framework_for_addressing_class_uncertainty.md)
- [\[ICCV 2025\] Intra-view and Inter-view Correlation Guided Multi-view Novel Class Discovery](../../ICCV2025/others/intra-view_and_inter-view_correlation_guided_multi-view_novel_class_discovery.md)
- [\[ECCV 2024\] Improving Point-based Crowd Counting and Localization Based on Auxiliary Point Guidance](improving_point-based_crowd_counting_and_localization_based_on_auxiliary_point_g.md)

</div>

<!-- RELATED:END -->
