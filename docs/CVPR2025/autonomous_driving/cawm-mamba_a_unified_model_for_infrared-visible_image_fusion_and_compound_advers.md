---
title: >-
  [论文解读] CAWM-Mamba: A Unified Model for Infrared-Visible Image Fusion and Compound Adverse Weather Restoration
description: >-
  [CVPR 2025][自动驾驶][红外-可见光融合] CAWM-Mamba 首次提出端到端统一处理红外-可见光图像融合与复合恶劣天气（如雾+雨、雨+雪）场景的框架，通过天气感知预处理、跨模态特征交互和小波域频率-SSM 解耦多频退化，在 AWMM-100K 和标准融合数据集上全面超越 SOTA。 领域现状：红外-可见光图像…
tags:
  - "CVPR 2025"
  - "自动驾驶"
  - "红外-可见光融合"
  - "复合恶劣天气"
  - "小波域状态空间模型"
  - "跨模态交互"
  - "Mamba"
---

[![在线阅读](https://img.shields.io/badge/%E5%9C%A8%E7%BA%BF%E9%98%85%E8%AF%BB-papernotes.org-1f6feb?style=flat-square&logo=readthedocs&logoColor=white)](https://papernotes.org/CVPR2025/autonomous_driving/cawm-mamba_a_unified_model_for_infrared-visible_image_fusion_and_compound_advers/)  
📖 在 [papernotes.org](https://papernotes.org/CVPR2025/autonomous_driving/cawm-mamba_a_unified_model_for_infrared-visible_image_fusion_and_compound_advers/) 阅读本文：支持目录导航、公式/图表渲染与全站搜索。

# CAWM-Mamba: A Unified Model for Infrared-Visible Image Fusion and Compound Adverse Weather Restoration

**会议**: CVPR 2025  
**arXiv**: [2603.02560](https://arxiv.org/abs/2603.02560)  
**代码**: [GitHub](https://github.com/Feecuin/CAWM-Mamba)  
**领域**: 图像融合 / 恶劣天气恢复  
**关键词**: 红外-可见光融合, 复合恶劣天气, 小波域状态空间模型, 跨模态交互, Mamba  
**网页版**: [https://papernotes.org/CVPR2025/autonomous_driving/cawm-mamba_a_unified_model_for_infrared-visible_image_fusion_and_compound_advers/](https://papernotes.org/CVPR2025/autonomous_driving/cawm-mamba_a_unified_model_for_infrared-visible_image_fusion_and_compound_advers/)  

## 一句话总结
CAWM-Mamba 首次提出端到端统一处理红外-可见光图像融合与复合恶劣天气（如雾+雨、雨+雪）场景的框架，通过天气感知预处理、跨模态特征交互和小波域频率-SSM 解耦多频退化，在 AWMM-100K 和标准融合数据集上全面超越 SOTA。

## 研究背景与动机
**领域现状**：红外-可见光图像融合（IVIF）通过整合两种模态的互补信息（红外的热辐射 + 可见光的纹理细节）生成高信息密度的融合图像，广泛用于监控、自动驾驶等。

**现有痛点**：当前恶劣天气融合方法只能处理单一退化（仅雾、仅雨或仅雪），面对真实世界中常见的复合退化（如雾+雨、雨+雪）时失效。各退化机制相互叠加使模式更复杂。

**核心矛盾**：不同天气退化影响不同频段——雾主要影响低频（全局亮度/对比度下降）、雨/雪主要影响高频（局部纹理干扰），且高频退化具有方向性（雨是垂向、风中雪是斜向），需要空间-频率联合建模。

**本文目标** 如何用一个统一权重的端到端模型同时处理多种退化的融合与恢复？

**切入角度**：利用小波变换将特征解耦为低频（全局结构）和高频（方向性细节），分别用不同扫描策略的 SSM 处理；提取天气全局嵌入作为先验引导。

**核心 idea**：天气感知预处理 + 跨模态特征交互 + 小波域频率-SSM 解耦退化 + 统一退化表示。

## 方法详解

### 整体框架
三核心模块级联：(1) WAPM：增强退化可见光特征并提取天气嵌入；(2) CFIM：跨模态对齐和互补信息交换；(3) WSSB：小波域特征解耦，用 Freq-SSM 处理各向异性高频退化，CDSM 学习统一退化表示。

### 关键设计

1. **Weather-Aware Preprocess Module (WAPM)**

    - 功能：预处理退化可见光图像，提取天气全局嵌入 $F_\text{embedding} \in \mathbb{R}^{B \times 48}$
    - 核心思路：卷积提特征 → 通道注意力增强退化相关特征 → 自适应平均池化 + MLP 提取全局天气嵌入
    - 设计动机：天气嵌入为后续模块提供显式的退化类型先验，比让网络隐式学习更高效

2. **Cross-modal Feature Interaction Module (CFIM)**

    - 功能：融合红外和可见光的互补特征并实现跨模态对齐
    - 核心思路：特征通道等分两部分 → 红外用 MaxPooling（提取热目标显著特征）、可见光用 AvgPooling（保持纹理平滑度）→ 交叉施加注意力权重实现信息交换 → 全局池化 + 通道注意力辅助跨模态对齐
    - 设计动机：红外的热目标显著性增强可见光纹理响应，可见光的空间细节优化红外目标边界，互利互补

3. **Wavelet Space State Block (WSSB)**

    - 功能：小波域分解解耦多频退化，用方向对齐的 SSM 分别处理
    - 核心思路：Haar DWT 分解为 $\{I_{LL}, I_{LH}, I_{HL}, I_{HH}\}$ → 低频用常规 2D-SSM 处理（全局结构）→ 高频用 Freq-SSM 方向对齐扫描 + 通道注意力 → IDWT 重建
    - 设计动机：小波变换同时提供时-频定位（vs Fourier 缺乏空间定位）和方向分解（vs Laplacian 金字塔无方向性），天然适合各向异性天气退化

4. **Freq-SSM（频率选择性状态空间模型）**

    - 功能：沿高频子带的主方向进行双向扫描，精确捕捉方向性退化
    - 核心思路：LH 子带仅垂向扫描、HL 子带仅水平扫描、HH 子带对角扫描——消除正交方向的冗余计算
    - 设计动机：Standard 2D-SSM 对所有方向无差别扫描，对方向性天气退化（如竖向雨纹）产生冗余和特征损失

5. **Common Degradation Space Mechanism (CDSM)**

    - 功能：学习统一退化表示提升跨退化类型泛化
    - 核心思路：残差卷积块 + 通道注意力将退化特征映射到共享潜在空间
    - 设计动机：减少对特定退化类型的依赖，在复合场景中更鲁棒

### 损失函数 / 训练策略
融合损失 + 感知损失组合，端到端训练。具体损失函数未在摘要段详述。

## 实验关键数据

### 主实验（AWMM-100K, 复合天气）

| 场景 | CAWM-Mamba $Q_{MI}$ | 次优方法 | CAWM-Mamba SSIM | 次优SSIM |
|------|---------------------|---------|-----------------|---------|
| 雾+雨 | **0.3604** | AWFusion 0.2749 | **0.3805** | AWFusion 0.3371 |
| 雨+雪 | **最优** | — | **最优** | — |

CAWM-Mamba 在雾+雨场景的 10 个指标中 9 个排名第一，Avg.Rank=1.00（第二名 AWFusion 为 3.00）

### 消融实验

| 配置 | 关键指标 | 说明 |
|------|---------|------|
| Full CAWM-Mamba | 最优 | 完整模型 |
| w/o WAPM | — | 缺少天气先验导致退化感知能力下降 |
| w/o CFIM | — | 跨模态信息交换不充分 |
| w/o WSSB | — | 丧失频率域退化解耦能力 |
| Regular SSM 替代 Freq-SSM | — | 方向对齐优势消失 |

### 关键发现
- 复合退化场景优势显著：$Q_{CV}$ 指标上从次优方法的 1200+ 降到 194.34（差异巨大），说明小波域解耦有效抑制了复合退化的交叉干扰
- 单一退化场景同样 SOTA，证明模型不是针对复合退化过拟合
- 下游任务（语义分割、目标检测）上融合结果也表现最优，确认实际应用价值

## 亮点与洞察
- **首个复合恶劣天气融合框架**：统一权重处理雾+雨、雨+雪等复合退化，填补了领域空白
- **Freq-SSM 的方向对齐设计**：将 SSM 扫描方向与小波子带的固有方向嵌套匹配，消除冗余并提升方向性退化建模——这个设计思路可迁移到其他需要方向感知的低级视觉任务
- **天气嵌入作为显式先验**：全局天气嵌入为后续模块提供退化类型信息，比让网络自行判断退化类型更高效
- **小波 vs Fourier vs Laplacian 的选择**：论文清晰论证了小波在同时时-频定位和方向分解上的优势

## 局限与展望
- 仅使用 Haar 小波（最简单的小波基），更复杂的小波可能带来更好的频率分辨率
- 对极端复合退化（如雾+雨+雪三重叠加）的表现未测试
- 天气嵌入为固定 48 维向量，对更复杂的退化组合可能表达力不足
- 实时性分析缺失——SSM + 小波变换的推理速度对自动驾驶部署至关重要

## 相关工作与启发
- **vs AWFusion**：AWFusion 用大气散射模型建模退化过程但仅处理单一退化；CAWM-Mamba 不依赖物理退化模型，通用性更强
- **vs Text-IF**：Text-IF 用语义文本引导退化感知融合，但也限于单一退化
- **vs CDDFuse**：CDDFuse 在干净条件下做跨模态分解融合，未考虑天气退化

## 评分
- 新颖性: ⭐⭐⭐⭐⭐ 首个复合恶劣天气融合框架 + Freq-SSM 方向对齐的小波-SSM 耦合设计
- 实验充分度: ⭐⭐⭐⭐ 在复合+单一天气+下游任务上全面验证
- 写作质量: ⭐⭐⭐⭐ 技术细节完整，但贡献列表重复编号为"1."
- 价值: ⭐⭐⭐⭐⭐ 解决了实际自动驾驶/监控中急需的复合天气场景多模态融合问题

<!-- RELATED:START -->

<div class="related-papers" markdown="1">

## 相关论文

- [\[CVPR 2025\] WeatherGen: A Unified Diverse Weather Generator for LiDAR Point Clouds via Spider Mamba Diffusion](weathergen_a_unified_diverse_weather_generator_for_lidar_point_clouds_via_spider.md)
- [\[CVPR 2025\] Trajectory Mamba: Efficient Attention-Mamba Forecasting Model Based on Selective SSM](trajectory_mamba_efficient_attention-mamba_forecasting_model_based_on_selective_.md)
- [\[CVPR 2025\] GDFusion: Rethinking Temporal Fusion with a Unified Gradient Descent View for 3D Semantic Occupancy Prediction](rethinking_temporal_fusion_with_a_unified_gradient_descent_view_for_3d_semantic_.md)
- [\[CVPR 2026\] Hybrid Robust Collaborative Perception with LiDAR-4D Radar Fusion under Adverse Weather Conditions](../../CVPR2026/autonomous_driving/hybrid_robust_collaborative_perception_with_lidar-4d_radar_fusion_under_adverse_.md)
- [\[CVPR 2025\] ReconDreamer: Crafting World Models for Driving Scene Reconstruction via Online Restoration](recondreamer_crafting_world_models_for_driving_scene_reconstruction_via_online_r.md)

</div>

<!-- RELATED:END -->
