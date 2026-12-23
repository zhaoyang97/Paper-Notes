---
title: >-
  [论文解读] BubbleFormer: Forecasting Boiling with Transformers
description: >-
  [NeurIPS 2025][时间序列][沸腾预测] 提出 BubbleFormer，基于分解时空轴注意力的 Transformer 架构用于预测沸腾动力学——包括难以预测的自主气泡成核事件，配合 BubbleML 2.0 数据集（160+ 高保真仿真），在多种流体、几何和壁面条件下实现准确的沸腾时空过程预测。
tags:
  - "NeurIPS 2025"
  - "时间序列"
  - "沸腾预测"
  - "Transformer"
  - "BubbleML"
  - "时空分解注意力"
  - "自主成核"
---

[![在线阅读](https://img.shields.io/badge/%E5%9C%A8%E7%BA%BF%E9%98%85%E8%AF%BB-papernotes.org-1f6feb?style=flat-square&logo=readthedocs&logoColor=white)](https://papernotes.org/NeurIPS2025/time_series/bubbleformer_forecasting_boiling_with_transformers/)  
📖 在 [papernotes.org](https://papernotes.org/NeurIPS2025/time_series/bubbleformer_forecasting_boiling_with_transformers/) 阅读本文：支持目录导航、公式/图表渲染与全站搜索。

# BubbleFormer: Forecasting Boiling with Transformers

**会议**: NeurIPS 2025  
**arXiv**: [2507.21244](https://arxiv.org/abs/2507.21244)  
**代码**: 有  
**领域**: 时间序列  
**关键词**: 沸腾预测, Transformer, BubbleML, 时空分解注意力, 自主成核  
**网页版**: [https://papernotes.org/NeurIPS2025/time_series/bubbleformer_forecasting_boiling_with_transformers/](https://papernotes.org/NeurIPS2025/time_series/bubbleformer_forecasting_boiling_with_transformers/)  

## 一句话总结
提出 BubbleFormer，基于分解时空轴注意力的 Transformer 架构用于预测沸腾动力学——包括难以预测的自主气泡成核事件，配合 BubbleML 2.0 数据集（160+ 高保真仿真），在多种流体、几何和壁面条件下实现准确的沸腾时空过程预测。

## 研究背景与动机

### 领域现状

**领域现状**：领域现状**：沸腾传热是工程中最复杂的多相流现象之一（核电冷却、电子散热、化工过程），传统数值仿真（如 VOF/Level-Set）计算成本极高（单次仿真需超级计算级资源），限制了设计空间探索。

**现有痛点**：

### 现有痛点

**现有痛点**：传统 CFD 仿真每次需数天到数周，无法实时或快速迭代

### 核心矛盾

**核心矛盾**：深度学习代理模型（FNO、U-Net等）在单相流/简单多相流上有效，但沸腾中的自主气泡成核（随机位置和时间出现新气泡）极难预测

### 解决思路

**解决思路**：现有代理模型多为短期外推，长期稳定性差

**核心矛盾**：沸腾既有连续的流场动力学（可用 PDE 学习），也有离散的随机事件（气泡诞生/合并/脱离），两者耦合使标准时空外推失效。

**本文目标** 设计能同时处理连续物理场和离散随机事件（自主成核）的时空预测模型。

**切入角度**：用 FiLM 条件化（Feature-wise Linear Modulation）注入物理参数，分解的时空注意力降低复杂度，频率感知缩放处理多尺度物理。

**核心 idea**：分解时空注意力 + FiLM 物理条件化 + BubbleML 2.0 高保真数据 = 包含自主成核的沸腾预测。

## 方法详解

### 整体框架
输入：历史 $T$ 个时间步的多场数据（温度场、相场、速度场）+ 物理参数（流体类型、壁面温度、接触角等）→ BubbleFormer → 未来 $K$ 步的预测场。自回归预测实现长期外推。

### 关键设计

1. **分解时空注意力**:

    - 功能：将全时空注意力分解为时间轴注意力和空间轴注意力的交替应用
    - 核心思路：空间上每个位置对其他空间位置做注意力（固定时间），时间上每个时刻对其他时刻做注意力（固定空间位置），交替堆叠
    - 设计动机：全时空注意力复杂度 $O((HWT)^2)$ 在高分辨率时不可行；分解为 $O((HW)^2 \cdot T + HW \cdot T^2)$

2. **FiLM 物理条件化**:

    - 功能：将物理参数（流体类型、壁温、接触角）注入网络
    - 核心思路：物理参数经 MLP 生成缩放因子 $\gamma$ 和偏移 $\beta$，对特征做仿射变换 $\gamma \cdot h + \beta$
    - 设计动机：不同物理条件下的沸腾行为差异巨大（水 vs 制冷剂，高热流 vs 低热流），条件化让单一模型适配多种工况

3. **频率感知缩放**:

    - 功能：处理沸腾中的多尺度物理（热边界层vs整体流动）
    - 核心思路：在 patch embedding 时使用多尺度分辨率，低频捕捉整体热分布，高频捕捉气泡界面和热毛细效应
    - 设计动机：沸腾过程中边界层厚度（~微米）和流域尺度（~毫米）相差数个量级

### 损失函数 / 训练策略
- MSE 损失 + 可选的物理约束（能量/质量守恒）
- 在 BubbleML 2.0 的 160+ 仿真上训练
- 多流体（水、FC-72、制冷剂）、多几何（平板、微通道、圆柱）

## 实验关键数据

### 主实验
在 BubbleML 2.0 各工况下的预测误差：

| 任务 | 方法 | 温度场 RMSE | 相场准确率 |
|------|------|------------|----------|
| 池沸腾预测 | U-Net | 基线 | 基线 |
| 池沸腾预测 | FNO | 中等 | 中等 |
| 池沸腾预测 | **BubbleFormer** | **最低** | **最高** |
| 自主成核预测 | U-Net | 较差 | 较差 |
| 自主成核预测 | **BubbleFormer** | **显著更优** | **可预测** |

### 消融实验

| 配置 | 温度场误差 | 说明 |
|------|----------|------|
| 完整模型 | 最低 | 分解注意力+FiLM+频率缩放 |
| w/o FiLM | 升高 | 无法适配不同物理条件 |
| w/o 频率缩放 | 升高 | 丢失多尺度信息 |
| 全时空注意力 | 相近但慢 | 精度类似但计算量大 |

### 关键发现
- **自主成核是关键区分点**：在连续流动预测上各模型差异不大，但在预测随机气泡成核事件上 BubbleFormer 显著优于 U-Net/FNO
- **FiLM 条件化使单模型适配多工况**：无需为每种流体/几何训练单独模型
- **长期外推稳定性**：自回归 100+ 步后误差增长相对可控

## 亮点与洞察
- **BubbleML 2.0 数据集本身就是重要贡献**：160+ 高保真仿真覆盖多流体多几何，为沸腾AI提供了标准化基准
- **处理"离散随机事件+连续物理"耦合**的框架思路可推广到其他多物理场问题（如冶金中的凝固成核、大气中的云形成）
- 分解注意力 + FiLM 的组合是科学计算 Transformer 的有效范式

## 局限与展望
- 仿真数据非真实实验数据，sim-to-real gap 存在
- 2D 仿真为主，3D 扩展的计算成本是挑战
- 自主成核的预测仍是概率性的，确定性预测不可能
- BubbleML 2.0 的仿真代码本身也有物理模型简化

## 相关工作与启发
- **vs FNO (Li et al.)**：FNO 在光滑 PDE 上表现好但无法处理相变不连续
- **vs DeepONet**：算子学习框架，理论通用但对沸腾的离散事件未做特殊处理
- **vs 传统 CFD**：BubbleFormer 在训练完成后推理速度快数千倍

## 评分
- 新颖性: ⭐⭐⭐⭐ 首次在沸腾预测中使用 Transformer + 自主成核预测
- 实验充分度: ⭐⭐⭐⭐ 160+ 仿真、多流体多几何、消融完整
- 写作质量: ⭐⭐⭐⭐ 物理动机清晰，方法描述规范
- 价值: ⭐⭐⭐⭐⭐ BubbleML 2.0 数据集 + BubbleFormer 对工程科学计算社区有重要贡献

<!-- RELATED:START -->

<div class="related-papers" markdown="1">

## 相关论文

- [\[NeurIPS 2025\] Diffusion Transformers as Open-World Spatiotemporal Foundation Models](diffusion_transformers_as_open-world_spatiotemporal_foundation_models.md)
- [\[CVPR 2026\] Probabilistic Precipitation Nowcasting with Rectified Flow Transformers](../../CVPR2026/time_series/probabilistic_precipitation_nowcasting_with_rectified_flow_transformers.md)
- [\[ICLR 2026\] Relational Feature Caching for Accelerating Diffusion Transformers](../../ICLR2026/time_series/relational_feature_caching_for_accelerating_diffusion_transformers.md)
- [\[ICLR 2026\] Decentralized Attention Fails Centralized Signals: Rethinking Transformers for Medical Time Series](../../ICLR2026/time_series/decentralized_attention_fails_centralized_signals_rethinking_transformers_for_me.md)
- [\[NeurIPS 2025\] Selective Learning for Deep Time Series Forecasting](selective_learning_for_deep_time_series_forecasting.md)

</div>

<!-- RELATED:END -->
