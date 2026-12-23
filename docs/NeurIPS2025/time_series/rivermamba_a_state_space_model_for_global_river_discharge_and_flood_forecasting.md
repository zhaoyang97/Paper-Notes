---
title: >-
  [论文解读] RiverMamba: A State Space Model for Global River Discharge and Flood Forecasting
description: >-
  [NeurIPS 2025][时间序列][河流流量预测] 首个能在 0.05°（~5.5km）全球网格上做 7 天河流流量预报的深度学习模型——用空间填充曲线将 3D 时空点序列化后输入双向 Mamba block，结合 ECMWF HRES 气象预报，在 1.5-500 年重现期洪水检测上 F1 =0.459 超越 LSTM（0.358）和物理模型 GloFAS。
tags:
  - "NeurIPS 2025"
  - "时间序列"
  - "河流流量预测"
  - "洪水预报"
  - "Mamba"
  - "时空建模"
  - "全球尺度"
  - "GloFAS"
---

[![在线阅读](https://img.shields.io/badge/%E5%9C%A8%E7%BA%BF%E9%98%85%E8%AF%BB-papernotes.org-1f6feb?style=flat-square&logo=readthedocs&logoColor=white)](https://papernotes.org/NeurIPS2025/time_series/rivermamba_a_state_space_model_for_global_river_discharge_and_flood_forecasting/)  
📖 在 [papernotes.org](https://papernotes.org/NeurIPS2025/time_series/rivermamba_a_state_space_model_for_global_river_discharge_and_flood_forecasting/) 阅读本文：支持目录导航、公式/图表渲染与全站搜索。

# RiverMamba: A State Space Model for Global River Discharge and Flood Forecasting

**会议**: NeurIPS 2025  
**arXiv**: [2505.22535](https://arxiv.org/abs/2505.22535)  
**代码**: [Project](https://hakamshams.github.io/RiverMamba)  
**领域**: 时间序列  
**关键词**: 河流流量预测, 洪水预报, Mamba, 时空建模, 全球尺度, GloFAS  
**网页版**: [https://papernotes.org/NeurIPS2025/time_series/rivermamba_a_state_space_model_for_global_river_discharge_and_flood_forecasting/](https://papernotes.org/NeurIPS2025/time_series/rivermamba_a_state_space_model_for_global_river_discharge_and_flood_forecasting/)  

## 一句话总结
首个能在 0.05°（~5.5km）全球网格上做 7 天河流流量预报的深度学习模型——用空间填充曲线将 3D 时空点序列化后输入双向 Mamba block，结合 ECMWF HRES 气象预报，在 1.5-500 年重现期洪水检测上 F1 =0.459 超越 LSTM（0.358）和物理模型 GloFAS。

## 研究背景与动机
**领域现状**：物理水文模型（GloFAS by ECMWF）是全球洪水预报的标准，但计算极贵（需要在超算上运行完整水文循环）。AI 方法近年取得进展：Google 的 ED-LSTM 在局部流域上表现好，NeuralHydrology 系列工作证明了 LSTM 在水文上的有效性。

**现有痛点**：(a) LSTM 将每个流域独立建模，不考虑流域间的空间关系（上下游交互）；(b) GNN 在图上建模空间关系但扩展不到全球尺度（>100K 活跃格点）；(c) Transformer 的 $O(n^2)$ 复杂度对全球 0.05° 网格（数十万格点 × 多天）不可行。

**核心矛盾**：全球洪水预报需要同时建模：(i) 长时间序列（需 30+ 天历史）、(ii) 全球空间关系（河网拓扑）、(iii) 气象驱动（天气预报作为未来条件输入），但现有方法都不能同时做到这三点。

**本文目标**：构建首个全球 0.05° 分辨率、7 天前瞻的 AI 河流流量预报系统。

**切入角度**：Mamba 的 selective scan 机制提供 $O(n)$ 线性复杂度处理超长序列；空间填充曲线将 2D 空间格点无损地编码为 1D 序列供 Mamba 处理。

**核心 idea**：空间填充曲线序列化全球格点 → 双向 Mamba 编码时空上下文 → ECMWF 气象预报逐天驱动预测。

## 方法详解

### 整体框架
两阶段 Encoder-Decoder：(1) **Hindcast layers**（编码器）：聚合过去 $T=4$ 天的 ERA5 再分析数据到时空表示；(2) **Forecast layers**（解码器）：逐天接入 ECMWF HRES 气象预报，连续生成 $L=7$ 天的前瞻预报。

### 关键设计

1. **空间填充曲线序列化**:

    - 功能：将全球 3D 时空格点 $(lat, lon, time)$ 通过双射函数 $\Phi: \mathbb{Z}^3 \to \mathbb{N}$ 转为 1D 序列
    - 核心思路：使用 Sweep + Gilbert 组合曲线，不同 Mamba block 用不同曲线——确保全部空间邻域关系都被覆盖
    - 设计动机：不同曲线保持不同的空间局部性——Hilbert 保持 2D 邻近性，Sweep 保持经/纬方向连续性

2. **双向 Mamba + LOAN**:

    - 功能：bidirectional Mamba block 在序列化的时空特征上做双向状态空间建模
    - LOAN（Location-Aware Adaptive Normalization）：将静态河流属性（流域面积、坡度等）通过 FiLM 机制注入每一层的归一化步骤
    - 设计动机：河流属性是不变的物理先验（流域大不大、坡度陡不陡影响响应时间），应作为条件信号而非输入特征

3. **洪水加权损失**:

    - 功能：$\mathcal{L} = \text{MSE} \times w_{\text{flood}}$，按重现期加权——稀有洪水事件权重远高于常规流量
    - 数据处理：log 变换处理流量的巨大动态范围（<1 m³/s → >10,000 m³/s）
    - 预测增量：模型预测 $\Delta X$ 而非绝对值——减少分布偏移问题

### 损失函数 / 训练策略
训练数据：1979-2018 GloFAS 再分析。验证：2019-2020。测试：2021-2024。GRDC 实测数据做进一步验证。

## 实验关键数据

### 主实验（GloFAS 再分析测试集 2021-2024）

| 指标 | RiverMamba | LSTM | GloFAS (物理) |
|------|-----------|------|-------------|
| R² | **0.873 ± 0.001** | 0.849 ± 0.002 | — |
| KGE | **0.913 ± 0.001** | 0.892 ± 0.003 | — |
| F1 (洪水) | **0.459 ± 0.008** | 0.358 ± 0.006 | — |

### GRDC 实测验证

| 指标 | RiverMamba | LSTM |
|------|-----------|------|
| R² | **0.506 ± 0.003** | 0.462 ± 0.004 |
| F1 (洪水) | **0.243 ± 0.011** | 0.148 ± 0.001 |

### 消融实验

| 配置 | 关键发现 | 说明 |
|------|---------|------|
| Lead time >48h | RiverMamba 优势远大于 LSTM | 长期预报受益于空间建模 |
| 重现期 1.5-500年 | 所有重现期上 > LSTM / GloFAS | 极端洪水检测关键改善 |
| LOAN vs 无静态属性 | LOAN 提升 F1 | 物理先验有额外价值 |
| 洪水权重加权 vs 均匀 | 加权 F1 显著提升 | 稀缺事件需要额外关注 |
| Sweep+Gilbert vs 单一曲线 | 组合更优 | 不同曲线互补 |

### 关键发现
- 洪水 F1 从 LSTM 的 0.358 提到 0.459（+28%），是目前全球尺度 AI 洪水预报最好结果
- Lead time >48h 优势显著——空间建模使 RiverMamba 能利用上游信息做更长期预测
- GRDC 实测验证 R² 只有 0.506——因为实测数据受大坝/水库等人为调控影响，模型未建模这些因素

## 亮点与洞察
- **Mamba 在科学计算中的优美应用**：利用 Mamba $O(n)$ 复杂度处理全球尺度时空序列是非常自然的选择。空间填充曲线的引入解决了将 2D 空间编码为 1D 序列的问题。
- **物理先验的集成方式**：LOAN 将静态河流属性作为归一化条件而非拼接到输入——这比简单拼接更优雅，因为物理属性影响的是特征的分布而非值。
- **全球覆盖的实际意义**：0.05° 分辨率的 7 天全球洪水预报对发展中国家（缺乏密集观测站网）尤其有价值。

## 局限与展望
- 不建模人为水管理（大坝/水库调控），GRDC 实测上性能下降明显
- ERA5 再分析数据有 5 天延迟，实际运行需要 near-real-time 数据
- 仅预测增量 $\Delta X$，依赖前一天观测值的质量
- 空间填充曲线的选择较为启发式，最优组合未充分探索
- 极端洪水（500 年重现期）的训练样本极少，模型在尾部预测仍有不确定性

## 相关工作与启发
- **vs Google ED-LSTM (Nearing et al., 2024)**：ED-LSTM 在局部流域上优于 GloFAS 但无全球空间建模；RiverMamba 是首个全球空间相关的 AI 模型
- **vs GloFAS (ECMWF)**：物理模型有完整的物理约束但计算极贵；RiverMamba 推理速度快几个数量级
- **vs ClimaX/Pangu-Weather**：这些是全球天气预报模型；RiverMamba 是全球水文预报模型——使用天气预报作为驱动输入

## 评分
- 新颖性: ⭐⭐⭐⭐ 首个全球 AI 河流预报模型，Mamba+空间曲线的组合巧妙
- 实验充分度: ⭐⭐⭐⭐⭐ GloFAS 再分析+GRDC 实测+多重现期+消融
- 写作质量: ⭐⭐⭐⭐ 水文背景清晰，方法描述系统
- 价值: ⭐⭐⭐⭐⭐ 对全球洪水预警有直接且重要的实际价值

2. **LOAN**:
    - 功能：将静态河流属性注入特征
    - 核心思路：$LOAN(X) = (X-\mu)/\sigma + GELU(Linear(X_{static}))$

3. **洪水严重度加权损失**:
    - 功能：让模型更关注罕见但重要的极端洪水
    - 核心思路：按重现期加权（百年一遇权重 500倍）+ 按 lead time 指数加权

### 损失函数
- 加权 MSE + log 变换，两阶段训练（GloFAS 预训练 + GRDC 微调）

## 实验关键数据

### 主实验

| 模型 | R² | KGE | F1 (洪水) |
|------|-----|-----|----------|
| Persistence | 中等 | 中等 | 快速衰减 |
| LSTM (Google) | 较好 | 较好 | 较好 |
| **RiverMamba** | **最佳** | **最佳** | **最佳** |

48h+ lead time 上优势显著。

### 消融

| 配置 | 效果 | 说明 |
|------|------|------|
| w/o 空间建模 | 显著下降 | 时空关系是关键 |
| w/o 洪水加权 | 极端洪水 F1 下降 | 加权对罕见事件至关重要 |
| Transformer vs Mamba | Mamba 更快更好 | 线性 vs 二次 |

### 关键发现
- 时空建模是最大优势
- 2024年德国洪水案例成功预报

## 亮点与洞察
- 首个全球 0.05° AI 流量预报模型
- 空间填充曲线思路可推广到其他地球科学任务

## 局限性
- 仅预报河道洪水，未覆盖内涤/风暴潮
- HRES 气象误差会传播

## 相关工作
- **vs Google ED-LSTM**: 局部模型。RiverMamba 全球时空
- **vs GloFAS**: 物理模型，昂贵。RiverMamba 推理更快

### 补充技术细节
- 训练时全球采样 P 个点，推理时可使用任意点集或全球密集网格
- 流量值通过 $sign(\Delta\hat{x})\log(1+|\Delta\hat{x}|)$ 变换处理跨数量级的动态范围
- LOAN 层将静态河流属性（流域形态、坡度等）编码为位置感知的偏置
- Hindcast blocks 用 3 层（T=4, 每层时间下采样×2），编码维度 K=192
- Forecast blocks 序贯处理 L=7 天 HRES 预报，第 l 个 block 处理第 l 天
- Flash-Attention 基线在推理时间和准确率上均劣于 Mamba（附录验证）
- 训练期 1979-2018，验证 2019-2020，测试 2021-2024（时间外推）
- 在非测站点上的结果也在附录中提供
- 洪水重现期从 1.5 年到 500 年，覆盖了从常见到极端洪水的全谱
- 与 Google LSTM 的 reforecast 版本的对比也在附录中提供

<!-- RELATED:START -->

<div class="related-papers" markdown="1">

## 相关论文

- [\[NeurIPS 2025\] Structured Sparse Transition Matrices to Enable State Tracking in State-Space Models](structured_sparse_transition_matrices_to_enable_state_tracking_in_state-space_mo.md)
- [\[NeurIPS 2025\] DemandCast: Global hourly electricity demand forecasting](demandcast_global_hourly_electricity_demand_forecasting.md)
- [\[ICML 2025\] A Generalizable Physics-Enhanced State Space Model for Long-Term Dynamics Forecasting in Complex Environments](../../ICML2025/time_series/a_generalizable_physics-enhanced_state_space_model_for_long-term_dynamics_foreca.md)
- [\[NeurIPS 2025\] Parallelization of Non-linear State-Space Models: Scaling Up Liquid-Resistance Liquid-Capacitance Networks for Efficient Sequence Modeling](parallelization_of_non-linear_state-space_models_scaling_up_liquid-resistance_li.md)
- [\[NeurIPS 2025\] Graph-based Neural Space Weather Forecasting](graph-based_neural_space_weather_forecasting.md)

</div>

<!-- RELATED:END -->
