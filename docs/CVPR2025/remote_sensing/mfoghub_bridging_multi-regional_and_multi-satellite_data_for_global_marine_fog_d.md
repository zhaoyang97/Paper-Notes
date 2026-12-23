---
title: >-
  [论文解读] MFogHub: Bridging Multi-Regional and Multi-Satellite Data for Global Marine Fog Detection and Forecasting
description: >-
  [CVPR 2025][遥感][海雾检测] MFogHub 构建了首个多区域（15个沿海区域）多卫星（6颗地球同步卫星）的全球海雾检测与预测数据集，包含超过68000个高分辨率样本和11600+像素级标注，通过16个基线模型的大规模实验揭示了区域差异和卫星变化对模型泛化能力的影响。 1. 领域现状：海雾是一种复杂的海洋气象现…
tags:
  - "CVPR 2025"
  - "遥感"
  - "海雾检测"
  - "海雾预测"
  - "多区域多卫星"
  - "遥感数据集"
  - "泛化评估"
---

[![在线阅读](https://img.shields.io/badge/%E5%9C%A8%E7%BA%BF%E9%98%85%E8%AF%BB-papernotes.org-1f6feb?style=flat-square&logo=readthedocs&logoColor=white)](https://papernotes.org/CVPR2025/remote_sensing/mfoghub_bridging_multi-regional_and_multi-satellite_data_for_global_marine_fog_d/)  
📖 在 [papernotes.org](https://papernotes.org/CVPR2025/remote_sensing/mfoghub_bridging_multi-regional_and_multi-satellite_data_for_global_marine_fog_d/) 阅读本文：支持目录导航、公式/图表渲染与全站搜索。

# MFogHub: Bridging Multi-Regional and Multi-Satellite Data for Global Marine Fog Detection and Forecasting

**会议**: CVPR 2025  
**arXiv**: [2505.10281](https://arxiv.org/abs/2505.10281)  
**代码**: [https://github.com/kaka0910/MFogHub](https://github.com/kaka0910/MFogHub)  
**领域**: 遥感  
**关键词**: 海雾检测, 海雾预测, 多区域多卫星, 遥感数据集, 泛化评估  
**网页版**: [https://papernotes.org/CVPR2025/remote_sensing/mfoghub_bridging_multi-regional_and_multi-satellite_data_for_global_marine_fog_d/](https://papernotes.org/CVPR2025/remote_sensing/mfoghub_bridging_multi-regional_and_multi-satellite_data_for_global_marine_fog_d/)  

## 一句话总结
MFogHub 构建了首个多区域（15个沿海区域）多卫星（6颗地球同步卫星）的全球海雾检测与预测数据集，包含超过68000个高分辨率样本和11600+像素级标注，通过16个基线模型的大规模实验揭示了区域差异和卫星变化对模型泛化能力的影响。

## 研究背景与动机

1. **领域现状**：海雾是一种复杂的海洋气象现象，能见度降至1公里以下，对航运、港口运营和沿海活动有重大影响。深度学习方法在海雾检测和预测上已超越传统方法。
2. **现有痛点**：(1) 现有数据集几乎都局限于单一区域（以黄渤海为主）和单一卫星（多为H8/9），无法评估模型在不同条件下的泛化能力；(2) 数据集规模小（多数<5000样本），开源的更少；(3) 单区域数据限制了对海雾形成和消散内在特征的探索。
3. **核心矛盾**：海雾是全球性现象，但研究数据却高度局部化。不同区域的海雾空间分布模式不同（集中型vs分散型），不同卫星的光谱波段和成像能力也各异，模型在单一数据上的高性能可能只是过拟合。
4. **本文目标**：(1) 构建覆盖全球雾区的统一数据集；(2) 支持跨区域和跨卫星的泛化评估；(3) 分析光谱波段对海雾检测的敏感度。
5. **切入角度**：从ICOADS（国际综合海洋大气数据集）的950万条记录中统计全球海雾频率，筛选15个高频雾区，采集6颗卫星的多光谱数据；提出cube-stream数据结构统一组织时空数据。
6. **核心 idea**：通过构建首个全球性多区域多卫星海雾数据集，使模型泛化能力的系统评估和海雾跨区域特性研究成为可能。

## 方法详解

### 整体框架
MFogHub数据集的构建流程：(1) 从ICOADS 950万条观测记录中统计全球海雾频率分布→筛选15个沿海高频雾区；(2) 收集6颗地球同步卫星（FY4A、FY4B、GOES16、GOES17、H8/9、MeteoSat）的多光谱L1数据→统一到1km空间分辨率；(3) 组织为cube-stream结构（时间戳×光谱波段×纬度×经度）→21条数据流；(4) 气象专家像素级标注11600+样本。数据集同时支持检测（语义分割）和预测（时序预测）两类任务。

### 关键设计

1. **多区域数据收集与选择策略**:

    - 功能：确保数据集覆盖全球主要雾区，反映海雾的区域多样性
    - 核心思路：从ICOADS 2015-2024年数据中提取含海雾观测的记录，累积到0.25°×0.25°全球网格进行频率统计。用12.8°滑动窗口扫描全球区域，结合已有研究筛选出15个高航运流量+高雾频率的沿海区域。分析表明不同区域海雾空间分布差异显著——如Baja California区域雾集中分布，而Gulf of Alaska区域雾分散分布。
    - 设计动机：仅凭主观选择容易遗漏重要雾区。数据驱动的选择策略确保了覆盖的全面性和代表性。区域差异分析直接证明了跨区域评估的必要性。

2. **Cube-stream 数据结构**:

    - 功能：统一组织多区域多卫星的时空数据，方便灵活切片和深度学习使用
    - 核心思路：每对区域-卫星组合的数据组织为 $\mathbb{R}^{T \times C \times H \times W}$ 的cube-stream（时间戳×光谱波段×纬度×经度），所有区域-卫星对构成21条cube-stream。关键属性（区域、卫星、时间）可自定义检索，支持灵活切片——如按光谱波段切片做敏感度分析，按时间切片做预测任务。最小时间间隔30分钟，空间分辨率1km，大小1024×1024。
    - 设计动机：海雾是时空动态过程（形成→维持→消散），连续数据对预测任务至关重要。cube-stream结构既保留了时间连续性，又支持多维度的灵活切分，比传统的独立图像组织更适合时序任务。

3. **多卫星光谱分析与标注**:

    - 功能：揭示不同卫星和光谱波段对海雾检测的差异影响
    - 核心思路：以FY4A和H8/9为例分析光谱差异——H8/9在红外波段更强（16个波段），FY4A在近红外覆盖更多（14个波段）。0.65μm波段H8/9呈双峰分布而FY4A呈单峰分布。海雾在不同波段呈现两种特征：可见光波段（0.4-0.7μm）雾区因水滴散射呈高亮度；红外/水汽波段雾区因弱吸收呈低亮度。可分离性分析显示部分波段的雾/非雾像素值分布有明确分离，有利于检测。气象专家对11600+样本进行了像素级标注。
    - 设计动机：不同波段对海雾的敏感度不同，理解这些差异有助于指导特征选择和模型设计。多卫星覆盖同一区域时的数据差异说明了跨卫星泛化的挑战。

### 损失函数 / 训练策略
- 检测任务：标准语义分割训练（二分类），评估指标CSI、recall、precision、mAcc、mIoU
- 预测任务：标准时序预测训练（输入T帧预测T'帧），评估指标MSE、MAE、SSIM、PSNR
- 8个检测baseline（DeepLabv3+, UNet, UNet++, ViT, DlinkViT, Unetformer, BANet, ABCNet）+ 8个预测baseline（ConvLSTM, PredRNN, MIM, PhyDNet, SimVPv2, Uniformer, VAN, TAU）

## 实验关键数据

### 主实验（检测, GOES卫星三个子区域）

| 方法 | B.C. CSI↑ | C.C. CSI↑ | G.A. CSI↑ | 跨区域波动 |
|------|---------|---------|---------|-----------|
| DeepLabv3+ | 20.73 | 51.17 | 27.40 | 极大（30.44） |
| UNet | 31.30 | 46.53 | 27.01 | 中等（19.52） |
| BANet | 37.74 | 63.03 | 43.22 | 大（25.29） |
| ViT | 43.97 | 50.88 | 36.64 | 中（14.24） |
| DlinkViT | 40.36 | 51.46 | 42.05 | 小（11.10） |

### 消融实验（光谱波段影响）

| 分析维度 | 发现 |
|---------|------|
| 可见光波段 vs 红外波段 | 可见光下雾呈高亮（散射），红外下雾呈低亮（弱吸收） |
| 单波段 vs 多波段 | 多波段组合提升检测性能（互补信息） |
| FY4A vs H8/9（同区域） | 同一区域不同卫星训练的模型性能差异显著 |
| 正负样本比例 | 正样本极稀疏，比例对模型性能有明显影响 |

### 关键发现
- 跨区域泛化波动巨大：同一方法在不同区域CSI差异可达30个点（如DeepLabv3+在B.C.仅20.73 vs C.C.的51.17），说明单区域评估高度误导
- ViT类方法跨区域稳定性较好（波动14.24 vs DeepLabv3+的30.44），暗示全局注意力对区域泛化有益
- 同一区域不同卫星数据训练模型性能差异明显，光谱波段差异是主因
- BANet在C.C.区域达到最高CSI 63.03，但在B.C.降至37.74，说明方法优劣与区域强相关
- 数据集规模（68000样本）和标注量（11600+）远超现有所有海雾数据集

## 亮点与洞察
- **数据驱动的雾区选择**：从950万条ICOADS记录中统计全球海雾频率，用数据说话而非主观选择，确保了15个区域的代表性和权威性。这个方法论可以推广到任何需要选择研究区域的遥感任务。
- **Cube-stream 数据结构**：将时空光谱数据统一为 $\mathbb{R}^{T \times C \times H \times W}$ 的流式结构，天然支持检测（单帧切片）和预测（时间窗口切片），同时支持跨维度分析。这个数据组织方案对其他气象遥感数据集有参考价值。
- **系统性泛化暴露**：实验设计巧妙地通过控制区域和卫星变量来系统性地暴露模型泛化缺陷，而非简单报告单一测试集性能。这种评估范式值得更多遥感工作借鉴。

## 局限与展望
- 数据集标注依赖气象专家，标注过程耗时且可能存在专家间不一致
- 15个区域仍未覆盖极地海雾（虽有说明原因），热带海域也未涵盖
- 仅使用地球同步卫星，极轨卫星（如MODIS、VIIRS）的高分辨率数据未纳入
- 未探索跨区域迁移学习或域自适应方法，仅展示了泛化问题但未提供解决方案
- 检测和预测任务相互独立，未探索检测辅助预测或联合学习的可能
- 30分钟时间分辨率对快速变化的海雾可能不够精细

## 相关工作与启发
- **vs Huang et al. (2023)**: 仅黄渤海+H8/9的4291样本，MFogHub覆盖15区域+6卫星的68000样本，规模和多样性质的飞跃
- **vs Zhou et al. (2022)**: GOCI单卫星1040样本+512x512分辨率，MFogHub的1024x1024分辨率和多卫星覆盖更适合真实应用
- **vs Bari et al. (2023)**: 仅摩洛哥周边+MeteoSat做预测，MFogHub同时支持检测+预测两个任务
- 该数据集对域自适应/迁移学习领域也有价值——可以作为自然的多域benchmark

## 评分
- 新颖性: ⭐⭐⭐⭐ 首个全球性多区域多卫星海雾数据集，cube-stream结构设计实用
- 实验充分度: ⭐⭐⭐⭐⭐ 16个baseline在多区域多卫星上的全面评估，光谱敏感度分析深入
- 写作质量: ⭐⭐⭐⭐ 数据集构建描述清晰，分析可视化丰富
- 价值: ⭐⭐⭐⭐⭐ 填补了海雾领域数据基础设施的空白，对气象遥感+域适应研究有长远影响

<!-- RELATED:START -->

<div class="related-papers" markdown="1">

## 相关论文

- [\[NeurIPS 2025\] GreenHyperSpectra: A Multi-Source Hyperspectral Dataset for Global Vegetation Trait Prediction](../../NeurIPS2025/remote_sensing/greenhyperspectra_a_multi-source_hyperspectral_dataset_for_global_vegetation_tra.md)
- [\[CVPR 2025\] Joint and Streamwise Distributed MIMO Satellite Communications with Multi-Antenna Ground Users](joint_and_streamwise_distributed_mimo_satellite_communications_with_multi-antenn.md)
- [\[CVPR 2025\] EarthDial: Turning Multi-sensory Earth Observations to Interactive Dialogues](earthdial_turning_multi-sensory_earth_observations_to_interactive_dialogues.md)
- [\[CVPR 2026\] GeoBridge: A Semantic-Anchored Multi-View Foundation Model Bridging Images and Text for Geo-Localization](../../CVPR2026/remote_sensing/geobridge_a_semantic-anchored_multi-view_foundation_model_bridging_images_and_te.md)
- [\[CVPR 2026\] Orthogonal Spatial-Aware Multi-View Anchor Graph Clustering for Incomplete Remote Sensing Data](../../CVPR2026/remote_sensing/orthogonal_spatial-aware_multi-view_anchor_graph_clustering_for_incomplete_remot.md)

</div>

<!-- RELATED:END -->
