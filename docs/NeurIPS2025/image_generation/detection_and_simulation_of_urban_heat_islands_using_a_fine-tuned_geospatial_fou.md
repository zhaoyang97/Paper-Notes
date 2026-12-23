---
title: >-
  [论文解读] Detection and Simulation of Urban Heat Islands Using a Fine-Tuned Geospatial Foundation Model
description: >-
  [NeurIPS 2025][图像生成][城市热岛] 提出一套利用微调地理空间基础模型（Granite-GFM）的三阶段统一工作流——先通过绿地冷却效应建立实证基线验证模型物理真实性，再外推未来气候情景下的城市温度，最后通过 inpainting 模拟绿化干预的降温效果——将基础模型从评估工具升级为城市规划的交互式模拟平台。
tags:
  - "NeurIPS 2025"
  - "图像生成"
  - "城市热岛"
  - "地理空间基础模型"
  - "LST预测"
  - "气候外推"
  - "图像修复"
---

[![在线阅读](https://img.shields.io/badge/%E5%9C%A8%E7%BA%BF%E9%98%85%E8%AF%BB-papernotes.org-1f6feb?style=flat-square&logo=readthedocs&logoColor=white)](https://papernotes.org/NeurIPS2025/image_generation/detection_and_simulation_of_urban_heat_islands_using_a_fine-tuned_geospatial_fou/)  
📖 在 [papernotes.org](https://papernotes.org/NeurIPS2025/image_generation/detection_and_simulation_of_urban_heat_islands_using_a_fine-tuned_geospatial_fou/) 阅读本文：支持目录导航、公式/图表渲染与全站搜索。

# Detection and Simulation of Urban Heat Islands Using a Fine-Tuned Geospatial Foundation Model

**会议**: NeurIPS 2025  
**arXiv**: [2510.18773](https://arxiv.org/abs/2510.18773)  
**代码**: 基于 Granite-Geospatial-LST 模型（HuggingFace 可获取）  
**领域**: 地理空间 / 气候科学  
**关键词**: 城市热岛, 地理空间基础模型, LST预测, 气候外推, inpainting模拟  
**网页版**: [https://papernotes.org/NeurIPS2025/image_generation/detection_and_simulation_of_urban_heat_islands_using_a_fine-tuned_geospatial_fou/](https://papernotes.org/NeurIPS2025/image_generation/detection_and_simulation_of_urban_heat_islands_using_a_fine-tuned_geospatial_fou/)  

## 一句话总结

提出一套利用微调地理空间基础模型（Granite-GFM）的三阶段统一工作流——先通过绿地冷却效应建立实证基线验证模型物理真实性，再外推未来气候情景下的城市温度，最后通过 inpainting 模拟绿化干预的降温效果——将基础模型从评估工具升级为城市规划的交互式模拟平台。

## 研究背景与动机

**领域现状**：城市热岛效应（UHI）随城市化和气候变化而加剧，城市核心区温度可比周边高 5°C 以上，导致能耗增加、热相关疾病和空气质量下降。到 2050 年全球预计超过 70% 人口居住在城市，UHI 治理迫在眉睫。

**现有痛点**：有效的 UHI 缓解策略需要高分辨率、高时效的温度数据，但当前面临多重瓶颈：（1）气象站分布稀疏，卫星重访间隔长，数据覆盖不足；（2）物理模型（如 WRF、UrbClim）需要大量输入数据和计算资源；（3）传统 ML 模型依赖大规模标注数据且跨区域泛化差——对于数据稀缺的发展中地区尤为棘手。

**核心矛盾**：城市规划者需要四类信息——当前热岛分布、绿地的降温范围、未来极端热事件的强度、以及干预措施的预期效果——但这些信息通常由不同工具链分别提供，缺乏统一框架。而且现有工作很少验证模型是否真正捕捉了物理机制（如绿地冷却效应），仅报告误差指标。

**本文目标** 如何用一个统一的地理空间基础模型工作流，同时完成 UHI 的检测量化、未来预测和干预模拟三大任务，并验证模型的物理真实性？

**切入角度**：地理空间基础模型（GFM）在全球无结构化遥感数据上预训练，具有强泛化能力，只需少量微调即可适配新城市。IBM 的 Granite-GFM 已展示了跨区域 LST 预测能力——本文在此基础上构建完整的三阶段工作流。

**核心 idea**：用一个微调的地理空间基础模型串联"实证验证→气候外推→干预模拟"三阶段，将 UHI 分析从评估工具升级为规划仿真平台。

## 方法详解

### 整体框架

三阶段工作流依次进行：（1）通过叠加 LULC 数据和高分辨率 LST 影像，分析绿地的内部冷却和溢出冷却效应，建立物理基线并验证模型；（2）在训练集外的城市上，按温度排序训练数据，仅用较冷 90% 微调、热 10% 测试外推能力，再替换气候输入进行未来预测；（3）通过 inpainting 将建成区像素替换为绿地，模拟干预效果。

### 关键设计

1. **阶段一：实证冷却基线建立与模型验证**:

    - 功能：量化绿地的真实降温效果并验证模型是否正确捕捉这些物理机制
    - 核心思路：将 Impact Observatory 10m 土地利用分类与 HLS L30 30m 多光谱影像叠加，提取公园区域。定义冷却异常 $\Delta T$ = 目标点温度 - 周围建成区基线温度。沿距公园边缘的距离分析两种效应：内部冷却（公园内从边缘到中心的降温梯度）和溢出冷却（公园向周围建成区的降温扩散）。使用 2017-2025 年夏季白天数据在 12 个欧洲城市上聚合
    - 设计动机：传统评估仅报告 MAE/RMSE 等误差指标，无法判断模型是否真正理解物理过程。通过对比模型预测和实证冷却曲线，可以评估模型的"物理真实性"而非仅仅"数值精度"

2. **阶段二：极端气候外推与未来预测**:

    - 功能：评估模型对未见过的极端高温条件的外推能力，并预测未来气候情景
    - 核心思路：选择训练集外的城市 Brașov（罗马尼亚），按温度排序数据——冷 90% 用于微调，最热 10% 保留为测试集。在这 10% 上评估外推精度，以此确定模型的可靠外推范围。然后用 EURO-CORDEX 气候投影数据替换 ERA5 输入，在 RCP 2.6/4.5/8.5 三种排放情景下预测 2030/2050/2100 年的 UHI 格局
    - 设计动机：气候预测的核心挑战是外推——模型需要预测训练分布之外的极端情况。通过先在已知数据上量化外推极限（MAE=1.74°C），再有信心地应用于未来情景

3. **阶段三：城市绿化干预模拟（Inpainting）**:

    - 功能：模拟在城市特定区域增加绿地后的温度变化
    - 核心思路：在卫星图像中将目标区域的建成区像素替换为代表绿地的像素，相应调整输入光谱指数（如 NDVI 增大），然后用模型预测替换后的 LST。通过"干预前后"对比定量评估降温效果
    - 设计动机：将 inpainting 从图像生成迁移到气候模拟——不是生成逼真图像，而是预测物理量变化。这使模型从被动的评估工具变为主动的"what-if"仿真平台

### 模型架构与训练

Granite-GFM 基于 SWIN Transformer，建立在 Prithvi-SWIN-L EO 基础模型之上。两个版本：V1（28 城市微调）和 V2（52 城市，覆盖更广泛水文气候区）。输入为 HLS 多光谱波段 + ERA5 2m 气温统计。输出为 30m 空间分辨率、小时级时间分辨率的地表温度（LST）。

## 实验关键数据

### 主实验

在 13 个训练集外的欧洲城市上评估。实证基线显示城市核心 UHI 强度平均 +3.3°C，公园内部冷却最多 -2.6°C，溢出冷却在边界附近达 -3.5°C、150m 处衰减至 -1°C。

| 实验 | 指标 | V1 | V2 | 提升 |
|------|------|-----|-----|------|
| 内部冷却 | MAE | 0.240°C | 0.231°C | -3.8% |
| 溢出冷却 | MAE | 0.302°C | **0.199°C** | **-34%** |
| 溢出冷却 | RMSE | 0.339°C | 0.243°C | -28% |
| 极端高温外推 | MAE | 1.89°C | **1.74°C** | -7.9% |

V2 在溢出冷却上 MAE 降低 34%——这个更复杂的空间交互效应显著受益于更多样化的训练数据。

### 消融实验

| 配置 | 溢出冷却 MAE | 外推 MAE | 说明 |
|------|------------|----------|------|
| V1 (28城市) | 0.302°C | 1.89°C | 基线 |
| V2 (52城市) | **0.199°C** | **1.74°C** | 数据多样性是关键 |
| V1 高温子集 | — | 1.89°C | 外推能力有限 |
| V2 高温子集 | — | 1.74°C | 更广覆盖提升外推 |

### 关键发现

- **数据多样性>模型规模**：V1→V2 的关键差异是训练城市从 28 扩展到 52 个，模型架构不变。溢出冷却改善 34% 说明基础模型的瓶颈在数据覆盖面而非模型容量。
- **内部冷却 vs 溢出冷却**：两个版本在内部冷却上差异不大（因为内部冷却是相对简单的温度梯度），但溢出冷却涉及复杂的城市形态交互，需要更多样的训练数据才能准确建模。
- **1.74°C 的外推精度**：对于规划级别的决策（如判断某区域是否需要绿化干预），约 2°C 的误差在可接受范围内，但对精确工程设计仍不够。
- **Inpainting 模拟的物理一致性**：模型正确预测了绿化区域的内部冷却和溢出冷却，温度剖面与实证基线定性一致，证明模型确实学到了绿地降温的物理机制。

## 亮点与洞察

- **三合一统一工作流**：检测→预测→模拟在同一模型和框架下完成，避免了多工具链的数据转换和不一致性。这种"评估工具→仿真平台"的升级思路可推广到其他地球科学问题。
- **物理真实性验证方法**：不只报告 MAE/RMSE，而是通过冷却效应曲线的匹配来验证模型是否理解物理过程。这种验证范式比传统的数值误差评估更有说服力，值得其他地球科学 AI 工作借鉴。
- **Inpainting 的跨领域迁移**：将图像生成中的 inpainting 技术用于气候"what-if"分析——不是生成逼真图像，而是预测物理量的改变。这种将生成模型能力迁移到科学仿真的思路很有启发性。
- **基础模型在数据稀缺地区的价值**：GFM 只需少量微调即可泛化到训练外城市，特别适合气象基础设施落后的发展中地区——这是传统 ML 方法无法做到的。

## 局限与展望

- **空间分辨率限制**：30m 分辨率对精细城市微气候（如街道峡谷效应、建筑阴影）仍较粗。更高分辨率需要更精细的卫星数据和更大的模型容量。
- **LST vs 体感温度**：预测的是地表温度（LST）而非人体感受的气温。两者在有树荫或风的区域有显著差异。
- **Inpainting 过度理想化**：将建成区直接替换为绿地是最极端的假设，未考虑渐进绿化过程、不同植被类型、维护成本等现实约束。
- **地理范围局限**：仅在欧洲城市验证。热带城市（湿度高、植被类型不同）和干旱城市（水分限制绿化效果）的效果可能不同。
- **仅夏季白天数据**：UHI 在夜间可能更严重（建筑蓄热释放），且冬季也存在 UHI 效应——当前工作流未覆盖这些情况。

## 相关工作与启发

- **vs 传统物理模型 (WRF, UrbClim)**: GFM 不需要大量输入数据、专业知识和计算资源。代价是缺乏物理过程的显式建模——但三阶段验证部分弥补了这一点。适用场景：需要快速部署到新城市的规划评估。
- **vs 单区域 ML 方法**: 传统 ML 对每个城市单独训练，需要本地标注数据。GFM 的迁移学习优势使其可以在任意城市部署，特别适合数据稀缺地区。局限是全局模型可能不如局部模型在特定城市精度高。
- **vs 纯遥感 LST 反演**: 本文在 LST 反演基础上增加了外推和干预模拟能力，从感知升级到预测和规划。这是从"看到过去"到"预测未来并模拟干预"的质变。

## 评分

- 新颖性: ⭐⭐⭐⭐ 三阶段统一工作流和 inpainting 在 UHI 中的应用是新颖的，但技术方法主要是微调现有模型
- 实验充分度: ⭐⭐⭐⭐ 13 城市验证、V1 vs V2 对比、物理真实性验证充分，但地理范围局限欧洲
- 写作质量: ⭐⭐⭐⭐ 工作流清晰、实验展示直观、动机论证有力
- 价值: ⭐⭐⭐⭐ 对气候研究和城市规划有实际应用价值，展示了基础模型在科学应用中的潜力

<!-- RELATED:START -->

<div class="related-papers" markdown="1">

## 相关论文

- [\[CVPR 2025\] Fine-Grained Erasure in Text-to-Image Diffusion-based Foundation Models](../../CVPR2025/image_generation/fine-grained_erasure_in_text-to-image_diffusion-based_foundation_models.md)
- [\[ECCV 2024\] Beta-Tuned Timestep Diffusion Model](../../ECCV2024/image_generation/beta-tuned_timestep_diffusion_model.md)
- [\[CVPR 2025\] FADE: Fine-Grained Erasure in Text-to-Image Diffusion-based Foundation Models](../../CVPR2025/image_generation/fade_fine_grained_erasure_diffusion.md)
- [\[NeurIPS 2025\] Epistemic Uncertainty for Generated Image Detection](epistemic_uncertainty_for_generated_image_detection.md)
- [\[ICML 2025\] GRAM: A Generative Foundation Reward Model for Reward Generalization](../../ICML2025/image_generation/gram_a_generative_foundation_reward_model_for_reward_generalization.md)

</div>

<!-- RELATED:END -->
