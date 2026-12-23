---
title: >-
  [论文解读] MapLightning: Online Vectorized HD Map Construction with 1D Map Tokens
description: >-
  [ICLR 2027][自动驾驶][在线矢量化高精地图构建] MapLightning 用一组紧凑的可学习 1D 地图 Token 替代传统稠密 2D BEV 网格，通过自注意力映射器联合聚合多视角时序图像特征并在解码器中启用全交叉注意力，在不依赖相机内外参和深度估计的前提下，于 nuScenes 和 Argoverse 2 上同时实现了更优精度、1.73 倍实时推理加速和 53% 显存下降。
tags:
  - "ICLR 2027"
  - "自动驾驶"
  - "在线矢量化高精地图构建"
  - "1D 地图 Token"
  - "自注意力映射器"
  - "无 BEV 表示"
  - "自动驾驶感知"
---

[![在线阅读](https://img.shields.io/badge/%E5%9C%A8%E7%BA%BF%E9%98%85%E8%AF%BB-papernotes.org-1f6feb?style=flat-square&logo=readthedocs&logoColor=white)](https://papernotes.org/ICLR2027/autonomous_driving/maplightning_online_vectorized_hd_map_construction_with_1d_map_tokens/)  
📖 在 [papernotes.org](https://papernotes.org/ICLR2027/autonomous_driving/maplightning_online_vectorized_hd_map_construction_with_1d_map_tokens/) 阅读本文：支持目录导航、公式/图表渲染与全站搜索。

# MapLightning: Online Vectorized HD Map Construction with 1D Map Tokens

**会议**: ICLR 2027  
**arXiv**: [2610.01905](https://arxiv.org/abs/2610.01905)  
**OpenReview**: [https://openreview.net/forum?id=Arz3pUTRwB](https://openreview.net/forum?id=Arz3pUTRwB)  
**领域**: 自动驾驶  
**关键词**: 在线矢量化高精地图构建, 1D 地图 Token, 自注意力映射器, 无 BEV 表示, 自动驾驶感知  
**网页版**: [https://papernotes.org/ICLR2027/autonomous_driving/maplightning_online_vectorized_hd_map_construction_with_1d_map_tokens/](https://papernotes.org/ICLR2027/autonomous_driving/maplightning_online_vectorized_hd_map_construction_with_1d_map_tokens/)  

## 一句话总结
MapLightning 用一组紧凑的可学习 1D 地图 Token 替代传统稠密 2D BEV 网格，通过自注意力映射器联合聚合多视角时序图像特征并在解码器中启用全交叉注意力，在不依赖相机内外参和深度估计的前提下，于 nuScenes 和 Argoverse 2 上同时实现了更优精度、1.73 倍实时推理加速和 53% 显存下降。

## 研究背景与动机
在线矢量化高精地图（HD Map）构建要求自动驾驶车辆利用车载环视相机在运行时实时重建车道分隔线、人行横道和道路边界等静态拓扑元素，以摆脱离线 SLAM/SfM 建图与维护的高昂成本。当前主流方法（如 MapTR、MapTRv2、StreamMapNet、MapTracker）几乎都沿用「多视角图像编码 → 稠密鸟瞰图（BEV）投影 → 基于可变形注意力的 DETR 解码器」三段式管线。虽然稠密 BEV 网格天然契合语义分割和 3D 占据预测等密集空间任务，但矢量化地图本身高度稀疏——在栅格化感知范围内，地图元素在 nuScenes 上仅占 4.27%，在 Argoverse 2 上仅占 2.65%，绝大部分 BEV 网格单元处于冗余空置状态。

这种表示与输出形态的错配带来了三重制约：其一，高达 5k 至 20k 的稠密 BEV Token 占用大量显存与计算开销；其二，受限于过大的 BEV 网格尺寸，解码器被迫采用局部采样的可变形交叉注意力，难以直接捕捉跨区域的全局拓扑与长距离依赖；其三，LSS 或 BEVFormer 等几何投影模块强依赖相机外参标定与深度估计，一旦实车运行中出现外参扰动，建图精度便会急剧崩塌。尽管已有工作（如 SparseMeXt）尝试绕过稠密 BEV 直接在图像特征上解码，但完全取消中间场景表示后精度反而不及 MapTRv2。

作者敏锐地指出，地图点原本就是由解码器查询回归得到的，并不必然绑定在固定 2D BEV 网格上；只要保留一个足够紧凑且信息密集的中间表示，就能兼得高效性与全局建模能力。同时，如何把海量多视角图像 Token 压缩进少量潜变量同样关键：若仅用单向交叉注意力，图像 Token 只能充当静止的键值，无法跨视角、跨帧互相完善上下文。**核心 idea：用少量可学习的 1D 地图 Token 取代稠密 2D BEV 网格，通过拼接地图与图像 Token 执行全自注意力联合精炼再丢弃图像 Token，从而构建无相机参数依赖的紧凑场景表示，并在解码端释放全交叉注意力的全局建模优势。**

## 方法详解

### 整体框架
MapLightning 接收来自 $C$ 个环视相机、连续 $T$ 帧（默认 $T=4$，含当前帧与过去 3 帧）的多视角图像，经共享图像主干提取特征后，不再执行几何 BEV 投影，而是直接展平并叠加位置、相机与时间嵌入。随后，自注意力映射器将这些图像 Token 与 $K$ 个可学习 1D 地图 Token 拼接并进行多层全自注意力交互，结束后丢弃图像 Token，仅保留归一化后的紧凑地图 Token 作为场景表示。最后，地图解码器通过全交叉注意力读取这组 1D 地图 Token，并沿用迭代坐标精修头输出矢量化地图元素（同一场景表示还可无缝对接不确定性估计、下游轨迹预测和 3D 目标检测）。

```mermaid
%%{init: {'flowchart': {'rankSpacing': 24, 'nodeSpacing': 28, 'padding': 6, 'wrappingWidth': 400}}}%%
flowchart TD
    A["多视角时序图像<br/>C 视角 × T 帧 + 共享主干提取特征"] --> B["扁平化图像 Token 嵌入<br/>展平特征并叠加行/列、相机与时间嵌入"]
    B --> C["自注意力映射器<br/>拼接 K 个 1D 地图 Token，4 层全自注意力后丢弃图像 Token"]
    C --> D["全交叉注意力地图解码器<br/>6 层解耦自注意力 + 全交叉注意力 + 迭代坐标精修"]
    D --> E["矢量化 HD 地图输出<br/>（及不确定性估计 / 轨迹预测 / 3D 检测）"]
```

### 关键设计

**1. 扁平化图像 Token 嵌入：彻底摆脱几何投影与相机外参依赖**

传统方法依赖相机内外参、显式深度分布或跨帧自车位姿对齐，将透视特征投射到 2D BEV 网格，既增加了投影算子开销，又使系统对外参标定误差高度敏感。MapLightning 直接将所有视角和时间步的特征图展平为 $N = TCHW$ 个一维图像 Token，完全跳过几何提升与自车运动补偿。

为了在不引入相机参数的情况下恢复展平丢失的时空与视角结构，模型为每个图像 Token 叠加三组可学习嵌入：由独立行表与列表拼接而成的图内二维位置嵌入、区分不同环视相机的视角嵌入，以及区分当前帧与历史帧的时间嵌入：

$$\widetilde{\mathbf{x}}_{t,c,h,w} = \mathbf{x}_{t,c,h,w} + E^{cam}_{c} + E^{time}_{t} + [E^{row}_{h}; E^{col}_{w}]$$

从图像空间到自车坐标系地图空间的对应关系完全交由后续 Transformer 从数据中端到端学习。这种设计使网络在推理时不读取任何相机外参，天然具备对外参旋转和平移扰动的完全免疫性。

**2. 自注意力映射器：通过联合交互将多视角图像压缩为紧凑 1D 地图 Token**

将海量图像 Token 压缩为少量场景 Token 时，Perceiver 或 Q-Former 风格的传统交叉注意力仅允许潜变量单向读取图像特征，图像 Token 本身作为固定键值无法开展跨视角与跨帧的上下文精炼。MapLightning 引入 $K = \gamma CT$ 个可学习 1D 地图 Token（默认每视角每帧 $\gamma=50$，因此 nuScenes 仅需 1,200 个、Argoverse 2 仅需 1,400 个，较 MapTRv2 的 20,000 个 BEV Token 减少 16.7 倍），将其与图像 Token 拼接为统一序列输入 4 层 Pre-LN Transformer 映射器执行全自注意力。

在全自注意力下，图像 Token 之间、地图 Token 之间以及图像与地图 Token 之间都能逐层交换信息。注意力可视化表明，从第 1 层到第 4 层，车道线、人行横道和路缘上的图像 Token 会逐渐沿几何结构完整聚焦，而天空等背景扩散响应逐步消退；地图 Token 因此能汇聚经过充分去噪与跨视角对齐的语义几何信息。映射器最后一层输出后，直接丢弃占比极高的图像 Token，只对更新后的 $K$ 个地图 Token 做独立的 LayerNorm 输出，作为轻量级中间表示。

**3. 全交叉注意力地图解码器：借助紧凑表示释放全局上下文建模**

MapLightning 沿用 MapTRv2 的 6 层 DETR 式解码器架构（50 个实例查询，每个元素 20 个点查询），每层先沿实例维度和点维度执行解耦自注意力，但将原本面向 2D BEV 网格的可变形交叉注意力替换为面向 1D 地图 Token 的标准全多头交叉注意力。之所以做出这一替换，既是因为 1D 地图 Token 没有固定的 2D 空间坐标可供局部采样，更因为 Token 数量缩减至千级后，每个查询直接关注全部地图 Token 在算力上已完全可行。

在预测头部分，模型保留迭代坐标精修机制：先由查询预测初始归一化参考点，每层回归分支输出偏移量逐步修正坐标，分类分支预测元素类别，但这些参考点仅用于坐标回归，不再参与特征采样。由于映射器和解码器全部由标准注意力和 MLP 构成，所有注意力层均可直接调用 FlashAttention 实现显存随序列长度线性扩展；推理时配合缓存历史帧图像特征（每步仅编码当前帧），最终在精度大幅领先的同时跑出比稠密 BEV 更高的帧率。

### 损失函数 / 训练策略
在线建图任务主要遵循 MapTRv2 的训练配置，保留分类、点坐标和方向三项主监督损失（权重分别为 2、5、0.005）以及一对多匹配辅助分支（额外 300 个实例查询，真值重复 6 次），对全部 6 层解码器输出施加监督。由于模型不预测深度且不构建 BEV 网格，直接移除了 MapTRv2 中的深度估计、BEV 分割与透视视图分割三项辅助损失。训练使用 AdamW（权重衰减 0.01，初始学习率 $6 \times 10^{-4}$ 配合余弦退火），在 8 张 RTX 3090 上以单卡 batch size 4 在 nuScenes 训练 24 epoch（相邻帧间隔 0.5 s）、在 Argoverse 2 训练 6 epoch（相邻帧间隔 0.4 s）。用于 3D 目标检测时则遵循 BEVFormer v2 流程（输入 $256 \times 704$，仅用过去 4 帧和可学习查询，学习率 $4 \times 10^{-4}$，训练 24 epoch）。

## 实验关键数据

### 主实验
为避免原划分高达 79.4%（nuScenes）和 45.0%（Argoverse 2）的训练-验证地理重叠，主实验默认采用地理泄露极低的 Near-Extrapolation 划分（$60\text{m} \times 30\text{m}$ 范围，nuScenes 重叠 0.9%、Argoverse 2 重叠 0%），推理速度统一在单张 RTX 3090 上测定。

| 任务 / 骨干网络 | 方法 | nuScenes mAP / 指标 | Argoverse 2 mAP | FPS (nuScenes) | 备注 |
|---|---|---|---|---|---|
| 在线建图 (ResNet-50) | MapTRv2 | 26.7 | 53.1 | 14.1 | 20.0k BEV Token，1080.6 MiB |
| 在线建图 (ResNet-50) | MapTracker | 27.5 | 52.7 | 13.0 | 5.0k BEV Token |
| 在线建图 (ResNet-50) | AugMapNet | 27.5 | 52.1 | 11.2 | 5.0k BEV Token |
| 在线建图 (ResNet-50) | Ours (cross-attn) | 26.4 | 56.5 | 18.8 | 1.2k 地图 Token |
| 在线建图 (ResNet-50) | **Ours (self-attn)** | **35.3** (+7.8) | **63.3** (+10.2) | **18.9** | 1.2k Token，652.7 MiB |
| 实时建图 (MobileNetV3-L) | MapTRv2 | 20.5 | 43.7 | 23.3 | 811.3 MiB |
| 实时建图 (MobileNetV3-L) | **Ours (self-attn)** | **30.6** (+10.1) | **59.9** (+16.2) | **40.2** (1.73x) | 383.4 MiB (-53% 显存) |
| 实时建图 (ResNet-18) | **Ours (self-attn)** | **30.3** (+7.3) | **58.2** (+11.5) | **43.0** | 对比 MapTRv2 (23.0 / 46.7, 24.2 FPS) |
| 不确定性建图 + 轨迹预测 | MapTRv2 + HiVT | 18.0 mAP / 0.435 minADE | — | — | minFDE 0.958, MR 0.1274 |
| 不确定性建图 + 轨迹预测 | **Ours (self-attn) + HiVT** | **32.4 mAP** / **0.406 minADE** | — | — | minFDE **0.914**, MR **0.1167** |
| 3D 目标检测 (原划分, R50) | BEVFormer v2 / STUR3D | 0.529 / 0.550 NDS | — | 8.1 / — | mAP 0.423 / 0.448 |
| 3D 目标检测 (原划分, R50) | **Ours (self-attn)** | **0.555 NDS / 0.460 mAP** | — | **26.9** (3.3x vs BEVFormer v2) | 五项误差指标全面最优 |

### 消融实验
在单帧（$T=1$，ResNet-50）下对比聚合机制，以及在默认多帧设置（nuScenes Near-Extrapolation，ResNet-50）下消融 Token 数量、映射器深度与时间步长度：

| 消融维度 | 配置 | AP_div | AP_ped | AP_bound | mAP | 说明 |
|---|---|---|---|---|---|---|
| 单帧聚合 ($T=1$) | Dense BEV Projection (20.0k) | — | — | — | 26.7 | Argo2 53.1，14.1 FPS |
| 单帧聚合 ($T=1$) | Ours cross-attn (0.3k) | — | — | — | 25.5 | Argo2 52.6，19.1 FPS，低于 BEV 基线 |
| 单帧聚合 ($T=1$) | **Ours self-attn (0.3k)** | — | — | — | **30.1** | Argo2 **58.3**，19.2 FPS，Token 少 66.7x |
| 地图 Token 数量 ($L=4, T=4$) | 0.9k tokens | 26.5 | 39.2 | 34.1 | 33.3 | 表达容量不足 |
| 地图 Token 数量 ($L=4, T=4$) | **1.2k tokens** | **28.3** | **41.0** | **36.7** | **35.3** | 最佳配置 |
| 地图 Token 数量 ($L=4, T=4$) | 1.5k tokens | 27.8 | 40.7 | 36.1 | 34.9 | Token 冗余导致轻微下降 |
| 映射器层数 (1.2k, $T=4$) | 3 layers | 26.8 | 39.8 | 34.8 | 33.8 | 交互深度不足 |
| 映射器层数 (1.2k, $T=4$) | **4 layers** | **28.3** | **41.0** | **36.7** | **35.3** | 最佳深度 |
| 映射器层数 (1.2k, $T=4$) | 5 layers | 27.5 | 40.9 | 35.8 | 34.7 | 深层注意力趋于冗余 |
| 时间步数 ($L=4$, 0.3k/帧) | 1 / 2 / **4** / 6 timesteps | 23.1 / 26.9 / **28.3** / 27.1 | 35.1 / 38.3 / **41.0** / 39.4 | 32.2 / 33.5 / **36.7** / 34.6 | 30.1 / 32.9 / **35.3** / 33.7 | 6 帧过长引入噪声与当前帧稀释 |

### 关键发现
- **自注意力对跨视角压缩具有决定性作用**：在相同 Token 预算与几乎相同的推理速度下（18.9 vs. 18.8 FPS），单向交叉注意力在单帧设置下甚至弱于稠密 BEV（nuScenes -1.2 mAP），在多帧下也落后自注意力 8.9 mAP（nuScenes）和 6.8 mAP（Argoverse 2），证明图像 Token 间的联合上下文精炼是高质量压缩的核心。
- **地理泛化提升远大于记忆提升**：在几乎无地理泄露的 Near-Extrapolation 划分上，MapLightning 领先此前最优方法 +7.8 mAP（nuScenes）和 +10.2 mAP（Argoverse 2）；在 StreamMapNet 划分上领先 MapTracker +5.5/+5.9 mAP（60m/100m 范围）；而在高重叠原划分上领先幅度收窄至 +1.6/+1.1 mAP，说明其优势主要来自更强的真实几何泛化能力而非死记硬背静态区域。
- **对外参扰动完全免疫且延迟主要受限于图像主干**：施加不同强度的高斯旋转和平移外参噪声时，MapTRv2 在 nuScenes 上从 26.7 mAP 暴跌至 12.8（旋转）和 7.5（平移），而 MapLightning 始终稳定在 35.3 mAP。分模块耗时分析显示，MapLightning 将映射器+解码器耗时从 MapTRv2 的 28.5 ms 压降至 10.6 ms、显存从 489.7 MiB 压降至 61.8 MiB，因此换用轻量主干（MobileNetV3-Large / ResNet-18）时加速收益尤为显著。
- **不确定性估计退化更小并惠及下游规划**：在 Near-Extrapolation 划分上引入不确定性头会导致所有基线大幅掉点（MapTRv2 -8.7 mAP、StreamMapNet -15.2 mAP），但 MapLightning 仅下降 2.9 mAP，且生成的更紧凑不确定性地图直接把下游 HiVT 轨迹预测的 minADE、minFDE 和 MR 全部刷新。

## 亮点与洞察
- **用 1D 潜变量打破「自动驾驶必须建 2D BEV 网格」的思维定式**：作者从「地图元素仅占感知范围 2.65%–4.27%」这一简单统计出发，指出 BEV 网格只是历史惯性而非稀疏矢量化任务的必需品；改用 1D 地图 Token 不仅砍掉 16.7 倍中间 Token，还顺带解锁了全交叉注意力与 FlashAttention 硬件加速。
- **清晰区分了压缩阶段与解码阶段的注意力选择**：本文最让人「啊哈」的洞察在于把「图像→场景表示」和「场景表示→输出槽」分开看——前者需要自注意力让图像 Token 互相比对并沿车道/斑马线聚焦，后者才适合用交叉注意力让查询从固定表示中只读提取。这一原则可直接迁移到多视角 3D 检测、具身导航和机器人多相机策略学习中。
- **无外参设计的工程实用价值**：不依赖显式相机外参和深度估计不仅简化了训练损失（删掉三项辅助分割/深度任务），更解决了量产车长期颠簸导致标定漂移的顽疾，为无标定或弱标定多相机感知提供了清晰范式。

## 局限与展望
- **与既有 BEV 端到端框架的兼容性不足**：作者坦承，像 UniAD（MapFormer / OccFormer）这类依赖显式 2D BEV 空间网格的端到端驾驶框架无法零成本直接接入 1D 地图 Token，需要为稠密占据或基于网格的规划头设计专门的适配层。
- **固定 Token 预算与跨车型相机布局泛化**：当前地图 Token 数量按固定公式 $K = \gamma CT$ 设定，无法随场景复杂度动态调整；此外，由于相机几何完全编码在可学习嵌入 $E^{cam}_c$ 中，若部署到不同相机数量、安装位置或焦距的新车型，模型无法像几何投影方法那样靠替换标定矩阵实现零样本迁移，需要重新微调或引入条件化相机编码。
- **改进方向**：结合动态 Token 选择/剪枝机制根据路口复杂程度自适应分配 Token 预算；探索在保持对噪声鲁棒的前提下，将相机几何先验作为软条件（而非硬投影）注入，以兼顾抗扰动与跨车型泛化。

## 相关工作与启发
- **vs MapTRv2 / MapTracker / AugMapNet**：它们均在稠密 2D BEV 网格上做投影并用可变形注意力解码，依赖相机外参与深度估计；本文用 1D 地图 Token + 自注意力映射器 + 全交叉注意力取代整套 BEV 管线，在无地理泄露划分上精度领先 7.8–10.2 mAP 且速度更快、对外参噪声免疫，代价是难以直接复用依赖 2D BEV 结构的下游稠密头。
- **vs SparseMeXt**：同样试图去除在线建图中的稠密 BEV，但 SparseMeXt 取消中间场景表示、直接从图像特征解码，在同等设置下精度弱于 MapTRv2；本文保留紧凑的 1D 地图 Token 作为中间瓶颈并通过自注意力联合精炼，证明「去掉稠密网格」不等于「去掉中间表示」。
- **vs Perceiver / Q-Former**：两者都用可学习潜变量压缩高维输入，但采用单向交叉注意力使输入 Token 保持静态；本文通过系统消融证明在多视角几何建图任务中，拼接后执行全自注意力以激活图像间交互能带来近 9 mAP 的决定性提升。

## 评分
- 新颖性: ⭐⭐⭐⭐⭐ 以极简的「1D 地图 Token + 自注意力映射器」重构在线矢量化建图范式，动机锋利且直击 BEV 稀疏性痛点。
- 实验充分度: ⭐⭐⭐⭐⭐ 覆盖两大数据集三种划分、多款实时主干、不确定性与下游轨迹预测、3D 检测及外参鲁棒性测试，消融与耗时拆解详实。
- 写作质量: ⭐⭐⭐⭐⭐ 逻辑清晰、对比克制，自注意力与交叉注意力的机制差异配以可视化和对照表，一目了然。
- 价值: ⭐⭐⭐⭐⭐ 兼具高精度、40+ FPS 实时性、低显存与外参噪声免疫特性，对工业界无图自动驾驶和通用多视角 3D 感知均有很高参考价值。

<!-- RELATED:START -->

<div class="related-papers" markdown="1">

## 相关论文

- [\[CVPR 2025\] MapGCLR: Geospatial Contrastive Learning of Representations for Online Vectorized HD Map Construction](../../CVPR2025/autonomous_driving/mapgclr_geospatial_contrastive_learning_of_representations_for_online_vectorized.md)
- [\[ECCV 2024\] Stream Query Denoising for Vectorized HD-Map Construction](../../ECCV2024/autonomous_driving/stream_query_denoising_for_vectorized_hd-map_construction.md)
- [\[NeurIPS 2025\] SDTagNet: Leveraging Text-Annotated Navigation Maps for Online HD Map Construction](../../NeurIPS2025/autonomous_driving/sdtagnet_leveraging_text-annotated_navigation_maps_for_online_hd_map_constructio.md)
- [\[ICLR 2026\] Stability under Scrutiny: Benchmarking Representation Paradigms for Online HD Map Construction](../../ICLR2026/autonomous_driving/stability_under_scrutiny_benchmarking_representation_paradigms_for_online_hd_map.md)
- [\[CVPR 2026\] AMap: Distilling Future Priors for Ahead-Aware Online HD Map Construction](../../CVPR2026/autonomous_driving/amap_distilling_future_priors_for_ahead-aware_online_hd_map_construction.md)

</div>

<!-- RELATED:END -->
