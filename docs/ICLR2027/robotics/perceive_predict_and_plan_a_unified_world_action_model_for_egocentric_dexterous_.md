---
title: >-
  [论文解读] Perceive, Predict, and Plan: A Unified World Action Model for Egocentric Dexterous Manipulation
description: >-
  [ICLR 2027][机器人][世界动作模型] 提出统一世界动作模型 P3-WAM，基于预训练视频扩散 Transformer 与混合 Transformer 动作专家，通过随机模态可见性训练将 3D 手部与相机重建（Perceive）、动作条件视频预测（Predict）和目标导向联合规划（Plan）纳入同一模型，在四个第一人称操作数据集上全面超越专用基线并支持向真实灵巧手机器人迁移。
tags:
  - "ICLR 2027"
  - "机器人"
  - "世界动作模型"
  - "第一人称灵巧操作"
  - "Transformer"
  - "3D 手部重建"
  - "动作条件视频预测"
---

[![在线阅读](https://img.shields.io/badge/%E5%9C%A8%E7%BA%BF%E9%98%85%E8%AF%BB-papernotes.org-1f6feb?style=flat-square&logo=readthedocs&logoColor=white)](https://papernotes.org/ICLR2027/robotics/perceive_predict_and_plan_a_unified_world_action_model_for_egocentric_dexterous_/)  
📖 在 [papernotes.org](https://papernotes.org/ICLR2027/robotics/perceive_predict_and_plan_a_unified_world_action_model_for_egocentric_dexterous_/) 阅读本文：支持目录导航、公式/图表渲染与全站搜索。

# Perceive, Predict, and Plan: A Unified World Action Model for Egocentric Dexterous Manipulation

**会议**: ICLR 2027  
**arXiv**: [2610.22363](https://arxiv.org/abs/2610.22363)  
**OpenReview**: [https://openreview.net/forum?id=ZuDltyeOOs](https://openreview.net/forum?id=ZuDltyeOOs)  
**论文**: [Project Page](https://p3-wam.pages.dev/)  
**领域**: 机器人  
**关键词**: 世界动作模型, 第一人称灵巧操作, 混合 Transformer, 3D 手部重建, 动作条件视频预测  
**网页版**: [https://papernotes.org/ICLR2027/robotics/perceive_predict_and_plan_a_unified_world_action_model_for_egocentric_dexterous_/](https://papernotes.org/ICLR2027/robotics/perceive_predict_and_plan_a_unified_world_action_model_for_egocentric_dexterous_/)  

## 一句话总结
提出统一世界动作模型 P3-WAM，基于预训练视频扩散 Transformer 与混合 Transformer 动作专家，通过随机模态可见性训练将 3D 手部与相机重建（Perceive）、动作条件视频预测（Predict）和目标导向联合规划（Plan）纳入同一模型，在四个第一人称操作数据集上全面超越专用基线并支持向真实灵巧手机器人迁移。

## 研究背景与动机
第一人称灵巧操作要求具身智能体回答三个紧密相连的问题：观测到的交互中发生了什么、执行指定动作后世界会如何变化，以及为了达成目标应当采取什么动作序列。然而现有第一人称操作研究沿着三条基本割裂的路线演化：3D 交互重建方法（如 HaMeR、Dyn-HaMR、HaWoR）专注于从视频中恢复手部关节姿态与全局相机轨迹；动作条件世界模型（如 EgoSim、Hand2World、DreamDojo）在给定动作轨迹下预测未来画面；世界动作模型（如 DreamZero、LingBot-VA）尝试联合生成动作与视频用于控制，但大多缺失显式的 3D 交互重建能力或只在部分任务上耦合。

这种割裂的核心矛盾在于：感知、预测与规划本质上共享对「手部-物体-视角交互动力学」的同一套知识——仅做单帧或纯视频重建容易在遮挡与单目尺度模糊下出现丢手、左右手混淆与位置漂移；仅做视频预测或规划缺乏结构化 3D 动作约束，容易在长程操作中产生手物形变、身份漂移和空间布局误差累积。因此，作者希望把 3D 交互重建、动作条件未来预测与目标引导联合规划闭环到同一个生成式底座里，让三项能力在共享表征下互相强化。

本文的切入点是充分利用大规模预训练视频扩散 Transformer（Wan2.2-Fun-A14B-Control）的视觉与运动先验，将双手 MANO 姿态与相机位姿编码为紧凑动作 token，并引入与视频流共享基座权重的动作专家进行双向注意力交互。**核心 idea：通过混合 Transformer（MoT）架构与整段/逐帧随机模态可见性掩码，在单一模型中统一训练 Perceive、Predict 与 Plan 三种模式，同时支持用视觉子目标约束长程操作的空间布局。**

## 方法详解

### 整体框架
P3-WAM 将第一人称操作表示为对齐的 RGB 视频序列与 3D 动作序列（每帧包含左右手 MANO 姿态参数与相对首帧的相机位姿），始终给定文本指令和首帧图像，规划模式下还可选给定终止视觉目标图。模型以预训练 Wan2.2-Fun-A14B-Control 为底座，利用冻结的 Wan2.1 VAE 编码视频与 2D 渲染手部骨架控制信号，利用 Plücker 射线图注入相对相机运动，同时通过冻结的动作自编码器把 3D 手部与相机状态压缩成每帧 3 个紧凑 token 送入耦合的混合 Transformer 中与视频 token 双向交互。训练时通过随机模态可见性掩码切换「给视频预测动作」「给动作预测视频」「两者同时生成」三种完整或时间混合状态；推理时 Perceive 只需一次前向即可输出整段 3D 轨迹，Predict 与 Plan 通过 50 步流匹配去噪生成视频并在最终步解码出同步的 3D 动作序列，长程任务则借助图像生成器产生的阶段性视觉子目标分窗规划。

```mermaid
%%{init: {'flowchart': {'rankSpacing': 24, 'nodeSpacing': 28, 'padding': 6, 'wrappingWidth': 400}}}%%
flowchart TD
    IN["首帧 + 文本指令 + 可选视觉目标<br/>及可见模态的视频 / 3D 动作"] --> VIS["随机模态可见性掩码<br/>整段或逐帧切换 Perceive / Predict / Plan"]
    VIS --> CTRL["双通路动作条件注入<br/>2D 渲染手部骨架 + Plücker 相机射线<br/>+ 冻结动作编解码器紧凑 Token"]
    CTRL --> MOT["共享基座混合 Transformer<br/>RGB 专家 + LoRA 动作专家双向联合注意力"]
    MOT -->|流匹配迭代去噪| VOUT["未来 RGB 视频<br/>Wan2.1 VAE 解码"]
    MOT -->|单步前向查询预测| AOUT["3D 双手 MANO + 相机轨迹<br/>动作解码器 & 可微 MANO 层"]
    AOUT -->|可选长程子目标分窗| ROB["多窗规划 / 灵巧手机器人重定向执行"]
```

### 关键设计

**1. 随机模态可见性掩码：用统一输入构造打通 Perceive、Predict 与 Plan**

为了不借助多套独立网络就让同一模型习得感知、预测与规划三种能力，作者在潜在帧维度上定义视频、手部与相机三元组可见性掩码，分别对应 Perceive `(1, 0, 0)`、Predict `(0, 1, 1)` 与 Plan `(0, 0, 0)`，训练时按 20%、50%、30% 的期望比例采样。关键在于采样粒度：50% 的样本整段使用同一模式以对齐测试时的完整任务，另 50% 在每个潜在时间位置独立采样模式，迫使模型处理部分观测的时间混合交互。

对可见的视频潜变量，模型保持其无噪干净状态并赋零噪声时间步嵌入（首帧与给定目标帧始终标记为可见），只对不可见视频帧加噪并用流匹配监督；对不可见的动作，由于动作分支不走迭代去噪而是单步前向直接预测，作者不注入高斯噪声，而是用带角色（相机/左手/右手）与帧位置编码的可学习查询 token 替换，同时用相同掩码门控空间控制通路。这种构造让三种任务共享完全一致的序列接口与反向传播通路，使动作重建梯度与视频生成梯度在同一骨干上互补。

**2. 双通路动作条件注入：空间对齐控制与紧凑动作 token 协同**

仅靠紧凑隐向量难以把细粒度手指像素位置与视角几何精准对齐到高维视频特征上，而仅靠渲染骨架图又丢失了精确的 3D 尺度、相机内参和双向动作读出能力。P3-WAM 因此将观测动作拆成两条互补路径输入：在空间控制路径上，将对齐的手部轨迹渲染为 2D 骨架视频并经同一 Wan2.1 VAE 编码后与噪声 RGB 潜变量拼接，同时把所有相机位姿统一到首帧坐标系并结合内参构造逐像素 Plücker 射线图，经时间打包和轻量卷积适配器加到联合 patch 嵌入上。

在语义/状态路径上，作者预先训练一个确定性残差 MLP 动作自编码器（宽 512、3 层残差块，联合训练时冻结），用共享手部编码器编码每只手的 21 关节观测、用独立相机编码器编码旋转/平移/视场角，将每帧压缩为 3 个 64 维 token（相机、左手、右手）拼到视频 token 序列之后。验证集上该编解码器的相机空间关节重建误差仅 0.868–2.600 mm、图像平面误差 0.323–0.882 px，为后续扩散模型提供了几乎无损的紧凑 3D 接口。

**3. 共享基座混合 Transformer：以轻量 LoRA 动作专家保留视频先验并实现双向交互**

直接为动作分支复制完整 14B 参数量的独立 Transformer 成本过高，且容易破坏预训练视频模型的运动先验；反过来完全共享参数又难以适配连续 3D 几何与像素潜变量的分布差异。P3-WAM 在 Wan2.2 的高噪与低噪两个扩散专家内部采用混合 Transformer（MoT）拆分：RGB 与动作两支路共享自注意力的 Q/K/V、输出投影及两层 FFN 基座权重，动作支路在此基础上仅对这 6 个投影以及文本交叉注意力的 Q 和输出投影叠加秩 $r=128, \alpha=128$ 的 LoRA 更新，并拥有独立的归一化与自适应调制参数。

在每个 Transformer 块内，视频和动作查询都对拼接后的双模态键值对做联合自注意力：

$$\operatorname{Attn}(Q_m, K, V) = \operatorname{softmax}\!\left(\frac{Q_m [K_v; K_a]^{\top}}{\sqrt{d}}\right)[V_v; V_a], \quad m \in \{v, a\}$$

动作 token 的旋转位置编码（RoPE）采用对齐到视频潜在帧率的分数时间 $(t-1)/4$ 与空间网格中心坐标，使其在时间上与视频帧紧密锚定。训练时共享基座权重与动作 LoRA 同步优化，既最大化复用视频生成先验，又实现了视频特征向 3D 姿态预测、以及 3D 动作状态向未来视频生成的双向耦合。

**4. 单步 MANO-相机联合解码与视觉子目标长程规划**

不同于视频分支需要 50 步迭代去噪，动作分支在任意前向步中都直接通过可学习查询 token 一次性回归整段轨迹：对每只手预测全局与局部关节旋转、序列级共享形状参数、相机空间手腕根位置以及手部存在概率，再经固定可微 MANO 层还原相机空间 21 关节 3D 坐标（冻结动作解码器另输出逐关节可见概率用于存在判定），相机分支则输出相对首帧的旋转、平移与水平/垂直视场角。在 Plan 模式下，模型取最后一步去噪时的动作预测与生成视频配对，两者在 EgoDex 上的重投影一致性误差仅 4.79 mm（手腕相对 2.31 mm）。

针对纯语言指令难以精确描述物体间距与多步空间排布的问题，P3-WAM 将终止视觉目标图固定为末端可见视频潜变量，并在长程多步骤任务中借助外部图像生成器预先给出各阶段的视觉子目标图，分窗生成起始图到子目标图之间的视频与 3D 手部轨迹。相比无目标图自回归滚动容易累积摆放偏差，分窗视觉子目标能够把每个阶段的物体空间关系牢牢锚定在预定结构上。

### 损失函数 / 训练策略
总训练目标将仅作用于不可见视频潜变量的流匹配速度预测损失与全模式监督的 3D 动作损失相加：

$$\mathcal{L} = \mathcal{L}_{\mathrm{video}} + \mathcal{L}_{\mathrm{param}} + \mathcal{L}_{\mathrm{spatial}} + \mathcal{L}_{\mathrm{temporal}} + \mathcal{L}_{\mathrm{presence}} + \mathcal{L}_{\mathrm{camera}}$$

其中 $\mathcal{L}_{\mathrm{video}}$ 仅在不可见视频位置计算带权流匹配均方误差；动作侧 $\mathcal{L}_{\mathrm{param}}$ 用旋转测地距离和平滑 $L_1$ 监督 MANO 旋转与形状，$\mathcal{L}_{\mathrm{spatial}}$ 同时约束 3D 相机空间关节位置与内参投影后的归一化 2D 坐标，$\mathcal{L}_{\mathrm{temporal}}$ 跨多时间尺度约束局部关节运动、手腕位移与加速度，$\mathcal{L}_{\mathrm{presence}}$ 用二元交叉熵监督手部存在性，$\mathcal{L}_{\mathrm{camera}}$ 监督相机旋转矩阵、平移与视场角。

模型在 EgoDex、EgoLive 与 ARCTIC 训练集上以 $848 \times 480$ 分辨率、81 帧 16 fps 视频片段训练（带视场角数据增强），采用 AdamW（学习率 $10^{-5}$、200 步 warmup、权重衰减 0.01、全局 batch 16、EMA 0.999），总算力约 7,200 GPU 小时（前置动作编解码器训练约 110 H100 GPU 小时）。推理时 Perceive 单步前向；Predict 与 Plan 均采用 50 步采样，高/低噪专家切换边界 $\tau=0.9$，文本引导强度分别设为 6 和 2。

## 实验关键数据

### 主实验

**表 1：Perceive 模式（存在感知 3D 手部重建）与 Predict 模式（动作条件视频预测）四数据集宏平均结果**

| 任务与指标 | 本文 (P3-WAM) | 最强基线 | 基线名称 | 提升 |
|---|---|---|---|---|
| Perceive: MPJPE-p (mm) ↓ | **63.05** | 145.34 | HaMeR | -56.6% |
| Perceive: RR-MPJPE-p (mm) ↓ | **22.54** | 45.25 | Dyn-HaMR | -50.2% |
| Perceive: PA-MPJPE-p (mm) ↓ | **11.79** | 16.75 | HaMeR | -29.6% |
| Perceive: Hand F1 (%) ↑ | **99.16** | 91.78 | HaMeR | +7.38 pt |
| Predict 全图: PSNR (dB) ↑ | **19.020** | 15.927 | Wan2.2-Fun-Control | +3.093 |
| Predict 全图: SSIM ↑ | **0.6547** | 0.5950 | Wan2.2-Fun-Control | +0.0597 |
| Predict 全图: LPIPS ↓ | **0.3891** | 0.4720 | Wan2.2-Fun-Control | -0.0829 |
| Predict 全图: FVD ↓ | **621.73** | 1217.56 | Wan2.2-Fun-Control | -595.83 |
| Predict 手部区域: LPIPS ↓ | **0.4099** | 0.4851 | Wan2.2-Fun-Control | -0.0752 |
| Predict 手部区域: Hand IoU ↑ | **0.6709** | 0.6178 | Wan2.2-Fun-Control | +0.0531 |

**表 2：Plan 模式（目标导向操作视频规划）VLM 盲评对比（188 段视频 / 17 类任务，1–5 分）**

| 方法 | 视觉目标 | 动作过程 ↑ | 指令遵循 ↑ | 物理交互 ↑ | 时序/身份一致 ↑ | 目标过渡 ↑ |
|---|---|---|---|---|---|---|
| Cosmos 3-Nano | ✓ | 2.279 | 2.703 | 3.190 | 2.852 | 2.080 |
| Cosmos 3-Nano | ✗ | 2.725 | 2.817 | 4.146 | **4.684** | 2.732 |
| Wan2.2 I2V-A14B | ✓ | 2.647 | 2.847 | 3.251 | 2.741 | 2.273 |
| Wan2.2 I2V-A14B | ✗ | 3.120 | 3.119 | 4.119 | 4.406 | 3.178 |
| **P3-WAM (Ours)** | **✓** | **3.591** | **3.739** | **4.350** | 4.651 | **3.841** |

### 消融实验

**表 3：统一训练 vs 单模式训练（相同 5,000 步与初始化下的四数据集宏平均及 Plan 评分）**

| 配置 | Perceive MPJPE (mm) ↓ | Perceive RR-MPJPE ↓ | Predict PSNR ↑ | Predict FVD ↓ | Plan 动作过程 (VLM/人工) ↑ | Plan 目标过渡 (VLM/人工) ↑ |
|---|---|---|---|---|---|---|
| 单模式训练 | 113.537 | 30.932 | 17.356 | 1105.95 | 1.88 / 2.23 | 1.98 / 1.72 |
| **统一训练** | **86.898** (-23.5%) | **26.531** (-14.2%) | **18.138** | **1009.84** | **2.89 / 3.12** | **3.29 / 3.55** |

### 关键发现
- **三模态互相强化而非负迁移**：在相同总优化步数下，统一训练分配给任意单一完整模式的直接曝光更少，却在 Perceive（MPJPE 降 23.46%，RR-MPJPE 降 14.23%）、Predict（PSNR 涨 0.782 dB，FVD 降 96.11）与 Plan（VLM 与人工评分五维度全部显著提升，95% Bootstrap 置信区间均严格大于 0）上全面超越单模式训练，说明学到的交互动力学表征高度共享。
- **底座公平对比验证框架本身有效**：为了排除 Wan2.2 与 EgoSim 所用 Wan2.1 底座的代差，作者在相同 Wan2.1-Fun-Control 底座和训练设定下重训 P3-WAM，四数据集平均 PSNR 仍达 18.020 dB、LPIPS 0.4251，显著高于 EgoSim 的 15.384 dB 与 0.4974。
- **零样本跨数据集与真机可迁移性**：HOT3D 未进入训练集，但 P3-WAM 在 HOT3D 上的 Predict（PSNR 15.912 vs Wan2.2-Fun-Control 12.521，FVD 761.35 vs 1458.29）与存在感知 Perceive（MPJPE-p 132.09 vs HaMeR 202.02，Hand F1 98.10% vs 84.78%）均大幅领先。在真机测试中，遵循 Do as I Do 范式将 Plan 生成的人手轨迹经场景重建与重定向直接开环部署到物理灵巧手，成功复现了两项真实操作任务。
- **动作引导敏感性与视频-动作自洽性**：动作条件引导系数 $\gamma$ 从 0 提到 1 使全图 PSNR 从 20.644 跃升至 25.327 dB，额外放大到 $\gamma=1.5$ 可小幅提升手部区域 PSNR（+0.175 dB）但略降全图保真度。用 Perceive 反解 Plan 生成的视频，重建手部与 Plan 直接输出的动作轨迹在相机空间仅相差 4.79–4.99 mm，证明双模态输出高度同步。

## 亮点与洞察
- **用「单步查询预测 + 流匹配去噪」解耦动作与视频生成范式**：视频需要高维多步扩散去噪，而低维结构化 3D 手部/相机轨迹若同样走扩散会引入采样漂移与对齐延迟。P3-WAM 在同一耦合 Transformer 中让视频走流匹配、动作走可学习查询单步前向回归，既简化了 Perceive 单步推理，又让 Plan 在每个去噪步都能实时交换清晰的结构化 3D 约束。
- **整段 + 逐帧混合的随机可见性掩码**：相比只在三个固定模式间切换，加入 50% 概率的逐时间步独立模式采样使模型自然学会处理部分遮挡、半程观测与状态补全，也是统一训练以更少单模式步数反而超越单模式基线的关键。
- **视觉子目标桥接语义指令与几何精度**：纯语言指令往往无法规定精确的间距、朝向或中间摆放结构，直接把图像生成器产出的阶段目标图作为末端无噪潜变量锁定，为现有视频世界模型提供了一种即插即用的长程空间锚定思路，可迁移至双臂装配、桌面整理等多阶段具身规划任务。

## 局限与展望
- **单目全局 3D 深度固有模糊**：作者指出仅凭单目 RGB 恢复全局手部绝对位置仍存在尺度与深度歧义（尤其在未见过的 HOT3D 域上无惩罚 MPJPE 达 84.54 mm，高于 HaMeR 的 71.22 mm），未来引入深度或触觉传感约束有望进一步压低全局误差。
- **真机部署仍为开环回放**：当前真实机器人实验仅展示两个示例，且依赖「生成视频 → 场景物体重建 → 运动重定向 → 开环执行」管线，尚未接入在线闭环视觉/力觉纠偏，面对物理接触扰动和长程误差累积的鲁棒性仍有待系统量化。
- **推理延迟与视觉子目标质量依赖**：每次规划窗口需执行 14B 级双专家模型 50 步去噪，实时控制开销大；且长程任务高度依赖外部图像生成器提供的中间子目标图，若子目标本身物理不可达，规划质量会受限。结合蒸馏/少步采样或隐式未来表征（如 Fast-WAM 思路）加速推理是值得探索的方向。

## 相关工作与启发
- **vs HaMeR / Dyn-HaMR（专用手部重建）**：它们分别依赖单帧 Transformer 或 SLAM 后优化，在遮挡与快速运动下易丢手或左右手混淆；P3-WAM 利用预训练视频扩散先验与整段上下文以及联合预测/规划训练，显著提升可见性 F1（99.16%）与存在感知精度，但模型体量与推理成本远高于轻量单帧估计器。
- **vs EgoSim / DreamDojo / Hand2World（动作条件世界模型）**：EgoSim 依赖显式可更新 3D 场景与关键点，DreamDojo 学习无显式 3D 几何的隐动作，Hand2World 容易把背景拉向 ARCTIC 域；P3-WAM 通过 2D 渲染骨架 + Plücker 相机射线 + 3D MANO token 的双通路融合，在全图与手部区域指标上均大幅胜出，且具备反向感知与自主规划能力。
- **vs DreamZero / Aether（统一世界动作模型）**：DreamZero 侧重端到端机器人控制联合流匹配、不含第一人称 3D 手部重建；Aether 统一了 4D 重建与相机规划但未面向双灵巧手精细关节交互。P3-WAM 将三合一范式精准落地到第一人称双手灵巧操作，并在同一套 3D MANO-相机动作接口上验证了三任务正向互促。

## 评分
- 新颖性: ⭐⭐⭐⭐☆ 将混合 Transformer、双通路 3D 动作注入与随机时空可见性结合，在第一人称灵巧操作中优雅闭环感知-预测-规划，整体范式清晰完整。
- 实验充分度: ⭐⭐⭐⭐⭐ 横跨四个主流第一人称数据集（含零样本 HOT3D），涵盖单模式对比、同底座公平对比、人工与 VLM 双重盲评、动作自洽性检验及真机演示。
- 写作质量: ⭐⭐⭐⭐☆ 问题动机、模块设计与附录评测协议交代得非常细致透明，数据自洽度高。
- 价值: ⭐⭐⭐⭐⭐ 证明了统一训练对感知、预测、规划三者的正向协同效应，为人手视频预训练向灵巧手机器人策略迁移提供了强有力的统一底座思路。

<!-- RELATED:START -->

<div class="related-papers" markdown="1">

## 相关论文

- [\[ICLR 2027\] FlowWAM: Optical Flow as a Unified Action Representation for World Action Models](flowwam_optical_flow_as_a_unified_action_representation_for_world_action_models.md)
- [\[ICLR 2027\] World Action Modeling with Progressive Visual Planning](world_action_modeling_with_progressive_visual_planning.md)
- [\[CVPR 2026\] Motus: A Unified Latent Action World Model](../../CVPR2026/robotics/motus_a_unified_latent_action_world_model.md)
- [\[ICLR 2027\] Video Prediction Policy 2: Predict Better, Act Better](video_prediction_policy_2_predict_better_act_better.md)
- [\[ICLR 2027\] CogWAM: Aligning Semantic Cognition with World Action Modeling via Event-Driven Interfaces](cogwam_aligning_semantic_cognition_with_world_action_modeling_via_event-driven_i.md)

</div>

<!-- RELATED:END -->
