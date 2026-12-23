---
title: >-
  [论文解读] GeoWAM: Visual Geometry World Action Models for Autonomous Driving
description: >-
  [ICLR 2027][自动驾驶][世界动作模型] GeoWAM 将自动驾驶世界动作模型的状态空间从像素迁移到显式 3D 度量点云，通过大规模无轨迹标注的未来几何预训练学习时空动态，并以类逆动力学方式将预测的未来几何接入轨迹规划头，在 navhard（39.6 EPDMS）与 nuScenes 零样本规划（0.12% 碰撞率）上全面超越视频与占栅格基线。
tags:
  - "ICLR 2027"
  - "自动驾驶"
  - "世界动作模型"
  - "视觉几何"
  - "端到端规划"
  - "未来点云预测"
  - "几何预训练"
---

[![在线阅读](https://img.shields.io/badge/%E5%9C%A8%E7%BA%BF%E9%98%85%E8%AF%BB-papernotes.org-1f6feb?style=flat-square&logo=readthedocs&logoColor=white)](https://papernotes.org/ICLR2027/autonomous_driving/geowam_visual_geometry_world_action_models_for_autonomous_driving/)  
📖 在 [papernotes.org](https://papernotes.org/ICLR2027/autonomous_driving/geowam_visual_geometry_world_action_models_for_autonomous_driving/) 阅读本文：支持目录导航、公式/图表渲染与全站搜索。

# GeoWAM: Visual Geometry World Action Models for Autonomous Driving

**会议**: ICLR 2027  
**arXiv**: [2608.23486](https://arxiv.org/abs/2608.23486)  
**OpenReview**: [https://openreview.net/forum?id=gIBoM6mOIQ](https://openreview.net/forum?id=gIBoM6mOIQ)  
**论文**: [Project Page](https://yiren-lu.com/project_pages/geowam/)  
**领域**: 自动驾驶  
**关键词**: 世界动作模型, 视觉几何, 端到端规划, 未来点云预测, 几何预训练  
**网页版**: [https://papernotes.org/ICLR2027/autonomous_driving/geowam_visual_geometry_world_action_models_for_autonomous_driving/](https://papernotes.org/ICLR2027/autonomous_driving/geowam_visual_geometry_world_action_models_for_autonomous_driving/)  

## 一句话总结
GeoWAM 将自动驾驶世界动作模型的状态空间从像素迁移到显式 3D 度量点云，通过大规模无轨迹标注的未来几何预训练学习时空动态，并以类逆动力学方式将预测的未来几何接入轨迹规划头，在 navhard（39.6 EPDMS）与 nuScenes 零样本规划（0.12% 碰撞率）上全面超越视频与占栅格基线。

## 研究背景与动机
端到端自动驾驶近年来广泛借助基础模型来学习环境演化与规划策略。视觉-语言-动作（VLA）模型（如 EMMA、DriveVLM、OpenDriveVLA）将视觉语言模型的语义理解迁移到自车轨迹预测，但以动作为中心的目标函数将未来场景动态隐式压入策略表征中，缺乏显式的未来推演。世界动作模型（WAM，如 VaVAM、Epona、DriveVLA-W0、PWM、DriveLaW、EponaV2）通过耦合未来观测预测与轨迹生成来显式建模环境动态，然而绝大多数方法沿用了视频生成世界模型的像素状态空间，把预测未来图像帧作为世界建模接口。

问题在于，像素空间对驾驶动态只是间接表征：它将 3D 几何结构、刚性与非刚性运动与外观纹理、光照和视角变化紧密纠缠在一起，迫使规划模块从 2D 像素预测中艰难反推 3D 空间变换。另一种 3D 路线——占栅格世界模型（如 OccWorld）——虽在 3D 空间推演，但高度依赖昂贵的 3D 占栅格真值标注，难以利用海量无标注驾驶视频扩展。与此同时，视觉几何基础模型（如 DUSt3R、VGGT、DVGT、DVGT-2）已证明前馈式稠密度量点图能够直接刻画 3D 场景结构，但这些模型大多只重建当前已观测帧，尚未把「预测未来 3D 几何演化」与下游规划直接打通。

既然自动驾驶的轨迹规划天然定义在自车 3D 坐标系下，那么以点为基础的稠密 3D 度量几何本身就是比像素更贴合规划的原生状态空间。**核心 idea：用未来 3D 稠密度量点图预测取代未来视频生成作为世界模型的核心预训练任务，先在无轨迹标注的多视角驾驶视频上可扩展地学习时空几何动态，再通过带梯度阻断的类逆动力学动作分支，直接基于预测的未来几何表征推导自车未来轨迹。**

## 方法详解

### 整体框架
GeoWAM 采用「两阶段训练、单向耦合」的架构，将多视角历史图像编码为多层级几何记忆，再依次推演未来 3D 场景几何与未来自车轨迹。第一阶段（视觉几何世界模型预训练）仅依赖多视角图像序列与伪真值点图，训练模型预测未来 $F$ 步的稠密度量点图及未来几何特征；第二阶段（世界动作模型规划微调）接入类逆动力学动作分支，在保留未来几何预测监督的同时联合微调，使动作头以预测的未来几何动态与历史记忆为条件回归自车轨迹。

```mermaid
%%{init: {'flowchart': {'rankSpacing': 24, 'nodeSpacing': 28, 'padding': 6, 'wrappingWidth': 400}}}%%
flowchart TD
    A["历史多视角图像序列<br/>K 帧 × V 视角"] --> B["多层级历史几何记忆<br/>DVGT-2 提取几何与自车 token"]
    B --> C["未来几何解码与双重监督<br/>因果时序自注意力 + 记忆交叉注意力"]
    C -->|稠密点图解码| D["未来 3D 点图与置信度<br/>（MoGe-2 伪真值监督）"]
    C -->|未来几何 latent + stop-grad| E["类逆动力学动作分支<br/>未来自车 token 解码与因果轨迹回归"]
    B --> E
    E --> F["未来自车规划轨迹"]
```

### 关键设计

**1. 多层级历史几何记忆：用视觉几何编码器统一封装空间结构与自车运动上下文**

为了避免从像素直接学 3D 变换的困难，GeoWAM 采用预训练的自动驾驶视觉几何编码器 DVGT-2 处理过去 $K$ 帧、$V$ 个视角的历史图像序列，并保留 $L$ 个不同特征层级的输出。在每个历史时间步和每个特征层级上，编码器同步输出两类表征：刻画场景 3D 空间结构的几何 token，以及编码自车运动上下文的自车 token（ego token）。

模型在每个时间步与层级上将几何 token 和自车 token 沿 token 维度拼接，汇总成完整的多层级历史几何记忆 $\mathcal{Z}_t$。相比单层特征或纯图像 patch 特征，这种多层级记忆既保留了高频局部几何细节，又显式携带了跨帧的自车位姿线索，为后续同时解码稠密未来点图和未来自车状态提供了共享的 3D 语义-几何底座。

**2. 未来几何解码与双重监督：无需轨迹标注即可规模化学习未来 3D 场景演化**

未来几何分支通过一组可学习的几何查询直接推演未来 $F$ 个时间步的 3D 场景。所有查询由同一个共享种子向量出发，分别叠加对应未来时间步的时序编码、相机视角编码以及 2D 空间位置编码。在解码器的每一层中，这些未来几何查询先执行因果时序自注意力（让每个空间位置沿未来 $F$ 步顺序演化），再对投影后的历史几何记忆 $\mathcal{Z}_t$ 做交叉注意力以检索历史上下文，最终得到未来几何隐状态 $\hat{\mathcal{U}}_{t+1:t+F}$。随后，各层级独立的线性投影将隐状态映射回对应特征层级的未来几何特征 $\hat{\mathbf{X}}_{t+k}^{\ell}$，并送入共享几何头解码出每个未来时刻、每个视角下逐像素的 3D 度量点图（位于时刻 $t+k$ 的自车坐标系）及置信度图。

这一分支的监督完全不需要人工 3D 占栅格或轨迹标签，因而可以直接扩展到海量驾驶视频。监督来自两个互补层面：一是在特征空间中，将真实未来图像送入同一编码器作为目标分支，用带梯度停止（stop-gradient）的余弦距离约束预测特征与目标几何 token 对齐；二是在 3D 点图空间中，利用单目度量几何模型 MoGe-2 为未来帧和当前帧生成稠密点图与有效掩码，联合优化欧氏点回归、置信度加权回归与多尺度表面法向一致性。对当前帧同样施加点图监督可以锚定编码器的几何表征，防止其在学习未来预测时发生漂移。

$$\mathcal{L}_{\mathrm{feat}} = \frac{1}{FL}\sum_{k=1}^{F}\sum_{\ell=1}^{L}\left(1 - \cos\!\left(\hat{\mathbf{X}}_{t+k}^{\ell}, \operatorname{sg}\!\left(\bar{\mathbf{X}}_{t+k}^{\ell}\right)\right)\right)$$

**3. 类逆动力学动作分支：以梯度阻断的方式从预测未来几何推导规划轨迹**

在模型学会预测未来 3D 场景演化后，第二阶段引入与未来几何解码器同构的未来位姿解码器与轨迹回归头，构成一条「先预测未来几何状态、再反推实现该演化的自车动作」的类逆动力学通路。具体而言，模型为每个自车 token 槽位引入独立的可学习查询种子，叠加未来时间步编码和视角编码后形成未来自车查询；这些查询在因果时序自注意力之后，同时对历史几何记忆 $\mathcal{Z}_t$ 以及预测的未来几何隐状态 $\hat{\mathcal{U}}_{t+1:t+F}$ 做交叉注意力，生成未来自车 token：

$$\hat{\mathbf{E}}_{t+1:t+F} = \mathcal{D}_{\eta}^{\mathrm{ego}}\!\left(\mathbf{Q}^{\mathrm{ego}}, \mathcal{Z}_t, \operatorname{sg}\!\left(\hat{\mathcal{U}}_{t+1:t+F}\right)\right)$$

这里的 `stop-gradient` 是关键设计：它阻止轨迹回归损失反向传播到未来几何预测分支，既保护了第一阶段预训练获得的通用未来几何推演能力不被单一数据集的轨迹标注破坏，又维持了「未来几何 → 自车动作」的单向条件结构。最后，轨迹解码头将最深层的历史自车 token 与预测的未来自车 token 沿时间维拼接，经过一个因果时序 Transformer 融合历史与预测运动上下文，再由单个可学习轨迹查询交叉注意这些特征并回归出未来自车轨迹。

### 损失函数 / 训练策略
第一阶段几何预训练在 NAVSIM `navtrain` 与 NVIDIA PhysicalAI-Autonomous-Vehicles（PAI，最高扩展至 832 小时完整训练集）的无轨迹多视角视频上进行，总目标函数联合特征预测损失、未来点图损失与当前帧锚定损失：

$$\mathcal{L}_{\mathrm{pre}} = \mathcal{L}_{\mathrm{feat}} + \mathcal{L}_{\mathrm{point}}^{\mathrm{future}} + \mathcal{L}_{\mathrm{point}}^{\mathrm{current}}$$

其中点图损失为 $\mathcal{L}_{\mathrm{point}} = \mathcal{L}_{\mathrm{reg}} + \mathcal{L}_{\mathrm{conf}} + \mathcal{L}_{\mathrm{normal}}$。第二阶段规划微调在 NAVSIM `navtrain` 上进行，保留完整的 $\mathcal{L}_{\mathrm{pre}}$，并加入未来轨迹 $\ell_1$ 回归损失 $\mathcal{L}_{\mathrm{traj}}$ 与历史帧间相对位姿辅助 $\ell_1$ 损失 $\mathcal{L}_{\mathrm{pose}}$，全程不使用任何 PDMS 打分器或强化学习监督：

$$\mathcal{L}_{\mathrm{plan}} = \mathcal{L}_{\mathrm{pre}} + \lambda_{\mathrm{traj}}\mathcal{L}_{\mathrm{traj}} + \lambda_{\mathrm{pose}}\mathcal{L}_{\mathrm{pose}}$$

模型总参数量为 1.9B，显著小于 DriveVLA-W0 与 EponaV2 等视频世界动作模型；默认以 2 Hz 预测未来 $F=8$ 帧（对应 4 秒规划时域）。

## 实验关键数据

### 主实验

**表 1：NAVSIM v2 规划基准（navtest 开环与 navhard 两阶段伪闭环）及 nuScenes 零样本未来几何预测与规划对比**

| 评测任务与数据集 | 指标 | GeoWAM (w/o PAI) | GeoWAM (w/ PAI) | 之前代表性基线 | 说明 |
|------|------|------|------|------|------|
| nuScenes 未来几何预测（零样本） | Mean Abs Rel ↓ / $\delta<1.25$ ↑ | 0.208 / 0.789 | **0.202** / **0.802** | Epona+DVGT: 0.274 / 0.655<br/>VGGT-World: 0.325 / 0.544 | 1–4s 全部时域均领先视频重建与几何世界模型 |
| NAVSIM v2 `navtest`（开环） | EPDMS ↑ | 90.2 | **90.7** | DVGT-2: 89.6<br/>EponaV2: 88.9 / DriveLaW: 88.6 | 无 PAI 预训练即刷新 SOTA，预训练再涨 +0.5 |
| NAVSIM v2 `navhard`（两阶段伪闭环） | Comb. EPDMS ↑ | 36.6 | **39.6** | RAP-DINO†: 36.9 / EponaV2†: 36.1<br/>LTFv6: 31.9 / DVGT-2: 31.7 | 无 PDMS/RL 监督下大幅超越所有无监督基线及全部 PDMS 监督基线† |
| nuScenes 零样本规划（仅在 navtrain 微调） | Avg. L2 (m) ↓ / Collision (%) ↓ | 1.28 / 0.24% | **0.89** / **0.12%** | DriveVLA-W0 (零样本): 1.43 / 0.77%<br/>UniAD (nuScenes 微调): 1.03 / 0.31%<br/>GenAD (nuScenes 微调): 0.91 / 0.43% | 零样本即在平均 L2 和碰撞率上全面超越所有 nuScenes 微调基线 |

**表 2：几何预训练数据规模扩展效应（PhysicalAI 0–832 小时，不增加模型参数与轨迹标注）**

| PAI 预训练数据（小时） | navhard S1 ↑ | navhard S2 ↑ | navhard Comb. ↑ | nuScenes Avg. L2 (m) ↓ | nuScenes Avg. Collision (%) ↓ |
|------|------|------|------|------|------|
| 0 | 80.7 | 43.5 | 36.6 | 1.28 | 0.24 |
| 100 | 81.3 | 45.5 | 37.8 | 0.92 | 0.19 |
| 496 | 81.2 | 45.8 | 38.2 | **0.86** | 0.16 |
| 832 | **83.1** | **46.7** | **39.6** | 0.89 | **0.12** |

### 消融实验

**表 3：核心组件（当前几何、未来几何、PAI 预训练）与未来预测时域 $F$ 消融（时域消融均无 PAI 预训练）**

| 配置 | navtest EPDMS ↑ | navhard EPDMS ↑ | 说明 |
|------|------|------|------|
| Full model（当前几何 + 未来几何 + PAI） | **90.7** | **39.6** | 完整模型，两项基准均最佳 |
| w/o PAI Pretraining（$F=8$，4s） | 90.2 | 36.6 | 去掉 PAI 预训练后 navhard 掉 3.0 分 |
| w/o Future Geometry（仅当前几何） | 89.2 | 31.7 | 去掉未来几何预测后 navhard 暴跌 4.9 分 |
| 预测时域 $F=2$（1s） | 89.2 | 30.7 | 仅看 1s 无增益，navhard 反而低于无未来几何基线 |
| 预测时域 $F=4$（2s） | 89.5 | 32.2 | 较 $F=2$ 在 navhard 提升 +1.5 |
| 预测时域 $F=6$（3s） | 89.9 | 34.3 | 较 $F=4$ 在 navhard 提升 +2.1 |
| 预测时域 $F=8$（4s） | 90.2 | 36.6 | 与 4s 规划时域对齐，较 $F=6$ 再涨 +2.3 |

### 关键发现
- **未来几何建模是最大增益来源，且在伪闭环场景下收益被放大**：仅保留当前帧几何监督（对应 DVGT-2 路线）在 navhard 上仅为 31.7，加入未来几何预测后跃升至 36.6（+4.9），再叠加 PAI 预训练进一步涨到 39.6（+3.0，相对无预训练提升 8.2%）。当规划误差会影响后续观测时，对未来 3D 场景演化的显式建模远比开环场景更关键。
- **预测时域必须与规划时域对齐，增益并非来自参数量增加**：在 2 Hz 下把未来预测帧数从 2 帧拉长到 8 帧，navhard 的逐段增量持续扩大（+1.5 → +2.1 → +2.3）而非饱和；相反，只预测 1 秒（$F=2$）在 navhard 上甚至略逊于无未来预测基线（30.7 vs. 31.7），证明性能提升源于长时域动态暴露，而非多了一个解码器。
- **无轨迹几何预训练呈现清晰的安全扩展律**：在固定 1.9B 参数与固定轨迹标注的前提下，将 PAI 无标注视频从 0 扩到 832 小时，nuScenes 零样本平均碰撞率单调减半（0.24% → 0.19% → 0.16% → 0.12%），其中 3s 碰撞率从 0.60% 降至 0.23%。
- **未来几何比未来视频更直接地暴露自车运动**：在 4.7 节的定性对比中，直接用 Kabsch 对齐从 GeoWAM 预测点图恢复的自车轨迹紧贴真值，而从 PWM 生成视频经对极几何或 VGGT 恢复的轨迹偏差明显更大，直观印证了像素表征的几何信息损毁。

## 亮点与洞察
- **用「单目度量几何伪真值 + 特征蒸馏」打通大规模 3D 世界模型预训练**：借助 MoGe-2 离线生成稠密点图和法向监督，同时用共享编码器提供未来特征目标，GeoWAM 绕开了 3D 占栅格标注和激光雷达的束缚，让 3D 几何世界模型首次具备了与视频世界模型同等级别的纯视觉数据可扩展性。
- **以 `stop-gradient` 强制单向类逆动力学耦合**：在动作头交叉注意未来几何特征时阻断梯度回传，看似只是一个工程细节，却同时解决了「多任务梯度冲突破坏几何预训练能力」与「防止动作头偷懒绕过几何表征」两个痛点，这种解耦范式可直接迁移到具身操作（如桌面机器人 VLA/WAM）的 3D 几何世界模型中。
- **用几何状态空间实现跨相机/跨数据集零样本迁移**：外观、纹理和光照在不同城市和传感器配置间差异巨大，但 3D 度量几何结构高度不变；这使得仅在 NAVSIM 微调轨迹的 GeoWAM 能在 nuScenes 上以 0.12% 碰撞率零样本超越所有微调模型，提示通用驾驶策略应优先在度量几何而非像素域做预训练。

## 局限与展望
- **长时域几何退化与多模态未来不确定性**：在表 1 中，PAI 预训练在 1–3s 显著降低深度误差，但在 4s 处 Abs Rel 反而略高于无预训练版本（0.276 vs. 0.245）；且当前未来几何解码器与轨迹头均为确定性单模态回归，在路口博弈、变道等高度多模态的驾驶场景下，容易对多种合理未来做平均化模糊。
- **依赖上游伪真值模型质量与固定历史编码器底座**：第一阶段的点图监督上限受限于 MoGe-2 在夜间、雨雾、强反光或远距离小目标上的单目度量精度；同时编码器依赖 DVGT-2，对极端传感器缺失或非标准鱼眼相机的鲁棒性尚未验证。
- **尚未结合动作条件反事实推演与闭环强化学习**：当前采用「无动作条件的未来几何预测 → 逆动力学出轨迹」的单向流程，尚未支持给定候选轨迹生成反事实未来几何（如用于在线轨迹打分或安全校验），也未结合 PDMS/RL 后训练，未来将生成式多模态扩散几何世界模型与闭环 RL 结合有望进一步拉高上限。

## 相关工作与启发
- **vs 视频世界动作模型（EponaV2 / DriveLaW / PWM / DriveVLA-W0）**：它们在像素或视频潜空间预测未来 RGB 帧，再从中提取规划特征；GeoWAM 直接在 3D 度量点图空间预测未来场景，参数量更小（1.9B），且在 navhard 与 nuScenes 零样本迁移上全面领先，证明 3D 几何比像素更适合作为驾驶世界模型的状态空间。
- **vs 3D 几何基础模型（DVGT-2 / VGGT-World）**：DVGT-2 主要对已观测历史帧做几何编码与动作预测，缺乏显式未来演化推演（navhard 31.7 vs. GeoWAM 39.6）；VGGT-World 在特征空间自回归预测未来几何但未接入规划且未监督稠密度量点图，GeoWAM 在 nuScenes 未来几何预测上（Abs Rel 0.202 vs. 0.325）大幅领先并将其直接转化为规划增益。
- **vs 3D 占栅格世界模型（OccWorld / OccNet）**：占栅格方法同样在 3D 空间建模，但依赖体素分辨率与昂贵的 3D 占栅格标注；GeoWAM 用逐像素稠密点图 + MoGe-2 伪标签摆脱了标注瓶颈，得以扩展到 832 小时无标注驾驶视频。

## 评分
- 新颖性: ⭐⭐⭐⭐☆ 清晰提出以稠密 3D 度量点图替代像素作为世界动作模型原生状态空间，并以类逆动力学单向耦合打通预训练与规划。
- 实验充分度: ⭐⭐⭐⭐⭐ 覆盖未来几何预测、开环 navtest、两阶段伪闭环 navhard、nuScenes 零样本迁移、832 小时数据扩展律、时域消融与自车运动恢复验证。
- 写作质量: ⭐⭐⭐⭐⭐ 动机立意犀利、方法推导清晰克制、图表与消融紧扣核心论点，可读性极高。
- 价值: ⭐⭐⭐⭐⭐ 为自动驾驶和具身智能世界模型提供了比视频生成更轻量、更安全、且具备跨数据集零样本扩展潜力的几何预训练范式。

<!-- RELATED:START -->

<div class="related-papers" markdown="1">

## 相关论文

- [\[NeurIPS 2026\] DriveDreamer-Policy: A Geometry-Grounded World–Action Model for Unified Generation and Planning](../../NeurIPS2026/autonomous_driving/drivedreamer_policy_a_geometry_grounded_world_action_model_for_unified_generatio.md)
- [\[ECCV 2024\] Neural Volumetric World Models for Autonomous Driving](../../ECCV2024/autonomous_driving/neural_volumetric_world_models_for_autonomous_driving.md)
- [\[ICLR 2027\] Drive3R: Block-wise Streaming Geometric Foundation Models for Autonomous Driving](drive3r_block-wise_streaming_geometric_foundation_models_for_autonomous_driving.md)
- [\[NeurIPS 2026\] UNIVERSE: Unified Video Action Models for Autonomous Driving with Flexible Mask-Modulated Modality Generation](../../NeurIPS2026/autonomous_driving/universe_unified_video_action_models_for_autonomous_driving_with_flexible_mask-m.md)
- [\[ICLR 2026\] Discrete Diffusion for Reflective Vision-Language-Action Models in Autonomous Driving](../../ICLR2026/autonomous_driving/discrete_diffusion_for_reflective_vision-language-action_models_in_autonomous_dr.md)

</div>

<!-- RELATED:END -->
