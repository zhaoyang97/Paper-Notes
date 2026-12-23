---
title: >-
  [论文解读] Learning the 4D World through Point Trajectory Forecasting
description: >-
  [ICLR 2027][视频生成][4D世界模型] 本文提出多视角视频-点世界模型 VPM（Video-Point Model），在条件生成任意未来视角视频的同时联合预测场景中持久 3D 点的未来轨迹，并配套构建了 VPM-Data 数据集与 VP-WorldBench 评测基准；显式 3D 点运动监督在所有仿真与真实基准上同时提升了视频生成保真度、跨视角几何一致性以及动作扩展版的机器人操作成功率。
tags:
  - "ICLR 2027"
  - "视频生成"
  - "4D世界模型"
  - "多视角视频预测"
  - "3D点轨迹预测"
  - "机器人操作"
---

[![在线阅读](https://img.shields.io/badge/%E5%9C%A8%E7%BA%BF%E9%98%85%E8%AF%BB-papernotes.org-1f6feb?style=flat-square&logo=readthedocs&logoColor=white)](https://papernotes.org/ICLR2027/video_generation/learning_the_4d_world_through_point_trajectory_forecasting/)  
📖 在 [papernotes.org](https://papernotes.org/ICLR2027/video_generation/learning_the_4d_world_through_point_trajectory_forecasting/) 阅读本文：支持目录导航、公式/图表渲染与全站搜索。

# Learning the 4D World through Point Trajectory Forecasting

**会议**: ICLR 2027  
**arXiv**: [2610.28594](https://arxiv.org/abs/2610.28594)  
**OpenReview**: [https://openreview.net/forum?id=bzRZfhhWFl](https://openreview.net/forum?id=bzRZfhhWFl)  
**领域**: 视频生成  
**关键词**: 4D世界模型, 多视角视频预测, 3D点轨迹预测, 机器人操作  
**网页版**: [https://papernotes.org/ICLR2027/video_generation/learning_the_4d_world_through_point_trajectory_forecasting/](https://papernotes.org/ICLR2027/video_generation/learning_the_4d_world_through_point_trajectory_forecasting/)  

## 一句话总结
本文提出多视角视频-点世界模型 VPM（Video-Point Model），在条件生成任意未来视角视频的同时联合预测场景中持久 3D 点的未来轨迹，并配套构建了 VPM-Data 数据集与 VP-WorldBench 评测基准；显式 3D 点运动监督在所有仿真与真实基准上同时提升了视频生成保真度、跨视角几何一致性以及动作扩展版的机器人操作成功率。

## 研究背景与动机
世界模型旨在基于历史观测预测场景的未来演变，近年来的视频世界模型（如 HunyuanVideo-1.5、Wan2.2、Cosmos 3）和世界-动作模型（如 DreamZero、X-WAM）已能生成视觉上相当逼真的未来视频与机器人动作。然而，单靠外观逼真并不能保证不同视角下的预测描述的是同一个一致演变的 3D 物理场景。多视角历史观测虽然能提供单目相机因遮挡而缺失的结构与动态线索，但现有单视角模型往往独立生成各路视角，难以对齐跨视角的未来事件；而引入几何辅助监督的工作（如预测逐帧深度图、点图或 2D 点追踪）要么缺乏跨时间的点身份延续，要么局限在已观测帧或 2D 平面，无法在遮挡与大幅运动下约束持久的 3D 对应关系。

这一瓶颈的核心矛盾在于：多视角未来视频预测需要一个在视角和时间两个维度上都保持统一身份的 3D 运动锚点，但常规视频生成只监督像素外观，而逐帧几何监督只回归当前像素的 3D 坐标，没有约束「同一个物理表面点下一刻移动到了哪里」。此外，开源社区此前缺乏同时提供同步多视角视频、持久 3D 点轨迹、精确相机参数与语言指令的大规模训练语料与真机/仿真评测基准，使得外观预测与 3D 运动预测难以在统一框架下联合训练与评测。

本文的切入角度是让世界模型在去噪生成未来多视角视频的过程中，同步预测从历史帧采样的场景点在未来的持久 3D 轨迹，使同一物理点在所有视角下的外观变化都锚定在共享的 3D 运动描述上。**核心 idea：基于 Cosmos 3 的 Mixture-of-Transformers 架构构建相机条件多视角生成器，从其中间自注意力层提取特征并联合优化迭代式 3D 点轨迹预测头与跨视角对应损失，再用同一份受点轨迹监督的表征同时服务于多视角视频生成与机器人动作去噪。**

## 方法详解

### 整体框架
VPM 以带位姿的多视角历史视频、相机内参/外参以及语言指令为输入，利用基于 Cosmos 3 的 Mixture-of-Transformers 骨干网络（冻结的 Reasoner 处理语言指令，Generator 通过整流流匹配对未来视频 token 去噪），输出任意目标视角下的未来多视角视频以及历史帧查询点的持久 3D 运动轨迹；在机器人控制场景中，还可在同一生成器序列中并入动作 token，联合去噪输出未来动作块。整体数据流如下：

```mermaid
%%{init: {'flowchart': {'rankSpacing': 24, 'nodeSpacing': 28, 'padding': 6, 'wrappingWidth': 400}}}%%
flowchart TD
    A["多视角历史视频 + 相机参数 + 语言指令"] --> B["相机条件多视角建模<br/>Plücker射线嵌入 + 4D RoPE"]
    B --> C["Cosmos 3 共享生成器去噪<br/>历史上下文 + 噪声未来视频token"]
    C -->|第18层 Q/K 特征| D["3D点轨迹预测头与跨视角对应监督<br/>4D局部相关 + 迭代细化 + 3D反投影"]
    C -->|可选：并入噪声动作token| E["动作模态联合去噪扩展<br/>共享骨干独立噪声步预测"]
    C --> F["未来多视角视频"]
    D --> G["持久 3D 点轨迹"]
    E --> H["机器人动作块"]
```

### 关键设计

**1. 相机条件多视角建模：在共享 token 序列中解耦相机几何与视角身份**

为了在单一序列中融合多个相机视角的互补信息并支持任意目标视角预测，VPM 将不同视角的潜空间视频 token 打包到共享时间网格中。如果直接复用预训练视频模型的 3D RoPE，来自不同相机但具有相同时间与空间坐标的 token 会发生位置混叠，且模型无法感知各视角之间的相对几何关系。

为此，VPM 从几何和身份两个维度注入相机条件。在几何侧，针对每个视频 token 所在图像区域计算参考坐标系下的 Plücker 射线 $r_i = (d_i, o_i \times d_i)$，经轻量编码器得到相机嵌入 $e_i$ 后，既通过线性投影加到隐藏特征上，又预测每个注意力头的旋转相位，在每一层 Transformer 中对查询和键向量施加相机相关的旋转：

$$h_i \leftarrow h_i + W e_i, \qquad q_i \leftarrow R(\psi(e_i)) q_i, \qquad k_i \leftarrow R(\psi(e_i)) k_i$$

在视角身份侧，VPM 将 3D RoPE 扩展为 4D RoPE，新增可学习的视角轴频率 $\omega^{\text{view}}$ 并初始化为零，使模型在初始化时精确退化为预训练 3D RoPE，同时能够随训练动态区分任意数量的相机流。训练时相机位姿作为可选条件（如仿真数据提供未来位姿，而手腕相机不提供未来位姿），因此推理时也能在无未来相机参数的设定下从历史帧推断相机运动。

**2. 3D 点轨迹预测头与跨视角对应监督：用持久 3D 运动约束共享视频表征**

仅靠像素级视频去噪或逐帧深度/点图监督，模型仍可能在遮挡或大位移时出现跨视角漂移与身份错乱。VPM 在生成器第 18 层自注意力中直接抽取查询特征图与键特征图，通过「显式轨迹头 + 隐式注意力对应」两条路径将 3D 点运动信号反传给共享视频骨干。

在轨迹预测头上，针对历史帧中采样的每个查询点，模块在各视角与各潜帧的当前估计位置周围计算源特征与键特征的 4D 局部相关性，随后通过沿空间、时间和视角分解注意力的 Transformer 细化器执行 $M=4$ 轮迭代更新，输出每个视角下的 2D 位置、深度与置信度，再利用已知相机内参和相对位姿反投影到首帧参考相机坐标系中得到持久 3D 轨迹。训练时未来帧特征来自部分加噪的未来视频 token，迫使轨迹头从生成器的预测性表征中推理未来运动；监督损失 $L_{\text{track}}$ 组合了带截断的 Huber 2D 位置/位移损失、截断对数深度损失以及可见点置信度二元交叉熵（截断用于抑制高噪声步下的异常梯度）。

与此同时，为了直接规范注意力特征本身，VPM 将跨视角、跨时间对应建模为目标帧空间网格上的分类问题，在归一化跨头平均注意力图上施加交叉熵对应损失：

$$L_{\text{corr}} = -\frac{1}{|\Omega|} \sum_{(n, v_2, j) \in \Omega} \log C_{t_n, j}^{v_n, v_2}\!\left[u_n, u_{j,n}^{v_2}\right]$$

其中 $\Omega$ 为真实对应可见的查询-目标对集合。该损失与轨迹头互补：即使去掉 $L_{\text{corr}}$，轨迹头已明显优于逐帧深度或点图监督；加上 $L_{\text{corr}}$ 后，跨视角几何一致性与动态场景的 FVD 进一步提升。

**3. 动作模态联合去噪扩展：将 3D 运动感知表征迁移到机器人控制**

对于具身操作任务，低维动作向量提供的监督极其稀疏，容易在视角变化或遮挡下过拟合。VPM 沿用 Cosmos 3 的设计，将未来动作序列（9 维统一动作表示）作为额外 token 模态接入同一个受点轨迹监督的生成器骨干，与未来视频 token 共享自注意力交互。

动作 token 采用与视频 token 相互独立的噪声水平 $\sigma_a$ 进行加噪，并在最终联合训练阶段通过流匹配速度场损失 $L_{\text{act}}$ 与视频、轨迹目标共同优化。作者分析指出，点轨迹监督之所以显著提升策略成功率，有三重原因：其一，机器人表面轨迹由关节状态通过正运动学算得，将动作与多视角 3D 视觉特征直接对齐；其二，每帧数百个表面点对机械臂未来构型施加了远比单个动作向量更稠密的约束；其三，物体表面点轨迹直接编码了任务期望的物体目标状态。甚至不启用动作 token、仅将预测的 3D 点轨迹经逆运动学转为控制指令，就能在真实机械臂上零样本完成未见操作任务。

**4. VPM-Data 与 VP-WorldBench：对齐外观与持久 3D 轨迹的数据与评测体系**

为了支撑联合训练与严谨评测，论文构建了包含 10,000 段仿真多视角片段的 VPM-Data（8,000 段 3 视角桌面操作 + 2,000 段 4 视角城市行人/车辆动态），所有图像与几何标注均在同一仿真时间步导出，为每个物体标注 256 个表面点、为机械臂与手部额外标注 512 个点，并通过刚体变换或三角面片重心坐标在遮挡中持续追踪。

配套的 VP-WorldBench 包含 1,200 段评测片段，横跨仿真桌面（含未见厨房场景）、仿真城市（未见交通与人群动态的独立城市）、真实桌面操作（100 段 2 视角遥操作）以及真实室内场景（100 段 48 相机同步录制并经多视角三角化与深度一致性过滤得到 3D 轨迹）。仿真基准还专门划分了 Hard 子集，要求单相机连续丢失目标至少 30 帧而跨视角始终可见，从而直接检验跨视角信息融合能力。

### 损失函数 / 训练策略
VPM 采用固定总步数 12,000 步的三阶段渐进训练策略（全过程冻结 Reasoner，使用 AdamW 优化器，在 32 张 NVIDIA GH200 GPU 上训练，视频分辨率 256–480px，历史帧 1–16 帧，每片段采样 $N=512$ 个查询点）：
- **阶段 1（5,000 步，lr=1e-4）**：仅使用视频整流流匹配损失 $L_{\text{FM}}$，在包含无轨迹标注数据的全部多视角语料上适配生成器、Plücker 相机嵌入和 4D RoPE 视角频率。
- **阶段 2（2,000 步，lr=1e-4）**：冻结生成器骨干，仅用轨迹损失 $L_{\text{track}} = L_{\text{seq}} + L_{\text{depth}} + L_{\text{conf}}$ 预热轨迹头和视角频率，避免随机初始化的轨迹头梯度破坏预训练视频表征。
- **阶段 3（5,000 步，lr=2e-5）**：联合微调生成器与轨迹头，总损失为 $L_{\text{forecast}} = L_{\text{FM}} + 0.01 L_{\text{track}} + 0.01 L_{\text{corr}}$；对于动作扩展版，在带动作标注的交互数据上额外加入 $0.1 L_{\text{act}}$。

## 实验关键数据

### 主实验
主评测采用公平的无未来相机参数设定（由历史帧推断相机运动），在 VP-WorldBench（I2V，预测未来 64 帧 @480p）上衡量视频保真度（FVD、PSNR）与跨视角几何一致性（MEt3R、经 MVTracker 提取轨迹计算的 $\delta^{\text{3D}}_{\text{avg}}$）：

| 数据集 / 子集 | 指标 | VPM (V+T) | VPM (V) | Cosmos3-Nano | HV-1.5 | 相对 VPM (V) 提升 |
|---|---|---|---|---|---|---|
| VP-WorldBench Sim Robot (500) | FVD ↓ / $\delta^{\text{3D}}_{\text{avg}}$ ↑ | **67.35** / **50.05** | 78.52 / 43.62 | 104.74 / 39.03 | 98.34 / 41.62 | -11.17 / +6.43 |
| VP-WorldBench Sim General (500) | FVD ↓ / $\delta^{\text{3D}}_{\text{avg}}$ ↑ | **81.92** / **36.80** | 101.37 / 28.71 | 167.02 / 22.12 | 115.63 / 23.10 | -19.45 / +8.09 |
| VP-WorldBench Real Robot (100) | FVD ↓ / $\delta^{\text{3D}}_{\text{avg}}$ ↑ | **255.19** / **64.75** | 296.83 / 50.83 | 326.11 / 41.50 | 426.76 / 36.17 | -41.64 / +13.92 |
| VP-WorldBench Real General (100) | FVD ↓ / $\delta^{\text{3D}}_{\text{avg}}$ ↑ | **56.48** / **33.92** | 62.85 / 26.54 | 66.24 / 20.47 | 105.83 / 21.35 | -6.37 / +7.38 |
| ReCamMaster (100, Zero-shot) | FVD ↓ / PSNR ↑ | **79.63** / **17.06** | 103.12 / 15.09 | 125.70 / 13.99 | 183.48 / 14.03 | -23.49 / +1.97 |
| CMU Panoptic (100, Zero-shot) | FVD ↓ / $\delta^{\text{3D}}_{\text{avg}}$ ↑ | **128.64** / **42.03** | 150.63 / 34.72 | 162.36 / 30.12 | 352.15 / 31.67 | -21.99 / +7.31 |
| RoboCasa Kitchen (Zero-shot) | MEt3R ↓ / $\delta^{\text{3D}}_{\text{avg}}$ ↑ | **0.020** / **53.70** | 0.033 / 46.94 | - | - | -0.013 / +6.76 |

机器人操作成功率（%，仿真三视角 + 真机 Franka Research 3 仅在 DROID 89K 子集上微调，每任务 24 次评测）：

| 方法 | LIBERO | LIBERO-Plus | RoboCasa | 真机 PnP Banana | 真机 PnP Cup | 真机 PnP Cube |
|---|---|---|---|---|---|---|
| $\pi_{0.5}$ (VLA) | 96.8 | 68.0 | 62.1 | 41.7 | 47.9 | 12.5 |
| Cosmos3-Nano (WAM) | 96.8 | 81.6 | 72.0 | 50.0 | 54.2 | 41.7 |
| DreamZero (Wan2.1-14B) | - | - | - | 54.2 | 68.8 | 45.8 |
| VPM (V+A) | 96.8 | 82.0 | 73.4 | 58.3 | 64.6 | 43.8 |
| **VPM (V+T+A)** | **97.2** | **84.6** | **76.2** | **79.2** | **70.8** | **54.2** |

### 消融实验
在 VP-WorldBench 上对模态组合、几何监督形式与训练策略的消融结果如下（均在相同训练预算下对比）：

| 消融维度 / 配置 | Sim Robot FVD↓ / $\delta^{\text{3D}}_{\text{avg}}$↑ | Sim General FVD↓ / $\delta^{\text{3D}}_{\text{avg}}$↑ | Real Robot FVD↓ / $\delta^{\text{3D}}_{\text{avg}}$↑ | 说明 |
|---|---|---|---|---|
| 仅视频 VPM (V) | 78.52 / 43.62 | 101.37 / 28.71 | 296.83 / 50.83 | 多视角基线，无点与动作监督 |
| + 逐帧深度监督 (无时间身份) | 77.07 / 45.21 | 100.02 / 29.88 | 285.13 / 53.73 | 仅找回完整模型 FVD 增益的 19% |
| + 逐帧点图监督 (无时间身份) | 75.48 / 44.90 | 99.35 / 29.69 | 281.67 / 54.50 | 仅找回完整模型 FVD 增益的 28% |
| + 动作监督 VPM (V+A) | 74.29 / 44.27 | 98.08 / 30.20 | 291.05 / 53.21 | 动作监督带来小幅正向增益 |
| + 3D 轨迹 w/o $L_{\text{corr}}$ | 69.88 / 48.54 | 85.73 / 31.54 | 271.01 / 59.94 | 跨时间点身份带来最大跃升 |
| 完整 VPM (V+T) | 67.35 / 50.05 | 81.92 / 36.80 | 255.19 / 64.75 | 加入 $L_{\text{corr}}$ 进一步拉高一致性 |
| 完整三模态 VPM (V+T+A) | **58.97** / **53.14** | **71.23** / **38.57** | **234.59** / **66.94** | 轨迹与动作监督互补，全指标最优 |
| 去掉 Stage 2 预热 (仍 12K 步) | 77.50 / 39.51 | 99.81 / 29.38 | 292.53 / 49.77 | 掉点最剧烈，未预热轨迹头破坏骨干 |

### 关键发现
- **持久时间身份是核心增益来源**：同为 3D 几何监督，逐帧深度和逐帧点图仅能恢复 VPM (V+T) FVD 增益的 19% 与 28%；一旦引入跨帧一致的 3D 点身份，即便不加 $L_{\text{corr}}$ 也在动态与遮挡严重的子集上大幅领先。
- **相机条件三要素各有分工**：在相机移动频繁的 Sim General 上，去掉全部相机条件会导致 FVD 从 81.92 飙升至 140.06；Plücker 加性嵌入大幅拉低 FVD，而注意力 Q/K 相机旋转对 Real Robot 的 $\delta^{\text{3D}}_{\text{avg}}$ 贡献尤为突出（59.00 → 64.75）。
- **特征层位与训练课程高度敏感**：轨迹头接在生成器第 18 层效果最好，过浅（第 6 层）缺乏高层运动语义、过深（第 24 层）偏向像素细节；去掉 Stage 2 轨迹头预热会导致 Real Robot 的 $\delta^{\text{3D}}_{\text{avg}}$ 从 64.75 暴跌至 49.77。
- **细化迭代次数与跨视角注意力**：轨迹细化器迭代到 $M=4$ 即可收敛（$M=8$ 增益不足 1 且成本翻倍），且消融显示移除跨视角注意力造成的退化最大。

## 亮点与洞察
- **从「逐帧几何」到「持久 3D 轨迹」的监督范式升级**：论文通过严格对照证明，告诉模型「每一帧每个像素在哪」远不如告诉模型「同一个物理点跨帧移动到了哪」，这一结论为 4D 视频生成与具身世界模型提供了清晰的几何监督方向。
- **双通道几何反传机制**：不仅用迭代式 3D 轨迹头监督中层特征，还把生成器原生注意力图直接当作跨视角对应分布用 $L_{\text{corr}}$ 监督，以极小架构改动把多视角几何对应内化进视频扩散骨干。
- **可迁移的「轨迹桥接视觉与控制」思路**：将稠密 3D 点轨迹作为多视角视频和低维动作之间的中间表示，既显著提升动作模型在真机上的成功率（PnP Banana 从 58.3% 升至 79.2%），又支持无动作头的逆运动学零样本控制，可直接迁移到其他 VLA 或视频策略框架。

## 局限与展望
- **点监督覆盖范围有限**：当前轨迹标注仅覆盖机械臂和标注物体，未覆盖完整静态/动态背景，且基于骨骼的标注无法刻画衣物、头发等独立非刚性形变。
- **相机标定假设与多视角算力开销**：推理时假设已知相机内参和观测帧位姿；同时将全部视角 token 拼接进单一序列，计算复杂度随视角数二次增长，难以直接扩展到数十路高帧率相机。
- **改进方向**：未来可探索从海量真实无标注多视角视频中自动蒸馏稠密非刚性 3D 轨迹监督，结合无位姿（pose-free）几何估计放宽标定假设，并引入稀疏跨视角注意力降低多相机序列开销。

## 相关工作与启发
- **vs MVTrack4Gen / Track4Gen**：前两者利用 2D 或多视角追踪监督已观测帧的新视角生成或单视角视频生成；VPM 将监督前推至未观测未来帧、从 2D 提升至度量 3D，并进一步延伸到机器人动作学习。
- **vs Robot4DGen / X-WAM**：它们预测多视角 RGB 与逐帧点图或深度图；VPM 通过持久 3D 点轨迹保留跨时间点身份，在 RoboCasa Kitchen 上跨视角一致性（MEt3R 0.020 vs. 0.025/0.042）与 3D 运动精度均显著反超。
- **vs Cosmos 3 / DreamZero**：作为同源或更大规模的视频-动作世界模型，它们缺少显式相机条件多视角融合与 3D 点运动监督；VPM 在相同 Cosmos3-Nano 骨干上通过多视角+点轨迹联合训练在仿真与真机任务上全面胜出。

## 评分
- 新颖性: ⭐⭐⭐⭐☆ 将持久 3D 点轨迹预测与多视角视频世界模型及机器人动作去噪深度耦合，思路清晰且直击 4D 一致性痛点。
- 实验充分度: ⭐⭐⭐⭐⭐ 横跨自建仿真/真实基准、三大零样本 4D 数据集及仿真/真机机器人操作，且逐帧几何对比与全组件消融极其扎实。
- 写作质量: ⭐⭐⭐⭐⭐ 问题界定克制清晰，方法公式与实验分析环环相扣，附录细节与局限讨论坦诚透明。
- 价值: ⭐⭐⭐⭐⭐ 同时贡献了开源级思路、10K 同步多视角 3D 轨迹语料 VPM-Data 与评测基准 VP-WorldBench，对 4D 世界模型与具身智能均具高复用价值。

<!-- RELATED:START -->

<div class="related-papers" markdown="1">

## 相关论文

- [\[ICLR 2026\] Learning Video Generation for Robotic Manipulation with Collaborative Trajectory Control](../../ICLR2026/video_generation/learning_video_generation_for_robotic_manipulation_with_collaborative_trajectory.md)
- [\[CVPR 2026\] FlexTraj: Image-to-Video Generation with Flexible Point Trajectory Control](../../CVPR2026/video_generation/flextraj_image-to-video_generation_with_flexible_point_trajectory_control.md)
- [\[NeurIPS 2026\] OpenCoF: Learning to Reason Through Video Generation](../../NeurIPS2026/video_generation/opencof_learning_to_reason_through_video_generation.md)
- [\[AAAI 2027\] VibeFlow: Versatile Video Chroma-Lux Editing through Self-Supervised Learning](../../AAAI2027/video_generation/vibeflow_versatile_video_chroma-lux_editing_through_self-supervised_learning.md)
- [\[ICLR 2027\] Can Video World Models Track Unobserved World States?](can_video_world_models_track_unobserved_world_states.md)

</div>

<!-- RELATED:END -->
