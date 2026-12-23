---
title: >-
  [论文解读] CogWAM: Aligning Semantic Cognition with World Action Modeling via Event-Driven Interfaces
description: >-
  [ICLR 2027][机器人][世界动作模型] 本文提出 CogWAM，通过事件驱动的持久语义状态与进度条件化的 WORLD/ACTION 双查询接口显式对齐高层任务认知与底层世界动作建模，在无需额外机器人动作预训练的情况下于 RoboDojo 取得 15.56/11.70% Score/SR、在 BiCoord 取得 58.0/43.8% SSR/SR，并在真机双臂闭环操作中将语义状态重生成次数降低 16.4 倍。
tags:
  - "ICLR 2027"
  - "机器人"
  - "世界动作模型"
  - "事件驱动语义状态"
  - "长程机器人操作"
  - "Transformer"
  - "视觉语言动作模型"
---

[![在线阅读](https://img.shields.io/badge/%E5%9C%A8%E7%BA%BF%E9%98%85%E8%AF%BB-papernotes.org-1f6feb?style=flat-square&logo=readthedocs&logoColor=white)](https://papernotes.org/ICLR2027/robotics/cogwam_aligning_semantic_cognition_with_world_action_modeling_via_event-driven_i/)  
📖 在 [papernotes.org](https://papernotes.org/ICLR2027/robotics/cogwam_aligning_semantic_cognition_with_world_action_modeling_via_event-driven_i/) 阅读本文：支持目录导航、公式/图表渲染与全站搜索。

# CogWAM: Aligning Semantic Cognition with World Action Modeling via Event-Driven Interfaces

**会议**: ICLR 2027  
**arXiv**: [2609.37721](https://arxiv.org/abs/2609.37721)  
**OpenReview**: [https://openreview.net/forum?id=iLWD9TsyMO](https://openreview.net/forum?id=iLWD9TsyMO)  
**代码**: [https://github.com/HorizonRobotics/CogWAM](https://github.com/HorizonRobotics/CogWAM)  
**领域**: 机器人/具身智能  
**关键词**: 世界动作模型, 事件驱动语义状态, 长程机器人操作, 混合 Transformer, 视觉语言动作模型  
**网页版**: [https://papernotes.org/ICLR2027/robotics/cogwam_aligning_semantic_cognition_with_world_action_modeling_via_event-driven_i/](https://papernotes.org/ICLR2027/robotics/cogwam_aligning_semantic_cognition_with_world_action_modeling_via_event-driven_i/)  

## 一句话总结
本文提出 CogWAM，通过事件驱动的持久语义状态与进度条件化的 WORLD/ACTION 双查询接口显式对齐高层任务认知与底层世界动作建模，在无需额外机器人动作预训练的情况下于 RoboDojo 取得 15.56/11.70% Score/SR、在 BiCoord 取得 58.0/43.8% SSR/SR，并在真机双臂闭环操作中将语义状态重生成次数降低 16.4 倍。

## 研究背景与动机
近年来的具身基础模型在两条互补路线上快速演进：以 $\pi_{0.5}$、Hi Robot、MemoryVLA、SeqVLA 为代表的视觉语言动作模型（VLA）依托视觉语言预训练引入了高层语义推理、时序记忆与子任务预测；与此同时，以 Unified World Models、DreamZero、Fast-WAM、LaWAM、SG-WAM 为代表的世界动作模型（WAM）通过预测未来世界表征为动作学习提供空间变化与物理交互监督。然而，单纯把语义推理和未来世界预测叠加到同一框架中，并不能自动保证局部的未来预测与动作生成始终与全局任务进度对齐——当前视觉画面往往无法区分哪些子任务已经完成，局部看起来合理的场景演进或动作依然可能对应已经做过或尚未到达的阶段。

这种错位背后存在两个更深层的矛盾。一方面是时间尺度的不匹配：高频反应式控制要求策略每隔若干控制步就重新规划动作块，而任务级语义只在少数阶段边界发生跃迁；若每步同步重生成语义上下文（如逐步推理或外部 System-2 频繁调用），推理延迟会远超实时控制预算，若改为固定低频异步刷新，又容易错过关键的阶段切换点。另一方面是表征目标的分歧：未来世界预测需要捕捉场景演进与物体几何结构，而动作生成需要输出可执行轨迹，二者共享任务进度与视觉感知，却在读出层需要不同的专用表征。

本文的切入点在于把任务进度压缩为一个轻量、持久且可跨动作块延续的语言级认知状态，并通过显式接口将其注入世界动作学习。**核心 idea：构建事件驱动的持久语义状态（仅在观测到语义跃迁时按需更新），并通过进度条件化的独立 WORLD/ACTION 查询将同一任务进度上下文分流至双流混合 Transformer 的 DINO 未来特征预测与动作流匹配分支，在推理时移除世界分支以实现低延迟闭环控制。**

## 方法详解

### 整体框架
给定当前多视角 RGB 观测 $\mathcal{O}_t$、全局任务指令 $\ell$ 以及上一时刻维护的持久语义状态 $S_{t^-} = (m_{t^-}, s_{t^-})$（包含已完成任务事件记忆 $m_{t^-}$ 与当前活跃子任务 $s_{t^-}$），CogWAM 将条件联合分布分解为两步：先由 VLM 骨干网络（RynnBrain1.1-2B）判定并更新语义状态 $S_t$，再以 $S_t$ 为共享进度条件驱动并行的世界预测分支与动作生成分支。具体而言，VLM 在序列末尾追加两组可学习查询分别提取面向未来预测的 $\bm{H}_t^w$ 与面向动作控制的 $\bm{H}_t^a$，送入以冻结 DINOv3 当前多视角特征 $\mathcal{Z}_t$ 为视觉锚点的 30 层双流混合 Transformer（MoT）。训练期世界流预测未来多视角 DINOv3 特征 $\mathcal{Z}_{t+H}$ 作为辅助物理表征监督，推理期则完全移除世界流，仅保留动作流直接生成连续动作块 $\bm{a}_t$。

```mermaid
%%{init: {'flowchart': {'rankSpacing': 24, 'nodeSpacing': 28, 'padding': 6, 'wrappingWidth': 400}}}%%
flowchart TD
    A["多视角观测 + 任务指令<br/>+ 上一持久语义状态"] --> B["事件驱动语义状态规划<br/>单步判别 KEEP/UPDATE 按需更新"]
    B -->|"KEEP 复用 / UPDATE 增量追加"| C["进度条件化 WORLD/ACTION 查询接口<br/>VLM 末尾双组可学习查询分流读出"]
    C --> D["潜在世界-动作 MoT 建模<br/>以当前 DINOv3 特征为锚点的双流 MoT"]
    D -->|"仅训练期流匹配监督"| E["未来多视角 DINOv3 特征预测"]
    D -->|"训练与推理均保留"| F["连续动作块生成 (H=25)"]
```

### 关键设计

**1. 事件驱动语义状态规划：解耦语义演进与高频控制的时间尺度**

在长程操作任务中，相似的局部视觉状态可能在完成不同前置步骤后反复出现（历史依赖的状态混淆），但每次动作重规划都自回归重写语义规划会带来不可接受的延迟，固定低频异步刷新又会导致阶段切换滞后。CogWAM 维护一个语言级的持久语义状态 $S_t = (m_t, s_t)$，将“是否发生阶段跃迁”的判别与“如何更新状态”的生成显式解耦。在每个重规划步，VLM 仅通过一次前向传播的末层隐状态预测二元决策 $d_t \in \{\texttt{KEEP}, \texttt{UPDATE}\}$；当判定为 `KEEP` 时完全跳过自回归解码，直接沿用 $S_{t^-}$；仅当视觉证据表明任务阶段推进、判定为 `UPDATE` 时，才自回归生成新完成事件的记忆增量 $\Delta m_t$ 与新的活跃子任务 $s_t$，并按位置追加到历史记忆末尾：

$$
S_t = \begin{cases} S_{t^-}, & d_t = \texttt{KEEP}, \\ (m_{t^-} \oplus \Delta m_t, s_t), & d_t = \texttt{UPDATE}. \end{cases}
$$

这种事件触发机制让高层语义状态能够稳定跨越多个动作块，既避免了逐步重生成的高昂解码开销，又保持了与同步更新相同的阶段边界响应速度，同时通过位置前缀增量而非集合差值保留了重复子任务（如多次插入笔筒）的完整计数历史。

**2. 进度条件化 WORLD/ACTION 查询接口：共享任务进度同时避免分支表征冲突**

仅有持久语义状态还不足以决定语义上下文如何服务于物理预测与电机控制这两个异构目标。如果让未来世界预测和动作生成共用同一组读出瓶颈，两个目标在深层语义空间中的方向分歧会相互掣肘；反之，若像传统双头外部接法（dual-DiT）那样分离梯度，世界分支又几乎无法向共享 VLM 主干回传有效的表征监督。CogWAM 在 VLM 因果序列的观测、指令与语义状态 $S_t$ 之后，显式追加两组独立的可学习查询词元——16 个 `WORLD` 查询与 25 个 `ACTION` 查询（隐层维度 2048，总增量仅约 0.084M 参数）——分别读出进度条件化的隐表示 $\bm{H}_t^w$ 与 $\bm{H}_t^a$。

作者在共享 VLM 主干上的逐层梯度对齐分析（GA 与幅值比 MR）证实了这一设计的必要性：在 CogWAM 中，世界与动作目标的梯度余弦对齐度在视觉塔最高（中位数 0.182），随语言模型深度单调下降至末段 0.047，同时世界梯度的相对幅值比从 0.17 升至 0.53。这意味着两分支在底层共享物体与几何感知，但在深层读出阶段需要各自独立的表征子空间；分离查询以极小参数量完整保留了这一“底层共享、顶层专化”的结构，而且该接口本身不依赖特定世界模型骨干，可直接迁移到 Fast-WAM 等其他 WAM 框架。

**3. 潜在世界-动作 MoT 建模：面向控制的轻量紧凑未来表征与无泄漏联合训练**

直接预测像素级未来视频不仅计算昂贵，还会把大量模型容量消耗在与操作无关的外观纹理重建上。CogWAM 改用冻结的 DINOv3 ViT-B/16 编码器将当前与未来（步长 16 帧）多视角图像映射为紧凑特征 $\mathcal{Z}_t$ 与 $\mathcal{Z}_{t+H}$，并用 30 层的混合 Transformer（MoT）实例化世界流（442M，宽 512）与动作流（1.01B，宽 1024）。两流共享当前视觉锚点 $\mathcal{Z}_t$ 并通过多模态自注意力交互，同时保留各自独立的交叉注意力与前馈网络，分别以 $\bm{H}_t^w$ 和 $\bm{H}_t^a$ 为条件通过流匹配预测未来特征和连续动作块（动作视界 $H=25$）。

为防止动作流在训练时偷看未来信息导致训练-推理失配，模型在 MoT 训练阶段施加了结构化注意力掩码，严格禁止动作词元关注未来潜在词元。因此，未来 DINOv3 预测纯粹作为训练期的物理表征协同目标，推理时可以直接裁剪整个世界流与未来编码路径，仅凭当前 DINOv3 特征和动作流完成高频闭环控制。

### 损失函数 / 训练策略
CogWAM 联合优化动作流匹配损失 $\mathcal{L}_{\mathrm{action}}$、未来潜在流匹配损失 $\mathcal{L}_{\mathrm{world}}$ 以及语义状态预测损失 $\mathcal{L}_{\mathrm{sem}}$。动作与世界分支均采用偏移均匀流时间调度（$\sigma = su / (1+(s-1)u)$，$s=5.0$）对高斯噪声与目标进行线性插值，并回归速度场 $\bm{\epsilon} - \bm{x}_0$；语义分支则在全部样本上计算 `KEEP`/`UPDATE` 分类交叉熵 $\mathcal{L}_{\mathrm{dec}}$，并仅在标注为 `UPDATE` 的帧上叠加记忆增量与活跃子任务的自回归交叉熵 $\mathcal{L}_{\mathrm{gen}}$：

$$
\mathcal{L} = \mathcal{L}_{\mathrm{action}} + \lambda_{\mathrm{world}}\mathcal{L}_{\mathrm{world}} + \lambda_{\mathrm{sem}}\left(\mathcal{L}_{\mathrm{dec}} + \mathbf{1}[d_t^\star = \texttt{UPDATE}]\mathcal{L}_{\mathrm{gen}}\right),
$$

其中权重设为 $\lambda_{\mathrm{world}} = 1.0$、$\lambda_{\mathrm{sem}} = 0.005$。为解决状态条件化带来的两大训练痛点，作者设计了两项关键策略：
- **边界感知语义采样**：由于语义跃迁极为稀疏（合格重规划帧中仅 9.19% 为 `UPDATE`），作者构建独立的语义数据流，在每个设备上按 1:1:1 比例抽取 `UPDATE` 帧、跃迁边界前后一个重规划间隔的难例 `hard KEEP` 帧以及随机 `KEEP` 帧（每卡 6 条，各 2 条），迫使模型精准定位阶段边界；物理批次（全局 768）则保持原始演示分布按帧采样以防长程任务被欠采样。
- **渐进语义条件化**：为缓解训练用真值标注状态、推理用模型预测状态导致的暴露偏差，训练中以递增概率 $\rho_k$（前 30k 步为 0，40k 步升至 0.2，50k 步升至 0.5）将输入给 WORLD/ACTION 查询的语义上下文替换为模型自身预测状态 $\widehat{S}_t$，而语义分支的监督目标仍保持真值标注。

离线阶段标注仅在训练前使用 GPT-5.6 Sol 配合预定义阶段清单生成一次（对未标注间隙做规范化吸收以防产生伪跃迁），训练与推理期不调用外部大模型。完整模型（含 85.7M 冻结教师共 4.27B 参数，可训练 4.19B）在 8×8 NVIDIA H20 上训练 50,000 步，VLM 学习率 $1\times 10^{-5}$，查询与动作模块学习率 $1\times 10^{-4}$；推理采用 20 步 Euler 求解器（无 CFG），每 10 帧重规划一次。

## 实验关键数据

### 主实验
在 RoboDojo 42 项多任务仿真基准（表 1）和 BiCoord 18 项长程双臂操作基准（表 2）上，CogWAM 均在无额外机器人动作数据预训练的设定下取得显著领先，并超越多款经过大规模具身预训练的 VLA 基线。

**表 1：RoboDojo 多任务评测对比（Score / Success Rate，%）**

| 方法 | 是否含机器人预训练 | Generalization | Precision | Long-Horizon | Memory | Open | Average |
|---|---|---|---|---|---|---|---|
| $\pi_{0.5}$ | 是 | 13.38 / 8.17 | 12.40 / 5.50 | 23.54 / 14.67 | 5.89 / 4.67 | 1.98 / 1.67 | 11.44 / 6.93 |
| Hy-Embodied-0.5-VLA | 是 | 11.78 / 8.39 | 13.81 / 8.00 | 25.74 / 14.92 | 13.37 / 12.11 | 0.65 / 0.58 | 13.07 / 8.80 |
| GalaxeaVLA (G0.5) | 是 | 18.46 / 12.83 | 28.25 / 20.42 | 44.12 / 32.25 | 8.61 / 7.33 | 1.73 / 1.58 | 20.23 / 14.88 |
| DM0.5 | 是 | 15.77 / 10.95 | 24.82 / 16.75 | 33.70 / 19.50 | 47.74 / 47.44 | 2.43 / 2.08 | 24.90 / 19.34 |
| Fast-WAM | 否 | 2.33 / 1.11 | 1.96 / 0.00 | 9.14 / 5.17 | 3.55 / 3.44 | 0.42 / 0.42 | 3.48 / 2.03 |
| StarVLA-$\alpha$ | 否 | 3.94 / 2.33 | 9.90 / 4.33 | 14.15 / 6.50 | 3.34 / 2.44 | 0.67 / 0.58 | 6.40 / 3.24 |
| X-WAM | 否 | 7.39 / 3.33 | 6.72 / 1.83 | 17.47 / 9.08 | 6.32 / 4.67 | 0.57 / 0.25 | 7.69 / 3.83 |
| Fast-WAM + CogWAM Interface | 否 | 12.28 / 9.00 | 19.61 / 13.50 | 23.69 / 14.75 | 9.17 / 8.00 | 1.93 / 1.75 | 13.33 / 9.40 |
| **CogWAM (Ours)** | **否** | **15.53 / 12.17** | **24.45 / 19.00** | **28.14 / 19.00** | **7.65 / 6.33** | **2.05 / 2.00** | **15.56 / 11.70** |

**表 2：BiCoord 18 项长程双臂操作评测（SSR / SR，%，展示 6 项最长轨迹任务与 18 任务均值）**

| 方法 | Clean Table | Cook | Exchange Mics | Exchange Pots | Match Blocks | Put Objects Cabinet | Average (18 Tasks) |
|---|---|---|---|---|---|---|---|
| RDT | 17.5 / 0.0 | 31.0 / 9.0 | 35.0 / 23.0 | 96.0 / 92.0 | 7.0 / 1.0 | 49.0 / 31.0 | 34.8 / 16.9 |
| OpenVLA-OFT | 25.0 / 2.0 | 25.0 / 10.0 | 67.5 / 66.0 | 56.0 / 53.0 | 8.7 / 5.0 | 49.5 / 26.0 | 36.5 / 23.1 |
| $\pi_0$ | 46.2 / 6.0 | 29.5 / 14.0 | 59.5 / 52.0 | 60.5 / 52.0 | 18.7 / 8.0 | 24.0 / 6.0 | 43.2 / 27.2 |
| $\pi_{0.5}$ | 61.5 / 24.0 | 48.0 / 31.0 | 62.0 / 55.0 | 68.0 / 61.0 | 15.0 / 6.0 | 58.5 / 42.0 | 50.8 / 35.6 |
| **CogWAM (Ours)** | **80.0 / 50.0** | **77.5 / 52.0** | 56.5 / 49.0 | 76.5 / 70.0 | 17.3 / 7.0 | **84.0 / 74.0** | **58.0 / 43.8** |

在双臂 AgileX PIPER 真机部署中，CogWAM 在 6 项多阶段桌面任务上取得 94/120（78.3%）的成功率（其中 Place Objects 20/20、Put in Drawer 与 Fill Pen Holder 均 18/20、Block Sorting 5/20），在空间位置、物体外观、干扰物与新物体四类分布偏移下共取得 72/120（60.0%）的成功率。

### 消融实验

**表 3：RoboDojo 逐步分解消融（Score / SR，%）**

| 配置 | Gen. | Prec. | Long-H. | Mem. | Open | Avg. | 说明 |
|---|---|---|---|---|---|---|---|
| Action MoT | 8.00 / 5.20 | 18.20 / 12.60 | 21.62 / 12.00 | 3.50 / 2.00 | 2.10 / 1.90 | 10.68 / 6.74 | 仅动作监督的 MoT 基线 |
| MoT (+DINO 未来预测) | 11.73 / 8.83 | 21.24 / 14.00 | 21.88 / 13.64 | 5.72 / 4.67 | 1.05 / 1.00 | 12.32 / 8.43 | 未来预测主要提升感知与精度 |
| **CogWAM (+语义接口)** | **15.53 / 12.17** | **24.45 / 19.00** | **28.14 / 19.00** | **7.65 / 6.33** | **2.05 / 2.00** | **15.56 / 11.70** | 语义接口显著拉升长程与全维表现 |

**表 4：真机 Place in Bag 语义更新策略部署开销对比（RTX 5090，30 Hz 控制 / 333 ms 重规划预算）**

| 更新策略 | 总调用次数 | 状态重生成次数 $\downarrow$ | 平均延迟 (ms) $\downarrow$ | 每步解码词元 $\downarrow$ | 跃迁延迟 (ms) $\downarrow$ |
|---|---|---|---|---|---|
| Synchronous（同步每步更新） | 65.4 | 65.4 | 927.8 | 45 | 152 |
| Asynchronous (1 Hz 异步刷新) | 22.1 | 22.1 | 309.3 | 45 | 502 |
| **Event-triggered (Ours)** | 65.4 | **4.0** | **146.7** | **0**（KEEP 步） | **152** |

### 关键发现
- **未来预测与语义接口各司其职**：表 3 显示，从 Action MoT 加入 DINO 未来特征预测主要提升 Generalization（+3.73 Score）和 Precision（+3.04 Score），但对 Long-Horizon 几乎无改善（+0.26）；而进一步引入 CogWAM 语义接口后，Long-Horizon 暴涨 +6.26 Score，且全维度均受益，印证了“世界模型强化视觉几何表征、语义状态消除长程条件动作不确定性”的分工。
- **接口具备极强的跨架构迁移性**：将该语义接口直接嫁接到基于 Wan2.2-TI2V-5B 视频骨干的 Fast-WAM 上，不改动其底层预测结构，RoboDojo 平均 Score/SR 即从 3.48/2.03% 飙升至 13.33/9.40%（Precision +17.65、Long-Horizon +14.55）。同时，CogWAM 仅用从头训练的 0.44B DINOv3 世界流就在总分上进一步超越 5B 视频骨干的 Fast-WAM 变体（仅 Memory 略弱），凸显了控制相关紧凑表征的效率优势。
- **更新时机比更新频率更重要**：在仿真与真机对比中，同步每步重生成在性能上并未超过异步更新，却在真机上造成 927.8 ms 延迟（超出 333 ms 预算 2.8 倍）；事件驱动策略将重生成次数压低 16.4 倍（65.4 → 4.0），同时把推理延迟降至 146.7 ms 且维持 152 ms 的最短跃迁延迟。
- **细粒度双臂协调与极难精度任务仍是短板**：在 BiCoord 的部分低层双臂配合任务（如 Exchange Mics、Sweep Block）以及真机 Block Sorting（5/20）上提升有限或成功率偏低，说明高层语义对齐无法替代底层精细接触与灵巧操作能力。

## 亮点与洞察
- **用梯度对齐测量验证接口设计**：作者没有停留在直觉假设，而是实测了共享 VLM 主干内世界与动作梯度的逐层余弦对齐度与幅值比，用数据清晰揭示了“视觉塔高度共享、语言深层方向分歧”的现象，直接支撑了分离 WORLD/ACTION 查询的设计合理性。
- **将 System-2 推理内化为单步判别 + 稀疏自回归**：相比把大模型作为外部调度器反复重规划或纠偏的代理式架构，CogWAM 通过末层隐状态直接输出 `KEEP`/`UPDATE` 判别，把昂贵的自回归生成严格约束在 4 次/回合的真实阶段边界上，兼顾了实时性与响应精度。
- **可迁移的模块化语义接口**：在 Fast-WAM 上的成功迁移表明，“持久事件状态 + 进度条件化双查询 + 边界感知采样与渐进条件化”可以作为即插即用的中间层，迁移到任意基于视频或潜在空间的世界动作模型乃至长程具身导航策略中。

## 局限与展望
- **只增不改的语义状态无法自我纠错**：作者坦承当前语义状态 $m_t$ 为只追加（append-only）结构，一旦在执行中发生误判（例如抓取失败却错误记录已完成），后续无法回滚或修正已写入的语义错误；引入不确定性感知的状态修订与失败恢复机制是重要改进方向。
- **依赖预定义阶段清单的离线标注**：训练期语义边界监督依赖 GPT-5.6 Sol 结合人工预定义的有序阶段清单进行离线对齐，对于无固定阶段结构或高度开放的探索性任务扩展成本较高，未来可探索无清单的自监督事件发现。
- **消融未能完全拆解当前子任务与历史记忆的独立贡献**：表 5 的 MoT → CogWAM 一次性加入了完整的语义接口，尚未单独消融“仅当前子任务条件化”与“累积已完成事件记忆”的各自增益；此外，在 Memory 维度上 CogWAM（7.65/6.33）明显低于拥有大规模具身预训练的 DM0.5（47.74/47.44），说明仅靠语言摘要仍难以覆盖高度视觉依赖的短期记忆任务。

## 相关工作与启发
- **vs Fast-WAM**：Fast-WAM 同样在推理期移除世界预测分支，仅将未来视频生成作为训练协同目标，但缺乏任务进度建模；CogWAM 不仅用更轻量的 DINOv3 特征替代 5B 视频骨干，还证明其语义接口可直接赋予 Fast-WAM 近 4 倍的性能提升。
- **vs $\pi_{0.5}$ / Hi Robot / SeqVLA**：这些层次化或完成度感知 VLA 聚焦于高层子任务推理与语义分解，但未将任务进度耦合进预测性世界建模；CogWAM 通过共享语义状态与分离的 WORLD/ACTION 查询，实现了认知推理与物理动态预测的双向对齐。
- **vs HarnessWAM / VLAs-as-Tools**：此类代理式 System-1/System-2 系统将 VLM 作为外部管理者频繁规划、路由或修正底层策略，延迟高且与底层表征割裂；CogWAM 把语义状态直接压缩进端到端世界动作接口内，在单次前向中完成事件判别，显著降低了真机闭环开销。

## 评分
- 新颖性: ⭐⭐⭐⭐☆ 事件驱动持久语义状态与进度条件化双查询接口设计简洁精准，有效切中 VLA 与 WAM 融合中的时间尺度与表征对齐痛点。
- 实验充分度: ⭐⭐⭐⭐⭐ 覆盖 RoboDojo、BiCoord 两大仿真基准与双臂真机及分布偏移评测，并辅以跨架构迁移、更新策略延迟实测与逐层梯度对齐定量分析。
- 写作质量: ⭐⭐⭐⭐⭐ 问题定义清晰，论点与实验证据高度闭环，且对模块归因边界和局限性表述克制诚实。
- 价值: ⭐⭐⭐⭐⭐ 提供的语义接口具备跨 WAM 架构的通用复用价值，真机 16.4 倍重生成压缩对实时长程具身控制具有直接工程参考意义。

<!-- RELATED:START -->

<div class="related-papers" markdown="1">

## 相关论文

- [\[ICLR 2027\] World Action Modeling with Progressive Visual Planning](world_action_modeling_with_progressive_visual_planning.md)
- [\[ICLR 2027\] Perceive, Predict, and Plan: A Unified World Action Model for Egocentric Dexterous Manipulation](perceive_predict_and_plan_a_unified_world_action_model_for_egocentric_dexterous_.md)
- [\[ICLR 2027\] Do Robotic World Models Really Follow Actions? Diagnosing and Aligning Action-Conditioned Generation for Policy Learning](do_robotic_world_models_really_follow_actions_diagnosing_and_aligning_action-con.md)
- [\[ICLR 2026\] ENACT: Evaluating Embodied Cognition with World Modeling of Egocentric Interaction](../../ICLR2026/robotics/enact_evaluating_embodied_cognition_with_world_modeling_of_egocentric_interactio.md)
- [\[ICLR 2027\] FlowWAM: Optical Flow as a Unified Action Representation for World Action Models](flowwam_optical_flow_as_a_unified_action_representation_for_world_action_models.md)

</div>

<!-- RELATED:END -->
