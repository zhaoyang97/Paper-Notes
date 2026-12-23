---
title: >-
  [论文解读] World Action Modeling with Progressive Visual Planning
description: >-
  [ICLR 2027][机器人][世界动作模型] 本文提出渐进式世界动作模型 ProWAM，在视频生成主干中原生预测按相对任务进度索引的稀疏视觉子目标序列，并通过非对称注意力与单步 KV 缓存高效引导低层动作块去噪，在 LIBERO-Plus（85.8%）、随机化 RoboTwin（75.7%）以及真实世界零样本操作（70.0%）上取得显著的分布外泛化提升。
tags:
  - "ICLR 2027"
  - "机器人"
  - "世界动作模型"
  - "渐进式视觉规划"
  - "视觉子目标"
  - "长程机器人操作"
  - "Transformer"
---

[![在线阅读](https://img.shields.io/badge/%E5%9C%A8%E7%BA%BF%E9%98%85%E8%AF%BB-papernotes.org-1f6feb?style=flat-square&logo=readthedocs&logoColor=white)](https://papernotes.org/ICLR2027/robotics/world_action_modeling_with_progressive_visual_planning/)  
📖 在 [papernotes.org](https://papernotes.org/ICLR2027/robotics/world_action_modeling_with_progressive_visual_planning/) 阅读本文：支持目录导航、公式/图表渲染与全站搜索。

# World Action Modeling with Progressive Visual Planning

**会议**: ICLR 2027  
**arXiv**: [2610.02508](https://arxiv.org/abs/2610.02508)  
**OpenReview**: [https://openreview.net/forum?id=HdtDzNLZoY](https://openreview.net/forum?id=HdtDzNLZoY)  
**论文**: [Project Page](https://sii-ferenas.github.io/ProWAM-page)  
**领域**: 机器人  
**关键词**: 世界动作模型, 渐进式视觉规划, 视觉子目标, 长程机器人操作, 混合 Transformer  
**网页版**: [https://papernotes.org/ICLR2027/robotics/world_action_modeling_with_progressive_visual_planning/](https://papernotes.org/ICLR2027/robotics/world_action_modeling_with_progressive_visual_planning/)  

## 一句话总结
本文提出渐进式世界动作模型 ProWAM，在视频生成主干中原生预测按相对任务进度索引的稀疏视觉子目标序列，并通过非对称注意力与单步 KV 缓存高效引导低层动作块去噪，在 LIBERO-Plus（85.8%）、随机化 RoboTwin（75.7%）以及真实世界零样本操作（70.0%）上取得显著的分布外泛化提升。

## 研究背景与动机
视觉-语言-动作模型（VLA）主要依赖视觉-语言预训练提供的语义先验，但在机器人控制上依然高度依赖昂贵的大规模真机示教数据。与之互补，世界动作模型（World Action Model, WAM）借助视频生成模型在大规模视频上习得的视觉动力学先验，通过联合预测未来视觉演化与物理动作，在数据效率和分布外泛化上展现出明显优势。

然而，现有 WAM 在「如何用未来视觉预测指导动作生成」这一问题上存在尖锐的效率与长程规划矛盾。全想象型 WAM（如 DreamZero、mimic-video）在推理时通过大模型迭代去噪生成稠密未来视频，虽能提供细腻的短期动力学指导，但计算开销巨大且容易累积视频伪影；零想象型 WAM（如 Fast-WAM）在推理阶段跳过未来帧生成以换取实时性，却失去了长程任务的显式视觉前瞻；折中方案（如 Image-WAM）仅预测动作视界末端的单一目标帧，只告诉策略「终点在哪」，却没有刻画通往终点的中间演化路径。另一方面，传统分层规划方法往往需要独立的高层目标生成器或在线轨迹搜索，既增加系统复杂度，又容易在模块之间产生误差级联。

本文的目标是在统一、端到端的 WAM 架构内同时兼顾长程视觉规划能力、大规模无动作视频的可扩展预训练以及闭环控制所需的低延迟推理。**核心 idea：将单一终态预测拓展为按相对任务进度 $r \in [0, 1]$ 索引的稀疏视觉子目标序列，直接嵌入视频专家的潜空间并通过非对称注意力与单步 KV 缓存向动作专家提供显式、可动态重锚定的中间视觉导航。**

## 方法详解

### 整体框架
ProWAM 基于预训练图生视频流匹配模型 Wan2.2-TI2V-5B 构建，采用视觉-动作混合 Transformer（Mixture-of-Transformers, MoT）架构，包含负责视觉动力学与子目标预测的视频专家 $\mathcal{V}$，以及负责输出连续动作块的轻量级扩散动作专家 $\mathcal{A}$。给定语言指令和当前观测帧，模型在训练时联合对近期过渡视频潜变量、渐进式视觉子目标槽位以及动作块执行流匹配去噪；在闭环推理时，模型仅运行一次视频专家即可提取并缓存稀疏子目标的键值对（KV）特征，随后在多步动作去噪中复用该缓存，避免昂贵的稠密视频迭代生成。

```mermaid
%%{init: {'flowchart': {'rankSpacing': 24, 'nodeSpacing': 28, 'padding': 6, 'wrappingWidth': 400}}}%%
flowchart TD
    A["输入：当前观测帧 + 语言指令"] --> B["相对进度子目标参数化<br/>按 r∈(0,1] 采样并拼接至视频潜序列"]
    B --> C["进度条件调制<br/>正弦编码 + MLP 注入 adaLN 偏置"]
    C --> D["非对称视觉-动作耦合<br/>MoT 共享注意力 + 结构化可见性掩码"]
    D -->|训练阶段：联合流匹配| E["输出：过渡视频 + 子目标 + 动作块"]
    D -->|推理阶段| F["单步子目标缓存推理<br/>视频专家单次前向缓存子目标 KV"]
    F --> G["动作专家 T 步轻量去噪 → 闭环执行动作块"]
```

### 关键设计

**1. 相对进度子目标参数化：用归一化进度坐标统一不同长度轨迹的中间里程碑**

仅预测任务终态帧（Final-Goal Prediction, FGP）无法说明中间如何接近、抓取或放置物体，而按固定帧间隔采样又难以适配长短不一的操作轨迹。为此，ProWAM 引入相对当前观测的归一化进度坐标 $r \in [0, 1]$，其中 $r=0$ 对应当前帧 $\tau_0$，$r=1$ 对应示教终点 $\tau_{\mathrm{end}}$。给定 $k$ 个单调递增的进度值 $0 < r_1 < \dots < r_k \le 1$，第 $i$ 个子目标对应的帧索引为：

$$\tau(r_i) = \tau_0 + \left\lfloor r_i (\tau_{\mathrm{end}} - \tau_0) \right\rceil, \qquad i = 1, \dots, k$$

每个被选中的未来帧由冻结的 VAE 独立编码为潜变量槽位 $\bm{\mathsfit{G}}_i$，并直接拼接在当前清洁观测帧 $\bm{\mathsfit{X}}_0$ 和近期过渡片段潜变量之后，构成统一的视觉序列 $\bm{\mathsfit{Z}} = [\bm{\mathsfit{X}}_0 \,\|\, \bm{\mathsfit{X}}_1, \dots, \bm{\mathsfit{X}}_{f/4-1} \,\|\, \bm{\mathsfit{G}}_1, \dots, \bm{\mathsfit{G}}_k]$。训练时子目标数量 $k$ 从 $\{1, \dots, K_{\max}\}$ 中随机采样；闭环推理时每次重规划都将最新观测重新锚定为 $r=0$，从而使同一套参数化能自然覆盖任意任务阶段与不同轨迹长度。

**2. 进度条件调制：让共享权重的视频专家按需生成任意进度与数量的子目标**

子目标槽位与普通视频潜帧共享同一套视频专家权重和旋转位置编码（子目标注入零化旋转位置以相对于首帧定位），仅靠序列位置无法区分不同子目标对应的真实时间跨度。ProWAM 将每个子目标的进度标量 $r_i \in [0, 1]$ 经过正弦位置编码与两层 MLP 映射为自适应层归一化（adaLN）调制偏置 $\Delta_{\mathrm{mod}}(r_i)$，直接叠加到标准的流匹配时间步调制向量上：

$$\text{mod}(\bm{\mathsfit{G}}_i) = \text{mod}(t) + \Delta_{\mathrm{mod}}(r_i)$$

这种轻量级调制将每个子目标显式锚定到相对当前观测的特定阶段。配合训练时的随机 $k$ 采样与覆盖式进度采样，模型在推理阶段无需修改网络结构即可灵活切换子目标数量（如 $k=1$ 到 $k=6$）和近/中/远期进度排布。

**3. 非对称视觉-动作耦合：保护视频生成先验并支持无动作视频预训练**

若允许视频专家在联合微调时自由关注动作 token，预训练视频主干的视觉动力学表征容易被有限的机器人示教分布破坏，也难以直接利用海量无动作视频。ProWAM 采用共享注意力头的 MoT 架构，通过三组结构化可见性掩码严格约束跨专家信息流：在子目标规划内部，所有子目标槽位之间双向自注意力并关注当前观测（$\bm{\mathsfit{G}} \leftrightarrow \bm{\mathsfit{G}}, \bm{\mathsfit{G}} \to \bm{\mathsfit{X}}_0$），使各阶段里程碑共享上下文而非孤立预测；在过渡片段生成中，视频帧之间双向交互并同时以当前观测和子目标为锚点（$\bm{\mathsfit{X}} \leftrightarrow \bm{\mathsfit{X}}, \bm{\mathsfit{X}} \to \{\bm{\mathsfit{X}}_0, \bm{\mathsfit{G}}\}$），保证局部视频演化与长期计划一致；在视觉-动作接口上，视频分支完全屏蔽动作 token（$\bm{\mathsfit{X}} \not\to \bm{A}$），而动作 token 双向交互并交叉关注由当前帧与全部子目标组成的视觉上下文链 $\mathcal{C}(\bm{\mathsfit{Z}}) = \{\bm{\mathsfit{X}}_0\} \cup \{\bm{\mathsfit{G}}_1, \dots, \bm{\mathsfit{G}}_k\}$。这一非对称设计既让动作策略直接锚定在多步视觉规划上，又保证视频主干拥有完全独立于动作的前向通道。

**4. 单步子目标缓存推理：以约 10 倍更少的视频前向次数实现闭环控制**

朴素联合去噪需要在 $T=10$ 个扩散步中每步都同步调用庞大的 5B 视频专家与动作专家，造成严重延迟。作者发现动作生成并不依赖像素级逼真的终态画面，单步视频专家前向所提取的粗糙子目标表征已足以保留关键场景几何、物体交互和空间转移信息。因此，ProWAM 在推理时将两路解耦：每次重规划仅执行一次视频专家前向以预测子目标并缓存其 KV 特征，随后动作专家在全部 $T$ 步动作去噪中复用该固定缓存，直到执行完当前动作块并获得新观测后再刷新缓存。这将视频专家计算量压缩约 10 倍，在保持与完整联合去噪相当甚至更高分布外成功率的同时大幅降低延迟。

### 损失函数 / 训练策略
视频专家（含过渡视频与子目标）和动作专家采用相互独立采样的流匹配时间步 $t, t' \sim \mathcal{U}[0, 1]$，总训练目标为三项速度回归均方误差的加权和：

$$\mathcal{L}_{\mathrm{final}} = \lambda_{\mathrm{video}} \mathcal{L}_{\mathrm{video}} + \lambda_{\mathrm{sub}} \mathcal{L}_{\mathrm{sub}} + \lambda_{\mathrm{act}} \mathcal{L}_{\mathrm{act}}$$

其中默认权重均设为 $1.0$。训练分为清晰的两阶段以最大化无动作视频数据的可扩展性：第一阶段（无动作视频预训练）冻结 T5 文本编码器与 VAE，仅优化视频专家的 $\mathcal{L}_{\mathrm{video}} + \mathcal{L}_{\mathrm{sub}}$；通用机器人视频预训练在 DROID（60%）、AgiBot-Beta（30%）与 OpenX-Embodiment 57 项任务（10%）混合数据上进行，采用 512×512 自适应多视角拼图（保留宽高比加黑边）与最多 $K=8$ 个覆盖采样 sub-goal，在 128 张 H100 上训练约 79k 步（全局 batch size 256，学习率 $1\times 10^{-5}$）。下游适配同样先做短暂的视频冷启动微调，再进入第二阶段（联合视觉-动作微调），挂载动作 DiT 并采用差异化学习率（动作头 $1\times 10^{-4}$、视频专家 $5\times 10^{-5}$）在机器人示教上联合优化 $\mathcal{L}_{\mathrm{final}}$。

## 实验关键数据

### 主实验
ProWAM 在 LIBERO / LIBERO-Plus（单臂零样本扰动）、RoboTwin（双臂仅在干净场景训练、随机化场景测 OOD）、RoboCasa365（365 项厨房长程任务）及 Franka FR3 真机零样本（统一在 DROID 上训练，测试 4 项未见真机任务）上全面评估，主结果汇总如下（指标均为任务平均成功率 SR %）：

| 基准 / 评测设置 | 指标 | 本文 (ProWAM) | 本文 (ProWAM-Base) | 之前 SOTA / 最强基线 | 相对/绝对提升 |
|---|---|---|---|---|---|
| LIBERO (ID) | SR (%) | 98.8 | 99.2 | 99.2 (Being-H0.7) | 持平饱和水平 |
| LIBERO-Plus (OOD 零样本) | SR (%) | **85.8** | 80.3 | 83.1 (Image-WAM) | +2.7 绝对 (+3.2%) |
| RoboTwin Clean (ID) | SR (%) | 85.8 | 87.6 | 85.0 (Image-WAM) | +0.8 绝对 |
| RoboTwin Random (OOD) | SR (%) | **75.7** | 67.4 | 55.7 (MV-WAM) | +20.0 绝对 (+35.9%) |
| RoboCasa365 Overall | SR (%) | 48.1 (第 4 名) | - | 58.1 (Paimon-0) / 46.6 (ABot-M0.6) | 显著超越同类世界模型基线 |
| RoboCasa365 Composite-Unseen | SR (%) | 18.2 | - | 36.7 (Paimon-0) / 9.0 (WorldDreamer) | 远超既有 WAM 基线 |
| 真机零样本 Franka FR3 (4 任务) | SR (%) | **70.0** (5B) | - | 55.0 (DreamZero, 14B) / 50.0 ($\pi_{0.5}$, 3B) | +15.0 绝对 (+27.3%) |

此外，在附录的 ABC 双臂 `put-bottles-in-bin` 严格闭环评测（20 个世界、放完 6 个瓶子才算成功）中，ProWAM 达到 35.0% 严格成功率与 4.85/6 平均放置数，明显高于 ABC 官方策略的 5.0% 与 4.10/6。

### 消融实验
以下汇总了 LIBERO 上关于 KV 缓存推理与显式子目标条件的消融（表 12），以及 RoboTwin 上关于推理策略、子目标数量 $k$ 与进度规划视界的消融（图 4 与正文 §4.4）：

| 实验维度 | 配置 | ID SR (%) | OOD SR (%) | 计算量 / 延迟 | 说明 |
|---|---|---|---|---|---|
| 推理缓存与显式子目标 (LIBERO) | ProWAM (Joint-10) | 99.0 | 85.8 | 113.4 TFLOPs | 10 步同步视频-动作联合去噪 |
| 推理缓存与显式子目标 (LIBERO) | ProWAM (KV-3) | 98.8 | 85.6 | 20.6 TFLOPs | 3 步视频去噪后缓存 KV |
| 推理缓存与显式子目标 (LIBERO) | ProWAM (KV-1，默认) | 98.8 | **85.8** | **15.1 TFLOPs** | 单步缓存降低 86.7% 计算量，OOD 无损 |
| 推理缓存与显式子目标 (LIBERO) | ProWAM-Light (无显式子目标) | 98.6 | 80.3 | 13.8 TFLOPs | 掩蔽子目标 token，OOD 骤降 5.5 个百分点 |
| 推理加速对比 (RoboTwin, H100) | 朴素联合去噪 | - | 72.4 | 115.5 TFLOPs / 581 ms | 16 步动作块推理 |
| 推理加速对比 (RoboTwin, H100) | ProWAM KV-Cache (默认) | 85.8 | **75.7** | **18.7 TFLOPs / 313 ms** | 计算量降 84%、延迟降 46%，OOD 反升 3.3 |
| 子目标数量 (RoboTwin) | $k=1$ / $k=4$ | ~86 | 73.8 / **75.7** | 15.2 / 18.7 TFLOPs | $k$ 从 1 增至 4 仅增 3.5 TFLOPs，$k=4$ 最优 |
| 规划视界 (RoboTwin) | Far ($r\in[0.5,0.9]$) | ~86 | 68.4 | 18.7 TFLOPs | 远期目标留下较大未引导执行缺口 |
| 规划视界 (RoboTwin) | Mid ($r\in[0.3,0.7]$) | ~86 | 70.2 | 18.7 TFLOPs | 中期目标略有提升 |
| 规划视界 (RoboTwin) | Near ($r\in[0.1,0.5]$，默认) | ~86 | **75.7** | 18.7 TFLOPs | 近期目标提供更紧密视觉锚定，较 Far +7.3 |

### 关键发现
- **无动作视频预训练是分布外鲁棒性的核心驱动力**：对比 ProWAM 与跳过阶段 1 的 ProWAM-Base，两者在域内（LIBERO 98.8% vs 99.2%，RoboTwin Clean 85.8% vs 87.6%）几乎持平，但一旦面临视觉扰动或域随机化，ProWAM 在 LIBERO-Plus 上高出 5.5 个百分点、在 RoboTwin Random 上高出 8.3 个百分点，证明在无动作视频上习得的子目标规划先验能有效迁移到控制策略。
- **显式子目标条件不可被隐式主干表征替代**：即便使用完全相同的预训练视频主干，屏蔽子目标 token 的 ProWAM-Light 在 LIBERO-Plus 上仍比 KV-1 掉点 5.5（80.3% vs 85.8%），而计算量仅省下 1.3 TFLOPs；在 RoboTwin 上即使只用 $k=1$（15.2 TFLOPs），ProWAM 也能拿到 73.8% OOD 成功率，远超算力相近的零想象方法 Fast-WAM（13.2 TFLOPs，6.3%）。
- **近程密集子目标显著优于远程稀疏目标**：在 RoboTwin 上从 Far 切换到 Near 带来 +7.3 个百分点的单调 OOD 增益，说明对闭环动作块而言，距离当前状态更近的视觉里程碑能提供更紧致的几何约束，减少中间自由漂移。
- **策略对纹理模糊鲁棒，但对关键接触几何敏感**：Cube Stacking 的失败案例分析表明，单步去噪产生的纹理粗糙不会破坏控制，但一旦生成子目标中两个方块的接触边界模糊粘连，夹爪便会提前偏心松开导致掉落。

## 亮点与洞察
- **用相对进度坐标统一长短程视觉规划**：将 $r \in [0, 1]$ 定义为「相对当前观测的剩余进度」而非绝对时间戳，使子目标天然具备闭环重锚定能力；随着机器人不断推进，模型自动聚焦于剩余阶段的关键状态，避免了绝对时间索引在不同执行速度下失准的问题。
- **单步 KV 缓存打破「想象精度 vs 控制延迟」的传统假设**：论文系统验证了 1 步、3 步与 10 步子目标去噪对策略的影响，证明低层控制只需粗糙但几何一致的视觉规划特征而非高清视频，这为所有基于扩散视频模型的具身策略提供了直接可复用的推理加速范式。
- **非对称 MoT 掩码实现数据形态的解耦扩展**：通过 $\bm{\mathsfit{X}} \not\to \bm{A}$ 切断动作梯度对视觉主干的干扰，使团队能够先用大规模异构无动作视频（DROID + AgiBot + OpenX）灌注世界动力学与任务进度先验，再用少量干净示教快速绑定动作空间，在 RoboTwin 上仅靠干净动作数据加随机化无动作视频就实现 75.7% 的强随机化泛化。
- **自适应多视角拼图接口**：通过 1/2/3/4 视角自动等比缩放拼图（letterbox），让单一视频主干无缝吸收不同相机配置的数据集，这一工程设计易于迁移到跨本体具身预训练框架中。

## 局限与展望
- **推理时的子目标排布仍需人工指定**：虽然模型支持推理期任意切换 $k$ 与进度序列 $r_1, \dots, r_k$，但不同基准上最优配置差异明显（LIBERO 用 $k=1, \{0.7\}$，RoboTwin 用 $k=4, [0.1, 0.5]$，RoboCasa365 用 $k=6, [0.3, 0.9]$），尚未能根据任务阶段或复杂度自适应决策子目标数量与位置。
- **接触密集型任务的几何精度瓶颈**：失败案例显示单步子目标在精细接触边界（如方块堆叠、ABC 最后一瓶抓取）上仍可能出现模糊，进而误导动作头；未来可探索针对关键接触阶段触发多步自适应去噪，或引入 3D/深度几何约束提升子目标边界清晰度。
- **评测规模与模型扩展性有待进一步验证**：真机零样本评测仅覆盖 4 项桌面任务（每项 5 次试跑），长程灵巧操作（如柔性物体或高自由度灵巧手）尚未涉及；同时当前仅基于 5B 视频主干验证，更大规模主干与互联网人类视频预训练的缩放规律仍待探索。
- **正文与榜单排名表述存在轻微不一致**：论文引言与 4.2 节正文称 RoboCasa365 排名第二，而摘要与表 3、表 11 的最新榜单数据（2026-10-01）显示其实际排名第 4（48.1%），阅读和引用时应以表 3/11 的最新榜单结果为准。

## 相关工作与启发
- **vs DreamZero / mimic-video（全想象 WAM）**：它们在推理期完整去噪稠密未来视频片段，短期动力学精细但计算开销极高（DreamZero 为 14B 参数）；ProWAM 改用单步缓存的稀疏进度子目标，以 5B 参数在真机零样本任务上反超 DreamZero 15.0 个百分点，同时大幅降低推理算力。
- **vs Fast-WAM（零想象 WAM）**：Fast-WAM 仅在训练时联合视频建模、推理时完全跳过未来预测以追求速度；ProWAM 证明仅增加极少量算力（如 $k=1$ 相比 Fast-WAM 仅多约 2 TFLOPs）保留显式子目标条件，即可在强视觉域随机化下带来数量级的 OOD 鲁棒性跃升（73.8% vs 6.3%）。
- **vs Image-WAM（单帧目标 WAM）**：Image-WAM 将动作生成锚定在单一末端目标帧上，缺乏中间过程分解；ProWAM 通过相对进度坐标将其推广为可变长度的渐进子目标序列，在 LIBERO-Plus 与 RoboTwin Random 上均取得显著优势。
- **vs HALO / $\pi_{0.7}$ 等分层 VLA**：分层 VLA 通常依赖独立的视觉/语言高层规划器，存在多阶段推理延迟与误差级联；ProWAM 将视觉规划直接内化为视频专家的原生潜槽位，通过共享注意力端到端耦合到动作去噪中。

## 评分
- 新颖性: ⭐⭐⭐⭐☆ 将相对进度索引的稀疏视觉子目标原生融入 WAM 并结合单步 KV 缓存，精准切中全想象与零想象之间的效率-长程规划权衡。
- 实验充分度: ⭐⭐⭐⭐⭐ 覆盖 LIBERO-Plus、RoboTwin、RoboCasa365、ABC 与 DROID 真机零样本五大场景，含先导 FGP 实验及详尽的算力/数量/视界消融。
- 写作质量: ⭐⭐⭐⭐☆ 动机清晰、公式与架构交代明白，附录超参和失败案例详实（仅 RoboCasa365 正文与表格排名描述有一处未同步的小瑕疵）。
- 价值: ⭐⭐⭐⭐⭐ 为机器人世界动作模型提供了兼具无动作视频可扩展性与实时闭环推理效率的实用范式，工程复用价值很高。

<!-- RELATED:START -->

<div class="related-papers" markdown="1">

## 相关论文

- [\[ICLR 2027\] CogWAM: Aligning Semantic Cognition with World Action Modeling via Event-Driven Interfaces](cogwam_aligning_semantic_cognition_with_world_action_modeling_via_event-driven_i.md)
- [\[ICLR 2027\] Perceive, Predict, and Plan: A Unified World Action Model for Egocentric Dexterous Manipulation](perceive_predict_and_plan_a_unified_world_action_model_for_egocentric_dexterous_.md)
- [\[ICLR 2027\] FlowWAM: Optical Flow as a Unified Action Representation for World Action Models](flowwam_optical_flow_as_a_unified_action_representation_for_world_action_models.md)
- [\[NeurIPS 2026\] Masked Visual Actions for Unified World Modeling](../../NeurIPS2026/robotics/masked_visual_actions_for_unified_world_modeling.md)
- [\[NeurIPS 2026\] Language-Conditioned World Modeling for Visual Navigation](../../NeurIPS2026/robotics/language-conditioned_world_modeling_for_visual_navigation.md)

</div>

<!-- RELATED:END -->
