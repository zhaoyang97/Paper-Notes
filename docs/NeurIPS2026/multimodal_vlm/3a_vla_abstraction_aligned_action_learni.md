---
title: >-
  [论文解读] 3A-VLA: Abstraction-Aligned Action Learning for Vision-Language Agents in 3D Game Worlds
description: >-
  [NeurIPS 2026][多模态VLM][具身智能] 针对 3D 开放世界与实时 PvP 竞技中高维视觉感知过载与长文本指令冗余的问题，3A-VLA 提出将意图抽象（IA 关键词）与环境语义抽象（ESA 空间-功能可负担性格栅）作为辅助监督，并设计基于对齐度量与自适应重加权（AAR）模块动态平衡动作模仿学习，在保持标准低延迟动作输出的同时显著提升了决策鲁棒性与跨游戏零样本泛化能力。
tags:
  - "NeurIPS 2026"
  - "多模态VLM"
  - "具身智能"
  - "视觉语言动作模型"
  - "意图抽象"
  - "环境语义抽象"
  - "自适应损失重加权"
---

[![在线阅读](https://img.shields.io/badge/%E5%9C%A8%E7%BA%BF%E9%98%85%E8%AF%BB-papernotes.org-1f6feb?style=flat-square&logo=readthedocs&logoColor=white)](https://papernotes.org/NeurIPS2026/multimodal_vlm/3a_vla_abstraction_aligned_action_learni/)  
📖 在 [papernotes.org](https://papernotes.org/NeurIPS2026/multimodal_vlm/3a_vla_abstraction_aligned_action_learni/) 阅读本文：支持目录导航、公式/图表渲染与全站搜索。

# 3A-VLA: Abstraction-Aligned Action Learning for Vision-Language Agents in 3D Game Worlds

**会议**: NeurIPS 2026  
**arXiv**: [2602.02212](https://arxiv.org/abs/2602.02212)  
**项目主页**: [https://3a-vla.github.io/](https://3a-vla.github.io/)  
**领域**: 多模态大模型  
**关键词**: 具身智能、视觉语言动作模型、意图抽象、环境语义抽象、自适应损失重加权  
**网页版**: [https://papernotes.org/NeurIPS2026/multimodal_vlm/3a_vla_abstraction_aligned_action_learni/](https://papernotes.org/NeurIPS2026/multimodal_vlm/3a_vla_abstraction_aligned_action_learni/)  

## 一句话总结
针对 3D 开放世界与实时 PvP 竞技中高维视觉感知过载与长文本指令冗余的问题，3A-VLA 提出将意图抽象（IA 关键词）与环境语义抽象（ESA 空间-功能可负担性格栅）作为辅助监督，并设计基于对齐度量与自适应重加权（AAR）模块动态平衡动作模仿学习，在保持标准低延迟动作输出的同时显著提升了决策鲁棒性与跨游戏零样本泛化能力。

## 研究背景与动机
近年来，视觉-语言-动作（Vision-Language-Action, VLA）模型在结构化、静态的具身控制以及 PvE 游戏任务中取得了令人瞩目的进展。然而，当智能体进入高动态、完全即时交互的 3D 开放世界（如《我的世界》Minecraft）或激烈对抗的玩家对战环境（如《和平精英》Game for Peace）时，现有架构面临着严峻的「感知过载」（perceptual overload）困境。在这些场景中，连续的视觉观测不仅伴随剧烈的视角晃动、复杂的纹理细节和动态背景，而且关键决策信号（如掩体、突然逼近的载具或掩体后露头的对手）往往极其稀疏；同时，自然语言指令通常冗长而繁复，导致模型容易陷入连续视觉特征与离散语言标记之间的跨模态未对齐，被迫依赖表层特征的机械式模式匹配（即指令过拟合与因果混淆），无法实现高层战术推理与底层精准控制的协同。

神经科学与认知科学研究表明，人类大脑在面对海量感官涌入时，并不会平等处理所有输入，而是依靠一个「意识瓶颈」（conscious bottleneck）主动过滤无关的纹理噪声与冗长字句，提炼出可执行的动作基元和空间语义 affordance。与此相对，当前的 VLA 模型大多采用端到端直接拟合感知到动作的映射，使得专家演示数据中的动作歧义性被放大——相同的动作可能对应截然不同的环境上下文与高层战术意图，而在缺乏强关联信号的搜索场景下，过度拟合低层动作反而会破坏高级态势感知。

本文的切入角度是：具身智能体必须引入类似于人类认知瓶颈的归纳偏置，将底层动作学习显式建立在高层意图与环境语义拓扑的对齐之上，而非被动吸收全部像素细节。**核心 idea：通过构建双通道紧凑抽象——意图抽象（IA）提取离散意图基元、环境语义抽象（ESA）构建战术优先级感知的空间格栅，并利用抽象对齐重加权（AAR）动态衡量「意图-环境」对齐强度以自适应调制动作模仿损失，在不增加推理负担的前提下实现稳健的具身决策。**

## 方法详解

### 整体框架
3A-VLA 基于统一的自回归因果 Transformer 架构（采用 Qwen2-VL-7B 作为骨干网络）。在训练阶段，模型接收当前第一人称视觉观测 $\mathbf{x}_v$ 与语言指令 $\mathbf{x}_l$，除了预测专家动作序列 $\mathbf{A}$ 外，还引入两个轻量级的紧凑语义抽象目标作为辅助监督信号：提炼战术目标的意图抽象序列 $\mathbf{y}_{\mathrm{ia}}$ 与总结环境空间功能拓扑的语义格栅序列 $\mathbf{y}_{\mathrm{esa}}$。更进一步，模型通过抽象对齐重加权（AAR）模块，从最后一层隐藏层表征中分别提取意图与环境的语义表征，计算两者间的交互对齐特征，并自适应调节动作模仿损失的样本权重。而在部署推理阶段，辅助抽象头完全省去，模型沿用标准 VLA 流水线直接输出离散动作，保持毫秒级快速响应。

```mermaid
%%{init: {'flowchart': {'rankSpacing': 24, 'nodeSpacing': 28, 'padding': 6, 'wrappingWidth': 400}}}%%
flowchart TD
    A["输入：视觉帧 + 语言指令"] --> B["自回归因果 Transformer 骨干<br/>Qwen2-VL 提取多模态表征"]
    B --> C["意图抽象（IA）<br/>VLM 提炼紧凑语义意图基元"]
    B --> D["环境语义抽象（ESA）<br/>战术优先级驱动的粗粒度语义格栅"]
    C & D --> E["抽象对齐重加权（AAR）<br/>意图-环境关联特征与自适应损失调制"]
    E --> F["输出动作模仿学习（部署时单阶段动作推理）"]
```

### 关键设计

**1. 意图抽象（IA）：用离散语义基元替代冗长思考链**

开放世界中的自然语言指令通常长达数十字且包含大量非动作修饰词（如「尽快找到进入安全区的路径以避开危险区」），若直接让策略拟合整句指令容易产生因果混淆；而以往工作引入的密集思维链（CoT）推理在实时高动态环境下往往带来巨大的文本冗余和计算延迟。本文引入意图抽象（Intention Abstraction, IA），将其定义为极其简短紧凑的意图关键词序列 $\mathbf{y}_{\mathrm{ia}} \in \mathcal{V}_{\mathrm{ia}}^{L_{\mathrm{ia}}}$（例如 `[waypoint, safezone]`）。为了免除人工标注或昂贵闭源 API 的成本，3A-VLA 直接调用开源离线 Qwen2-VL-7B 模型以零样本方式进行标注：模型在单次前向推导中生成推理并输出最终的关键动作词，仅保留最终的决定性关键词序列作为硬监督。这种离散语义基元剥离了修辞噪声，迫使 Transformer 隐空间将注意力锚定在可复用的高层战术目标上，为后续与场景中物体的拓扑关联打下结构化基础。

**2. 环境语义抽象（ESA）：基于战术优先级的紧凑空间功能格栅**

在第一人称 3D 游戏中，像素流充斥着细密的光影、地表贴图及天气特效等弱行动信号，盲目追求高分辨率重构或密集像素级全图分割反而会分散策略对微小战术目标的感知。3A-VLA 设计了环境语义抽象（Environment Semantics Abstraction, ESA），将视觉场景压缩为一个 $H_g \times W_g$（实验设定为 $8 \times 8$）的粗粒度语义格栅 $\mathbf{G}_{\mathrm{sem}}$。格栅的监督信息由未经过领域微调的开箱即用 SegFormer-B2 提取的稠密掩码投射得到，并预定义了五类粗粒度战术类别：人物（person）、载具（vehicle）、掩体（cover）、物资（item）与其他（other）。考虑到远处的敌对玩家或移动载具在格栅单元中所占像素比例可能极小，若采用常规的面积多数决池化，关键目标必然被背景吞噬，因此本文提出了**战术优先级感知池化（Tactical Priority Pooling）**策略，定义优先级顺序：
$$\rho(\texttt{person}) > \rho(\texttt{vehicle}) > \rho(\texttt{cover}) > \rho(\texttt{item}) > \rho(\texttt{other})$$
对于格栅内的每个空间区域 $\Omega_{u,v}$，提取满足优先级的 top-$K$（设定 $K=2$）个类别标签：
$$\mathbf{g}_{u,v} = \operatorname{Top}_{K}\bigl(\{c \mid c \in \Omega_{u,v}\},\, \rho\bigr)$$
随后，通过光栅扫描（raster scan）将二维格栅展平为固定顺序的离散标记序列 $\mathbf{y}_{\mathrm{esa}}$。这种粗粒度拓扑抽象大幅过滤了瞬态纹理噪音，赋予了模型主动构建空间掩体、埋伏点和视野盲区推断的物理直觉。

**3. 抽象对齐重加权（AAR）：基于意图-环境相干性的连续损失调制**

在离线示范轨迹中，短视界的动作标记往往存在严重的多义性：例如，当视野中尚未出现敌人时，「向左侧急转并架枪」可能是探索搜寻，也可能是依据掩体进行的预瞄卡点，此时若强制模型以等额权重拟合具体的鼠标微调，会导致策略退化。AAR 模块的核心设计思想是：当意图抽象与当前环境语义高度契合（例如目标物已进入视野）时，加大动作模仿损失的权重以保证精确操控；而当意图与可见环境脱节（如目标在视野外、正处于大范围索敌中）时，自适应下调动作模仿损失，引导模型专注于高层语义对齐。具体实现上，设 $\mathbf{H}_i \in \mathbb{R}^{T_i \times d}$ 为样本 $i$ 在 Transformer 最后一层的隐状态，针对 IA 和 ESA 对应的标记跨度 $\mathcal{T}^{\mathrm{ia}}_i$ 与 $\mathcal{T}^{\mathrm{esa}}_i$ 分别进行平均池化，得到全局特征向量 $\mathbf{h}^{\mathrm{ia}}_i, \mathbf{h}^{\mathrm{esa}}_i \in \mathbb{R}^d$。为防止反向传播破坏骨干特征空间，先经过截断梯度算子 $\mathcal{D}$ 并归一化，再通过阿达玛乘积（Hadamard product）构建维度级交互特征：
$$\mathbf{u}^{a}_i = \frac{\mathcal{D}(\mathbf{h}^{a}_i)}{\|\mathcal{D}(\mathbf{h}^{a}_i)\|_2 + \epsilon},\quad a \in \{\mathrm{ia}, \mathrm{esa}\},\qquad \mathbf{r}_i = \mathbf{u}^{\mathrm{ia}}_i \odot \mathbf{u}^{\mathrm{esa}}_i$$
随后，一个包含残差层与层归一化（LayerNorm）的轻量 MLP 评分器 $g_\psi$ 将交互特征 $\mathbf{r}_i$ 映射为标量重要性评分 $q_i = g_\psi(\mathbf{r}_i)$，并在整个批次大小 $B$ 内执行归一化 Softmax，得到保均值的样本动作加权因子 $w_i = B \cdot p_i$（满足 $\frac{1}{B}\sum_{i=1}^B w_i = 1$）。

### 损失函数 / 训练策略
3A-VLA 的端到端多任务训练损失包含加权的动作模仿损失 $\mathcal{L}_{\mathrm{act}}$、辅助抽象预测损失 $\mathcal{L}_{\mathrm{abs}}$（包含 IA 离散关键词与 ESA 格栅标记的自回归交叉熵损失），以及防止加权系数分布塌缩（即只向极少数样本过度分配权重）的归一化熵正则化项 $\bar{H}(\mathbf{p})$：
$$\mathcal{L} = \frac{1}{B} \sum_{i=1}^B \left[ w_i \mathcal{L}^{(i)}_{\mathrm{act}} + \mathcal{L}^{(i)}_{\mathrm{abs}} \right] - \lambda_{\bar{H}} \bar{H}(\mathbf{p})$$
其中归一化熵定义为：
$$\bar{H}(\mathbf{p}) = \frac{-\sum_{i=1}^B p_i \log (p_i + \epsilon)}{\log B}$$
实验中固定超参数 $\lambda_{\bar{H}} = 0.01$。在推理部署时，为了追求极限动作响应，采用 Action-First 解码机制，即骨干网络在接收输入后首先解码动作分块（Action Chunk），随后立即终止，从而规避了生成 IA 和 ESA 带来的额外延迟。

## 实验关键数据

### 主实验
论文分别在 3D 开放世界基准《我的世界》（Minecraft MCU Benchmark）和高难度 PvP 射击游戏《和平精英》（Game for Peace）上进行了全面评测，并进一步评估了在未经微调下向 6 款主流商用高保真游戏的零样本战斗迁移能力。

在 Minecraft MCU 基准（覆盖具身控制 Embodied、战斗对抗 Combat 和图形界面 GUI 三大域）中，3A-VLA 与前沿专业代理进行了系统对比：

| 评估领域 | 模型 | 参数量 | 平均执行步数 (Steps) ↓ | 成功率 (Mini SR, %) ↑ | 成功率 (All SR, %) ↑ |
|---|---|---|---|---|---|
| **具身任务 (Embodied)** | VPT | 248M | 377 | 10.1 ± 2.8 | 6.0 ± 1.4 |
| | STEVE-1 | 248M | 384 | 8.4 ± 2.4 | 8.0 ± 1.8 |
| | ROCKET-1 | 72B | 392 | 19.2 ± 3.5 | 18.9 ± 3.6 |
| | OpenHA | 7B | 287 | 37.0 ± 5.8 | 30.1 ± 4.9 |
| | **3A-VLA (本文)** | 7B | **278** | **40.6 ± 3.2** | **33.5 ± 2.6** |
| **战斗任务 (Combat)** | VPT | 248M | 396 | 3.6 ± 1.5 | 3.6 ± 1.2 |
| | JARVIS-VLA | 7B | 352 | 18.3 ± 3.1 | 18.5 ± 3.6 |
| | OpenHA | 7B | 316 | 40.0 ± 6.1 | 31.9 ± 5.2 |
| | **3A-VLA (本文)** | 7B | **271** | **45.9 ± 3.5** | **35.4 ± 2.9** |
| **GUI 界面操作 (GUI)** | STEVE-1 | 248M | 391 | 0.0 | 3.2 ± 1.3 |
| | OpenHA | 7B | 314 | 33.3 ± 5.0 | 32.5 ± 5.3 |
| | **3A-VLA (本文)** | 7B | **307** | **34.7 ± 2.7** | **34.8 ± 2.6** |

在《和平精英》（Game for Peace）6 大战术中级任务评测中，3A-VLA 同样取得了显著优势：

| 模型 | 空降跳伞 | 物资搜集 | 遭遇交火 | 救援队友 | 载具驾驶 | 战略转移 | 平均成功率 (Avg. %) ↑ | 推理延迟 (s) ↓ |
|---|---|---|---|---|---|---|---|---|
| GPT-4o (Zero-shot CoT) | 41.4 | 31.4 | 18.6 | 47.1 | 38.6 | 40.0 | 36.2 | 1.6 |
| Claude-3.7-Sonnet | 48.6 | 38.6 | 24.3 | 57.1 | 41.4 | 45.7 | 42.6 | 2.2 |
| Gemini-2.5-Pro | 55.7 | 42.8 | 25.7 | 58.6 | 47.1 | 51.4 | 46.9 | 1.5 |
| Vanilla IL (Qwen2-VL-7B) | 54.3 | 48.6 | 44.3 | 68.6 | 51.4 | 52.9 | 53.4 | 1.1 |
| IL + CoT + Image Caption | 56.3 | 50.9 | 46.8 | 69.3 | 53.7 | 55.0 | 55.3 | 1.1 |
| CombatVLA (复现 7B) | 48.1 | 44.7 | 42.1 | 44.0 | 47.1 | 49.0 | 45.8 | – |
| Open-P2P (适配版) | 48.7 | 45.2 | 63.5 | 54.6 | 58.3 | 60.1 | 55.1 | – |
| **3A-VLA (本文完整版)** | **66.1** | **60.5** | **67.1** | **70.2** | **68.9** | **65.7** | **66.4** | **1.1** |

### 消融实验

论文在 Minecraft 上对核心模块组合及抽象表征形式进行了详细消融（MCU 验证集）：

| 实验变体 | IA 设计选项 | ESA 设计选项 | AAR 加权机制 | 平均执行步数 ↓ | 成功率 (SR, %) ↑ | 说明 |
|---|---|---|---|---|---|---|
| 纯模仿学习基线 | 无 | 无 | 无 | 332 | 24.6 | 标准行为克隆 |
| 稠密推理对比 | 完整 CoT | 图像描述 (Caption) | 无 | 309 | 32.3 | 冗长文本推理 |
| 单独 IA 模块 | 紧凑关键词 | 无 | 无 | 298 | 30.2 | 仅引入意图关键词监督 |
| 单独 ESA 变体 | 无 | 动作条件图像预测 | 无 | 322 | 26.8 | 稠密像素重建作为目标 |
| 单独 ESA 变体 | 无 | 全图稠密语义分割 | 无 | 318 | 27.4 | 全局分割掩码作为目标 |
| 单独 ESA 模块 | 无 | 潜在空间格栅 (Latent) | 无 | 304 | 30.6 | 战术优先级粗格栅 |
| 双通道抽象组合 | 紧凑关键词 | 潜在空间格栅 | 无 | 297 | 36.5 | 未引入自适应加权 |
| AAR 启发式替代 | 紧凑关键词 | 潜在空间格栅 | 标量余弦相似度 | 299 | 37.1 | 简单启发式软打分 |
| AAR 剥离熵正则 | 紧凑关键词 | 潜在空间格栅 | AAR (w/o $\bar{H}$) | 291 | 38.2 | 缺少熵约束导致权重极化 |
| **3A-VLA 完整模型** | **紧凑关键词** | **潜在空间格栅** | **完整 AAR** | **285** | **40.4** | **双抽象 + 动态损失加权** |

此外，针对在《和平精英》上训练的模型向其他 6 款未知游戏的跨域零样本击中成功率（Hit SR, %）评测显示：
- **无畏契约 (Valorant)**: Vanilla IL (27.1%) → IL+CoT+Cap (35.1%) → **3A-VLA (42.9%)**
- **反恐精英 2 (CS2)**: Vanilla IL (18.6%) → IL+CoT+Cap (28.3%) → **3A-VLA (40.7%)**
- **侠盗猎车手 5 (GTA V)**: Vanilla IL (15.7%) → IL+CoT+Cap (26.0%) → **3A-VLA (38.6%)**
- **艾尔登法环 (Elden Ring)**: Vanilla IL (7.1%) → IL+CoT+Cap (13.2%) → **3A-VLA (21.4%)**
- **骑马与砍杀 (Mount & Blade)**: Vanilla IL (8.6%) → IL+CoT+Cap (16.1%) → **3A-VLA (24.3%)**
- **我的世界 (Minecraft 近战/远程)**: Vanilla IL (8.6%) → IL+CoT+Cap (17.7%) → **3A-VLA (25.7%)**

### 关键发现
- **「少即是多」的表征稀疏性优势**：实验证明，冗长的 CoT 和密集的图像描述/全局图像预测反而对精细控制造成干扰。紧凑的 IA 关键词优于完整 CoT（30.2% vs 28.3%），而粗粒度战术 ESA 格栅显著击败了计算代价高昂的全局稠密分割（30.6% vs 27.4%）。
- **AAR 对动态对抗场景的决定性赋能**：在 Minecraft Combat 任务中成功率从 OpenHA 的 31.9% 跃升至 35.4%，执行步数减少 45 步；在《和平精英》Combat 中相比基准提升超 20 个百分点。当目标处于视野盲区时，AAR 成功压制了低层机械动作的拟合噪声，保留了高层战术推理能力。
- **天然的注意力稀疏性与视觉 Token 剪枝兼容性**：抽象对齐训练自然促成了注意力分布的聚焦（注意力熵从 $7.58$ 降至 $3.42$）。在 $75\%$ 视觉 Token 剪枝比例下，基于连通度选择的 3A-VLA 仍能保持 $41.5\%$ 的高成功率，并将推理延迟从 $1.1\text{ s}$ 压缩至 $0.3\text{ s}$，带来接近 $4\times$ 的端到端加速。

## 亮点与洞察
- **认知瓶颈驱动的双通道结构化辅助任务**：将抽象学习（IA 与 ESA）作为辅助训练目标，在训练期注入高层战术概念与功能空间拓扑，而在推理期零开销舍弃，既免除了昂贵的运行时 CoT 生成，又保留了标准 VLA 的极速动作反应。
- **战术优先级感知池化（Tactical Priority Pooling）**：有效解决了远距离关键目标（如远处对手、小型道具）在低分辨率下采样时被大面积环境背景（草地、墙壁）稀释吞噬的难题，兼顾了计算稀疏性与目标保真度。
- **可复用的损失动态重加权机制**：AAR 仅依赖均值池化与浅层 MLP，计算开销极低且完全可微分，能广泛适配到其他多模态模仿学习或具身机器人轨迹学习中，以解决低质量示范数据和多意图动作歧义性问题。

## 局限与展望
- **单帧反应式决策与长程时序记忆缺失**：当前模型基于单帧视觉输入进行反应式控制，尚未显式引入跨越长时程的环境状态记忆或时序隐状态更新，在涉及多步骤复杂战术协同（如远距离迂回包抄、持久战资源规划）时可能出现策略漂移。
- **空间几何信息的显式表征不足**：ESA 依赖二维格栅投射，缺乏显式的三维空间深度、高程碰撞体积与精细地形几何，在极端立体复杂地形中的可通行性推断仍较脆弱。
- **向自驱探索与强化学习拓展**：目前框架仍基于离线专家轨迹模仿，未来可探索结合好奇心驱动与内在激励强化学习（Intrinsic Motivation RL），推动模型从被动模仿升级为具备自主战术探索与博弈能力的通用游戏智能体。

## 相关工作与启发
- **vs OpenHA & JARVIS-VLA**: OpenHA 和 JARVIS-VLA 依赖复杂的层次化多智能体流水线或纯像素模仿，遇到视觉剧烈晃动与密集干扰时容易过拟合；3A-VLA 通过在单骨干模型内部引入双重抽象辅助与 AAR 加权，在保持单模型轻量部署的同时实现了更优的抗噪能力。
- **vs CombatVLA & Lumine**: CombatVLA 严重依赖冗长的语言思维链作为中间媒介，推理延迟高且在动作多义性下鲁棒性较弱；3A-VLA 证明了离散关键词基元与战术空间格栅的稀疏抽象在动态决策中远比长文本思维链更加高效。

## 评分
- 新颖性: ⭐⭐⭐⭐⭐ [将认知瓶颈理论巧妙转化为双通道紧凑语义抽象与自适应对齐加权，突破了纯像素模式匹配瓶颈]
- 实验充分度: ⭐⭐⭐⭐⭐ [覆盖 Minecraft 与《和平精英》全量基准，兼具详细消融分析及 6 款主流商用游戏的零样本跨域迁移]
- 写作质量: ⭐⭐⭐⭐⭐ [问题提炼犀利深刻，机制剖析逻辑严密，图表对比详实清晰]
- 价值: ⭐⭐⭐⭐⭐ [对高动态 3D 具身智能体、自动游戏测试及机器人鲁棒 VLA 模型研发具有极高的指导借鉴意义]

<!-- RELATED:START -->

<div class="related-papers" markdown="1">

## 相关论文

- [\[NeurIPS 2026\] VLA-Corrector: Lightweight Detect-and-Correct Inference for Adaptive Action Horizon](vla-corrector_lightweight_detect-and-correct_inference_for_adaptive_action_horiz.md)
- [\[CVPR 2026\] Joint-Aligned Latent Action: Towards Scalable VLA Pretraining in the Wild](../../CVPR2026/multimodal_vlm/joint-aligned_latent_action_towards_scalable_vla_pretraining_in_the_wild.md)
- [\[NeurIPS 2026\] Look-Before-Move: Narrative-Grounded World Visual Attention in Dynamic 3D Story Worlds](https://papernotes.org/NeurIPS2026/multimodal_vlm/look_before_move_narrative_grounded_world_visual_attention_in_dynamic_3d_st/)
- [\[NeurIPS 2026\] CondenseVLA: Learnable History Condensation for Efficient Multi-Frame VLA](https://papernotes.org/NeurIPS2026/multimodal_vlm/condensevla_learnable_history_condensation_for_efficient_multi-frame_vla/)
- [\[NeurIPS 2026\] Triggering Generalist Reasoning via Predictive Uncertainty for Dual-System VLA](https://papernotes.org/NeurIPS2026/multimodal_vlm/triggering_generalist_reasoning_via_predictive_uncertai/)

</div>

<!-- RELATED:END -->
