---
title: >-
  [论文解读] Exploring MLLM-Diffusion Information Transfer with MetaCanvas
description: >-
  [NeurIPS 2026][多模态VLM][多模态大模型与扩散模型桥接] MetaCanvas 提出在 MLLM 输入端引入可学习多维画布标记（Canvas Tokens），使多模态大模型能够在空间与时空潜空间中直接进行结构化规划，并通过轻量级双模块连接器无损注入扩散生成器加噪潜变量中，在极低训练开销下大幅提升图像与视频编辑及生成的位置精度与跨模态对齐。
tags:
  - "NeurIPS 2026"
  - "多模态VLM"
  - "多模态大模型与扩散模型桥接"
  - "空间与时空潜空间规划"
  - "隐式视觉草图"
  - "可学习画布标记"
  - "视频生成与编辑"
---

[![在线阅读](https://img.shields.io/badge/%E5%9C%A8%E7%BA%BF%E9%98%85%E8%AF%BB-papernotes.org-1f6feb?style=flat-square&logo=readthedocs&logoColor=white)](https://papernotes.org/NeurIPS2026/multimodal_vlm/exploring_mllm-diffusion_information_transfer_with_metacanvas/)  
📖 在 [papernotes.org](https://papernotes.org/NeurIPS2026/multimodal_vlm/exploring_mllm-diffusion_information_transfer_with_metacanvas/) 阅读本文：支持目录导航、公式/图表渲染与全站搜索。

# Exploring MLLM-Diffusion Information Transfer with MetaCanvas

**会议**: NeurIPS 2026  
**arXiv**: [2512.11464](https://arxiv.org/abs/2512.11464)  
**代码**: [https://metacanvas.github.io](https://metacanvas.github.io)  
**领域**: 多模态 VLM  
**关键词**: 多模态大模型与扩散模型桥接, 空间与时空潜空间规划, 隐式视觉草图, 可学习画布标记, 视频生成与编辑  
**网页版**: [https://papernotes.org/NeurIPS2026/multimodal_vlm/exploring_mllm-diffusion_information_transfer_with_metacanvas/](https://papernotes.org/NeurIPS2026/multimodal_vlm/exploring_mllm-diffusion_information_transfer_with_metacanvas/)  

## 一句话总结
MetaCanvas 提出在 MLLM 输入端引入可学习多维画布标记（Canvas Tokens），使多模态大模型能够在空间与时空潜空间中直接进行结构化规划，并通过轻量级双模块连接器无损注入扩散生成器加噪潜变量中，在极低训练开销下大幅提升图像与视频编辑及生成的位置精度与跨模态对齐。

## 研究背景与动机
多模态大语言模型（MLLM）在视觉理解领域取得了瞩目成就，强大的语言模型作为认知中枢，通过视觉指令微调具备了卓越的细粒度空间感知、属性绑定与复杂世界知识推理能力。然而在主流的视觉生成与编辑架构中，这些参数规模庞大且认知能力丰富的 MLLM 往往仅被退化为“全局文本编码器”或一维语义查询提取器（如 MetaQuery 或 GILL）。扩散模型只能在交叉注意力或自注意力中接收压缩成一维序列的全局表征，难以充分激活 MLLM 在空间布局排布、物体几何几何关系以及长程时间动态推理层面的深层潜力。

这种理解与生成能力之间的脱节导致了核心矛盾：当前的文本与条件扩散生成模型常常在复杂多物体计数、非平凡空间拓扑（如“滑板在人的正上方”）以及长时程动作一致性上发生幻觉；而 MLLM 明明具备解析此类结构化约束的能力，却受限于现有接口的一维信息瓶颈，无法向扩散解码器传递密集的、区域级的物理空间控制信号。传统的外部布局控制（如 LayoutGPT 或 ControlNet）需要显式的中间几何代理（边界框、掩码或深度图），无法端到端自适应学习；而端到端联合自回归/扩散原生模型（如 Chameleon、Transfusion）从零预训练开销极其巨大，且容易损伤 MLLM 原有的判别理解性能。

针对这一困境，本文探索的核心问题是：能否让预训练 MLLM 直接在扩散模型的空间和时空潜空间中进行自主“规划与构图”？**核心 idea：在 MLLM 输入序列末尾追加可学习的多维画布标记，通过多模态旋转位置编码（MRoPE）引导 MLLM 生成承载布局与运动先验的隐式视觉草图，再通过轻量级双模块连接器在补丁维度将画布特征自适应注入扩散模型的加噪潜变量中，实现细粒度显式空间-时空规划。**

## 方法详解

### 整体框架
MetaCanvas 的整体架构设计遵循“冻结认知中枢、解耦空间引导、轻量连接对齐”的原则。系统输入包括用户的自然语言指令以及可选的参考图像或源视频。对于全局语义条件，文本首先由 MLLM 的文本嵌入器编码，而图像/视频则分别通过 MLLM 的视觉编码器和扩散模型的 VAE 编码器提取高阶语义与底层像素潜变量；MLLM 生成的上下文标记通过一个两层 MLP 投射后，作为常规全局条件输入 DiT 的交叉注意力层。

针对区域级与结构级控制，MetaCanvas 创新性地在 MLLM 的输入序列末尾拼接一组可学习的“多维画布标记”（Canvas Tokens）。这些标记在图像任务中排列为 2D 空间网格，在视频任务中则被组织为稀疏的 3D 关键帧潜序列，并采用与视觉输入一致的多模态旋转位置编码（MRoPE）进行位置绑定。经过 MLLM 深度推理后，输出的画布嵌入被视为 MLLM 绘制的“隐式视觉草图”，随后送入轻量级画布连接器（Canvas Connector）。连接器由一个标准 Transformer 块和一个带有自适应层归一化（AdaLN）的 DiT 块串联而成，经过零初始化投影层后，在补丁化（Patchify）之后直接加性融合进 DiT 的加噪潜变量中。

```mermaid
%%{init: {'flowchart': {'rankSpacing': 24, 'nodeSpacing': 28, 'padding': 6, 'wrappingWidth': 400}}}%%
flowchart TD
    In["多模态用户输入<br/>文本指令 + 图像/视频条件"] --> MLLM["多模态大语言模型 MLLM<br/>提取多模态上下文表征"]
    In --> VAE["扩散 VAE 编码器<br/>提取低级视觉潜变量"]
    MLLM --> Ctx["两层 MLP 上下文连接器<br/>全局语义注入 DiT 注意力"]
    
    subgraph S1["多维画布标记与时空潜空间规划"]
        direction TB
        Tokens["可学习多维画布标记<br/>2D 图像网格 / 3D 稀疏关键帧"] --> MROPE["MRoPE 位置编码联合推理<br/>生成结构化隐式视觉草图"]
    end
    MLLM -.-> MROPE
    
    subgraph S2["轻量级双模块连接器与补丁后融合"]
        direction TB
        Trans["单层标准 Transformer<br/>对齐特征至 DiT 潜空间"] --> Interp["时间维度线性插值<br/>(视频任务补齐潜帧)"]
        Interp --> DiTBlk["DiT 模块 + AdaLN<br/>线性注意力与时间步调制"]
        DiTBlk --> ZeroProj["零初始化线性投影层<br/>稳定训练初期零扰动"]
    end
    MROPE --> Trans
    
    subgraph S3["解耦视频条件注入与渐进三阶段训练"]
        direction TB
        PatchFuse["补丁后加性融合<br/>仅注入加噪潜变量，保持参考帧"]
        Stages["三阶段对齐与多任务联合训练<br/>Stage 1 对齐 → Stage 2 高清 → Stage 3 多任务 LoRA"]
    end
    ZeroProj --> PatchFuse
    VAE --> PatchFuse
    Ctx --> PatchFuse
    PatchFuse --> Stages
    Stages --> Out["高质量生成/编辑输出<br/>图像编辑 / 视频生成 / 视频编辑"]
```

### 关键设计

**1. 多维画布标记与时空潜空间规划：突破一维语义瓶颈，由 MLLM 直接构建几何与运动先验**

以往基于 MLLM 提示词扩展或一维查询（MetaQuery）的方法，本质上是将多模态信息强行压平到单一序列维度，导致扩散生成器必须在去噪过程中依靠跨注意力盲目猜测物体边界与局部属性。MetaCanvas 的关键突破在于将几何与时间拓扑显式赋予 MLLM：在图像任务中，根据图像分辨率设定 2D 画布标记（如 $16 \times 16$ 或 $32 \times 32$ 网格），使其与潜变量空间形成空间上的拓扑对应。在视频任务中，若使用密集的 3D 画布覆盖所有帧，会导致序列长度爆炸并带来巨大的显存与算力开销。为此，MetaCanvas 创新性地引入“稀疏关键帧画布标记”（默认仅使用 3 个时间关键帧，空间网格为 $11 \times 20$），捕获视频在起点、转折点与终点的关键时空动态，随后在特征空间沿时间维度线性插值补齐至完整的 DiT 潜帧序列。所有画布标记均在 MLLM 输入端使用多模态 RoPE（MRoPE）赋予精确的时空坐标，促使 MLLM 在生成文本答案的同时，以隐式视觉草图的形式为每个空间补丁与时序节点注入精确的几何与运动规划。

**2. 轻量级双模块连接器与补丁后融合：无损特征变换与零初始化自适应时间步调制**

从 MLLM 语义空间向扩散去噪潜空间的特征映射面临双重挑战：跨模型维度失配以及去噪各阶段对结构先验需求强度的动态变化。MetaCanvas 构建了一个轻量但高效的连接器架构：首先通过单个标准 Transformer 块，对 MLLM 画布输出实施特征空间对齐；紧接着通过一个高效的线性注意力 DiT 块（采用 SANA 的 Linear-Attn 与 Mix-FFN 设计以大幅压低显存占用），将对齐后的画布特征与加噪潜变量共同编码。在该模块中，自适应层归一化（AdaLN）扮演核心角色，依据扩散过程的当前去噪时间步 $t$ 对画布特征进行强度缩放，使得扩散模型在初期大步长去噪时充分依赖画布提供的全局布局轮廓，而在去噪后期细化高频纹理时平滑减弱几何约束。更为关键的是，连接器中的两层之后均配备了零初始化（Zero-Initialized）线性投影层，保证训练初始阶段画布分支输出恒为零残差，完全不破坏预训练扩散模型的初始输入分布。在融合位置上，设计严格遵循“补丁化之后再相加”（Patchify then fuse），规避了先将高维画布投影回低维 VAE 像素空间所带来的严重空间信息衰减。

**3. 解耦视频条件注入与渐进三阶段训练：保留参考保真度并实现跨任务协同泛化**

在视频生成、视频编辑与参考图像驱动的上下文生成等复杂任务中，如何平衡源视频保留度与目标编辑精准度是业界难题。MetaCanvas 对 Wan2.2-5B 视频扩散骨干的输入层进行定制化改造：将参考帧与条件帧潜变量在通道维度上与加噪潜变量拼接，送入补丁嵌入层；但在注入 MetaCanvas 画布特征时，采取强解耦策略——画布潜变量仅加性注入到待去噪的加噪潜帧上，严禁作用于参考与条件帧，从而杜绝编辑过程中对未编辑区域或参考身份的结构性污染。为避免从 T5 强行切到 MLLM 时因特征分布剧变陷入局部极小值，训练流程划分为清晰的三阶段：第一阶段在 40M 低分辨率图文对上冻结 MLLM 与 DiT，仅对齐连接器；第二阶段引入 3M 视频对（图文比 1:4，121 帧高分辨率），放开 DiT 交叉注意力层以习得物理运动规律；第三阶段联合多任务数据（包含自主构建的 300k 视频编辑对与 70k 上下文视频生成对），放开 DiT 全部权重并引入 MLLM LoRA（秩为 64），实现了多任务之间的相互增强与高保真对齐。

### 一个完整示例
以复杂视频编辑指令“将公路骑行画面中的自行车替换为红色复古摩托车，并将背景改为霓虹赛博朋克夜景”为例：
1. **输入准备与时空规划**：系统将源视频输入 VAE 提取潜变量 $\bm{z}_0$ 并提取第一帧与运动条件；同时将源帧与文本指令输入 Qwen2.5-VL-7B，序列末尾追加 $11 \times 20 \times 3$ 个可学习画布标记。MRoPE 赋予前、中、后 3 个关键帧准确的时间步位置。
2. **生成隐式草图**：MLLM 在前向推理中不仅理解指令，且输出的画布标记中，前景骑行区域对应激活了摩托车轮廓特征，背景区域则抑制了原绿化带特征并编码了夜景高楼先验。
3. **特征对齐与时间插值**：画布特征经过首层 Transformer 对齐后，从 3 个时间潜帧线性插值扩展至 DiT 所需的 21 个潜帧（对应 81/121 个原生视频帧），完美适配 Wan2.2 的 VAE 时间折叠结构。
4. **自适应补丁注入**：在加噪时间步 $t=0.8$（粗粒度去噪早期），AdaLN 放大画布调制信号，零初始化权重微调后的 DiT 块在补丁维度将画布特征注入加噪潜变量，牢牢锁死摩托车和赛博建筑的空间位置；而在 $t=0.1$（细微纹理去噪晚期），AdaLN 自动衰减画布信号，让 DiT 自主生成金属反光和霓虹烟雾等精细像素。参考条件帧全程未受扰动，确保骑行人物的姿态与动作连续无缝。

### 损失函数 / 训练策略
MetaCanvas 全程采用流匹配（Flow Matching）目标进行监督，不引入任何额外的对比学习或空间分割辅助损失函数。设输入视觉样本经 VAE 编码后为 $\bm{z}$，采样高斯噪声 $\bm{\epsilon} \sim \mathcal{N}(\bm{0}, \bm{I})$ 和时间步 $t \sim \mathcal{U}(0, 1)$，定义直线线性去噪轨迹（Rectified Flow）：
$$
\bm{z}_t = (1 - t)\bm{z} + t\bm{\epsilon}
$$
其对应的目标速度场为 $\bm{u}_t = \frac{d\bm{z}_t}{dt} = \bm{\epsilon} - \bm{z}$。带有 MLLM 上下文条件 $\bm{c}_{\text{text}}$、视觉条件 $\bm{c}_{\text{vision}}$ 以及画布潜变量注入的网络 $\bm{\mathcal{F}}_\theta$ 通过最小化均方误差进行优化：
$$
\mathcal{L}_{\text{FM}} = \mathbb{E}_{\bm{z}, \bm{\epsilon}, t} \left\| \bm{\mathcal{F}}_\theta(\bm{z}_t, t, \bm{c}_{\text{text}}, \bm{c}_{\text{vision}}) - (\bm{\epsilon} - \bm{z}) \right\|_2^2
$$
训练策略上，图像编辑任务在 64 张 A100 上以学习率 $1 \times 10^{-6}$ 训练 90k 步；视频多任务（阶段 3）在 128 张 A100 上以学习率 $1 \times 10^{-5}$ 进行 10k 步多任务微调，各任务数据采样配比为：文生图 5%、文生视频 15%、图生视频 15%、图像编辑 15%、视频编辑 25%、参考图生视频 25%。

## 实验关键数据

### 主实验
论文在图像编辑基准 ImgEdit 与 GEdit 上充分验证了 MetaCanvas 的有效性。在 FLUX.1-Kontext-Dev 骨干上，MetaCanvas 带来了全面的编辑质量飞跃，在无需改动扩散模型底座核心架构的前提下大幅拉开了与基线模型的差距。

| 评估基准 / 细分任务 | 基线模型 (FLUX.1-Kontext [Dev]) | 本文方法 (+ MetaCanvas) | 绝对提升 | 代表对比方法 (Qwen-Image-Edit-2509) |
|---|---|---|---|---|
| **ImgEdit Overall** ↑ | 3.52 | **3.86** | +0.34 | 4.35 |
| ImgEdit - 添加物体 (Add) | 3.76 | **4.20** | +0.44 | 4.32 |
| ImgEdit - 局部替换 (Replace) | 3.98 | **4.41** | +0.43 | 4.64 |
| ImgEdit - 移除物体 (Remove) | 2.94 | **3.72** | +0.78 | 4.52 |
| ImgEdit - 风格迁移 (Style) | 4.38 | **4.83** | +0.45 | 4.84 |
| ImgEdit - 复合编辑 (Hybrid) | 2.96 | **3.61** | +0.65 | 3.39 |
| **GEdit-Bench-EN (G_O)** ↑ | 6.00 | **7.67** | +1.67 | 7.98 |
| GEdit - 语义对齐 (G_SC) | 6.52 | **8.24** | +1.72 | 8.80 |
| GEdit - 感官质量 (G_PQ) | 7.38 | **7.68** | +0.50 | 7.74 |

在更具挑战性的高分辨率（720p、121帧）视频编辑任务中，MetaCanvas 与当前开源前沿模型展开对比，在 VBench、GPT-4o 评估以及人类盲测评判中展现出卓越的指令遵循与编辑精度。

| 视频编辑方法 | DiT 骨干网络 | VBench 视频质量 ↑ | VLM 语义准确度 ↑ | VLM 综合得分 ↑ | 人类评估: 编辑准确率胜率 ↑ | 人类评估: 综合偏好胜率 ↑ |
|---|---|---|---|---|---|---|
| InsViE | CogVideoX-2B | 79.19 | 3.85 | 3.60 | - | - |
| Lucy-Edit-Dev v1.1 | Wan2.2-5B | 77.70 | 5.68 | 5.43 | 9.5% | 26.10% |
| Ditto | Wan2.1-14B | 80.64 | 4.90 | 5.48 | 18.4% | 13.04% |
| 基线 (无画布标记) | Wan2.2-5B | **81.39** | 6.61 | 6.68 | - | - |
| **MetaCanvas (本文)** | Wan2.2-5B | 80.27 | **7.91** | **7.56** | **72.1%** | **60.84%** |

### 消融实验
为明确连接器中各项核心组件对空间先验引导的贡献，作者在 SANA 骨干的 GenEval 基准上进行了逐项移除消融；同时针对视频任务的核心超参——画布关键帧数量（Keyframes）进行了系统性对比与训练时延评估。

| 架构变体 / 消融配置 | 评估指标 (GenEval / VBench / GPT-4o) | 相对完整模型的变化与核心结论 |
|---|---|---|
| **MetaCanvas 完整模型 (T2I 探索)** | **GenEval: 68.02** | 完整双模块连接器 + 补丁后融合基准 |
| 移除 DiT 模块中的时间步条件 (AdaLN) | GenEval: 67.42 | 下降 0.60 点，证明动态时间步调制对渐进生成极其重要 |
| 移除连接器中的 DiT 模块 | GenEval: 66.39 | 下降 1.63 点，缺少与潜变量的深度特征融合 |
| 移除连接器中的标准 Transformer 块 | GenEval: 66.19 | 下降 1.83 点，证实 MLLM 语义到 DiT 空间的跨域对齐不可或缺 |
| 在补丁化之前融合画布标记 (先投到 VAE) | GenEval: 65.34 | 下降 2.68 点，证明投影到低维 VAE 会造成严重空间信息衰减 |
| SANA 默认基线 (仅 T5 文本条件) | GenEval: 64.09 | 下降 3.93 点，无 MLLM 画布引导 |
| **视频关键帧消融: 无画布标记 (w/o Canvas)** | VBench: 81.39 / VLM 综合: 6.68 | 每步训练 20.75s，但语义理解弱，难以精准局部编辑 |
| 视频关键帧消融: 1 个关键帧 (2D 画布) | VBench: 79.75 / VLM 综合: 7.82 | 每步训练 21.40s；前几帧发生明显闪烁（受 VAE 均值滤波影响） |
| **视频关键帧消融: 3 个关键帧 (默认)** | **VBench: 80.28 / VLM 综合: 7.56** | 每步训练 21.46s (开销仅增 3.1%)，时空稳定度与语义综合最佳 |
| 视频关键帧消融: 6 / 11 / 31 个关键帧 | VLM 综合: 7.20 / 7.36 / 7.12 | 训练时间增至 23.12s，密集标记引入优化负担，性能反而下降 |

### 关键发现
- **补丁后融合是避免信息损耗的生命线**：将高维画布标记压缩回低维 VAE 像素空间会导致 GenEval 从 68.02 骤降至 65.34；保留高维特征并在 Patchify 之后直接与加噪潜变量相加，是最优的信息传递通道。
- **稀疏时空关键帧以极小开销压制视频闪烁**：虽然 2D 单帧画布在静态指标上尚可，但由于 Wan2.2 VAE 存在首帧单编码、后续帧4倍折叠兼滑动平均机制，单帧画布导致首段潜变量不一致产生剧烈闪烁；3 帧稀疏关键帧插值仅增加 3.1% 的训练单步时延（20.75s $\to$ 21.46s），却彻底消除了前序闪烁并提供了最佳动作连贯性。
- **编辑准确率的人类压倒性胜出**：在视频编辑的人类评测中，MetaCanvas 斩获了 72.1% 的编辑准确率胜率与 60.84% 的综合偏好胜率，几乎是 Lucy-Edit-Dev（26.10%）与 Ditto（13.04%）总和的两倍，证实了显式时空潜空间规划在解决指令忽略和误编辑上的巨大威力。

## 亮点与洞察
- **将 MLLM 视为潜空间视觉架构师而非打字机**：跳出了让 MLLM 仅充当文本重写器或生成粗糙边界框的传统思路，允许其通过可学习标记直接在去噪流场中“画线稿”，优雅激活了冻结大模型的深层空间认知。
- **极简即是美：双层连接器 + 零初始化实现无缝热插拔**：连接器仅由 1 个标准 Transformer 块和 1 个线性注意力 DiT 块构成，零初始化投影杜绝了对初始扩散分布的冲击，使微调过程兼具高稳定度与收敛加速。
- **任务大一统的泛化范式**：同一个多维画布标记体系，统一了从 T2I、图像编辑到 T2V、I2V、V2V 及上下文参考视频生成等六大任务，展现出高度的通用工程与学术价值。

## 局限与展望
- **依赖预训练 VAE 的时空特性**：视频端关键帧插值方案部分受制于特定模型（如 Wan2.2）VAE 的通道与滑动平均特征，在不同下采样率或因果 VAE 架构下的自适应插值机制仍有待深入探索。
- **极端几何变形下的动作保持度**：当视频编辑指令要求大幅度改变主体骨骼拓扑结构时，若没有显式姿态骨架辅助，画布草图有时会在复杂遮挡场景下产生轻微的局部边缘模糊。
- **未来方向**：探索动态自适应画布分辨率机制（根据图像内容复杂度自适应分配画布 token 数量），以及将该范式推广到 3D 场景生成与具身智能机器人轨迹控制中。

## 相关工作与启发
- **vs MetaQuery / BLIP3-o**: 均使用 MLLM 提取表征指导扩散模型，但它们将所有控制信号压缩为 1D 连续查询并通过交叉注意力注入，缺乏显式几何坐标；MetaCanvas 采用 2D/3D 多维画布标记与 MRoPE，在补丁维度直接与加噪潜变量融合，显著提升了空间拓扑与多物体绑定的准确率。
- **vs UniWorld / Step1X-Edit / FLUX Kontext**: 传统图像编辑方法严重依赖文本编码器与全局提示，容易产生修改过度或指令遗漏；MetaCanvas 解耦了参考帧与生成帧，并用隐式视觉草图精准圈定编辑区域，GEdit 综合评分从 6.00 飞跃至 7.67。
- **vs Wan-VACE**: 在参考图像视频生成任务中，Wan-VACE 倾向于机械过度复制参考图像导致文本指令失灵；MetaCanvas 在 OmniContext-Video 上兼顾了参考主体一致性（7.46-7.80）与指令遵循度（5.58-6.60），平均得分以 5.40 显著胜出（Wan-VACE 为 4.86）。

## 评分
- 新颖性: ⭐⭐⭐⭐⭐ 首次提出将 MLLM 作为多维潜空间草图规划器并通过画布标记实现 Patch 级扩散注入，设计构思精巧。
- 实验充分度: ⭐⭐⭐⭐⭐ 涵盖 3 大主流扩散骨干（SANA、FLUX、Wan2.2）、6 项核心视觉任务、多项公开基准与严格人类盲测。
- 写作质量: ⭐⭐⭐⭐⭐ 论文动机清晰明确，消融实验设计严谨，图表完备且极具说服力。
- 价值: ⭐⭐⭐⭐⭐ 为大模型多模态理解向高级视觉生成的知识迁移开辟了轻量而高潜力的统一范式。

<!-- RELATED:START -->

<div class="related-papers" markdown="1">

## 相关论文

- [\[AAAI 2026\] Exploring LLMs for Scientific Information Extraction using the SciEx Framework](../../AAAI2026/multimodal_vlm/exploring_llms_for_scientific_information_extraction_using_the_sciex_framework.md)
- [\[ICCV 2025\] Information Density Principle for MLLM Benchmarks](../../ICCV2025/multimodal_vlm/information_density_principle_for_mllm_benchmarks.md)
- [\[ECCV 2024\] Elysium: Exploring Object-level Perception in Videos via MLLM](../../ECCV2024/multimodal_vlm/elysium_exploring_object-level_perception_in_videos_via_mllm.md)
- [\[ECCV 2026\] BIP: Bi-level Information Transfer and Completion Prompting for Visual Recognition with Missing Modalities](https://papernotes.org/ECCV2026/multimodal_vlm/bip_bi-level_information_transfer_and_completion_prompting_for_visual_recognitio/)
- [\[NeurIPS 2026\] Pathways of Visual Information Flow in Vision-Language Models](pathways_of_visual_information_flow_in_vision-language_models.md)

</div>

<!-- RELATED:END -->
