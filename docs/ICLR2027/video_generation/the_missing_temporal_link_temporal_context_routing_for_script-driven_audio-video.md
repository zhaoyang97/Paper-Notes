---
title: >-
  [论文解读] The Missing Temporal Link: Temporal Context Routing for Script-Driven Audio-Video Generation
description: >-
  [ICLR 2027][视频生成][音视频联合生成] 本文提出无参数的时序上下文路由机制（Temporal Context Routing, TCR）与由粗到精的多镜头剧本数据构建管线，将结构化剧本中每个镜头与对白的起止时间显式映射到音视频共享时间轴上的交叉注意力 logits 中，在 200 条测试剧本上将镜头边界平均绝对误差（Shot Boundary MAE）较最强开源基线 LTX-2.3 降低 96%（从 1.11 s 降至 0.042 s），同时将对白时间准确率（Dialogue Acc@0.5s）从 28.3% 提升至 84.1%。
tags:
  - "ICLR 2027"
  - "视频生成"
  - "音视频联合生成"
  - "剧本驱动生成"
  - "时序上下文路由"
  - "多镜头生成"
  - "跨模态注意力偏置"
---

[![在线阅读](https://img.shields.io/badge/%E5%9C%A8%E7%BA%BF%E9%98%85%E8%AF%BB-papernotes.org-1f6feb?style=flat-square&logo=readthedocs&logoColor=white)](https://papernotes.org/ICLR2027/video_generation/the_missing_temporal_link_temporal_context_routing_for_script-driven_audio-video/)  
📖 在 [papernotes.org](https://papernotes.org/ICLR2027/video_generation/the_missing_temporal_link_temporal_context_routing_for_script-driven_audio-video/) 阅读本文：支持目录导航、公式/图表渲染与全站搜索。

# The Missing Temporal Link: Temporal Context Routing for Script-Driven Audio-Video Generation

**会议**: ICLR 2027  
**arXiv**: [2609.02367](https://arxiv.org/abs/2609.02367)  
**OpenReview**: [https://openreview.net/forum?id=c0FkT35ydc](https://openreview.net/forum?id=c0FkT35ydc)  
**领域**: 视频生成  
**关键词**: 音视频联合生成, 剧本驱动生成, 时序上下文路由, 多镜头生成, 跨模态注意力偏置  
**网页版**: [https://papernotes.org/ICLR2027/video_generation/the_missing_temporal_link_temporal_context_routing_for_script-driven_audio-video/](https://papernotes.org/ICLR2027/video_generation/the_missing_temporal_link_temporal_context_routing_for_script-driven_audio-video/)  

## 一句话总结
本文提出无参数的时序上下文路由机制（Temporal Context Routing, TCR）与由粗到精的多镜头剧本数据构建管线，将结构化剧本中每个镜头与对白的起止时间显式映射到音视频共享时间轴上的交叉注意力 logits 中，在 200 条测试剧本上将镜头边界平均绝对误差（Shot Boundary MAE）较最强开源基线 LTX-2.3 降低 96%（从 1.11 s 降至 0.042 s），同时将对白时间准确率（Dialogue Acc@0.5s）从 28.3% 提升至 84.1%。

## 研究背景与动机
近年来，音视频联合生成（Joint Audio-Video Generation）模型在画质与音画同步上取得了长足进步，从早期的 MM-Diffusion、AV-DiT 到近期具备双流交互能力的 JavisDiT、Ovi、JoyAI-Echo 和 LTX-2，已经能够从单条文本提示同时生成高质量且音画对齐的短视频。随着基础生成能力的成熟，应用正从孤立片段合成走向短剧、广告等叙事型内容生产——即**剧本驱动生成（Script-Driven Generation）**：输入不再是一句笼统的描述，而是由多个镜头（Shot）、跨镜头对白（Dialogue Event）、实体参考（Reference）与全局语境（Global）组成，且每条提示都带有精确起止时间的结构化剧本。

然而，现有联合生成模型在面对结构化剧本时暴露出一个被忽视的“时序断层”：模型确实通过音视频交叉注意力把视频隐变量和音频隐变量对齐到了同一条时间轴上，但剧本里指定的镜头切换时刻与对白起止时间仅仅被当作普通数字字符串塞进文本编码器，从未与视频或音频的隐空间时间坐标建立显式对应。其直接后果是，生成的画面与声音彼此可以唇形同步、声画一致，却“结伴偏离剧本时间线”——镜头漏切、晚切，或者对白说早、说晚。另一方面，已有的多镜头或局部时序控制方法（如 Presto、ShotAdapter、MultiShotMaster、TIE）大多只面向纯视频流，无法处理镜头与对白在时间上部分重叠、跨镜头延续的独立控制需求。

要在不破坏预训练大模型画质与音画同步的前提下补齐这条缺失的时序链路，还必须同时跨过三道坎：镜头与对白的时间区间经常交错重叠，不能强行共用一套时间切分；精确的时序监督很难直接从大模型粗标注获得；注入时序控制时若改坏原有的文本或 Q/K 表示，会拖累画质和口型同步。本文的切入点是把“音画双模态时间对齐”扩展为“视频-音频-剧本三方时间对齐”，在交叉注意力 logits 层做零参数、按区间时长归一化的加性路由。**核心 idea：将结构化剧本中的时间字段剥离出文本编码器，为每个文本 token 根据所属提示的时间区间计算时长归一化的高斯型路由偏置，分别注入视频-文本与音频-文本交叉注意力的 logits 中，并辅以 PySceneDetect 与 WhisperX 精修到 0.1 s 网格的多镜头剧本数据管线，实现重叠镜头与对白的独立精确时序控制。**

## 方法详解

### 整体框架
本文以 22B 参数的音视频联合生成模型 LTX-2.3 为底座，其视频塔与音频塔各自拥有独立的文本交叉注意力模块，并通过音视频交叉注意力交换跨模态信息。给定一条总时长为 $T$ 的结构化剧本，系统先由剧本时间编译模块把时间字段从文本中剥离，得到纯语义的共享文本表示以及每个文本 token 对应的起止时间表；随后在视频塔与音频塔的所有文本交叉注意力层中，时序上下文路由（TCR）将各模态隐查询的物理时间（单位：秒）与 token 时间区间做匹配，生成时长归一化的加性路由偏置并叠加到语义注意力 logits 上；模型本身原有的自注意力、音视频交叉注意力以及文本/查询/键投影全部保持原状，仅通过 LoRA 在由粗到精构建的 0.1 s 精度剧本数据上进行联合流匹配微调。

```mermaid
%%{init: {'flowchart': {'rankSpacing': 24, 'nodeSpacing': 28, 'padding': 6, 'wrappingWidth': 400}}}%%
flowchart TD
    A["结构化剧本<br/>(Reference / Shot / Event / Global + time_range)"] --> B["结构化剧本表示与时间编译<br/>剥离时间字段，建立 token 级区间映射"]
    B --> C["共享文本编码<br/>(仅含语义文本)"]
    B --> D["Token 时间区间表<br/>(秒级起止区间，哨兵 token 置空)"]
    D --> E["时序上下文路由 (TCR)<br/>按区间半径归一化计算高斯型加性偏置"]
    C --> F["视频-文本 / 音频-文本交叉注意力<br/>语义 logits + 路由偏置 + Padding 掩码"]
    E --> F
    F --> G["LTX-2.3 双塔去噪与音视频交互<br/>(仅微调 LoRA，流匹配目标)"]
    H["由粗到精的数据构建管线<br/>静音切段→Gemini粗标→PySceneDetect/WhisperX 0.1s精修"] -->|提供高精度时序监督| G
    G --> I["时间精确对齐的同步音视频"]
```

### 关键设计

**1. 结构化剧本表示与时间编译：剥离文本时间字段并对齐到每个 token**

如果直接把 `[0.0, 2.3]` 这样的时间戳留给文本编码器，模型只能靠语义隐式猜测时间位置，且很容易在跨镜头对白场景下混淆归属。作者基于 MTSS 架构定义了一套精简的四流结构化剧本：Reference 定义反复出现的人物、场景和物体；Shot 描述镜头画面与运镜；Event 记录局部音频事件（本文实验聚焦口语对白）；Global 描述整段视频的通用语境与音画风格，同时去掉内嵌字幕（Subtitle）流以避免烧录文字干扰生成。在序列化送入文本编码器之前，编译器会主动删除所有 `time_range` 字段，只编码纯语义文本，并利用字符到 token 的偏移映射，把父级提示的时间区间赋给对应的每一个文本 token。

不同类型提示的区间分配遵循清晰的叙事规则：Shot 与对白 Event 直接采用剧本给定的起止区间；Global 覆盖整段视频 $[0, T]$；Reference 的时间区间则根据对应实体在哪些镜头中出场自动汇总，重复出现的实体标识符各自继承所在镜头的时间区间；而 padding、特殊符号和 connector 寄存器槽位被标记为哨兵值 $(-1, -1)$，不施加任何路由偏置。这一设计确保了进入模型的语义内容和目标时间与基线完全一致，改变的仅仅是时间信息进入条件通路的方式。

**2. 时序上下文路由（TCR）：无参数、时长归一化的双模态加性注意力偏置**

在音视频双塔模型中，视频隐变量和音频隐变量虽然采样网格不同，但各自的时间坐标都可以换算为相对于片段起点的物理秒数（视频取隐时间单元中点，音频按 hop length 与采样率计算 patch 时间）。对于第 $j$ 个文本 token 所继承的时间区间 $I_j = [s_j, e_j]$，TCR 先计算其中心 $c_j = (s_j + e_j)/2$ 和半径 $r_j = \max((e_j - s_j)/2, \epsilon)$（其中 $\epsilon = 10^{-4}\text{ s}$ 防止退化区间除零），然后对模态 $m \in \{v, a\}$ 中位于时间坐标 $t_i^m$ 的隐查询计算路由分数并叠加到文本交叉注意力的 logits 上：

$$
B_{ij}^m = -\beta \frac{(t_i^m - c_j)^2}{2 r_j^2}, \qquad L_{ij}^m = \frac{(\mathbf{q}_i^m)^\top \mathbf{k}_j^m}{\sqrt{d_m}} + B_{ij}^m + M_j
$$

其中 $M_j$ 是常规的 padding 掩码，哨兵 token 的 $B_{ij}^m = 0$。从指数形式来看，$\exp(S_{ij}^m + B_{ij}^m) = \exp(S_{ij}^m)\exp(B_{ij}^m)$，等价于在不改动原始文本特征、查询和键几何结构的前提下，用一条平滑的钟形包络对未归一化注意力权重做乘法重加权。相比硬掩码在边界处断崖式截断导致镜头过渡生硬、或 Interval RoPE 强行把时间揉进 Q/K 旋转空间从而扰动预训练语义对齐，这种加性设计有三个直接好处：第一，每个 token 独立计算偏置，因此镜头提示和跨镜头对白提示可以自由重叠而互不干扰；第二，除以区间半径 $r_j$ 做了时长归一化，无论 0.8 s 的短切还是 4 s 的长镜头，在中心处的偏置都是 $0$、在起止边界处都恰好衰减为 $-\beta/2$；第三，作者通过端点保留率 $\varepsilon = \exp(-\beta/2) = 0.1$ 推导出固定超参 $\beta = 2\ln 10 \approx 4.605$ 并取整为 $\beta = 5$（端点保留约 8.2% 中心权重），跨所有层、模态和注意力头共享，完全不引入可学习参数，推理与微调阶段完全一致。此外，论文实验证明把 Shot 和对白两类提示同时路由给视频塔与音频塔（而非视频只看 Shot、音频只看对白），更有利于跨模态时序协调和口型同步。

**3. 由粗到精的数据构建管线：用视觉切点检测与词级语音对齐精修到 0.1 s 网格**

仅有路由算子还不够，若训练数据的时间戳本身存在几百毫秒到数秒的漂移，模型依然学不会精确踩点。作者设计了三阶段数据构建管线来生产高精度多镜头剧本监督：首先在切分长视频素材时，结合语音频段静音检测与视觉镜头分割，把片段起止边界落在无语音的静音区，同时刻意保留片段内部的镜头切换以及跨越镜头边界的连续对白，使样本天然具备剧本驱动所需的复杂重叠结构。

第二阶段调用 Gemini（Gemini 3.1 Pro）按预定义 schema 为每个片段生成 Reference、Shot、Event 和 Global 标注以及粗略起止时间，同时保留对白原语言并剔除内嵌字幕文本。第三阶段执行严格的时序精修：在视觉侧，用独立运行的镜头切点检测器（PySceneDetect）重新检测切点，仅保留检测镜头数与 Gemini 标注镜头数一致的样本，并按时间顺序用检测到的真实切点替换粗边界；在音频侧，使用 WhisperX 获取词级语音时间戳，按顺序单调匹配标注对白并回填精确起止时间，剔除未匹配或空事件，在解决相邻对白时间冲突时绝不强行把对白对齐到镜头边界。最终所有镜头与对白时间戳统一取整到 $0.1\text{ s}$ 网格，共从两个短剧数据集中构建出 57,022 条高质量训练样本。

### 一个完整示例
以附录 I 中的两镜头短剧片段为例，总时长 $T = 5.0\text{ s}$：剧本包含 `SHOT_1`（$[0.0, 2.3]\text{ s}$，“`[PERSON_1]` 转身走向门边”）、`SHOT_2`（$[2.3, 5.0]\text{ s}$），以及一条横跨镜头切点的对白 `DIALOGUE_1`（$[1.7, 3.1]\text{ s}$）。序列化时，`[0.0, 2.3]`、`[2.3, 5.0]` 和 `[1.7, 3.1]` 被剥离出文本，但对应的所有 token 分别记录了各自区间；`Global` 提示绑定 $[0.0, 5.0]$。在生成第 $t = 2.0\text{ s}$ 的视频与音频隐查询时，`SHOT_1`（中心 $1.15\text{ s}$，半径 $1.15\text{ s}$）和 `DIALOGUE_1`（中心 $2.4\text{ s}$，半径 $0.7\text{ s}$）都处于高权重区域，而尚未开始的 `SHOT_2`（中心 $3.65\text{ s}$，半径 $1.35\text{ s}$）在 $2.0\text{ s}$ 处的路由偏置已大幅衰减；当时间推进到 $t = 2.4\text{ s}$ 越过切点后，`SHOT_2` 接管视觉与环境引导，而 `DIALOGUE_1` 恰好达到峰值 $0$，保证人物在镜头切换瞬间继续连贯说完同一句台词。

### 损失函数 / 训练策略
TCR 本身无任何可学习参数，训练直接在 LTX-2.3 底座上采用 LoRA 微调，沿用底座原有的音视频联合流匹配（flow-matching）目标函数，音频损失权重设为 1。LoRA 的秩与缩放系数均为 128，学习率 $10^{-4}$，采用 500 步 warmup 与余弦退火衰减；训练时以 0.5 概率启用首帧条件（first-frame conditioning）。主实验汇报 7,000 步 checkpoint（附录同时验证了 3k、5k、9k 步均保持领先）。推理时不使用首帧条件，采用 30 步采样、CFG 引导强度 4.0（遵循 LTX-2.3 原生无条件/条件分支，TCR 不新增 CFG 参数）、第 29 块时空引导 1.0，输出分辨率 $704 \times 1280$、帧率 24 fps。

## 实验关键数据

测试集包含 200 条独立测试剧本（共 640 个 Shot 提示与 441 条对白提示），与训练集无任何源视频 ID 或文本哈希重叠。评测涵盖画质（VBench IQ/AES）、镜头时序（Shot Boundary MAE、Shot IoU、Exact Shot-Count Acc）、对白时序（Dialogue Acc@0.5s）、语音忠实度（Whisper-large-v3 WER）以及音画同步（SyncNet Sync-C 与 24 fps 下 1 帧内 Offset Acc）。

### 主实验
表 1 对比了 TCR 与主流开源视频/音视频联合生成基线在 200 条测试剧本上的端到端表现（所有基线将时间区间作为文本输入，无首帧条件）：

| 方法 | IQ ↑ | AES ↑ | Shot B-MAE (s) ↓ | Shot IoU ↑ | Shot Count Acc (%) ↑ | Dialogue Acc@0.5s (%) ↑ | WER (%) ↓ | Sync-C ↑ | Off. Acc (%) ↑ |
|------|------|-------|------------------|------------|----------------------|-------------------------|-----------|----------|----------------|
| Wan2.2（纯视频） | 0.6820 | 0.5150 | 2.31 | 0.422 | 9.0 | - | - | - | - |
| OVI | 0.6640 | **0.5602** | 1.84 | 0.457 | 17.0 | 8.6 | 56.9 | 2.37 | 17.2 |
| JoyAI-Echo | 0.6680 | 0.5167 | 1.81 | 0.464 | 15.5 | 23.2 | 11.9 | 2.71 | 7.3 |
| LTX-2.3（底座） | 0.6819 | 0.5354 | 1.11 | 0.532 | 36.0 | 28.3 | 14.0 | 2.55 | **31.2** |
| **TCR (ours)** | **0.7032** | 0.5477 | **0.042** | **0.957** | **93.0** | **84.1** | **8.48** | **2.78** | 30.5 |

此外，附录 B 将 TCR 与三个专门的多镜头纯视频生成模型在相同 200 条剧本上做镜头时序对比（通过确定性提示适配器转换格式）：TCR（B-MAE 0.042 s，IoU 0.957，Count Acc 93.0%）全面优于 MultiShotMaster（0.054 s，0.945，79.0%）、HoloCine（0.139 s，0.859，75.0%）和 CineTrans（0.278 s，0.849，62.0%）。在 28 名受试者、16 条随机样本的盲测人工评测（含平局计入分母）中，TCR 在镜头时序、对白时序、剧本忠实度、音画同步和整体偏好全部 5 个维度均胜出，整体偏好率对 LTX-2.3 达 72.3%，对 JoyAI-Echo 达 83.9%。

### 消融实验
表 2 在相同 LTX-2.3 底座、相同 LoRA 与训练配方下对比了不同时序算子，并对数据精修和跨分支提示共享做消融：

| 配置 | IQ ↑ | AES ↑ | Shot B-MAE (s) ↓ | Shot IoU ↑ | Shot Count Acc (%) ↑ | Dialogue Acc@0.5s (%) ↑ | WER (%) ↓ | Sync-C ↑ | Off. Acc (%) ↑ |
|------|------|-------|------------------|------------|----------------------|-------------------------|-----------|----------|----------------|
| Intervals as text（辅助参考） | 0.7010 | 0.5548 | 0.601 | 0.629 | 83.0 | 43.8 | 9.38 | 2.86 | 33.7 |
| Gaussian Interval RoPE | 0.6931 | 0.5450 | 0.113 | 0.915 | 92.0 | 82.8 | 10.64 | 2.67 | 24.5 |
| Hard interval mask | 0.7005 | 0.5510 | 0.108 | 0.902 | 92.0 | 83.7 | 9.32 | 2.71 | 26.0 |
| **TCR（完整模型）** | 0.7032 | 0.5477 | **0.042** | **0.957** | **93.0** | **84.1** | **8.48** | **2.78** | **30.5** |
| w/ separate A/V prompts | 0.7067 | 0.5548 | 0.047 | 0.953 | 91.5 | 82.1 | 8.86 | 2.71 | 29.3 |
| w/o refinement（用粗时间戳） | 0.7086 | 0.5460 | 0.375 | 0.715 | 83.0 | 37.6 | 9.22 | 2.67 | 30.4 |

### 关键发现
- **显式注意力路由远胜文本微调，且平滑加性偏置优于硬掩码与 Interval RoPE**：即使在精修数据上微调 `Intervals as text`，Shot B-MAE 仍高达 0.601 s、Dialogue Acc@0.5s 仅 43.8%；引入注意力级算子后误差骤降。而在三个同条件算子中，TCR 将 Shot B-MAE 较 Hard interval mask（0.108 s）和 Gaussian Interval RoPE（0.113 s）进一步压低超过 60% 至 0.042 s（在 24 fps 下约合 1 帧误差），同时在 WER（8.48%）、Sync-C（2.78）和 Offset Acc（30.5%）上全部领先，说明不破坏预训练 Q/K 几何与保留边界平滑过渡对画质和同步都至关重要。
- **数据精修是最关键的监督杠杆**：去掉 PySceneDetect 和 WhisperX 的 0.1 s 精修而直接用 Gemini 粗时间戳训练（`w/o refinement`），Shot B-MAE 从 0.042 s 恶化近 9 倍至 0.375 s，Dialogue Acc@0.5s 从 84.1% 腰斩至 37.6%，而 IQ/AES 几乎不变，直接印证了粗标注的时序噪声是制约模型踩点精度的核心瓶颈。
- **跨分支共享双类提示提升音画协同**：把 Shot 提示只喂给视频塔、对白提示只喂给音频塔（`w/ separate A/V prompts`）虽然镜头误差变化不大（0.047 s），但 Dialogue Acc@0.5s 掉 2.0 个百分点、WER 升高、Sync-C 与 Offset Acc 同步下滑，说明视频分支需要知道对白时间以配合口型与表演，音频分支也需要镜头上下文来匹配环境声与语气变化。
- **训练收敛快且画质零牺牲**：从 3,000 步到 9,000 步的所有评估 checkpoint 上，TCR 的 Shot B-MAE 与 Shot IoU 均稳定领先另外两种算子；所有匹配算子与消融变体的 IQ/AES 相对波动均小于 2.5%，证明精确时序控制未以画质退化为代价。

## 亮点与洞察
- **用最轻量的零参数偏置解决最棘手的多模态重叠时序对齐**：把时间信息从文本编码器中剥离、以时长归一化的高斯型偏置直接叠加在交叉注意力 logits 上，既避免了修改预训练底座参数或 Q/K 旋转空间带来的分布偏移，又天然允许镜头与跨镜头对白各自独立路由，机制极简却效果显著。
- **从“端点保留率”反推超参 $\beta$ 的可解释推导**：不是靠网格搜索拍脑袋选 $\beta=5$，而是以“区间边界处权重衰减为中心的 1/10”这一直观物理量推导 $\beta = 2\ln(1/\varepsilon) \approx 4.605 \to 5$，并且凭借半径归一化让长短镜头拥有一致的相对衰减曲线，几乎免去逐提示调参。
- **高可迁移的数据与算子范式**：TCR 的“剥离显式时间字段 + 物理时间对齐 + 加性交叉注意力偏置”完全独立于具体骨干网络，可直接迁移到任意带有文本交叉注意力的双流或多流扩散/流匹配模型（如音效/音乐事件控制、数字人动作与语音脚本同步、甚至机器人长程多阶段指令执行）；其“静音切段保内部切点 + 大模型语义粗标 + 专用检测器/对齐器精修”的数据管线也是构建多模态细粒度时序数据集的通用模板。

## 局限与展望
- **事件类型与对话复杂度覆盖有限**：虽然结构化剧本的 Event 流在设计上支持广义音频事件，但本文实验主要聚焦于短剧场景下的口语对白，对复杂多人同时抢话、非人声精准音效（Foley）以及背景音乐节拍卡点的联合路由尚未系统评测。
- **对称固定高斯包络的表达局限**：当前对所有镜头、对白和注意力层均采用同一固定 $\beta=5$ 且左右对称的钟形衰减，但现实叙事中“硬切镜头”在边界需要更陡峭的切换，而“渐入渐出/跨镜头氛围铺垫”需要非对称或更平缓的包络；未来可探索按提示类型（Shot vs Event vs Global）区分衰减形状或引入轻量自适应门控。
- **评测依赖上游检测器一致性且未覆盖超长叙事**：主评测集限制在通过 Gemini 与镜头检测器数量一致过滤的短剧片段上，且生成的 Offset Acc（30.5%）与原底座 LTX-2.3（31.2%）仍处于中等绝对水平；如何在分钟级超长剧本、多角色身份一致性保持以及更严苛的唇形同步上进一步提升，仍是值得探索的方向。

## 相关工作与启发
- **vs LTX-2 / OVI / JoyAI-Echo / JavisDiT**：这些联合音视频生成模型重点解决视频与音频两模态之间的内部同步，但把剧本时间戳当作普通文本处理，导致音画同步却偏离剧本时间线；本文在此基础上补齐了“剧本→音视频”的显式时序路由链路，在不改动音视频交互模块的情况下将镜头边界误差压低 96%。
- **vs Presto / ShotAdapter / MultiShotMaster / CineTrans / HoloCine**：这些多镜头或局部时序控制方法通过分段交叉注意力、掩码扩散或镜头感知 RoPE 提升多镜头画面控制，但主要针对纯视频流，无法处理音频流以及跨镜头重叠对白的独立时间约束；TCR 同时作用于视频与音频文本交叉注意力，且在纯镜头时序指标上也超过了专门的多镜头视频模型。
- **vs Gaussian Interval RoPE / Hard Interval Mask / MTSS**：MTSS 提出了解耦的 Reference/Shot/Event/Global 剧本格式但缺少直通音视频条件通路的路由机制；Hard mask 边界截断生硬、Interval RoPE 侵入 Q/K 几何空间，TCR 以无参数加性 logits 偏置取长补短，在受控对比中全面领先。

## 评分
- 新颖性: ⭐⭐⭐⭐☆ 精准切中剧本驱动音视频生成中“音画互同步却脱轨剧本时间线”的真痛点，零参数加性时序路由设计简洁优雅。
- 实验充分度: ⭐⭐⭐⭐⭐ 涵盖端到端联合模型、专门多镜头视频模型、同底座算子受控对比、数据精修与提示共享消融以及 28 人盲测人工评测，证据链非常扎实。
- 写作质量: ⭐⭐⭐⭐⭐ 动机清晰、公式与图示直观、超参推导和附录实现细节（schema、评测协议、checkpoint 轨迹）交代极为透明。
- 价值: ⭐⭐⭐⭐⭐ 对短剧、广告、AI 影视等可控多模态内容生产具有直接工程落地价值，算子与数据精修管线均可即插即用。

<!-- RELATED:START -->

<div class="related-papers" markdown="1">

## 相关论文

- [\[ICLR 2026\] JavisDiT: Joint Audio-Video Diffusion Transformer with Hierarchical Spatio-Temporal Prior Synchronization](../../ICLR2026/video_generation/javisdit_joint_audio-video_diffusion_transformer_with_hierarchical_spatio-tempor.md)
- [\[ICLR 2027\] Geometry as Address: Routing Attention to Visual Memory for Long-Horizon Camera-Controlled Video Generation](geometry_as_address_routing_attention_to_visual_memory_for_long-horizon_camera-c.md)
- [\[AAAI 2027\] DYNAMITE: An Audio-Driven Talking Head Dataset with Natural Head Pose and Gaze](../../AAAI2027/video_generation/dynamite_an_audio-driven_talking_head_dataset_with_natural_head_pose_and_gaze.md)
- [\[ICLR 2026\] TPDiff: Temporal Pyramid Video Diffusion Model](../../ICLR2026/video_generation/tpdiff_temporal_pyramid_video_diffusion_model.md)
- [\[ICLR 2027\] WeLike2Party! In-Context Motion Transfer for Multi-Human Image Animation](welike2party_in-context_motion_transfer_for_multi-human_image_animation.md)

</div>

<!-- RELATED:END -->
