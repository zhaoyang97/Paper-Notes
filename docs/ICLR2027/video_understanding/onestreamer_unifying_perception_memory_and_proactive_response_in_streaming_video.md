---
title: >-
  [论文解读] OneStreamer: Unifying Perception, Memory, and Proactive Response in Streaming Video Interaction
description: >-
  [ICLR 2027][视频理解][流式视频大模型] OneStreamer 通过统一的主动生成接口，将与查询无关的分层字幕记忆写入（PHCM）、按输出锚点定额筛选的主动状态转移学习（PSTL）以及证据对齐的百万级流式语料（OneStreamer-1M）融为一体，仅用 4B 参数就在 8 个在线视频理解与主动交互基准上全部刷新最佳成绩。
tags:
  - "ICLR 2027"
  - "视频理解"
  - "流式视频大模型"
  - "主动交互"
  - "分层字幕记忆"
  - "状态转移学习"
  - "响应时机校准"
---

[![在线阅读](https://img.shields.io/badge/%E5%9C%A8%E7%BA%BF%E9%98%85%E8%AF%BB-papernotes.org-1f6feb?style=flat-square&logo=readthedocs&logoColor=white)](https://papernotes.org/ICLR2027/video_understanding/onestreamer_unifying_perception_memory_and_proactive_response_in_streaming_video/)  
📖 在 [papernotes.org](https://papernotes.org/ICLR2027/video_understanding/onestreamer_unifying_perception_memory_and_proactive_response_in_streaming_video/) 阅读本文：支持目录导航、公式/图表渲染与全站搜索。

# OneStreamer: Unifying Perception, Memory, and Proactive Response in Streaming Video Interaction

**会议**: ICLR 2027  
**arXiv**: [2610.01762](https://arxiv.org/abs/2610.01762)  
**OpenReview**: [https://openreview.net/forum?id=K9GXRUMM70](https://openreview.net/forum?id=K9GXRUMM70)  
**论文**: [Project Page](https://mcg-nju.github.io/OneStreamer)  
**领域**: 视频理解  
**关键词**: 流式视频大模型, 主动交互, 分层字幕记忆, 状态转移学习, 响应时机校准  
**网页版**: [https://papernotes.org/ICLR2027/video_understanding/onestreamer_unifying_perception_memory_and_proactive_response_in_streaming_video/](https://papernotes.org/ICLR2027/video_understanding/onestreamer_unifying_perception_memory_and_proactive_response_in_streaming_video/)  

## 一句话总结
OneStreamer 通过统一的主动生成接口，将与查询无关的分层字幕记忆写入（PHCM）、按输出锚点定额筛选的主动状态转移学习（PSTL）以及证据对齐的百万级流式语料（OneStreamer-1M）融为一体，仅用 4B 参数就在 8 个在线视频理解与主动交互基准上全部刷新最佳成绩。

## 研究背景与动机
在直播助手、穿戴式智能体与安防监控等真实场景中，视频以开放式连续流的形式到达。流式视频大模型不仅要实时解析眼前画面，还必须在尚不知道未来会面临什么问题时，预先保留可能有用的视觉证据；而一旦用户提出持续监控或主动问答任务，模型又要在证据刚刚充分、关键瞬间尚未错过的时刻及时开口，而不是过早臆测或滞后作答。

现有在线视频大模型在「记下过去」「看清当下」和「挑准时机」三件事上始终存在深层张力。以 Flash-VStream、CurveStream、StreamForest 为代表的视觉记忆压缩或检索方法虽然延长了可访问历史，但保留下来的历史视觉词元会在有限上下文容量中与当前帧争夺注意力，反而削弱实时感知精度；相反，StreamingVLM 等严格滑动窗口方案保住了实时清晰度，却直接丢弃了窗口外的远期事件。另一方面，Think-as-you-see、Video Streaming Thinking 等流式思考方法虽然维持着持续推理，但其推理轨迹并不等同于可跨任务复用的、带时间戳的客观事实记录。而在响应时机控制上，VideoLLM-Online、Streamo 等引入生成式状态词元的方法若对每一帧做稠密监督，大量重复的静默标签会淹没稀疏的回复决策，令模型倾向于过度保持沉默。

本文跳出「用视觉压缩保历史、靠单独策略控时机」的惯性思路，重新审视主动生成在流式交互中的角色：主动生成不应只用来输出面向用户的回答，更可以成为把已观测视觉证据沉淀为可复用文本事实记录的统一接口，从而把实时感知监督、无查询记忆写入和主动任务响应收拢到同一条因果视觉-语言序列中。**核心 idea：用 Recent-N 滑动视觉窗口叠加模型主动生成的双粒度时序字幕作为异构记忆（PHCM），配合以输出锚点定额筛选状态变化与持续样本的稀疏监督策略（PSTL）和证据时刻校准的流式数据管线，在单一 4B 因果模型中统一感知、记忆与主动响应。**

## 方法详解

### 整体框架
OneStreamer 以单个因果多模态大模型（基于 Qwen3-VL-4B-Instruct 初始化）增量处理按时间到达的视频片段：视觉编码器与投影层将新帧映射为视觉词元，Recent-N 先进先出（FIFO）滑动窗口只保留最近 $N$ 帧的视觉特征，再与不断累积的文本历史（含历史字幕记录与对话）按时间交错拼接成严格因果的上下文序列。模型在每个决策点统一预测任务专属的控制词元，按需执行写入记忆、继续等待或输出用户可见回答三种动作。

```mermaid
%%{init: {'flowchart': {'rankSpacing': 24, 'nodeSpacing': 28, 'padding': 6, 'wrappingWidth': 400}}}%%
flowchart TD
    A["实时视频流 + 用户指令"] --> B["视觉编码与 Recent-N<br/>FIFO 滑动窗口"]
    B --> C["主动分层字幕记忆（PHCM）<br/>交错拼接近期视觉与双粒度文本记录"]
    F["证据对齐的流式数据合成<br/>（OneStreamer-1M 离线构建）"] -.->|训练序列与校准时刻| D
    C --> D["主动状态转移学习（PSTL）<br/>因果 LLM 预测控制词元与文本"]
    D -->|"</Observe> / </Summary>"| C
    D -->|"</Silence> / </Standby>"| B
    D -->|"</Response>"| E["输出用户可见回答"]
```

整套控制词表按职责分工清晰：`</Observe>` 与 `</Summary>` 分别触发局部细节字幕和事件级摘要的写入；`</Standby>` 仅用于主动问答，表示相关线索正在浮现但尚不足以作答；`</Response>` 触发面向用户的正式回答；`</Silence>` 则在各任务间共享，表示当前无需写入记录也不必回复，继续观察视频流。

### 关键设计

**1. 主动分层字幕记忆（PHCM）：用双粒度时序文本替代历史视觉特征，打破感知与记忆的上下文竞争**

上下文预算有限时，保留完整历史视觉词元既会拖慢推理，又会稀释模型对最新画面的注意力；而只留最近十几帧又无法回答历史回溯类问题。PHCM 的解法是将记忆写成紧凑、带时间区间的文本事实，并与 Recent-N 原始分辨率视觉窗口构成异构上下文。具体而言，模型在非用户回答时段主动预测两种记忆控制词元：`</Observe>` 负责高频记录短区间内直接可见的物体、动作、屏幕文字与状态变化，`</Summary>` 负责在完整事件或片段结束时沉淀更粗粒度的语义摘要。每条记录都严格限定只能描述已观测到的视频前缀，按生成顺序追加进文本历史。

这一设计同时打通了训练期的感知监督与推理期的长期记忆复用。训练时，因果流式字幕目标迫使模型细粒度理解已观测片段；推理时，即使源视频帧已经滑出 Recent-N 窗口，已写入文本历史的 `</Observe>` 和 `</Summary>` 记录依然保留在上下文中，后续任意新问题都可以直接读取这些与查询无关的客观事实，完全不需要外部检索器、额外记忆编码器或回查历史视觉特征。

**2. 主动状态转移学习（PSTL）：按输出锚点定额采样状态变化与持续样本，消除静默标签主导**

在长视频流中，绝大多数时间步都对应 `</Silence>`，真正触发记录或回答的词元极其稀疏。如果对所有状态词元施加均匀的交叉熵损失，梯度会被重复的静默标签主导，模型变得不敢开口；但若只监督状态发生跳变的时刻，又会让模型缺少「何时应当维持当前状态」的直接约束（例如连续多帧继续等待，或连续多个 `</Observe>` 分别记录不同局部细节）。

PSTL 按「前一个控制状态到当前控制状态」的转移类型 $X \rightarrow Y$ 将每条训练序列中的状态词元分组，并以所有指向任务输出锚点集合 $\mathcal{A}_\tau$（PHCM 中为 `</Observe>` 与 `</Summary>`，主动问答/交互中为 `</Response>`）的最大转移组规模作为全序列共享的监督定额：

$$q = \max_{X} \max_{a \in \mathcal{A}_\tau} n_{X \rightarrow a}, \qquad |\mathcal{I}_{X \rightarrow Y}| = \min(n_{X \rightarrow Y}, q)$$

每个转移组 $X \rightarrow Y$ 最多无放回均匀采样 $q$ 个位置纳入状态损失集合 $\mathcal{I} = \bigcup_{X,Y} \mathcal{I}_{X \rightarrow Y}$。由此，所有指向输出锚点的关键位置都能获得 100% 完整监督，而高频重复的 `</Silence> -> </Silence>` 等持久化状态组则被自动截断到与输出锚点相当的规模。尤为关键的是，未被选中的状态词元仅从状态分类损失中被掩码，仍然完整保留在教师强制的因果序列里参与后续注意力计算，且所有字幕与回答正文保持全量 next-token 监督；推理阶段则直接按学到的条件分布自回归采样，无需任何外部状态机或阈值策略。

**3. 证据对齐的流式数据合成：分离粗证据定位与细粒度响应时刻校准，构建 OneStreamer-1M**

开源流式问答数据普遍存在时序标注失真：有些标注把回复时刻定在证据出现之前，诱导模型依赖语言先验产生幻觉；另一些则把回复推迟到整段证据区间末尾，白白拖慢响应。为此，作者搭建了双分支离线转流式数据合成管线，并与清洗去污后的开源流式数据（Streamo、JoyAI-VL-Interaction、MMDuet2、ViSpeak、StreamForest、VideoChat-OL、Seeker、VST 等）合并为包含 1,160,004 条记录的 OneStreamer-1M，并对所有评测基准测试集执行了源视频级别的严格去污染。

在字幕分支中，先通过语义检索、场景切分与视觉丰富度筛选出事件密集的视频，再用 Gemini3.1Pro 与 Seed2.1Pro 生成帧/片段级、事件段级和整视频级三层带时间戳的标注并反向核验事实一致性，最后严格按区间结束时刻释放 `</Observe>` 与 `</Summary>`（整视频摘要则作为片尾指令后的 `</Response>` 目标）。在问答分支中，先由闭源模型结合元数据按能力模板生成问答并定位粗粒度证据区间，再用 Qwen3.5-397B-A17B 仅凭该区间视频检验能否独立答对以过滤伪区间；随后在验证通过的区间内按 1 秒步长、4 fps 滑动前缀窗口做细粒度响应时刻校准——推理类任务用 Qwen3.5-9B 计算参考答案在 4 秒窗口下的条件概率几何平均（逆困惑度），感知类任务用 WeMM-Embedding-9B 计算 2 秒窗口与目标事件描述的余弦相似度，经 3 点中值平滑后取首个落在峰值下方 0.04 容差内的最早候选秒，并再次用 Qwen3.5-9B 校验前缀可答性。这套校准将响应时刻平均提前了 13.72 秒（86.62% 的样本获得更早触发时刻），并顺理成章地将整条问答序列切分为证据出现前的 `</Silence>`、证据浮现中的 `</Standby>` 与校准时刻的 `</Response>`。

### 一个完整示例
以论文中「寻找阅读地点」的历史记忆场景和「主动计数」场景为例，可以直观看到这套统一机制如何运转。在室内漫游视频里，相机经过楼上区域时，模型主动在对应时刻触发 `</Observe>` 记下「黄色小桌与摆放的书籍」，并在房间切换时触发 `</Summary>` 汇总当前空间上下文；即便一分钟后这些画面早已滑出 Recent-16 视觉窗口，当用户突然询问「孩子们可以去哪看书」时，模型仍能直接从交错拼接的文本记忆里提取证据，立即输出 `</Response>`「楼上的黄色小桌」。而在主动计数任务中，面对反复出现的目标事件，模型在空白期持续输出 `</Silence>`，在目标动作刚萌芽时切入 `</Standby>`，一旦新证据满足触发条件便立刻发出 `</Response>`，将计数从 1 实时递增至 3，随后恢复静默等待下一次变化。

### 损失函数 / 训练策略
状态控制词元仅在 PSTL 选出的索引集合 $\mathcal{I}$ 上计算交叉熵损失，而跟随在 `</Observe>`、`</Summary>`、`</Response>` 之后的全部文本正文则计算标准全量 next-token 交叉熵损失：

$$\mathcal{L}_{\mathrm{state}} = -\frac{1}{|\mathcal{I}|} \sum_{i \in \mathcal{I}} \log p_\theta(z_i \mid c_i)$$

其中 $z_i$ 为位置 $i$ 的真实控制词元，$c_i$ 为其之前的因果视觉-文本上下文。模型从 Qwen3-VL-4B-Instruct 初始化，注册新增控制词元后，冻结视觉编码器，仅对多模态投影层和 LLM 做单阶段全量监督微调（SFT）。训练语料由 OneStreamer-1M 与采样自 LLaVA-Video 的离线数据组成，共 991,773 条加载样本，经软打包（soft packing）为 150,261 条最长 131,072 token 的序列；在 32 张 NVIDIA H200 GPU 上使用 PyTorch FSDP、FlashAttention-2、BF16 精度与全激活重计算训练 1 个 epoch（1,174 步），全局 batch size 为 128，采用 AdamW 优化器，峰值学习率 $1 \times 10^{-5}$、最小学习率 $1 \times 10^{-6}$（3% 线性预热 + 余弦衰减），动态帧率 1–4 FPS（单样本最多 2,048 帧）。

## 实验关键数据

### 主实验
OneStreamer（4B）在 4 个感知与记忆基准及 4 个主动响应基准上全部取得第一，相对同尺寸 Qwen3-VL-4B 基线平均相对提升 25.0%，相对各基准最强竞争方法平均相对提升 6.1%，并全面超越 11B 参数的 MOSS-VL-Realtime。

| 方法 | 参数量 | OVOBench (Overall) | StreamingBench (RT) | OVBench (Avg.) | ODVBench (Overall) | ProactiveVQA (Avg.) | OmniMMI (Avg.) | OVO-Timing (Avg. F1) | ViSpeak (Avg.) |
|------|--------|--------------------|---------------------|----------------|--------------------|---------------------|----------------|----------------------|----------------|
| StreamForest | 7B | 55.6 | 77.3 | 65.4 | 59.9 | - | - | - | - |
| VideoChat3 | 4B | 58.5 | 81.9 | 62.5 | 70.8 | 37.6 | 24.6 | 33.6 | 1.05 |
| JoyAI-VL-Interaction | 8B | 59.1 | 82.7 | 62.3 | 68.6 | 29.6 | 17.8 | 20.0 | 2.16 |
| AURA | 8B | 65.3 | 83.2 | 58.3 | 58.8 | 30.8 | 25.4 | 11.1 | 0.87 |
| MOSS-VL-Realtime | 11B | 70.2 | 82.9 | 53.7 | 63.9 | 47.2 | 32.7 | 38.5 | 2.48 |
| Qwen3-VL (base) | 4B | 58.8 | 81.8 | 55.4 | 57.6 | 34.3 | 29.4 | 29.4 | 2.41 |
| **OneStreamer (本文)** | **4B** | **72.1** | **86.9** | **66.8** | **71.3** | **48.7** | **36.6** | **41.6** | **2.87** |

### 消融实验

下表对比了不同历史表示（同一 checkpoint、Recent-16 视觉窗口）在精度与 360 秒 OVOBench 样本（单卡 H200）回答阶段效率上的表现：

| 配置 | 视觉上下文 | 字幕记忆 | OVOBench ASI | OVOBench EPM | OVOBench RT | OVOBench Overall | StreamingBench RT | 显存 (GB) ↓ | 上下文 Token ↓ | TTFT (s) ↓ |
|------|------------|----------|--------------|--------------|-------------|------------------|-------------------|-------------|----------------|------------|
| Full | 完整历史 | × | 67.6 | **63.0** | 70.9 | 70.9 | 80.5 | 25.18 | 62,094 | 4.560 |
| FIFO | Recent-16 | × | 63.5 | 62.0 | 80.9 | 70.1 | 86.3 | **9.69** | **3,036** | **0.094** |
| **PHCM (本文)** | **Recent-16** | **✓** | **71.6** | 62.6 | **81.4** | **72.1** | **86.9** | 9.98 | 4,308 | 0.124 |

下表对比了不同状态词元监督策略（相同数据、序列与文本监督）在主动响应基准上的效果：

| 状态选择策略 | 状态损失 | 监督比例 | ProactiveVQA (Avg) | OmniMMI (Avg) | OVO-Timing (Avg F1) | 说明 |
|--------------|----------|----------|--------------------|---------------|---------------------|------|
| All state tokens | CE | 100.0% | 26.1 | 30.8 | 1.5 | 重复静默标签主导，严重退化 |
| All state tokens | Focal | 100.0% | 47.0 | 32.8 | 26.5 | 频次平衡 Focal Loss 缓解但仍落后 |
| Random Sparse | CE | 27.5% | 26.6 | 27.4 | 1.4 | 同稀疏度随机采样无效 |
| Transition Only | CE | 18.1% | 46.7 | 27.4 | 15.3 | 缺少状态持续监督，时序定位偏弱 |
| **PSTL (本文)** | **CE** | **27.5%** | **48.7** | **36.6** | **41.6** | 仅监督 27.5% 状态词元，三项全面领先 |

### 关键发现
- **PHCM 不是感知与记忆的折中，而是双向超越**：相比仅留近期帧的 FIFO，加入 PHCM 后 OVOBench-Backward 的 ASI 从 63.5 跃升至 71.6（+8.1），同时实时感知在 OVOBench RT（80.9 → 81.4）与 StreamingBench RT（86.3 → 86.9）上继续走高；相比保留全量视觉历史的 Full，PHCM 不仅实时感知大幅领先，ASI 还反超 4.0 分，并将上下文长度压缩 93.1%、显存降低 60.4%、TTFT 从 4.560 秒降至 0.124 秒。
- **双粒度字幕互补且无法仅靠推理期提示复现**：仅保留 `</Observe>` 时 OVOBench Overall 为 71.7，仅保留 `</Summary>` 为 71.2，两者合用升至 72.1；而去掉 60K 主动字幕训练数据后，即便在推理期用相同提示让模型通过 `</Response>` 写记忆，OVOBench Overall 反降 0.1 分（70.0 → 69.9），且无记忆纯视觉评测在 6 项设置上也全面落后，证明字幕监督本身就在强化前缀视觉感知。
- **在线建记忆满足实时吞吐**：在 360 秒 StreamingBench 片段上按每秒更新一次、32 秒（128 帧 @ 4 FPS）视觉窗口实测，PHCM 平均每次更新耗时 0.636 秒（低于 1 秒实时红线，全片生成 26 条 `</Observe>` 和 2 条 `</Summary>`），峰值显存仅 10.327 GiB；而 Full 方案平均每次更新高达 4.013 秒，完全无法跟上实时流。
- **响应时刻校准带来最高性价比的数据收益**：在渐进式数据消融中，CQTC 阶段不增加任何新样本，仅做内容核验与响应时刻校准，就把 OVO-Timing 从 33.0 推高到 42.0（+9.0），五基准均值从 53.4 升至 55.6。
- **PSTL 的收益来自结构化平衡而非单纯稀疏化**：在同样 27.5% 的监督比例下，Random Sparse 的 OVO-Timing 仅 1.4，而 PSTL 达到 41.6；Transition Only 去掉状态持续监督后在 OmniMMI（27.4 vs. 36.6）和 OVO-Timing（15.3 vs. 41.6）上大幅掉点，说明状态跳变与状态持续必须同时监督。

## 亮点与洞察
- **把「主动生成」重定义为感知、记忆与响应的共享接口**：现有工作常把记忆压缩和主动回复当成两个独立子系统拼接，而 OneStreamer 让同一套控制词元机制既负责向内部文本历史写客观事实，又负责向外部用户输出答案，架构极简且无需外部检索器或记忆编码器。
- **PSTL 的序列级定额采样设计简洁而高效**：不改模型结构、不改损失函数形式（直接用标准 CE）、也不删改因果序列中的任何词元，仅通过输出锚点决定每类状态转移的采样上限，就在 27.5% 的状态监督量下大幅击败全量 Focal Loss，这一思路可直接迁移到任意长序列稀疏事件检测、流式语音打断控制和机器人动作触发任务中。
- **「证据存在区间」与「最早可答时刻」的显式解耦**：数据合成中先验证粗区间可答性，再用滑窗似然/相似度中值平滑回溯最早充分时刻，把响应时刻平均提前 13.72 秒，既避免过早幻觉又消除拖延标注，为流式多模态数据工程提供了可复用的校准范式。
- **异构记忆（近期像素 + 远期文本）的工程实用性**：在 6 分钟视频上，PHCM 相对纯 FIFO 仅增加 1,272 个 token、0.29 GB 显存和 0.030 秒 TTFT，却把远期回溯能力拉到超越完整视觉历史的水平，非常契合端侧或低延迟部署。

## 局限与展望
- **细微动作方向误判且缺乏事后自我纠错**：附录 F.3 的失败案例显示，模型在第 10 秒误将「打开打印机盖子」描述为「正在合上打印机」，随后第 11–13 秒画面已清晰暴露内部结构，模型却持续输出 `</Silence>` 而未修正先前发言；引入显式的纠错控制词元或基于新证据的记忆覆写机制是值得探索的方向。
- **超长视频下文本记忆仍会线性累积**：目前评测视频多在数分钟量级（如 360 秒约生成 28 条记录、额外 1,272 token），但若面向数小时乃至全天候穿戴式视频流，纯追加的文本历史终将膨胀，未来仍需引入更高层的周期性摘要折叠或遗忘机制。
- **文本记录对纯视觉细节的潜在信息损耗**：在 OVOBench 的 EPM 子项上，PHCM（62.6）仍略低于保留全量视觉历史的 Full（63.0），说明一旦早期字幕漏记了某个冷门视觉属性（如未提及的背景小物件颜色），仅靠文本记忆无法回溯原始像素。
- **训练依赖强闭源模型合成与未探索强化学习微调**：OneStreamer-1M 的字幕标注和粗定位高度依赖 Gemini3.1Pro、Seed2.1Pro 与 Qwen3.5-397B-A17B，且当前仅做了单阶段 SFT，结合在线时序奖励的强化学习后训练有望进一步优化精准触发边界。

## 相关工作与启发
- **vs Streamo / VideoLLM-Online**：二者同样采用生成式状态词元控制流式回复，但主要面向用户可见响应，且使用全量状态监督或频次平衡 Focal Loss；OneStreamer 将同一接口扩展到与查询无关的字幕记忆写入，并用 PSTL 选择性监督状态转移与持续，在 OVO-Timing 上比 Focal Loss 方案高出 15.1 分（41.6 vs. 26.5）。
- **vs Flash-VStream / StreamForest / CurveStream**：这类方法通过在特征空间压缩或层级管理历史视觉词元来扩展记忆，容易在有限上下文内与当前帧竞争注意力并带来高昂显存开销；OneStreamer 保留无损近期视觉窗口、将远期历史转为紧凑文本事实，在 OVBench 和 ODVBench 上以 4B 参数超越 7B 的 StreamForest。
- **vs Video Streaming Thinking / Think-as-you-see**：流式思考方法持续输出内部推理链以辅助理解，但推理轨迹偏任务导向、不易作为客观事实跨查询复用；OneStreamer 的 PHCM 专门监督带时间区间的客观局部描述与事件摘要，使历史记录天然服务于未来未知问题。
- **vs StreamingVLM**：StreamingVLM 通过固定滑动窗口维持无限长视频流的实时吞吐，但会彻底遗忘窗口之外的早期事件；OneStreamer 在保持几乎同等低延迟（仅增 0.030 秒 TTFT）的前提下补齐了长程历史回溯能力。

## 评分
- 新颖性: ⭐⭐⭐⭐☆ 将主动生成统一为记忆写入与任务响应的共享接口，配合 PSTL 定额转移采样和两阶段时刻校准，视角清晰且各组件高度咬合。
- 实验充分度: ⭐⭐⭐⭐⭐ 覆盖 8 个主流流式理解与主动交互基准、跨 4B–11B 多基线公平复测，且包含详尽的记忆层级、状态监督、数据渐进与在线吞吐实测消融。
- 写作质量: ⭐⭐⭐⭐⭐ 问题提炼精准，正文与附录细节完备（含数据配比、去污方式、评测帧率及失败案例分析），读来非常扎实。
- 价值: ⭐⭐⭐⭐⭐ 证明 4B 模型凭借「近期像素 + 远期分层文本」与干净的时序监督即可全面领跑流式交互，工程落地与学术复用价值都很高。

<!-- RELATED:START -->

<div class="related-papers" markdown="1">

## 相关论文

- [\[ICLR 2026\] QueryStream: Advancing Streaming Video Understanding with Query-Aware Pruning and Proactive Response](../../ICLR2026/video_understanding/querystream_advancing_streaming_video_understanding_with_query-aware_pruning_and.md)
- [\[NeurIPS 2026\] StreamOV: Streaming Omni-Video Understanding via Evidence-Guided Memory and Response Triggering](../../NeurIPS2026/video_understanding/streamov_streaming_omni-video_understanding_via_evidence-guided_memory_and_respo.md)
- [\[ICLR 2026\] Memento: Toward an All-Day Proactive Assistant for Ultra-Long Streaming Video](../../ICLR2026/video_understanding/memento_toward_an_all-day_proactive_assistant_for_ultra-long_streaming_video.md)
- [\[ICLR 2027\] SAM3RL: Memory Control via Reinforcement Learning for Visual Object Tracking](sam3rl_memory_control_via_reinforcement_learning_for_visual_object_tracking.md)
- [\[EMNLP 2026\] LongSpace: Exploring Long-Horizon Spatial Memory from Perception to Recall in Video](../../EMNLP2026/video_understanding/longspace_exploring_long_horizon_spatial_memory_from_perception_to_recall_in_vid.md)

</div>

<!-- RELATED:END -->
