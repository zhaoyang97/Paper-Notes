---
title: >-
  [论文解读] Live Assistant: Learning Whether, When, and Whom to Assist in Real-World Live Social Streams
description: >-
  [ICLR 2027][视频理解][流式视频理解] 本文提出 LiveAssistant 框架，将真实直播场景下的辅助任务形式化为融合原生音视频、弹幕评论与平台信号的混合主动多方决策问题，并通过标记感知多轮微调（MA-MSFT）与流式多轮组序列策略优化（SM-GSPO）联合解决「是否介入、何时介入、服务谁、说什么」，在自建真实直播评测基准上将状态决策准确率、对象路由准确率与端到端任务准确率分别提升至 71.14%、72.67% 和 58.41%。
tags:
  - "ICLR 2027"
  - "视频理解"
  - "流式视频理解"
  - "直播助手"
  - "混合主动决策"
  - "多模态大模型"
  - "多轮强化学习"
---

[![在线阅读](https://img.shields.io/badge/%E5%9C%A8%E7%BA%BF%E9%98%85%E8%AF%BB-papernotes.org-1f6feb?style=flat-square&logo=readthedocs&logoColor=white)](https://papernotes.org/ICLR2027/video_understanding/live_assistant_learning_whether_when_and_whom_to_assist_in_real-world_live_socia/)  
📖 在 [papernotes.org](https://papernotes.org/ICLR2027/video_understanding/live_assistant_learning_whether_when_and_whom_to_assist_in_real-world_live_socia/) 阅读本文：支持目录导航、公式/图表渲染与全站搜索。

# Live Assistant: Learning Whether, When, and Whom to Assist in Real-World Live Social Streams

**会议**: ICLR 2027  
**arXiv**: [2609.27303](https://arxiv.org/abs/2609.27303)  
**OpenReview**: [https://openreview.net/forum?id=LmDEPsjxJH](https://openreview.net/forum?id=LmDEPsjxJH)  
**领域**: 视频理解  
**关键词**: 流式视频理解, 直播助手, 混合主动决策, 多模态大模型, 多轮强化学习  
**网页版**: [https://papernotes.org/ICLR2027/video_understanding/live_assistant_learning_whether_when_and_whom_to_assist_in_real-world_live_socia/](https://papernotes.org/ICLR2027/video_understanding/live_assistant_learning_whether_when_and_whom_to_assist_in_real-world_live_socia/)  

## 一句话总结
本文提出 LiveAssistant 框架，将真实直播场景下的辅助任务形式化为融合原生音视频、弹幕评论与平台信号的混合主动多方决策问题，并通过标记感知多轮微调（MA-MSFT）与流式多轮组序列策略优化（SM-GSPO）联合解决「是否介入、何时介入、服务谁、说什么」，在自建真实直播评测基准上将状态决策准确率、对象路由准确率与端到端任务准确率分别提升至 71.14%、72.67% 和 58.41%。

## 研究背景与动机
流式视频理解（streaming video understanding）近年来在因果感知、在线问答、回复时机判断以及长上下文推理上进展迅速，代表系统如 VideoLLM-online、Dispider、LiveStar 和 MMDuet2 已经能够在持续视频流中根据外部指令或触发条件决定何时开口。然而，真实直播间并不是单向播放的纯视频，而是一个由原生音视频、实时弹幕、礼物打赏、在线人数变化与房间元数据交织演化的多方社交环境。同一个直播间里，观众可能需要对反复被问及的问题给出即时解答，主播则需要关于观众困惑点、直播节奏或突发需求的运营提示。现有流式视频模型几乎都默认单一受众且依赖外部显式提问，而既有的直播相关系统（如 LiveBot、LiViBench、Click-to-Ask、VideoModerator）大多只聚焦于弹幕生成、被动问答或内容审核等单一子任务，未能把多源社交信号与多角色主动介入统一到同一个决策过程里。

在真实直播流中训练一个统一的主动助手，面临三层相互耦合的难题。首先是监督数据缺失：模型需要按时间切片严格对齐原生音视频、社交平台事件以及每个决策窗口内「沉默 / 记笔记 / 发言」的完整因果轨迹，而非孤立的单轮问答对。其次是训练信号严重失衡：结构化输出中决定系统行为的核心标记（状态、接收者、任务类型）往往只占一两个 token，而回复正文占绝大多数长度，常规按 token 平均的交叉熵损失会把梯度主要花在措辞润色上，导致关键路由与激活决策学不稳。第三是部署时的暴露偏差（exposure bias）：线上推理时每一步生成的沉默、私有记忆更新或对外回复都会进入后续轮次的上下文，早期一次误判会沿时间轴不断放大，仅靠基于参考历史的监督微调难以让策略学会在自身历史下保持长期一致。

针对这三层瓶颈，本文从「统一决策协议 + 两阶段策略优化」切入：将直播辅助统一建模为面向多方社交流的自回归序列决策，先构建真实直播轨迹数据引擎，再依次解决稀疏标记监督不足和自生成轨迹的跨轮信用分配问题。**核心 idea：让单一多模态自回归策略在每个 10 秒直播窗口内基于原生音视频与同步社交信号在 `OBS`（继续观察）、`MEM`（更新私有语义记忆）和 `ANS`（定向回复观众或主播）之间做混合主动决策，先通过标记感知加权与受限状态焦点损失（MA-MSFT）夯实结构化协议，再用兼顾单轮与整条轨迹信用分配的在策略多轮强化学习（SM-GSPO）消除长流部署中的暴露偏差。**

## 方法详解

### 整体框架
LiveAssistant 将连续直播流按 10 秒切片组织为因果输入序列，每个时间步的输入包含原生视频帧、原生音频以及序列化为带时间戳文本的同步社交信号（评论、礼物、观众动态与房间元数据）。模型基于 Qwen3-Omni-30B-A3B 的 thinker 模块构建，将历史媒体 token、社交信号与助手历史动作按时间顺序拼接，由单一自回归策略输出三种结构化动作之一：`OBS`（保持沉默继续观察）、`MEM`（写入供后续参考的私有语义记忆）或 `ANS`（面向 `viewer` 或 `host` 发出包含任务标签与 grounded 正文的外部消息）。训练分为数据轨迹构建、MA-MSFT 监督微调和 SM-GSPO 流式多轮强化学习三个阶段；推理阶段则配合有界滑窗缓存，保留最近 12 轮完整多模态感知并驱逐早期音视频状态，仅靠文本与 `MEM` 维持长流语义连贯。

```mermaid
%%{init: {'flowchart': {'rankSpacing': 24, 'nodeSpacing': 28, 'padding': 6, 'wrappingWidth': 400}}}%%
flowchart TD
    A["原生音视频 + 同步社交信号<br/>按 10 秒切片输入"] --> B["直播轨迹数据引擎<br/>对齐重建 + 标注校验"]
    B --> C["标记感知多轮微调 (MA-MSFT)<br/>协议标记加权 + 受限状态焦点损失"]
    C --> D["流式多轮 GSPO (SM-GSPO)<br/>在策略多轮采样 + 轮级/轨迹级信用分配"]
    D --> E["有界长流推理缓存<br/>近 12 轮全分辨率 + MEM 长程记忆"]
    E -->|继续观察 / 更新记忆 / 定向回复| F["OBS / MEM / ANS<br/>(Viewer 或 Host)"]
```

### 关键设计

**1. 直播轨迹数据引擎：把真实直播回放与平台日志转为因果决策轨迹**

真实直播流中音视频与社交事件异步涌入，缺乏可直接用于混合主动决策的逐窗口监督。本文构建了一套自动化轨迹构建管线，对真实录制的直播回放与平台日志按 10 秒决策窗口进行时间对齐，把原生音视频与同期评论、礼物、观众动态和房间元数据打包成连续上下文。随后由 Gemini 3.1 Pro 基于每个时间步可用的因果前缀生成符合统一协议的 `OBS`、`MEM` 或 `ANS` 动作，再经自动规则校验与人工审校，严格把控时序一致性、接收者与任务组合的合法性以及回复内容对直播事实的忠实度。划分数据集时严格按直播间（room）隔离后再切分连续训练窗口，避免同场直播片段跨训练/测试集泄漏。

**2. 标记感知多轮微调（MA-MSFT）：放大稀疏结构标记的监督信号**

在统一动作协议中，不同状态的输出长度极不对称：一次 `OBS` 往往只有单个标记 token，而 `MEM` 和 `ANS` 附带大段自然语言内容。如果直接做标准 token 级交叉熵微调，梯度会被长正文稀释，模型很容易把句式写得很通顺，却在「该不该说话」和「该发给观众还是主播」上频繁出错。MA-MSFT 从两个互补角度强化结构监督：一方面在全词表似然损失中引入标记感知权重，对状态、接收者和任务标记赋予更高权重，同时保留开放词表的流畅生成能力；另一方面，由于全词表 softmax 仍会把状态标记淹没在海量无关词中，方法直接从同一组 logits 中截取 `OBS / MEM / ANS` 三个状态对应的受限分布，并施加类别加权的焦点损失（focal loss）：

$$\mathcal{L}_{\mathrm{state}} = -\frac{\sum_{t=1}^{T}\beta_{z_t}\operatorname{sg}\!\left[(1-\pi^{\mathcal{S}}_{\theta}(z_t \mid h_t))^{\gamma}\right]\log \pi^{\mathcal{S}}_{\theta}(z_t \mid h_t)}{\sum_{t=1}^{T}\beta_{z_t}}$$

其中 $\pi^{\mathcal{S}}_{\theta}$ 是仅在三类状态上归一化的概率分布，$\beta_{z_t}$ 用于缓解三类状态频次不均，$\gamma$ 聚焦难判定的边界窗口，$\operatorname{sg}$ 截断梯度防止焦点权重引入不稳定优化路径。最终损失为加权词表损失与受限状态损失之和 $\mathcal{L}_{\mathrm{MA\text{-}MSFT}} = \mathcal{L}_{\mathrm{vocab}} + \alpha \mathcal{L}_{\mathrm{state}}$，在进入强化学习前先建立稳固的结构化协议基础。

**3. 流式多轮 GSPO（SM-GSPO）：在自生成轨迹上联合分配轮级与轨迹级信用**

仅靠参考历史做微调会让模型产生暴露偏差：线上每一步自己输出的 `OBS`、`MEM` 或 `ANS` 都会成为后续轮次的输入前缀，一旦前面漏记一条 `MEM` 或误发一次回复，后续判断就会连锁走偏。SM-GSPO 在每个训练步同步常驻采样模型，在真实直播流上以自回归方式连续 rollout 一组（$G=5$）完整的多轮轨迹，每轮只条件于当前流输入与模型自己先前生成的动作，从而在训练期直接面对部署时的状态分布。

奖励与信用分配分为单轮和整轨两个粒度。在单轮层面，每个时间步根据格式、状态、接收者、任务及消息数量的准确性获得结构奖励，若正确预测了 `ANS` 状态，还会调用 Qwen3-VL 裁判模型给出 $[0,1]$ 的语义内容分，并结合格式门控与状态塑形项汇总为轮级奖励；在轨迹层面，则累计整条 rollout 的结构奖励衡量长程一致性。随后在每组 rollout 内部对轮级奖励和轨迹级奖励分别标准化，得到轮级优势 $A_{g,t}$ 与轨迹级优势 $A_g$。优化时，轮级优势严格作用域限定在当前轮生成的助手 token 上，配合该轮的序列级 GSPO 重要性比率 $\rho_{g,t}$；轨迹级优势则作用于整条轨迹的全部助手 token，配合整轨比率 $\rho_g$：

$$\mathcal{L}_{\mathrm{SM\text{-}GSPO}} = \frac{1}{\sum_g T_g}\sum_{g,t}\ell(\rho_{g,t}, A_{g,t}) + \frac{1}{G}\sum_g \ell(\rho_g, A_g)$$

这种双粒度作用域设计既保留了每个 10 秒窗口的局部密集反馈（纠正单步激活与路由错误），又迫使策略对跨轮记忆积累和整体介入节奏负责，避免了纯轮级优化为了眼前得分而放弃写入 `MEM` 的短视行为。

**4. 有界长流推理缓存：近程高分辨率感知与远程压缩记忆分离**

直播可持续数小时，若将全部历史音视频 token 一直留在 KV cache 中会迅速撑爆显存与上下文窗口。LiveAssistant 在推理期维护一个流式缓存，始终固定保留系统指令以及最近 12 轮（即最近 2 分钟）的全分辨率音视频与平台信号；超过滑窗的早期音视频状态被直接驱逐，而历史 `MEM` 更新和已发文本消息继续留在上下文中，以极低 token 开销维持跨长时间跨度的语义连续性。

### 损失函数 / 训练策略
模型以 Qwen3-Omni-30B-A3B 的 thinker 为初始化底座，采用两阶段训练。第一阶段 MA-MSFT 在 115 个直播间（连续 5 至 12 轮窗口）上做全参数微调，训练 3 个 epoch，全局 batch size 为 512，峰值学习率 $1\times 10^{-5}$，上下文长度 32,768 token。第二阶段 SM-GSPO 从 MA-MSFT 检查点出发，在与 SFT 互斥的 8 个直播间上做在策略多轮强化学习，每组采样 $G=5$ 条 12 轮轨迹，每个 rollout batch 执行 2 次优化器更新，学习率降至 $1\times 10^{-7}$，采样温度 0.5。基准评测统一采用贪心解码（greedy decoding），单轮最大生成长度限制为 64 token，所有输入严格按时间因果顺序流式馈入。

## 实验关键数据
评测基准来自与训练集完全隔离的 14 个真实直播间，包含 275 个连续片段、13,812 个唯一 10 秒切片（总计 38.4 小时），覆盖 9 个内容垂类与 7 种语言，包含 625,119 条评论与 19,217 条礼物记录。优化语料则来自 123 个直播间（115 个用于 MA-MSFT，8 个用于 SM-GSPO），总计 320.8 小时、412 万余条评论。核心指标包括总体状态准确率（State All）、三类状态召回率（OBS / MEM / ANS）、对象路由准确率（Recipient All 及 Viewer / Host 分角色准确率）、端到端任务准确率（Task，状态判错即计 0 分）以及语义内容分（Sem.）。

### 主实验

| 方法 | 输入模态 | State All | OBS | MEM | ANS | Recipient All | Viewer | Host | Task | Sem. |
|------|----------|-----------|-----|-----|-----|---------------|--------|------|------|------|
| Dispider | V | 46.51 | NA | NA | NA | NA | NA | NA | NA | NA |
| LiveStarPro | V | 42.85 | NA | NA | NA | NA | NA | NA | NA | NA |
| LiveCC | V | 27.06 | NA | NA | NA | NA | NA | NA | NA | NA |
| StreamingVLM | V | 2.17 | NA | NA | NA | NA | NA | NA | NA | NA |
| MMDuet2 | V | 0.82 | NA | NA | NA | NA | NA | NA | NA | NA |
| Qwen3-VL-4B | V+C+G | 42.17 | 32.42 | 23.48 | 79.06 | 66.87 | 75.86 | 11.45 | 41.94 | NA |
| Qwen3-VL-8B | V+C+G | 52.51 | 49.09 | 33.39 | 78.05 | 50.34 | 52.61 | 36.35 | 38.24 | NA |
| Qwen3.5-9B | V+C+G | 43.22 | 25.71 | 28.69 | 90.44 | 68.33 | 74.43 | 30.72 | 46.43 | NA |
| Qwen3.5-27B | V+C+G | 43.30 | 23.79 | 35.07 | 87.92 | 71.05 | 76.48 | 37.55 | 40.12 | NA |
| Qwen3-Omni-30B-A3B | A+V+C+G | 32.59 | 14.11 | 3.73 | 96.12 | 48.65 | 47.76 | 54.05 | 49.23 | NA |
| InternVL3.5-8B | V+C+G | 58.05 | 78.50 | 27.00 | 51.02 | 29.21 | 29.30 | 28.66 | 27.34 | NA |
| InternVL3.5-14B | V+C+G | 33.13 | 16.92 | 3.44 | 93.09 | 49.36 | 49.33 | 49.50 | 30.51 | NA |
| **LiveAssistant** | **A+V+C+G** | **71.14** | **78.84** | **48.20** | **79.26** | **72.67** | **75.57** | **56.71** | **58.41** | **81.78** |

（注：A 表示原生音频，V 表示视频，C 表示评论，G 表示礼物；原生流式视频模型仅按其公开输出协议映射并评测 State All。）

### 消融实验

| 训练策略 | State All | MEM | Recipient All | Task | 说明 |
|----------|-----------|-----|---------------|------|------|
| Ordinary multiturn SFT | 69.36 | 35.99 | 63.54 | 51.12 | 普通多轮监督微调基线 |
| MA-MSFT | 70.05 | 36.50 | 66.42 | 52.55 | 引入标记加权与受限状态焦点损失，对象路由 +2.88% |
| MA-MSFT + turn level GSPO | 69.98 | 28.52 | 68.81 | 54.46 | 仅用单轮奖励 RL，路由与任务提升但 MEM 骤降 7.98% |
| **MA-MSFT + SM-GSPO** | **71.14** | **48.20** | **72.67** | **58.41** | 加入轨迹级信用后 MEM 飙升 +19.68%，全指标最优 |

### 关键发现
- **轨迹级信用对「私有记忆」起决定性作用**：对比消融表最后两行可以看到，只做 turn-level GSPO 时，虽然 Recipient All（66.42 → 68.81）和 Task（52.55 → 54.46）有所提升，但 MEM 召回率反而从 36.50% 暴跌到 28.52%。这是因为写一条私有记忆在当前轮往往没有显式的对外内容分奖励，纯轮级优化会诱导策略跳过 `MEM`；加入整条轨迹级信用（SM-GSPO）后，MEM 召回率猛增至 48.20%，同时带动 State All、Recipient All 和 Task 全面创下新高。
- **通用多模态大模型在流式社交决策上存在严重的模式塌缩与角色偏置**：零样本提示下的通用 VLM/Omni 模型（如未微调的底座 Qwen3-Omni-30B-A3B 与 InternVL3.5-14B）往往呈现极端「话痨」倾向，ANS 召回高达 93%–96%，但 OBS 只有 14%–17%、MEM 仅 3% 左右，导致整体状态准确率仅 33% 上下；同时大多数模型在稀缺的 Host 路由上表现薄弱（如 Qwen3-VL-4B 仅 11.45%），而 LiveAssistant 在保持高 OBS 节制（78.84%）的同时将 Host 路由提升到 56.71%。
- **原生流式视频模型难以直接迁移到直播社交场景**：现有原生流式模型（Dispider、LiveStarPro、LiveCC、StreamingVLM、MMDuet2）只看视频且缺乏对评论、礼物和房间状态的原生建模，同时协议不支持 `MEM` 与多角色路由，在直播状态决策上最高也仅 46.51%，与 LiveAssistant 的 71.14% 差距显著。

## 亮点与洞察
- **把「沉默 / 记笔记 / 定向发言」统一进同一套轻量结构化协议**：用 `<obs>`、`<mem>...</mem>`、`<ans><recipient>[task]...</ans>` 将时机控制、长程记忆管理和多方路由压缩为同一自回归策略的输出空间，让模型在推理期既能用 `MEM` 为有界滑窗缓存提供语义压缩，又能在训练期直接对每个结构标签施加重加权和强化学习奖励。
- **针对短结构标记被长正文淹没的双重抑制（MA-MSFT）**：仅靠调高 token 权重仍受制于数十万词表的分母竞争，作者把「全词表标记加权」与「三状态受限 softmax + 类别加权焦点损失」结合，是一个非常干净且可直接迁移到任何「短控制符 + 长生成正文」场景（如工具调用路由、Agent 思考/行动切换）的通用微调 trick。
- **用实证揭示了多轮流式 RL 中「只给单轮奖励会杀死隐式记忆动作」的现象**：消融实验中 turn-level GSPO 导致 MEM 召回大幅回落，而加上 trajectory-level GSPO 后立刻反转暴涨，为后续做带隐式记忆或长期规划的多轮 Agent RL 提供了非常直观的信用分配范式。

## 局限与展望
- **作者承认的局限**：当前基准覆盖 9 个内容垂类和 7 种语言，跨未见平台与新垂类的泛化仍有待验证；面向主播（Host）的样本远少于面向观众（Viewer），导致 Host 路由仍是数据受限瓶颈（56.71% vs 75.57%）；语义内容质量依赖 Qwen3-VL 自动裁判，难免继承模型评审偏差；此外，10 秒固定决策窗口限制了强互动场景下的亚秒级响应精度。
- **方法与实验层面的潜在不足**：轨迹监督由 Gemini 3.1 Pro 生成后再经校验，策略上限可能隐式受限于教师模型的决策偏好与风格；主实验表中通用多模态基线的语义内容分（Sem.）均为 `NA`，无法直观比较 LiveAssistant 与未微调强模型在生成内容本身的有用性差距；另外，消融实验集中在训练阶段对比，缺少对滑窗长度（12 轮）、社交模态贡献（如去掉评论或礼物后的掉点）以及焦点损失超参敏感性的细粒度拆解。
- **可行的改进方向**：未来可将固定 10 秒切片升级为事件驱动或自适应步长的决策触发（如弹幕突增或语音停顿处即时唤醒），对稀缺的主播运营提示引入针对性采样或合成增强，并补充真实直播间的人工盲评与线上交互延迟评测。

## 相关工作与启发
- **vs 原生流式视频模型（Dispider / LiveStar / MMDuet2 / StreamingVLM）**：它们专注于纯视频或音视频流中的因果感知、回复时机判断与有界缓存管理，默认服务单一提问者；LiveAssistant 将其扩展到融合评论、礼物与房间动态的多方社交直播流，增加了「服务谁（Viewer vs Host）」的路由维度和显式 `MEM` 状态，并在多轮 RL 中引入了轮级+轨迹级双粒度 GSPO。
- **vs 直播专属基准与系统（LiViBench / Click-to-Ask / VideoModerator）**：这些工作已经利用了弹幕和平台信号，但分别局限于被动问答、单一观众辅助或内容风控；LiveAssistant 首次将主动发现需求、把握介入时机、跨角色路由和生成 grounded 回复统一到单一端到端策略与评测基准中。
- **vs 多方对话与混合主动交互（Addressee Recognition / Proactive Dialogue）**：传统多方对话多在纯文本或会议语音中研究话轮转换与受话人识别，LiveAssistant 把这一决策词表落地到了高并发、异步涌入的原生音视频+社交平台流中，展示出多模态大模型统一承载感知与社交决策的潜力。

## 评分
- 新颖性: ⭐⭐⭐⭐☆ 首次将真实直播辅助系统化建模为融合原生音视频与社交信号的混合主动多方决策，MA-MSFT 与 SM-GSPO 的问题定义和解法都很贴合流式长程痛点。
- 实验充分度: ⭐⭐⭐⭐☆ 真实多语种直播基准规模扎实，主实验与训练阶段消融结论清晰，但缺少模态消融、基线语义分对比及真实人工盲评。
- 写作质量: ⭐⭐⭐⭐☆ 问题形式化清晰，公式与训练流程交代干净利落，结构紧凑易读。
- 价值: ⭐⭐⭐⭐⭐ 对流式多模态 Agent、主动交互助手及带隐式记忆的多轮强化学习具有很强的工程落地与方法借鉴价值。

<!-- RELATED:START -->

<div class="related-papers" markdown="1">

## 相关论文

- [\[NeurIPS 2025\] LiveStar: Live Streaming Assistant for Real-World Online Video Understanding](../../NeurIPS2025/video_understanding/livestar_live_streaming_assistant_for_real-world_online_video_understanding.md)
- [\[ICLR 2027\] CogniRoute: Learning to Route Social Evidence in Omni-Modal Models](cogniroute_learning_to_route_social_evidence_in_omni-modal_models.md)
- [\[ICLR 2027\] When Left Is Right? Camera-Motion Understanding beyond Screen](when_left_is_right_camera-motion_understanding_beyond_screen.md)
- [\[ICLR 2027\] SAM3RL: Memory Control via Reinforcement Learning for Visual Object Tracking](sam3rl_memory_control_via_reinforcement_learning_for_visual_object_tracking.md)
- [\[CVPR 2026\] StreamReady: Learning What to Answer and When in Long Streaming Videos](../../CVPR2026/video_understanding/streamready_learning_what_to_answer_and_when_in_long_streaming_videos.md)

</div>

<!-- RELATED:END -->
