---
title: >-
  [论文解读] VideoAgent: All-in-One Framework for Video Understanding and Editing
description: >-
  [EMNLP 2026][视频理解][视频编辑] VideoAgent 提出了一体化视频理解与编辑智能体框架，通过具备全局感知的镜头规划与多模态检索实现长视频叙事连贯性，并利用基于文本梯度的图拓扑优化动态编排 30 余个专用工具智能体，在显著降本的同时达成接近人类专业水准的自动化视频创作。 随着短视频平台与数字媒体创作的爆炸…
tags:
  - "EMNLP 2026"
  - "视频理解"
  - "视频编辑"
  - "智能体编排"
  - "文本梯度图优化"
  - "跨模态检索"
---

[![在线阅读](https://img.shields.io/badge/%E5%9C%A8%E7%BA%BF%E9%98%85%E8%AF%BB-papernotes.org-1f6feb?style=flat-square&logo=readthedocs&logoColor=white)](https://papernotes.org/EMNLP2026/video_understanding/videoagent_all_in_one_framework_for_video_understanding_and_editing/)  
📖 在 [papernotes.org](https://papernotes.org/EMNLP2026/video_understanding/videoagent_all_in_one_framework_for_video_understanding_and_editing/) 阅读本文：支持目录导航、公式/图表渲染与全站搜索。

# VideoAgent: All-in-One Framework for Video Understanding and Editing

**会议**: EMNLP 2026  
**论文**: [ACL Anthology](https://aclanthology.org/2026.emnlp-main.949/)  
**代码**: [https://github.com/HKUDS/VideoAgent](https://github.com/HKUDS/VideoAgent)  
**领域**: 视频理解  
**关键词**: 视频理解, 视频编辑, 智能体编排, 文本梯度图优化, 跨模态检索  
**网页版**: [https://papernotes.org/EMNLP2026/video_understanding/videoagent_all_in_one_framework_for_video_understanding_and_editing/](https://papernotes.org/EMNLP2026/video_understanding/videoagent_all_in_one_framework_for_video_understanding_and_editing/)  

## 一句话总结
VideoAgent 提出了一体化视频理解与编辑智能体框架，通过具备全局感知的镜头规划与多模态检索实现长视频叙事连贯性，并利用基于文本梯度的图拓扑优化动态编排 30 余个专用工具智能体，在显著降本的同时达成接近人类专业水准的自动化视频创作。

## 研究背景与动机
随着短视频平台与数字媒体创作的爆炸式增长，视频剪辑与再创作已成为现代内容生态的核心需求。然而，专业的视频制作涉及素材理解、脚本构思、音频分离、节拍对齐、画面剪裁与口型同步等多工序复杂链条，极高的技术与专业门槛限制了普通创作者的生产力。近来以大语言模型（LLM）和视觉语言模型（VLM）为核心的智能体方案逐步展现出多模态推理能力，但现存系统多停留在短片段处理或单一领域任务上，无法支撑端到端的真实创作需求。

将智能体引入自动化视频编辑面临两大核心挑战。第一是长视频叙事结构规划与全局连贯性缺失：长视频创作不是简单拼接，而是自顶向下的分镜头逻辑构建（如电影预告片、精彩集锦或剧情解说），模型必须在浩繁的素材库中纵览全局、精准检索契合剧情节点的高光片段，并与音乐节奏或配音时长实现秒级对齐。第二是复杂异构多智能体工作流的动态编排难题：专业视频制作涵盖从底层信号工具（音频提取、响度归一化、人声分离、BGM 混音）到高阶生成工具（段子改写、相声转换、歌词重写、语音克隆、换脸、口型同步）等几十种工具，不同工序间存在严苛的输入输出格式约束与拓扑依赖，现有多智能体单次（single-pass）直接生成 DAG 极易发生死锁环路、悬挂分支或参数不匹配。

为了打破上述瓶颈，本文的核心 idea 是**将端到端视频创作统一为“全局感知镜头规划+跨模态高光检索”与“面向图拓扑空间的文本梯度下降优化”两大核心引擎，构建覆盖超 30 个专用工具的一体化智能体框架 VideoAgent**。系统既能在全局素材理解下自顶向下规划分镜、精准检索并自适应微调时长，又能在迭代优化中借助自然语言反馈梯度动态重构工作流图，实现鲁棒可靠的产品级视频创作。

## 方法详解

### 整体框架
VideoAgent 将视频创作与编辑任务形式化为映射函数 $f: (I, \mathcal{M}) \to \mathcal{V} = (v_1, v_2, \dots, v_{|\mathcal{V}|})$，其中 $I$ 为自然语言创作指令，$\mathcal{M} = \{m_1, \dots, m_{|\mathcal{M}|}\}$ 为包含原始视频、音轨与文案的多模态素材库，$\mathcal{V}$ 为时序对齐的镜头序列。系统的整体执行流程分为两个协同维度：首先是针对复杂指令的**意图解析与多智能体工作流编排**，通过评估当前图的结构有效性与语义对齐度，利用文本梯度引导 LLM 迭代修改图拓扑结构；其次是**自动化镜头生成与检索**，借助镜头规划智能体自顶向下生成全局分镜脚本，并在跨模态检索与 VLM 细粒度时序剪裁下完成声画节奏严密贴合的最终装配。

```mermaid
%%{init: {'flowchart': {'rankSpacing': 24, 'nodeSpacing': 28, 'padding': 6, 'wrappingWidth': 400}}}%%
flowchart TD
    UserReq["用户创作指令 I + 原始多模态素材库 M"] --> IntentNode["意图解析与工具过滤<br/>提取核心意图集合 T 并筛选候选智能体"]
    IntentNode --> GraphInit["构建初始智能体工作流候选图 G"]
    
    subgraph OptimizationLoop ["文本梯度图拓扑优化"]
        direction TB
        GraphEval["多维度图质量评估 Q<br/>计算结构损失 L_struct 与对齐损失 L_align"] --> GradSynth["自然语言拓扑梯度合成<br/>LLM 诊断循环/孤岛/参数错配并生成修改指令"]
        GradSynth --> GraphUpdate["图拓扑结构更新与重构<br/>增删节点/修剪依赖边/重排时序"]
        GraphUpdate --> ConditionCheck{"是否满足终止条件?<br/>损失清零 或 达到最大迭代"}
        ConditionCheck -- 未收敛 --> GraphEval
    end
    
    GraphInit --> GraphEval
    ConditionCheck -- 收敛输出最优图 G* --> WorkflowExec["最优工作流执行引擎<br/>调度 30+ 专用视觉/音频/创作智能体"]
    
    subgraph ShotCreation ["全局感知分镜生成与剪裁"]
        direction TB
        ShotPlanning["全局感知镜头规划<br/>提取关键帧生成全局摘要并输出分镜脚本"] --> CrossModalRetrieval["跨模态内容检索<br/>ImageBind/CLIP 嵌入匹配最佳素材片段"]
        CrossModalRetrieval --> AdaptiveTrimming["细粒度 VLM 视频时序剪裁<br/>根据分镜描述与节拍时长自适应截取"]
    end
    
    WorkflowExec --> ShotPlanning
    AdaptiveTrimming --> FinalVideo["最终成片输出 V<br/>声画同步、节奏对齐与多模态特效合成"]
```

### 关键设计

**1. 全局感知的自顶向下镜头规划与细粒度剪裁：解决长视频叙事断裂与声画节奏脱节**
针对长视频素材繁杂、直接检索易破坏情节脉络的问题，系统建立了两阶段镜头规划机制。第一阶段，对素材库中每个片段提取关键帧 $K(m_i)$ 并由 VLM 生成描述 $c_i = \mathcal{C}(K(m_i))$，接着由 LLM 压缩提炼出全局视觉摘要上下文 $C = \text{LLM}(\{c_i\})$；第二阶段，规划智能体结合用户指令 $I$ 与摘要 $C$，统揽全局生成由结构化分镜脚本构成的序列 $\mathcal{S} = (s_1, \dots, s_{|\mathcal{V}|}) = \text{SP}(I, C, |\mathcal{V}|)$。在检索阶段，系统利用 ImageBind 或 CLIP 将分镜文本 $s_i$ 与素材关键帧映射到统一特征空间，通过余弦相似度最大化匹配最优素材索引 $r_i = \arg\max_j \cos(e_j, E(s_i))$。为解决以往固定时长切片无法匹配配乐节拍或台词气口的问题，细粒度剪裁智能体调用 VLM 结合目标时长 $t_{i+1}-t_i$ 动态确定精准起止时间戳 $[t_{\text{start}}^i, t_{\text{end}}^i] = \text{VLM}(m_{r_i}, s_i, t_{i+1}-t_i)$，实现了秒级精准的声画对齐。

**2. 文本梯度驱动的智能体图拓扑迭代优化：突破单次生成导致的工作流死锁与失效**
传统多智能体系统依赖 LLM 单次生成 DAG 工作流，面对 30 多个工具的复杂参数接口极易出现循环依赖或孤立节点。VideoAgent 将智能体编排形式化为离散图拓扑空间上的连续化文本梯度优化问题。定义图优化目标为最小化结构损失与语义对齐损失：
$$G^* = \arg\min_{G \in \mathcal{G}} \left[ \mathcal{L}_{\text{struct}}(G) + \lambda \mathcal{L}_{\text{align}}(G, I) \right]$$
其中结构损失明确惩罚环路存在与图连通分量碎片化：
$$\mathcal{L}_{\text{struct}}(G) = \alpha (1 - \tau(G)) + \beta \frac{|\Gamma(G)| - 1}{|A|}$$
这里 $\tau(G)$ 为无环性指示函数（若存在有效拓扑排序则为 1，否则为 0），$\Gamma(G)$ 表示连通分量集合。在每次迭代中，质量评估模块输出由无环性 $\tau$、意图覆盖率 $\kappa(T)$ 及相连节点边兼容率 $\chi$ 构成的评估信号 $Q^{(t)}$。随后，LLM 充当“文本梯度合成器”，结合当前拓扑 $G^{(t)}$、指令 $I$、意图集合 $T$ 与工具参数契约，生成自然语言形式的拓扑梯度 $\nabla_{\text{text}}^G \mathcal{L}$，显式指导图的修剪、增补与参数连线重排，直到两项损失归零或达到最大迭代步数。

**3. 解耦的意图解析与模块化异构工具库：兼顾生产力扩展与推理成本节约**
专业视频制作跨越多种风格流派，如果直接将全量 30+ 工具及复杂文档注入 LLM 上下文，会导致严重的注意力分散与昂贵的 API 消耗。VideoAgent 在编排前引入轻量化意图解析机制，将自由文本指令映射到标准化原子意图集合 $T$，进而从工具池中精准过滤出相关子集。整个框架涵盖四大类工具：
- **基础音视频预处理与分析**：包括基于 FFmpeg 的 `AudioExtractor`、`Merge`，基于 librosa/scipy RMS 能量峰值检测的 `RhythmDetector`（精准检测重拍并在波形图上生成毫秒级切片标记），以及基于 FAP 框架的 `LoudnessNormalizer`、`Resampler`、`Separator`（人声与伴奏分离）；
- **高阶跨模态合成与替换**：基于 CosyVoice2 的零样本语音克隆 `VoiceGenerator`、基于 Fish-Speech 三阶段管线的鬼畜/改写台词合成 `TTSInfer`、结合原画面的分段音画重组 `TTSReplace`、基于 Viggle AI 的 `FaceSwapping` 与 Kling AI 的 `LipSynchronization`；
- **创意脚本与文化风格适配**：支持针对特定文化形式进行剧本重构的 `CrossTalkAdapter`（传统相声双人对话及捧逗角色适配）、`StandUpAdapter`（脱口秀风格化改写）及基于 MIDI 与 DiffSinger/Seed-VC 的歌词旋律对齐工具 `SVCAdapter`；
- **全流程装配与交互**：负责环境预处理的 `VideoPreloader`（集成 VideoRAG 向量索引）、分镜片段检索器 `VideoSearcher` 以及基于 MiniCPM-V 的最终画面装配引擎 `VideoEditor`。

### 一个完整示例
以制作一段“跟随配乐《Last Day》重拍节拍混剪的《蜘蛛侠：平行宇宙》高燃战斗短片”为例：
1. **意图解析与工具筛选**：系统分析用户指令与输入素材（电影长视频 + BGM 音频），提取核心意图集合 $T=\{\text{音频提取, 节拍检测, 全局分镜规划, 画面检索, 节拍剪辑}\}$，从 30 多个工具中筛选出 `AudioExtractor`、`RhythmDetector`、`RhythmContentGenerator`、`VideoEditor` 等候选智能体，过滤掉无关的相声、歌声合成等工具；
2. **初始图评估与文本梯度修正**：初版工作流生成中，LLM 将原始音频错误地仅路由给 `RhythmDetector`，导致下游 `VideoEditor` 缺失音轨输入。评估模块检测到输入端口悬挂与数据流不一致，合成文本梯度：“*VideoEditor 需要 audio_path 参数以混合最终音轨，但当前无入边；请将 user_audio_path 同时分发至 RhythmDetector 与 VideoEditor*”。优化器据此修正图连线，消除数据流断点；
3. **全局分镜与精准裁切**：`RhythmDetector` 分析 BGM 的 RMS 能量峰值输出节拍切点列表；`RhythmContentGenerator` 结合关键帧摘要构建出包含格温白粉战衣特写、空中摆荡、列车追逐等 10 个高燃分镜；
4. **VLM 精准起止帧定位**：`VideoEditor` 基于分镜描述在候选素材中检索关键片段，并通过 MiniCPM-V 在对应片段内以 1fps 截屏序列中滑动定位动作高潮起点，自适应截取契合相邻两个重拍间隔（如 2.3 秒）的动作镜头，最终导出音画节奏高度契合的 48 秒成片。

## 实验关键数据

### 主实验
论文基于 Bilibili 热门榜单真实创作者需求构建了包含 2,000 个测试样本的 **VideoEdit 基准**（音/视频任务各 1,000 例，涵盖 31 个智能体与 187 种工作流模板），并在包含 599 个独立查询的 **Shot2Story** 数据集上评估视频检索与理解能力。

在 VideoEdit 工作流编排成功率（Success Rate）测试中，VideoAgent 显著超越各类对比基准（表 1）：

| 主干模型 (Backbone) | 编排方法 (Method) | 音频任务成功率 (Audio SR) | 视频任务成功率 (Video SR) |
| :--- | :--- | :---: | :---: |
| **Claude-Sonnet-3.7** | CoT | 0.80 | 0.72 |
| | LLM Debate | 0.67 | 0.66 |
| | Step Back | 0.68 | 0.77 |
| | GPTSwarm | 0.68 | 0.86 |
| | GraphCounselor | 0.85 | 0.81 |
| | **VideoAgent (Ours)** | **0.95 ± 0.03** | **0.93 ± 0.02** |
| **Claude-Sonnet-4** | CoT | 0.78 | 0.77 |
| | GraphCounselor | 0.83 | 0.82 |
| | **VideoAgent (Ours)** | **0.93 ± 0.02** | **0.87 ± 0.01** |
| **GPT-4o** | CoT | 0.68 | 0.65 |
| | Intelligent Go-Explore | 0.88 | 0.86 |
| | GraphCounselor | 0.86 | 0.84 |
| | **VideoAgent (Ours)** | **0.90 ± 0.02** | **0.88 ± 0.01** |
| **DeepSeek-v3** | CoT | 0.69 | 0.65 |
| | GraphCounselor | 0.82 | 0.84 |
| | **VideoAgent (Ours)** | **0.92 ± 0.02** | **0.89 ± 0.02** |

在 Shot2Story 检索与理解基准上，VideoAgent 结合镜头规划机制显著提升了基模型表现，同时降低了 API 调用开销（表 2）：

| 方法 (Method) | Recall@1 (%) | 嵌入匹配度 EM (%) | 时序重叠 IoU (%) | API 成本 Cost ($) | 耗时 Time (s) |
| :--- | :---: | :---: | :---: | :---: | :---: |
| GPT-4o 基线 | 31.22 | 27.64 | 18.53 | 0.253 | 43 |
| **Ours-GPT-4o** | **48.85** | **28.26** | **26.99** | **0.099** | **36** |
| Claude-Sonnet-3.7 基线 | 46.03 | 27.95 | 23.91 | 0.374 | 43 |
| **Ours-Claude-Sonnet-3.7** | **44.27** | **28.18** | **24.81** | **0.147** | **37** |
| Gemini-2.5-flash 基线 | 30.04 | 28.04 | 16.69 | 0.070 | 39 |
| **Ours-Gemini-2.5-flash** | **44.93** | **28.25** | **25.07** | **0.028** | **36** |
| VideoRAG | 31.03 | 15.84 | 14.35 | 0.100 | 67 |
| TeaserGen | 41.88 | 27.62 | 20.91 | 0.079 | 25 |
| VideoMind-7B | 38.26 | 27.75 | 19.67 | - | 21 |
| Qwen-2.5-VL-72B-Instruct | 18.89 | 27.99 | 10.51 | - | 35 |

### 消融实验 / 深入分析
论文针对核心系统组件进行了系统的消融实验，分别评估去除意图解析（-I）、去除基于文本梯度的图优化（-G）、同时去除两者（-IG），以及关键工具依赖（如去掉响度归一化 -LN、音频提取 -AE、脱口秀合成 -SS）对编排成功率与成本的影响（表 3）：

| 模型配置 (Configuration) | Claude-3.7 音频 SR / Cost($) | Claude-3.7 视频 SR / Cost($) | GPT-4o 音频 SR / Cost($) | GPT-4o 视频 SR / Cost($) |
| :--- | :---: | :---: | :---: | :---: |
| **完整 VideoAgent (Origin)** | **0.95 / 0.09** | **0.93 / 0.05** | **0.90 / 0.11** | **0.88 / 0.10** |
| 去除意图解析 (-I) | 0.96 / 0.15 | 0.95 / 0.19 | 0.91 / 0.15 | 0.85 / 0.17 |
| 去除图拓扑优化 (-G) | 0.70 / 0.08 | 0.69 / 0.12 | 0.50 / 0.11 | 0.68 / 0.09 |
| 同时去除解析与优化 (-IG) | 0.58 / 0.22 | 0.66 / 0.11 | 0.46 / 0.21 | 0.66 / 0.13 |
| 去除关键节点 LN (-LN) | 0.84 / 0.10 | 0.82 / 0.03 | 0.79 / 0.08 | 0.77 / 0.12 |
| 去除关键节点 AE (-AE) | 0.65 / 0.08 | 0.80 / 0.07 | 0.72 / 0.06 | 0.83 / 0.09 |
| 去除关键节点 SS (-SS) | 0.04 / 0.11 | 0.05 / 0.03 | 0.05 / 0.08 | 0.04 / 0.11 |

此外，在人类主观评测（54 位独立评审员对 6 类视频在画面连贯性、场景多样性、音频质量三大维度的评分，满分 5 分）中，VideoAgent 获得 3.6 分的总分（95% CI [3.56, 3.73]），全面压倒 FunClip (1.6)、Director (1.7)、NarratoAI (1.7) 和 NotebookLM (2.1) 等现有系统，且非常接近专业人类剪辑成片（Handiwork 4.0 分），在音频质量指标上甚至以 4.1 分微超人类剪辑的 4.0 分。

### 关键发现
1. **图优化机制是工作流执行鲁棒性的生命线**：移除文本梯度图优化（-G）会导致编排成功率从 90% 以上雪崩至 50%~70%，证明对于超过 30 个复杂工具的异构图，LLM 单次生成的拓扑结构与数据流路由存在大量隐性缺陷，迭代自适应修剪是通往产品级可用的必经之路；
2. **意图解析是性价比控制的关键门禁**：去除意图解析（-I）虽然在成功率上变化较小，但平均单次调用的 Token 开销暴涨 60%~100%（例如 Claude-3.7 视频任务成本从 $0.05 升至 $0.19），验证了前置意图过滤在收敛工具搜索空间方面的显著经济价值；
3. **全局分镜规划极大降低了视觉理解的检索负载**：通过由粗到细的文本分镜生成，VideoAgent 将庞大的素材匹配转化为两阶段高维嵌入匹配与轻量级 VLM 局部帧剪裁，避免将冗长候选直接填喂给上下文，使 GPT-4o 的检索召回率从 31.22% 大幅提高至 48.85%，同时 API 费用压降超 60%。

## 亮点与洞察
- **离散图搜索的自然语言梯度化**：将传统离散组合优化问题转化为 LLM 理解的“结构指标反馈-文本梯度合成-图变换操作”闭环，无需复杂的强化学习超网络（如 GPTSwarm）即可实现高鲁棒性的复杂 DAG 图收敛。
- **全局叙事与微观节拍解耦**：将影视剪辑中极其主观、复杂的“卡点”与“剧情”分解为高层分镜生成（语义层）与基于音频能量峰值的局部时序截取（信号层），使得通用大模型能够直接指导毫秒级音画同步。
- **全栈专业级异构工具集成**：打通了从传统数字信号处理（librosa、scipy、FFmpeg）、深度学习专用模型（CosyVoice2、Fish-Speech、DiffSinger、Seed-VC）到商业生视频/图像 API（Viggle、Kling）的技术孤岛，是目前学术界开源的最具实用价值的多模态编辑智能体系统之一。

## 局限与展望
- **素材质量与生成能力的依赖边界**：当前框架本质仍基于“素材库检索与剪切组合”，当原素材缺乏对应角度或动作时无法凭空生成画面，未来需要融合可控文本到视频（T2V）生成扩散模型以实现缺帧自动生成补齐。
- **长篇复杂幽默与情绪韵律的高层理解限制**：在鬼畜梗图制作和相声脱口秀改编中，智能体虽然能保证音画对齐与文本转换，但在段子包袱的节奏停顿、幽默笑点的微观把控上与顶级人类创作者仍有 4%~15% 的质感差距。
- **音视频理解阶段的端到端耗时瓶颈**：实验显示，对于长源视频任务（如电影原片剪辑），视频理解与特征索引检索占据了全流程超 90% 的物理运行耗时（如 110 分钟原片需耗费约 127 分钟进行检索匹配），有待轻量化快筛与分级索引机制进一步加速。

## 相关工作与启发
- **vs VideoRAG / Deep Video Discovery**: VideoRAG 与 DVD 侧重于针对长视频提供问答与事实检索能力，缺乏针对下游复杂内容再创作和多轨编辑的执行能力；VideoAgent 汲取了检索增强的思路，将其与影视分镜逻辑融合，实现了从单纯“视频理解”到“端到端产出成片”的跨越。
- **vs GPTSwarm / GraphCounselor**: 现有图结构智能体系统主要针对数学推理、符号逻辑或纯文本任务优化，难以处理带媒体流管道（文件路径、多音轨混合、采样率对齐）的物理约束；VideoAgent 设计了契合多媒体制作领域的数据流校验与拓扑损失函数，成功拓展了智能体编排的技术边界。

## 评分
- 新颖性: ⭐⭐⭐⭐☆ (巧妙将文本梯度优化与影视分镜叙事结合，打通了视频理解到端到端创作的全流程)
- 实验充分度: ⭐⭐⭐⭐⭐ (自建 2000 例真实创作者基准 VideoEdit，多主干模型评测、详细消融、开销与延迟分析兼备，辅以 54 人大规模主观评测)
- 写作质量: ⭐⭐⭐⭐⭐ (体系结构清晰，公式与算法伪代码完备，案例生动且具有极高的工程落地参考价值)
- 价值: ⭐⭐⭐⭐⭐ (开源了覆盖 30+ 工具的高质量多模态视频创作框架，极大降低了普通用户使用 AI 进行专业级视频制作的技术门槛)

<!-- RELATED:START -->

<div class="related-papers" markdown="1">

## 相关论文

- [\[CVPR 2026\] One-Shot Flow, Any-Time Frame: A Bidirectional Warping Framework for Event-Based Video Frame Interpolation](../../CVPR2026/video_understanding/one-shot_flow_any-time_frame_a_bidirectional_warping_framework_for_event-based_v.md)
- [\[ICML 2026\] SkelHCC: A Hyperbolic CLIP-Driven Cache Adaptation Framework for Skeleton-based One-Shot Action Recognition](../../ICML2026/video_understanding/skelhcc_a_hyperbolic_clip-driven_cache_adaptation_framework_for_skeleton-based_o.md)
- [\[CVPR 2026\] AutoCut: End-to-end Advertisement Video Editing Based on Multimodal Discretization and Controllable Generation](../../CVPR2026/video_understanding/autocut_end-to-end_advertisement_video_editing_based_on_multimodal_discretizatio.md)

</div>

<!-- RELATED:END -->
