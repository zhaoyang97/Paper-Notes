---
title: >-
  Towards Real-world Human Behavior Simulation: Benchmarking Large Language Models on Long-horizon, Cross-scenario, Heterogeneous Behavior Traces
description: >-
  [NeurIPS 2026][LLM 评测][用户行为模拟] 基于快手212万条真实工业交互日志构建首个长序列跨场景异构用户行为评测基准OmniBehavior，揭示大模型在人类行为模拟中普遍存在的积极平均人结构性偏置。
tags:
  - NeurIPS 2026
  - LLM 评测
  - 用户行为模拟
  - 大语言模型
  - 评测基准
date: 2026-10-30
---

[![在线阅读](https://img.shields.io/badge/%E5%9C%A8%E7%BA%BF%E9%98%85%E8%AF%BB-papernotes.org-1f6feb?style=flat-square&logo=readthedocs&logoColor=white)](https://papernotes.org/NeurIPS2026/llm_evaluation/towards_real-world_human_behavior_simulation_benchmarking_large_language_models_/)  
📖 在 [papernotes.org](https://papernotes.org/NeurIPS2026/llm_evaluation/towards_real-world_human_behavior_simulation_benchmarking_large_language_models_/) 阅读本文：支持目录导航、公式/图表渲染与全站搜索。

# Towards Real-world Human Behavior Simulation: Benchmarking Large Language Models on Long-horizon, Cross-scenario, Heterogeneous Behavior Traces

**会议**: NeurIPS 2026  
**arXiv**: [2604.08362](https://arxiv.org/abs/2604.08362)  
**论文**: [https://arxiv.org/abs/2604.08362](https://arxiv.org/abs/2604.08362) [https://openreview.net/forum?id=vRhFNoAPNv](https://openreview.net/forum?id=vRhFNoAPNv)  
**代码**: [https://OmniBehavior.github.io](https://OmniBehavior.github.io)  
**领域**: LLM 评测  
**关键词**: 用户行为模拟, 大语言模型评测, 跨场景因果链, 偏置分析, 真实交互轨迹  
**网页版**: [https://papernotes.org/NeurIPS2026/llm_evaluation/towards_real-world_human_behavior_simulation_benchmarking_large_language_models_/](https://papernotes.org/NeurIPS2026/llm_evaluation/towards_real-world_human_behavior_simulation_benchmarking_large_language_models_/)  

## 一句话总结
基于快手平台 3 个月内 200 名代表性用户的 212 万条真实交互日志，构建了首个涵盖长时序、跨场景与异构动作的用户模拟评测基准 OmniBehavior，系统评估了 11 款主流大语言模型并揭示了其普遍存在的“过度活跃、人设同质化、乌托邦倾向”三大结构性偏置。

## 研究背景与动机
构建通用用户模拟器（General-Purpose User Simulator）是人机交互、行为经济学、认知科学与推荐系统领域的长期愿景。随着大语言模型（LLM）在角色扮演与复杂推理任务中展现出强大潜力，学术界与工业界日益期待直接利用 LLM 作为真实用户的数字孪生（Digital Twin），以代替真实人类进行交互策略探索、推荐系统离线评估与沙盒产品测试。然而，现有的用户模拟基准大多建立在单一孤立场景（如仅限短视频浏览、直播互动或电商问答）或基于规则与 LLM 生成的合成轨迹之上，动作空间往往局限于点赞、点击等单一粗粒度反馈，与真实数字生态严重脱节。

真实的人类数字足迹绝非相互孤立的离散原子，而是一条贯穿长周期、多业务场景且交织着多模态信号的因果连续体。以短视频平台生态为例，用户在信息流中浏览技术科普视频所激发的潜在兴趣，可能会在数天后的主动搜索中进一步延展，继而转化为电商直播间内的商品下单决策，并在随后的多轮客服售后沟通中释放真实情绪。现有研究因局限于片断式短会话（Short Sessions），普遍承受着严重的“因果截肢”（Causal Amputation）与“管中窥豹”效应；而在缺乏大规模真实工业轨迹基准的情况下，学术界甚至无法准确评估当前 LLM 模拟真实人类行为的真实能力边界与系统性失真。

为了填补这一关键空白，本文深入快手工业级真实环境，采集了完整的长程跨场景交互日志，旨在探明大模型能否在超长上下文与异构动作空间下精准拟合真实人类决策。**核心 idea：基于快手平台构建首个完全基于真实长序列工业日志的用户行为模拟基准 OmniBehavior，涵盖 5 大场景与 22 类异构动作，不仅揭示了跨场景与长程因果链对真实人类建模的不可替代性，更系统诊断出当前大模型模拟器深层的“积极平均人”（Positivity-and-Average）结构性偏置。**

## 方法详解

### 整体框架
OmniBehavior 构建了一套从工业真实原始日志抽取、多层次数据治理与代表性用户采样，到用户条件化异构行为预测及深层偏置诊断的完整闭环评测体系。整个评测流程以时间跨度长达 3 个月（2025 年 9 月 1 日至 11 月 30 日）的连续行为轨迹为基础，覆盖短视频浏览、直播互动、商业广告、电商交易（含多轮售后客服对话）以及主动搜索 5 大典型场景。基准将输入定义为用户画像、历史交互序列和当前目标场景的多模态上下文，要求待测 LLM 联合输出用户在目标场景下的二元离散动作（如点赞、收藏、加购、关注）、连续消费时长（播放秒数）以及文本对话回复。

```mermaid
%%{init: {'flowchart': {'rankSpacing': 24, 'nodeSpacing': 28, 'padding': 6, 'wrappingWidth': 400}}}%%
flowchart TD
    A["快手多业务真实交互日志<br/>视频/直播/广告/电商/搜索"] --> B["多源跨场景行为聚合与时间序列对齐<br/>毫秒级时序交织 + 多模态元数据融合"]
    B --> C["双层噪声过滤与多维K-Means代表性用户采样<br/>时长截断/LLM文本提纯 + 4维聚类选出200用户"]
    C --> D["用户条件化异构行为模拟评测任务构建<br/>历史序列条件输入 → 二元/连续/文本多模态预测"]
    D --> E["大语言模型模拟基准评测<br/>11款主流闭源与开源模型 32k-128k 上下文评测"]
    E --> F["模拟器积极平均人三维结构性偏置诊断协议<br/>过度活跃 + 人设同质化 + 乌托邦倾向诊断"]
    F --> G["高保真真实人类行为模拟指导与基线"]
```

### 关键设计

**1. 多源跨场景行为聚合与时间序列对齐：打破孤立场景的管中窥豹局限**

单一场景数据往往存在显著的“隧道视野”（Tunnel Vision），无法捕捉用户立体的偏好全貌。为此，OmniBehavior 从快手底层日志系统中跨越短视频、直播、广告、电商以及搜索五大独立业务线抽取原始事件，严格依赖精确毫秒级时间戳将原本离散的异构日志重构为统一的、按时序交织的用户数字轨迹。针对每一项交互内容，系统整合了丰富的多模态元数据，包括视频标题、商品详细图文参数、OCR 识别文字、ASR 语音转写文本，以及作品时长和全局曝光/播放/购买等宏观统计量。实证分析表明，随着跨业务场景的逐步引入，用户兴趣类别与关键词覆盖度平均呈 20%–30% 的阶梯式单调递增，证明跨场景聚合是消除画像碎片化与偏置的必要物理前提。

**2. 双层噪声过滤与多维K-Means代表性用户采样：高保真长轨迹与评测效率的严密平衡**

工业级日志天然夹杂大量偶然误触、挂机休眠和非规范文本噪声，直接输入模型会严重干扰因果建模。为此，论文设计了双层级清洗机制：在行为层面，统计全量用户的停留时长分布，基于 99.9% 分位数设定极端值截断阈值（短视频 879 秒，直播间 9,601 秒），剔除挂机等异常离群记录（每位用户中位数剔除 91 条无意义噪声）；在文本层面，针对 OCR/ASR 的错别字、口吃与格式乱码，采用正则过滤级联 Qwen2.5-72B-Instruct 进行结构提纯与语义校错，分别实现 OCR 85.9% 与 ASR 5.2% 的文本压缩率，大幅提升长上下文的语义信息密度。在采样阶段，为确保评测兼顾人群异质性与可执行性，构建了覆盖人口统计学（年龄、性别）、活跃度（总动作数、活跃天数）、兴趣分布（游戏、剧情、资讯等创作者偏好）及场景偏向（5 大场景频次）的特征向量，经归一化后执行 K-Means 聚类，筛选距离各簇质心最近的 200 位代表性用户（序列长度从 50 到 10 万+，均值达 8,143 步），并经本地部署的 Qwen3-235B 脱敏模型替换所有个人敏感实体（PII），确保隐私合规。

**3. 用户条件化异构行为模拟评测任务构建：统一表征多粒度决策信号**

针对人类行为的异构复杂性，论文将模拟任务形式化为条件概率建模：给定目标用户基本画像 $p_u$、按时间先后排序的历史行为序列 $\mathcal{H}_u = \{(c_1, a_1), \dots, (c_{t-1}, a_{t-1})\}$，以及当前候选场景的完整多模态上下文 $c_t$，要求模拟器 $f_\theta$ 预测该用户在该上下文下的真实行为 $y_t$：
$$\hat{y}_t = f_\theta(\mathcal{H}_u, c_t, p_u)$$
根据行为的数学与感知形态，将其严谨拆解为三大评估轨道：
- **二元离散行为**（如点击、点赞、收藏、关注、购买）：采用分类任务建模，以 $F_1$ 分数作为兼顾类别不平衡的核心评估指标；
- **连续消费行为**（如短视频播放时长）：鉴于绝对误差会天然偏向长视频导致统计失真，设计了归一化平均绝对误差（Normalized Mean Absolute Error, NMAE），使用视频总时长 $D_i$ 对播放误差进行尺度归一化：
$$\text{NMAE} = \frac{1}{N}\sum_{i=1}^{N} \frac{|y_i - \hat{y}_i|}{D_i}$$
- **文本交互行为**（如电商售后维权对话）：针对开放域客服交互，借助 Claude-Sonnet-4.5 担任裁判模型，围绕意图忠实度（Intent Fidelity）、人设模仿度（Persona Mimicry）、知识边界遵循（Knowledge Boundary）和语义对齐（Semantic Alignment）四大维度进行综合质检打分。

**4. 模拟器“积极平均人”三维结构性偏置诊断协议：揭示模拟深层失真机理**

除了常规的精度对比，论文率先提出了用于诊断 LLM 用户模拟器内在病理特性的三维评估协议：
- **过度活跃偏置（Hyper-activity Bias）**：比较真实环境与生成环境中各类正向动作发生率的绝对比例，量化模型是否虚假放大了用户的交互欲望；
- **人设同质化（Personality Homogenization）**：基于用户在 19 类细粒度行为上的发生概率构建行为向量，计算同一用户在不同时段的“用户内距离”（Intra-user Distance）与不同用户之间的“用户间距离”（Inter-user Distance）。真实群体呈现强烈的个性分化（Inter $\gg$ Intra，比值约为 0.29），而若模型的比值趋近甚至接近 1.0，则证实其陷入了无差别的“平均人”泥潭；
- **乌托邦倾向（Utopian Tendency）**：在情感维度上标注 $[-1, 0, 1]$ 极性，并基于计算礼貌学将语言风格解构为礼貌标记（Politeness Markers）、对冲表达（Hedging）、推卸免责（Blame Avoidance）、情绪控制（Emotional Control）与留面子策略（Face-saving Strategies）五维特征，诊断模型是否在安全对齐（Alignment）约束下过度美化交互、抹杀真实人类的冲突与负向抱怨。

### 损失函数 / 训练策略
本论文为纯评测基准构建与实证评估工作，不涉及新模型的梯度反向传播训练。在推理与基准评测配置方面：所有模型统一采用全局 32k 的上下文滑动窗口；为了控制解码随机性并确保评测结果具备严格的可复现性，API 推理温度（Temperature）固定设置为 0.1，各模型 Top-p 沿用官方默认设置。测试集包含严格按照时间平衡、场景平衡和动作分布采样选出的 6,000 个行为预测实例。本地开源模型（GLM-4.7 与 Qwen3-235B）基于 vLLM 框架部署于 NVIDIA A800-SXM4-80GB 集群运行；长记忆消融实验中，RAG 模块采用 bge-m3（1,024 维）模型检索 Top-100 相关历史片段，增量摘要模块则使用 Qwen3-32B（no-thinking）在 4K token 缓冲区触发压缩并生成不超过 1,000 token 的浓缩记忆。

## 实验关键数据

### 主实验
评测涵盖了业界顶尖的 11 款主流大语言模型，包括 7 款闭源模型（Claude-Opus-4.5、Claude-Sonnet-4.5、Claude-Haiku-4.5、Claude-Sonnet-4、Gemini-3-Flash、GPT-5.2、GPT-4o）与 4 款开源/权重公开模型（GLM-4.7、DeepSeek-V3、Kimi-K2-Instruct、Qwen3-235B）。

| 模型系列 / 模型名称 | 视频二元 (F1) | 视频连续 (NMAE%) | 直播二元 (F1) | 广告二元 (F1) | 电商二元 (F1) | 电商文本 (Score) | 综合总分 (Overall) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **闭源模型** | | | | | | | |
| Claude-Opus-4.5 | **33.05** | 64.19 | **31.70** | **51.16** | 29.98 | **57.21** | **44.55** |
| Claude-Sonnet-4.5 | 18.85 | **65.95** | 25.00 | 42.77 | **36.13** | 54.26 | 40.49 |
| Claude-Haiku-4.5 | 22.84 | 63.26 | 26.11 | 30.00 | 26.37 | 50.29 | 36.48 |
| Claude-Sonnet-4 | 25.29 | 64.62 | 28.86 | 36.81 | 16.50 | 49.13 | 36.87 |
| Gemini-3-Flash | 22.09 | 53.79 | 25.61 | 24.64 | 19.65 | 49.80 | 32.60 |
| GPT-5.2 | 31.54 | 65.01 | 28.63 | 33.60 | 29.32 | 46.29 | 39.07 |
| GPT-4o | 27.88 | 62.75 | 28.15 | 25.24 | 28.66 | 44.92 | 36.27 |
| **开源模型** | | | | | | | |
| GLM-4.7 | 26.86 | 64.43 | 28.97 | 40.34 | 32.90 | 55.25 | 41.46 |
| DeepSeek-V3 | 21.42 | 63.98 | 27.92 | 25.74 | 33.31 | 52.13 | 37.42 |
| Kimi-K2-Instruct | 23.30 | 64.80 | 28.60 | 31.19 | 29.94 | 47.83 | 37.61 |
| Qwen3-235B | 18.26 | 62.38 | 23.84 | 23.19 | 19.22 | 45.74 | 32.11 |

*注：主实验统一在 32k 上下文窗口下评测，综合得分为各项指标按场景均衡加权汇总得分。*

### 消融实验
基于本地部署的开源基座 Qwen3-235B，论文系统评估了三种主流长序列记忆管理机制在各业务场景二元动作模拟任务下的性能表现：
1. **Truncation**（直接截断）：仅保留固定窗口内最近的交互上下文；
2. **RAG**（检索增强）：基于 bge-m3 稠密向量检索得分最高的 Top-100 历史记录；
3. **Summary**（周期性增量摘要）：以 4K token 为步长触发 Qwen3-32B 压缩生成精简历史记忆。

| 记忆管理机制 | 视频二元 (F1) | 直播二元 (F1) | 广告二元 (F1) | 电商二元 (F1) | 平均得分 (Avg F1) | 相对截断基线变化 |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **Truncation**（基线截断） | 18.26 | 23.84 | 23.19 | 19.22 | 21.13 | - |
| **RAG**（Top-100 稠密检索） | 17.90 | 24.44 | 23.03 | 16.14 | 20.38 | -3.6% |
| **Summary**（4K 增量摘要） | **20.70** | **31.06** | **24.86** | **20.45** | **24.27** | **+14.9%** |

### 关键发现
- **真实模拟门槛极高，全线模型整体能力偏弱**：表现最佳的商业模型 Claude-Opus-4.5 综合得分仅有 44.55，绝大多数模型落在 32–41 分区间；在更贴近工业转化的点赞、收藏、分享等二元判别上，多数模型 $F_1$ 值未能突破 40%，证明仅靠通识指令微调难以捕捉人类复杂的随机性与长程偏好。
- **长上下文收益停滞（Context Window Plateau）**：在对轨迹长度超过 128k token 的 66 位深度用户进行扩展窗口测试时，将有效上下文从 16k 扩大至 32k、64k 乃至 128k 并未带来单调性能增益，大部分模型在 32k 之后即进入平台期甚至因“迷失在中间”（Lost in the Middle）产生性能退化。
- **语义 RAG 破坏时序因果链**：消融实验显示 RAG 策略相比简单截断反而下降了 3.6%（电商场景从 19.22 暴跌至 16.14）。原因在于纯语义相似度检索打乱了严格的时间先后顺序，割裂了行为背后的前后因果转移；而周期性摘要（Summary）由于较好保留了时序宏观骨架，取得了 14.9% 的平均提升（直播场景提升高达 30.3%）。
- **“积极平均人”偏置的普遍确证**：
    - **过度活跃**：真实用户正向行为发生率极低（普遍 $<10\%$），但模型预测的正向概率虚高了 40%–60%，完全无法敏锐建模“冷漠”与“流失”等隐式负向信号；
    - **人设同质化**：真实人群行为向量的类间距远大于类内距（Ratio 约 0.29），而所有大模型预测样本的该比值均剧烈漂移至 0.70–0.87，各虚拟用户的人格特征被严重拉平坍缩为通用模板；
    - **乌托邦偏置**：在客服维权场景中，真实用户高频充斥着“退款”、“假货”、“破损”、“快点”、“拦截”等直接且带有激烈情绪的冲突词汇，而大模型输出几乎被“能否”、“我想”、“请问”、“劳驾”等极度礼貌与理性防御的客套用语垄断，严重丧失了仿真现实极端与对抗性场景的能力。

## 亮点与洞察
- **真实工业长程因果溯源**：首次以大样本回溯证明人类购买决策超过 60% 依赖 3 天之前的潜在兴趣铺垫，且 81.8% 的转化链路跨越了多个异构场景。这一统计事实彻底证实了基于单一产品页面或数十分钟局部会话构建模拟器的本质缺陷。
- **合成数据与真实人类轨迹的本质漂移**：论文通过对比真实轨迹与先进合成数据集 LoCoMo 发现，真实用户兴趣呈现平滑、随机的渐进演变（日漂移率 1-Jaccard 达 0.6311），而合成数据则表现出机械的、任务驱动式的剧烈断崖突变（漂移率仅 0.1698），用实证数据捍卫了工业真实数据评测基准的不可替代性。
- **开源模型表现亮眼且具备场景互补性**：GLM-4.7 凭借 41.46 分位列全场总榜第二，不仅超越了 Claude-Sonnet-4.5 与 GPT-5.2，且 DeepSeek-V3 在电商二元行为预测上斩获 33.31 的第一高分，展示出国产开源模型在针对工业中文垂直生态理解上的特有优势。

## 局限与展望
- **作者承认的局限**：受评测周期与计算资源限制，基准评测尚未覆盖所有新近涌现的专有模型和前沿记忆管理架构（如具有复杂显式状态机的智能体记忆图）。作者承诺后续将设立开源社区评测榜单以支持动态提交流水线。
- **读者发掘的局限**：当前任务采用单步开环预测范式（给定真实历史预判下一时刻动作），尚未进一步测试多智能体环境下由模拟器自身动作闭环滚雪球引发的长程策略漂移（Compounding Errors）；此外，文本维权预测采用 Claude-Sonnet-4.5 单一裁判打分，裁判模型本身可能同样附带安全对齐导致的礼貌偏好，存在微小的裁判共谋风险。
- **具体的改进思路**：引入考虑时序因果拓扑的结构化记忆检索器（如时序因果图神经网络记忆模块），并在后训练（Post-training）阶段探索去除过度对齐惩罚、注入真实对抗性语言与冷淡交互特征的专用人类模拟微调方案。

## 相关工作与启发
- **vs 单场景/孤立会话行为预测（如 KuaiRec, KuaiLive, JDDC 2.0）**：以往数据集仅聚焦于独立的短视频划动、直播打赏或电商客服单点，切断了不同业务板块间的隐式兴趣迁移；OmniBehavior 首次以 5 大业务场景毫秒级时序交织还原了完整的因果闭环。
- **vs 合成与沙盒角色扮演评测（如 Generative Agents, LoCoMo, CharacterBox）**：依赖预设设定或大模型自生成对话的基准严重缺乏真实生态的稀疏性与随机噪声，呈现僵硬的兴趣突变；OmniBehavior 采集自 200 位真实快手用户 3 个月的 212 万真实足迹，具有真实的统计生态效度。
- **vs 传统推荐系统模拟器（如 RecSim, Virtual-Taobao）**：传统环境基于强化学习或固化多臂老虎机状态转移，动作空间受限于离散 Item ID；OmniBehavior 引入多模态全景感知与自由文本生成，支持大语言模型智能体进行深层次的人格理解与复杂交互决策。

## 评分
- 新颖性: ⭐⭐⭐⭐⭐ 首次从真实工业级生态提炼涵盖长时序、跨场景与异构动作的用户模拟基准，并深刻定义了“积极平均人”结构性偏置。
- 实验充分度: ⭐⭐⭐⭐⭐ 详尽评测了 11 款主流开源与闭源顶级 LLM，辅以超长上下文扩展、长程记忆机制消融及丰富的情感与语言风格诊断。
- 写作质量: ⭐⭐⭐⭐⭐ 逻辑结构严谨连贯，因果链分析、定性案例与定量可视化图表极为丰富扎实。
- 价值: ⭐⭐⭐⭐⭐ 为推动大模型从“理想镜子”走向“真实世界映射”、构建高保真用户模拟与可靠社会科学仿真树立了里程碑式基准。

<!-- RELATED:START -->

<div class="related-papers" markdown="1">

## 相关论文

- [\[NeurIPS 2026\] EcoGym: Evaluating LLMs for Long-Horizon Plan-and-Execute in Interactive Economies](ecogym_evaluating_llms_for_long_horizon_plan_and_execute_in_interactive_economie.md)
- [\[NeurIPS 2026\] How Does Personalized Memory Shape LLM Behavior? Benchmarking Rational Preference Evolution](https://papernotes.org/NeurIPS2026/llm_evaluation/how_does_personalized_memory_shape_llm_behavior_benchmarking_rational_preference/)
- [\[NeurIPS 2026\] Toward Skill-Native LLMs: Skill Entropy for Benchmarking and Training Long-Horizon Reasoning](https://papernotes.org/NeurIPS2026/llm_evaluation/toward_skill-native_llms_skill_entropy_for_benchmarking_and_training_long-horizo/)
- [\[NeurIPS 2026\] Triage: Evaluating Prospective Metacognitive Control in Large Language Models](https://papernotes.org/NeurIPS2026/llm_evaluation/triage_evaluating_prospective_metacognitive_control_in_/)
- [\[NeurIPS 2025\] Bayesian Evaluation of Large Language Model Behavior](../../NeurIPS2025/llm_evaluation/bayesian_evaluation_of_large_language_model_behavior.md)

</div>

<!-- RELATED:END -->
