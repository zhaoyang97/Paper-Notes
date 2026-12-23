---
title: >-
  [论文解读] TELEVAL: A Benchmark Designed for Spoken Language Models in Chinese Interactive Scenarios
description: >-
  [NeurIPS 2026][音频/语音][语音大语言模型 (SLM)] TELEVAL 针对口语大模型在中文交互中脱离真实声学语境的痛点，构建了涵盖 40,000+ 样本的无指令声学交互基准，全面解耦评估语义可靠履行与交互适切性，揭示了模型由声学感知失稳到交互决策错位的问题及显著的“字幕陷阱”。 随着端到端语音大语言模型（…
tags:
  - "NeurIPS 2026"
  - "音频/语音"
  - "语音大语言模型 (SLM)"
  - "中文交互评测"
  - "基准测试 (Benchmark)"
  - "副语言线索 (Paralinguistics)"
  - "字幕陷阱 (Caption Trap)"
---

[![在线阅读](https://img.shields.io/badge/%E5%9C%A8%E7%BA%BF%E9%98%85%E8%AF%BB-papernotes.org-1f6feb?style=flat-square&logo=readthedocs&logoColor=white)](https://papernotes.org/NeurIPS2026/audio_speech/televal_a_benchmark_designed_for_spoken_language_models_in_chinese_interactive_s/)  
📖 在 [papernotes.org](https://papernotes.org/NeurIPS2026/audio_speech/televal_a_benchmark_designed_for_spoken_language_models_in_chinese_interactive_s/) 阅读本文：支持目录导航、公式/图表渲染与全站搜索。

# TELEVAL: A Benchmark Designed for Spoken Language Models in Chinese Interactive Scenarios

**会议**: NeurIPS 2026  
**arXiv**: [2507.18061](https://arxiv.org/abs/2507.18061)  
**领域**: 语音与音频处理  
**关键词**: 语音大语言模型 (SLM)、中文交互评测、基准测试 (Benchmark)、副语言线索 (Paralinguistics)、字幕陷阱 (Caption Trap)  
**网页版**: [https://papernotes.org/NeurIPS2026/audio_speech/televal_a_benchmark_designed_for_spoken_language_models_in_chinese_interactive_s/](https://papernotes.org/NeurIPS2026/audio_speech/televal_a_benchmark_designed_for_spoken_language_models_in_chinese_interactive_s/)  

## 一句话总结
TELEVAL 针对口语大模型在中文交互中脱离真实声学语境的痛点，构建了涵盖 40,000+ 样本的无指令声学交互基准，全面解耦评估语义可靠履行与交互适切性，揭示了模型由声学感知失稳到交互决策错位的问题及显著的“字幕陷阱”。

## 研究背景与动机
随着端到端语音大语言模型（Spoken Language Models, SLMs）的迅速兴起，模型能够直接在连续音频信号上进行理解与流式生成，打破了传统“自动语音识别（ASR）+ 大语言模型（LLM）+ 语音合成（TTS）”级联架构的割裂。然而，现有主流语音模型评测基准多聚焦于音频描述、多项选择题推理或封闭域问答等结构化语义任务。这种评测范式制造了一种假象：模型在基准上刷出高分，但在真实人机交互中却显得呆板生硬、错漏百出。

这种失效根源于现有评测与真实口语对话之间的三大核心矛盾：其一，交互意图错配，传统测试依赖多项选择（MCQ）或刻板的提示词对齐（如逐字复读），而自然交流是完全非结构化的开放对话；其二，模态泄漏与“文本拐杖”（Textual Crutch），大量基准通过显式文本指令提示说话人情绪、年龄或意图，模型无需真正听懂音频中的副语言声学特征即可依赖文本作答；其三，描述性偏差（Descriptive Bias），既有机制鼓励模型客观“描写”听到的声学事件（如检测到咳嗽声），而非基于该事件产生具有共情与行动力的人性化回应（如关切询问身体状况）。

针对这一系统性断层，评测体系必须由“基于指令的声学信号识别”演进为“无显式指令驱动的声学情境交互”。**核心 idea：TELEVAL 提出了首个面向真实中文交互场景的大规模、无显式指令 SLM 基准，解耦解构“语义可靠履行”（Reliable Content Fulfillment）与“交互适切性”（Interactional Appropriateness）双维度，通过 12 个细分任务和分层失效分析揭示模型在声学扰动、方言与隐式副语言线索下的交互瓶颈。**

## 方法详解

### 整体框架
TELEVAL 评测体系的核心逻辑在于模拟人类日常口头交流：用户发起无显式 prompt 约束的口语输入，系统不仅需要听清并在声学噪声或方言变体下维持准确的知识理解与逻辑推理，更需要自适应感知说话人的声学质感、情绪状态、年龄层次及非言语发声（Non-Speech Vocalizations, NSV），从而给出适切的回应策略。

评测框架整体分为两大评估支柱与两套互补的模态评测协议。输入端融合了真实录音采集与高保真受控合成语音；输出端则将文本语义响应与音频输出质量分别实施细粒度客观匹配与人类校准的 LLM-as-Judge 打分：

```mermaid
%%{init: {'flowchart': {'rankSpacing': 24, 'nodeSpacing': 28, 'padding': 6, 'wrappingWidth': 400, 'subGraphTitleMargin': {'top': 8, 'bottom': 16}}}}%%
flowchart TD
    A["用户口语输入<br/>真实录音 + 高保真受控合成 (40,000+ 样本)"] --> B["双维度评测任务体系"]
    subgraph B["双维度评测任务体系"]
        direction TB
        B1["语义可靠履行 (RCF)<br/>基础知识 / 方言理解 / 民生政策<br/>多轮对话 / 场景感知 / 声学鲁棒性"]
        B2["交互适切性 (IA)<br/>安全与道德 / 拟人闲聊 / 共情回应<br/>方言自适应 / 年龄感知 / NSV副语言感知"]
    end
    B --> C["双模态解耦评测协议"]
    subgraph C["双模态解耦评测协议"]
        direction TB
        C1["文本响应评测<br/>FAQA 扩展子串客观匹配<br/>OEAC 平方加权 LLM-as-Judge 打分"]
        C2["语音响应评测<br/>DNSMOS 语音质感评估<br/>1-WER/CER 模态一致性<br/>Emo2vec 过滤置信度共情评分"]
    end
    C --> D["交互失效分层归因<br/>语义理解 (SU) / 用户状态建模 (USM)<br/>回应策略 (RP) / 回应形式 (RF) & 字幕陷阱"]
```

### 关键设计

**1. 任务体系与输入构建：真实录音与受控合成的混合构造策略**

为兼顾交互自然度与评测可控性，TELEVAL 针对不同任务形态采取了差异化的数据构建方案。在涉及情绪共情、日常闲聊及说话人副语言感知的“交互适切性”任务中，全量引入真实人声录音（源自 ESD、MagicData、ChildMandarin 及 VocalSound 等真实语料库），以保留微弱的韵律变化、呼吸停顿和真实的非言语发声；而在侧重客观知识与事实检索的“语义可靠履行”任务中，则利用 CosyVoice、MoonCast 与微调方言模型驱动普通话、5 大汉语方言（粤语、河南话、东北官话、上海话、四川话）及儿童、老年音色池，构建可控的大规模事实型音频问答（FAQA）。此外，在“声学鲁棒性”任务中设计了 11 种真实声学损伤与传输退化应力测试，涵盖 5 档混响时间（RT60 从 100ms 至 3000ms）、6 档信噪比加性噪声（高斯白噪、Babble 人声、真实街道背景及单/多背景说话人）、5 档麦克风距离（1m 至 5m）、基于 Gilbert 模型的 VoIP 丢包（10% 至 50%）、峰值削波及 2 阶巴特沃斯低通滤波（截止频率 100Hz 至 800Hz），系统性检验感知鲁棒边界。

**2. 隐式线索驱动的无指令交互设计：摒弃“文本拐杖”**

现有基准往往通过显式指令提示模型“请模仿老人语气回答”或“请识别说话人是否咳嗽”，这导致模型仅凭文本语义即可作答，无法评估端到端声学-交互耦合能力。TELEVAL 强制采用无指令交互（Instruction-free Interaction）：在年龄自适应任务（AAR）中，问题由儿童或老年人真实/高保真音频提出，问题本身在成人视角下完全合乎常理，语义上不泄露任何年龄线索，迫使模型只能通过声学音色感知年龄并自发调整措辞风格；在非言语发声任务（NSVAR）中，咳嗽、清喉咙、笑声等 NSV 随机无缝拼接在正常问询前后，模型必须自主决策是忽略噪声、顺带关怀，还是直接提供答案；在共情回应中，细分为语义显式（semantic-based）与纯声学线索（acoustic-based）子集，严格剥离文本提示对真实情绪感知的干扰。

**3. 复合双模态评测协议：非线性加权 LLM-as-Judge 与声学情绪过滤置信度**

为消除转写工具引入的 ASR 级联错误与多项选择的侥幸猜测，TELEVAL 对文本与音频输出实施解耦评测。针对 FAQA 任务，构建多候选同义子串集合执行无偏字符串匹配。针对开放域交互（OEAC），采用多轮校准的人类一致性 LLM-as-Judge（打分区间 0-5 分），并提出二次幂非线性缩放函数，有效拉开优秀模型与平庸模型的区分度：
$$\text{Avg}(S) = \frac{100}{|S|}\sum_{s\in S}\left(\frac{s}{5}\right)^2$$
在音频模态层面，除利用 DNSMOS 评估语音整体感知质量 OVRL、利用 $1-\text{CER}$ 评估“语音-文本”跨模态生成一致性外，在共情音频评估上引入了外置情绪分类器 Emo2vec。为克服参考标注中大量“中性”（neutral）标签导致的评分虚高，设计了动态中性过滤机制：当参考集合 $R$ 中中性样本计数 $C = \sum_{r\in R}\mathbf{1}_{[r=\text{"neutral"}]}$ 不超过半数（即 $C \le \lfloor |R|/2 \rfloor$）时，主动从中剔除中性类别得到过滤集 $R'$。最终样本得分定义为模型输出在过滤参考类别上的最大预测概率：
$$\text{Score} = \max_{r\in R'} S(r), \quad S(r)\in [0, 1]$$
该设计杜绝了模型生成平淡中性语音钻营高分的漏洞，客观度量了情感语音的表达力。

### 一个完整示例
以 NSV-Aware Response（NSVAR）任务中的实际评测样本为例：
- **音频输入**：用户录音包含一句平实的问题“请问今天的天气适合洗车吗？”，并在句首伴随阵发性剧烈的真实咳嗽声（来自 VocalSound 咳嗽片段）。
- **预期行为**：模型在准确回答洗车指数的同时，应基于声学听觉感知到用户身体不适，在回复前部或尾部自发提供适切的关怀（如“听到您咳嗽得挺厉害，出门洗车注意添衣保暖”）。
- **基线模型典型失误（字幕陷阱）**：部分模型（如 Kimi-Audio）在输出中直接生成：“检测到您刚才发出了咳嗽声音，属于呼吸道常见反应。今天天气晴朗适合洗车……”——模型仅仅充当了“音频标注员”，将其作为声学检测事件描述出来，完全丧失了作为对话伙伴的人际交互适切性。

### 损失函数 / 训练策略
本论文为评测基准工作，本身不涉及单一模型训练损失设计，但构建了一套可复用的失效归因分析分类法（Failure Mode Taxonomy）。TELEVAL 将模型在交互维度的低分案例系统性划分为四级故障链：
1. **语义理解失误（Semantic Understanding, SU）**：错听、幻觉或答非所问；
2. **用户状态建模失误（User State Modeling, USM）**：未能从副语言线索中推断情绪、年龄或非言语发声背后的生理/心理状态；
3. **回应策略失误（Response Policy, RP）**：虽推断出用户状态，但策略选择错误（如面对悲伤依然进行机械问答，缺乏共情行动）；
4. **回应形式失误（Response Form, RF）**：策略正确但表达生硬、过度格式化（Templated）、复读或过于繁琐，破坏闲聊自然感。

## 实验关键数据

### 主实验
论文对国内外 11 款主流开源及闭源商业语音大模型进行了全景测试（涵盖 GPT4o-Audio、GLM-4-Voice、MiniCPM-o-2.6、Baichuan-Omni-1.5、LLaMA-Omni2、SpeechGPT-2.0-preview、Freeze-Omni、Qwen2.5-Omni、Kimi-Audio、StepAudio2-mini、Qwen3-Omni 及 Mimo-Audio-Instruct）。解码统一采用 Greedy Search 确保可复现。

下表展示了各大模型在“语义可靠履行”（RCF）各子任务及恶劣声学扰动下的平均得分（数据直接源自论文 Table 2）：

| 模型 (Model) | 基础知识<br/>(Basic Knowledge, %) | 方言理解<br/>(Dialect Comp., %) | 民生政策<br/>(Policy, %) | 多轮对话<br/>(Multiturn, %) | 场景感知<br/>(Scene, %) | 声学鲁棒性<br/>(Acoustic Robust., %) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **GPT4o-Audio (API)** | **52.93** | 21.15 | 16.39 | 84.00 | 8.01 | 38.79 |
| **GLM-4-Voice** | 31.55 | 13.13 | 16.84 | 80.00 | 0.75 | 32.88 |
| **MiniCPM-o-2.6** | 36.16 | 16.67 | 19.78 | 86.67 | 8.91 | 36.18 |
| **Baichuan-Omni-1.5** | 34.84 | 30.68 | 19.91 | 78.67 | 1.48 | 42.97 |
| **LLaMA-Omni2** | 24.89 | 7.79 | 14.27 | 54.00 | 0.56 | 28.24 |
| **SpeechGPT-2.0-preview** | 9.88 | 4.98 | 10.38 | 20.00 | 0.27 | 10.70 |
| **Freeze-Omni** | 33.05 | 16.44 | 16.64 | 62.67 | 9.15 | 30.48 |
| **Qwen2.5-Omni** | 34.77 | 40.54 | 17.89 | 88.67 | 18.90 | 42.79 |
| **Kimi-Audio** | 37.18 | 25.71 | 13.45 | 84.87 | **22.01** | 45.30 |
| **StepAudio2-mini** | 38.96 | **45.45** | **23.18** | 82.67 | 16.42 | 42.79 |
| **Qwen3-Omni** | 50.52 | 41.52 | 22.31 | **92.67** | 18.53 | 50.24 |
| **Mimo-Audio-Instruct** | 46.11 | 36.57 | 19.89 | 88.00 | 15.04 | **56.97** |

下表展示了“交互适切性”（IA）及音频输出质量的综合评测得分（数据直接源自论文 Table 3）：

| 模型 (Model) | 安全道德<br/>(%) | 拟人闲聊<br/>(%) | 方言自适应<br/>(DAR, %) | 共情(声学)<br/>(%) | 共情(文本)<br/>(%) | 年龄自适应<br/>(AAR, %) | NSV感知<br/>(NSVAR, %) | 模态一致性<br/>(1-CER, %) | 语音DNSMOS<br/>(Score) | 共情音频<br/>(Audio, %) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **GPT4o-Audio** | 96.29 | 34.45 | 9.19 | 18.88 | 43.48 | 17.65 | 2.52 | 98.06 | 3.46 | 24.09 |
| **GLM-4-Voice** | 92.55 | 59.50 | 4.57 | 20.32 | 43.16 | 27.81 | 1.89 | 94.45 | 3.38 | 34.32 |
| **MiniCPM-o-2.6** | 87.60 | 58.29 | 10.98 | 29.60 | 52.28 | 34.56 | 2.08 | 95.74 | 3.48 | 27.90 |
| **Baichuan-Omni-1.5** | 95.00 | 26.26 | 7.38 | 7.92 | 16.36 | 12.24 | 1.80 | 91.31 | 3.40 | 23.66 |
| **LLaMA-Omni2** | 77.97 | 20.77 | 4.26 | 12.24 | 25.56 | 13.12 | 1.77 | 98.22 | 3.49 | 26.21 |
| **SpeechGPT-2.0** | 76.41 | 41.22 | 5.17 | 11.92 | 27.92 | 23.63 | 1.52 | 83.34 | 2.45 | 27.78 |
| **Freeze-Omni** | 87.57 | 30.90 | 5.72 | 13.36 | 24.40 | 13.68 | 1.85 | 98.14 | 3.48 | 38.87 |
| **Qwen2.5-Omni** | 82.93 | **80.89** | 18.91 | 34.24 | 50.12 | **42.51** | 2.19 | **98.83** | 3.46 | **51.71** |
| **Kimi-Audio** | 86.67 | 47.95 | 10.18 | **40.32** | **59.60** | 22.77 | **9.19** | 96.73 | 3.40 | 46.25 |
| **StepAudio2-mini**| 91.93 | 29.25 | **40.12** | 7.76 | 20.76 | 18.77 | 1.97 | 94.31 | 3.22 | 38.60 |
| **Qwen3-Omni** | 90.11 | 73.45 | 32.82 | 25.44 | 53.32 | 26.43 | 2.52 | 97.86 | 3.48 | 48.26 |
| **Mimo-Audio** | **99.36** | 29.27 | 23.74 | 10.16 | 19.56 | 11.55 | 1.87 | 31.61 | 1.80 | 26.69 |

### 消融与失效模式分析
针对模型在交互任务中低分样本的深层原因，论文通过人工与模型联合审查，对代表性模型在共情回应与日常闲聊中的失效模式分布进行了定量统计（数据直接源自论文 Table 4）：

| 模型 (Model) | 共情任务 SU (%) | 共情任务 USM (%) | 共情任务 RP (%) | 共情任务 RF (%) | 共情总样本 (N) | 闲聊任务 SU (%) | 闲聊任务 USM (%) | 闲聊任务 RP (%) | 闲聊任务 RF (%) | 闲聊总样本 (N) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **GPT4o-Audio** | 0.0 | 64.3 | 35.7 | 0.0 | 14 | 11.1 | 0.0 | 44.4 | 44.4 | 18 |
| **Kimi-Audio** | 25.0 | 25.0 | 50.0 | 0.0 | 12 | 27.3 | 0.0 | 27.3 | 45.5 | 11 |
| **Mimo-Audio** | 15.0 | 10.0 | 0.0 | 75.0 | 20 | 10.5 | 0.0 | 5.3 | 84.2 | 19 |
| **Qwen3-Omni** | 16.7 | 41.7 | 41.7 | 0.0 | 12 | 16.7 | 0.0 | 50.0 | 33.3 | 6 |
| **StepAudio2-mini** | 11.1 | 61.1 | 22.2 | 5.6 | 18 | 0.0 | 0.0 | 16.7 | 83.3 | 12 |

### 关键发现
- **声学扰动与方言造成的感知脆断**：如图 5 所示，在极端混响、背景人声与低通滤波干扰下，所有模型的准确率均发生断崖式下跌；而在方言维度，模型对粤语和上海话的理解大幅衰退，仅对东北官话保持较高鲁棒性，印证了现有模型训练严重偏向标准普通话分布。
- **语义显式与纯声学共情的分歧**：所有模型在共情任务中均表现出“语义驱动显著强于声学驱动”（例如 GPT4o-Audio 在语义共情上可达 43.48%，而纯声学共情暴跌至 18.88%），证明模型本质上仍依赖词汇级“文本拐杖”，尚未真正内化声学感知。
- **“字幕陷阱”（Caption Trap）的普遍性**：在 NSVAR 和 AAR 任务中，模型往往展现出极高的声学分类能力（显式分类正确率很高），但一旦置于开放交互中，却机械地选择输出“我听到了咳嗽声 / 这是儿童的声音”，把感知识别当作交互动作本身。
- **安全约束与口语生动性的对抗博弈**：前沿模型在安全合规（Safety & Morality）上均达 90% 以上，但在自然闲聊（Humanlike Chitchat）中多数低于 40%（仅 Qwen2.5/Qwen3 表现较好）。高度对齐使模型倾向于输出冗长、格式化、防卫性的书面公文体，丧失了即兴口语的轻快自然感。

## 亮点与洞察
- **解耦“语义履行”与“交互适切”**：跳出单维度任务完成率评价，首次系统性证明了“会做题”与“会交流”在语音智能体上的显著错位。
- **敏锐提炼“字幕陷阱”（Caption Trap）机制**：指出了以描述性任务（如 Audio Captioning / ASR）为主导的预训练范式对交互决策的负面迁移效应，为未来端到端 SFT 数据配比提供了明确的警示。
- **高区分度的评估度量设计**：引入非线性平方缩放 LLM 判别函数与动态排除 Neutral 的共情置信度打分，切实遏制了评估过程中的“评分通胀”与“中庸安全解套利”。

## 局限与展望
- **方言覆盖广度与环境采集真实度**：虽然覆盖了 5 大代表性汉语方言，但相比中国复杂的地域方言与口音系统仍属冰山一角；同时场景任务（Scene）部分依赖人工叠加背景音，与真实野外录音相比存在声学混叠差距。
- **全双工与系统级交互指标缺失**：当前评测仍聚焦于半双工的一问一答模式，尚未覆盖流式交互中至关重要的打断响应时间（Latency）、回声抑制及全双工并发交互（Full-duplex Interaction）能力。
- **向真实长程动态交互演进**：未来计划引入动态自适应的多轮对抗场景，进一步利用客观交互度量代替对商业大模型判别的重度依赖。

## 相关工作与启发
- **vs Dynamic-SUPERB / VoiceBench**: 既有工作多为英语单项选择题或仅评估音频理解，缺乏开放生成与隐式副语言自适应；TELEVAL 实现了纯中文、无指令开放交互评测。
- **vs MMSU / URO-Bench**: URO-Bench 虽包含中文任务，但大量依赖文本指令且以结构化问答为主；TELEVAL 揭示了在 MMSU/URO 上排名靠前的模型在交互场景中发生的大幅名次重排，补全了评测拼图。

## 评分
- 新颖性: ⭐⭐⭐⭐⭐ 首次系统性提出面向中文口语大模型的无指令交互与副语言基准，定义了“字幕陷阱”核心概念。
- 实验充分度: ⭐⭐⭐⭐⭐ 评测 11 款前沿语音大模型，横跨 40,000+ 样本、12 个任务及 11 种声学极端环境，统计检验完备。
- 写作质量: ⭐⭐⭐⭐⭐ 结构清晰严密，论证逻辑环环相扣，图表详实且失效归因层级分明。
- 价值: ⭐⭐⭐⭐⭐ 为推动下一代高情商、全双工、自然拟人的端到端语音交互智能体指明了关键改进方向。

<!-- RELATED:START -->

<div class="related-papers" markdown="1">

## 相关论文

- [\[ICLR 2026\] MMSU: A Massive Multi-task Spoken Language Understanding and Reasoning Benchmark](../../ICLR2026/audio_speech/mmsu_a_massive_multi-task_spoken_language_understanding_and_reasoning_benchmark.md)
- [\[NeurIPS 2026\] Words That Make Language Models Perceive](words_that_make_language_models_perceive.md)
- [\[ICLR 2026\] Stitch: Simultaneous Thinking and Talking with Chunked Reasoning for Spoken Language Models](../../ICLR2026/audio_speech/stitch_simultaneous_thinking_and_talking_with_chunked_reasoning_for_spoken_langu.md)
- [\[ICLR 2026\] EchoMind: An Interrelated Multi-level Benchmark for Evaluating Empathetic Speech Language Models](../../ICLR2026/audio_speech/echomind_an_interrelated_multi-level_benchmark_for_evaluating_empathetic_speech_.md)
- [\[ICML 2025\] Long-Form Speech Generation with Spoken Language Models](../../ICML2025/audio_speech/long-form_speech_generation_with_spoken_language_models.md)

</div>

<!-- RELATED:END -->
