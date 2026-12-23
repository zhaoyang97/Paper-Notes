---
title: >-
  [论文解读] DuraS2ST: Chain-of-Thought and Reinforcement Learning for Duration-Aligned Speech-to-Speech Translation
description: >-
  [EMNLP 2026][Reasoning][语音到语音翻译] 针对语音到语音翻译中目标音频与源音频时长失配的难题，DuraS2ST 将时长对齐重构为前向规划问题，通过生成显式思维链规划词汇密度与音素长度，并结合边界奖励软约束与跨模态感知强化学习进行多目标联合优化，在显著提高时长一致性的同时保持了优异的翻译质量与音色表现。
tags:
  - "EMNLP 2026"
  - "Reasoning"
  - "语音到语音翻译"
  - "等时性对齐"
  - "思维链推理"
  - "强化学习"
  - "跨模态奖励归因"
---

[![在线阅读](https://img.shields.io/badge/%E5%9C%A8%E7%BA%BF%E9%98%85%E8%AF%BB-papernotes.org-1f6feb?style=flat-square&logo=readthedocs&logoColor=white)](https://papernotes.org/EMNLP2026/llm_reasoning/duras2st_chain_of_thought_and_reinforcement_learning_for_duration_aligned__1525/)  
📖 在 [papernotes.org](https://papernotes.org/EMNLP2026/llm_reasoning/duras2st_chain_of_thought_and_reinforcement_learning_for_duration_aligned__1525/) 阅读本文：支持目录导航、公式/图表渲染与全站搜索。

# DuraS2ST: Chain-of-Thought and Reinforcement Learning for Duration-Aligned Speech-to-Speech Translation

**会议**: EMNLP 2026  
**论文**: [ACL Anthology](https://aclanthology.org/2026.emnlp-main.1525/)  
**代码**: [https://github.com/Mia11939/DuraS2ST](https://github.com/Mia11939/DuraS2ST)  
**领域**: LLM 推理  
**关键词**: 语音到语音翻译, 等时性对齐, 思维链推理, 强化学习, 跨模态奖励归因  
**网页版**: [https://papernotes.org/EMNLP2026/llm_reasoning/duras2st_chain_of_thought_and_reinforcement_learning_for_duration_aligned__1525/](https://papernotes.org/EMNLP2026/llm_reasoning/duras2st_chain_of_thought_and_reinforcement_learning_for_duration_aligned__1525/)  

## 一句话总结
针对语音到语音翻译中目标音频与源音频时长失配的难题，DuraS2ST 将时长对齐重构为前向规划问题，通过生成显式思维链规划词汇密度与音素长度，并结合边界奖励软约束与跨模态感知强化学习进行多目标联合优化，在显著提高时长一致性的同时保持了优异的翻译质量与音色表现。

## 研究背景与动机
语音到语音翻译（Speech-to-Speech Translation, S2ST）在影视多语言译制（Video Dubbing）与同声传译等对时间敏感的实际场景中至关重要。这些应用不仅要求译文具备高度的语义保真度并保留源说话人的声音特征与韵律风格，更对跨语言的目标语音时长一致性（Isochrony）有着严苛的要求。在影视译制中，译文语音若过长会导致唇形与画面严重脱节甚至覆盖下一个镜头，若过短则造成尴尬的留白与静音。然而，现有主流的端到端离散单元建模和语音大语言模型（SLM）在自回归合成目标语音时，普遍缺乏显式的时序规划机制，时长对齐长期以来被视作未解决的核心瓶颈。

现有针对等时性 S2ST 的研究主要受制于两类范式的固有局限。级联系统通常在完成文本翻译与语音合成后依赖事后音频时间拉伸（Post-hoc Time-Stretching）或重采样，这种黑盒压缩与拉伸操作极易破坏语音的自然自然韵律并导致发音变形与音色失真；端到端系统则常引入语速控制 Token、长度嵌入或长度条件特征，迫使声学解码器在声学特征生成阶段进行被动的非弹性伸缩。这类方法从根本上缺乏对语义内容与音素物理长度之间的权衡与协调机制。事实上，专业影视译配人员在配音时往往采用深思熟虑的意译与重构策略，在发音前主动选择音节数量适宜的同义表达与句式结构，以在给定的时间预算内完整传达原意。

受人类译配过程的启发，本文提出将时长对齐由传统的声学后处理重构为符号层面的前向规划问题。借助统一多模态语音语言模型的内在推理能力，模型在生成任何声学 Token 之前，首先输出一条显式的思维链（Chain-of-Thought, CoT）轨迹，在离散符号空间预先权衡语义词汇密度与音素级发音长度，进而自回归生成交错的文本与声学表征。**核心 idea：将语音到语音翻译中的时长对齐建模为先规划后生成的推理问题，构建含音素级推理轨迹的 DuraSet-440K 语料实现监督冷启动，并设计时长边界奖励（DMR）与跨模态感知奖励归因（MARA）在 GRPO 框架下联合优化翻译质量与时序等时性。**

## 方法详解

### 整体框架
DuraS2ST 构建在具备交错文本与离散声学建模能力的单一语音大语言模型（Step-Audio-2-mini-Think）之上，采用“先思考后发音”（Think-then-Speak）的自回归范式。系统整体由两阶段构成：第一阶段为基于大规模时长对齐双语推理语料 DuraSet-440K 的监督微调（SFT），使模型建立起受源音频时长约束的词汇选择与音素发音长度推演能力；第二阶段为多模态多维度强化学习（GRPO），通过设计非线性饱和的时长边界奖励（DMR）、跨模态解耦的奖励归因机制（MARA）以及严格的格式门控，在非微分层面联合提升翻译语义准确性、时长等时性与声学自然度。

整个生成过程在单个自回归序列中完成：给定源语音表征 $X_{src}$，模型首先在 `<think>` 与 `</think>` 标签内自回归生成文本推理轨迹 $y_{CoT}$，推断源语言时长并探索候选译文的音素序列长度；随后在 `<tts_start>` 与 `<tts_end>` 标签内输出交错序列 $y_{TA4}$，其中每个翻译文本 Token 紧随 4 个对应的离散声学 Token，最后由声学声码器还原为波形音频。

```mermaid
%%{init: {'flowchart': {'rankSpacing': 24, 'nodeSpacing': 28, 'padding': 6, 'wrappingWidth': 400}}}%%
flowchart TD
    A["输入：源语音表征 X_src<br/>提取源说话人声学特征与音素时长"] --> B["阶段一：DuraSet-440K 监督微调<br/>构建双语对齐语料与音素级 CoT 规划冷启动"]
    B --> C["阶段二：多模态 GRPO 强化学习<br/>在线自回归采样 G 组推理与声学交错输出"]
    C --> D["时长边界奖励 (DMR)<br/>Log-Sigmoid 软约束构建可容忍误差可行域"]
    D --> E["跨模态感知奖励归因 (MARA)<br/>声学时长优势专属限制，隔离文本 CoT 污染"]
    E --> F["输出：交错序列 y_TA4 与高保真音频<br/>实现严格时长对齐的高质量语音翻译"]
```

### 关键设计
**1. DuraSet-440K 双语推理语料构建：解决前向时长规划中高质量监督数据匮乏问题**

传统的配对语音翻译语料库缺乏时长对齐信息与发音长度规划痕迹。为支撑前向规划范式，作者构建了包含 440,705 条平行音频段落（约 1,000 小时）的 DuraSet-440K 语料库。构建管线分为三步：首先从 LEMAS 语料筛选时长适中（均值 7.89 秒）的高质量中英文段落，利用大语言模型（GPT-4o）在保留核心语义的前提下生成 5 种不同信息密度与词汇长度的候选译文；其次，通过零样本可控 TTS 模型以源音频为音色 Prompt 合成目标语音，并在 $[0.5, 2.0]$ 缩放因子安全范围内调节音频长度，利用 Fun-ASR 词错误率（$\text{WER} \le 0.05$）、绝对时长误差（$|\Delta d| \le 5\text{s}$）、相对时长误差（$|\Delta d| / d_{src} \le 0.20$）和 WavLM 说话人余弦相似度（$\ge 0.86$）执行多维硬指标过滤；最后，利用确定性发音词典（BigCiDian）将中英译文解析为 IPA 国际音标序列，并提示大模型严格按照“比较候选译文音素长度与时长预算”的规范生成 150–300 词的因果推理链 $y_{CoT}$，彻底为模型植入发音长度前瞻意识。

**2. 时长边界奖励 (DMR)：解决硬性回归惩罚导致的翻译保真度与发音自然度崩溃**

在强化学习阶段，如果采用严格的绝对时长回归惩罚，细微的生理语速波动和停顿差异会被过度惩罚，迫使模型采用极端的非自然吐字速度或删减关键翻译内容来机械凑时长。针对这一权衡矛盾，DuraS2ST 将时长对齐建模为带容忍边界的软约束可行域，提出时长边界奖励（Duration Margin Reward, DMR）。设生成的声学 Token 序列长度为 $L_{pred}$，参考目标长度为 $L_{tgt}$，相对时长偏差为 $\delta = |L_{pred} - L_{tgt}| / L_{tgt}$。引入允许的相对误差容忍界限 $\tau$（实验中设为 5%）与平滑尺度系数 $s$（设为 0.02），将误差映射为带符号边界 $m = (\tau - \delta) / s$。DMR 形式化定义为对数 Sigmoid 函数并截断：
$$R_{dur} = \frac{\sigma(\kappa \cdot \text{clip}(m, -B, B)) - \sigma(-\kappa B)}{\sigma(\kappa B) - \sigma(-\kappa B)}$$
其中 $\sigma(\cdot)$ 为 Log-Sigmoid 函数，$\kappa=0.5$ 控制奖励变化的锐度梯度，$B=5$ 为截断边界，保证归一化输出落入 $[0, 1]$。该非线性设计确保在 $\pm 5\%$ 偏差内的生成结果享有极高且平缓的奖励，而将优化梯度高度聚焦在 $5\% \sim 15\%$ 的可恢复失配区间，当偏差过大时梯度自然饱和，有效避免了对离群样本的过度反应。

**3. 跨模态感知奖励归因 (MARA)：解决文本推理链与声学生成交织带来的跨模态信度分配污染**

标准的 GRPO 算法将多种评价标量汇总为一个组内相对优势（Advantage），并均匀广播到整个轨迹的每个 Token 上。但在交错的多模态生成中，前置的 $y_{CoT}$ 为纯文本思考链，而后序的 $y_{TA4}$ 负责实际声学生成。如果将声学层面的时长误差惩罚无差别反向传播到前序的思维链 Token 上，将导致正确的语义规划和音素推理因为声码器或声学解码的细微抖动而受到错误惩罚，即“跨模态奖励污染”（Cross-Modality Reward Contamination）。为此，MARA 机制将生成的轨迹切分为纯文本推理区间 $P$ 与声学交互区间 $A$。对翻译质量奖励 $R_{qua}$（由参考 BLEU 与无参考 COMETKiwi 联合计算）和时长奖励 $R_{dur}$ 分别在大小为 $G$ 的采样组内独立标准化计算优势 $\hat{A}_{qua}$ 与 $\hat{A}_{dur}$。在此基础上，按模态进行精准信度分配：
$$\hat{A}_t = \begin{cases} \hat{A}_{qua}^{(i)}, & t \in P \\ \hat{A}_{qua}^{(i)} + \hat{A}_{dur}^{(i)}, & t \in A \end{cases}$$
语义质量优势同时监督思维链与声学输出，而声学时长偏差优势被严格隔离在声学发音区间 $A$，确保了思维链能够专注于稳健的语义与长度规划，消除了 cross-modality 信用误配。

### 损失函数 / 训练策略
系统采用严谨的两阶段递进训练策略：

1. **第一阶段：SFT 全参数微调**：在 8 块 NVIDIA A100-80GB GPU 上基于 DeepSpeed ZeRO-3 全参数微调 Step-Audio-2-mini-Think，采用 AdamW 优化器，学习率 $1 \times 10^{-5}$，线性预热 5%，全局 Batch Size 为 128，最大序列截断设为 16,384。优化目标为整条序列的自回归负对数似然：
$$\mathcal{L}_{SFT}(\theta) = - \sum_{i=1}^N \log P_\theta(y_{CoT}^{(i)}, y_{TA4}^{(i)} \mid X_{src}^{(i)})$$
2. **第二阶段：多模态 GRPO 强化学习**：在 SFT 模型的所有线性层上附加 LoRA 适配器（秩 $r=16, \alpha=32$），使用 vLLM 引擎在线生成每组 $G=16$ 条 rollout（采样温度 1.0，top-$p=0.99$）。引入二进制格式门控函数 $g(Y) \in \{0, 1\}$，仅当模型严格按序生成 `<think>`, `</think>`, `<tts_start>`, `<tts_end>` 控制符且结尾无乱码时 $g(Y)=1$，并将门控与原始奖励相乘：$r_{qua} = g(Y) \cdot R_{qua}, r_{dur} = g(Y) \cdot R_{dur}$，彻底杜绝奖励作弊；优化学习率为 $1.5 \times 10^{-5}$，参考模型 KL 散度约束系数 $\beta = 0.001$，训练 1,000 步。

## 实验关键数据

### 主实验
在公开跨语言双向基准 CVSS-T（包含 4,897 个音频对，包含 ZH $\to$ EN 6.3 小时与 EN $\to$ ZH 8.2 小时）上的端到端评测结果如下所示。评测涵盖翻译质量、声音韵律与说话人保真度以及时长一致性核心指标（SLC-0.2 与 SLC-0.4 分别表示目标与源音频时长比在 $\pm 20\%$ 和 $\pm 40\%$ 内的比例；MADE 为平均绝对时长误差秒数，MRDE 为平均相对时长误差）。

| 模型体系 | 核心模型 / 变体 | 语言对 | Text-BLEU↑ | Speech-BLEU↑ | COMET↑ | SECS (音色)↑ | SLC-0.2 (时长比±20%)↑ | MADE (绝对秒差)↓ | MRDE (相对差)↓ |
|---|---|---|---|---|---|---|---|---|---|
| 商用 / 通用基准 | GPT-4o | ZH $\to$ EN | – | 23.13 | 0.710 | 0.018 | 0.442 | 1.59s | 0.246 |
| 通用全模态 SLM | Qwen2.5-Omni-7B | ZH $\to$ EN | 10.86 | 10.82 | 0.638 | 0.142 | 0.190 | 7.85s | 1.310 |
| 通用全模态 SLM | Kimi-Audio | ZH $\to$ EN | 19.87 | 13.91 | 0.698 | 0.188 | 0.429 | 2.56s | 0.462 |
| 经典开源 S2ST | SeamlessM4T-v2-Large | ZH $\to$ EN | 23.57 | 22.77 | 0.704 | 0.041 | 0.312 | 2.06s | 0.310 |
| 强等时基线 | UniSS (Quality) | ZH $\to$ EN | 25.86 | 24.54 | 0.780 | 0.309 | 0.913 | 0.74s | 0.125 |
| 本文主干底模 | DuraS2ST-Baseline | ZH $\to$ EN | 24.14 | 23.09 | 0.740 | 0.453 | 0.305 | 2.22s | 0.396 |
| 本文完整系统 | **DuraS2ST-Think-RL** | **ZH $\to$ EN** | **28.71** | **25.88** | **0.794** | **0.518** | **0.934** | **0.42s** | **0.068** |
| 商用 / 通用基准 | GPT-4o | EN $\to$ ZH | – | 31.46 | 0.845 | 0.051 | 0.565 | 1.09s | 0.253 |
| 经典开源 S2ST | SeamlessM4T-v2-Large | EN $\to$ ZH | 26.66 | 24.36 | 0.767 | 0.055 | 0.660 | 0.89s | 0.183 |
| 强等时基线 | UniSS (Quality) | EN $\to$ ZH | 33.03 | 32.16 | 0.828 | 0.315 | 0.984 | 0.34s | 0.067 |
| 本文主干底模 | DuraS2ST-Baseline | EN $\to$ ZH | 27.57 | 26.92 | 0.821 | 0.333 | 0.487 | 2.04s | 0.629 |
| 本文完整系统 | **DuraS2ST-Think-RL** | **EN $\to$ ZH** | **31.47** | **30.43** | **0.834** | **0.379** | **0.997** | **0.23s** | **0.038** |

### 消融实验
为明确思维链（CoT）推理、强化学习（GRPO）以及时长边界奖励（DMR）在跨模态对齐中的独立贡献，作者在 CVSS-T 双向数据集上测试了模型逐级递进消融以及零监督强化学习（Zero-GRPO）配置：

| 实验组别 / 变体配置 | 训练条件与模块细节 | EN-ZH SLC-0.2↑ | EN-ZH MADE (s)↓ | ZH-EN SLC-0.2↑ | ZH-EN MADE (s)↓ | ZH-EN AVGBLEU↑ | 核心结论与机制说明 |
|---|---|---|---|---|---|---|---|
| Step-Audio-2-mini-Think | 原始底模，无额外训练 | 0.487 | 2.04s | 0.305 | 2.22s | 23.62 | 缺乏等时性控制，时长严重漂移 |
| DuraS2ST-Instruct | DuraSet-440K SFT (不带 CoT) | 0.981 | 0.63s | 0.926 | 1.31s | 26.12 | 纯数据对齐可大幅压缩时长误差 |
| DuraS2ST-Think | DuraSet-440K SFT (显式 CoT) | 0.993 | 0.18s | 0.930 | 0.48s | 24.88 | 显式推理将绝对误差压缩至 0.18s/0.48s |
| **DuraS2ST-Think-RL** | **SFT + 多模态 GRPO (完整)** | **0.997** | **0.23s** | **0.934** | **0.42s** | **27.30** | **RL 阶段全面突破翻译与时长帕累托前沿** |
| Zero-GRPO (完整) | 仅在底模上跑 GRPO (无 SFT) | 0.455 | 1.15s | 0.302 | 1.97s | – | 无 SFT 标注下 RL 依然能大幅降低绝对误差 |
| Zero-GRPO (w/o Rdur) | Zero-GRPO 移除时长奖励 DMR | 0.448 | 1.83s | 0.319 | 1.93s | – | 移除 DMR 后误差反弹，证实软约束核心驱动力 |

### 关键发现
- **显式思维链是实现亚秒级时长对齐的决定性枢纽**：对比 DuraS2ST-Instruct 与 DuraS2ST-Think 可以发现，在同等使用 DuraSet-440K 监督微调的前提下，仅仅引入 `<think>` 规划轨迹，便将 EN $\to$ ZH 的平均绝对时长误差从 0.63 秒剧降至 0.18 秒，ZH $\to$ EN 的误差从 1.31 秒缩减至 0.48 秒。这表明在进入声学合成前由符号系统进行发音前瞻与词汇长度权衡具有声学层无法替代的时序规划威力。
- **GRPO 强化学习打破了翻译精度与时长一致性的负相关权衡**：在 SFT 引入 CoT 时，由于长度受限，模型在 ZH $\to$ EN 上的 AVGBLEU 曾微降至 24.88；而经过引入 DMR 与 MARA 的 GRPO 优化后，ZH $\to$ EN 的 AVGBLEU 大幅跃升至 27.30，且 MRDE 相对误差进一步压减至 0.068。RL 的多维度奖励协同有效引导模型在满足时序硬边界的同时，搜索语义最为精确优美的表达。
- **Zero-GRPO 证实了非线性软约束奖励的强大引导力**：在完全不经过 DuraSet-440K 监督初始化的极端挑战下，直接将 DMR 应用于原版底模进行强化学习，EN $\to$ ZH 的 MADE 从 2.04 秒显著削减到 1.15 秒，而一旦剔除 DMR，MADE 迅速恶化至 1.83 秒，证明该奖励函数能作为极其通用的强化学习正则信号。

## 亮点与洞察
- **将声学控制重构为符号推理**：传统 S2ST 长期将时长对齐视作波形拼接或声学压缩的信号处理问题，本文敏锐地洞察到影视译配的本质是“意译与音节权衡”，通过语言模型显式生成音素级规划思维链，开创了推理驱动语音翻译的全新路径。
- **跨模态奖励归因（MARA）的精准手术刀设计**：深刻识别出多模态交错生成中前序推理文本被后序声学生成错误惩罚的“信度污染”现象，通过显式切分 Token 范围限制时长惩罚反传，这一模态感知解耦理念对所有包含内部思考链的多模态 RL 任务具有极强的借鉴通用性。
- **平滑饱和的时长边界奖励（DMR）**：规避了均方误差或绝对误差对生理性语速微弱波动的无谓过罚，以对数 Sigmoid 划定容忍区间并聚焦关键失配区间，巧妙化解了声学自然度与等时性约束之间的内生矛盾。

## 局限与展望
- **推理延迟与离线限制**：当前的“先思考后发音”（Think-then-Speak）架构要求模型必须完整自回归生成全部 `<think>` 思维链 Token 后才能吐出首个声学 Token。如单卡 A100 测试所示，开启 CoT 会使实时率（RTF）从 0.50 升至 2.99，目前极度适合对时延不敏感的影视后制作译配，但尚无法支持低延迟的同声流式翻译。
- **语言对覆盖局限**：目前的语料库 DuraSet-440K 与基准实验仅集中在汉语与英语这一对典型但在音节结构与形态上差异巨大的语系上，未来仍需向黏着语（如日韩语）或形态丰富的罗曼语族扩展验证。
- **未来改进方向**：可进一步探索细粒度交错式流式推理架构（Streaming CoT），使模型能够以从句或语块为粒度交替进行局部的时长推理与局部声学合成，从而兼顾等时性与实时性。

## 相关工作与启发
- **vs UniSS (Cheng et al., 2025b)**: UniSS 同样采用统一的文本-语音建模与结构化 CoT 提示，并在时长对齐上取得了极具竞争力的表现；本文的优势在于提出了专门的音素级时长前瞻语料构建管线与多模态 GRPO 强化学习闭环，在 ZH $\to$ EN 翻译质量（AVGBLEU 27.30 vs 25.20）与音色保持度上均显著占优。
- **vs SeamlessM4T 系列 (Meta, 2023a/b)**: SeamlessM4T 依赖大规模多任务多语言声学单元建模，但其生成机制缺乏针对目标语音时长的显式前向调控，生成的语音时长失配显著（MADE 普遍接近 1~2 秒，SLC-0.2 仅 30%~66%）；DuraS2ST 则通过思维链约束使得 SLC-0.2 突破 93%~99%，填补了影视级等时翻译的空白。
- **vs VideoDubber (Wu et al., 2023)**: VideoDubber 在文本机器翻译阶段引入发音时长控制嵌入，再通过外部 TTS 级联合成；DuraS2ST 实现了端到端统一语音大模型自回归生成，彻底摆脱了级联误差传递与声学时间拉伸失真。

## 评分
- 新颖性: ⭐⭐⭐⭐⭐ [首次将语音到语音翻译的时长对齐建模为符号层面的思维链推理与多模态强化学习问题，概念颠覆性强]
- 实验充分度: ⭐⭐⭐⭐⭐ [构建 440K 级高标准对齐语料，在 CVSS-T 上进行了客观指标、主观听测、消融实验与极富启发的 Zero-GRPO 验证]
- 写作质量: ⭐⭐⭐⭐⭐ [逻辑极为严密流畅，框架图、数学形式化定义与消融分析均达到顶级学术会议标杆水准]
- 价值: ⭐⭐⭐⭐⭐ [对跨语言视频译配、虚拟人配音及多模态推理大模型的后训练优化提供了极具实用价值的范式参考]

<!-- RELATED:START -->

<div class="related-papers" markdown="1">

## 相关论文

- [\[EMNLP 2026\] Gradients Know What Outcomes Don’t: Unlocking Reinforcement Learning for LLM Reasoning with Gradient-Aligned Rewards](gradients_know_what_outcomes_dont_unlocking_reinforcement_learning_for_llm_reaso.md)
- [\[EMNLP 2026\] HoliTok: A Continuous Holistic Tokenization with Robust Dual Capabilities of Speech Generation and Understanding](holitok_a_continuous_holistic_tokenization_with_robust_dual_capabilities_of_spee.md)

</div>

<!-- RELATED:END -->
