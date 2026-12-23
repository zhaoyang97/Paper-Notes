---
title: >-
  [论文解读] HoliTok: A Continuous Holistic Tokenization with Robust Dual Capabilities of Speech Generation and Understanding
distinctions: [Oral]
description: >-
  [EMNLP 2026][Reasoning][语音分词器] 本文提出面向多模态统一生成与理解的连续语音分词器 HoliTok，将 48 kHz 音频压缩为 25 Hz 的 128 维连续表征，并通过三阶段渐进式训练在保持高保真波形重建的同时注入多粒度语义与多任务语言监督，在共享 AR+DiT 架构下首次打破统一语音生成与识别之间的表征妥协。
tags:
  - "EMNLP 2026"
  - "Reasoning"
  - "语音分词器"
  - "连续隐空间"
  - "统一生成与理解"
  - "渐进式训练"
  - "AR+DiT架构"
---

[![在线阅读](https://img.shields.io/badge/%E5%9C%A8%E7%BA%BF%E9%98%85%E8%AF%BB-papernotes.org-1f6feb?style=flat-square&logo=readthedocs&logoColor=white)](https://papernotes.org/EMNLP2026/llm_reasoning/holitok_a_continuous_holistic_tokenization_with_robust_dual_capabilities_of_spee/)  
📖 在 [papernotes.org](https://papernotes.org/EMNLP2026/llm_reasoning/holitok_a_continuous_holistic_tokenization_with_robust_dual_capabilities_of_spee/) 阅读本文：支持目录导航、公式/图表渲染与全站搜索。

# HoliTok: A Continuous Holistic Tokenization with Robust Dual Capabilities of Speech Generation and Understanding

**会议**: EMNLP 2026  
**论文**: [ACL Anthology](https://aclanthology.org/2026.emnlp-main.1308/)  
**代码**: [https://github.com/bovod-sjtu/HoliTok](https://github.com/bovod-sjtu/HoliTok)  
**领域**: 音频/语音  
**关键词**: 语音分词器, 连续隐空间, 统一生成与理解, 渐进式训练, AR+DiT架构  
**网页版**: [https://papernotes.org/EMNLP2026/llm_reasoning/holitok_a_continuous_holistic_tokenization_with_robust_dual_capabilities_of_spee/](https://papernotes.org/EMNLP2026/llm_reasoning/holitok_a_continuous_holistic_tokenization_with_robust_dual_capabilities_of_spee/)  

## 一句话总结
本文提出面向多模态统一生成与理解的连续语音分词器 HoliTok，将 48 kHz 音频压缩为 25 Hz 的 128 维连续表征，并通过三阶段渐进式训练在保持高保真波形重建的同时注入多粒度语义与多任务语言监督，在共享 AR+DiT 架构下首次打破统一语音生成与识别之间的表征妥协。

## 研究背景与动机
构建能够在一个共享参数空间中同时实现理解、推理与生成的全能多模态基础模型已成为前沿研究的共同目标。在语音领域，这一愿景对最前端的分词器（Tokenizer）提出了极为苛刻的统一表征要求：理想的语音表征必须同时兼顾高保真波形可解码性（Decodability）、下游语言模型易预测的连续生成可学习性（Learnability），以及支撑复杂语音感知的语义完备性（Informativeness）。然而，传统特征或早期语音分词器往往只能满足其中部分指标，使得研究者不得不依赖复杂的下游架构妥协——如引入解耦分支、异构编码器或任务专用的离散/连续双流表征，将表征层面的不兼容转移为模型工程上的沉重负担。

现有各类语音表征的固有缺陷导致了严重的表征鸿沟。传统的声学前端（如 Mel 谱图、Fbank）虽完整保留局部信号结构，但其高帧率与冗余性极难被自回归语言模型建模；自监督语音表征（如 WavLM、HuBERT）富含高层语义与上下文线索，却失去了直接反解为高保真波形的能力，且其隐变量分布极其发散、难以作为连续生成目标；而离散神经编解码器（如 EnCodec、WavTokenizer）虽兼容离散自回归语言模型，但残差量化机制必然引入量化失真，并在多码本展开时大幅增加下游建模复杂度。近期提出的连续语音分词器（如 Semantic-VAE、MingTok-Audio）尝试绕过量化，但要么仅针对生成侧或单一下游进行孤立优化，要么在引入语义模块时固定低层声学特征，导致表征空间割裂且生成可学习性急剧崩溃。

这种表征断层在统一生成-理解（AR+DiT）架构下尤为突出：下游模型需要在同一主干中同时处理 ASR（语音到文本）与 TTS（文本到语音），直接对强语义对齐的隐变量进行连续流匹配生成会导致合成严重失真，而纯声学重构表征又完全缺乏语义支撑。本文针对此困境提出切入点：不能通过下游架构缝合两套表征，而应在分词器训练阶段通过渐进式约束迁移，逐步塑造一个兼具声学保真、分布规整与高阶语义的单一连续潜变量空间。**核心 idea：通过「无正则自编码预训练 → 弱正则时序变分瓶颈隐式保真迁移 → 强正则结合多粒度蒸馏与多任务语言监督」的三阶段渐进式训练策略，构建 25 Hz 紧凑连续潜变量空间，作为统一生成与理解的普适表征接口。**

## 方法详解
HoliTok 旨在建立一种真正全能（Holistic）的连续语音分词器，能够以 7.5× 的高压缩率（25 TPS，25 Hz）将 48 kHz 音频编码为 128 维紧凑连续向量。整体系统由两大部分构成：前置的三阶段训练连续语音分词器，以及用于严格检验统一表征能力的下游共享 AR+DiT 多任务主干模型。

### 整体框架
分词器核心架构包含低延迟因果卷积编码器、时序变分瓶颈层（Temporal Variational Bottleneck）以及基于 BigVGAN 风格的波形解码器。此外，在第三阶段引入专用的编码器-解码器架构监督网络（0.6B Transformer 编码器 + 预训练 Qwen2.5-0.5B 解码器），该网络仅在表征富集训练阶段提供多任务跨模态梯度，下游推理与生成时完全剥除。下游评估采用统一 AR+DiT 骨干：自回归 LLM（Qwen2.5-0.5B）统一处理交织文本-音频序列；在生成任务中预测因果隐状态以条件指导 18 层 DiT 进行流匹配（Flow Matching）连续补丁预测；在理解任务中通过语言模型头直接生成文本。

```mermaid
%%{init: {'flowchart': {'rankSpacing': 24, 'nodeSpacing': 28, 'padding': 6, 'wrappingWidth': 400, 'subGraphTitleMargin': {'top': 8, 'bottom': 16}}}}%%
flowchart TD
    IN["48 kHz 原始音频波形"] --> ENC["低延迟因果卷积编码器<br/>6层下采样·跳距1920·因果扩张残差"]
    ENC --> S1
    subgraph S1["第一阶段：重构导向确定性自编码预训练"]
        direction TB
        AE["确定性声学表征 z_AE (128维)"] --> DEC["BigVGAN波形解码器<br/>AMPBlocks + SnakeBeta激活"]
        DEC --> LOSS1["多尺度Mel谱 + 多周期/子带CQT判别器对抗损失"]
    end
    S1 --> S2
    subgraph S2["第二阶段：自编码至变分潜变量的隐式保真迁移"]
        direction TB
        LSTM["时序变分瓶颈 (4层LSTM + 归一化流)"] --> SAMP["重参数化采样 z_VAE"]
        SAMP --> FROZEN["冻结预训练编码器与解码器<br/>弱KL正则化 (β_low = 0.1)"]
    end
    S2 --> S3
    subgraph S3["第三阶段：面向下游的表征富集与多任务监督"]
        direction TB
        DIST["多粒度表征蒸馏<br/>WavLM帧级对齐 + x-vector语篇级说话人对齐"]
        SUP["多任务自回归语言监督网络<br/>ASR / 情感识别 / 声音事件 / Captioning"]
        REG["强变分先验对齐 (β_high = 7.0)"]
    end
    S3 --> LAT["25 Hz紧凑连续隐表征 (HoliTok Latents)"]
    LAT --> ARDIT["下游统一 AR+DiT 架构<br/>共享主干协同执行 TTS 生成与 ASR 理解"]
```

### 关键设计
**1. 重构导向确定性自编码预训练：规避早期先验崩溃，建立高质量波形流形基底**

在常规 VAE 训练中，若在初始阶段就施加强烈的 KL 散度正则化，模型往往倾向于过早平滑潜变量分布，导致解码器尚未学成高保真波形合成流形前便丢弃细微的高频声学细节。为根除这一隐患，Stage-I 完全摒弃变分概率约束，采用确定性自编码器结构 $z_{\text{AE}} = E_\phi(x)$，将 48 kHz 音频经 6 个因果卷积下采样块（核大小分别为 4, 4, 4, 8, 12, 20，下采样因子对应 2, 2, 2, 4, 6, 10，总跳距 1920，对应 25 Hz 帧率）映射到 128 维空间。解码端采用 BigVGAN-v2 架构，通过包含多周期与多尺度子带连续小波变换（CQT）的复合判别器，联合多尺度 Mel 谱重构损失、对抗生成损失以及判别器特征匹配损失进行 50 万步充分预训练，构建了近乎无损的波形反解支撑空间。

**2. 变分瓶颈与隐式保真迁移：通过有界扰动实现从确定性流形到光滑变分分布的平稳过渡**

在 Stage-II 中，固定已收敛的编码器 $E_\phi$ 与解码器 $G_\psi$，仅在中间插入由 4 层双向/因果映射 LSTM 与归一化流（Normalizing Flow）构成的时序变分瓶颈网络 $q_\eta(z_{\text{VAE}}|z_{\text{AE}})$。该阶段施加极弱的 KL 散度约束（$\beta_{\text{low}} = 0.1$），其数学机制在于通过理论界限制定隐式保真迁移（Implicit Fidelity Transfer）：设冻结解码器具备局部 Lipschitz 常数 $L_\psi$，自编码器基线误差为 $\epsilon_{\text{AE}}$，隐变量偏移量为 $\delta_{\text{shift}} = \mathbb{E}[\|z_{\text{VAE}} - z_{\text{AE}}\|_2^2]$，则变分样本重构误差被上界严格限制为：
$$\mathbb{E}_{x, z_{\text{VAE}}}\left[\|x - G_\psi(z_{\text{VAE}})\|_2^2\right] \le 2\epsilon_{\text{AE}} + 2L_\psi^2 \delta_{\text{shift}}$$
弱 KL 正则保证了 $\delta_{\text{shift}}$ 极小，使得变分随机采样在完全继承解码器高保真流形的同时，获得了连续扩散模型极度偏好的平滑与正态化先验分布。

**3. 多粒度蒸馏与多任务语言监督：在强变分正则下注入语义与副语言表征完备性**

进入 Stage-III 后，联合微调编码器与瓶颈层，并将 KL 权重激增至强正则尺度（$\beta_{\text{high}} = 7.0$）。为防止信息在强先验收缩下坍塌，引入双支柱语义注入：其一为多粒度表征蒸馏，在帧级别将隐向量插值投影后与冻结 WavLM 第 23 层特征计算余弦距离，在语篇级别通过时序池化与 ECAPA-TDNN x-vector 说话人嵌入对齐；其二为多任务自回归语言监督，构建轻量 Transformer 编码器配合冻结的 Qwen2.5-0.5B，对 ASR、情感识别、音频字幕与声音事件检测（SED）等异构任务执行统一因果交叉熵监督。该联合优化形式在变分下界（ELBO）上等价于最大化联合后验概率，赋予了隐表征坚实的语义判别能力，彻底解决了传统声学潜变量在下游理解任务中“失聪”的缺陷。

### 损失函数 / 训练策略
训练采用三阶段流水线优化策略。优化器统一选用 AdamW，初始学习率 $1 \times 10^{-4}$，指数衰减至底线 $1 \times 10^{-6}$：
- **Stage-I（500K steps）**：优化生成器总损失 $\mathcal{L}_{\text{I}} = 45.0 \mathcal{L}_{\text{spec}} + 1.0 \mathcal{L}_{\text{adv}}^{\text{G}} + 2.0 \mathcal{L}_{\text{fm}}$，建立无损连续声学空间。
- **Stage-II（50K steps）**：冻结编解码器，优化 $\mathcal{L}_{\text{II}} = \mathcal{L}_{\text{gen}} + 0.1 \mathcal{L}_{\text{KL}}$，仅迁移变分时序平滑度。
- **Stage-III（200K steps）**：全模型端到端微调，总目标函数为：
$$\mathcal{L}_{\text{III}} = \mathcal{L}_{\text{gen}} + 7.0 \mathcal{L}_{\text{KL}} + 1.0 \mathcal{L}_{\text{distill}}^{\text{WavLM}} + 1.0 \mathcal{L}_{\text{distill}}^{\text{x-vector}} + 1.0 \mathcal{L}_{\text{sup}}$$
下游统一 AR+DiT 模型训练时，在混合数据集上维持 TTS:ASR 比例为 5:1；TTS 侧采用带有条件隐藏状态的连续流匹配速度损失 $\mathcal{L}_{\text{FM}}$，ASR 侧采用标准交叉熵序列生成损失 $\mathcal{L}_{\text{understand}}$。

## 实验关键数据

### 主实验：波形重构保真度与统一双向任务能力验证

在 LibriSpeech test-other 上评测连续表征的信号级、语言级与副语言重构质量，HoliTok 在极低帧率（25 TPS, 7.5× 压缩比）下展现了极其稳健的高保真度：

| 表征模型 | 压缩比 (CR) | 标记率 (TPS) | NB/WB PESQ ↑ | STOI ↑ | 重构 WER(%) ↓ | 说话人相似度 (SPKSIM) ↑ | 情感相似度 (EMOSIM) ↑ | UTMOS ↑ |
|:---|:---:|:---:|:---:|:---:|:---:|:---:|:---:|:---:|
| 真实音频 (Ground Truth) | 1.00× | – | – | – | 3.91 | 1.000 | 1.000 | 3.75 |
| Mel Spectrogram | 2.00× | 86 | 4.15 / 4.05 | 0.988 | 3.96 | 0.957 | 0.988 | 3.75 |
| SemanticVAE | 2.73× | 40 | 3.99 / 3.80 | 0.969 | 4.15 | 0.963 | 0.993 | 3.76 |
| MingTok-Audio | 2.19× | 50 | **4.23 / 4.12** | **0.981** | 4.27 | 0.950 | 0.992 | 3.75 |
| Vanilla VAE | 7.50× | 25 | 3.18 / 2.65 | 0.925 | 5.41 | 0.859 | 0.988 | 3.75 |
| **HoliTok (本文)** | **7.50×** | **25** | 4.10 / 4.01 | 0.974 | **4.22** | **0.968** | **0.995** | 3.75 |

在严格的下游统一 AR+DiT 架构下同时评测 TTS 生成与 ASR 识别能力（共享骨干），验证表征空间在生成-理解共存下的泛化鲁棒性：

| 统一模型配置 | TTS: Seed-en WER(%) ↓ | TTS: Seed-en SIM ↑ | TTS: Seed-zh WER(%) ↓ | TTS: Seed-hard WER(%) ↓ | ASR: test-clean WER(%) ↓ | ASR: test-other WER(%) ↓ | ASR: AISHELL-1 WER(%) ↓ |
|:---|:---:|:---:|:---:|:---:|:---:|:---:|:---:|
| Semantic-VAE | 102.32 | 0.47 | 99.30 | 97.31 | 9.69 | 21.32 | 15.81 |
| MingTok-Audio | 51.06 | 0.42 | 18.17 | 50.35 | **4.62** | **9.06** | **5.01** |
| **HoliTok-Base** | 27.85 | 0.52 | 4.40 | 30.44 | 6.45 | 16.51 | 14.92 |
| **HoliTok-Unite** | **7.20** | **0.55** | **1.78** | **16.79** | 5.48 | 12.65 | 5.93 |
| *(TTS初值 + HoliTok-Unite)* | *3.64* | *0.59* | *1.13* | *12.53* | *5.32* | *13.12* | *7.17* |

### 消融实验：训练目标与下游适配模块对双向能力的影响

在统一 spoken language modeling 任务下对 HoliTok-Base 进行各目标剥离，并在 HoliTok-Unite 上验证语义模块解耦与冻结设置：

| 模型与消融设置 | Seed-en WER(%) ↓ | Seed-en SIM ↑ | Seed-zh WER(%) ↓ | Seed-hard WER(%) ↓ | ASR clean WER(%) ↓ | ASR other WER(%) ↓ | AISHELL-1 WER(%) ↓ |
|:---|:---:|:---:|:---:|:---:|:---:|:---:|:---:|
| **HoliTok-Base (Default)** | 27.85 | 0.52 | 4.40 | 30.44 | 6.45 | 16.51 | 14.92 |
| — 去除蒸馏 (w/o distill) | 22.80 | 0.51 | 3.65 | 19.89 | 6.27 | 16.04 | 15.23 |
| — 去除语言监督 (w/o supervise) | 110.05 | 0.39 | 97.56 | 96.81 | 6.44 | 16.59 | 16.63 |
| — 去除蒸馏与监督 (w/o both) | 103.14 | 0.37 | 98.11 | 97.24 | 6.12 | 16.00 | 14.99 |
| **HoliTok-Unite (Default)** | 7.20 | 0.55 | 1.78 | 16.79 | 5.48 | 12.65 | 5.93 |
| — 冻结因果语义编码器 | 8.46 | 0.56 | 1.86 | 15.60 | 6.44 | 15.92 | 7.42 |
| — DiT 专用初始化 | 3.64 | 0.59 | 1.13 | 12.53 | 5.32 | 13.12 | 7.17 |

### 关键发现
- **多任务语言监督是保持生成鲁棒性的定海神针**：消融数据显示，若去除 Stage-III 中的多任务语言模型监督（w/o supervise），TTS 性能出现灾难性崩溃（Seed-en WER 从 27.85% 暴增至 110.05%），说明跨模态自回归监督不仅赋予表征语义，更为潜变量空间提供了结构化流形支撑，防止连续扩散头迷失方向。
- **孤立语义蒸馏损害生成可学习性**：对比基线 Semantic-VAE 可以发现，在缺乏下游多任务协同约束时，直接强行让潜变量去拟合高层自监督特征（如纯 WavLM 蒸馏），会导致扩散流匹配模型难以捕捉细粒度声学梯度，在共享统一训练下合成完全失真（WER 高达 102.32%）。
- **统一训练面临严峻的负迁移挑战**：在单向 TTS 实验中（表 2），所有连续分词器均表现优异；然而一旦切换至共享参数的 ASR+TTS 统一环境，基线模型出现严重退化（MingTok-Audio 的 TTS WER 升至 51.06%）。HoliTok-Unite 凭借因果语义前置编码与连续潜变量联合微调，成功兼顾了 7.20% 的优异生成 WER 与 5.48% 的高精度 ASR 识别率。

## 亮点与洞察
- **渐进式保真迁移的数学与工程巧思**：巧妙利用确定性预训练（Stage-I）锚定高质量解码流形，随后在固定编解码器下仅微调变分瓶颈（Stage-II），从数学上通过 Lipschitz 连续性限制了潜变量偏移误差，彻底化解了传统高压缩比 VAE 先验崩塌与高频信息丢失的经典矛盾。
- **跨模态表征解耦的范式革新**：以往多模态语音模型多依赖“声学编码器做 TTS + 语义编码器做 ASR”的双轨拼接方案，HoliTok 证明了单一流形下仅需 25 Hz 的紧凑连续潜变量即可作为双向任务的通用媒介，显著降低了基础大模型的系统复杂度。
- **可复用的扩散表征预处理经验**：对于基于 DiT 的连续扩散生成模型，输入潜变量的正则化程度至关重要；弱正则无法约束生成轨迹，而单纯强正则又抹杀声学细节，HoliTok 的“先弱后强配合高阶蒸馏”策略为跨模态连续分词器（如视觉、触觉）提供了极佳的通用参考。

## 局限与展望
- **模态与域的通用性受限**：目前验证数据集高度聚焦于人类语音交互任务（TTS 与 ASR），尚未在更具开放性的环境声音（Sound Effects）以及富含复杂和声结构的通用音乐（Music）全模态生成与理解场景中完成系统性基准评测。
- **下游统一架构探索单一**：全文下游评测均建立在特定设计的 AR+DiT 架构之上，尚未探索纯自回归连续生成（如连续 Softmax/扩散结合）或完全非自回归（Full Non-autoregressive Masked/DiT）基础模型对该表征的适配广度。
- **潜在生成滥用风险**：由于 HoliTok 支持以极少上下文零样本克隆说话人声音并精准控制情感与副语言特征，存在被用于深度伪造（Deepfake）、电信语音欺诈及未经授权身份仿冒的社会安全隐患，亟需配套数字水印与防伪溯源机制。

## 相关工作与启发
- **vs Semantic-VAE (Niu et al., 2025)**：Semantic-VAE 侧重利用单一预训练自监督特征直接对齐 VAE 潜变量，但在下游统一生成-理解任务中生成可学习性严重退化（TTS WER 崩溃至 100%+）；HoliTok 引入渐进式训练与下游多任务语言监督，实现了高生成质量与判别语义的共存。
- **vs MingTok-Audio / Ming-UniAudio (Yan et al., 2025)**：MingTok 采用额外的固定语义模块弥补声学隐变量的不足，低层潜变量缺乏高层语义浸润，在双向统一建模时生成表现仍偏弱（TTS WER 51.06%）；HoliTok 直接重塑底层连续潜变量空间，并在 HoliTok-Unite 中实现了因果语义编码器与主干的端到端动态协同。
- **vs 离散音频编解码器 (WavTokenizer / CosyVoice / EnCodec)**：离散 Codec 依赖多码本残差量化，难以避免量化误差与复杂的延迟树展开；HoliTok 采用单流 25 Hz 纯连续向量，在信息压缩率达 7.5× 的前提下，更自然地契合连续扩散流匹配头的建模先验。

## 评分
- 新颖性: ⭐⭐⭐⭐☆ 提出面向统一生成-理解双向任务的连续语音分词概念，构建了三阶段隐式保真迁移与下游感知训练框架。
- 实验充分度: ⭐⭐⭐⭐⭐ 涵盖信号重建、零样本与可控 TTS、共享架构 ASR+TTS 统一多任务等完备对比，并附带扎实客观消融与主观 NMOS 盲测。
- 写作质量: ⭐⭐⭐⭐⭐ 理论推导清晰（给出了 Lipschitz 上界证明），系统架构图与消融叙述逻辑严谨且数据透明。
- 价值: ⭐⭐⭐⭐⭐ 为语音模态大模型从“离散多码本/异构双轨”走向“原生连续单一流形”提供了极具启发性的基础设施方案。

<!-- RELATED:START -->

<div class="related-papers" markdown="1">

## 相关论文

- [\[EMNLP 2026\] DuraS2ST: Chain-of-Thought and Reinforcement Learning for Duration-Aligned Speech-to-Speech Translation](duras2st_chain_of_thought_and_reinforcement_learning_for_duration_aligned__1525.md)

</div>

<!-- RELATED:END -->
