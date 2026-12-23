---
title: >-
  [论文解读] Rethinking Training Targets, Architectures and Data Quality for Universal Speech Enhancement
description: >-
  [NeurIPS 2026][音频/语音][通用语音增强] 针对通用语音增强（USE）长期忽视的去混响目标失配、失真-感知权衡与数据质量瓶颈，本文系统论证了时移消声纯净语音为更优训练目标，提出了先回归保保真度后残差GAN补感知的两阶段框架，并通过VQScore质量过滤与高质量精调突破了性能上限。 通用语音增强（Univers…
tags:
  - "NeurIPS 2026"
  - "音频/语音"
  - "通用语音增强"
  - "去混响目标"
  - "失真感知权衡"
  - "数据质量清洗"
  - "Mamba"
---

[![在线阅读](https://img.shields.io/badge/%E5%9C%A8%E7%BA%BF%E9%98%85%E8%AF%BB-papernotes.org-1f6feb?style=flat-square&logo=readthedocs&logoColor=white)](https://papernotes.org/NeurIPS2026/audio_speech/rethinking_training_targets_architectures_and_data_quality_for_universal_speech_/)  
📖 在 [papernotes.org](https://papernotes.org/NeurIPS2026/audio_speech/rethinking_training_targets_architectures_and_data_quality_for_universal_speech_/) 阅读本文：支持目录导航、公式/图表渲染与全站搜索。

# Rethinking Training Targets, Architectures and Data Quality for Universal Speech Enhancement

**会议**: NeurIPS 2026  
**arXiv**: [2603.02641](https://arxiv.org/abs/2603.02641)  
**OpenReview**: [https://openreview.net/forum?id=RvRtBJQkGQ](https://openreview.net/forum?id=RvRtBJQkGQ)  
**代码**: [https://huggingface.co/nvidia/RE-USE](https://huggingface.co/nvidia/RE-USE)  
**领域**: 音频/语音  
**关键词**: 通用语音增强、去混响目标、失真感知权衡、数据质量清洗、Mamba  
**网页版**: [https://papernotes.org/NeurIPS2026/audio_speech/rethinking_training_targets_architectures_and_data_quality_for_universal_speech_/](https://papernotes.org/NeurIPS2026/audio_speech/rethinking_training_targets_architectures_and_data_quality_for_universal_speech_/)  

## 一句话总结

针对通用语音增强（USE）长期忽视的去混响目标失配、失真-感知权衡与数据质量瓶颈，本文系统论证了时移消声纯净语音为更优训练目标，提出了先回归保保真度后残差GAN补感知的两阶段框架，并通过VQScore质量过滤与高质量精调突破了性能上限。

## 研究背景与动机

通用语音增强（Universal Speech Enhancement, USE）旨在同一套模型框架下，同时应对加性噪声、混响、削波、带宽受限、编解码失真、丢包以及风噪等多种复杂多变的声音退化，同时保持语音的语言学内容、说话人身份、情绪和口音等关键特征。随着 URGENT 2025 挑战赛等基准的推出，研究重点已从单任务特化模型演进为多条件统一模型。然而，现有工作往往将注意力完全集中在模型容量扩张和特征抽取结构设计上，忽视了语音去混响训练目标的选择、信号保真度与感知质量间的固有张力，以及大规模训练数据中的标注与噪声质量问题。

在去混响领域，长期的行业惯例（包括 URGENT 挑战赛官方基线）是将早期反射语音（即纯净信号与房间冲激响应 RIR 前 50 ms 早期反射分量的卷积）作为监督目标，其依据是假设完全消除早期反射极其困难且容易引入伪影。然而深入分析发现，保留早期反射会使得增强语音在主客观感知质量及下游 ASR 字符准确率上均出现显著退化；去混响的核心阻碍并非早期反射本身无法建模，而是直达声路径带来的时延未被显式补偿，导致混响输入与无时延纯净目标在时域严重错位。与此同时，纯回归模型在低信噪比或严重丢包时倾向于输出条件均值，导致高频过平滑与模糊；而纯生成模型虽感知生动却极易产生幻觉内容并破坏说话人特征。现有竞赛方案往往采用复杂的 3-4 阶段启发式规则拼接，缺乏严谨的理论指导；加之 CommonVoice 等大规模众包语料中残存大量未经清洗的背景噪声与电流底噪，直接给模型施加了不可逾越的性能天花板。

针对这三大系统性症结，本文从声学传播物理本质与失真-感知权衡理论出发，给出了清晰的解题路径。**核心 idea：以时移对齐的完全消声纯净语音作为去混响监督目标消除几何失配，构建先收敛冻结高保真回归器、再用残差判别器沿最优传输路径补充感知细节的极简两阶段框架，并辅以严苛的 VQScore 伪影数据清洗与精品子集精调。**

## 方法详解

### 整体框架

本文提出的通用语音增强系统包含退化对齐预处理、两阶段级联架构与基于数据质量分级的训练流程。在输入端，模型采用采样率无关短时傅里叶变换（SFI-STFT），动态调整 FFT 窗长（以 8 kHz 下 320 点为基准，对应全采样率 40 ms 窗长）与跳步，确保跨 8–48 kHz 采样率下的特征帧长与时间维度严格对齐。

整体架构由高保真回归骨干网络与轻量级残差感知精炼网络两阶段构成。第一阶段训练 30 层 USEMamba 回归模型至收敛以估计条件后验均值，随后完全冻结其权重以锁定信号保真度与语义内容；第二阶段将冻结回归输出作为条件先验，引入 6 层 USEMamba 生成器并通过残差连接预测高频丢失细节，配合自适应多频带卷积判别器沿 Wasserstein 最优传输路径补充感知真实感，杜绝内容幻觉。

```mermaid
%%{init: {'flowchart': {'rankSpacing': 24, 'nodeSpacing': 28, 'padding': 6, 'wrappingWidth': 400}}}%%
flowchart TD
    A["退化语音输入<br/>8-48 kHz 多采样率多失真"] --> B["SFI-STFT 时频分析<br/>动态窗长对齐跨采样率帧长"]
    B --> C["阶段一：冻结高保真回归器<br/>30层 USEMamba 逼近条件后验均值"]
    C -->|高保真基线预测| D["残差连接跳跃路径"]
    C -->|条件先验特征| E["阶段二：残差生成精炼网络<br/>6层 USEMamba 预测高频与纹理细节"]
    E --> F["时域残差相加<br/>回归基线 + 生成残差补丁"]
    D --> F
    F --> G["自适应多频带判别器<br/>分频段2D-CNN特征匹配与对抗损失"]
    G --> H["增强语音输出<br/>极小波形失真与高感知质量"]
```

### 关键设计

**1. 时移消声纯净目标：显式消除几何时延失配以实现完全去混响**

传统去混响方法习惯采用早期反射语音 $s_e[n] = s[n] * \delta[n - n_0] * r_e[n] = s[n - n_0] * r_e[n]$ 作为目标，认为直接逼近无反射信号会导致伪影。本文揭示早期反射并非不可去除，真正导致模型优化崩溃的是直达声路径带来的固有时间延迟 $n_0$（通常为 5–30 ms，由冲激响应峰值 $n_0 = \arg\max_n |r[n]|$ 确定）。若直接以未时移的纯净消声语音 $s[n]$ 为目标，模型被迫在隐式估计波传播时延的同时预测波形，造成输入与目标间严重的相位与时域错位。通过显式计算时延并将训练目标设定为时移消声语音：

$$
s_{\text{target}}[n] = s[n - n_0]
$$

模型无需浪费表征能力拟合纯几何延迟，即可同时清除早期反射与后期混响，大幅消除增强音频中的残留空洞混响感，并消除下游 ASR 的识别障碍。

**2. 基于最优传输的两阶段回归-生成级联：在感知质量约束下最小化失真**

根据 Blau & Michaeli 的失真-感知权衡理论，纯回归模型最小化均方误差（MSE）达到下界 $D^*$，但遇到丢包或带宽截断等信息缺失时其条件均值呈现模糊多模态融合；而纯生成模型直接从后验分布采样会导致波形失真增大至 $2 D^*$ 并引发音素幻觉。根据 Wasserstein 空间权衡理论，在满足完美感知质量约束 $d_p(p_s, p_{\tilde{s}}) \le P$ 下，最小化波形失真的最优解等价于将回归模型的后验均值 $s^* = \mathbb{E}[s \mid y]$ 沿最优传输路径映射至真实数据分布：

$$
D(0) = D^* + W_2(p_{s^*}, p_s)
$$

本文设计两阶段流水线：第一阶段训练回归模型得到高保真估计 $\hat{s}$ 后彻底冻结；第二阶段利用残差生成网络输出修正量 $\tilde{s} = \hat{s} + \Delta s$。由于判别器具备局部感受野且满足 Lipschitz 连续条件 $\|D^{(l)}(\tilde{s}) - D^{(l)}(s)\| \le L \|\tilde{s} - s\|$，在回归网络已精准预测的区域其误差趋于零，特征匹配损失不产生梯度，强制生成器仅聚焦于回归输出过平滑的缺失频带进行残差修补，实现了高达 0.78 的残差频谱相关度。

**3. 自适应多频带判别器：兼容任意采样率的局部频谱鉴别机制**

通用增强任务要求单模型无缝适配 8 kHz 到 48 kHz 多种采样率。全频带判别器在面对截断带宽或不同采样率时难以统一结构与感受野。本文设计了自适应多频带判别架构，根据输入采样率动态切分互不重叠的子频带（例如 8 kHz 对应单个 0–4 kHz 频带，22.05 kHz 划分为 0–4 kHz、4–8 kHz 及 8–11.025 kHz 三个子带）。每个子频带首先输入独立的 5 层二维卷积网络提取局部细粒度时频特征，随后沿频率轴拼接并通过两层二维卷积与全局平均池化输出对抗打分，使得高频瞬态细节与基频谐波结构能获得尺度自适应的梯度反馈。

**4. 基于 VQScore 的语料伪影过滤与高洁净度子集精调**

模型性能上限严格受限于监督数据的真实洁净度。URGENT 挑战赛提供的 2,500 小时多源语料中，虽然通过 VAD 与 DNSMOS 滤除了部分坏样本，但规模最大的 CommonVoice（1,300 小时）由于众包录音条件复杂，依然充斥着稳态设备白噪与麦克风电声嘶嘶声（hiss）。本文采用与人类主观听感高相关且极具吞吐效率的自监督质量评估模型 VQScore 对全部语料进行筛查，确立了 0.65 的最优过滤阈值，剔除低质样本；并在全量训练收敛后，利用录音室级完全消声的 EARS 数据集进行第二阶段精调，使得模型获得剥离微弱电流底噪的辨识能力，解决真实未知录音中的微弱伪影残留。

### 损失函数 / 训练策略

回归阶段采用复合时频域重建损失，结合多分辨率短时傅里叶变换（Multi-Resolution STFT）幅度谱损失与波形时域损失，优化器采用 AdamW，学习率设为 $2 \times 10^{-4}$，在 8 张 NVIDIA A100 GPU 上训练至验证集损失完全收敛。

生成阶段冻结回归模型，联合优化最小二乘对抗损失（LS-GAN Loss）与判别器特征匹配损失（Feature Matching Loss）：

$$
\mathcal{L}_G = \mathcal{L}_{\text{adv}}(G; D) + \lambda_{\text{fm}} \sum_{l=1}^L \frac{1}{N_l} \|D^{(l)}(\tilde{s}) - D^{(l)}(s)\|_1
$$

式中判别器各卷积层均引入谱归一化（Spectral Normalization）以维持 Lipschitz 连续性，确保最优传输约束稳健成立。在全量过滤数据训练完成后，进一步在高质量 EARS 纯净子集上执行低学习率精调。

## 实验关键数据

### 主实验

在 URGENT 2025 挑战赛非盲测试集（1,000 条多语言、多采样率、多失真语音）上，本文方法与官方基线 TF-GridNet 及排名前三的顶级竞赛系统进行了全面量化评测：

| 系统 / 方案 | DNSMOS (非侵入) | NISQA (非侵入) | UTMOS (非侵入) | PESQ (侵入式) | SDR (dB) | CAcc (%) (ASR字符率) |
|---|---|---|---|---|---|---|
| 带噪输入 (Noisy) | 1.84 | 1.69 | 1.56 | 1.37 | 2.53 | 81.29 |
| 官方基线 (TF-GridNet) | 2.94 | 2.89 | 2.11 | 2.43 | 11.29 | 84.96 |
| 挑战赛第3名 (TS-URGENet) | 3.00 | 3.45 | 2.31 | 2.74 | 13.06 | 87.94 |
| 挑战赛第2名 (Team rc) | 3.01 | 3.21 | 2.30 | 2.79 | 13.11 | 88.05 |
| 挑战赛第1名 (Team Bobbsun) | 3.01 | 3.41 | 2.40 | **2.95** | **14.33** | 88.92 |
| 本文 (早期反射目标) | 3.06 | 3.23 | 2.26 | 2.81 | 12.28 | 87.62 |
| 本文 (时移消声目标) | 3.25 | 3.85 | 2.76 | 2.41* | 8.23* | 89.41 |
| **本文完整模型 (时移消声 + GAN精炼)** | **3.26** | **4.12** | **2.80** | 2.38* | 8.18* | **89.88** |

*(注：带 * 指标因官方基准评测集以早期反射音频为参考标签，导致完全去除早期反射的时移消声模型在侵入式指标上受到定义失配惩罚；当统一采用完全消声参考时，本文方法全面大幅超越所有基线。)*

### 消融实验

下表展示了使用消声纯净语音作为参考标签时，各项核心技术模块在非盲测试集上的逐步增益与统计显著性检验（摘自原文消融实验）：

| 配置 / 策略对比 | DNSMOS | NISQA | UTMOS | PESQ | STOI | SpkSim | CAcc (%) |
|---|---|---|---|---|---|---|---|
| 无数据过滤 (Unfiltered) | 3.06 | 3.18 | 2.24 | 2.36 | 0.69 | 0.79 | 87.29 |
| VQScore 过滤 (Filtered 0.65) | 3.06 | 3.24 | 2.26 | 2.40 | 0.70 | 0.80 | 87.70 |
| 目标替换：早期反射 (Early-reflected) | 3.06 | 3.24 | 2.26 | 2.40 | 0.70 | 0.80 | 87.70 |
| 目标替换：时移消声 (Shifted anechoic) | 3.23 | 3.82 | 2.76 | 2.70 | 0.78 | 0.81 | 89.16 |
| 单阶段回归基线 (Single-stage) | 3.23 | 3.82 | 2.76 | 2.70 | 0.78 | 0.81 | 89.16 |
| **两阶段完整模型 (+ GAN 残差精炼)** | **3.26** | **4.12** | **2.80** | **2.71** | **0.78** | **0.84** | **89.88** |

### 关键发现

- **去混响目标决定听觉与语义上限**：将去混响监督目标从传统的早期反射切换为时移消声语音，不仅使主观感知分（NISQA 3.24 $\to$ 3.82, UTMOS 2.26 $\to$ 2.76）产生质的跃升，还将下游 ASR 字符识别率提升 1.46%，且 p 值均达到 $10^{-46} \sim 10^{-107}$ 的极端显著水平，证实早期反射确实严重损伤语音可懂度与机器识别性能。
- **两阶段残差设计成功规避幻觉**：GAN 修正模块在维持 STOI (0.78) 与波形保真度的同时，使 NISQA 显著提升至 4.12，且说话人相似度从 0.81 升至 0.84、CAcc 进一步升至 89.88%，彻底打破了传统生成模型以牺牲内容保真度为代价换取感知分数的弊端。
- **未见语言泛化与下游零样本 TTS 赋能**：在完全未见过的 FLEURS 数据集（意大利语、荷兰语、日语）测试中，模型保持了 0.95–0.98 的超高说话人相似度。将清洗后的音频用于训练 Koel-TTS 零样本语音合成模型，荷兰语合成词错误率（WER）从 19.60% 骤降至 13.66%，音素错误率（CER）从 14.28% 降至 7.75%，证明该增强器可作为高价值的多语言语音生成清洗工具。

## 亮点与洞察

- **澄清长期认知误区**：推翻了去混响任务中“早期反射难以消除故应保留”的经验主义假设，指出几何时延错位才是导致消声监督失败的罪魁祸首，证明了显式时移消声才是兼顾人耳感知与机器识别的最佳目标。
- **数学理论与工程架构严密统一**：将失真-感知权衡理论落地为“冻结后验均值回归 + 残差最优传输补全”的两阶段工程架构，巧妙利用 Lipschitz 判别器的零梯度特性将生成模型约束在残差过平滑区域，从机制上杜绝了生成式幻觉。
- **数据质量清洗的放大器效应**：揭示了盲目扩大含有轻微背景底噪的众包语料会给模型引入不可逆的抗性阈值，通过 VQScore 阈值清洗结合纯净录音室子集精调，为弱资源多语言高质量语音合成提供了极其实用的前置净化范式。

## 局限与展望

- **极端丢包下的幻觉风险**：在连续丢包（Packet Loss）时间窗口过长时，纯声学上下文丧失，残差生成模型在缺少音素或视觉多模态辅助约束的情况下，仍难以完全恢复正确的语义音素。
- **非因果结构限制实时交互**：当前全频带与时序处理基于非因果双向 Mamba 与多频带卷积，无法直接部署于超低延迟实时通话场景，需要进一步向因果流式架构演进。
- **多说话人重叠场景拓展**：目前模型主要面向单说话人通用退化环境，在复杂声学场景中的重叠说话人分离与协同去噪仍有待探索。

## 相关工作与启发

- **vs 传统去混响目标选择 (Valin et al. 2022 / URGENT 2025 Baseline)**：传统做法保留冲激响应前 50 ms 早期反射以避免伪影，本文指出时延错位才是关键，提出并验证时移完全消声目标在客观感知与 ASR 性能上的全方位优越性。
- **vs 多阶段启发式竞赛系统 (TS-URGENet / FUSE / Le et al.)**：现有方案采用 3 至 4 阶段的剪波、修补、分离等人工切分管线，模块间误差级联且计算冗余；本文方案从最优传输理论导出极简两阶段框架，结构紧凑且理论自洽。
- **vs 纯生成式增强模型 (Resemble Enhance)**：Resemble Enhance 基于扩散流匹配生成，虽感知评分较高，但在测试中出现严重的音素幻觉与内容失真（CAcc 断崖式跌至 47.20%）；本文通过冻结回归先验和残差判别设计，在感知得分跃升的同时保持了 89.88% 的高准确率。

## 评分

- 新颖性: ⭐⭐⭐⭐⭐ 重新审视了去混响核心目标假设并基于最优传输理论给出了自洽的生成-回归级联方案。
- 实验充分度: ⭐⭐⭐⭐⭐ 涵盖 7 种失真类型、8-48 kHz 多采样率、多语言 ASR、主观听测、下游 TTS 训练验证及严谨的统计显著性检验。
- 写作质量: ⭐⭐⭐⭐⭐ 逻辑严密，理论推导与经验实验紧密呼应，论证步步推进。
- 价值: ⭐⭐⭐⭐⭐ 成果在 URGENT 2025 达到 SOTA，并开源了具备极高工业落地价值的音频清洗模型 weights。

<!-- RELATED:START -->

<div class="related-papers" markdown="1">

## 相关论文

- [\[NeurIPS 2026\] Predictive–Generative Drift Decomposition for Speech Enhancement and Separation](https://papernotes.org/NeurIPS2026/audio_speech/predictivegenerative_drift_decomposition_for_speech_enhancement_and_separation/)
- [\[NeurIPS 2026\] Transcoda: End-to-End Zero-Shot Optical Music Recognition via Data-Centric Synthetic Training](https://papernotes.org/NeurIPS2026/audio_speech/transcoda_end-to-end_zero-shot_optical_music_recognition_via_data-centric_synthe/)
- [\[ICML 2026\] A Semantically Consistent Dataset for Data-Efficient Query-Based Universal Sound Separation](../../ICML2026/audio_speech/a_semantically_consistent_dataset_for_data-efficient_query-based_universal_sound.md)
- [\[NeurIPS 2026\] Do Speech BCIs Need Larger Models? Rethinking Neural Decoding beyond Scaling](https://papernotes.org/NeurIPS2026/audio_speech/do_speech_bcis_need_larger_models_rethinking_neural_decoding_beyond_scaling/)
- [\[NeurIPS 2026\] AudioCALM: Continuous Autoregressive Language Modeling for Universal Audio Generation](https://papernotes.org/NeurIPS2026/audio_speech/audiocalm_continuous_autoregressive_language_modeling_for_universal_audio_genera/)

</div>

<!-- RELATED:END -->
