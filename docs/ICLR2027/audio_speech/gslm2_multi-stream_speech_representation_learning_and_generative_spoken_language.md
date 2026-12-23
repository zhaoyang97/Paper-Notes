---
title: >-
  [论文解读] GSLM2: Multi-Stream Speech Representation Learning and Generative Spoken Language Modeling
description: >-
  [ICLR 2027][音频/语音][口语语言建模] 本文提出面向无文本口语语言建模的 GSLM2 框架，通过带层级可微预测头与熵正则化的自监督编码器 SpidR 2.0 提取多抽象层级的离散语音单元，再由配备流特定头、深度 Transformer 生成头与转移级自蒸馏的多流口语语言模型联合建模，在最高 600 万小时语音和 65 亿参数规模下将口语模型与文本语言模型的数据效率差距缩小约两个数量级。
tags:
  - "ICLR 2027"
  - "音频/语音"
  - "口语语言建模"
  - "多流语音表征"
  - "自监督学习"
  - "可微分词"
  - "语音离散单元"
---

[![在线阅读](https://img.shields.io/badge/%E5%9C%A8%E7%BA%BF%E9%98%85%E8%AF%BB-papernotes.org-1f6feb?style=flat-square&logo=readthedocs&logoColor=white)](https://papernotes.org/ICLR2027/audio_speech/gslm2_multi-stream_speech_representation_learning_and_generative_spoken_language/)  
📖 在 [papernotes.org](https://papernotes.org/ICLR2027/audio_speech/gslm2_multi-stream_speech_representation_learning_and_generative_spoken_language/) 阅读本文：支持目录导航、公式/图表渲染与全站搜索。

# GSLM2: Multi-Stream Speech Representation Learning and Generative Spoken Language Modeling

**会议**: ICLR 2027  
**arXiv**: [2611.01143](https://arxiv.org/abs/2611.01143)  
**OpenReview**: [https://openreview.net/forum?id=y7pGlnqLdE](https://openreview.net/forum?id=y7pGlnqLdE)  
**代码**: [https://github.com/facebookresearch/gslm2](https://github.com/facebookresearch/gslm2)  
**领域**: 音频/语音  
**关键词**: 口语语言建模, 多流语音表征, 自监督学习, 可微分词, 语音离散单元  
**网页版**: [https://papernotes.org/ICLR2027/audio_speech/gslm2_multi-stream_speech_representation_learning_and_generative_spoken_language/](https://papernotes.org/ICLR2027/audio_speech/gslm2_multi-stream_speech_representation_learning_and_generative_spoken_language/)  

## 一句话总结
本文提出面向无文本口语语言建模的 GSLM2 框架，通过带层级可微预测头与熵正则化的自监督编码器 SpidR 2.0 提取多抽象层级的离散语音单元，再由配备流特定头、深度 Transformer 生成头与转移级自蒸馏的多流口语语言模型联合建模，在最高 600 万小时语音和 65 亿参数规模下将口语模型与文本语言模型的数据效率差距缩小约两个数量级。

## 研究背景与动机
生成式口语语言模型（GSLM）试图完全不依赖文字转写，直接从连续语音波形中通过离散语音单元学习语言结构。这条技术路线不仅能覆盖缺乏书面文字的语言，还能保留语音原生的音位变异等声学语言学特征。然而，无文本口语语言模型（SLM）在语言能力和数据扩展效率上仍大幅落后于文本语言模型：此前基于 HuBERT 或 SpidR 单元的 SLM 往往需要比文本 LM 多出约四个数量级的训练数据，才能达到相近的词汇、句法与语义水平。

以往研究多将这一差距归因于语音单元帧率过高、信息密度低，因此尝试用词级、音节级或潜空间分块单元压缩序列长度以拉长上下文。但单纯降低帧率并没有解决一个更深层的表征瓶颈：现有 SLM 几乎都默认沿用文本的“单流离散序列”范式，只从自监督语音编码器的某一个固定中间层做后处理 k-means 聚类取词。已有探针研究表明，语音编码器的浅层与深层分别承载互补的音素/词汇细节与高层句法/语义规律；把相互竞争的细粒度声学区分与高层语义抽象硬塞进单一单元流，既会丢失细节，又会拖累语言模型学习长程结构。

面对这一矛盾，本文不再寻找某个“一刀切”的最优单层单元，而是让语音表征与语言建模同时走向多层级协同。**核心 idea：在编码器预训练阶段用共享可微预测头与熵正则化同时诱导多个编码器层的稳定离散单元空间（SpidR 2.0），并在语言模型阶段通过跨流去重、共享时序骨干、流特定头转移自蒸馏与深度 Transformer 生成头，联合建模不同抽象层级的互补语音流（GSLM2）。**

## 方法详解

### 整体框架
GSLM2 由两阶段核心组件构成：前置的多层级自监督语音编码器 SpidR 2.0 与下游的多流口语语言模型（Multi-Stream SLM），在生成续写时再接独立的时长预测器与 HiFi-GAN 单元声码器将多流离散单元还原为 16 kHz 波形。整体流程先由 SpidR 2.0 对原始语音提取多个中间层的离散单元流并执行跨流去重，再把同一时间步各流的嵌入取均值送入共享时序 Transformer，最后分两条输出路径分别完成单元转移建模与跨流联合自回归生成。

```mermaid
%%{init: {'flowchart': {'rankSpacing': 24, 'nodeSpacing': 28, 'padding': 6, 'wrappingWidth': 400}}}%%
flowchart TD
    A["原始语音波形（16 kHz）"] --> B["层级可微分词<br/>第 5–12 层共享预测头<br/>师生自监督蒸馏"]
    B --> C["熵正则化稳定多层级码本<br/>教师端条件熵最小化 + 边际熵最大化"]
    C --> D["跨流去重与共享时序骨干<br/>取第 5–10 层单元并跨流去重<br/>流嵌入均值送入时序 Transformer"]
    D --> E["双输出头与转移级自蒸馏<br/>流特定头做转移自蒸馏与评分<br/>深度 Transformer 生成头自回归采样"]
    E -->|配对评分| F["词汇 / 句法 / 语义评测"]
    E -->|语音续写| G["时长预测 + 单元声码器合成波形"]
```

### 关键设计

**1. 层级可微分词：在编码器预训练中端到端诱导多层离散空间**

传统 HuBERT 依赖预训练结束后对单层连续特征做不可微的 k-means 聚类，而 DinoSR 与初代 SpidR 虽在教师端引入了 EMA 在线码本，但往往只在单个峰值层产出高质量单元，且离线 k-means 单元在下游 SLM 上仍常优于在线码本。SpidR 2.0 保留 12 层 Transformer 的师生自监督框架（学生输入掩码语音、教师处理无掩码语音并以学生参数的 EMA 更新），但在选定层集合 $\mathcal{K}=\{5,6,\dots,12\}$ 上彻底取消独立的在线码本，改为在每一层挂载一个由师生共享的轻量预测头（无仿射参数的层归一化 + 投影至 $C=256$ 维码表的线性层，且每个码字向量在正向传播时归一化到单位球面）。

教师特征经时间维实例归一化（IN）后与学生特征经过同一个预测头生成软码字分布，自监督损失为掩码帧上教师停止梯度目标与学生预测之间的交叉熵。由于交叉熵梯度直接回传穿过共享预测头，码字中心不仅覆盖潜在特征空间，还被显式优化为“在掩码上下文中易于被学生预测”。推理时直接对学生预测头取 argmax 即可提取多层离散单元，彻底省去后处理 k-means 且下游表现更优。

**2. 熵正则化稳定多层级码本：消除码本坍缩与跨种子方差**

直接把教师在线聚类替换成师生共享预测头会暴露两个平凡坍缩解：所有帧塌缩到单个码字，或输出趋近均匀的无信息分布。为此，SpidR 2.0 借鉴视觉自监督中的 ME-MAX 原则，在教师端的软分布上叠加条件熵最小化与边际熵最大化两项正则：

$$\mathcal{L}_{\mathsf{reg}} = \frac{1}{|\mathcal{K}|}\sum_{l\in\mathcal{K}}\Bigl[\mu\,\mathbb{E}_{t}\bigl[H_{c}(\mathbf{p}_{l,t})\bigr]-\lambda\,H_{c}\bigl(\mathbb{E}_{t}[\mathbf{p}_{l,t}]\bigr)\Bigr]$$

最小化条件熵迫使每一帧给出尖锐、确信的码字分配，最大化边际熵保证批次内码表被广泛利用。更重要的是，该正则只施加在教师分支分布上，梯度仅约束共享预测头的离散空间而不直接扰动编码器主干；训练时 $\mu$ 固定为 $0.1$，$\lambda$ 在前 2 万步保持 $0.1$ 以打开码表利用率，随后降至 $0.001$ 以压低比特率并拉长单元持续时间。配合预测头内归一化，SpidR 2.0 在第 5 至 12 层全部维持高区分度，且最佳层跨 8 个随机种子的 ABX 标准差比初代 SpidR 缩小约十倍。

**3. 跨流去重与共享时序骨干：对齐多抽象层级并控制序列长度**

从 SpidR 2.0 选取的 6 个层 $\mathcal{J}=\{5,6,\dots,10\}$ 提取 50 Hz 帧级单元后，如果各自独立去重会破坏流间时间对齐，若完全不去重则序列过长、充满重复帧。GSLM2 采用跨流去重：仅当所有选定流在当前帧都与上一帧完全相同时才删除该帧，只要任意一流发生跳变就保留完整的 6 流元组。这样保留下来的帧恰好是各流跳变点的并集（6 流配置下压缩比为 1.36），既缩短了序列，又维持了精确的跨流同步。

进入语言模型前，每个流通过独立的嵌入层映射到模型维度，在同一保留位置将 6 个流的嵌入求平均，送入共享的 OPT 风格解码器骨干（从 90M 扩展至 6.5B 参数）提取时序上下文表示。共享骨干因此能够同时吸收浅层的音素/词汇变化和深层的语义边界，而不会成倍拉长主干注意力序列。

**4. 双输出头与转移级自蒸馏：兼顾单流转移规律与跨流联合生成**

跨流去重引入了一个棘手副作用：当流 A 变化而流 B 未变化时，流 B 在多流序列里会出现连续重复单元，若直接用标准交叉熵训练多流预测，模型会把大量容量花在预测“重复上一帧”上，弱化对真实语言转移的敏感度。为此，GSLM2 在共享时序骨干之上并联两类输出头：一组轻量线性层构成的流特定头（仅依赖历史多流上下文并行预测各流下一单元），以及一个 6 层深度 Transformer（约 6M 参数，所有主干规模共用）构成的生成头。

生成头按各层比特率从低到高（即由粗到细）的固定顺序 $(10,5,6,9,8,7)$，基于共享时序上下文和当前位置已生成的前序流单元，自回归地分解预测完整多流元组，从而刻画同一时间步内的跨流依赖并支持语音续写采样（采样时在元组内部逐流退火温度以抑制噪声累积）。与此同时，为了把干净的单流转移规律迁移进复杂的多流上下文，训练时对每条样本随机抽取一个流做独立单流去重并送入同一共享骨干与对应流特定头，得到无重复干扰的单流预测分布，再在多流序列中该流发生真实跳变的对齐位置上，用 KL 散度把多流流特定头分布向停止梯度的单流分布对齐：

$$\mathcal{L}_{\mathsf{distill}} = \mathbb{E}_{l\sim\mathrm{Unif}(\mathcal{J})}\!\left[\frac{1}{\bar{U}_{l}}\sum_{u=1}^{\bar{U}_{l}}\mathrm{KL}\Bigl(\mathrm{sg}\bigl(p_{l}^{\mathsf{ss}}(\cdot\mid\bar{q}_{l,1},\ldots,\bar{q}_{l,u-1})\bigr)\,\|\,p_{l}^{\mathsf{ms}}\bigl(\cdot\mid\mathbf{q}_{1},\ldots,\mathbf{q}_{a_{l,u}-1}\bigr)\Bigr)\right]$$

配对语言学评测时，GSLM2 也使用流特定头仅在各流发生单元跳变的位置累计对数概率并跨流平均，与单流去重基线保持一致的事件粒度；而实际生成语音时则调用深度 Transformer 生成头自回归采样元组，再经多流条件 Conformer 时长预测器与 HiFi-GAN 声码器合成波形。

### 损失函数 / 训练策略
SpidR 2.0 编码器在 960 小时 LibriSpeech 上训练 40 万步（16 张 H200，全局批次 63 分钟音频，AdamW，峰值学习率 $2\times10^{-4}$，20 万步后冻结卷积特征提取器与教师编码器），总目标为 $\mathcal{L}_{\mathsf{enc}} = \mathcal{L}_{\mathsf{ssl}} + \mathcal{L}_{\mathsf{reg}}$。

多流 SLM 的总训练损失将单流交叉熵损失 $\mathcal{L}_{\mathsf{single}}$、转移级自蒸馏损失 $\mathcal{L}_{\mathsf{distill}}$ 与多流生成损失 $\mathcal{L}_{\mathsf{gen}}$ 线性加权组合：

$$\mathcal{L}_{\mathsf{slm}} = (1-\alpha)\bigl[(1-\beta)\mathcal{L}_{\mathsf{single}} + \beta\mathcal{L}_{\mathsf{distill}}\bigr] + \alpha\mathcal{L}_{\mathsf{gen}}$$

主实验中 $\alpha=0.1, \beta=0.1$。语言模型在 Libri-Light（600h/90M、6Kh/300M、60Kh/1.2B）与互联网英文对话语料（最高 6Mh/6.5B）上分别训练；作为上限参照的 Text LM 在对应转写文本上使用 4,096 词表 BPE 分词以同规模骨干训练。

## 实验关键数据

### 主实验
下表汇总了 Libri-Light 三个数据/参数规模下，单流 SpidR SLM、单流 SpidR 2.0 SLM、多流 GSLM2 与同规模文本上限（Text LM）在 ZeroSpeech'21（词汇 sWuggy、句法 sBLIMP）、StoryCloze（主题语义 tSC、对抗语义 sSC）以及 LongTail-Swap（WS/IS/AS）上的准确率（%，随机基线 50%）：

| 规模（数据 / 参数） | 模型 | sWuggy | sBLIMP | tSC | sSC | LT-WS | LT-IS | LT-AS |
|---|---|---|---|---|---|---|---|---|
| 600h / 90M | Text LM（上限） | 73.4 | 61.7 | 75.4 | 53.4 | 73.5 | 80.6 | 62.2 |
| 600h / 90M | SpidR SLM | 67.4 | 54.2 | 65.4 | 52.4 | 54.3 | 57.9 | 54.2 |
| 600h / 90M | SpidR 2.0 SLM | 69.2 | 57.7 | 68.1 | 52.7 | 58.0 | 63.5 | 55.0 |
| 600h / 90M | **GSLM2（本文）** | **71.5** | **59.8** | **74.1** | 52.0 | **62.4** | **68.2** | **59.1** |
| 6Kh / 300M | Text LM（上限） | 79.5 | 66.8 | 84.8 | 52.2 | 80.1 | 90.9 | 79.1 |
| 6Kh / 300M | SpidR SLM | 71.1 | 59.3 | 71.4 | 50.7 | 62.0 | 63.0 | 58.5 |
| 6Kh / 300M | SpidR 2.0 SLM | 73.9 | 65.1 | 74.7 | 52.2 | 67.5 | 69.0 | 64.9 |
| 6Kh / 300M | **GSLM2（本文）** | **76.3** | **67.2** | **78.9** | **52.5** | **75.6** | **75.5** | **69.8** |
| 60Kh / 1.2B | Text LM（上限） | 83.8 | 71.5 | 89.2 | 54.6 | 87.3 | 94.2 | 85.4 |
| 60Kh / 1.2B | SpidR SLM | 73.9 | 62.4 | 75.1 | 52.8 | 66.4 | 65.5 | 60.7 |
| 60Kh / 1.2B | SpidR 2.0 SLM | 76.7 | 69.6 | 81.0 | 56.2 | 74.8 | 72.5 | 66.6 |
| 60Kh / 1.2B | **GSLM2（本文）** | **79.3** | **71.8** | **84.5** | **57.6** | **79.5** | **78.5** | **69.9** |

在跨系统对比中，纯语音训练的 GSLM2 在 1.2B/60Kh 时即全面超越 7B/7Mh 的纯语音 Moshi（sWuggy 79.3 vs. 74.8，sBLIMP 71.8 vs. 59.9，tSC 84.5 vs. 80.9，sSC 57.6 vs. 56.9）；扩展到 6.5B/6Mh 对话语音后，GSLM2 达到 **sWuggy 80.7 / sBLIMP 72.9 / tSC 90.5 / sSC 63.2**，不仅刷新纯语音记录，也全面超越依赖文本初始化或图文联合训练的 Moshi（72.6 / 58.8 / 83.0 / 60.8）、SpiRit-LM（69.0 / 58.3 / 82.9 / 61.0）与 Align-SLM（77.9 / 62.3 / 86.8 / 61.1）。在语音续写评测中（60Kh / 1.2B，校准温度下），GSLM2 的 ASR-PPL 从 SpidR SLM 的 259.4 降至 **189.1**（接近 Text LM 的 172.7），LLM 裁判得分（LLMJ）达 **3.05**，高于 SpidR 2.0 SLM（2.89）与 Text LM（2.87）。

### 消融实验
下表展示 GSLM2（Libri-Light 6Kh / 300M）关键训练目标与控制变量消融，以及 SpidR 2.0 编码器（跨 8 个随机种子）的累积改进结果：

| 配置（GSLM2 6Kh / 300M） | sWuggy | sBLIMP | tSC | 说明 |
|---|---|---|---|---|
| GSLM2 完整模型（A0，第 5–10 层） | 76.3 | 67.2 | 78.9 | 完整双头 + 自蒸馏 + 多层流 |
| 去掉自蒸馏（$\mathcal{L}_{\mathsf{distill}}\to\mathcal{L}_{\mathsf{ce}}$，A1） | 68.5 | 57.3 | 70.1 | 三项分别暴跌 7.8 / 9.9 / 8.8 点 |
| 再去掉单流损失（$\beta=0$，A2） | 67.9 | 55.8 | 65.4 | 语义 tSC 再掉 4.7 点 |
| 上下文长度与批次减半（A3） | 75.7 | 66.8 | 78.3 | 训练 FLOPs 省 10%，性能仅降 0.4–0.6 点 |
| 单流 SpidR 2.0 SLM（第 7 层，A4） | 73.9 | 65.1 | 74.7 | 匹配 GSLM2 FLOPs（A5）亦无提升（73.3/64.5/75.1） |
| 6 流重复第 7 层控制组 | 73.7 | 65.3 | 74.4 | 仅靠多头集成无法复现增益 |
| 6 流同层随机采样控制组 | 69.9 | 61.0 | 68.4 | 匹配去重率下的随机分词反而掉点 |

| 编码器累积消融（8 种子均值 ± 标准差） | 最佳层 ABX (↓) | 最佳层 MAP (↑) | 下游单流 SLM 均值 (↑) | 说明 |
|---|---|---|---|---|
| SpidR（复现基线） | 5.16 ± 1.37 | 58.3 ± 2.5 | 63.9 ± 0.6 | 深层方差极大，第 10 层 ABX 达 10.90 |
| + 共享预测头 | 4.82 ± 0.57 | 61.3 ± 3.4 | 58.3 ± 0.7 | 无正则时离散码本发生坍缩，下游掉点 |
| + 熵正则化（Eq. 3） | 4.12 ± 0.34 | 68.0 ± 1.6 | 66.7 ± 0.9 | 全面超越 SpidR，码本稳定且比特率下降 |
| + 预测头归一化与单位球权重 | 3.58 ± 0.31 | 72.3 ± 0.3 | 69.1 ± 0.7 | MAP 方差降为 1/5，表征质量大幅提升 |
| + 降低学习率至 $2\times10^{-4}$（SpidR 2.0） | **2.88 ± 0.12** | 69.2 ± 0.3 | **70.1 ± 0.7** | 码本更紧凑，ABX 与下游 SLM 达最优 |

### 关键发现
- **两种改进对扩展规律（Scaling Law）的作用机制截然不同**：在对话语音 600h 到 6Mh 的对数误差幂律拟合 $\mathrm{error}=a N^{-\gamma}$ 中，平均指标指数 $\gamma$ 从 SpidR SLM 的 0.040 升至 SpidR 2.0 SLM 的 0.055、再到 GSLM2 的 0.060（Text LM 为 0.073）。其中升级到 SpidR 2.0 贡献了 $+0.016$ 的斜率提升（随数据规模扩大收益递增），而多流建模贡献了近乎恒定的乘法级误差下降（斜率 $+0.005$），两者叠加将达到文本 LM 同等性能所需的数据倍数从约 4 个数量级压缩至约 2 个数量级。
- **转移级自蒸馏是多流架构生效的命脉**：一旦将自蒸馏替换为同等跳变位置上的硬标签交叉熵（A1），三项主指标骤降 7.8–9.9 个百分点，甚至低于单流基线；这说明单流软分布传递的“干净转移结构”对压制多流重复上下文的干扰至关重要。
- **收益真正来自跨层互补而非多头集成**：把第 7 层复制到 6 个流（73.7 / 65.3 / 74.4）或从第 7 层分布独立采样 6 次（69.9 / 61.0 / 68.4）都无法达到多层的 76.3 / 67.2 / 78.9。编码器层探针同样印证了分工：SpidR 2.0 浅层在 sWuggy / sBLIMP 上更强，深层在 tSC 语义任务上更强，且第 7 层学得的 128 个有效码字在离散 ABX（5.56 vs. 6.75）和全部三项 SLM 指标上均优于在同一表征上用全量 960h 数据拟合的 k-means。
- **跨语言与复杂声学环境泛化良好但受噪声影响**：在 VoxPopuli 6Kh 的英、法、德三语实验上，GSLM2 同样稳定优于 SpidR 2.0 SLM 与 SpidR SLM；但相比干净的 Libri-Light，声学异质性更高的英文 VoxPopuli 上 GSLM2 与 Text LM 在 sWuggy / sBLIMP 上的差距明显拉大，而在语义 tSC 上差距变化不大。

## 亮点与洞察
- **用视觉自监督范式重构语音离散化**：将共享预测头、单位球面归一化与教师端 ME-MAX 熵正则引入语音编码器预训练，既免去了两阶段 k-means，又把以往只能单层可用的离散码本扩展成第 5–12 层全段高区分度、跨种子标准差降低 10 倍的稳定多层词表。
- **多流建模从“声学残差重建”转向“多层语义协同”**：过去 Moshi、AudioLM 等多码本架构几乎都围绕“第 1 层语义 + 后几层声学残差”的编解码折中展开，本文首次系统验证了将编码器不同深度的平行抽象层作为多流输入，能够在纯语音语言建模上带来跨规模的稳定增益。
- **单流到多流的转移级自蒸馏技巧可迁移**：任何涉及多路时间对齐流、且跨流去重后局部流存在持续重复的序列建模任务（如多传感器、多粒度视频/动作 token 建模），都可复用“单流独立去重提供软转移教师 + 多流在跳变对齐位做 KL 蒸馏”的范式来兼顾对齐效率与转移敏感度。

## 局限与展望
- **未显式建模韵律与说话人等声学属性**：模型聚焦语言学与音素内容，缺乏对语调、情感、说话人身份等副语言特征的显式保留，在高质量语音重合成和富有表现力的实时对话场景中仍需与声学流或扩散解码器结合。
- **训练与推理算力开销上升**：在 1.2B/60Kh 规模下，GSLM2 训练 FLOPs（$2.39\times10^{21}$）约为单流 SpidR 2.0 SLM（$7.72\times10^{20}$）的 3.1 倍，每秒音频推理 FLOPs 约为 2.6 倍；后续可通过动态跳帧、流间稀疏路由或更紧凑的跨流压缩降低成本。
- **长尾罕见词与句法细粒度仍落后于文本 LM**：在 LongTail-Swap（尤其是词形屈折 IS 与一致关系 AS）上，即便到 60Kh/1.2B 规模 GSLM2 仍与 Text LM 存在超过 15 个百分点的差距，且评测依赖合成刺激与 ASR 转写间接指标，未来需要在真实开放域口语对话与原生端到端评测上进一步验证。

## 相关工作与启发
- **vs SpidR / DinoSR**：两者在教师端维护独立的 EMA 在线聚类码本，通常仅在单一编码器层取得最优离散单元且深层跨种子波动大；本文 SpidR 2.0 改用师生共享的单位球可微预测头加教师端 ME-MAX 熵正则，实现多层持续高质且免后处理 k-means。
- **vs Moshi / AudioLM**：Moshi 与 AudioLM 同样使用“时序 Transformer + 深度 Transformer”的双层因子分解，但其多码本服务于语义与残差声学重建的分层编解码；本文将其改造为编码器多抽象层级的平行语义流，并引入流特定头与转移级自蒸馏，用 1.2B 参数和 60Kh 数据在语言学评测上超越了 7B/7Mh 的纯语音 Moshi。
- **vs SyllableLM / ZeroSyl / LST**：这类工作通过将单元粗化为音节或潜空间分块来压缩单流序列长度，但容易在粗化中损失细粒度音素与词汇区分；本文保留多层级并行流并通过跨流去重平衡序列长度，在不牺牲 sWuggy / sBLIMP 的前提下大幅提升了 tSC 语义能力。

## 评分
- 新颖性: ⭐⭐⭐⭐⭐ 精准抓住无文本口语建模的“单层单流”表征瓶颈，SpidR 2.0 的多层可微分词与转移级自蒸馏多流 SLM 环环相扣。
- 实验充分度: ⭐⭐⭐⭐⭐ 从 90M/600h 到 6.5B/6Mh 完整覆盖朗读、对话与三语场景，配合 8 种子方差统计、幂律拟合与严格控制变量消融。
- 写作质量: ⭐⭐⭐⭐⭐ 主文逻辑凝练、附录剖析极为详尽，对局限性、算力开销和评测偏差的讨论坦诚客观。
- 价值: ⭐⭐⭐⭐⭐ 开源代码与模型权重，将纯语音 LM 与文本 LM 的数据效率差距缩小约两个数量级，为原生语音大模型提供了扎实的表征与建模范式。

<!-- RELATED:START -->

<div class="related-papers" markdown="1">

## 相关论文

- [\[ICLR 2027\] AudioFM: Towards General Purpose Audio Representation Learning](audiofm_towards_general_purpose_audio_representation_learning.md)
- [\[ICML 2025\] NTPP: Generative Speech Language Modeling for Dual-Channel Spoken Dialogue via Next-Token-Pair Prediction](../../ICML2025/audio_speech/ntpp_generative_speech_language_modeling_for_dual-channel_spoken_dialogue_via_ne.md)
- [\[ACL 2026\] Privacy-preserving Prosody Representation Learning](../../ACL2026/audio_speech/privacy-preserving_prosody_representation_learning.md)
- [\[ICLR 2026\] TASTE: Text-Aligned Speech Tokenization and Embedding for Spoken Language Modeling](../../ICLR2026/audio_speech/taste_text-aligned_speech_tokenization_and_embedding_for_spoken_language_modelin.md)
- [\[CVPR 2026\] SAVE: Speech-Aware Video Representation Learning for Video-Text Retrieval](../../CVPR2026/audio_speech/save_speech-aware_video_representation_learning_for_video-text_retrieval.md)

</div>

<!-- RELATED:END -->
