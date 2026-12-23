---
title: >-
  [论文解读] The Design Space of Tri-Modal Masked Diffusion Models
distinctions: [Spotlight]
description: >-
  [NeurIPS 2026][多模态VLM][掩码扩散模型] 从零预训练共享文本、图像与音频词表的离散掩码扩散模型，实证研究临界批大小、计算最优缩放和分模态采样。
tags:
  - "NeurIPS 2026"
  - "多模态VLM"
  - "掩码扩散模型"
  - "三模态预训练"
  - "SDE重参数化"
  - "多模态Scaling Law"
  - "反向掩码"
---

[![在线阅读](https://img.shields.io/badge/%E5%9C%A8%E7%BA%BF%E9%98%85%E8%AF%BB-papernotes.org-1f6feb?style=flat-square&logo=readthedocs&logoColor=white)](https://papernotes.org/NeurIPS2026/multimodal_vlm/the_design_space_of_tri-modal_masked_diffusion_models/)  
📖 在 [papernotes.org](https://papernotes.org/NeurIPS2026/multimodal_vlm/the_design_space_of_tri-modal_masked_diffusion_models/) 阅读本文：支持目录导航、公式/图表渲染与全站搜索。

# The Design Space of Tri-Modal Masked Diffusion Models

**会议**: NeurIPS 2026  
**arXiv**: [2602.21472](https://arxiv.org/abs/2602.21472)  
**OpenReview**: [https://openreview.net/forum?id=NBUCuy2uaq](https://openreview.net/forum?id=NBUCuy2uaq)  
**领域**: 多模态VLM  
**关键词**: 掩码扩散模型, 三模态预训练, SDE重参数化, 多模态Scaling Law, 反向掩码  
**网页版**: [https://papernotes.org/NeurIPS2026/multimodal_vlm/the_design_space_of_tri-modal_masked_diffusion_models/](https://papernotes.org/NeurIPS2026/multimodal_vlm/the_design_space_of_tri-modal_masked_diffusion_models/)  

## 一句话总结
本文从零预训练了统一的文本、图像与音频离散掩码扩散模型，在所测条件下用 SDE 重参数化放宽了物理批大小的选择，并量化了计算最优缩放与各模态的采样取舍。

## 研究背景与动机
自回归（AR）模型按固定顺序预测下一个词元，因此有直接的似然分解，也能用 KV 缓存高效流式解码。但在图像描述或语音识别中，已知条件和待生成的内容并不一定要遵循同一个左到右顺序。离散掩码扩散模型（MDM）把生成改写成填空：同一个双向模型可以读取每个空位两侧的可见内容，再逐轮填入更多词元。

以 LLaDA 为基础的 MMaDA 等工作展示了如何把预训练语言骨干扩展到图文任务，却不能直接回答从零训练时应如何在三类数据间分配预算，或如何把小模型上调好的优化器设置带到大模型。**本文的做法是用一套离散序列表示和一个双向骨干从零训练，再分别测量数据比例、模型规模、优化动态与推理设置的影响。**

## 方法详解

### 整体框架
统一词元序列把纯文本、图文对和音文对送进同一个双向 Transformer。训练时做掩码重建，用干净原词元监督被遮住的位置；推理时保留条件提示，用分模态迭代揭掩生成目标。SDE 重参数化用于更新训练权重，不是推理数据流的一环。

```mermaid
%%{init: {'flowchart': {'rankSpacing': 24, 'nodeSpacing': 28, 'padding': 6, 'wrappingWidth': 400}}}%%
flowchart TD
    A["纯文本 / 图文 / 音文"] --> B["统一词元序列"]
    B -->|训练| C["掩码重建"]
    C --> D["重建损失与参数更新"]
    B -->|推理| E["固定提示与遮住的目标"]
    D -.->|训练后共享权重| F["分模态迭代揭掩"]
    E --> F
    F -->|仍有掩码| F
    F --> G["文本 / 图像 / 音频"]
```

### 关键设计

**1. 统一词元序列：保留模态边界但共享预测头**

文本用 Tiktoken，$256\times256$ 图像用 SBER-MoVQGAN 编码为 1024 个词元，语音用 Higgs Audio Tokenizer v2 的 4 个码本。共享头在不重叠的模态子词表并集上预测；表 5 报告含特殊词元的总词表为 117,698。共享的是去噪骨干和预测头，并非三个专用词元化器。序列开头的任务词元标记样本类别（纯文本、图文、音文），不做掩码；模态段各有起止和掩码标记。纯文本拼接至目标长度，配对数据按需在文本段后补齐，补齐位置不进入注意力或损失。

**2. 掩码重建：借两侧可见词元恢复原内容**

训练为序列抽取噪声时间，按该时刻的累计掩码概率独立遮住可加噪位置；前向掩码是吸收态，不会自行恢复。双向 Transformer（RMSNorm、SwiGLU、RoPE、QK-norm）读取整条破损序列，在掩码位置预测原词元。默认线性掩码下，累计未遮盖概率为 $\bar\alpha_t=1-t$。附录 A 从吸收态后验推导 ELBO 的权重 $-\bar\alpha_t'/(1-\bar\alpha_t)$，在线性情形化为 $1/t$；这是调度相关的推导，不是任意掩码调度或训练归一化下每个词元损失等权的证明。

**3. 分模态迭代揭掩：不移动提示，只填目标空位**

以文生图为例，文本提示保持可见，图像段起初全是图像掩码。每轮只从目标模态子词表为还空着的位置提出候选，再按揭掩调度提交一部分；下一轮可以同时利用提示和本轮已提交的图像词元。全部揭掩后由图像词元化器解码。声学词元或文本也可用同一骨干填补。分类器自由引导（CFG）的无条件预测来自把文本提示全部遮住的另一遍前向计算。训练只用纯文本、图文、音文，§7.1 的结果不构成直接图像到音频或任意三模态组合的验证。

### 损失函数 / 训练策略

§3 报告的实际目标以掩码且非补齐位置的交叉熵均值为基础，乘 $1/t$，再加 z-loss 稳定 logits；Cut-Cross-Entropy 避免显式构造完整的大词表概率张量。反向掩码（anti-masking）是另测的训练变体：给同一样本配一份布尔互补掩码，两份视图合计覆盖所有可掩码位置，代价是每个独特样本做两次去噪计算。

**SDE 超参转移（§4–5.2）。** CompleteP 负责宽度和深度转移；AdamW 的 SDE 近似则用批大小与 token 预算共同重标优化器。设 $B$ 是真实全局批大小（序列数），$D$ 是 token 预算，令 $\kappa=(D^{\mathrm{base}}/D)^\gamma(B/B^{\mathrm{base}})$。学习率乘 $\sqrt{\kappa}$，两个动量系数取 $\kappa$ 次幂，AdamW 的 $\epsilon$ 除以 $\sqrt{\kappa}$。在预算固定时，大批量降低单步梯度噪声，也减少更新步数；重标旨在让离散更新接近同样的连续优化过程。

$B_{\mathrm{crit}}=D/(L S_{\mathrm{crit}})$，其中 $L$ 是序列长度，$S_{\mathrm{crit}}$ 是实测仍保持计算效率所需的最少更新步数。验证损失的近似平台出现在 $B\le B_{\mathrm{crit}}$，即步数在 $S_{\mathrm{crit}}$ 及以上的一侧；批再大则步数过少。固定 13B token 时，所测模型的临界步数近似不随模型大小变动；固定 320M 模型时，临界步数随预算亚线性增长，这两条都是经验观察。扩大预算时，$\gamma=0$ 把额外预算给虚拟步数，$\gamma=1$ 给虚拟批大小；余弦学习率实验的损失拟合给出 $\gamma^*\approx0.44$，不是跨调度的常数。

## 实验关键数据

### 主实验

原文图 15 汇报仅预训练的 3B 模型；其有 24 层、宽度 3072、24 个头，上下文长 3256，以每批 3072 条序列训练 100 万步。摘要报告 6.4T token；表 5 另报 3.4T 文本 token、1B 图像样本和 1B 音频样本，样本数不能与 token 数相加。下表为图 15 的原始分数，不是雷达图归一化值。

| 任务 / 基准 | 指标 | 3B 模型 |
|---|---|---:|
| 文生图 / CC12M | FID-Inception / FID-DINOv2（↓） | 10.06 / 107.61 |
| 视觉组合 / GenEval | 总分 / 单物体 / 位置（%，↑） | 48.89 / 93.12 / 11.50 |
| 语言 / LM Harness | MMLU / ARC-Easy（norm）/ HellaSwag（norm）（%，↑） | 41.57 / 72.52 / 65.88 |
| 文生语音 / LibriSpeech-PC | FAD / WER（↓） | 0.368 / 0.164 |
| 文生语音 / LibriSpeech-PC | Audiobox Production Quality（↑） | 6.01 |

FID 和 FAD 是生成与参考样本的特征分布距离；两个 FID 使用不同特征提取器，绝对值不直接互比。GenEval 的单物体与位置得分差距说明，能合成物体并不意味着能摆对相对位置。WER 0.164 即 16.4%；TTS 使用真实文本提示和时长，不衡量时长预测。原文 1.3B 多模态和 7B 纯文本数值来自独立消融，不是 3B 的预算、架构匹配基线。

### 消融实验

**反向掩码：1.3B 三模态模型，50 个独特 token／参数（原文表 1）**

| 训练策略 | 图像 Train FID-Inception ↓ | 图像 CC12M FID-Inception ↓ | 图像 Train FID-DINOv2 ↓ | 图像 CC12M FID-DINOv2 ↓ | 音频 Train FAD ↓ | 音频 LibriSpeech FAD ↓ |
|---|---:|---:|---:|---:|---:|---:|
| 标准掩码，2 轮 | 18.69 | 26.77 | 306.19 | 395.73 | 0.24 | 0.79 |
| 互补掩码，1 轮 | 17.81 | 21.04 | 302.61 | 361.00 | 0.22 | 0.55 |

两组看同一批独特数据：标准组分两轮处理，互补组在一轮中成对处理，因而对齐计算预算。LibriSpeech FAD 相对下降约 30%，这是生成指标，不是直接测得的梯度方差降幅。

**反向掩码：7B 纯文本模型，100 个独特 token／参数（原文表 2 节选，均值 ± 标准差，%）**

| 训练策略 | MMLU ↑ | ARC-Challenge ↑ | HellaSwag ↑ | BBH ↑ | WinoGrande ↑ | TruthfulQA ↑ |
|---|---:|---:|---:|---:|---:|---:|
| 标准掩码，2 轮 | 30.20 ± 0.39 | 31.66 ± 1.36 | 52.20 ± 0.50 | 21.52 ± 0.46 | 52.01 ± 1.40 | 43.12 ± 1.45 |
| 互补掩码，1 轮 | 32.86 ± 0.39 | 34.90 ± 1.39 | 55.15 ± 0.50 | 27.05 ± 0.50 | 54.06 ± 1.40 | 36.97 ± 1.41 |

BBH 提升 5.53 个百分点，但 TruthfulQA 下降 6.15 个百分点。不能把多数任务改善解释为所有任务都受益，也不能外推到主实验的 3B 模型。

### 关键发现

- **混合比例（§7.2）**：320M 模型、13B token、15 组混合实验中，每类数据至少占 20%。固定某类权重后，在所测范围内重新分配其余两类权重，未观察到该类验证损失有明显变化。等比例是实验默认值，不是已证明的全规模最优解。
- **采样（§7.3）**：文生图单因素扫描以 CFG 6.0、温度 1.0、top-p 1.0、1024 步为起点；TTS 用 3.0、1.2、0.9、1000 步。TTS 从每个数据集抽 10,000 个样本后保留不超过 30 秒的样本，训练集评估样本约保留 70%，LibriSpeech-PC 约 99%。加强 CFG 往往降低 WER 却升高 FAD，不存在一个对所有指标都最好的值。
- **训练噪声调度（附录 F）**：另用 1B 模型分别训练四种调度，各 100k 步；多项式调度在这组图像和音频实验中表现最好。图像（1024 步）与语音（512 步）的较优 CFG 区间分别为 7–9 和 1–3，不能把这组结果写成只替换 3B 模型推理调度的收益。

## 亮点与洞察

- **计算最优曲线（§5.3）**：262 次训练覆盖 24 档等算力预算（$5\times10^{18}$ 至 $10^{22}$ FLOPs，未计词元化器成本）。在不含嵌入的参数量 $N$ 上，带损失下限 $E$ 的 Kaplan 形式 $L(N,D)=E+(AN^{-a/b}+BD^{-1})^b$ 比加和形式拟合更好（$R^2=99.3\%$，平均相对误差 0.5%）。按论文拟合，$D^\star(N)\propto N^{0.84}$；单位参数的最优词元预算随规模下降，不代表同规模比 AR 更省数据。按论文图 3 的**总参数量**比较口径，3B 处作者估计约 480B token，仍高于 Chinchilla 的约 60B；与示范模型实际训练的 6.4T 不是同一概念。
- **分模块超参（附录 D）**：按模块类型与层深组合 AdamW 超参乘数，小规模搜索中达到同等验证损失所需的 token 数约为全局调参的 $1/1.81$。这是局部经验结果，不是适用于所有模型规模的证明。

## 局限与展望

- **推理成本**：高质量设置涉及数百次到约千次串行去噪；并行填空不等于少做模型前向，本文也未给出对等 AR 基线的端到端延迟比。
- **结论范围**：混合消融只覆盖一个模型／预算规模；缩放系数依赖数据混合、重复率和计算口径。不同扩散过程的 ELBO 不是同一个似然界，不能只比较拟合指数来判定哪个模型家族更好。

## 相关工作与启发
- **vs LLaDA / MMaDA**: LLaDA 专注于纯语言离散扩散，MMaDA 以 LLaDA 权重初始化图文模型；本文从零训练，并将语音纳入统一离散词表。
- **vs Continuous-Time MDM (Campbell et al. / Shi et al.)**: 连续时间掩码过程描述哪些位置被遮；训练中的 AdamW SDE 则近似描述参数更新。这两个连续过程用途不同。

## 评分
- 新颖性: ⭐⭐⭐⭐⭐ 首次提出真正统一的从零预训练三模态离散掩码扩散架构，并在理论上引入 SDE 消除最优批大小。
- 实验充分度: ⭐⭐⭐⭐⭐ 包含 262 次 Scaling Law 训练、跨模态系统性采样消融、批大小不变性验证与反向掩码评估。
- 写作质量: ⭐⭐⭐⭐⭐ 理论推导清晰严谨，从连续时间 CTMC、ELBO 加权到 SDE 离散化分析层层递进。
- 价值: ⭐⭐⭐⭐⭐ 为探索非自回归多模态基础模型设计空间提供了奠基性的基准方案与开源缩放范式。

<!-- RELATED:START -->

<div class="related-papers" markdown="1">

## 相关论文

- [\[ICLR 2026\] Lavida-O: Elastic Large Masked Diffusion Models for Unified Multimodal Understanding and Generation](../../ICLR2026/multimodal_vlm/lavida-o_elastic_large_masked_diffusion_models_for_unified_multimodal_understand.md)
- [\[NeurIPS 2026\] ES-Merging: Biological MLLM Merging via Embedding Space Signals](https://papernotes.org/NeurIPS2026/multimodal_vlm/es_merging_biological_mllm_merging_via_embedding_space_signals/)
- [\[ECCV 2026\] DriveFine: Refining-Augmented Masked Diffusion VLA for Accurate and Robust Driving](https://papernotes.org/ECCV2026/multimodal_vlm/drivefine_refining-augmented_masked_diffusion_vla_for_accurate_and_robust_drivin/)
- [\[NeurIPS 2026\] Visual-Redundancy-Controlled Parallel Decoding for Diffusion-Based Multimodal Large Language Models](https://papernotes.org/NeurIPS2026/multimodal_vlm/visual-redundancy-controlled_parallel_decoding_for_diffusion-based_multimodal_la/)
- [\[NeurIPS 2026\] Unlocking Fine-Grained Perception in CLIP via Structurally-Aware Latent Masked Modeling](https://papernotes.org/NeurIPS2026/multimodal_vlm/unlocking_fine-grained_perception_in_clip_via_structural/)

</div>

<!-- RELATED:END -->
