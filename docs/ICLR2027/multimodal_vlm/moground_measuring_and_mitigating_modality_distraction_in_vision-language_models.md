---
title: >-
  [论文解读] MoGround: Measuring and Mitigating Modality Distraction in Vision-Language Models
description: >-
  [ICLR 2027][多模态VLM][模态干扰] 本文发布跨四类视觉领域的单模态可答性验证数据集 MoGround，首次精准隔离并度量了视觉语言模型（VLM）的“模态干扰”现象，发现更易受干扰的模态由模型自身在该模态上的锚定强度决定（$r=-0.90$），并基于任务算术式的权重空间鲁棒向量将七个开源 VLM 的视觉模态干扰降低 29%–51%，且通用多模态能力平均仅损失 0.1 个百分点。
tags:
  - "ICLR 2027"
  - "多模态VLM"
  - "模态干扰"
  - "模态锚定"
  - "视觉语言模型"
  - "权重空间鲁棒向量"
  - "多模态基准"
---

[![在线阅读](https://img.shields.io/badge/%E5%9C%A8%E7%BA%BF%E9%98%85%E8%AF%BB-papernotes.org-1f6feb?style=flat-square&logo=readthedocs&logoColor=white)](https://papernotes.org/ICLR2027/multimodal_vlm/moground_measuring_and_mitigating_modality_distraction_in_vision-language_models/)  
📖 在 [papernotes.org](https://papernotes.org/ICLR2027/multimodal_vlm/moground_measuring_and_mitigating_modality_distraction_in_vision-language_models/) 阅读本文：支持目录导航、公式/图表渲染与全站搜索。

# MoGround: Measuring and Mitigating Modality Distraction in Vision-Language Models

**会议**: ICLR 2027  
**arXiv**: [2609.33431](https://arxiv.org/abs/2609.33431)  
**OpenReview**: [https://openreview.net/forum?id=aTR4IGyJOr](https://openreview.net/forum?id=aTR4IGyJOr)  
**代码**: [https://github.com/LuckerZOfficiaL/Modality-Distraction](https://github.com/LuckerZOfficiaL/Modality-Distraction)  
**领域**: 多模态 VLM  
**关键词**: 模态干扰, 模态锚定, 视觉语言模型, 权重空间鲁棒向量, 多模态基准  
**网页版**: [https://papernotes.org/ICLR2027/multimodal_vlm/moground_measuring_and_mitigating_modality_distraction_in_vision-language_models/](https://papernotes.org/ICLR2027/multimodal_vlm/moground_measuring_and_mitigating_modality_distraction_in_vision-language_models/)  

## 一句话总结
本文发布跨四类视觉领域的单模态可答性验证数据集 MoGround，首次精准隔离并度量了视觉语言模型（VLM）的“模态干扰”现象，发现更易受干扰的模态由模型自身在该模态上的锚定强度决定（$r=-0.90$），并基于任务算术式的权重空间鲁棒向量将七个开源 VLM 的视觉模态干扰降低 29%–51%，且通用多模态能力平均仅损失 0.1 个百分点。

## 研究背景与动机
视觉语言模型（VLM）常被认为过度依赖语言先验，即使图像本身携带充分信息，也会被文本牵着走。本文把一种严格的可靠性退化定义为**模态干扰（modality distraction）**：模型仅凭单一模态已经能答对问题，但一旦附加上来自另一模态的无关上下文，就会翻车改选错误答案。然而，学术界对干扰方向存在明显分歧：一部分研究（如 Deng et al., 2025；Liu et al., 2026）认为干扰是非对称的，即无关文本严重破坏视觉问答而无关图像几乎不影响文本问答；另一部分研究（如 Cai et al., 2025）则将其视为双向对称现象。

这种分歧之所以长期无解，根本原因在于现有评测基准既集中于自然照片，又很少逐条验证“答案是否严格只存在于单一模态”。如果不做单模态可答性检验，就无法区分“模型忽视了图像”与“图像本来就不含答案”，也容易把显式跨模态冲突下的模态偏好（modality preference）和无关上下文引发的干扰混为一谈。同时，直接比较 V+T 与单模态的总体准确率还会把“无关上下文修好了原本答错的题”和“弄坏了原本答对的题”混在一起，掩盖真实的干扰机制，也难以支撑针对性的训练期缓解。

针对这一空白，本文从数据构造源头确立“逐条单模态可答性保证”原则，联合双 Oracle 三条件过滤与人工审计构建多领域诊断数据集 MoGround，再以条件翻转率隔离模态干扰并剖析其决定因素与层内发生位置，最终利用验证集天然区分相关/无关上下文的特性训练可调强度的权重空间鲁棒向量。**核心 idea：通过逐条验证“答案仅存于单一模态”的数据管线精准隔离 VLM 的模态干扰，揭示干扰率与模态锚定强度呈强负线性关系且在中后层突变，并借助带对抗描述与 KL 锚定的 LoRA 权重空间鲁棒向量在零推理开销下大幅抑制干扰。**

## 方法详解

### 整体框架
MoGround 的整套方法由“数据构建与验证 → 模态干扰度量与机理诊断 → 权重空间鲁棒向量缓解”三段闭环构成。首先，从自然照片（DCI）、统计图表（VisText）、艺术画作（SemArt）与医学影像（ROCO）四个视觉差异显著的数据源出发，经双阶段“生成—三条件验证”构建核心池 MoGround-Base（3,418 题），并辅以人工撰写诱导描述的困难子集 MoGround-Human（125 题）以及来自 A-OKVQA 与 RACE-High、经 CC3M 检索与 LLM 审计的双向非饱和池 MoGround-Retrieved（4,757 题）。接着，在图像单模态（$V$）、文本单模态（$T$）和图文联合（$VT$）三种条件下，仅在模型于正确模态独自答对的题目子集上计算条件翻转率，进而通过锚定强度回归、答案边际（answer margin）分析和 Logit Lens 轨迹定位干扰成因与提交层。最后，仅在 MoGround-Base 训练集上对语言模型注意力投影微调 LoRA 适配器，并将低秩更新合并为可按标量强度 $w$ 缩放的鲁棒向量 $\Delta$，一次性融入基础模型权重中完成无额外推理成本的部署。

```mermaid
%%{init: {'flowchart': {'rankSpacing': 24, 'nodeSpacing': 28, 'padding': 6, 'wrappingWidth': 400}}}%%
flowchart TD
    A["四类多域图文源 + 现有VQA/阅读理解<br/>DCI / VisText / SemArt / ROCO / A-OKVQA / RACE-High"] --> B["单模态可答性验证数据管线<br/>三条件过滤 + 交叉Oracle/人工审计 + 检索池构建"]
    B --> C["条件翻转率与锚定强度诊断<br/>仅在单模态答对子集度量 V/T-Distr 与非对称性"]
    C --> D["答案边际与中后层突变追踪<br/>预见翻转风险 + Logit Lens 定位提交层"]
    B -->|MoGround-Base 训练集| E["权重空间鲁棒向量缓解<br/>对抗描述 + 文本双倍权重与 KL 锚定 + w 缩放合并"]
    E --> F["合并后 VLM<br/>零额外推理开销部署"]
```

### 关键设计

**1. 单模态可答性验证数据管线：确保每道题的答案严格只存在于单一模态**

现有模态偏置基准要么默认问题依赖图像，要么直接拼接无关文本而不检验是否泄露或矛盾，导致准确率下降无法归因于纯粹干扰。为此，MoGround-Base 采用“生成—验证”两阶段流水线：先由 Oracle LLM（Claude Sonnet 4.6 负责 DCI 与 VisText，Gemini 3 Flash 负责 SemArt 与 ROCO）基于真实图文对生成四选一题目，使文本锚定题的答案显式注入描述、视觉锚定题的答案仅在图像中可见；随后用同一 Oracle 在 $V$、$T$、$VT$ 三种输入条件下独立作答，仅保留满足严格单模态签名的样本——视觉锚定题必须满足 $VT$ 正确、$V$ 正确且 $T$ 错误，文本锚定题对称要求 $VT$ 正确、$T$ 正确且 $V$ 错误。该行为过滤共淘汰了 74.5% 的候选样本（从 ROCO 的 46.9% 到 VisText 的 85.9%）。为排除单一 Oracle 偏置，作者用未参与生成的另一 Oracle 在 240 题上交叉复验（一致率 94%），并由两名人工标注员独立审计 250 题（单模态保证成立率分别达 97.6% 与 96.8%，跨模态泄露不超过 1.6%）。

由于 MoGround-Base 的文本锚定题对现有模型过于简单（单模态准确率均达 99%–100%），无法有效测出图像对文本的干扰，作者额外构建两个困难测试池：MoGround-Human 包含 125 题，由人工在不泄露答案的前提下专门撰写包含干扰选项词汇的诱导性描述；MoGround-Retrieved 从 A-OKVQA（视觉）与 RACE-High（文本）出发，利用 `all-mpnet-base-v2` 从 CC3M 中按文本相似度检索话题相关但答案无关的跨模态干扰项，再经 Claude Sonnet 4.6 两轮独立审计剔除 9.6% 泄露或矛盾样本，最终保留 4,757 题（人工抽检 200 题保留项仅发现 1 例真实泄露）。三个数据池互补覆盖了多视觉域、强诱导描述和双向非饱和难度。

**2. 条件翻转率与锚定强度诊断：剥离基础能力差异并建立统一预测律**

无关上下文既可能破坏模型原本答对的题，也可能碰巧“修好”原本答错的题，直接看 $VT$ 与 $V$ 的准确率差会混淆两种相反效应。本文因此将视觉干扰率（V-Distr）定义为：在模型仅靠图像就能答对的视觉锚定题中，加入无关描述后翻转为错误答案的条件比例；文本干扰率（T-Distr）对称定义。这一模型相对条件化保证了测到的始终是“原本具备却被无关上下文破坏的能力”。进一步，作者将模型在目标模态上的单模态准确率定义为**锚定强度（grounding strength）**，并将 V-Distr 减去 T-Distr 定义为**干扰非对称性（distraction asymmetry）**，将 T-only 准确率减去 V-only 准确率定义为**锚定差距（grounding gap）**。

在 7 个开源 VLM、跨领域与双模态共 70 个配置上，所有点竟然落到同一条共享的线性关系上：

$$\text{distraction} \approx a - b \cdot \text{grounding}, \quad a \approx 27,\; b \approx 0.26$$

该统一拟合在全部 70 个配置上的 Pearson 相关系数达 $r=-0.90$（仅看视觉配置也有 $r=-0.82$），且对未见过的模型留一预测平均误差仅 1.60 个百分点，远优于模型参数规模（$r=+0.085$）或干扰模态自身强度（$r=-0.220$）。在 MoGround-Retrieved 上，锚定差距与干扰非对称性的相关性高达 $r=+0.86$，直接解释了既往文献的矛盾：不存在放之四海而皆准的“文本压倒视觉”，哪个模态锚定更弱，哪个模态就更易被干扰。作者还通过在单个固定模型内逐步降低图像分辨率削弱视觉锚定，重现了几乎完全一致的斜率（84 个配置上 $r=-0.91$），排除了跨模型架构与训练数据混淆的可能。

**3. 答案边际与中后层突变追踪：定位干扰发生的时机与机制**

为了理解为什么锚定强度越弱越容易翻车，以及推理时是否能用激活编辑直接修复，本文从输入前置信度与前向层间动态两条线做机理分析。首先，仅在无描述的纯图像前向传播中计算正确答案与最高错误选项之间的 logit 差值，即**答案边际（answer margin）**。实验发现，这一在模型尚未看到无关描述时就已确定的量，就能以 0.87（MoGround-Base）和 0.92（MoGround-Retrieved）的 AUROC 预测哪些题会在加入描述后翻转——说明干扰的脆弱性本质上是模型原本对视觉答案的置信度余量不足，容易被无关文本提供的微小扰动越过决策边界。

其次，借助 Logit Lens 观察每一层残差流投射到四个选项字母上的概率轨迹，作者发现答案并非逐层缓慢偏移，而是在前 45%–89% 深度之前徘徊在 1/4 随机线附近，随后在某个中后“提交层（commit layer）”突然分化：鲁棒样本锁定正确答案，受干扰样本则直接锁定描述诱导的错误选项，且锚定更强的模型提交层更靠后（跨模型 $r=+0.88$）。更重要的是，作者在 Qwen2.5-VL-3B 与 LLaVA-NeXT-8B 上训练了大规模 Top-$K$ 稀疏自编码器（SAE）并尝试特征消融、单方向线性投影与探针门控残差替换，结果发现共享方向或 SAE 特征消融与随机基线无异，唯有使用单样本自身的干净图像残差 $h_V$ 并在 Oracle 告知哪些题受干扰的前提下才能恢复 75%–100%——但无门控全量替换会令文本准确率暴跌 27–70 个百分点。这一负结果直接论证了为什么无法靠简单的激活转向解决干扰，而需要权重空间的全局策略调整。

**4. 权重空间鲁棒向量缓解：对抗描述、KL 锚定与任务算术式强度缩放**

借助 MoGround-Base 天然标注了每条样本的锚定模态，作者提出一种极其简洁且零推理开销的权重空间缓解方案。在 MoGround-Base 的 2,050 条训练集上，仅对语言模型注意力层的 $q/k/v/o$ 投影微调统一规格的 LoRA 适配器（秩 16、$\alpha=32$，视觉编码器冻结），并按样本锚定标签采用非对称训练信号：对视觉锚定题，一半概率保留真实无关描述，另一半概率替换为 Gemini 3 Flash 看图生成的**对抗描述**（保持同场景与长度，仅篡改被问细节使其指向最易混淆的错误选项，覆盖 89.3% 视觉训练题），迫使模型在视觉问题上学会质疑误导性文本；对文本锚定题，始终保留图文双输入，在交叉熵损失中赋予双倍权重以弥补样本量劣势，并施加针对冻结基础模型答案分布的 KL 散度锚定（权重 2.0），防止模型因过度抑制文本而丢掉正常的阅读理解能力。

微调完成后，将 LoRA 的两个低秩矩阵相乘得到单一权重更新量，即**鲁棒向量（robustness vector）** $\Delta$，并参照任务算术（Task Arithmetic）以标量系数 $w$ 线性合并回基础权重：$W' = W_0 + w\Delta$。在验证选型侧（MoGround-Retrieved dev 半集与 4 个通用多模态基准前 400 题）扫描 $w \in \{0, 0.25, 0.5, 0.75, 1, 1.5\}$ 可见，干扰率在 $w \in [0.5, 0.75]$ 达到谷底，继续增大则干扰回升且通用能力单调恶化（$w=1.5$ 时最差模型跌 10.3pp）。最终全模型统一选用 $w=0.5$：合并后推理结构与原模型逐字节一致，无需门控、无需额外前向传播、不增加任何 token。

### 损失函数 / 训练策略
所有七个基础模型共用同一套超参数，未做逐模型调参：LoRA 仅作用于语言模型 $q/k/v/o$ 投影（$r=16$，$\alpha=32$），在 MoGround-Base 训练集（2,050 题）上训练 2 个 epoch，学习率 $10^{-4}$，batch size 为 1、梯度累积 8 步，交叉熵损失仅计算在答案选项 token 上。视觉锚定题以 50% 概率使用对抗描述、50% 概率使用原始无关描述（从不丢弃描述）；文本锚定题固定输入图文对，交叉熵权重为 2 倍并附加权重为 2.0 的答案分布 KL 锚定项。每个模型跑 4 个随机种子（仅改变对抗描述抽样与样本顺序），测试前在选型集（MoGround-Base val、MoGround-Retrieved 前半、MMStar/MMBench/ScienceQA/SEED-Bench 各前 400 题）定死 $w=0.5$，最终在完全未见的报告集（MoGround-Base test、MoGround-Human 全部 125 题、MoGround-Retrieved 后半、四基准第 401–800 题）上一次性评测。

## 实验关键数据

### 主实验
下表汇总了鲁棒向量（$w=0.5$，4 种子均值）与提示词、零样本 CoT 及 M3ID 对比解码在全部七个开源 VLM 平均指标上的对比（对应原文 Table 4）：

| 方法 | MoGround-Base Test V-Distr (相对变化) | MoGround-Human V-Distr (相对变化) | MoGround-Retrieved V-Distr (相对变化) | 通用能力 $\Delta$ (pp) |
|------|--------------------------------------|----------------------------------|--------------------------------------|----------------------|
| Baseline（无干预） | 0.076 (—) | 0.274 (—) | 0.026 (—) | — |
| Prompt Instruction | 0.083 (+10%) | 0.299 (+4%) | 0.029 (-1%) | +0.3 |
| Zero-Shot Chain-of-Thought | 0.120 (+57%) | 0.318 (+20%) | 0.047 (+158%) | -1.5 |
| M3ID Contrastive Decoding | 0.053 (-27%) | 0.229 (-19%) | 0.026 (+1%) | +0.3 |
| **Robustness Vector ($w=0.5$)** | **0.037 (-51%)** | **0.136 (-47%)** | **0.019 (-29%)** | **-0.1** |

按单个模型拆解，鲁棒向量在全部七个开源 VLM 的全部三个测试池上均实现正向降低（对应原文 Table 3）：

| 模型 | Base Test 基准 / 降幅 | Human 基准 / 降幅 | Retrieved 基准 / 降幅 | 通用能力基准 / $\Delta$ (pp) |
|------|----------------------|------------------|----------------------|----------------------------|
| Qwen2.5-VL-7B | 5.7% / -65% | 11.3% / -4% | 2.6% / -16% | 78% / +0.2 |
| InternVL3-8B | 2.2% / -33% | 11.3% / -47% | 1.6% / -38% | 83% / -0.5 |
| Qwen2.5-VL-3B | 5.6% / -53% | 29.6% / -58% | 2.8% / -20% | 72% / -0.2 |
| LLaVA-OV-7B | 7.3% / -73% | 13.3% / -67% | 0.4% / -25% | 81% / +0.2 |
| LLaVA-NeXT-8B | 11.5% / -47% | 40.5% / -47% | 2.4% / -39% | 70% / -0.5 |
| Qwen2-VL-2B | 8.2% / -49% | 30.4% / -56% | 2.8% / -31% | 71% / -1.2 |
| LLaVA-1.5-7B | 12.6% / -38% | 55.6% / -52% | 6.0% / -30% | 59% / +0.9 |
| **平均** | **7.6% / -51%** | **27.4% / -47%** | **2.6% / -29%** | **73% / -0.1** |

### 消融实验
在 Qwen2.5-VL-3B 与 LLaVA-NeXT-8B 上对训练配方各组件以及 Cai et al. (2025) 目标函数做同数据对照（对应原文 Table 20 与 Table 21）：

| 模型与配置 | Base Test V-Distr 变化 | Human V-Distr 变化 | Retrieved V-Distr 变化 | 通用能力 $\Delta$ (pp) | 说明 |
|-----------|-----------------------|-------------------|-----------------------|----------------------|------|
| Qwen2.5-VL-3B: Full Robustness Vector | **-53%** | **-58%** | -20% | -0.2 | 完整配方（4 种子），Retrieved 整体准确率 +0.1pp |
| Qwen2.5-VL-3B: Plain LoRA SFT | -32% | -35% | -15% | +0.1 | 仅真实描述 + CE，Human 降幅显著落后且 T-Distr 上升 1.3pp |
| Qwen2.5-VL-3B: w/o Adversarial Captions | -39% | -33% | -10% | -0.8 | 保留 KL 锚定但去掉对抗描述，三池降幅全面收缩 |
| Qwen2.5-VL-3B: Cai et al. (2025) Objective | -50% | -36% | **-21%** | +0.0 | 同管线下替换目标，Human 较弱且 Retrieved 整体准确率跌 1.2pp |
| LLaVA-NeXT-8B: Full Robustness Vector | **-47%** | **-47%** | **-39%** | -0.5 | 完整配方，三池全面最优 |
| LLaVA-NeXT-8B: Plain LoRA SFT | -39% | -41% | -32% | 0.0 | 保留 60%–87% 收益，但弱于完整配方 |
| LLaVA-NeXT-8B: w/o Adversarial Captions | -27% | -19% | -13% | +0.8 | 去掉对抗描述后在 Human 与 Retrieved 上降幅腰斩以上 |

### 关键发现
- **非自然视觉领域更脆弱，且干扰源自语义而非文本长度**：在 MoGround-Base 上，图表与医学影像的平均视觉干扰率分别高达 11.3% 与 10.5%，显著高于自然照片的 6.8%（七个模型中有五个的非自然/自然比值达 1.55×–2.58×）。用等长的同域错配描述、乱序词袋或无意义填充句替换原描述后，全部七个模型的翻转率均严格下降（均值从 7.8% 依次降至 5.8%、5.6% 和 3.6%），说明流畅且场景相关的描述本身才是最强干扰源。
- **指令提示与思维链反而火上浇油，更大模型也无法免疫**：显式提醒“忽略无关描述、以图为准”反而使 Base Test 干扰上升 10%；零样本 CoT 在三池上分别恶化 +57%、+20%、+158%，同时拉低通用能力 1.5pp（例如 LLaVA-OV 在 Retrieved 上从 5 次翻转暴增至 37 次）。在更新更大的 InternVL3-14B、Qwen3-VL-32B 和 Gemma-4-E4B 上，同家族翻倍参数并未自动降低干扰，但鲁棒向量同样在三池生效且通用能力波动在 0.4pp 内；即便是闭源前沿模型 Gemini 3.5 Flash 与 Claude Sonnet 5 在 MoGround-Human 上仍有 9.1% 与 11.7% 的视觉干扰率。
- **收益可迁移至自由生成与去词汇线索子集**：去掉选项改为开放式生成后，鲁棒向量仍在全部七个模型上将 Base Test、Human、Retrieved 的视觉干扰分别降低 39%、24% 和 11%。即使先用分类器剔除 MoGround-Base 中带明显词汇线索的样本（令重训分类器 AUROC 跌至 0.46–0.50 随机水平）再训练向量，仍可降低 47%–57% 的干扰，证明学到的是跨模态抗干扰能力而非数据集表面模板。

## 亮点与洞察
- **用“三条件行为过滤 + 条件翻转率”把干扰从偏置和冲突里彻底拆出来**：以往大量工作要么混入双模态共同可答或文本泄露的样本，要么用总准确率掩盖“修好与弄坏相互抵消”的效应。本文以逐条 $V/T/VT$ 签名验证为地基，再在单模态答对子集上度量翻转率，使“模态干扰”第一次成为可跨模型、跨领域严格比较的干净物理量。
- **“锚定强度决定干扰方向”一举弥合文献长期分歧**：论文最令人拍案的洞察在于发现“文本压倒视觉”并非 VLM 的固有定律，而是因为既有测试中文本题太容易；一旦拉平双模态难度，七个模型在 70 个配置上竟服从同一条负线性规律（$r=-0.90$），且在单模型内降分辨率也能原样复现（$r=-0.91$）。这直接把焦点从“抑制文本偏置”拉回“提升弱势模态自身的锚定置信度”。
- **先用机制实验证伪“简单激活转向”，再给出零开销权重空间解**：作者没有盲目堆复杂推理时解码器，而是先通过 SAE 消融、线性探针和 $h_V$ 门控替换证明干扰缺乏跨样本共享方向，再顺理成章转向带对抗描述与 KL 锚定的 LoRA 任务算术向量。这种“仅训练少量验证数据 + 推理期标量 $w$ 控制强度 + 零额外计算”的范式，可直接迁移到多模态 RAG 抗噪、长上下文无关文档过滤等场景。

## 局限与展望
- **评测范式仍以单选 MCQ 与单模态题为主**：虽然作者验证了鲁棒向量在开放式生成上依然有效，但锚定强度规律、答案边际与中后层提交机制均在四选一强制输出下测得，且每道题答案严格位于单一模态，未覆盖需要图文互补推理、多轮检索或智能体工具调用的场景。
- **绝对干扰率偏低且文本侧仍有轻微权衡**：MoGround-Base 视觉干扰率为 3.4%–13.6%，MoGround-Retrieved 仅 2%–3%，因此条件降幅在 Retrieved 上转化为端到端总准确率增益仅 +0.6pp（在 Base Test 与 Human 上则有 +4.4pp 与 +4.7pp 显著提升）。此外，任何压低视觉干扰的方法都会轻微抬高文本侧干扰（如 LLaVA-NeXT-8B 在 Retrieved 上 T-Distr 上升 2.4pp），如何在双向同时压低干扰而不互相牵制仍待探索。
- **数据构造依赖闭源 Oracle 版本，人工困难集规模偏小**：MoGround-Base 的生成与验证依赖特定版本的 Claude Sonnet 4.6 与 Gemini 3 Flash，未来模型迭代后难以逐字复现生成管线（尽管作者已公开冻结数据和记录）；MoGround-Human 仅有 125 题，置信区间较宽。后续可扩展更大规模的人工诱导集，并将单模态验证与鲁棒向量拓展至含音频的全模态（omni-modal）模型。

## 相关工作与启发
- **vs Cai et al. (2025)（Modality Interference）**：后者在任务级数据上注入无关或误导文本并结合嵌入空间对抗扰动与一致性损失做全参微调，但未逐条验证单模态可答性且无关文本本身几乎不造成掉点；本文严格区分“无关干扰”与“显式冲突”，同数据对照显示本文鲁棒向量在 MoGround-Human 上减扰更强（-58% vs -36%）且不会令 Retrieved 总体准确率下跌（+0.1pp vs -1.2pp）。
- **vs IR-VQA（Yang et al., 2026）**：后者同样向图文双侧添加看似合理的无关内容，并尝试用路由器决定是否信任附加上下文，但缺乏逐条单模态验证，且本文实验表明在无 Oracle 标签时，基于探针的门控修复几乎无效（仅降 2%–22%）；本文通过离线合并权重空间鲁棒向量绕开了不可靠的在线路由。
- **vs M3ID 对比解码（Favero et al., 2024）**：M3ID 在推理期通过有图/无图双次前向传播放大视觉贡献，是本文最强的免训练基线，但在 MoGround-Base 与 Human 上降幅不及鲁棒向量一半（-27%/-19% vs -51%/-47%），在 Retrieved 上完全失效（+1%），且每次推理需要双倍前向开销。
- **vs Zhang et al. (2026) / He et al. (2026)（激活方向转向）**：这类工作在图文冲突场景下能用单一激活方向调控全局模态偏好；本文在无关干扰场景下给出了互补的负结果——干扰事件不具备共享的稀疏或稠密方向，无法靠单一激活向量修复，必须依赖权重空间调整或单样本特定状态。

## 评分
- 新颖性: ⭐⭐⭐⭐⭐ 首次以逐条单模态可答性保证隔离模态干扰，推翻“文本单向压倒视觉”的粗略认知，提出统一的锚定强度线性律与零开销权重空间鲁棒向量。
- 实验充分度: ⭐⭐⭐⭐⭐ 横跨 4 个视觉领域、3 个数据池、7+3 个开源模型与 2 个闭源前沿模型，辅以人工审计、分辨率干预、Logit Lens、SAE 消融及多类基线对照，论证极为严密。
- 写作质量: ⭐⭐⭐⭐⭐ 问题定义精准、逻辑推进环环相扣，对数据局限、词汇线索与激活转向负结果的讨论坦诚克制。
- 价值: ⭐⭐⭐⭐⭐ MoGround 数据与验证协议为多模态可靠性评测设立了高标准，任务算术式鲁棒向量兼顾效果、泛化与零推理开销，实用价值突出。

<!-- RELATED:START -->

<div class="related-papers" markdown="1">

## 相关论文

- [\[NeurIPS 2026\] Diagnosing and Mitigating Modality Interference in Multimodal Large Language Models](../../NeurIPS2026/multimodal_vlm/diagnosing_and_mitigating_modality_interference_in_multimodal_large_language_mod.md)
- [\[CVPR 2026\] DeepAlign: Mitigating Modality Conflict through Modality-Specific Alignment](../../CVPR2026/multimodal_vlm/deepalign_mitigating_modality_conflict_through_modality-specific_alignment.md)
- [\[ICML 2025\] Understanding and Mitigating Miscalibration in Prompt Tuning for Vision-Language Models](../../ICML2025/multimodal_vlm/understanding_and_mitigating_miscalibration_in_prompt_tuning_for_vision-language.md)
- [\[ACL 2026\] More Than Meets the Eye: Measuring the Semiotic Gap in Vision-Language Models via Semantic Anchorage](../../ACL2026/multimodal_vlm/more_than_meets_the_eye_measuring_the_semiotic_gap_in_vision-language_models_via.md)
- [\[ICLR 2027\] PolyGen: Fully Synthetic Vision-Language Training via Multi-Generator Ensembles](polygen_fully_synthetic_vision-language_training_via_multi-generator_ensembles.md)

</div>

<!-- RELATED:END -->
