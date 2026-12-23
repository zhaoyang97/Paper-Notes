---
title: >-
  [论文解读] KItCAT: Knowledge Injection via Input Corruption for Auto-regressive Training
description: >-
  [EMNLP 2026][Reasoning][知识注入] 本文提出 KItCAT 框架，通过在自回归持续预训练（CPT）过程中对输入前缀序列实施轻量级随机 token 扰动同时保持原始预测标签不变，打破模型在小样本多轮迭代下对表面词汇捷径的过拟合，在无需昂贵 LLM 生成合成释义的前提下实现高达 5-9 倍的有效数据放大倍率。
tags:
  - "EMNLP 2026"
  - "Reasoning"
  - "知识注入"
  - "持续预训练"
  - "自回归训练"
  - "输入扰动"
  - "正则化"
---

[![在线阅读](https://img.shields.io/badge/%E5%9C%A8%E7%BA%BF%E9%98%85%E8%AF%BB-papernotes.org-1f6feb?style=flat-square&logo=readthedocs&logoColor=white)](https://papernotes.org/EMNLP2026/llm_reasoning/kitcat_knowledge_injection_via_input_corruption_for_auto-regressive_training/)  
📖 在 [papernotes.org](https://papernotes.org/EMNLP2026/llm_reasoning/kitcat_knowledge_injection_via_input_corruption_for_auto-regressive_training/) 阅读本文：支持目录导航、公式/图表渲染与全站搜索。

# KItCAT: Knowledge Injection via Input Corruption for Auto-regressive Training

**会议**: EMNLP 2026  
**论文**: [ACL Anthology](https://aclanthology.org/2026.emnlp-main.1278/)  
**代码**: [https://github.com/meghanadhpulivarthi/KItCAT](https://github.com/meghanadhpulivarthi/KItCAT)  
**领域**: LLM推理  
**关键词**: 知识注入, 持续预训练, 自回归训练, 输入扰动, 正则化  
**网页版**: [https://papernotes.org/EMNLP2026/llm_reasoning/kitcat_knowledge_injection_via_input_corruption_for_auto-regressive_training/](https://papernotes.org/EMNLP2026/llm_reasoning/kitcat_knowledge_injection_via_input_corruption_for_auto-regressive_training/)  

## 一句话总结

本文提出 KItCAT 框架，通过在自回归持续预训练（CPT）过程中对输入前缀序列实施轻量级随机 token 扰动同时保持原始预测标签不变，打破模型在小样本多轮迭代下对表面词汇捷径的过拟合，在无需昂贵 LLM 生成合成释义的前提下实现高达 5-9 倍的有效数据放大倍率。

## 研究背景与动机

大语言模型（LLM）通过大规模通用网络语料的预训练获得了广泛的通用世界知识，但在面对企业专有技术文档、特定领域软硬件手册等未公开的小众细分领域（niche documents）时，往往表现出严重的知识缺失或幻觉。持续预训练（Continued Pre-Training, CPT）是向模型参数中深度注入此类专业知识的工业界主流方案。然而，细分领域的专有文档天然存在低重复性特征——事实往往仅出现一次或以固定语境呈现，缺乏多视角重述。在多 epoch 的 CPT 微调中，自回归模型反复看到完全一致的输入前缀与目标序列，极易将目标 token 与特定的表面词汇共现及虚假关联进行捷径绑定，而非真正内化背后的概念语义，导致在下游问答泛化时发生灾难性的过拟合。

针对低多样性语料这一根本瓶颈，现有前沿工作普遍依赖利用闭源强模型（如 GPT-4）通过提示工程大规模生成文本释义（Paraphrasing）或抽取实体关系三元组（如 Entigraph）。尽管引入合成改写能有效增加表达多样性，但这类方案面临严重的计算开销瓶颈：为几十兆甚至几百兆的小众文档生成 5-10 倍的多样化改写需要消耗海量 API 成本或漫长推理计算，在面临高隐私合规限制的专有环境（如金融、国防与医疗系统）中更是难以实施外部模型数据流转。这引出一个核心追问：我们能否在不依赖外部合成数据生成模型的前提下，在自回归模型自身训练时直接内生性地引入高有效性的数据多样性？

本文的切入视角建立在一个朴素而关键的观察上：低数据多样性制度下的过拟合，本质上被“模型在每个训练周期看到完全相同的输入序列”所无限放大；只要破坏这种逐 epoch 的确定性静态前缀，消除虚假词汇捷径的强化循环，就能迫使模型依赖扰动下依然稳健的深层语义。**核心 idea：在 decoder-only 自回归训练中引入基于随机 token 替换的输入损坏机制（KItCAT），通过在每个 epoch 动态扰动前缀 token 但完全保持下一步预测标签不变，以零外部生成开销实现输入空间的自适应正则化与流形平滑。**

## 方法详解

### 整体框架

KItCAT 针对自回归语言模型（Decoder-only LLM）的持续预训练过程进行改进。传统标准下词预测（Next-Token Prediction, NTP）最大化序列 $s=(s_1, \dots, s_T)$ 中每个 token 在其精确历史前缀 $s_{<t}$ 条件下的对数似然。KItCAT 将这一确定性条件替换为经过随机损坏算子扰动后的前缀 $\tilde{s}_{<t}$，而监督目标标签 $s_t$ 严格保持不变，从而迫使模型学会在不完整或带噪的上下文表征中稳健还原真实语义。整体架构由四种输入损坏策略（随机词汇替换、掩码替换、上下文模型重采样与关键词掩码）及自回归损失构成。

```mermaid
%%{init: {'flowchart': {'rankSpacing': 24, 'nodeSpacing': 28, 'padding': 6, 'wrappingWidth': 400, 'subGraphTitleMargin': {'top': 8, 'bottom': 16}}}}%%
flowchart TD
    A["原始专有领域文本序列 s<br/>(低多样性单次出现事实)"] --> B["自回归前缀与目标切分<br/>预测目标保持不变: Labels = s"]
    B --> C["随机损坏算子 Q(s̃|s)<br/>以概率 p 动态采样受损位置集合 C"]
    subgraph CORRUPT["受损前缀生成策略库"]
        direction TB
        D1["KItCAT-rand: 词表均匀随机采样替换"]
        D2["KItCAT-mask: 特殊掩码 token [MASK] 替换"]
        D3["KItCAT-SSMBA: 冻结 MLM 上下文重构替代词"]
        D4["KItCAT-MASKER: TF-IDF 核心关键词跨度遮蔽"]
    end
    C --> CORRUPT
    CORRUPT --> E["动态扰动输入序列 s̃<br/>(逐 epoch 重新独立采样，永不重复)"]
    E --> F["Decoder-only LLM (LoRA 适配层)<br/>条件前缀: s̃_&lt;t，目标: s_t"]
    F --> G["有界偏差自回归优化<br/>最小化带噪条件下的交叉熵损失 L_CAT"]
```

### 关键设计

**1. 非对称前缀扰动：破除表面词汇共现捷径而保持生成目标不变**

在传统的无监督去噪模型（如 BART 或 T5）中，输入损坏通常伴随 encoder-decoder 跨序列还原或填空目标。而在面向专门知识注入的 Decoder-only 架构中，若连同目标标签一起扰动，会导致模型丧失精确事实记忆与输出能力。KItCAT 设计了精巧的非对称注入机制：在长度为 $T$ 的文本序列 $s$ 中，以概率 $p \in (0, 1)$ 独立选择 token 损坏位置集合 $\mathcal{C} \subseteq \{1, \dots, T\}$。对于每个位置 $j \in \mathcal{C}$，将其替换为扰动 token $r_j$，生成受损输入 $\tilde{s}$；而在计算交叉熵自回归损失时，模型在位置 $t$ 接收的前缀为扰动序列 $\tilde{s}_{<t}$，但预测的目标严格锚定为原始干净 token $s_t$：
$$\mathcal{L}_{\text{CAT}}(\theta) = \sum_{t=1}^T \mathbb{E}_{s \sim \mathcal{D}} \mathbb{E}_{\tilde{s} \sim \mathcal{Q}(\cdot | s)} \left[ -\log p_\theta(s_t \mid \tilde{s}_{<t}) \right]$$
通过在每个 epoch 动态重新采样损坏位置集合 $\mathcal{C}$ 与替换值 $r_j$，模型在整个训练周期内永远不会两次接触到完全相同的上下文前缀，从而剥离了特定上下文词汇与答案之间偶然绑定的虚假相关性。

**2. 四维输入损坏机制空间：从无偏随机噪声到语义导向遮蔽**

为了系统探索输入扰动在解码器因果自回归模型中的归纳偏置，KItCAT 提出了四种具代表性的扰动算子 $\mathcal{Q}(\tilde{s} \mid s)$：
- **KItCAT-rand（词表随机均匀替换）**：对选定位置 $j \in \mathcal{C}$，从完整词表 $\mathcal{V}$ 中均匀采样替换 token $r_j \sim \text{Unif}(\mathcal{V})$。该策略迫使自回归注意力机制学会在上下文中识别并主动忽略不相关的语义离群噪点；
- **KItCAT-mask（显式掩码标记）**：将选定位置统一替换为专用占位符 $r_j = \text{[MASK]}$。该机制向模型显式传递“信息缺失”的明确信标，促使模型学会从残缺上下文中整合其余上下文线索；
- **KItCAT-SSMBA（流形邻域上下文替换）**：借鉴流形数据增强思想，使用预训练且参数冻结的双向掩码语言模型（如 ModernBERT-base）$q_\phi$，对被掩码上下文进行局部重构采样 $r_j \sim q_\phi(\cdot \mid s_{\setminus \mathcal{C}})$，在局部语义相容的前提下引入平滑扰动；
- **KItCAT-MASKER（TF-IDF 驱动的关键词定向屏蔽）**：在文档语料级别计算全局 TF-IDF 统计，识别携带高信息量的专业实体与术语跨度（spans），以 span 级别概率 $p$ 强制对其进行掩码遮蔽，专门阻断模型将预测捷径建立在关键名词锚点上的倾向。

**3. 离散流形上的有界偏差约束：平滑正则化理论视角**

论文在附录中从约束优化的角度为 KItCAT 提供了严密的理论解释。定义损坏前缀导致的模型预测对数似然偏差为 $\Delta_\theta(s, \tilde{s}) = \sum_{t=1}^T [\log p_\theta(s_t \mid s_{<t}) - \log p_\theta(s_t \mid \tilde{s}_{<t})]$。在极小数据集重复训练时，过拟合会使该偏离项发散。知识注入可形式化为在保证扰动期望偏差有界的约束优化问题：
$$\min_\theta \mathcal{L}_{\text{NTP}}(\theta) \quad \text{s.t.} \quad \mathbb{E}_{s \sim \mathcal{D}, \tilde{s} \sim \mathcal{Q}(\cdot | s)} [\Delta_\theta(s, \tilde{s})] \le \epsilon$$
构建其拉格朗日函数 $\mathcal{L}(\theta, \lambda) = \mathcal{L}_{\text{NTP}}(\theta) + \lambda (\mathbb{E}[\Delta_\theta(s, \tilde{s})] - \epsilon)$。当拉格朗日乘子 $\lambda=0$ 时退化为标准脆弱的 NTP；当 $\lambda=1$ 时（忽略常数偏置 $\epsilon$）正好精确等价于 KItCAT 的训练损失 $\mathcal{L}_{\text{CAT}}(\theta)$。该约束在形式上类比于离散词元空间上的利普希茨连续性（Lipschitz Continuity），迫使模型学习到的输出条件概率对离散输入扰动保持平滑不敏感。

### 损失函数 / 训练策略

所有模型（Mistral-7B-Instruct-v0.3、Qwen3-14B、Llama-2-7B-Chat）均采用 Hugging Face TRL 库在 4 张 Nvidia A100 (80GB) GPU 上使用 bf16 混合精度进行 LoRA 微调。LoRA 超参数设置为 rank=128、alpha=256，作用于所有线性投影层。优化器为 AdamW，warmup 比例为 0.1，最长训练 64 个 epoch，并基于验证集平均 token 准确率实施 early stopping。输入损坏概率 $p$ 在验证集上从 $\{0.10, 0.15, 0.30\}$ 调优。

## 实验关键数据

### 主实验

评估在四个知识注入基准上展开：实体长尾问答 PopQA 子集、包含 24 家虚构未见企业的 Companies 数据集、以及两本真实的 IBM/RedHat 企业级长篇专业技术手册 Redbook 1（FlashSystem REST API 与 Ansible 自动化）与 Redbook 2（IBM Z 上的 OpenShift 容器平台）。评价指标采用 gpt-oss-120B 作为 LLM-as-a-Judge 的严格准确率（分数 $\times 100$）。

| 训练方法 | Redbook 1 | Redbook 2 | Companies | PopQA | 平均准确率 |
|---|---|---|---|---|---|
| Zero-shot Instruct | 25.6 | 11.8 | 6.8 | 10.8 | 13.8 |
| 标准持续预训练 (NTP) | 29.7 | 14.6 | 13.6 | 12.4 | 17.6 |
| KItCAT-SSMBA | 31.5 | 17.0 | 21.2 | **22.1** | 23.0 |
| KItCAT-MASKER | 35.3 | 13.3 | 17.7 | 12.1 | 19.6 |
| KItCAT-mask | 38.3 | 18.5 | **26.8** | 19.8 | 25.9 |
| **KItCAT-rand** | **43.5** | **20.8** | 26.4 | 20.2 | **27.7** |

### 计算开销与合成数据协同消融（Companies 基准）

消融实验对比了标准 NTP、单纯外部合成数据生成（Rephrase 与 Entigraph）以及结合 KItCAT 扰动后的推理/训练计算消耗（以 PFLOPs 为单位，基于 Mistral-7B 与 120B 释义生成模型换算）与问答准确率。

| 训练配置与增强方法 | 最佳收敛 Steps | 释义生成算力 $C_{\text{para}}$ | 训练算力 $C_{\text{train}}$ | 总算力 (PFLOPs) | 算力相对倍率 | LLM Judge 准确率 |
|---|---|---|---|---|---|---|
| 标准 NTP (1× 原始语料) | 40 | 0 | 20 | 20 | 1.0× | 13.6 |
| **KItCAT-mask (1× 原始语料)** | 60 | 0 | 30 | 30 | 1.5× | 27.6 |
| **KItCAT-rand (1× 原始语料)** | 60 | 0 | 30 | 30 | 1.5× | 26.4 |
| KItCAT-MASKER (1×) | 50 | 0 | 25 | 25 | 1.2× | 17.7 |
| KItCAT-SSMBA (1×) | 150 | 0 | 74 | 74 | 3.7× | 21.2 |
| Rephrase-10× (LLM 生成) | 100 | 75 | 123 | 198 | 9.9× | 27.4 |
| Entigraph-10× (实体图改写) | 250 | 180 | 115 | 295 | 14.8× | 36.1 |
| **KItCAT + Rephrase-10×** | 180 | 75 | 222 | 297 | 14.8× | 43.4 |
| **KItCAT + Entigraph-10×** | 250 | 180 | 115 | 295 | 14.8× | **53.1** |

### 关键发现

- **极简噪声胜过复杂语义生成**：在四种损坏机制中，最基础的 `KItCAT-rand` 和 `KItCAT-mask` 分别取得了 27.7 与 25.9 的全域最佳平均准确率，显著胜过需要借助外部模型推断的 `SSMBA`（23.0）与启发式 `MASKER`（19.6）。这表明在解码器因果自回归中，非结构化的硬噪声相比局部语义相容噪声能够向模型施加更强烈的语义不变性约束。
- **5-9 倍有效数据等价倍率**：仅使用 1× 原始语料训练的 `KItCAT-mask` 取得了 27.6 的准确率，以极度微弱的 30 PFLOPs 算力直接抗衡甚至击败了消耗 198 PFLOPs 的 `Rephrase-10×`（27.4）以及 `Entigraph-5×`（24.53），证明其在不耗费任何大模型生成推理开销的前提下实现了近一个数量级的数据放大效应。
- **正交互补性**：KItCAT 与外部合成文本正交兼容。在与 `Entigraph-10×` 叠加后，准确率从 36.1 飞跃式提升至 53.1（净增 +17.0），验证了输入前缀损坏带来的底层正则化与高层语言学多样性改写具有截然不同的泛化增益路径。
- **验证集抗过拟合学习动力学**：标准 NTP 在第 7 个 epoch 便触底并迅速发生严重的验证损失反弹；而 KItCAT-mask 与 KItCAT-rand 在经历数十个 epoch 后依然保持损失单调平稳下降，彻底消除了低样本文档微调过程中的过拟合振荡。

## 亮点与洞察

- **极其轻量易用的即插即用范式**：无需调用外部闭源 API，无需在内存中维护复杂数据生成管线，仅需在 DataLoader 批次送入前向计算前增加数行向量索引级随机扰动，即可使模型获得质的飞跃。
- **反常识的“简单噪声更优”发现**：在 NLP 传统观念中通常认为基于上下文语境的置换（如 MLM 替换）比粗暴的统一随机字典替换更为高级，但在自回归前缀持续预训练中，随机字符/字典替换反而打破了更顽固的词法共现偏置，展现出显著更强的正则化张力。
- **广阔的跨领域迁移潜力**：该输入损坏自回归机制可无缝迁移至代码指令微调（对抗变量名虚假记忆）、长上下文大海捞针鲁棒性增强以及受控少样本工具调用记忆场景中。

## 局限与展望

- **无法彻底替代宏观语义改写**：作者诚恳地指出，输入损坏主要在局部词法共现和表达流形上抑制过拟合，但无法凭空创造新的篇章级宏观逻辑流与视角转换；在追求极致性能时仍需配合外部释义生成。
- **扰动率存在任务敏感区间**：超参数消融表明最优扰动率位于 $p \in [0.15, 0.30]$。当 $p$ 超过 0.5 时，过多信息丢失导致因果链断裂，准确率急剧跌落（如在 Companies 上从 27.1 跌至 19.9），缺乏动态自适应确定最优扰动率的无监督调度器。

## 相关工作与启发

- **vs 标准持续预训练 (CPT, Ke et al., 2023)**：标准 CPT 仅进行经典因果 NTP 预测，在特定知识反复出现极少的垂直文档上必然发生灾难性过拟合；KItCAT 通过动态受损前缀阻断过拟合路径。
- **vs 合成释义增强 (Ovadia et al., 2025; Yang et al., 2025)**：合成方法使用昂贵大模型做前置离线生成，计算与隐私成本高昂；KItCAT 实现了几乎零成本的训练期内生性数据放大，且能与合成数据完美协同。
- **vs 隐藏层扰动 (Latent Paraphrasing, Kang et al., 2024)**：隐藏层扰动操作连续嵌入与注意力隐藏状态，实现复杂且依赖特定架构层级；KItCAT 直接作用于离散输入 token 空间，模型不可知且天然支持各种注意力变体。

## 评分

- 新颖性: ⭐⭐⭐⭐☆ 首次系统将离散前缀损坏引入 Decoder-only 架构的知识注入场景并建立有界偏差理论解释。
- 实验充分度: ⭐⭐⭐⭐⭐ 涵盖 4 大基准、3 种跨尺度模型、详细算力 FLOPs 拆解及充分的鲁棒性动力学分析。
- 写作质量: ⭐⭐⭐⭐⭐ 动机清晰，问题提炼精悍，图表严谨，理论阐述深入浅出。
- 价值: ⭐⭐⭐⭐⭐ 为解决专有领域 LLM 持续预训练微调过拟合难题提供了极具工业实用价值的高性价比方案。

<!-- RELATED:START -->

<div class="related-papers" markdown="1">

## 相关论文

- [\[NeurIPS 2025\] TTS-VAR: A Test-Time Scaling Framework for Visual Auto-Regressive Generation](../../NeurIPS2025/llm_reasoning/tts-var_a_test-time_scaling_framework_for_visual_auto-regressive_generation.md)

</div>

<!-- RELATED:END -->
