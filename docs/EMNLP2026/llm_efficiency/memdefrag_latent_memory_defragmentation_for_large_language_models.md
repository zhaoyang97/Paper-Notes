---
title: >-
  [论文解读] MemDefrag: Latent Memory Defragmentation for Large Language Models
description: >-
  [LLM效率] MemDefrag 发现 Transformer 中间层对目标隐式记忆片段具有内在聚集追踪特性，提出免训练的推理期碎片整理与基于自信息的等比遗忘机制，有效克服了长程隐式记忆在持续更新中的位置编码失真与噪声干扰难题。 大语言模型（LLM）持续吸收新知识同时避免灾难性遗忘是一个关键挑战。长程隐式记忆（Long-t…
tags:
  - "LLM效率"
---

[![在线阅读](https://img.shields.io/badge/%E5%9C%A8%E7%BA%BF%E9%98%85%E8%AF%BB-papernotes.org-1f6feb?style=flat-square&logo=readthedocs&logoColor=white)](https://papernotes.org/EMNLP2026/llm_efficiency/memdefrag_latent_memory_defragmentation_for_large_language_models/)  
📖 在 [papernotes.org](https://papernotes.org/EMNLP2026/llm_efficiency/memdefrag_latent_memory_defragmentation_for_large_language_models/) 阅读本文：支持目录导航、公式/图表渲染与全站搜索。

# MemDefrag: Latent Memory Defragmentation for Large Language Models

**标题**: MemDefrag: Latent Memory Defragmentation for Large Language Models<br>
**作者**: Ruiyi Yan, Zhuoyuan Mao, Yiwen Guo<br>
**机构**: Kyoto University, LIGHTSPEED, Independent Researcher<br>
**论文**: https://aclanthology.org/2026.emnlp-main.1043/<br>
**代码**: [https://github.com/ryehr/MemDefrag](https://github.com/ryehr/MemDefrag)<br>
**领域**: LLM效率<br>  
**网页版**: [https://papernotes.org/EMNLP2026/llm_efficiency/memdefrag_latent_memory_defragmentation_for_large_language_models/](https://papernotes.org/EMNLP2026/llm_efficiency/memdefrag_latent_memory_defragmentation_for_large_language_models/)  

## 一句话总结
MemDefrag 发现 Transformer 中间层对目标隐式记忆片段具有内在聚集追踪特性，提出免训练的推理期碎片整理与基于自信息的等比遗忘机制，有效克服了长程隐式记忆在持续更新中的位置编码失真与噪声干扰难题。

## 研究背景与动机

大语言模型（LLM）持续吸收新知识同时避免灾难性遗忘是一个关键挑战。长程隐式记忆（Long-term Latent Memory，如 MemoryLLM、M+、NextMem）将历史知识片段作为逐层隐藏状态（per-layer hidden states）持久化保存，避免了重复编码超长上下文的高昂开销。然而，该范式在经历多次知识更新后性能会急剧崩溃，核心原因在于：
1. **位置编码失真（Positional Encoding Misalignment）**：新知识片段直接拼接到现有记忆后部时，拼接后的隐状态索引与其最初形成时的实际绝对/相对位置不再一致，在多步累积后引起注意力分布的严重畸变；
2. **缺乏检索追踪机制（Absence of Tracing Mechanism）**：现有方法将所有记忆片段视为扁平、未分化的前缀（flat prefix），无法区分当前 Prompt 的相关目标片段与无关噪声。

针对上述瓶颈，论文首先通过层级注意力探测（layer-wise attention probing）发现了一个内在现象：**Transformer 的中间层（通常在 $[L/3, L/2]$ 区间）对目标知识片段展现出极高的注意力密度聚集，构成了天然的追踪信号（Tracing Signal）**。

基于此，作者提出了 **MemDefrag** 框架：
- **推理期隐式记忆碎片整理（Inference-Time Memory Defragmentation）**：利用单一追踪层计算各个记忆片段的注意力密度，对片段进行重新排序（Reorder）并过滤保留最相关的 Top-$K$ 个片段（Filter），不仅消除无关语义噪声，还将目标片段移至靠近 Prompt 的末尾（利用因果注意力的近因偏差），同时有效缓解位置编码畸变；
- **基于自信息的信息度引导等比遗忘机制（Informativeness-Guided Proportional Forgetting）**：在受限记忆容量（$N_{\max}$）下，将遗忘配额按比例分摊到各历史片段，并在片段内部剔除自信息最低（冗余度最高）的 token 状态，全层协同丢弃。
- **免训练与即插即用（Training-Free & Model-Agnostic）**：无需微调基座模型或外挂检索器，广泛适配多种开源大模型（Llama-3.1、Qwen2.5、Mistral、Gemma、Yi 等）与记忆压缩方案。


## 方法详解

### 整体框架

MemDefrag 把记忆更新和单次推理分开。新文本先经基座模型预填充，形成逐层隐状态；存储超出预算时，**等比遗忘**先为各历史片段分配容量，再按自信息选择跨层一致的删除位置。查询到来后，**注意力密度追踪**衡量各片段与当前提示的相关性，**推理期碎片整理**则临时重排各层状态，让最相关片段靠近提示，再把其余片段排除在本次推理之外。生成结束不会重写持久记忆的顺序。

```mermaid
%%{init: {'flowchart': {'rankSpacing': 24, 'nodeSpacing': 28, 'padding': 6, 'wrappingWidth': 400, 'subGraphTitleMargin': {'top': 8, 'bottom': 16}}}}%%
flowchart TD
    subgraph Formation["记忆更新与等比遗忘"]
        X["新知识片段 x_n"] -->|基座模型 Prefill| M["形成隐式片段 m_n"]
        M --> EvalLen{"当前总长度 N_{n-1} + |x_n| <= N_max ?"}
        EvalLen -- Yes --> Cat["直接拼接: θ_n = concat(θ_{n-1}, m_n)"]
        EvalLen -- No --> Alloc["各片段分配遗忘配额: N_{forget,i}"]
        Alloc --> Prune["按自信息 I(x) 剔除冗余隐状态: f_forget"]
        Prune --> CatPruned["拼接更新: θ_n = concat(θ'_{n-1}, m_n)"]
    end

    subgraph Defrag["注意力密度追踪与推理期碎片整理"]
        Prompt["输入 Prompt p"] & Pool["持久隐状态池 θ_n"] --> TracerPass["追踪层 l* 前向计算"]
        TracerPass --> AttnDensity["计算各片段注意力密度 ρ_{l*, i}"]
        AttnDensity --> Sort["升序排列: π = argsort(ρ)"]
        Sort --> Reorder["全层隐状态重排: 目标片段移至末尾"]
        Reorder --> Filter["截断过滤: 仅保留 Top-K 片段 θ_n^p"]
    end

    Cat --> Pool
    CatPruned --> Pool

    subgraph Inference["模型推理"]
        Filter --> Context["拼接前缀 [bos; θ_n^p; H^p]"]
        Context --> Gen["逐层自注意力与文本生成 output"]
    end
```


### 关键设计

**1. 注意力密度追踪：用一个中间层给记忆片段打分**

给定具有 $L$ 个 Transformer 层的语言模型 $M_{\theta, \phi}$，其中模型参数 $\phi = \{\phi_l\}_{l=1}^L$，记忆参数 $\theta = \{\theta^l\}_{l=1}^L$。对于接收到的文本片段 $x_n = [x_n^{(0)}, \dots, x_n^{(|x_n|)}]$，通过无记忆基座模型 prefill 得到各层隐藏状态 $m_n^l = \phi_l(h_n^{l-1}) \in \mathbb{R}^{|x_n| \times d}$。在 Vanilla 范式中，记忆直接通过拼接更新：$\theta_n = \text{concat}(\theta_{n-1}, m_n)$。

在推理阶段，当前 Prompt $p$ 在第 $l$ 层的输入序列为拼接前缀：
$$H^l = [\text{bos}^l; m_1^l; \dots; m_n^l; H_p^l] \in \mathbb{R}^{S \times d}, \quad S = 1 + N_n + |p|$$

由于仅 Prompt token 需要查询记忆，计算 Prompt token 对全序列的因果多头自注意力并对多头平均，得到注意力矩阵 $\bar{A}^l \in \mathbb{R}^{|p| \times S}$。取最后一行（Prompt 最后一个 token 发出的注意力，亦可拓展至所有 token 平均）得到每个位置的注意力权重 $\bar{a}_t^l = \bar{A}_{|p|, t}^l$。记忆片段 $x_i$ 在层 $l$ 的**注意力密度（Attention Density）**定义为其所占据位置集合 $P_i$ 上的平均注意力：
$$\rho_i^l = \frac{1}{L_i} \sum_{t \in P_i} \bar{a}_t^l, \quad i = 1, \dots, n$$

实验表明，在中间层 $l^*$（如 Llama-3.1-8B-Instruct 的第 13 层），$\rho_i^{l^*}$ 与问答准确率在 20 步演化中的 Pearson 与 Spearman 相关系数均超过 0.95。

**2. 推理期碎片整理：把相关片段放到提示附近**

针对位置编码失真和无关记忆干扰，MemDefrag 在推理期实施临时重排与过滤：
- **密度排序**：在选定的追踪层 $l^*$ 计算所有 $n$ 个记忆片段的注意力密度，获得升序排列索引：
  $$\pi = \text{argsort}(\rho_1^{l^*}, \dots, \rho_n^{l^*}), \quad \text{满足 } \rho_{\pi(1)}^{l^*} \le \rho_{\pi(2)}^{l^*} \le \dots \le \rho_{\pi(n)}^{l^*}$$
- **跨层重排（Reordering）**：将各层记忆按 $\pi$ 重排为 $\tilde{\theta}_n^l = [m_{\pi(1)}^l; m_{\pi(2)}^l; \dots; m_{\pi(n)}^l]$。该步骤将注意力密度最高的候选片段置于拼接序列的末端，最贴近 Prompt，充分利用了因果自注意力的近因偏置（Recency Bias）。
- **Top-$K$ 截断过滤（Filtering）**：仅提取末尾最相关的 $K$ 个记忆片段构建推理记忆：
  $$(\theta_n^p)^l = [m_{\pi(n-K+1)}^l; \dots; m_{\pi(n)}^l] \in \mathbb{R}^{N_K \times d}, \quad N_K = \sum_{k=n-K+1}^n L_{\pi(k)}$$
重排与过滤在临时张量级别完成，生成结束后即可释放，原持久化记忆池 $\theta_n$ 保持结构不变。

**3. 基于自信息的等比遗忘：满载时跨层同步清理**

当受限显存池达到上限容量 $N_{\max}$ 时，新加入片段将导致超出 $N_{\text{forget}} = N_{n-1} + |x_n| - N_{\max}$ 个状态。MemDefrag 抛弃了以往 MemoryLLM/M+ 各层独立随机丢弃隐状态的做法，采用协同各层的等比修剪：
- **配额等比分配**：各历史片段 $x_i$ 分配的遗忘状态数量与当前保留长度成正比：
  $$N_{\text{forget}, i} = \left\lfloor N_{\text{forget}} \cdot \frac{L_i}{N_{n-1}} \right\rfloor$$
  余数按照小数部分降序依次补齐。
- **基于自信息的标记筛选**：对每个保留 token 计算语言模型的自信息（负对数似然）：
  $$I(x_i^{(t)}) = -\log p_\phi(x_i^{(t)} \mid x_i^{(<t)})$$
  自信息越低代表该 token 预测确定性越高、冗余度越大。选取自信息最低的 $N_{\text{forget}, i}$ 个位置索引集合 $D_i$ 进行跨全层移除：
  $$D_i = \arg\text{topk}_{t \in \{1, \dots, L_i\}} \left( -I(x_i^{(t)}), N_{\text{forget}, i} \right)$$
  $$m_i^l \leftarrow m_i^l[\{1, \dots, L_i\} \setminus D_i, :], \quad L_i \leftarrow L_i - N_{\text{forget}, i}$$

---

## 关键设计对比

| 设计维度 | Vanilla 隐式记忆 | MemoryLLM / M+ | MemDefrag (本文) |
|---|---|---|---|
| **记忆更新机制** | 直接全量拼接追加 | 定长压缩池 (512:256) + 跨步持续训练 | 动态预充填 + 自信息等比裁剪 |
| **位置失真应对** | 无处理，位置畸变持续累积崩溃 | 依赖微调自更新前缀权重缓解 | 推理期按注意力密度重排序并紧靠 Prompt |
| **推理检索方式** | 全量隐状态无差别作为 Prefix | 全量前缀 + 外部辅助检索器 (M+) | 单层追踪信号直接排序过滤 Top-$K$ 片段 |
| **遗忘与剔除策略** | 无遗忘 (显存线性膨胀) | 各层独立随机丢弃隐向量 (破坏跨层一致性) | 全层一致按自信息 (Self-Information) 丢弃冗余 token |
| **额外训练需求** | 无 | 需多阶段持续微调/共训练检索器 | **完全免训练 (Training-Free, Plug-and-Play)** |

---

## 实验结果与分析

### 1. 知识保留性能评测（Knowledge Retention across 50 Steps）

在 NaturalQA 与 SQuAD 基准上进行 50 步知识更新测试（每步插入新文本并在步骤末尾评测最早插入的 $x_1$ 问答准确率），固定基座模型为 Llama-3.1-8B-Instruct，显存上限 $N_{\max} = 12,800$。

**不同记忆方法在各步的 QA 准确率对比（%）**：

| 数据集 | 方法 / 变体 | $n=10$ | $n=20$ | $n=30$ | $n=40$ | $n=50$ |
|---|---|:---:|:---:|:---:|:---:|:---:|
| **NaturalQA** | Vanilla (无整理) | 16.4 | 9.4 | 5.2 | 3.8 | 2.6 |
| | MemoryLLM (8B) | 23.4 | 18.2 | 18.4 | 18.0 | 17.4 |
| | M+ (8B) | 26.2 | 19.6 | 21.0 | 17.2 | 17.6 |
| | **MemDefrag (Top-1)** | 66.0 | 67.2 | **63.2** | **53.2** | **43.0** |
| | **MemDefrag (Top-2)** | **66.8** | **67.4** | 62.2 | 50.0 | 37.8 |
| | MemDefrag (Top-3) | 62.8 | 62.0 | 59.2 | 44.6 | 36.2 |
| | MemDefrag (Top-4) | 59.0 | 59.2 | 52.6 | 41.6 | 33.6 |
| **SQuAD** | Vanilla (无整理) | 32.8 | 19.0 | 12.4 | 8.2 | 5.6 |
| | MemoryLLM (8B) | 29.0 | 24.2 | 20.2 | 19.0 | 15.4 |
| | M+ (8B) | 44.0 | 36.4 | 33.2 | 29.6 | 20.2 |
| | **MemDefrag (Top-1)** | 76.6 | 67.6 | 54.2 | 35.0 | 21.6 |
| | **MemDefrag (Top-2)** | **78.2** | **74.0** | **60.8** | 40.0 | **27.2** |
| | MemDefrag (Top-3) | 76.8 | 73.8 | 60.2 | **41.6** | 25.0 |
| | MemDefrag (Top-4) | 72.0 | 73.0 | 59.2 | 37.2 | 23.2 |

*注：零记忆基线准确率（Borderline）在 NaturalQA 上为 14.6%，SQuAD 上为 7.4%。Vanilla 记忆在 20 步后即跌破基线，表明位置失真甚至破坏了模型固有的文本理解能力。*

### 2. LongBench 长上下文基准评估

在最大上下文长度为 16,384 tokens 的 LongBench 6 个数据集上，MemDefrag (Top-2) 与基线对比：

| 数据集 | 模型 / 方法 | String Match (%) | F1 Score | ROUGE-L | BERTScore |
|---|---|:---:|:---:|:---:|:---:|
| **2WikiMultihopQA** | MemoryLLM | 35.00 | 9.21 | 10.13 | 82.32 |
| | M+ | 35.60 | 9.41 | 9.79 | 81.81 |
| | **MemDefrag (Top-2)** | **36.00** | **9.51** | 9.53 | **83.82** |
| **HotpotQA** | MemoryLLM | 37.50 | 8.10 | 8.23 | 83.15 |
| | M+ | 38.00 | 8.56 | 8.34 | 82.84 |
| | **MemDefrag (Top-2)** | **39.00** | **8.88** | **8.43** | **84.22** |
| **MuSiQue** | MemoryLLM | 16.00 | 5.08 | 5.16 | 81.38 |
| | M+ | 19.50 | 6.03 | **5.84** | 81.37 |
| | **MemDefrag (Top-2)** | **20.00** | **6.16** | 5.65 | **83.49** |
| **MultiFieldQA-en** | MemoryLLM | 3.33 | 14.76 | 14.83 | **85.92** |
| | M+ | **6.00** | 14.11 | 14.41 | 85.06 |
| | **MemDefrag (Top-2)** | **6.00** | **15.74** | **15.51** | 85.37 |
| **NarrativeQA** | MemoryLLM | 9.84 | 3.37 | 3.79 | 81.27 |
| | M+ | 4.92 | 3.07 | 3.63 | 81.60 |
| | **MemDefrag (Top-2)** | **11.48** | **7.81** | **7.77** | **82.69** |
| **Qasper** | MemoryLLM | 17.77 | 8.58 | 8.14 | 81.81 |
| | M+ | 17.26 | 8.34 | 8.34 | 81.36 |
| | **MemDefrag (Top-2)** | **18.27** | **9.29** | **8.66** | **82.36** |

MemDefrag 在 24 项指标组合中赢得 20 项，显著超越专门训练过记忆更新模块的 MemoryLLM 和 M+。

### 3. 计算效率与峰值显存分析

在 50 步 NaturalQA / SQuAD 评测（步步生成、包含追踪与重排）下，各方法的单组平均耗时与峰值显存如下：
- **推理耗时对比**：
    - NaturalQA 耗时：Vanilla (59.30s) < MemoryLLM (64.19s) < **MemDefrag Top-1 (75.07s) < Top-2 (76.49s)** < M+ (87.24s) < MemDefrag Top-all (103.67s)。
    - SQuAD 耗时：Vanilla (60.11s) < MemoryLLM (65.71s) < **MemDefrag Top-1 (79.23s) < Top-2 (81.01s)** < M+ (88.98s)。
- **峰值显存对比（Llama-3.1-8B 在 12,800 tokens 记忆下）**：
    - 常驻基准显存（模型权重 + 12,800 隐状态池）：18.11 GB
    - Vanilla 全量隐状态注意力生成：23.03 GB（瞬时增量 +4.92 GB）
    - **MemDefrag (Top-2)**：**19.73 GB**（瞬时增量仅 +1.62 GB，相较 Vanilla 峰值显存节约 **14% / 3.30 GB**，低于 M+ 的 20.7 GB）。这是因为追踪前向在第 13 层即截断结束，后续完整生成仅在 Top-2 过滤后的少量隐状态前缀上执行。

### 4. 模型通用性与追踪层规律

跨多个模型架构的追踪层分析揭示了高度统一的中间层现象：
- **Llama-3.1-8B-Instruct**（共 32 层）：最优追踪层为 **第 13 层**（Top-2 准确率 94.7%）；
- **Qwen2.5-7B-Instruct**（共 28 层）：最优追踪层为 **第 14 层**（Top-2 准确率 95.2%）；
- **Mistral-7B-Instruct-v0.3**（共 32 层）：最优追踪层为 **第 15 层**（Top-2 准确率 96.6%）；
- **Gemma-2-9b-it**（共 42 层）：最优追踪层为 **第 15 层**（Top-2 准确率 99.3%）。
- **超大规模扩展性（24B–34B）**：在 Qwen2.5-32B、Mistral-Small-24B、Gemma-2-27B 和 Yi-1.5-34B 上，最优追踪层均稳定落在 $[L/3, L/2]$ 区间。在 50 步 NaturalQA 上，Top-1 准确率分别达到 35.0%、49.2%、43.4% 与 35.2%，而 Vanilla 基线全部跌至 0%–5%（除 Gemma-2-27B 维持 25.6% 外）。

---

## 局限性与讨论

1. **静态 Top-$K$ 截断阈值**：当前方案在推理全流程中采用固定的超参数 $K$（如 $K=2$）。虽然论文在绝大多数数据集和模型上证明了 $K=1$ 或 $2$ 已能捕获最优表现（因注意力集中带来的收益超过扩大候选池的收益），但在特定模型长期更新中（如 Gemma-2-9b 在 20 步之后 Top-1 出现下降需 Top-2 支撑），自适应判定 $K$（例如基于追踪层注意力密度分布的熵或陡峭度阈值）可能更具弹性。
2. **两阶段前向带来的追踪延迟**：尽管显存由于过滤生成得以压缩，但在生成之前必须针对全部已存记忆执行浅层追踪前向（至层 $l^*$），为单次 Prompt 推理带来了轻微的前置计算耗时（约占总时长的 15%–20%），后续可结合跨层跳过或粗粒度块稀疏进一步优化追踪效率。

<!-- RELATED:START -->

<div class="related-papers" markdown="1">

## 相关论文

- [\[ICML 2026\] IR3DE: A Linear Router for Large Language Models](../../ICML2026/llm_efficiency/ir3de_a_linear_router_for_large_language_models.md)
- [\[ACL 2026\] Lizard: An Efficient Linearization Framework for Large Language Models](../../ACL2026/llm_efficiency/lizard_an_efficient_linearization_framework_for_large_language_models.md)

</div>

<!-- RELATED:END -->
