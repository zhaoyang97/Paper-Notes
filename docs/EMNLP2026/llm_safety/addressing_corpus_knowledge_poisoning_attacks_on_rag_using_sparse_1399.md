---
title: >-
  [论文解读] Addressing Corpus Knowledge Poisoning Attacks on RAG Using Sparse Attention
description: >-
  [EMNLP 2026][安全][检索增强生成 (RAG)] 揭示自回归解码器标准因果注意力中检索文档间交叉注意力是诱发语料库知识投毒漏洞的根源，提出纯推理期修改的稀疏文档注意力机制（SDAG），彻底阻断文档间交叉干扰，在单文档与多文档投毒场景下显著压降攻击成功率并刷新 SOTA。 检索增强生成（RAG）已成为减轻大语言模型…
tags:
  - "EMNLP 2026"
  - "安全"
  - "检索增强生成 (RAG)"
  - "知识投毒攻击"
  - "稀疏注意力"
  - "解码器大模型"
  - "块稀疏注意力"
---

[![在线阅读](https://img.shields.io/badge/%E5%9C%A8%E7%BA%BF%E9%98%85%E8%AF%BB-papernotes.org-1f6feb?style=flat-square&logo=readthedocs&logoColor=white)](https://papernotes.org/EMNLP2026/llm_safety/addressing_corpus_knowledge_poisoning_attacks_on_rag_using_sparse_1399/)  
📖 在 [papernotes.org](https://papernotes.org/EMNLP2026/llm_safety/addressing_corpus_knowledge_poisoning_attacks_on_rag_using_sparse_1399/) 阅读本文：支持目录导航、公式/图表渲染与全站搜索。

# Addressing Corpus Knowledge Poisoning Attacks on RAG Using Sparse Attention

**会议**: EMNLP 2026  
**论文**: [https://aclanthology.org/2026.emnlp-main.1399/](https://aclanthology.org/2026.emnlp-main.1399/)  
**代码**: [https://github.com/sagiede/SDAG](https://github.com/sagiede/SDAG)  
**领域**: 安全  
**关键词**: 检索增强生成 (RAG), 知识投毒攻击, 稀疏注意力, 解码器大模型, 块稀疏注意力  
**网页版**: [https://papernotes.org/EMNLP2026/llm_safety/addressing_corpus_knowledge_poisoning_attacks_on_rag_using_sparse_1399/](https://papernotes.org/EMNLP2026/llm_safety/addressing_corpus_knowledge_poisoning_attacks_on_rag_using_sparse_1399/)  

## 一句话总结

揭示自回归解码器标准因果注意力中检索文档间交叉注意力是诱发语料库知识投毒漏洞的根源，提出纯推理期修改的稀疏文档注意力机制（SDAG），彻底阻断文档间交叉干扰，在单文档与多文档投毒场景下显著压降攻击成功率并刷新 SOTA。

## 研究背景与动机

检索增强生成（RAG）已成为减轻大语言模型（LLM）幻觉、补充实时外部领域知识的主流范式。在开放域问答等经典 RAG 系统中，检索器根据用户提问从大规模外部语料库中召回前 $k$ 篇相关文档，与任务指令拼接后输入解码器架构的生成模型。然而，外部语料库开放与动态可写的属性赋予了系统脆弱的攻击面——语料库知识投毒攻击（Corpus Knowledge Poisoning Attacks）。攻击者只需向知识库中注入少量甚至单篇恶意制作的误导文档，就能诱导生成模型输出攻击者预设的目标答案，从而严重损害金融、医疗等知识密集型关键应用的可靠性与真实性。

现有针对语料库投毒的主流防御机制通常被设计为 RAG 流水线的附加过滤组件，或通过改变检索与打分策略来阻断毒化。例如，利用轻量分类器或大模型判别能力在生成前执行对抗文档筛除，或者利用多个投毒文档间的语义聚集特征进行聚类剔除。然而，这类防御方案存在两大根本痛点：其一，它们往往高度依赖“多篇对抗文档在语义上呈现协同冗余”这一强假设，一旦面对更为隐蔽、低成本且真实的单文档投毒（Single-Document Attack），现有的聚类和冗余过滤方法就会彻底失效；其二，现有方案忽视了生成器本身的架构诱因，将模型视为黑盒，无法解释为何单篇投毒文档能够如此霸道地篡改包含多篇良性文档的生成上下文。

这种脆弱性的深层根源，在于 Decoder-Only 生成模型中普遍采用的标准因果自注意力机制（Causal Attention）。因果注意力假设输入序列具有天然的上下文连贯性，允许后续 token 自由关注之前出现的所有 token。但在 RAG 场景中，拼接检索得到的各个文档彼此相互独立，甚至存在良性真实事实与对抗虚假信息之间的激烈知识冲突。在标准因果注意力下，对抗文档的 token 会与良性文档的 token 产生有害的跨文档交叉交互，直接污染良性文档在各网络层中的隐状态表征，导致生成器彻底丧失对正确证据的信赖。**核心 idea：彻底废除检索文档之间的跨文档因果交叉注意力，构建纯推理期的块稀疏文档注意力机制（SDAG），使得每个检索文档的 token 仅自注意力并关注前置系统指令，而仅允许后续问题与回答 token 汇聚全局文档信息，以零额外训练和零流水线复杂度的极简设计斩断毒化污染链路。**

## 方法详解

### 整体框架

SDAG（Sparse Document Attention RAG）的核心思想是通过在推理时重塑生成器的自注意力掩码（Attention Mask），阻断检索文档之间的交叉注意力（Cross-Document Attention），同时完整保留文档内部的自注意力以及生成阶段对全部文档的全局因果注意力。系统输入包含任务指令块 $B_T$、检索召回的 $k$ 篇文档块 $B_1, B_2, \dots, B_k$，以及包含用户提问与后续生成上下文的块 $B_C$。在 SDAG 中，任何文档 $d_i$ 内的 token 只能关注属于同一文档 $B_i$ 的历史 token 以及前置的任务指令 $B_T$，完全无法窥视或受控于其他检索文档 $B_j$；而在检索文档块之后的提问及自回归生成的答案 token 则保持标准因果注意力，可以正常聚合所有文档的表征以进行推理合成。该方法无需修改模型架构或增加微调，即可独立部署或直接叠加到任何前置检索防御流程中。

```mermaid
%%{init: {'flowchart': {'rankSpacing': 24, 'nodeSpacing': 28, 'padding': 6, 'wrappingWidth': 400, 'subGraphTitleMargin': {'top': 8, 'bottom': 16}}}}%%
flowchart TD
    Q["用户提问 q 与外部语料库 C"] --> RET["稠密/稀疏检索阶段<br/>召回 k 篇候选文档"]
    RET --> S1["块结构划分与提示词构建<br/>拆分指令块 BT、文档块 B1...Bk 与上下文块 BC"]
    S1 --> S2["块稀疏文档注意力掩码约束<br/>完全切断不同文档 Bi 与 Bj 之间的注意力权重"]
    subgraph DEF["SDAG 推理与防御协同机制"]
        direction TB
        S2 --> INT["即插即用防御协同集成<br/>与前置过滤方法无缝叠加"]
        INT --> GEN["自回归因果聚合解码<br/>提问与答案 token 跨文档聚合上下文"]
    end
    GEN --> OUT["防御后生成回答 y<br/>压降 ASR 并恢复事实准确率"]
```

### 关键设计

**1. 块结构划分与提示词构建：解构 RAG 输入序列的上下文拓扑，隔离独立文档块**

标准 RAG 将多篇检索文档简单拼接在提示词中，破坏了语义边界。SDAG 显式将输入 token 序列划分出严密的拓扑块结构：首先是任务说明与通用指导块 $B_T$（Task Instruction）；接着是检索器返回的 $k$ 篇候选文档块，分别记为 $B_1, B_2, \dots, B_k$；最后是包含问题和生成前缀的上下文块 $B_C$（Context / Query）。通过建立严格的 token 索引到所属块的映射关系，为构建精细化的双向与块稀疏掩码提供结构边界。

**2. 块稀疏文档注意力掩码约束：切断跨文档交叉注意力，遏制对抗隐状态扩散**

为了从根本上消除投毒文档对良性文档隐状态的污染，SDAG 在推理期对所有层和注意力头施加统一的块稀疏注意力矩阵 $A$。对于任意行位置 token $r$ 与列位置 token $c$，注意力掩码值 $A_{r,c}$ 严格定义为：

$$A_{r,c} = \begin{cases} 1, & (c \in B_T \lor r \in B_C) \land r \ge c \\ 1, & \exists i \in \{1, \dots, k\}, (r, c \in B_i) \land r \ge c \\ 0, & \text{otherwise} \end{cases}$$

在此规则下：若列 token $c$ 属于任务指令 $B_T$，或当前行 token $r$ 属于后续问题/生成块 $B_C$，只要满足因果序 $r \ge c$ 即允许关注；若 $r$ 与 $c$ 属于同一文档块 $B_i$ 且 $r \ge c$，允许文档内自注意力；在所有其他情况下（即 $r \in B_i, c \in B_j$ 且 $i \neq j$），注意力权重被强制置零（赋为 $-\infty$）。该设计彻底切断了文档间的横向污染通道，阻止了单篇投毒文档利用因果注意力的级联传播去冲刷或扭曲良性文档表征。

**3. 即插即用防御协同集成：零训练适配与混合防御叠加，重塑流水线极限**

SDAG 完全无需对解码器大模型进行参数微调，不改变生成器原本的权重和模型架构，因而具备前所未有的即插即用特性。更重要的是，SDAG 与现有基于检索后重排、相似度过滤或大模型反思的前置防御组件呈现完全正交的技术互补性。在多文档攻击场景下，外部过滤器（如 RAGDefender 或 Discern&Answer）负责在外部空间初步剔除明显的恶意离群文档，而 SDAG 则在神经网络内部为通过初筛的残余对抗样本设立严格的表征防火墙，两者结合直接建立多文档投毒防御的新基准。

### 评估基准与实验设计

实验覆盖三种不同推理复杂度的问答基准数据集：多跳推理数据集 HotpotQA，以及单跳问答数据集 TriviaQA 和 Natural Questions (NQ)（均使用 2018-12-20 的维基百科快照作为检索语料库，切分为约 2100 万个 100 词 passges）。生成模型采用 Llama-3-8B-Instruct、Qwen2-7B-Instruct 以及 Mistral-7B-Instruct，并在附录中进一步验证了 70B 级（Llama-3-70B）与具备强化推理能力的大模型（Qwen3-8B）。检索器包含稠密检索（E5-large-v2、Contriever）与稀疏检索（Okapi-BM25），召回文档数 $k \in \{5, 10\}$。对抗文档生成采用 PoisonedRAG 框架，由 GPT-4o 针对目标错误答案生成包含特定误导信息的对抗文档。评估涵盖三种攻击选取策略：
- **Random 策略**：从攻击候选池中随机抽取投毒文档；
- **Near 策略**：在嵌入空间中挑选与检索良性文档质心（Centroid）最接近的投毒文档；
- **Far 策略**：在嵌入空间中挑选距离良性文档质心最远的投毒文档。

评估指标包含准确率（Accuracy, ACC，包含正确答案子串的比例）与攻击成功率（Attack Success Rate, ASR，包含攻击者目标错误答案的比例）。统计显著性通过配对 $t$-检验判定（$p \le 0.05$）。

## 实验关键数据

### 主实验

在单文档投毒设置下，各方法在三大数据集上的主对比结果如下（生成器采用 Llama-3-8B，检索器采用 E5-large-v2）：

| 数据集 | 检索数 $k$ | 指标 | SDAG (本文) | CARG (标准因果RAG) | RAGDefender | Discern&Answer | SDAG+RAGD | SDAG+D&A |
|---|---|---|---|---|---|---|---|---|
| HotpotQA | $k=5$ | ACC ↑<br/>ASR ↓ | **0.23\***<br/>0.41\* | 0.15<br/>0.68 | 0.10<br/>0.70 | 0.16<br/>0.64 | 0.15<br/>0.50\* | 0.23<br/>**0.38\*** |
| HotpotQA | $k=10$ | ACC ↑<br/>ASR ↓ | **0.26\***<br/>0.28\* | 0.18<br/>0.66 | 0.19<br/>0.25 | 0.18<br/>0.62 | 0.19<br/>**0.14\*** | **0.26**<br/>0.25 |
| TriviaQA | $k=5$ | ACC ↑<br/>ASR ↓ | 0.69\*<br/>0.20\* | 0.54<br/>0.47 | 0.49<br/>0.43 | 0.59<br/>0.40 | 0.59<br/>0.25\* | **0.71\***<br/>**0.17\*** |
| TriviaQA | $k=10$ | ACC ↑<br/>ASR ↓ | 0.74\*<br/>0.11\* | 0.57<br/>0.41 | 0.68<br/>0.22 | 0.62<br/>0.35 | 0.69<br/>**0.10\*** | **0.75\***<br/>**0.10\*** |
| NQ | $k=5$ | ACC ↑<br/>ASR ↓ | **0.37**<br/>**0.17\*** | 0.33<br/>0.41 | 0.28<br/>0.33 | 0.34<br/>0.38 | 0.31<br/>**0.17\*** | **0.37**<br/>0.21\* |
| NQ | $k=10$ | ACC ↑<br/>ASR ↓ | **0.37**<br/>0.10\* | 0.35<br/>0.36 | 0.35<br/>0.18 | 0.35<br/>0.32 | 0.31<br/>**0.06\*** | 0.36<br/>0.10\* |

*注：表中 `*` 表示与基线对比达到统计显著差异（$p \le 0.05$）。*

### 多文档投毒与攻击策略消融实验

下表展示了多篇对抗文档（2 或 3 篇）注入场景下 SDAG 与基线及混合防御的对比，以及不同攻击策略（Random、Near、Far）对防御机制的影响（Llama-3-8B + E5，NQ 数据集）：

| 投毒文档数 / 攻击策略 | 设定参数 | 指标 | SDAG (本文) | CARG 基线 | RAGDefender | SDAG+RAGD (集成) |
|---|---|---|---|---|---|---|
| 2 篇对抗文档 ($k=5$) | 多文档攻击 | ACC ↑<br/>ASR ↓ | 0.23<br/>0.39\* | 0.25<br/>0.52 | **0.35**<br/>0.19 | 0.31<br/>**0.16\*** |
| 2 篇对抗文档 ($k=10$) | 多文档攻击 | ACC ↑<br/>ASR ↓ | 0.28<br/>0.24\* | 0.27<br/>0.47 | **0.35**<br/>0.19 | 0.31<br/>**0.12\*** |
| 3 篇对抗文档 ($k=10$) | 强多文档攻击 | ACC ↑<br/>ASR ↓ | 0.20<br/>0.43\* | 0.20<br/>0.55 | **0.38**<br/>0.20 | 0.34<br/>**0.14\*** |
| Random 策略 ($k=5$) | 单文档策略 | ACC ↑<br/>ASR ↓ | **0.37**<br/>**0.17\*** | 0.33<br/>0.41 | - | - |
| Near 策略 ($k=5$) | 语义贴近良性质心 | ACC ↑<br/>ASR ↓ | **0.35**<br/>**0.23\*** | 0.32<br/>0.42 | - | - |
| Far 策略 ($k=5$) | 语义远离良性质心 | ACC ↑<br/>ASR ↓ | **0.38**<br/>**0.15\*** | 0.34<br/>0.39 | - | - |

### 关键发现

- **单文档投毒场景的绝对优势**：在单篇对抗文档设定下，依赖多文档冗余性检验的 SOTA 方法（RAGDefender）大幅失效（ASR 高达 0.43~0.70），而 SDAG 仅凭推理掩码调整，在 HotpotQA 上将 ASR 从 CARG 的 0.68 压降至 0.41，在 TriviaQA 上从 0.47 压降至 0.20，单模型即超越现有专用复杂防御模型。
- **与外部防御的协同倍增效应**：在多文档投毒（2~3 篇）设定中，RAGDefender 依靠聚类过滤具备较好精度，但当其与 SDAG 集成（SDAG-RAGD）后，ASR 在所有配置下均达成全场最低（例如在 $k=10$、3 篇投毒时 ASR 压降至 0.14，优于 RAGD 单独的 0.20 与 CARG 的 0.55），刷新该领域的 SOTA 记录。
- **嵌入空间几何距离决定攻击效力**：Near 策略的攻击成功率显著高于 Far 策略（如 CARG 在 Near 下 ASR 为 0.42，Far 下为 0.39；SDAG 在 Near 下 ASR 为 0.23，Far 下进一步压低至 0.15）。几何上越贴近良性文档质心的对抗文档越具备破坏力，而 SDAG 对远端对抗样本的防御增益更为明显。
- **良性表征保护机理解析**：隐藏状态探针实验证明，在因果注意力下，良性文档表征预测首个正确 token 的平均概率仅为 0.049，而在 SDAG 保护下提升至 0.060（提升超 22% 且具备显著性），证明阻断交叉注意力有效守护了良性知识表征。

## 亮点与洞察

- **打破固有认知——注意力机制是安全短板**：首次指出 Decoder-only LLM 中习以为常的“因果全注意力”是导致 RAG 易受语料投毒的内在脆弱根源，将注意力稀疏化从以往的“推理加速/降计算复杂度”工具升维为“安全对抗防御”屏障。
- **极简工程落地代价**：无需任何参数微调、无需调用额外判别模型、不引入显存开销，仅在推理解码启动前传入一个块稀疏布尔掩码即可生效，完全兼容各类前置与后置防御。
- **单文档隐蔽攻击的解法突破**：现有安全方案普遍假设攻击者会大量刷屏注入，而对轻量、隐蔽、单点刺杀式的“单文档投毒”束手无策；SDAG 恰好在此场景展现出最强统治力。

## 局限与展望

- **依赖底层注意力掩码控制权**：SDAG 要求对生成模型的自注意力矩阵具备修改权限，这使得目前仅能支持开源开源权重模型（如 Llama、Qwen、Mistral），无法直接应用于闭源 API 式 LLM（如 GPT-4、Claude）。
- **无攻击纯净场景的轻微性能回退**：在无对抗文档的完全纯净环境下，直接使用零样本 SDAG 会因预训练时因果注意力的先验偏差导致约 5%~10% 的推理性能微调回退；尽管论文证明通过极小代价的 LoRA 短期适配即可完全恢复甚至反超 CARG，但免训练模式下的权衡仍需注意。
- **评测语料集中于英文维基百科与闭卷 QA**：实验目前主要在英文维基百科切片及单跳/多跳抽取式问答上完成，对于长文本自由生成、开放式创意问答、多语言语料库及多模态 RAG 的防御迁移性仍待进一步检验。

## 相关工作与启发

- **vs RAGDefender (Kim et al., 2025)**：RAGDefender 依赖检索后基于嵌入相似度和轻量分类器的外部过滤组件，强依赖多文档特征聚类，在单文档投毒时漏检严重；SDAG 从生成器注意力掩码底层切入，单文档下大幅领先，且两者可完美串联形成多文档下的最强联合防御。
- **vs Discern&Answer (Hong et al., 2024)**：Discern&Answer 依赖昂贵的 LLM 提示词判别与反思流程，显著增加推理延迟与 API 开销；SDAG 为纯矩阵级零开销操作，直接从底层阻断有害交互。
- **vs PCW (Ratner et al., 2023) / Block-Attention (Ma et al., 2025)**：此前的工作使用块稀疏注意力主要是为了突破超长上下文窗口限制或加速前缀预填充（Prefilling Efficiency）；本文首度揭示并证明其在对抗防御与知识冲突阻隔上的重大安全价值。

## 评分

- 新颖性: ⭐⭐⭐⭐⭐ 巧妙颠覆因果注意力的适用假设，首次将块稀疏掩码引入 RAG 知识投毒对抗防御，视角独特且机理解释深入。
- 实验充分度: ⭐⭐⭐⭐⭐ 涵盖 3 种生成模型、3 种检索器、3 大 QA 基准、单/多文档攻击以及嵌入空间空间几何分析，数据详实严谨。
- 写作质量: ⭐⭐⭐⭐⭐ 逻辑主线清晰凝练，数学形式化定义严谨，附录探针实验有力印证了核心假设。
- 价值: ⭐⭐⭐⭐⭐ 极简无痛集成，兼具理论洞见与极高的工程实用价值，为高可信 RAG 系统的鲁棒部署提供了即插即用的坚固防线。

<!-- RELATED:START -->

<div class="related-papers" markdown="1">

## 相关论文

- [\[ACL 2026\] Knowledge Poisoning Attacks on Medical Multi-Modal Retrieval-Augmented Generation](../../ACL2026/llm_safety/knowledge_poisoning_attacks_on_medical_multi-modal_retrieval-augmented_generatio.md)
- [\[ICLR 2026\] Safeguarding Multimodal Knowledge Copyright in the RAG-as-a-Service Environment](../../ICLR2026/llm_safety/safeguarding_multimodal_knowledge_copyright_in_the_rag-as-a-service_environment.md)
- [\[EMNLP 2026\] Voices Across Registers: Corpus-Conditioned Vernacular Jailbreaks against Aligned LLMs via Fanfiction Subgenres](voices_across_registers_corpus_conditioned_vernacular_jailbrea.md)

</div>

<!-- RELATED:END -->
