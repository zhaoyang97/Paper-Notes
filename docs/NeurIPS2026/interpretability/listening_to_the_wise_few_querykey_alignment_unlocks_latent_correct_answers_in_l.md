---
title: >-
  [论文解读] Listening to the Wise Few: Query–Key Alignment Unlocks Latent Correct Answers in Large Language Models
description: >-
  [NeurIPS 2026][可解释性][大语言模型] 揭示大语言模型中间层存在具有普适选择能力的“选择-复制头”，提出剥离旋转位置编码的 Query-Key (QK) 评分机制，直接从注意力交互中无痛提取出被解码层覆盖的潜在正确答案。 多项选择问答（MCQA）是大语言模型常识推理、阅读理解和综合知识评测的核心基准…
tags:
  - "NeurIPS 2026"
  - "可解释性"
  - "大语言模型"
  - "机制可解释性"
  - "注意力头"
  - "多项选择问答"
  - "查询-键对齐"
---

[![在线阅读](https://img.shields.io/badge/%E5%9C%A8%E7%BA%BF%E9%98%85%E8%AF%BB-papernotes.org-1f6feb?style=flat-square&logo=readthedocs&logoColor=white)](https://papernotes.org/NeurIPS2026/interpretability/listening_to_the_wise_few_querykey_alignment_unlocks_latent_correct_answers_in_l/)  
📖 在 [papernotes.org](https://papernotes.org/NeurIPS2026/interpretability/listening_to_the_wise_few_querykey_alignment_unlocks_latent_correct_answers_in_l/) 阅读本文：支持目录导航、公式/图表渲染与全站搜索。

# Listening to the Wise Few: Query–Key Alignment Unlocks Latent Correct Answers in Large Language Models

**会议**: NeurIPS 2026  
**arXiv**: [2410.02343](https://arxiv.org/abs/2410.02343)  
**代码**: [https://github.com/applied-ai-institute/wise-few](https://github.com/applied-ai-institute/wise-few)  
**领域**: 可解释性  
**关键词**: 大语言模型, 机制可解释性, 注意力头, 多项选择问答, 查询-键对齐  
**网页版**: [https://papernotes.org/NeurIPS2026/interpretability/listening_to_the_wise_few_querykey_alignment_unlocks_latent_correct_answers_in_l/](https://papernotes.org/NeurIPS2026/interpretability/listening_to_the_wise_few_querykey_alignment_unlocks_latent_correct_answers_in_l/)  

## 一句话总结
揭示大语言模型中间层存在具有普适选择能力的“选择-复制头”，提出剥离旋转位置编码的 Query-Key (QK) 评分机制，直接从注意力交互中无痛提取出被解码层覆盖的潜在正确答案。

## 研究背景与动机
多项选择问答（MCQA）是大语言模型常识推理、阅读理解和综合知识评测的核心基准。传统评测主要依赖模型最终输出的选项字符概率（多项选择提示）或直接生成文本，但在实际场景中，模型常常受困于严格的输出格式约束、位置偏差（如倾向于选 A 或 D）以及表层提示敏感性。大量较小模型在零样本场景下，甚至因为格式对齐不足或回答前冗余解释而导致评测准确率严重失真，迫使研究者引入繁复的少样本提示或依赖外部判别模型进行评估。

更深层次的矛盾在于：模型最终输出层给出的错误答案，并不意味着其内部表征缺乏正确知识。过去的机制可解释性工作多依赖线性探针或输出反向投影，观察到底层或中间层富含语义信息，但未能解释注意力机制内部如何具体路由和遴选选项，且难以直接将内部表征转化为确定性的预测决策。另一方面，经典的归纳头（induction heads）和拷贝抑制头主要依赖相对位置序列重现，受旋转位置编码（RoPE）的位置偏移干扰严重，无法解释跨语种、无表层词重叠以及任意选项乱序下的纯语义选择机制。

本文的切入角度是转向白盒机制可解释性，考察注意力头中查询向量（Query）与键向量（Key）的未加权交互。**核心 idea：大模型中间层存在一类通用的选择-复制头（Select-and-Copy Heads），其在去除旋转位置编码后的 Query-Key 点积（QK-score）能纯粹依据语义匹配正确选项，且无需解码即可直接解锁模型内部被高层覆盖的潜在正确答案。**

## 方法详解

### 整体框架
在标准多项选择设定中，输入序列包含上下文/问题 $q$、选项内容 $o = \{o_1, \dots, o_n\}$ 以及选项标签 $d = \{d_1, \dots, d_n\}$。整个方法由四个阶段组成：定位选项代表元（Option-Representative Token）、计算未加权且剥离位置编码的 QK 评分、多策略注意力头筛选，以及基于 argmax 的无解码答案抽取。

```mermaid
%%{init: {'flowchart': {'rankSpacing': 24, 'nodeSpacing': 28, 'padding': 6, 'wrappingWidth': 400}}}%%
flowchart TD
    A["输入序列：问题 + 选项 A-F + 结尾引导词"] --> B["选项代表元定位<br/>提取每个选项尾部换行符/标点"]
    B --> C["未加权 QK 评分计算<br/>剥离 RoPE 计算序列尾 query 与选项 key 点积"]
    C --> D["注意力头选择机制<br/>验证集筛选 / 合成数据无监督 HeadScore"]
    D --> E["无解码答案抽取<br/>通过 argmax 直接输出高分选项"]
```

### 关键设计
**1. 选项代表元定位：捕获各选项完整语义的汇聚锚点**
自回归 Transformer 的因果注意力特性决定了选项的语义信息会随序列向前汇聚。实验表明，直接对选项内容所有 token 进行均值池化会导致语义稀释，而在零样本设定下选项标签自身尚未沉淀内容信息。因此，本文选取每个选项文本之后的行尾换行符 token（`\n`）作为该选项的代表元 $t_i$（在特定格式下也可选用选项结尾标点）。代表元充当了该选项内部特征的“汇总记忆单元”，各层注意力机制只需与这些代表元交互即可调取该选项的高层表征。

**2. 剥离旋转位置编码的 QK-score 计算：消除相对距离偏差的语义对齐**
现代 LLM 普遍引入旋转位置编码（RoPE），使得标准的注意力分数强力偏向较近的 token 或固定距离模式，破坏了远距离选项之间的公平语义比较。为消除这一结构性偏差，本文提出 Query–Key (QK) 分数：对于第 $l$ 层第 $h$ 个注意力头，计算整段序列末尾 token（提示词最后位置 $N$）的 query 向量与第 $i$ 个选项代表元 $t_i$ 的 key 向量在**应用 RoPE 变换前**的内积：
$$S^{(l,h)}_{QK}(d_i) = {\bm{q}}_N^{(l,h)\top}{\bm{k}}_{t_i}^{(l,h)}, \quad i \in \{1, 2, \dots, n\}$$
该内积未经过 Softmax 归一化，也未混合相对距离衰减，直接反映了末尾生成槽位对该选项语义的纯内生亲和度。最终答案由 $\hat{d} = \arg\max_{d_i} S^{(l,h)}_{QK}(d_i)$ 确定。

**3. 多策略注意力头选择与无监督 HeadScore：跨任务普适性沉淀**
并非所有注意力头都负责选项遴选。为找到高效的“智者之头”，本文提出了三种互补的筛选策略：
- **小样本验证集筛选（Supervised Top Heads）**：在仅占 5% 样本的验证集 $\mathcal{D}_{val}$ 上评估各头的 QK 准确率，发现中间层（例如 LLaMA-3.1-8B 的第 16-18 层）存在一小组核心头，如 (16, 19)、(17, 26)、(17, 29) 和 (18, 9)，在所有真实数据集上均显著击败全模型基线。
- **简单合成数据初筛（Simple Synthetic Dataset, SSD）**：构造完全无需事实知识的单词匹配任务（如“哪个选项对应 optimal？”），选出在多语种和不同选项数量下均保持近乎 100% 准确率的头，直接零样本迁移至真实场景。
- **无监督注意力度量（Unsupervised HeadScore）**：在无标签数据 $\hat{\mathcal{D}}$ 上，通过度量注意力在选项代表元上的平均聚集程度及其在各个选项之间的选择方差，构建无监督打分公式：
$$\text{HeadScore} = \left(\frac{1}{|\hat{\mathcal{D}}|}\sum_{\hat{\mathcal{D}}}\sum_{i=1}^n a_{N, t_i}\right) \left(\frac{1}{|\hat{\mathcal{D}}|}\mathbb{I}\{\arg\max_i(a_{N, t_i}) \neq \hat{i}\}\right)$$
其中 $\hat{i}$ 为该头出现频次最高的选项模式。该指标无需任何真实标签，即可精准检出监督评估中位于 top-1% 的核心稳定头。

**4. 引入虚构选项的“不确定性吸收池”：隔离退化注意力头**
为过滤只具备形式化模式而非真实推理能力的头，输入选项中人工追加了两个固定干扰项：“E. I don’t know.” 与 “F. None of the above.”。这两个选项不具备真实正解属性，但在模型遇到困难时充当“不确定性吸收池（Uncertainty Sinks）”。这种设计使得退化头（如总是盲目选择末尾选项或固定选项的头）在评估中暴露崩溃，而真正具备语义理解与匹配能力的“选择-复制头”准确率几乎不受影响。

### 一个完整示例
以 MMLU 中的典型单选题为例：
- 输入提示：`Question: Where is the Louvre museum?\nOptions:\nA. Paris.\nB. Lyon.\nC. Geneva.\nD. Vichy.\nE. I don’t know.\nF. None of the above.\nAnswer:`
- 序列结尾位置 $N$ 位于 `Answer:` 的最后一个 token。
- 选项代表元 $t_1, \dots, t_6$ 分别对应选项 A 到 F 结尾的 `\n`。
- 提取 LLaMA-3.1-8B 中间层代表头（例如第 17 层第 26 头）在 RoPE 之前的查询向量 ${\bm{q}}_N^{(17, 26)}$ 与各个键向量 ${\bm{k}}_{t_i}^{(17, 26)}$ 计算点积。
- 点积结果显示 $S_{QK}(B) \approx S_{QK}(C) < S_{QK}(A)$，且选项 A 的 QK 显著高于其余选项；直接输出 $\arg\max$ 为 A（Paris），绕过了最终解码层可能产生的偏置或生成退化。

## 实验关键数据

### 主实验
在 0-shot 设定下，对比标准生成输出（Baseline）与单一验证头 QK-score 在 MMLU、CosmosQA、HellaSwag 和 HaluDialogue 上的准确率（Acc）以及选项置换稳定性（Permutation Accuracy, PA，即选项随机打乱前后均答对的比例）。

| 模型 | 评测基准 | Baseline Acc (%) | Baseline PA (%) | QK-score Acc (%) | QK-score PA (%) | 提升 (Acc / PA) |
|---|---|---|---|---|---|---|
| LLaMA-3.1-8B | MMLU | 59.1 | 48.6 | 62.5 | 50.7 | +3.4 / +2.1 |
| LLaMA-3.1-8B | Cosmos QA | 80.7 | 73.1 | 84.2 | 78.6 | +3.5 / +5.5 |
| LLaMA-3.1-8B | HellaSwag | 39.2 | 22.5 | 64.0 | 54.3 | +24.8 / +31.8 |
| LLaMA-3.1-8B | HaluDialogue | 51.5 | 36.6 | 56.1 | 41.1 | +4.6 / +4.5 |
| LLaMA-3.1-70B | MMLU | 72.9 | 65.7 | 75.9 | 68.5 | +3.0 / +2.8 |
| LLaMA-3.1-70B | Cosmos QA | 88.9 | 85.7 | 91.3 | 87.4 | +2.4 / +1.7 |
| LLaMA-3.1-70B | HellaSwag | 69.5 | 59.6 | 85.2 | 78.0 | +15.7 / +18.4 |
| LLaMA-3.1-70B | HaluDialogue | 18.9 | 11.8 | 68.7 | 56.3 | +49.8 / +44.5 |

### 消融与错误条件分析
在 DeepSeek-R1-Distill-Qwen-7B 上的 0-shot 条件错误分析（验证单头 QK-score 与模型最终输出的重叠与互补情况）：

| 评测数据集 | 双正确 (Both ✓) | QK正确 / 基线错误 (QK ✓, Base ×) | 基线正确 / QK错误 (Base ✓, QK ×) | 双错误 (Both ×) | 修复破坏比 (Destroy / Repair) |
|---|---|---|---|---|---|
| MMLU | 61.09% | 7.99% | 6.07% | 24.85% | 1.32 : 1 |
| CosmosQA | 79.26% | 8.64% | 2.64% | 9.46% | 3.27 : 1 |
| HellaSwag | 76.69% | 5.91% | 5.26% | 12.14% | 1.12 : 1 |
| HaluDialogue | 48.06% | 15.07% | 6.44% | 30.43% | 2.34 : 1 |

### 关键发现
- **中间层与高层的知识割裂**：在 HellaSwag 和 HaluDialogue 上，Baseline 错误中高达 24.3%～47.7% 的样本，其中间层 QK-score 早已正确命中；表明模型并非欠缺常识推理能力，而是后期层未能有效将这一判断汇聚巩固并映射到输出 Logits。
- **因果必要性验证**：针对检出的选择-复制头实施零消融（Zero-Ablation）实验，模型在 MCQA 上的准确率瞬间崩塌至随机猜测水平，而等量随机头消融仅导致极小性能波动，证明这批特定头在决策链条中具有因果核心地位。
- **中继深度特征轨迹**：层间轨迹分析显示，浅层（$\rho \approx 0.15$）主要呈现固定位置偏置（全选 A）；中间层（$\rho \approx 0.43$）不确定性吸收选项 F 达到峰值；后三分之一网络（$\rho \ge 0.68$）各头开始产生共识，而基线出错的典型特征正是后期层共识度急剧降低（无明显模态选项）。

## 亮点与洞察
- 发现大语言模型内建的“内生多数派/智者”，通过未变形的 QK 点积即可无监督探针式提取出高质量答案，避免了传统 Logit 评测中的位置与格式干扰。
- 明确了旋转位置编码（RoPE）对语义比较的副反应——在推断语义亲和度时，剥离位置编码的 QK 计算显著优于考虑位置旋转的标准注意力权重，还原了跨越长短距离选项的真实语义契合度。
- 提出的无监督 HeadScore 仅依赖无标注数据的注意力统计量，无需金标即可准确定位全模型中最稳定的推理头，为黑盒模型白盒评测与模型压缩剪枝提供了即插即用的轻量化指标。

## 局限与展望
- 依赖模型内部白盒权重与注意力矩阵访问，无法直接应用于闭源 API 驱动的商业模型。
- 当前方法高度依赖标准选择题代表元（换行符）的因果归纳结构，在自由长文本生成、数学公式推导等非多项选择任务上的扩展机制仍待探索。
- 尽管 QK-score 本身比基线显著稳定，但在某些特定头中仍会继承微弱的字母偏置，结合 Logit 级消偏方法（如 PriDe）的端到端联合校准是未来可行的优化路径。

## 相关工作与启发
- **vs 归纳头与电路分析 (Olsson et al. / Elhage et al.)**：归纳头核心在于基于序列前文 token 模式实现顺序拷贝，受相对位置影响极大；本文的选择-复制头面向抽象语义匹配，在词面零重叠、多语种甚至选项打乱下仍稳定运作，依赖剥离 RoPE 后的原始语义内积。
- **vs Logit 消偏方法 (PriDe / Zheng et al.)**：PriDe 等方法属于后处理方案，通过对最终 Logits 在不同置换下重新加权来抑制位置偏差；QK-score 是直接从前向传播中间层窃听内部决策，两者在机制上正交且互补。
- **vs 完形填空式评估 (Cloze Prompting / Robinson & Wingate)**：完形填空容易遭遇表面形式导致的“概率窃取”效应；QK-score 将语义判定与文本生成解耦，有效缓解了格式坍缩问题。

## 评分
- 新颖性: ⭐⭐⭐⭐⭐ 巧妙跳过解码层直接利用中间层去RoPE的QK内积提取隐式答案，角度新颖且机制剖析透彻。
- 实验充分度: ⭐⭐⭐⭐⭐ 涵盖 24 个模型家族（1.5B 到 72B 参数）、4 种语言的合成基准与真实问答数据集，消融与因果验证严密。
- 写作质量: ⭐⭐⭐⭐⭐ 逻辑结构严谨，理论阐述与实验统计紧密呼应，可视化分析极具说服力。
- 价值: ⭐⭐⭐⭐⭐ 为大模型机制可解释性、无痛提示推理增强以及推理头量化剪枝提供了重要工具和理论洞察。

<!-- RELATED:START -->

<div class="related-papers" markdown="1">

## 相关论文

- [\[NeurIPS 2026\] Listening to the Wise Few: Query-Key Alignment Unlocks Latent Correct Answers in Large Language Models](listening_to_the_wise_few_query-key_alignment_unlocks_latent_correct_answers_in_.md)
- [\[NeurIPS 2026\] Can Large Language Models Develop Gambling Addiction?](https://papernotes.org/NeurIPS2026/interpretability/can_large_language_models_develop_gambling_addiction/)
- [\[NeurIPS 2026\] Understanding the Interplay between Memorization and Learning in Large Language Models](understanding_the_interplay_between_memorization_and_learning_in_large_language_.md)
- [\[NeurIPS 2026\] Eliciting Secret Knowledge from Language Models](eliciting_secret_knowledge_from_language_models.md)
- [\[NeurIPS 2026\] Mechanistic Interpretability with Sparse Autoencoder Neural Operators](https://papernotes.org/NeurIPS2026/interpretability/mechanistic_interpretability_with_sparse_autoencoder_neural_operators/)

</div>

<!-- RELATED:END -->
