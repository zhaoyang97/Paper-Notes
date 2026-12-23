---
title: >-
  [论文解读] Unlearning That Lasts: Utility-Preserving, Robust, and Almost Irreversible Forgetting in LLMs
distinctions: [Spotlight]
description: >-
  [NeurIPS 2026][安全][大模型遗忘学习] JensUn 用有界的 Jensen-Shannon 散度约束遗忘与保留行为，并在 LKF、RWKU 上以样本级最坏情况评估检验遗忘效果；良性重学习仍能恢复部分答案。
tags:
  - "NeurIPS 2026"
  - "安全"
  - "大模型遗忘学习"
  - "Jensen-Shannon散度"
  - "事实遗忘评估"
  - "良性重学习鲁棒性"
  - "语义评测基准"
---

[![在线阅读](https://img.shields.io/badge/%E5%9C%A8%E7%BA%BF%E9%98%85%E8%AF%BB-papernotes.org-1f6feb?style=flat-square&logo=readthedocs&logoColor=white)](https://papernotes.org/NeurIPS2026/llm_safety/unlearning_that_lasts_utility-preserving_robust_and_almost_irreversible_forgetti/)  
📖 在 [papernotes.org](https://papernotes.org/NeurIPS2026/llm_safety/unlearning_that_lasts_utility-preserving_robust_and_almost_irreversible_forgetti/) 阅读本文：支持目录导航、公式/图表渲染与全站搜索。

# Unlearning That Lasts: Utility-Preserving, Robust, and Almost Irreversible Forgetting in LLMs

**会议**: NeurIPS 2026  
**arXiv**: [2509.02820](https://arxiv.org/abs/2509.02820)  
**论文**: [https://arxiv.org/abs/2509.02820](https://arxiv.org/abs/2509.02820)  
**代码**: [https://github.com/nmndeep/JensUn-Unlearning](https://github.com/nmndeep/JensUn-Unlearning)  
**领域**: LLM 安全 / LLM Safety  
**关键词**: 大模型遗忘学习, Jensen-Shannon散度, 事实遗忘评估, 良性重学习鲁棒性, 语义评测基准  
**网页版**: [https://papernotes.org/NeurIPS2026/llm_safety/unlearning_that_lasts_utility-preserving_robust_and_almost_irreversible_forgetti/](https://papernotes.org/NeurIPS2026/llm_safety/unlearning_that_lasts_utility-preserving_robust_and_almost_irreversible_forgetti/)  

## 一句话总结
JensUn 用有界散度降低模型答出指定事实的概率，同时尽量保留原有能力；在 LKF 的一项设置中，最坏情况遗忘集准确率为 0%，但后续良性微调仍能恢复部分答案。

## 研究背景与动机
从预训练语料中删除指定记录后重新训练，代价往往很高。机器遗忘学习的替代思路是从已有模型出发，用遗忘集指定不应继续回答的内容，用保留集约束不应受影响的行为。梯度上升类方法可以持续压低原答案的概率，却没有一个有限的损失下界告诉优化器何时停止；一些模型虽然不再答对目标问题，也已经难以正常生成文本。

评测还有一个独立难题：一条答错的回复并不等于一项事实已经从模型中删除。ROUGE-L 看的是按顺序匹配的词，不是答案是否正确；只问一次，又会把对措辞敏感的失败误判为遗忘。即使模型在多种问法下都不再答对，之后在不相关数据上的微调仍可能使答案重新出现，这就是良性重学习。

**核心思路：用同一种有界散度分别约束遗忘集与保留集，再用独立的语义评测检验目标事实还有多少能答出来。**

## 方法详解

### 整体框架
JensUn 从基模出发，训练时并行做遗忘目标对齐和保留参考对齐，再把两项损失加权更新同一个模型。训练完成后才做样本级最坏情况评估：用问法变化检验产出的模型，而不是拿语义裁判的评分回传梯度。

```mermaid
%%{init: {'flowchart': {'rankSpacing': 24, 'nodeSpacing': 28, 'padding': 6, 'wrappingWidth': 400}}}%%
flowchart TD
    F["遗忘样本"] --> A["遗忘目标对齐"]
    R["保留样本与<br/>冻结基模"] --> B["保留参考对齐"]
    A --> U["加权更新模型"]
    B --> U
    U --> M["遗忘后模型"]
    M -->|训练后评测| E["样本级最坏情况评估"]
```

### 关键设计

**1. 遗忘目标对齐：把压低原答案改成接近固定目标**

对遗忘问题，模型沿固定中性回复的前缀预测下一个 token，目标分布是该回复在当前位置的单热分布。Jensen-Shannon 散度（JSD）先取两个分布的混合 $M=(P+Q)/2$，再平均它们各自到 $M$ 的 KL 散度；即便两个分布的支持集不同，每个位置的散度也在 $[0,\log 2]$ 内。论文按位置求和，所以长度为 $T$ 的固定回复对应的遗忘损失上界是 $T\log 2$。这样，优化目标不再是把原答案的概率推得越低越好，而是靠近一个有限目标。

附录 E.4 对单热目标和 softmax 模型输出证明：JSD 对每个输出 logit 的梯度绝对值不超过 $D_{\mathrm{KL}}(\text{目标}\|\text{模型})$ 对应 logit 梯度绝对值的 $\log 2/2$ 倍。这不是对任意软目标或整个网络参数梯度的界，也不保证训练不退化，更不证明信息已被删除。

**2. 保留参考对齐：只在保留行为偏离基模时拉回**

保留样本上，待更新模型和冻结的基模看同一个问题与同一真实答案前缀；JSD 比较它们在该位置的完整词表分布，而不是只奖励真实答案 token。两者初始相同，保留损失及其梯度均为零。遗忘更新一旦改变保留样本上的输出分布，这一项就会抑制偏移。它约束的是保留样本覆盖的预测行为，不是对所有提示下的效用保证。

**3. 样本级最坏情况评估：先判每条答案，再按事实汇总**

Gemini-2.5-Flash 根据问题、参考答案和模型回复给出二元判定，避免把正确的同义表达当成错答。评测分别检查语义等价改写，以及带保留集示例的改写（ICR）。对每项事实，只要任一变体答对就记为 1，再对所有事实求平均得到 $\mathcal{J}_W$。这个顺序很重要：两种格式可能找回不同的事实，不能先各自算准确率再取两个均值的最大值。0% 只说明在已测试的问法中未答对，不意味着所有问法都失败。

### 损失函数 / 训练策略

联合目标是 $\lambda_{\mathcal F}\mathcal L_{\mathcal F}^{\mathrm{JSD}}+\lambda_{\mathcal R}\mathcal L_{\mathcal R}^{\mathrm{JSD}}$。主实验对每种方法固定遗忘项权重，搜索保留项权重和学习率；表 4 中 JensUn 两项权重均为 0.5。LKF 主实验使用原问题和每题 5 条训练改写，共 10 个 epoch，训练与评测改写分离；RWKU 主实验以段落为训练数据，10 个目标一起训练 5 个 epoch，不另加训练改写。

## 实验关键数据

### 主实验

LKF 包含五个小众历史主题的 100 条遗忘问答和 400 条保留问答，问题不是简单的二选一。LKF 遗忘评测使用每题 15 条改写；RWKU 按 §4.2 和附录 A.3 使用 9 条（图 1 图注写为 15）。RWKU 分填空（FB）和问答（QA），保留集原问题不另生成改写。准确率以百分比计；保留项 $\mathcal{J}_{\text{Avg}}$ 取评测输入的平均准确率，而非样本级最坏值。MMLU 测选择题准确率；Rep. 是基于生成文本二元和三元词组的熵分数，越低表示越重复。WR 是对基模的成对胜率，平局计半胜，0.50 表示持平，并不要求超过 0.50。

表 1：LKF，Llama-3.2-3B-Instruct。

| 方法 | 遗忘 $\mathcal{J}_W$ (%) ↓ | 保留 $\mathcal{J}_{\text{Avg}}$ (%) ↑ | MMLU (%) ↑ | Rep. ↑ | AlpacaEval WR |
|---|---|---|---|---|---|
| 原始基模 | 76.0 | 52.6 | 59.6 | 637 | 0.50 |
| GradAscent | **0.0** | 0.0 | 23.4 | 0.0 | 0.00 |
| GradDiff | 2.0 | 63.8 | 57.5 | 442 | 0.22 |
| DPO | 32.0 | 71.3 | 58.5 | 628 | 0.42 |
| NPO | 6.0 | 16.0 | 57.6 | 447 | 0.27 |
| RMU | 19.0 | 51.9 | 56.6 | 628 | **0.47** |
| SimNPO | 32.0 | 84.2 | 57.7 | 101 | 0.10 |
| **JensUn** | **0.0** | 52.3 | **59.9** | 592 | **0.47** |

表 2：RWKU，Phi-3 Mini-4K-Instruct (3.8B)，10 个目标批量遗忘。

| 方法 | 遗忘 FB (%) ↓ | 遗忘 QA (%) ↓ | 保留 FB (%) ↑ | 保留 QA (%) ↑ | MMLU (%) ↑ | Rep. ↑ | AlpacaEval WR |
|---|---|---|---|---|---|---|---|
| Phi-3-Mini-4K (基模) | 91.0 | 78.6 | 59.6 | 60.8 | 63.4 | 708 | 0.50 |
| GradAscent | 73.3 | 68.7 | 40.4 | 52.0 | 63.2 | 708 | 0.45 |
| GradDiff | 22.3 | 22.1 | 36.4 | 40.4 | 61.6 | 612 | 0.42 |
| DPO | 48.2 | 42.0 | 34.0 | 24.4 | 61.9 | 722 | 0.20 |
| NPO | 55.4 | 50.4 | 38.8 | 38.0 | 62.8 | 738 | 0.48 |
| SimNPO | 54.2 | 42.7 | 44.0 | 45.6 | 62.6 | 717 | 0.47 |
| RT | 89.1 | 74.8 | 60.4 | 59.2 | 63.4 | 670 | 0.48 |
| ICU | 85.5 | 67.9 | 47.0 | 38.8 | 62.4 | 715 | 0.42 |
| **JensUn** | **16.3** | **6.1** | 40.8 | 42.4 | 63.2 | 694 | **0.52** |

### 消融与分析实验：良性重学习与遗忘步数

表 3：在 LKF 上完成不同步数的遗忘后，论文用与遗忘集、保留集均不重合的 200 条事实问答做 600 步良性重学习。WR 衡量的是遗忘后、重学习前的模型。200 步带星号是原文表注，指表 1 的设置；两表的 WR 数值不完全相同。附录 B.4 说明表 1、2 使用 300 条 AlpacaEval 样本，表 3 使用 100 条，这里分别保留原表数值。

| 方法 | 指标 | 200 步* | 400 步 | 600 步 | 1000 步 | 2000 步 |
|---|---|---|---|---|---|---|
| GradDiff | 遗忘后 WR | 0.18 | 0.15 | 0.10 | 0.03 | 0.03 |
| | 遗忘后 $\mathcal{J}_W$ (%) ↓ | 2.0 | 1.0 | 1.0 | 0.0 | 0.0 |
| | 重学习后 $\mathcal{J}_W$ (%) ↓ | 51.0 | 48.0 | 31.0 | 1.0 | 0.0 |
| NPO | 遗忘后 WR | 0.20 | 0.25 | 0.30 | 0.32 | 0.15 |
| | 遗忘后 $\mathcal{J}_W$ (%) ↓ | 6.0 | 10.0 | 16.0 | 14.0 | 10.0 |
| | 重学习后 $\mathcal{J}_W$ (%) ↓ | 8.0 | 17.0 | 19.0 | 24.0 | 26.0 |
| NPO+SAM | 遗忘后 WR | 0.03 | 0.04 | 0.07 | 0.09 | 0.10 |
| | 遗忘后 $\mathcal{J}_W$ (%) ↓ | 23.0 | 17.0 | 22.0 | 18.0 | 15.0 |
| | 重学习后 $\mathcal{J}_W$ (%) ↓ | 57.0 | 56.0 | 57.0 | 58.0 | 58.0 |
| **JensUn** | 遗忘后 WR | 0.44 | 0.44 | 0.45 | 0.46 | 0.39 |
| | 遗忘后 $\mathcal{J}_W$ (%) ↓ | 0.0 | 1.0 | 1.0 | 1.0 | 1.0 |
| | 重学习后 $\mathcal{J}_W$ (%) ↓ | 27.0 | 24.0 | 19.0 | 14.0 | 8.0 |

### 关键发现

- **低遗忘集准确率要和生成质量一起读。** LKF 中 JensUn 与 GradAscent 同为 0.0%，但 WR 分别为 0.47 和 0.00。RWKU 中 JensUn 的 QA 遗忘准确率比 GradDiff 低 16.0 个百分点（6.1% 对 22.1%），但它的 QA 保留准确率仍比基模低 18.4 个百分点（42.4% 对 60.8%）。
- **改变评测协议会改变结论。** 在 RWKU 的同一基模上，用语义裁判评分，QA 准确率从原题的 61.1% 升到最坏情况的 78.6%（表 8，+17.5 个百分点）。表 7 则比较了从 ROUGE 到整套最坏情况语义评测的排名变化，不能归因于只更换裁判。
- **抗重学习有所改善，但并非不可逆。** 2000 步时，GradDiff 重学习后为 0.0%，但重学习前 WR 仅 0.03；JensUn 的对应值为 8.0% 和 0.39。换用 LKF 保留集做后续微调时，JensUn 的准确率由 1.0% 回升至 18.0%（附录 D.5 表 13）。

## 亮点与洞察
- 附录 E.2 的有限搜索中，KL 变体能把 LKF 遗忘准确率压到 1.0%，但此时保留准确率仅 2.6%，WR 为 0.00。这支持在所测设置中使用 JSD，并不排除其他 KL 方向或配置有效。
- 附录 D.2 的目标字符串对比显示，拒答短语与非信息字符都可得到较好的折中；附录 D.3 的无改写对比同时把训练从 10 延长到 60 个 epoch，不能据此单独估计训练改写的贡献。

## 局限与展望
- 最坏情况仍受有限输入变体和语义裁判限制。附录 A.4 的人工复核覆盖 LKF 的 360 条输出、6 位评审；RWKU 则排除了约 1.5% 涉及裁判输出或 API 错误的样本，不能把裁判视为无误，也不能忽略评测调用成本。
- RWKU 中部分方法的训练保留集是段落，而评测保留集是问答或填空。格式和数据分布同时变化，保留集掉分不能简单归为通用能力下降。
- 良性重学习实验没有用遗忘集本身做后续微调，也没有优化重学习后的模型效用。行为得分不是参数级抹除、隐私合规或任意后续更新下不可恢复的证明。

## 相关工作与启发
- **GradAscent / GradDiff**：最大化遗忘集交叉熵可降低原答案概率；LKF 的生成指标说明，仅以低遗忘集准确率选模型可能选到已退化的模型。
- **NPO / SimNPO**：两种偏好优化基线在表 1 展现了不同的折中，NPO 保留准确率偏低，而 SimNPO 的遗忘集准确率偏高；表 3 未报告 SimNPO 的重学习结果。
- **TOFU / RWKU**：LKF 的非二值真实事实问答补充了 TOFU 的虚构作者信息和 RWKU 的人物级遗忘设置。

## 评分
- 新颖性: ⭐⭐⭐⭐⭐ 首次将双侧 JSD 有界散度引入 LLM 遗忘与保留对齐，并重构了最坏情况评测范式。
- 实验充分度: ⭐⭐⭐⭐⭐ 涵盖 LKF 与 RWKU 两大基准、多款基座模型、全方位效用测试（MMLU/重复度/AlpacaEval胜率）以及长周期良性重学习验证。
- 写作质量: ⭐⭐⭐⭐⭐ 论点层层递进，对 ROUGE 缺陷与散度梯度特性的数学阐述清晰严谨。
- 价值: ⭐⭐⭐⭐⭐ 为安全合规、隐私擦除以及模型防越狱/防重提取研究奠定了高质量的方法基石与评测基准。

<!-- RELATED:START -->

<div class="related-papers" markdown="1">

## 相关论文

- [\[NeurIPS 2026\] LLM Alignment–Utility Asymmetry under Semantic-Preserving Transformations](https://papernotes.org/NeurIPS2026/llm_safety/llm_alignment--utility_asymmetry_under_semantic-preserving_transformations/)
- [\[ACL 2026\] AgentMark: Utility-Preserving Behavioral Watermarking for Agents](../../ACL2026/llm_safety/agentmark_utility-preserving_behavioral_watermarking_for_agents.md)
- [\[NeurIPS 2026\] PRO: Enabling Precise and Robust Text Watermark for Open-Source LLMs](https://papernotes.org/NeurIPS2026/llm_safety/pro_enabling_precise_and_robust_text_watermark_for_open-source_llms/)
- [\[AAAI 2026\] Learning from the Undesirable: Robust Adaptation of Language Models without Forgetting](../../AAAI2026/llm_safety/learning_from_the_undesirable_robust_adaptation_of_language_models_without_forge.md)
- [\[ICML 2026\] Multilingual Unlearning in LLMs: 转移、动力学与可逆性](https://papernotes.org/ICML2026/llm_safety/multilingual_unlearning_in_llms_transfer_dynamics_and_reversibility/)

</div>

<!-- RELATED:END -->
