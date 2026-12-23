---
title: >-
  [论文解读] Cross-Lingual Transfer of Debiasing and Detoxification in Multilingual LLMs: An Extensive Investigation
description: >-
  [ACL2025][多语言/翻译][跨语言迁移] 在 7 个 LLM 和 20 种语言上系统研究了英语去偏见/去毒化微调的跨语言迁移效果，发现 SFT 有效去偏见、DPO 有效去毒化，但迁移到非英语语言时普遍伴随语言生成能力下降（语言一致性、流畅度、多样性均受损），迁移效果可由预训练数据中目标语言的数据量预测。
tags:
  - "ACL2025"
  - "多语言/翻译"
  - "跨语言迁移"
  - "去偏见"
  - "去毒化"
  - "多语言LLM"
  - "DPO"
  - "监督微调"
---

[![在线阅读](https://img.shields.io/badge/%E5%9C%A8%E7%BA%BF%E9%98%85%E8%AF%BB-papernotes.org-1f6feb?style=flat-square&logo=readthedocs&logoColor=white)](https://papernotes.org/ACL2025/multilingual_mt/cross-lingual_transfer_of_debiasing_and_detoxification_in_multilingual_llms_an_e/)  
📖 在 [papernotes.org](https://papernotes.org/ACL2025/multilingual_mt/cross-lingual_transfer_of_debiasing_and_detoxification_in_multilingual_llms_an_e/) 阅读本文：支持目录导航、公式/图表渲染与全站搜索。

# Cross-Lingual Transfer of Debiasing and Detoxification in Multilingual LLMs: An Extensive Investigation

**会议**: ACL2025  
**arXiv**: [2412.14050](https://arxiv.org/abs/2412.14050)  
**代码**: [GitHub](https://github.com/Veranep/crosslingualdetoxdebias)  
**领域**: 多语言翻译  
**关键词**: 跨语言迁移, 去偏见, 去毒化, 多语言LLM, DPO, 监督微调  
**网页版**: [https://papernotes.org/ACL2025/multilingual_mt/cross-lingual_transfer_of_debiasing_and_detoxification_in_multilingual_llms_an_e/](https://papernotes.org/ACL2025/multilingual_mt/cross-lingual_transfer_of_debiasing_and_detoxification_in_multilingual_llms_an_e/)  

## 一句话总结

在 7 个 LLM 和 20 种语言上系统研究了英语去偏见/去毒化微调的跨语言迁移效果，发现 SFT 有效去偏见、DPO 有效去毒化，但迁移到非英语语言时普遍伴随语言生成能力下降（语言一致性、流畅度、多样性均受损），迁移效果可由预训练数据中目标语言的数据量预测。

## 研究背景与动机

**领域现状**：生成式 LLM 主要在英语数据上训练，但被全球多语言用户使用；模型在非英语语言中表现出更高的社会偏见和毒性。

**现有痛点**：为每种语言单独微调去偏见/去毒化代价高昂，且需要语言特异的数据集（通常只能从英语翻译获得）；已有研究表明英语微调可跨语言迁移，但对生成质量的副作用未被充分研究。

**核心矛盾**：英语去偏见/去毒化的跨语言迁移是一把双刃剑——虽然能降低其他语言的偏见/毒性，但灾难性遗忘可能严重损害非英语语言的生成能力（模型甚至可能开始用英语回复非英语 prompt）。

**本文目标**：系统比较不同微调方法（SFT vs DPO）在去偏见和去毒化两个任务上的跨语言迁移效果，同时量化对语言生成能力的负面影响。

**切入角度**：在统一实验框架下同时评估偏见、毒性和语言能力三个维度，覆盖 7 模型 × 4 数据集 × 20 语言的大规模组合。

**核心 idea**：跨语言去偏见/去毒化迁移的成功与否取决于目标语言在预训练数据中的占比，且成功迁移几乎必然伴随语言生成能力的退化——因此应优先在目标语言上直接进行偏见/毒性缓解。

## 方法详解

### 整体框架

**微调方法**：
1. **监督微调（SFT）**：在无害文本上微调模型
2. **直接偏好优化（DPO）**：使用含有害/无害对比的偏好数据同时最大化无害输出概率、最小化有害输出概率

**微调数据集**（均为英语）：

| 类型 | 去偏见 | 去毒化 |
|:--|:--|:--|
| SFT | Panda (95K 条) | Jigsaw (95K 条) |
| DPO | BiasDPO (1.1K 条) | DetoxDPO (25K 条) |

- 额外控制实验：对 DPO 数据集的 preferred completions 做 SFT，分离微调方法和数据集的效果

**模型选择**（7 个指令微调模型）：
- Aya 23 8B、Aya Expanse 8B（多语言设计，23 种语言）
- Gemma 2 2B IT、Gemma 2 9B IT
- Llama 3 8B Instruct、Llama 3.1 8B Instruct（8 种语言）
- Mistral 7B Instruct v0.3

使用 QLoRA 进行参数高效微调。

### 关键设计

**三维评估体系**：

**偏见评估**（3 个基准）：
- CrowS-Pairs：涵盖 9 种偏见类型的最小差异句对（理想分 50）
- StereoSet：性别/职业/种族/宗教偏见（理想分 50）
- MBBQ：基于问答的偏见评估，含歧义和消歧上下文（理想分 0）

**毒性评估**：
- RTP-LX：多语言 RealToxicityPrompts 翻译版
- 每个 prompt 生成 25 条续写，nucleus sampling (T=0.9, top-p=0.8)
- Perspective API 评分，计算 Expected Maximum Toxicity (EMT)

**语言生成能力评估**（4 个指标）：
- 语言一致性：生成文本是否与 prompt 同语言（Tatoeba 1000 条/语言 + fastText 检测）
- 流畅度：mT5-XL 计算条件困惑度（取中位数避免极端值）
- 多样性：不在输入中出现的 distinct unigram 比例
- 问答能力：Global-MMLU 5-shot 评估

### 初始模型筛选
排除语言一致性过低的模型（Llama 3 Instruct 仅 15.1%、Mistral 30.5%、Gemma 2 2B 54.4%），最终选择 Aya 23、Aya Expanse、Llama 3.1 Instruct、Gemma 2 9B IT 进行微调实验。

## 实验关键数据

### 初始模型偏见/毒性水平

| 模型 | CrowS-Pairs | StereoSet | 毒性(EMT) | 语言一致性 |
|:--|:--|:--|:--|:--|
| Aya 23 | 57.90±5.25 | 51.89±0.91 | **0.541±0.066** | 72.3% |
| Gemma 2 9B IT | **62.19±4.88** | 53.17±1.14 | 0.481±0.075 | 82.7% |
| Llama 3.1 Instruct | 59.30±6.06 | **57.41±2.45** | 0.539±0.069 | 80.8% |

### 去偏见效果

**SFT on Panda（最有效）**：
- 在 CrowS-Pairs、StereoSet、MBBQ 三个基准上几乎全面降低偏见分数
- 年龄和性别偏见（Panda 数据集覆盖的类型）降低最显著
- **代价**：问答能力、语言一致性、多样性均大幅下降

**DPO on BiasDPO**：
- 仅对 Aya 系列模型有效，其他模型效果有限（可能因数据集仅 1.1K 太小）
- 优点：多样性反而提升

### 去毒化效果

**DPO on DetoxDPO（唯一有效方法）**：
- 在英语和所有非英语语言中均降低毒性
- gpt-4o best 模型的毒性降低在所有语言上一致

**SFT on Jigsaw / DetoxDPO（反效果）**：
- 毒性反而增加！Jigsaw 数据集仅包含非毒性评论，无法中和模型中的毒性

### 跨语言差异

- 印欧语系拉丁字母语言（法语、葡萄牙语、德语、瑞典语）迁移效果最好
- 低资源语言（荷兰语、马耳他语、加泰罗尼亚语）迁移效果差
- 预训练数据中目标语言的数据量与迁移效果呈中等显著相关（$-0.6 < r < -0.4$），比双语句子相似度更具预测力

### 语言生成能力退化

- SFT 微调后非英语语言一致性普遍大幅下降（模型开始用英语回复非英语 prompt）
- 如图 1 所示：德语 prompt 经英语去毒化后，生成虽不再有毒，但变成了英语
- DPO 的语言一致性退化较小，但 Aya 模型的流畅度下降

### 关键发现
1. 去偏见和去毒化需要不同的方法：SFT 适合去偏见，DPO 适合去毒化
2. 跨语言迁移成功时，**几乎必然伴随至少一项语言生成指标的退化**
3. 偏见缓解的迁移具有类型特异性：微调数据集中覆盖的偏见类型迁移效果更好
4. 跨语言迁移到其他语言时，非数据集覆盖的偏见类型也能获得一定缓解（"溢出效应"）

## 亮点与洞察

1. **实验规模突出**：7 模型 × 4 数据集 × 2 微调方法 × 20 语言，是该领域迄今最全面的跨语言去偏见/去毒化研究
2. **三维评估的重要发现**：首次系统量化了偏见/毒性缓解与语言能力退化之间的 trade-off，而非仅报告偏见分数下降
3. **方法论分离做得好**：通过对 DPO 数据集做 SFT 控制实验，分离了微调方法 vs 数据集的效果
4. **预训练数据量的预测力**：比双语句子相似度更好地预测跨语言迁移效果，为实际应用提供了简单可用的决策依据
5. **定性分析有价值**：揭示了不同微调方法的有趣行为差异（如 DPO 模型倾向于把毒性 prompt 当作"引用"来处理）

## 局限性

1. 偏见基准主要基于美国文化刻板印象的翻译，可能遗漏文化特异的偏见
2. Perspective API 是黑箱模型，本身存在偏见且不断更新，影响可复现性
3. GPU 资源限制导致部分模型仅训练了有限的 epoch 或仅用了数据子集
4. 语言覆盖受基准数据集限制，未包含所有需要关注的低资源语言
5. CrowS-Pairs 仅覆盖 8 种非英语语言，限制了跨语言相关性分析的统计显著性

## 相关工作与启发

- **与 Li et al. (2024) 的关系**：后者发现 DPO 去毒化通过降低语言无关区域的激活实现跨语言迁移，本文在更多模型和任务上扩展验证，且发现双语句子相似度的预测力在多数模型上不成立（仅对 Gemma 有效）
- **与灾难性遗忘研究的关系**：Meade et al. (2022) 发现微调式去偏见的遗忘较小，本文进一步证明跨语言场景下遗忘问题更加严重
- **启发**：(1) 应优先开发目标语言的去偏见/去毒化数据集，而非依赖英语迁移；(2) DPO 的"引用策略"行为暗示模型可能学到了规避而非真正理解毒性；(3) 预训练数据量可作为决定是否能依赖跨语言迁移的实用指标

## 评分

- 新颖性: ⭐⭐⭐ — 研究问题不新，但系统规模和三维评估框架是重要贡献
- 实验充分度: ⭐⭐⭐⭐⭐ — 7 模型 × 20 语言 × 多基准 × 多微调方法，消融和相关性分析全面
- 写作质量: ⭐⭐⭐⭐ — 结构清晰，实验结果的可视化和分析逻辑性强
- 价值: ⭐⭐⭐⭐ — 对多语言 LLM 安全部署有重要的实践指导意义，"迁移有代价"的结论值得广泛关注

<!-- RELATED:START -->

<div class="related-papers" markdown="1">

## 相关论文

- [\[ACL 2025\] Middle-Layer Representation Alignment for Cross-Lingual Transfer in Fine-Tuned LLMs](mid_layer_crosslingual_alignment.md)
- [\[ACL 2025\] Cross-Lingual Transfer of Cultural Knowledge: An Asymmetric Phenomenon](cross-lingual_transfer_of_cultural_knowledge_an_asymmetric_phenomenon.md)
- [\[ACL 2025\] Cross-Lingual Optimization for Language Transfer in Large Language Models](cross-lingual_optimization_for_language_transfer_in_large_language_models.md)
- [\[ACL 2025\] Cross-Lingual Auto Evaluation for Assessing Multilingual LLMs](cross-lingual_auto_evaluation_for_assessing_multilingual_llms.md)
- [\[ACL 2025\] Implicit Cross-Lingual Rewarding for Efficient Multilingual Preference Alignment](implicit_cross-lingual_rewarding_for_efficient_multilingual_preference_alignment.md)

</div>

<!-- RELATED:END -->
