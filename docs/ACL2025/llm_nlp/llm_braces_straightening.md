---
title: >-
  [论文解读] LLM Braces: Straightening Out LLM Predictions with Relevant Sub-Updates
description: >-
  [ACL 2025][LLM 其他][FFN子更新] LLMBraces 通过计算 FFN 层中各 value 向量与输入的相关性得分，动态调节子更新（sub-update）的贡献权重，用极少参数（比 LoRA 少 75%）同时提升模型预测精度和实现可控文本生成。 - FFN 层的知识存储角色：已有研究（Geva et al…
tags:
  - "ACL 2025"
  - "LLM 其他"
  - "FFN子更新"
  - "相关性得分"
  - "参数高效微调"
  - "可控文本生成"
  - "低秩投影"
---

[![在线阅读](https://img.shields.io/badge/%E5%9C%A8%E7%BA%BF%E9%98%85%E8%AF%BB-papernotes.org-1f6feb?style=flat-square&logo=readthedocs&logoColor=white)](https://papernotes.org/ACL2025/llm_nlp/llm_braces_straightening/)  
📖 在 [papernotes.org](https://papernotes.org/ACL2025/llm_nlp/llm_braces_straightening/) 阅读本文：支持目录导航、公式/图表渲染与全站搜索。

# LLM Braces: Straightening Out LLM Predictions with Relevant Sub-Updates

**会议**: ACL 2025  
**arXiv**: [2503.16334](https://arxiv.org/abs/2503.16334)  
**领域**: LLM NLP / 模型可解释性与参数高效微调  
**关键词**: FFN子更新, 相关性得分, 参数高效微调, 可控文本生成, 低秩投影  
**网页版**: [https://papernotes.org/ACL2025/llm_nlp/llm_braces_straightening/](https://papernotes.org/ACL2025/llm_nlp/llm_braces_straightening/)  

## 一句话总结

LLMBraces 通过计算 FFN 层中各 value 向量与输入的相关性得分，动态调节子更新（sub-update）的贡献权重，用极少参数（比 LoRA 少 75%）同时提升模型预测精度和实现可控文本生成。

## 研究背景与动机

- **FFN 层的知识存储角色**：已有研究（Geva et al. 2021, 2022）表明 Transformer 的 FFN 层可视为 key-value 记忆，每个 FFN 更新可分解为多个子更新 w_{i,j}·v_j，其中 value 向量通常编码人类可解释的概念
- **子更新的噪声问题**：并非所有子更新都与当前输入相关，不相关的子更新可能引入噪声或错误预测
- **核心假设**：通过动态调节子更新的贡献——放大与输入高度相关的、抑制不相关的——可以提升模型精度
- **扩展潜力**：同样的机制可以用于可控生成，通过衡量 value 向量与目标属性（如情感）的对齐程度来引导输出

## 方法详解

### 整体框架

LLMBraces 在不修改原始 LLM 参数的前提下，为每个 FFN 层引入一个轻量的**相关性模块** R(·)，计算每个 value 向量 v_j 与输入隐状态 h_i 的对齐程度，并将得到的相关性得分作为加性调整项来增强原始子更新权重。

标准 FFN：FFN(h_i) = Σ w_{i,j} · v_j

增强后 FFN_AUG：FFN_AUG(h_i) = Σ (w_{i,j} + g · r_{i,j}) · v_j

### 关键设计

#### 1. 相关性模块（Relevance Module）

核心计算：r_i = R(W_V, h_i) = (R·W_V)^T (R·h_i) / √d_r

- **R ∈ ℝ^{d_r × d}** 是可学习的低秩投影矩阵，具有正交归一行
- 将 value 矩阵和隐状态投影到共同的低维子空间中计算相关性
- 低秩投影 + 正交约束保证了计算效率，同时忠实保留原始高维表示的几何结构
- 每个 r_{i,j} 量化了第 j 个 value 向量与当前 token 上下文的对齐程度

#### 2. 门控增强（Gating Mechanism）

- 引入可学习门控参数 g^ℓ = σ(g)，其中 g 初始化为 -5（近零初始化）
- 保证训练初期模型行为接近原始模型，随训练推进逐步引入相关性增强
- 选择加性公式而非乘性，因为原始权重 w_{i,j} 可能为负值，乘法或二值过滤无法有效处理

#### 3. 任务特定相关性（Task-Specific Relevance）

用于可控文本生成（如情感引导或毒性抑制）：

- 将属性特定的 token（如正面情感词 "happy", "joyful"）通过目标 LLM 提取隐状态
- 经平均池化和 MLP 投影得到属性表示 h_c
- 计算条件相关性得分：r_c = R(W_V, h_c)
- 与原始相关性得分叠加：r_i ← r_i + s · r_c
- s 为用户可调节的标量，控制属性引导的方向和强度

#### 4. 训练策略

- 冻结原始 LLM 全部参数
- 仅训练新引入的参数：每层的低秩投影矩阵 R 和门控参数 g
- 使用标准语言建模目标训练

## 实验关键数据

### 主实验

**常识推理微调（8个任务平均准确率）**：

| 模型 | 方法 | 参数量 | 参数占比 | AVG |
|------|------|--------|----------|-----|
| Qwen2.5-1.5B | LoRA r=16 | 2.2M | 0.14% | 79.83 |
| Qwen2.5-1.5B | **LLMBraces r=16** | **0.6M** | **0.04%** | **80.28** |
| Llama2-7B | LoRA r=16 | 8.4M | 0.12% | 81.58 |
| Llama2-7B | **LLMBraces r=16** | **2.1M** | **0.03%** | **81.50** |
| Llama3-8B | LoRA r=16 | 6.8M | 0.08% | 84.72 |
| Llama3-8B | **LLMBraces r=32** | **4.2M** | **0.05%** | **86.51** |

- LLMBraces 在参数量仅为 LoRA 的 25%-30% 的情况下，性能持平或超越 LoRA

**零样本泛化（6个任务平均）**：

| 模型 | 方法 | AVG |
|------|------|-----|
| Qwen2.5-1.5B | LoRA r=16 | 23.76 |
| Qwen2.5-1.5B | **LLMBraces r=32** | **27.07** (+13.9%) |
| Llama2-7B | LoRA r=16 | 27.17 |
| Llama2-7B | **LLMBraces r=16** | **32.49** (+19.6%) |
| Llama3-8B | LoRA r=16 | — |
| Llama3-8B | **LLMBraces** | — (+29.7%) |

- 零样本设置下提升尤为显著：Qwen2.5 +13.9%、Llama2 +19.6%、Llama3 +29.7%

### 关键发现

1. **参数效率极高**：仅需 LoRA 25% 的参数即可达到更好效果，这得益于直接操控已有的 value 向量而非添加额外参数
2. **零样本场景优势明显**：在事实性知识（PopQA、TriviaQA）、可信度（TruthfulQA）等任务上提升显著，说明相关性增强有助于知识保留
3. **可控生成能力**：在情感引导和毒性抑制任务中均表现优异，通过调节标量 s 即可灵活控制生成属性
4. **加性公式的合理性**：能处理原始权重为负的情况，且门控机制保证了训练稳定性

## 亮点与洞察

- **理论动机清晰**：从 FFN 作为 key-value 记忆的可解释性研究出发，自然推导出"调节子更新权重"的方法
- **极致的参数效率**：低秩正交投影矩阵是唯一的额外参数，设计非常精简
- **统一框架**：同一套机制同时服务于性能提升和可控生成两个目标
- **近零初始化策略**：门控参数初始化为 -5 保证训练起步时不破坏原模型行为，是一个巧妙的工程细节
- **即插即用**：可无缝集成到任何 Transformer-based LLM，无需修改模型架构

## 局限性

- 需要针对每个目标 LLM 单独训练相关性模块
- 可控生成依赖预定义的属性 token 列表，对于复杂属性（如写作风格）的效果有待验证
- 目前仅在中小规模模型（1.5B-8B）上验证，更大规模模型的效果未知
- 虽然参数少，但推理时多了一次低秩投影计算，带来额外的计算开销

## 相关工作

- **LLM 内部机制研究**：Geva et al. (2021, 2022) 将 FFN 解读为 key-value 记忆；nostalgebraist (2020) 内部表示的词汇投影
- **模型编辑**：ROME/MEMIT（直接修改参数来更新事实）——LLMBraces 不针对特定输出，而是通用增强
- **参数高效微调**：LoRA（低秩分解适配器）——LLMBraces 用相关性得分代替额外矩阵，参数更少
- **可控文本生成**：Activation steering、PEFT 方法——LLMBraces 通过相关性得分实现更灵活的引导

## 评分

- **创新性**: ★★★★☆ — 从 FFN 子更新的可解释性角度出发，提出轻量且有效的增强方法，视角新颖
- **实用性**: ★★★★★ — 极低参数量、即插即用、同时支持性能提升和可控生成，实用价值高
- **实验充分度**: ★★★★☆ — 覆盖三个模型、多任务场景，消融充分；但缺乏大规模模型和推理速度对比
- **写作质量**: ★★★★☆ — 行文清晰，从动机到方法到实验逻辑连贯

<!-- RELATED:START -->

<div class="related-papers" markdown="1">

## 相关论文

- [\[ACL 2025\] RoCoFT: Efficient Finetuning of Large Language Models with Row-Column Updates](rocoft_efficient_finetuning_of_large_language_models_with_row-column_updates.md)
- [\[ACL 2025\] SelfElicit: Your Language Model Secretly Knows Where is the Relevant Evidence](selfelicit_evidence_highlighting.md)
- [\[ACL 2025\] LLM-AT: Automatic Transmission for LLM Tiers Optimizing Cost and Accuracy](automatic_transmission_for_llm_tiers_optimizing_cost_and_accuracy_in_large_langu.md)
- [\[ICML 2026\] Scheduling LLM Inference with Uncertainty-Aware Output Length Predictions](../../ICML2026/llm_nlp/scheduling_llm_inference_with_uncertainty-aware_output_length_predictions.md)
- [\[ACL 2025\] Towards Geo-Culturally Grounded LLM Generations](geocultural_grounded_llm.md)

</div>

<!-- RELATED:END -->
