---
title: >-
  [论文解读] Who You Are Matters: Bridging Topics and Social Roles via LLM-Enhanced Logical Recommendation
description: >-
  [NeurIPS 2025][推荐系统][用户角色建模] 提出 TagCF 框架，通过 MLLM 提取用户角色标签和物品话题标签，再用 LLM 推理构建 U2I/I2U 逻辑图（用户角色与物品类型的因果关联），辅以标签编码器、对比学习增强和逻辑推理评分三种集成策略增强推荐，在亿级用户的工业在线A/B测试中互动指标提升0.946%、多样性提升0.102%，离线实验NDCG@10提升8.06%。
tags:
  - "NeurIPS 2025"
  - "推荐系统"
  - "用户角色建模"
  - "LLM知识提取"
  - "标签协同过滤"
  - "逻辑推理图"
---

[![在线阅读](https://img.shields.io/badge/%E5%9C%A8%E7%BA%BF%E9%98%85%E8%AF%BB-papernotes.org-1f6feb?style=flat-square&logo=readthedocs&logoColor=white)](https://papernotes.org/NeurIPS2025/recommender/who_you_are_matters_bridging_topics_and_social_roles_via_llm-enhanced_logical_re/)  
📖 在 [papernotes.org](https://papernotes.org/NeurIPS2025/recommender/who_you_are_matters_bridging_topics_and_social_roles_via_llm-enhanced_logical_re/) 阅读本文：支持目录导航、公式/图表渲染与全站搜索。

# Who You Are Matters: Bridging Topics and Social Roles via LLM-Enhanced Logical Recommendation

**会议**: NeurIPS 2025  
**arXiv**: [2505.10940](https://arxiv.org/abs/2505.10940)  
**代码**: [https://github.com/Code2Q/TagCF](https://github.com/Code2Q/TagCF)  
**领域**: 推荐系统 / LLM增强  
**关键词**: 推荐系统, 用户角色建模, LLM知识提取, 标签协同过滤, 逻辑推理图  
**网页版**: [https://papernotes.org/NeurIPS2025/recommender/who_you_are_matters_bridging_topics_and_social_roles_via_llm-enhanced_logical_re/](https://papernotes.org/NeurIPS2025/recommender/who_you_are_matters_bridging_topics_and_social_roles_via_llm-enhanced_logical_re/)  

## 一句话总结
提出 TagCF 框架，通过 MLLM 提取用户角色标签和物品话题标签，再用 LLM 推理构建 U2I/I2U 逻辑图（用户角色与物品类型的因果关联），辅以标签编码器、对比学习增强和逻辑推理评分三种集成策略增强推荐，在亿级用户的工业在线A/B测试中互动指标提升0.946%、多样性提升0.102%，离线实验NDCG@10提升8.06%。

## 研究背景与动机

**领域现状**：推荐系统主流遵循 learning-to-rank 范式，通过发现物品话题（如品类）和捕捉用户对话题的偏好来排序。用户表示主要依赖历史行为的隐式向量，缺乏显式的角色/特征建模。

**现有痛点**：（a）物品间相关性难以仅用物品类型解释——经典的"啤酒-尿布"关联需要"有新生儿的父亲"这一用户角色作为逻辑解释；（b）基于兴趣的推荐只建模兴趣关系（物品-物品），而用户-物品的逻辑关系（如"交响乐手->耳机"、"交响乐手->乐器"）更有表达力和可解释性；（c）用户角色识别在实践中难以直接获取。

**核心矛盾**：推荐需要理解"什么样的人喜欢什么类型的内容"这一逻辑关系，但现有方法只建模统计关联，缺乏因果/逻辑层面的建模。

**本文目标** 引入两个新任务：（1）用户角色识别（如"交响乐手"、"新手妈妈"）；（2）行为逻辑建模——用户角色与物品话题之间的 U2I 和 I2U 双向逻辑。

**切入角度**：利用 MLLM 的多模态理解能力提取标签，利用 LLM 的世界知识和逻辑推理能力构建虚拟逻辑图。

**核心 idea**：MLLM 提取用户/物品标签 + LLM 推理 U2I/I2U 逻辑图 + 三种集成策略 = 用户角色感知的逻辑推荐。

## 方法详解

### 整体框架
TagCF 分三个模块：（1）**MLLM 标签提取**：用 M3 模型从物品的多模态特征中提取用户角色标签和物品话题标签；（2）**LLM 协同逻辑过滤**：用 Qwen2.5-7B 推理标签间的逻辑关系，构建双向逻辑图；（3）**标签-逻辑集成**：通过标签编码器、对比学习增强和逻辑推理评分三种方式融入推荐模型。

### 关键设计

1. **MLLM 标签提取 + 覆盖集约减**:

    - 功能：从每个物品中提取"什么样的用户会喜欢"和"属于什么类型"
    - 核心思路：M3 模型接收物品的多模态特征，通过定制 prompt 生成标签。贪心动态最小覆盖集算法找到一小组高覆盖、语义互不相同的核心标签（约300个）。蒸馏模型处理百万级物品
    - 设计动机：MLLM 直接处理亿级物品不可行，覆盖集+蒸馏实现工业级可扩展性

2. **LLM 协同逻辑过滤**:

    - 功能：构建用户角色与物品话题之间的双向逻辑图
    - 核心思路：对每个物品话题标签 $c$，LLM 推理"什么用户对这类内容感兴趣"（I2U）；对每个用户角色标签 $t$，推理"这类用户喜欢什么内容"（U2I）。蒸馏模型映射到覆盖集空间
    - 设计动机：LLM 的世界知识天然包含"交响乐手->乐器"等逻辑，无需从行为数据挖掘

3. **三种集成策略**:

    - **标签编码器**：注意力聚合物品标签嵌入，与 ID 嵌入拼接送入 SASRec
    - **对比学习增强**：用户级（用户表示与相关角色标签对齐）+ 物品级（物品嵌入与相关标签对齐）
    - **逻辑推理评分**：推理时通过逻辑图扩展用户标签集，计算tag-based matching score

### 损失函数 / 训练策略
- 主损失：带奖励权重的二元交叉熵
- 增强损失：线性组合主损失和两个对比损失
- TagCF-util（准确率导向）和 TagCF-expl（探索导向）两种配置

## 实验关键数据

### 在线 A/B 测试（亿级用户平台，14天）

| 策略 | 互动指标 | 多样性 |
|------|---------|--------|
| TagCF-util vs 基线 | **+0.946%*** | +0.001% |
| TagCF-expl vs 基线 | +0.143% | **+0.102%*** |

TagCF-expl 扩量40天后 LT7（次周DAU/留存）显著提升 0.037%。

### 离线实验

| 数据集 | 指标 | TagCF | 前 SOTA | 提升 |
|--------|------|-------|---------|------|
| Industry | NDCG@10 | **0.0201** | 0.0186 (SAID) | +8.06% |
| Industry | Cover@10 | **0.4013** | 0.3558 (LRURec) | +12.78% |
| Books | NDCG@10 | **0.1881** | 0.1705 (SAID) | +10.32% |
| Movies | NDCG@10 | **0.1490** | 0.1300 | +14.62% |

### 消融实验

| 配置 | NDCG@10 | Cover@10 | 说明 |
|------|---------|----------|------|
| TagCF-ut (完整) | **0.0201** | 0.3832 | 完整模型 |
| w/o 标签编码器 | 下降 | 下降 | 标签语义丢失 |
| w/o 对比学习 | 下降 | 下降 | 嵌入空间未对齐 |
| w/o 逻辑推理 | 下降 | 显著下降 | 探索能力丧失 |

### 关键发现
- **用户角色 > 物品话题**：TagCF-ut 在 NDCG 上优于 TagCF-it，"知道用户是谁"比"知道物品是什么"更重要
- **逻辑图具有迁移性**：一个场景提取的逻辑图可直接用于其他推荐任务
- **在线长期效果**：多样性提升转化为7天后的 DAU 和留存改善
- **覆盖集稳定**：日更新变化率仅 ~5%

## 亮点与洞察
- **"用户角色"作为推荐核心**是深刻洞察——传统推荐把用户视为"行为序列"，TagCF 把用户视为"社会角色的集合"
- **LLM 逻辑图是通用可迁移知识**——一次提取服务多任务，降低 LLM 增强推荐的边际成本
- **覆盖集约减**将开放世界标签压缩为约300个核心标签，使工业部署可行

## 局限与展望
- 标签提取依赖 MLLM 质量，非多模态物品可能效果有限
- LLM 推理的逻辑图可能包含偏见（性别-职业刻板印象）
- 每日更新标签和逻辑图的运维成本
- 用户角色随时间变化的动态更新机制可更完善

## 相关工作与启发
- **vs RLMRec/SAID/GENRE**：只提取物品侧特征，忽视用户侧逻辑。TagCF 同时建模两者并通过逻辑图连接
- **vs LLM-as-Recommender（P5/TALLRec）**：计算成本极高。TagCF 只用 LLM 做离线知识提取，推理时零 LLM 开销

## 评分
- 新颖性: ⭐⭐⭐⭐⭐ 用户角色建模+虚拟逻辑图概念新颖
- 实验充分度: ⭐⭐⭐⭐⭐ 在线A/B（亿级用户14天）+ 工业离线 + 2个公开数据集
- 写作质量: ⭐⭐⭐⭐ 框架清晰但符号较多
- 价值: ⭐⭐⭐⭐⭐ 已在工业级平台验证，对 LLM 增强推荐有重要参考

<!-- RELATED:START -->

<div class="related-papers" markdown="1">

## 相关论文

- [\[NeurIPS 2025\] Think before Recommendation: Autonomous Reasoning-enhanced Recommender](think_before_recommendation_autonomous_reasoning-enhanced_recommender.md)
- [\[NeurIPS 2025\] Measuring What Matters: Construct Validity in Large Language Model Benchmarks](measuring_what_matters_construct_validity_in_large_language_model_benchmarks.md)
- [\[NeurIPS 2025\] The More You Automate, the Less You See: Hidden Pitfalls of AI Scientist Systems](the_more_you_automate_the_less_you_see_hidden_pitfalls_of_ai_scientist_systems.md)
- [\[ACL 2026\] HSUGA: LLM-Enhanced Recommendation with Hierarchical Semantic Understanding and Group-Aware Alignment](../../ACL2026/recommender/hsuga_llm-enhanced_recommendation_with_hierarchical_semantic_understanding_and_g.md)
- [\[ACL 2026\] Bridging Language and Items for Retrieval and Recommendation: Benchmarking LLMs as Semantic Encoders](../../ACL2026/recommender/bridging_language_and_items_for_retrieval_and_recommendation_benchmarking_llms_a.md)

</div>

<!-- RELATED:END -->
