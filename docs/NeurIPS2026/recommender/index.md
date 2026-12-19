---
title: >-
  NeurIPS2026 推荐系统论文汇总 · 5篇论文解读
description: >-
  5篇NeurIPS2026的推荐系统方向论文解读，涵盖推荐系统、LLM、Agent、对抗鲁棒等方向。覆盖该方向前沿研究进展与技术创新，每篇含一句话总结、核心思想、方法详解、实验结果与局限性分析，5分钟读懂一篇论文核心思想，助你快速跟进AI领域最新研究动态、学术前沿趋势与核心技术突破。
tags:
  - "NeurIPS2026"
  - "推荐系统"
  - "论文解读"
  - "论文笔记"
  - "LLM"
  - "Agent"
  - "对抗鲁棒"
item_list:
  - u: "self-evolverec_self-evolving_recommender_systems_with_llm-based_directional_feed/"
    t: "Self-EvolveRec: Self-Evolving Recommender Systems with LLM-based Directional Feedback"
  - u: "is_your_llm_as_a_recommender_agent_trustable_llms_recommendation_is_easily_hacke/"
    t: "Is Your LLM-as-a-Recommender Agent Trustable? LLMs’ Recommendation is Easily Hacked by Biases (Preferences)"
  - u: "modellens_finding_the_best_for_your_task_from_myriads_of_models/"
    t: "ModelLens: Finding the Best for Your Task from Myriads of Models"
  - u: "simple_projection-free_algorithm_for_contextual_recommendation_with_logarithmic_/"
    t: "Simple Projection-Free Algorithm for Contextual Recommendation with Logarithmic Regret and Robustness"
  - u: "trie-aware_transformers_for_generative_recommendation/"
    t: "Trie-Aware Transformers for Generative Recommendation"
item_total: 5
---

<!-- 由 src/gen_blog_index.py 自动生成 -->
# 🎁 推荐系统

**🧠 NeurIPS2026** · **5** 篇论文解读

📌 **同领域跨会议浏览：** [🔬 ICLR2027 (1)](../../ICLR2027/recommender/index.md) · [🤖 AAAI2027 (6)](../../AAAI2027/recommender/index.md) · [🔬 ICLR2026 (24)](../../ICLR2026/recommender/index.md) · [💬 ACL2026 (22)](../../ACL2026/recommender/index.md) · [🧪 ICML2026 (11)](../../ICML2026/recommender/index.md) · [🤖 AAAI2026 (27)](../../AAAI2026/recommender/index.md)

🔥 **高频主题：** 推荐系统 ×4 · LLM ×2

**[Self-EvolveRec: Self-Evolving Recommender Systems with LLM-based Directional Feedback](self-evolverec_self-evolving_recommender_systems_with_llm-based_directional_feed.md)**

:   本文提出基于大语言模型方向性反馈的代码演化推荐系统框架 Self-EvolveRec，通过结合用户模拟器的定性反馈与模型诊断工具的定量剖析构建双向闭环，并引入诊断工具与模型的协同演化机制，摆脱了传统标量指标试错搜索的盲目性。

**[Is Your LLM-as-a-Recommender Agent Trustable? LLMs’ Recommendation is Easily Hacked by Biases (Preferences)](is_your_llm_as_a_recommender_agent_trustable_llms_recommendation_is_easily_hacke.md)**

:   本文提出面向智能体推荐范式（LLM-as-a-Recommender）的偏见基准 BiasRecBench，通过质量裕度校准管线严格控制候选选项间客观质量差距 $\epsilon$，揭示了前沿大语言模型即便具备充足推理能力也极易被权威偏见、羊群效应及指令偏见误导的脆弱性。

**[ModelLens: Finding the Best for Your Task from Myriads of Models](modellens_finding_the_best_for_your_task_from_myriads_of_models.md)**

:   提出了首个面向海量开源生态的开箱即用模型推荐框架 ModelLens，从公开排行榜交互中学习隐式能力图谱，将可预测的结构先验与残差交互解耦，在无需对目标数据集执行候选模型前向推理的前提下实现高质量模型排序。

**[Simple Projection-Free Algorithm for Contextual Recommendation with Logarithmic Regret and Robustness](simple_projection-free_algorithm_for_contextual_recommendation_with_logarithmic_.md)**

:   针对隐式反馈下的上下文推荐（在线逆线性优化）问题，本文提出利用推荐决策的正缩放不变性（非良规性）消除传统在线牛顿步必须的马氏距离投影，构造出每轮仅需 $O(d^2)$ 时间、具备 $O(d \log T)$ 对数遗憾界且天然抵抗次优动作反馈的无投影二阶算法 CoRectron。

**[Trie-Aware Transformers for Generative Recommendation](trie-aware_transformers_for_generative_recommendation.md)**

:   针对现有生成式推荐模型将层次语义 ID 展平为一维序列而忽略前缀树拓扑的缺陷，本文提出模型无关且零超参的 TrieRec，通过结构感知绝对位置编码（TAE）聚合前缀路径消除语义歧义，并借助拓扑感知相对位置编码（TRE）注入基于最近公共祖先的注意力偏置，在三大主流骨干模型上取得平均 8.83% 的相对增益。
