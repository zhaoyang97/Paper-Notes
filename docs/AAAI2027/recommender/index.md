---
title: >-
  AAAI2027 推荐系统论文汇总 · 6篇论文解读
description: >-
  6篇AAAI2027的推荐系统方向论文解读，涵盖推荐系统、LLM、个性化生成、多模态、扩散模型等方向。覆盖该方向前沿研究进展与技术创新，每篇含一句话总结、核心思想、方法详解、实验结果与局限性分析，5分钟读懂一篇论文核心思想，助你快速跟进AI领域最新研究动态、学术前沿趋势与核心技术突破。
tags:
  - "AAAI2027"
  - "推荐系统"
  - "论文解读"
  - "论文笔记"
  - "LLM"
  - "个性化生成"
  - "多模态"
  - "扩散模型"
item_list:
  - u: "base-preserving_boundary_calibration_for_llm-enhanced_sequential_recommendation/"
    t: "Base-Preserving Boundary Calibration for LLM-Enhanced Sequential Recommendation"
  - u: "is_personalized_modality_weighting_actually_personalized_a_controlled_audit_of_p/"
    t: "Is Personalized Modality Weighting Actually Personalized? A Controlled Audit of Personalization Claims in Multimodal Recommenders"
  - u: "learning_path_recommendation_via_self-corrective_discrete_diffusion_with_pedagog/"
    t: "Learning Path Recommendation via Self-Corrective Discrete Diffusion with Pedagogically Aware Guidance"
  - u: "roblock_wide_and_deep_scaling_of_recommender_systems_via_embedding_collapse_miti/"
    t: "RoBlock: Wide and Deep Scaling of Recommender Systems via Embedding Collapse Mitigation"
  - u: "semantic_tokens_beat_ids_in_large_ranking_models_a_scaling_law_perspective/"
    t: "Semantic Tokens Beat IDs in Large Ranking Models: A Scaling Law Perspective"
  - u: "understanding_the_core_generative_temporal-hierarchical_behavior_modeling_for_re/"
    t: "Understanding the Core: Generative Temporal-Hierarchical Behavior Modeling for Recommendation"
item_total: 6
---

<!-- 由 src/gen_blog_index.py 自动生成 -->
# 🎁 推荐系统

**🤖 AAAI2027** · **6** 篇论文解读

📌 **同领域跨会议浏览：** [🔬 ICLR2026 (24)](../../ICLR2026/recommender/index.md) · [💬 ACL2026 (22)](../../ACL2026/recommender/index.md) · [🧪 ICML2026 (11)](../../ICML2026/recommender/index.md) · [🤖 AAAI2026 (27)](../../AAAI2026/recommender/index.md) · [🧠 NeurIPS2025 (24)](../../NeurIPS2025/recommender/index.md) · [🧪 ICML2025 (17)](../../ICML2025/recommender/index.md)

🔥 **高频主题：** 推荐系统 ×5

**[Base-Preserving Boundary Calibration for LLM-Enhanced Sequential Recommendation](base-preserving_boundary_calibration_for_llm-enhanced_sequential_recommendation.md)**

:   BPBC 为大语言模型（LLM）增强的序列推荐器加上一条梯度隔离、有幅度上限、由验证集选择门控的分数修正支路，在保护大分差顺序的同时，在原文九组数据集与骨干组合中均提高了 HR@10 和 NDCG@10。

**[Is Personalized Modality Weighting Actually Personalized? A Controlled Audit of Personalization Claims in Multimodal Recommenders](is_personalized_modality_weighting_actually_personalized_a_controlled_audit_of_p.md)**

:   作者在统一推荐骨干上比较六种加权头，发现打乱用户权重会损害某些模型的排序，但这不代表原模型胜过学习得到的共享模态权重，后者已经贡献了大部分成对排序收益。

**[Learning Path Recommendation via Self-Corrective Discrete Diffusion with Pedagogically Aware Guidance](learning_path_recommendation_via_self-corrective_discrete_diffusion_with_pedagog.md)**

:   LPR-Diff 把个性化学习路径推荐建模为可反复修改的离散序列补全，用先修关系训练去噪器，并用知识追踪模型在采样时兼顾目标掌握度和学习难度，在原论文的同模拟器主实验中取得六组最高平均学习成效。

**[RoBlock: Wide and Deep Scaling of Recommender Systems via Embedding Collapse Mitigation](roblock_wide_and_deep_scaling_of_recommender_systems_via_embedding_collapse_miti.md)**

:   RoBlock 在推荐模型的每个交互块中重整嵌入谱、解耦低维分量并逐字段重组，在 Criteo 和 Avazu 上缓解深层嵌入塌陷，并提高点击率预测的测试 AUC。

**[Semantic Tokens Beat IDs in Large Ranking Models: A Scaling Law Perspective](semantic_tokens_beat_ids_in_large_ranking_models_a_scaling_law_perspective.md)**

:   TRM 用行为对齐的语义词元及其高频组合替换排序器的物品和查询 ID，并以词元预测辅助行为打分；在视频搜索日志上，TRM-RankMixer 相对 7M DLRM-MLP 的点击 AUC 提升 0.65%，稀疏存储据报减少 72%。

**[Understanding the Core: Generative Temporal-Hierarchical Behavior Modeling for Recommendation](understanding_the_core_generative_temporal-hierarchical_behavior_modeling_for_re.md)**

:   GAMER 把局部交互压缩成带行为深度的时序状态，再用行为条件解码生成物品；在 ShortVideoAD 的语义 ID 核心行为检索中，HR@10 和 NDCG@10 相对 MBGen 分别提升 22.13% 和 33.73%。
