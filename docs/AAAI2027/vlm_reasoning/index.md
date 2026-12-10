---
title: >-
  AAAI2027 VLMReasoning论文汇总 · 7篇论文解读
description: >-
  7篇AAAI2027的 VLM Reasoning 方向论文解读，涵盖推理、LLM、多模态等方向。覆盖该方向前沿研究进展与技术创新，每篇含一句话总结、核心思想、方法详解、实验结果与局限性分析，5分钟读懂一篇论文核心思想，助你快速跟进AI领域最新研究动态、学术前沿趋势与核心技术突破。
tags:
  - "AAAI2027"
  - "VLM Reasoning"
  - "论文解读"
  - "论文笔记"
  - "推理"
  - "LLM"
  - "多模态"
item_list:
  - u: "advancing_multimodal_large_language_models_for_oracle_bone_inscription_interpret/"
    t: "Advancing Multimodal Large Language Models for Oracle Bone Inscription Interpretation via Grounded Chain-of-Thought"
  - u: "enhancing_visually_grounded_reasoning_through_counterfactual_cross-view_policy_o/"
    t: "Enhancing Visually Grounded Reasoning Through Counterfactual Cross-View Policy Optimization"
  - u: "harnessing_mllms_through_stateful_active_perception_for_3d_fine-grained_embodied/"
    t: "Harnessing MLLMs through Stateful Active Perception for 3D Fine-Grained Embodied Reasoning"
  - u: "mapvlm_hierarchical_map_understanding_from_spatial_perception_to_route-level_rea/"
    t: "MapVLM: Hierarchical Map Understanding from Spatial Perception to Route-Level Reasoning"
  - u: "save-cot_stepwise_actionable_verification_for_evidence-grounded_chain-of-thought/"
    t: "SAVE-CoT: Stepwise Actionable Verification for Evidence-Grounded Chain-of-Thought"
  - u: "skill-routed_agentic_delegation_for_tool-integrated_visual_reasoning/"
    t: "Skill-Routed Agentic Delegation for Tool-Integrated Visual Reasoning"
  - u: "think_then_look_active_spatial_reasoning_for_house-scale_3d_scene_understanding/"
    t: "Think, Then Look: Active Spatial Reasoning for House-Scale 3D Scene Understanding"
item_total: 7
---

<!-- 由 src/gen_blog_index.py 自动生成 -->
# 🧠 VLM Reasoning

**🤖 AAAI2027** · **7** 篇论文解读

📌 **同领域跨会议浏览：** [🎞️ ECCV2026 (18)](../../ECCV2026/vlm_reasoning/index.md) · [📷 CVPR2026 (150)](../../CVPR2026/vlm_reasoning/index.md) · [🔬 ICLR2026 (112)](../../ICLR2026/vlm_reasoning/index.md) · [💬 ACL2026 (32)](../../ACL2026/vlm_reasoning/index.md) · [🧪 ICML2026 (31)](../../ICML2026/vlm_reasoning/index.md) · [🤖 AAAI2026 (10)](../../AAAI2026/vlm_reasoning/index.md)

🔥 **高频主题：** 推理 ×7

**[Advancing Multimodal Large Language Models for Oracle Bone Inscription Interpretation via Grounded Chain-of-Thought](advancing_multimodal_large_language_models_for_oracle_bone_inscription_interpret.md)**

:   OBIVR 用 OBI-GCoT 的字框、阅读路径和释义逐阶段微调多模态大语言模型，在 OBI-GCoT 测试集上取得 0.456 的定位识别联合 F1（IoU 阈值 0.50）和 0.789 的释义 BERTScore，但在手写 PD-OBS 上未超过 AlphaOracle。

**[Enhancing Visually Grounded Reasoning Through Counterfactual Cross-View Policy Optimization](enhancing_visually_grounded_reasoning_through_counterfactual_cross-view_policy_o.md)**

:   CXPO 用同题异答的图像对训练视觉语言模型，再用逐词元散度鼓励模型对换图作出反应，在 FCIP-Bench 反事实视图上较三款基础模型平均提高 27.3 个百分点。

**[Harnessing MLLMs through Stateful Active Perception for 3D Fine-Grained Embodied Reasoning](harnessing_mllms_through_stateful_active_perception_for_3d_fine-grained_embodied.md)**

:   AffordHarness 让冻结的多模态大语言模型（MLLM）根据尚未排除的候选部件主动获取新视角，再利用累积视图更新判断，在 SceneFun3D 验证集达到 29.33 mAP 和 23.72 mIoU。

**[MapVLM: Hierarchical Map Understanding from Spatial Perception to Route-Level Reasoning](mapvlm_hierarchical_map_understanding_from_spatial_perception_to_route-level_rea.md)**

:   MapVLM 用覆盖三层空间能力的 MapCogBench 联合微调一个 8B 视觉语言模型，再用可验证奖励强化路线推理，在同一基准上把路线描述和路线规划的准确率从基座的 0.000 分别提高到 0.770 和 0.720。

**[SAVE-CoT: Stepwise Actionable Verification for Evidence-Grounded Chain-of-Thought](save-cot_stepwise_actionable_verification_for_evidence-grounded_chain-of-thought.md)**

:   SAVE-CoT 在视觉问答的推理过程中先检查和补充每步证据，再决定是将该步连同证据写入思维链，还是撤回重试；Qwen3-VL-8B 在 MathVista 上的准确率达到 88.3%，而表中最佳对照为 82.9%。

**[Skill-Routed Agentic Delegation for Tool-Integrated Visual Reasoning](skill-routed_agentic_delegation_for_tool-integrated_visual_reasoning.md)**

:   SAGE 把图像问答的全局规划与局部取证放在不同上下文，由编排器按需派发视觉技能，最终只综合必要证据；在十个评测设置中表现领先或有竞争力，但隔离上下文不等于降低系统总开销。

**[Think, Then Look: Active Spatial Reasoning for House-Scale 3D Scene Understanding](think_then_look_active_spatial_reasoning_for_house-scale_3d_scene_understanding.md)**

:   SpatialReasoner 让视觉语言模型按题目从预建的多楼层三维地图中逐步取证，结合自纠错微调与空间奖励训练，在 H2U3D 测试集上取得 64.9% 的四选一准确率。
