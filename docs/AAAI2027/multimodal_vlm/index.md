---
title: >-
  AAAI2027 多模态VLM论文汇总 · 12篇论文解读
description: >-
  12篇AAAI2027的多模态 VLM 方向论文解读，涵盖多模态、LLM、目标跟踪等方向。覆盖该方向前沿研究进展与技术创新，每篇含一句话总结、核心思想、方法详解、实验结果与局限性分析，5分钟读懂一篇论文核心思想，助你快速跟进AI领域最新研究动态、学术前沿趋势与核心技术突破。
tags:
  - "AAAI2027"
  - "多模态 VLM"
  - "论文解读"
  - "论文笔记"
  - "多模态"
  - "LLM"
  - "目标跟踪"
item_list:
  - u: "clear_unlocking_generative_potential_for_degraded_image_understanding_in_unified/"
    t: "CLEAR: Unlocking Generative Potential for Degraded Image Understanding in Unified Multimodal Models"
  - u: "cofe_advancing_visual_document_understanding_with_coarse-plus-fine_encoding_in_m/"
    t: "CoFE: Advancing Visual Document Understanding with Coarse-plus-Fine Encoding in Multimodal Large Language Models"
  - u: "csa_training-free_test-time_adaptation_via_correlation_space_transformation/"
    t: "CSA: Training-Free Test-Time Adaptation via Correlation Space Transformation"
  - u: "fighting_fire_with_fire_on_the_feasibility_of_protecting_exercises_against_ai_ch/"
    t: "Fighting Fire with Fire: On the Feasibility of Protecting Exercises Against AI Cheating"
  - u: "fire_fisher-inspired_representation_enhancement_for_vision-language_model_adapta/"
    t: "FIRE: Fisher-Inspired Representation Enhancement for Vision-Language Model Adaptation"
  - u: "fvg-pt_adaptive_foreground_view-guided_prompt_tuning_for_clip-based_vision-langu/"
    t: "FVG-PT: Adaptive Foreground View-Guided Prompt Tuning for CLIP-based Vision-Language Models"
  - u: "latent_semantic_stress_in_behaviorally_correct_vision-language_decisions/"
    t: "Latent Semantic Stress in Behaviorally Correct Vision-Language Decisions"
  - u: "learning_what_to_look_at_visual-advantage_on-policy_distillation_for_mllms/"
    t: "Learning What to Look At: Visual-Advantage On-Policy Distillation for MLLMs"
  - u: "neuronspark-vision_parameter-matched_spiking_visual_towers_for_frozen_multimodal/"
    t: "NeuronSpark-Vision: Parameter-Matched Spiking Visual Towers for Frozen Multimodal Models"
  - u: "pacola_guiding_low-rank_adaptation_with_paired-prototype_completion_for_visual_r/"
    t: "PaCoLA: Guiding Low-Rank Adaptation with Paired-Prototype Completion for Visual Recognition with Missing Modalities"
  - u: "response-aware_trigger_injection_for_mllm_copyright_tracking/"
    t: "Response-Aware Trigger Injection for MLLM Copyright Tracking"
  - u: "vista_auditing_semantic_divergence_in_vision-language_models/"
    t: "VISTA: Auditing Semantic Divergence in Vision-Language Models"
item_total: 12
---

<!-- 由 src/gen_blog_index.py 自动生成 -->
# 🧩 多模态 VLM

**🤖 AAAI2027** · **12** 篇论文解读

📌 **同领域跨会议浏览：** [🎞️ ECCV2026 (39)](../../ECCV2026/multimodal_vlm/index.md) · [📷 CVPR2026 (418)](../../CVPR2026/multimodal_vlm/index.md) · [🔬 ICLR2026 (211)](../../ICLR2026/multimodal_vlm/index.md) · [💬 ACL2026 (82)](../../ACL2026/multimodal_vlm/index.md) · [🧪 ICML2026 (89)](../../ICML2026/multimodal_vlm/index.md) · [🤖 AAAI2026 (74)](../../AAAI2026/multimodal_vlm/index.md)

🔥 **高频主题：** 多模态 ×7

**[CLEAR: Unlocking Generative Potential for Degraded Image Understanding in Unified Multimodal Models](clear_unlocking_generative_potential_for_degraded_image_understanding_in_unified.md)**

:   CLEAR 让统一多模态模型在退化图像证据不足时按需生成视觉潜表示，用最终答案为文本与视觉动作共同提供训练信号，将 Bagel 在 MMD-Bench 高强度退化条件下的宏平均从 59.57 提升至 64.97。

**[CoFE: Advancing Visual Document Understanding with Coarse-plus-Fine Encoding in Multimodal Large Language Models](cofe_advancing_visual_document_understanding_with_coarse-plus-fine_encoding_in_m.md)**

:   CoFE 让 Qwen3-VL 从整页缩略图读取布局、用门控后的原分辨率特征补足细节，将每页非填充视觉 token 从 1,312 个压到 282 个，并在可验证奖励强化学习后取得主表十项任务中的六项最高分。

**[CSA: Training-Free Test-Time Adaptation via Correlation Space Transformation](csa_training-free_test-time_adaptation_via_correlation_space_transformation.md)**

:   CSA 用无标签测试流中的视觉类别原型和固定文本原型估计联合相关空间，再按相关性加权修正冻结 CLIP 的分类分数，在 ViT-B/16 上取得 72.00% 的跨数据集平均准确率和 66.05% 的分布外平均准确率。

**[Fighting Fire with Fire: On the Feasibility of Protecting Exercises Against AI Cheating](fighting_fire_with_fire_on_the_feasibility_of_protecting_exercises_against_ai_ch.md)**

:   这项可行性研究检验图文选择题能否为持续盲抄 AI 答案提供统计线索；在教师给定的学生行为模型下，覆盖范围内的灵敏度较高，但误报率对该行为模型高度敏感。

**[FIRE: Fisher-Inspired Representation Enhancement for Vision-Language Model Adaptation](fire_fisher-inspired_representation_enhancement_for_vision-language_model_adapta.md)**

:   FIRE 用冻结的图文记忆检索与输入图像相关的语义，再按图文一致性限制轻量校准对分类分数的改动，在 11 个数据集上的基类到新类评测中取得 81.68% 的平均调和均值。

**[FVG-PT: Adaptive Foreground View-Guided Prompt Tuning for CLIP-based Vision-Language Models](fvg-pt_adaptive_foreground_view-guided_prompt_tuning_for_clip-based_vision-langu.md)**

:   FVG-PT 在冻结的 CLIP 提示调优骨干上，用逐样本加权的前景蒸馏改善基类分类，并让新类分支单独融合骨干与零样本 CLIP；接到 CoOp 上后，11 个数据集上的平均基类—新类准确率调和均值从 75.09 提高到 77.76。

**[Latent Semantic Stress in Behaviorally Correct Vision-Language Decisions](latent_semantic_stress_in_behaviorally_correct_vision-language_decisions.md)**

:   S3E 在换序后仍答对的图文二选一题上，用文本和图像对照揭示答案前的潜在语义压力，并通过留出集激活干预检验这种表征变化是否影响正确选项的分数优势。

**[Learning What to Look At: Visual-Advantage On-Policy Distillation for MLLMs](learning_what_to_look_at_visual-advantage_on-policy_distillation_for_mllms.md)**

:   VA-OPD 在同一生成前缀下用证据裁剪和纯噪声分别为候选词元打分，把图像支持的候选变成更强的蒸馏目标，提高了两个模型规模的视觉问答平均准确率，且不增加部署时的视觉分支。

**[NeuronSpark-Vision: Parameter-Matched Spiking Visual Towers for Frozen Multimodal Models](neuronspark-vision_parameter-matched_spiking_visual_towers_for_frozen_multimodal.md)**

:   NeuronSpark-Vision 用参数量匹配的脉冲递归视觉塔替换 Qwen3-VL 的原视觉模块，在不改变语言接收端的情况下保留了五项图像问答任务平均 95.7% 的原版得分，并给出固定阈值子路径的精确硬件映射。

**[PaCoLA: Guiding Low-Rank Adaptation with Paired-Prototype Completion for Visual Recognition with Missing Modalities](pacola_guiding_low-rank_adaptation_with_paired-prototype_completion_for_visual_r.md)**

:   PaCoLA 为缺图或缺文本的 CLIP 分类检索成对原型，用遮盖校准和分支解耦训练低秩适配器，在三个图文基准的 27 个主表设置均超过所比较的参数高效微调方法。

**[Response-Aware Trigger Injection for MLLM Copyright Tracking](response-aware_trigger_injection_for_mllm_copyright_tracking.md)**

:   OriginTrace 在受控实验中以多模态模型的黑箱行为为谱系线索；部分已知衍生模型上的响应匹配率明显改善，但结果不能独立判定权属。

**[VISTA: Auditing Semantic Divergence in Vision-Language Models](vista_auditing_semantic_divergence_in_vision-language_models.md)**

:   VISTA 对同一批图文查询重复采样，将单个模型的回答集中度与它相对同侪的语义差异合成审计分数；在 6 个视觉语言模型、19 个主题中筛出 142 个高分案例，供人工复核而非直接判错。
