---
title: >-
  AAAI2027 安全论文汇总 · 14篇论文解读
description: >-
  14篇AAAI2027的安全方向论文解读，涵盖对抗鲁棒、LLM、水印/隐写、多模态等方向。覆盖该方向前沿研究进展与技术创新，每篇含一句话总结、核心思想、方法详解、实验结果与局限性分析，5分钟读懂一篇论文核心思想，助你快速跟进AI领域最新研究动态、学术前沿趋势与核心技术突破。
tags:
  - "AAAI2027"
  - "安全"
  - "论文解读"
  - "论文笔记"
  - "对抗鲁棒"
  - "LLM"
  - "水印/隐写"
  - "多模态"
item_list:
  - u: "badgnn_multi-class_adaptive_and_learnable_graph_backdoor_attack/"
    t: "BadGNN: Multi-Class, Adaptive, and Learnable Graph Backdoor Attack"
  - u: "casial_geometric_distortion_robust_image_watermarking/"
    t: "CASIAL: Geometric Distortion Robust Image Watermarking"
  - u: "detection_is_not_protection_what_public_audits_certify_after_llm_reranking/"
    t: "Detection Is Not Protection: What Public Audits Certify After LLM Reranking"
  - u: "dnmpl_dual-negative_multimodal_prompt_learning_for_few-shot_out-of-distribution_/"
    t: "DNMPL: Dual-Negative Multimodal Prompt Learning for Few-Shot Out-of-Distribution Detection"
  - u: "does_llm_unlearning_really_forget_auditing_membership_via_relative_rank_comparis/"
    t: "Does LLM Unlearning Really Forget? Auditing Membership via Relative Rank Comparison"
  - u: "legato_good_identity_unlearning_is_continuous/"
    t: "LEGATO: Good Identity Unlearning Is Continuous"
  - u: "quality-aware_fragile_watermarking_for_tamper-sensitive_verification_of_llm_outp/"
    t: "Quality-Aware Fragile Watermarking for Tamper-Sensitive Verification of LLM Outputs"
  - u: "shiftshield_detecting_jailbreak_attacks_against_large_vision-language_models_via/"
    t: "ShiftShield: Detecting Jailbreak Attacks against Large Vision-Language Models via Monitoring Perception-to-Decision Safety Dynamics"
  - u: "simulating_the_patient_not_just_the_population_aligning_autoregressive_patient_s/"
    t: "Simulating the Patient, Not Just the Population: Aligning Autoregressive Patient Simulators for Clinical Faithfulness"
  - u: "the_curse_of_helpfulness_inverse_scaling_law_in_robustness_to_distractor_instruc/"
    t: "The Curse of Helpfulness: Inverse Scaling Law in Robustness to Distractor Instructions via DistractionIF"
  - u: "tree-constrained_adaptive_coverage_search_for_knowledge_extraction_attacks_again/"
    t: "Tree-Constrained Adaptive Coverage Search for Knowledge Extraction Attacks against Retrieval-Augmented Generation"
  - u: "uncommit_unlearning_overcommitment_to_reduce_hallucinations_in_large_language_mo/"
    t: "UnCommit: Unlearning Overcommitment to Reduce Hallucinations in Large Language Models"
  - u: "untrusted_audio_adapters_supply-chain_risks_in_audio_language_models/"
    t: "Untrusted Audio Adapters: Supply-Chain Risks in Audio Language Models"
  - u: "when_routine_chats_turn_toxic_unintended_long-term_state_poisoning_in_personaliz/"
    t: "When Routine Chats Turn Toxic: Unintended Long-Term State Poisoning in Personalized Agents"
item_total: 14
---

<!-- 由 src/gen_blog_index.py 自动生成 -->
# 🔒 安全

**🤖 AAAI2027** · **14** 篇论文解读

📌 **同领域跨会议浏览：** [🔬 ICLR2027 (38)](../../ICLR2027/llm_safety/index.md) · [🧠 NeurIPS2026 (48)](../../NeurIPS2026/llm_safety/index.md) · [💬 EMNLP2026 (21)](../../EMNLP2026/llm_safety/index.md) · [🎞️ ECCV2026 (13)](../../ECCV2026/llm_safety/index.md) · [📷 CVPR2026 (166)](../../CVPR2026/llm_safety/index.md) · [🔬 ICLR2026 (329)](../../ICLR2026/llm_safety/index.md)

🔥 **高频主题：** 对抗鲁棒 ×5 · LLM ×4 · 水印/隐写 ×2 · 多模态 ×2

**[BadGNN: Multi-Class, Adaptive, and Learnable Graph Backdoor Attack](badgnn_multi-class_adaptive_and_learnable_graph_backdoor_attack.md)**

:   这项基准研究显示，图分类器在干净样本上的表现即使接近正常，多种受测防御也未必能把定向错误降到可接受的水平。

**[CASIAL: Geometric Distortion Robust Image Watermarking](casial_geometric_distortion_robust_image_watermarking.md)**

:   CASIAL 用载体感知扩散分布水印证据，再用空间注意力聚合错位证据，在 16 类白盒失真下取得 99.40% 的平均比特准确率，同时保持 40.82 dB 的数字图像 PSNR。

**[Detection Is Not Protection: What Public Audits Certify After LLM Reranking](detection_is_not_protection_what_public_audits_certify_after_llm_reranking.md)**

:   本文在固定候选池上计算通过审计的记录所能证明的最低正确率，并区分公开汇总、承诺后挑战和直接目标证据各自能排除哪类不确定性。

**[DNMPL: Dual-Negative Multimodal Prompt Learning for Few-Shot Out-of-Distribution Detection](dnmpl_dual-negative_multimodal_prompt_learning_for_few-shot_out-of-distribution_.md)**

:   DNMPL 在冻结的 CLIP 上用互补视觉分支和混淆引导负语义联合判断图像是否分布外，在 ImageNet-1K 的近分布外基准上，相对所比较的少样本基线逐指标最优值将 FPR95 降低 4.81 个百分点、将 AUROC 提高 3.39 个百分点。

**[Does LLM Unlearning Really Forget? Auditing Membership via Relative Rank Comparison](does_llm_unlearning_really_forget_auditing_membership_via_relative_rank_comparis.md)**

:   在授权的内部评估中，两套基准上的近似遗忘检查点仍表现出较强的集合级区分信号，而仅保留集重训之间的负对照在 TOFU 上接近随机水平。

**[LEGATO: Good Identity Unlearning Is Continuous](legato_good_identity_unlearning_is_continuous.md)**

:   LEGATO 冻结图像生成器，用可调的连续特征变换降低指定身份的输出相似度，并通过轨迹正则化减少遗忘对其他输出的影响。

**[Quality-Aware Fragile Watermarking for Tamper-Sensitive Verification of LLM Outputs](quality-aware_fragile_watermarking_for_tamper-sensitive_verification_of_llm_outp.md)**

:   论文用带密钥的递推状态和可延后满足的滑动窗口约束验证大语言模型输出的完整性，在两种模型的默认内部编辑评测中均无观测误接受，同时比逐词元硬约束显著降低困惑度代价。

**[ShiftShield: Detecting Jailbreak Attacks against Large Vision-Language Models via Monitoring Perception-to-Decision Safety Dynamics](shiftshield_detecting_jailbreak_attacks_against_large_vision-language_models_via.md)**

:   ShiftShield 不改动目标视觉语言模型，而是联合监测内部风险感知与拒绝倾向；论文报告，在四个模型上，相对无防御推理的平均攻击成功率下降 18.8–36.9 个百分点。

**[Simulating the Patient, Not Just the Population: Aligning Autoregressive Patient Simulators for Clinical Faithfulness](simulating_the_patient_not_just_the_population_aligning_autoregressive_patient_s.md)**

:   CLiPS 在自回归患者模拟器内引入个体文本条件、知识引导微调和人口学约束，在 MIMIC-IV 的回顾性实验中改善了诊断吻合度和治疗覆盖度，并消除了预定义规则覆盖的诊断冲突。

**[The Curse of Helpfulness: Inverse Scaling Law in Robustness to Distractor Instructions via DistractionIF](the_curse_of_helpfulness_inverse_scaling_law_in_robustness_to_distractor_instruc.md)**

:   DistractionIF 用参考文本上的任务衡量模型能否守住数据与指令的边界：Qwen3 非思考模式的宏平均通过率随规模总体下降，而一次 8B 强化学习实验表明，这项能力可以部分恢复。

**[Tree-Constrained Adaptive Coverage Search for Knowledge Extraction Attacks against Retrieval-Augmented Generation](tree-constrained_adaptive_coverage_search_for_knowledge_extraction_attacks_again.md)**

:   在受控的文本检索增强生成基准中，开启检索时可观察到合成标记泄露，且受测的生成端防御并未消除语料内容的残余暴露。

**[UnCommit: Unlearning Overcommitment to Reduce Hallucinations in Large Language Models](uncommit_unlearning_overcommitment_to_reduce_hallucinations_in_large_language_mo.md)**

:   UnCommit 从模型自己在事实问答中无据作答的样本中识别低维表征子空间，用 LoRA 教模型在依据不足时弃答，在三种模型和五个受控基准上的平均错误作答率比最强 FCR 基线 R-Tuning 低 9.6 个百分点。

**[Untrusted Audio Adapters: Supply-Chain Risks in Audio Language Models](untrusted_audio_adapters_supply-chain_risks_in_audio_language_models.md)**

:   论文以要求提供听觉证据的音频问答为场景，联合评估任务效用、异常输出与下游动作选择，发现第三方适配器可以提高常规问答分数，但这种提升不能证明安装后的系统安全。

**[When Routine Chats Turn Toxic: Unintended Long-Term State Poisoning in Personalized Agents](when_routine_chats_turn_toxic_unintended_long-term_state_poisoning_in_personaliz.md)**

:   这篇论文用双语评测和可追溯的状态差异评分发现，日常对话也会改变个性化智能体的长期授权边界；StateGuard 在写回时审计并回滚可疑修改，使四个被测模型的残余 HS 降至 0.03–0.14。
