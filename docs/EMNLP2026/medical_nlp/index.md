---
title: >-
  EMNLP2026 医疗LLM论文汇总 · 10篇论文解读
description: >-
  10篇EMNLP2026的医疗 LLM 方向论文解读，涵盖医学影像、个性化生成、Agent、LLM等方向。覆盖该方向前沿研究进展与技术创新，每篇含一句话总结、核心思想、方法详解、实验结果与局限性分析，5分钟读懂一篇论文核心思想，助你快速跟进AI领域最新研究动态、学术前沿趋势与核心技术突破。
tags:
  - "EMNLP2026"
  - "医疗 LLM"
  - "论文解读"
  - "论文笔记"
  - "医学影像"
  - "个性化生成"
  - "Agent"
  - "LLM"
item_list:
  - u: "can_mllms_perceive_and_describe_medical_image_quality_beyond_sc/"
    t: "Can MLLMs Perceive and Describe Medical Image Quality Beyond Scores?"
  - u: "how_well_can_modern_llms_act_as_agent_cores_in_radiology_environments/"
    t: "How Well Can Modern LLMs Act as Agent Cores in Radiology Environments?"
  - u: "learning_personalized_prompts_for_healthcare/"
    t: "Learning Personalized Prompts for Healthcare Guidance"
  - u: "learning_personalized_prompts_for_healthcare_guidance/"
    t: "Learning Personalized Prompts for Healthcare Guidance"
  - u: "patient_zero_scaling_synthetic_patient_agents_to_real_world_di/"
    t: "Patient-Zero: Scaling Synthetic Patient Agents to Real-World Distributions without Real Patient Data"
  - u: "patient_zero_scaling_synthetic_patient_agents_to_real_world_distributions_withou/"
    t: "Patient-Zero: Scaling Synthetic Patient Agents to Real-World Distributions without Real Patient Data"
  - u: "dense_process_supervision_for_search_agents_via_faithful_knowled/"
    t: "Dense Process Supervision for Search Agents via Fact Utility Estimation"
  - u: "import_what_you_need_learning_when_and_how_to_augment_domain_knowledge_in/"
    t: "Import What You Need: Learning When and How to Augment Domain Knowledge in Clinical LLMs"
  - u: "medinsightbench_evaluating_medical_analytics_agents_on_multi_modal_cl/"
    t: "MedInsightBench: Evaluating Medical Analytics Agents on Multi-Modal Clinical Records"
  - u: "medpriv_bench_benchmarking_the_privacy_utility_trade_off_of_lar/"
    t: "MedPriv-Bench: Benchmarking the Privacy-Utility Trade-off of Large Language Models in Healthcare"
item_total: 10
---

<!-- 由 src/gen_blog_index.py 自动生成 -->
# 🩺 医疗 LLM

**💬 EMNLP2026** · **10** 篇论文解读

📌 **同领域跨会议浏览：** [🤖 AAAI2027 (1)](../../AAAI2027/medical_nlp/index.md) · [🧠 NeurIPS2026 (3)](../../NeurIPS2026/medical_nlp/index.md) · [📷 CVPR2026 (1)](../../CVPR2026/medical_nlp/index.md) · [🔬 ICLR2026 (20)](../../ICLR2026/medical_nlp/index.md) · [💬 ACL2026 (49)](../../ACL2026/medical_nlp/index.md) · [🧪 ICML2026 (4)](../../ICML2026/medical_nlp/index.md)

🔥 **高频主题：** 医学影像 ×4 · 个性化生成 ×2

**[Can MLLMs Perceive and Describe Medical Image Quality Beyond Scores?](can_mllms_perceive_and_describe_medical_image_quality_beyond_sc.md)**

:   MedQ-Bench 构建了首个涵盖 5 种成像模态、40 余种退化类型及 3,308 张图像的医学图像质量评估（IQA）多模态基准，提出解耦“低层感知辨识”与“专家级诊断描述”的全新范式，评测 23 个前沿 MLLM 揭示出当前模型在轻度退化感知与细粒度成对对比上的严重瓶颈，并尖锐指出医学专用大模型普遍存在“以诊断偏置掩盖质量缺陷”的系统性失效。

**[How Well Can Modern LLMs Act as Agent Cores in Radiology Environments?](how_well_can_modern_llms_act_as_agent_cores_in_radiology_environments.md)**

:   本文提出包含理想化合成层与真实执行层的双层评测基准 RadA-BenchPlat，系统揭示大语言模型在放射学多模态工具编排中存在高层规划合理但底层执行漂移的脱节瓶颈，并验证了工作流脚手架与按需工具生成机制的边界与局限。

**[Learning Personalized Prompts for Healthcare Guidance](learning_personalized_prompts_for_healthcare.md)**

:   提出 PPL（Personalized Prompt Learning）框架，结合目标患者历史体检时序预测与同质病例协同过滤生成粗粒度提示，再利用强化学习以医生历史真实指导语为奖励信号迭代优化离散词级提示，在无需修改或微调闭源商业大模型参数的前提下实现高质量端到端个性化医疗建议生成。

**[Learning Personalized Prompts for Healthcare Guidance](learning_personalized_prompts_for_healthcare_guidance.md)**

:   本文提出面向医疗指导的个性化提示学习框架 PPL，通过融合自身历史病历预测与相似病例协同信息构建个性化提示，并基于强化学习以医生实际诊疗建议为奖励信号进行离散词级优化，使闭源商业大模型无需微调即可生成高度个性化的专业医疗指导。

**[Patient-Zero: Scaling Synthetic Patient Agents to Real-World Distributions without Real Patient Data](patient_zero_scaling_synthetic_patient_agents_to_real_world_di.md)**

:   Patient-Zero 提出了一种无需真实病历的从头（ab initio）医疗智能体模拟框架，通过分层医学知识生成与流行病学属性分层采样打破隐私与多样性瓶颈，并构建基于语义-情景双轨认知记忆和 NLI 验证机制解决智能体在动态问诊中的稳定-可塑性困境。

**[Patient-Zero: Scaling Synthetic Patient Agents to Real-World Distributions without Real Patient Data](patient_zero_scaling_synthetic_patient_agents_to_real_world_distributions_withou.md)**

:   Patient-Zero 提出了一种完全脱离真实病例的从头合成（*ab initio*）虚拟病人智能体框架，通过四阶段因果分层合成协议消除隐私泄露并对齐真实流行病学分布，配合双轨认知记忆系统与自然语言推理（NLI）门控，彻底破解长程问诊中的“稳定性-可塑性困境”，在 6 万份跨专科病历合成中实现超过 98% 的临床有效性，并显著提升下游模型医学推理能力。

**[Dense Process Supervision for Search Agents via Fact Utility Estimation](dense_process_supervision_for_search_agents_via_faithful_knowled.md)**

:   针对搜索智能体强化学习中结果奖励信号稀疏且难以回溯中间步骤真实价值的局限，FactAgent 将交互历史显式解构为事实库，借助群体 rollout 统计进行贝叶斯效用估计与势能奖励塑形，以密集过程监督显著提升了多跳知识问答性能与检索精度。

**[Import What You Need: Learning When and How to Augment Domain Knowledge in Clinical LLMs](import_what_you_need_learning_when_and_how_to_augment_domain_knowledge_in.md)**

:   针对临床纵向预测中外部知识图谱注入盲目扩展导致的噪声稀释与计算膨胀问题，本文提出 ReTA 框架，将知识增强建模为逐就诊的强化学习路由策略，在离线蒸馏的高质量模板库上动态决策执行特征软注入、拓扑硬嫁接或自适应跳过，并借助双通道解耦编码实现高精度与低延迟的统一。

**[MedInsightBench: Evaluating Medical Analytics Agents on Multi-Modal Clinical Records](medinsightbench_evaluating_medical_analytics_agents_on_multi_modal_cl.md)**

:   本文提出了首个面向多模态病理全切片与临床报告的多步目标驱动型医疗洞见发现基准 MedInsightBench（含 332 个 TCGA 严选病例与 3,933 条专家核验洞见），并设计了协同视觉线索锚定、专用病理工具深析与多轮追问推进的多智能体系统 MedInsightAgent，系统性攻克了大模型在复杂临床推理中易保守、易脱节与缺乏深层推断能力的缺陷。

**[MedPriv-Bench: Benchmarking the Privacy-Utility Trade-off of Large Language Models in Healthcare](medpriv_bench_benchmarking_the_privacy_utility_trade_off_of_lar.md)**

:   MedPriv-Bench 是首个专门评估医疗开放式问答中隐私保护与临床效用权衡关系的基准，通过多智能体对抗注入敏感语境并结合微调 RoBERTa-NLI 高灵敏度判定，系统揭示了现有模型普遍存在的语境隐私泄漏风险及 SFT 与长度约束的防御优势。
