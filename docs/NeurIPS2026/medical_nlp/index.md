---
title: >-
  NeurIPS2026 医疗LLM论文汇总 · 3篇论文解读
description: >-
  3篇NeurIPS2026的医疗 LLM 方向论文解读，涵盖 LLM、个性化生成、Agent、医学影像等方向。覆盖该方向前沿研究进展与技术创新，每篇含一句话总结、核心思想、方法详解、实验结果与局限性分析，5分钟读懂一篇论文核心思想，助你快速跟进AI领域最新研究动态、学术前沿趋势与核心技术突破。
tags:
  - "NeurIPS2026"
  - "医疗 LLM"
  - "论文解读"
  - "论文笔记"
  - "LLM"
  - "个性化生成"
  - "Agent"
  - "医学影像"
item_list:
  - u: "physicianbench_evaluating_llm_agents_in_real-world_ehr_environments/"
    t: "PhysicianBench: Evaluating LLM Agents in Real-World EHR Environments"
  - u: "medmemorybench_benchmarking_agent_memory_in_personalized_healthcare/"
    t: "MedMemoryBench: Benchmarking Agent Memory in Personalized Healthcare"
  - u: "medmarks_a_comprehensive_open_source_llm_benchmark_suite_for_medical_tasks/"
    t: "Medmarks: A Comprehensive Open-Source LLM Benchmark Suite for Medical Tasks"
item_total: 3
---

<!-- 由 src/gen_blog_index.py 自动生成 -->
# 🩺 医疗 LLM

**🧠 NeurIPS2026** · **3** 篇论文解读

📌 **同领域跨会议浏览：** [🤖 AAAI2027 (1)](../../AAAI2027/medical_nlp/index.md) · [💬 EMNLP2026 (10)](../../EMNLP2026/medical_nlp/index.md) · [📷 CVPR2026 (1)](../../CVPR2026/medical_nlp/index.md) · [🔬 ICLR2026 (20)](../../ICLR2026/medical_nlp/index.md) · [💬 ACL2026 (49)](../../ACL2026/medical_nlp/index.md) · [🧪 ICML2026 (4)](../../ICML2026/medical_nlp/index.md)

🔥 **高频主题：** LLM ×2

**[PhysicianBench: Evaluating LLM Agents in Real-World EHR Environments](physicianbench_evaluating_llm_agents_in_real-world_ehr_environments.md)**

:   斯坦福团队推出 PhysicianBench，基于真实临床电子会诊案例与标准 FHIR 电子健康档案环境构建了包含 100 个长程任务与 670 个检查点的可验证执行评测基准，全面揭示当前 LLM Agent 应对复杂临床多步工作流的显著能力断层。

**[MedMemoryBench: Benchmarking Agent Memory in Personalized Healthcare](medmemorybench_benchmarking_agent_memory_in_personalized_healthcare.md)**

:   针对个性化医疗智能体在长时程多轮交互中的记忆挑战，构建了基于真实慢病病程轨迹与临床高危陷阱事件的基准 MedMemoryBench，并提出动态流式边建边评协议，首次系统揭示了记忆饱和导致推理崩溃的瓶颈。

**[Medmarks: A Comprehensive Open-Source LLM Benchmark Suite for Medical Tasks](medmarks_a_comprehensive_open_source_llm_benchmark_suite_for_medical_tasks.md)**

:   Medmarks 提出了一个完全开源且覆盖 30 个医疗任务基准的自动化评测套件（划分可验证任务 Medmarks-V 与开放式推理任务 Medmarks-OE），系统评测了 61 个模型与 71 种配置，并将 8 个具备训练/测试集切分的环境构建为支持医疗强化学习后训练的 Medmarks-T 环境。
