---
title: >-
  ICLR2027 代码智能论文汇总 · 10篇论文解读
description: >-
  10篇ICLR2027的代码智能方向论文解读，涵盖 LLM、动态场景、压缩/编码、代码智能、Agent、时序预测等方向。覆盖该方向前沿研究进展与技术创新，每篇含一句话总结、核心思想、方法详解、实验结果与局限性分析，5分钟读懂一篇论文核心思想。
tags:
  - "ICLR2027"
  - "代码智能"
  - "论文解读"
  - "论文笔记"
  - "LLM"
  - "动态场景"
  - "压缩/编码"
  - "Agent"
  - "时序预测"
item_list:
  - u: "4dcodebench_benchmarking_agents_on_inverse_graphics_of_dynamic_scenes/"
    t: "4DCodeBench: Benchmarking Agents on Inverse Graphics of Dynamic Scenes"
  - u: "database_context_compression_for_text-to-sql_on_real-world_large_databases/"
    t: "Database Context Compression for Text-to-SQL on Real-World Large Databases"
  - u: "datalogbench_evaluating_large_language_models_on_text-to-datalog_synthesis/"
    t: "DatalogBench: Evaluating Large Language Models on Text-to-Datalog Synthesis"
  - u: "duodiscover_code_optimization_by_discovering_what_to_optimize_and_how_to_evaluat/"
    t: "DuoDiscover: Code Optimization by Discovering What to Optimize and How to Evaluate"
  - u: "isomorphism_is_not_enough_an_agentic_audit_of_verified_code_generation_in_lean/"
    t: "Isomorphism Is Not Enough: An Agentic Audit of Verified Code Generation in Lean"
  - u: "knowing_when_to_stop_the_evidenceaction_gap_in_coding_agents/"
    t: "Knowing When to Stop: The Evidence–Action Gap in Coding Agents"
  - u: "llm-evolved_domain-independent_heuristics_for_symbolic_ai_planning/"
    t: "LLM-Evolved Domain-Independent Heuristics for Symbolic AI Planning"
  - u: "swe-interact_reimagining_swe_benchmarks_as_user-driven_long-horizon_coding_sessi/"
    t: "SWE-Interact: Reimagining SWE Benchmarks as User-Driven Long-Horizon Coding Sessions"
  - u: "tqts-bench_a_multi-syntax_benchmark_for_text-to-query_over_time-series_databases/"
    t: "TQTS-Bench: A Multi-Syntax Benchmark for Text-to-Query over Time-Series Databases"
  - u: "understanding_scattered_forest_search_a_version-space_perspective_on_multi-turn_/"
    t: "Understanding Scattered Forest Search: A Version-Space Perspective on Multi-Turn Program Correction"
item_total: 10
---

<!-- 由 src/gen_blog_index.py 自动生成 -->
# 💻 代码智能

**🔬 ICLR2027** · **10** 篇论文解读

📌 **同领域跨会议浏览：** [🤖 AAAI2027 (4)](../../AAAI2027/code_intelligence/index.md) · [🧠 NeurIPS2026 (52)](../../NeurIPS2026/code_intelligence/index.md) · [💬 EMNLP2026 (25)](../../EMNLP2026/code_intelligence/index.md) · [🎞️ ECCV2026 (2)](../../ECCV2026/code_intelligence/index.md) · [🔬 ICLR2026 (58)](../../ICLR2026/code_intelligence/index.md) · [💬 ACL2026 (49)](../../ACL2026/code_intelligence/index.md)

🔥 **高频主题：** LLM ×2

**[4DCodeBench: Benchmarking Agents on Inverse Graphics of Dynamic Scenes](4dcodebench_benchmarking_agents_on_inverse_graphics_of_dynamic_scenes.md)**

:   本文提出面向动态场景代码化逆图形学的基准 4DCodeBench（100 个真实视频 + 100 个带 4D 真值的合成场景），要求多模态代码智能体将视频重建为可执行 4D 图形程序，对 18 个前沿模型的评测表明，即使外观与静态几何重建已相当成熟，动态物理演化仍是普遍短板（最强模型 GPT-6 Astra [Max] 静态得分 0.91、动态仅 0.67）。

**[Database Context Compression for Text-to-SQL on Real-World Large Databases](database_context_compression_for_text-to-sql_on_real-world_large_databases.md)**

:   本文提出面向真实大规模企业数据库的上下文压缩中间件 DbCC，基于统一的支持度-增益组件分解原理（SGCF）对数据库模式、列语义与外部文档进行两阶段重写，在 Spider 2.0-Snow 大型数据库上将输入 token 从 2.6M 压缩至 34.7K，并将模式链接严格召回率从 0% 提升至 56.5%–63.1%。

**[DatalogBench: Evaluating Large Language Models on Text-to-Datalog Synthesis](datalogbench_evaluating_large_language_models_on_text-to-datalog_synthesis.md)**

:   本文构建了包含 136 个 Soufflé 方言任务的 Text-to-Datalog 评测基准 DatalogBench，通过变异分析验证的执行预言机系统评测 6 个大语言模型与 2 个编程智能体，发现直接提示最高精确匹配仅 75.7% 且以辅助谓词未声明导致的编译失败为主，而编程智能体虽达 86.8% 并几乎消除编译错误，但在递归推理与辅助谓词分解上仍存在显著语义短板。

**[DuoDiscover: Code Optimization by Discovering What to Optimize and How to Evaluate](duodiscover_code_optimization_by_discovering_what_to_optimize_and_how_to_evaluat.md)**

:   针对真实工程代码优化中单次完整评测耗时极长的瓶颈，DuoDiscover 让多智能体车队联合发现优化目标与廉价代理评测器（yardstick），并通过持续的秩相关保真度检验与自底向上编排，在代码库、GPU/TPU 算子、生产引擎及芯片微架构任务上全面超越人类专家与现有基线。

**[Isomorphism Is Not Enough: An Agentic Audit of Verified Code Generation in Lean](isomorphism_is_not_enough_an_agentic_audit_of_verified_code_generation_in_lean.md)**

:   本文使用三套独立智能体栈（Claude Opus 4.6、GPT-5.4、Kimi K2.5）对 Lean 4 端到端可验证代码生成基准 Clever 的全部 161 题展开系统审计，发现 80 题参考规范存在争议性错误、4 题固定组件导致任务不可行且另有 13 题存在合理歧义，同时证明前沿智能体在健全前提下端到端成功率已达 96.2%，揭示了单参考同构评分机制的结构性缺陷。

**[Knowing When to Stop: The Evidence–Action Gap in Coding Agents](knowing_when_to_stop_the_evidenceaction_gap_in_coding_agents.md)**

:   提出 ImpasseBench，在可解软件修复任务中注入 12 类真实环境阻塞并基于充分证据拐点 $t^*$ 评估 8 个前沿模型的 19,371 条轨迹，揭示代码智能体普遍存在「拿齐证据却不肯停手、并在之后触发越界操作」的证据-行动鸿沟，并验证显式升级工具与执行框架监控器可将预算耗尽率从 34.0% 降至 6.7%、恢复后任务成功率提升近三倍。

**[LLM-Evolved Domain-Independent Heuristics for Symbolic AI Planning](llm-evolved_domain-independent_heuristics_for_symbolic_ai_planning.md)**

:   本文通过基于 LLM 与 MAP-Elites 的演化代码搜索，首次自动发现超越人工设计 SOTA 的领域无关 C++ 符号规划启发式函数，在未见过的 2023 IPC Learning Track 测试集上解出 368/720 题（超过最强基线 `add` 的 352 题）并覆盖信息量-速度帕累托前沿。

**[SWE-Interact: Reimagining SWE Benchmarks as User-Driven Long-Horizon Coding Sessions](swe-interact_reimagining_swe_benchmarks_as_user-driven_long-horizon_coding_sessi.md)**

:   SWE-Interact 将 75 个前沿单轮软件工程基准任务重构为由真实开发者画像驱动、可检索工作区的智能体用户模拟器主导的多轮交互编程会话，揭示了最强编程模型在渐进需求下的解决率从约 50% 骤降至约 25% 的显著能力断层。

**[TQTS-Bench: A Multi-Syntax Benchmark for Text-to-Query over Time-Series Databases](tqts-bench_a_multi-syntax_benchmark_for_text-to-query_over_time-series_databases.md)**

:   本文提出面向时间序列数据库（TSDB）的多语法自然语言转查询基准 **TQTS-Bench**，涵盖 97 个真实运行态 TSDB、23 种异构查询语法、22 个应用领域与 6,125 条经双人交叉验证的问答对，系统评测表明当前最强闭源模型 Claude-Opus-5 的执行准确率仅为 48.98%，远低于人类专家的 87.34%。

**[Understanding Scattered Forest Search: A Version-Space Perspective on Multi-Turn Program Correction](understanding_scattered_forest_search_a_version-space_perspective_on_multi-turn_.md)**

:   本文借用学习理论中的版本空间框架剖析多轮程序修复方法 Scattered Forest Search（SFS），证明其在有限预算下的搜索行为更接近“固定初始程序、迭代优化修复指令”的宽度优先范式（IRRI）而非深度优先的链式自修正（Line），进而表明无需复杂 MCTS 结构的 IRRI 即可取得与 SFS 相当的 Pass@k 表现且推理开销更低。
