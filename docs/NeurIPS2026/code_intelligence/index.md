---
title: >-
  NeurIPS2026 代码智能论文汇总 · 20篇论文解读
description: >-
  20篇NeurIPS2026的代码智能方向论文解读，涵盖代码智能、LLM、Agent等方向。覆盖该方向前沿研究进展与技术创新，每篇含一句话总结、核心思想、方法详解、实验结果与局限性分析，5分钟读懂一篇论文核心思想，助你快速跟进AI领域最新研究动态、学术前沿趋势与核心技术突破。
tags:
  - "NeurIPS2026"
  - "代码智能"
  - "论文解读"
  - "论文笔记"
  - "LLM"
  - "Agent"
item_list:
  - u: "frontiersmith_synthesizing_open_ended_coding_problems_at_scale/"
    t: "FrontierSmith: Synthesizing Open-Ended Coding Problems at Scale"
  - u: "slopcodebench_benchmarking_how_coding_agents_degrade_over_long-horizon_iterative/"
    t: "SlopCodeBench: Benchmarking How Coding Agents Degrade Over Long-Horizon Iterative Tasks"
  - u: "sol-execbench_speed-of-light_benchmarking_for_real-world_gpu_kernels_against_har/"
    t: "SOL-ExecBench: Speed-of-Light Benchmarking for Real-World GPU Kernels Against Hardware Limits"
  - u: "code2world_a_gui_world_model_via_renderable_code_generation/"
    t: "Code2World: A GUI World Model via Renderable Code Generation"
  - u: "free_draft-and-verification_toward_lossless_parallel_decoding_for_diffusion_larg/"
    t: "Free Draft-and-Verification: Toward Lossless Parallel Decoding for Diffusion Large Language Models"
  - u: "worldcoder-bench_benchmarking_physically_grounded_3d_world_synthesis/"
    t: "WorldCoder-Bench: Benchmarking Physically Grounded 3D World Synthesis"
  - u: "swe-chain_benchmarking_coding_agents_on_chained_release-level_package_upgrades/"
    t: "SWE-Chain: Benchmarking Coding Agents on Chained Release-Level Package Upgrades"
  - u: "swe_atlas_benchmarking_coding_agents_beyond_issue_resolution/"
    t: "SWE Atlas: Benchmarking Coding Agents Beyond Issue Resolution"
  - u: "cudabench_benchmarking_llms_for_text-to-cuda_generation/"
    t: "CUDABench: Benchmarking LLMs for Text-to-CUDA Generation"
  - u: "cudabench_benchmarking_llms_for_text_to_cuda_generation/"
    t: "CUDABench: Benchmarking LLMs for Text-to-CUDA Generation"
  - u: "execution_guided_line-by-line_code_generation/"
    t: "Execution Guided Line-by-Line Code Generation"
  - u: "murphy_feedback-aware_grpo_with_retrospective_credit_assignment_for_multi-turn_c/"
    t: "Murphy: Feedback-Aware GRPO with Retrospective Credit Assignment for Multi-Turn Code Generation"
  - u: "from_patches_to_trajectories_privileged_process_supervision_for_software_enginee/"
    t: "From Patches to Trajectories: Privileged Process Supervision for Software-Engineering Agents"
  - u: "tact_mitigating_overthinking_and_overacting_in_coding_agents_via_activation_stee/"
    t: "TACT: Mitigating Overthinking and Overacting in Coding Agents via Activation Steering"
  - u: "veri-sure_multi-agent_rtl_code_generation_with_temporal_tracing_slicing_and_form/"
    t: "Veri-Sure: Multi-Agent RTL Code Generation with Temporal Tracing, Slicing and Formal Verification"
  - u: "codescaler_scaling_code_llm_training_and_test-time_inference_via_reward_models/"
    t: "CodeScaler: Scaling Code LLM Training and Test-Time Inference via Reward Models"
  - u: "mosaic-bench_measuring_compositional_vulnerability_induction_in_coding_agents/"
    t: "MOSAIC-Bench: Measuring Compositional Vulnerability Induction in Coding Agents"
  - u: "p3_joint_program-and-proof_planning_for_verified_code_generation/"
    t: "P$^{3}$: Joint Program-and-Proof Planning for Verified Code Generation"
  - u: "saasbench_exploring_the_boundaries_of_coding_agents_in_long-horizon_enterprise_s/"
    t: "SaaSBench: Exploring the Boundaries of Coding Agents in Long-Horizon Enterprise SaaS Engineering"
  - u: "theory-scale_auto-formalization_of_logics_for_computer_science/"
    t: "Theory-Scale Auto-Formalization of Logics for Computer Science"
item_total: 20
---

<!-- 由 src/gen_blog_index.py 自动生成 -->
# 💻 代码智能

**🧠 NeurIPS2026** · **20** 篇论文解读

📌 **同领域跨会议浏览：** [🔬 ICLR2027 (10)](../../ICLR2027/code_intelligence/index.md) · [🤖 AAAI2027 (4)](../../AAAI2027/code_intelligence/index.md) · [💬 EMNLP2026 (5)](../../EMNLP2026/code_intelligence/index.md) · [🔬 ICLR2026 (59)](../../ICLR2026/code_intelligence/index.md) · [💬 ACL2026 (49)](../../ACL2026/code_intelligence/index.md) · [🧪 ICML2026 (22)](../../ICML2026/code_intelligence/index.md)

🔥 **高频主题：** 代码智能 ×5 · LLM ×2 · Agent ×2

**[FrontierSmith: Synthesizing Open-Ended Coding Problems at Scale](frontiersmith_synthesizing_open_ended_coding_problems_at_scale.md)**

:   FrontierSmith 将闭式竞赛题改写成可按解的质量评分的优化任务，用想法发散度与测试环境互验筛题；以 200 道合成题训练的 Qwen3.5-9B 和 27B 在 FrontierCS 与 ALE-bench 上均优于各自的基础模型。

**[SlopCodeBench: Benchmarking How Coding Agents Degrade Over Long-Horizon Iterative Tasks](slopcodebench_benchmarking_how_coding_agents_degrade_over_long-horizon_iterative.md)**

:   提出了包含 36 个长程演化任务与 196 个检查点的基准测试 SlopCodeBench，揭示了代码智能体在多轮自主迭代扩展自身代码时架构持续侵蚀且冗余膨胀的核心退化规律。

**[SOL-ExecBench: Speed-of-Light Benchmarking for Real-World GPU Kernels Against Hardware Limits](sol-execbench_speed-of-light_benchmarking_for_real-world_gpu_kernels_against_har.md)**

:   针对智能体生成与优化 GPU 算子缺乏绝对硬件物理性能参考及评测沙箱漏洞的问题，NVIDIA 提出了基于硬件物理光速性能极限（Speed-of-Light, SOL）的真实算子基准 SOL-ExecBench，覆盖 124 个模型提取的 235 个核心算子问题与抗作弊评测沙箱。

**[Code2World: A GUI World Model via Renderable Code Generation](code2world_a_gui_world_model_via_renderable_code_generation.md)**

:   本文提出面向图形用户界面（GUI）的世界模型 Code2World，摒弃传统抽象文本与连续像素扩散合成路线，将下一状态预测显式建模为可渲染的结构化 HTML 代码生成，并通过视觉反馈数据集构建与渲染感知强化学习（RARL）对齐视觉保真度与交互因果，显著提升下游 GUI 智能体的离线与在线长程导航规划能力。

**[Free Draft-and-Verification: Toward Lossless Parallel Decoding for Diffusion Large Language Models](free_draft-and-verification_toward_lossless_parallel_decoding_for_diffusion_larg.md)**

:   针对扩散大语言模型（DLLM）单步单 token 解码速度慢且传统并行解码导致质量严重下降的矛盾，FreeDave 提出一种免训练、免额外模型的自验证并行解码机制，理论证明能以最少前向步数严格还原标准解码轨迹，在数学推理与代码生成上实现最高 2.83 倍无损推理加速。

**[WorldCoder-Bench: Benchmarking Physically Grounded 3D World Synthesis](worldcoder-bench_benchmarking_physically_grounded_3d_world_synthesis.md)**

:   提出了首个面向可执行且遵循物理规律的浏览器原生 3D 世界合成基准 WorldCoder-Bench，包含 2,026 个专家构建的 Three.js 任务，并通过基于运行时状态断言与变异强化的 StateProbe 协议揭示现有顶尖大模型在物理交互与状态同步上的严峻短板。

**[SWE-Chain: Benchmarking Coding Agents on Chained Release-Level Package Upgrades](swe-chain_benchmarking_coding_agents_on_chained_release-level_package_upgrades.md)**

:   提出了首个针对真实 Python 软件包连续跨版本升级的基准评测 SWE-Chain，通过分而治之的 DecompSynth 流程对齐发布说明与代码补丁合成可靠规范，揭示前沿模型在跨版本功能继承与防退化上面临的严峻瓶颈。

**[SWE Atlas: Benchmarking Coding Agents Beyond Issue Resolution](swe_atlas_benchmarking_coding_agents_beyond_issue_resolution.md)**

:   SWE Atlas 构建了涵盖代码库问答、测试编写和代码重构三大真实软件工程工作流的 284 项专家任务基准，引入结合程序化运行检查与原子细粒度评分准则的混合评测体系，全面评估编码智能体在功能正确性之外的软件工程质量与架构可维护性。

**[CUDABench: Benchmarking LLMs for Text-to-CUDA Generation](cudabench_benchmarking_llms_for_text-to-cuda_generation.md)**

:   论文提出了面向自然语言到CUDA核函数生成（Text-to-CUDA）的基准评测体系CUDABench，包含跨6大领域、5级规模、3级难度的CUDABench-Set，并结合自动化生成式验证管线与基于Roofline模型的无视硬件差异综合指标CUDABench-Score，全面评估当前顶尖LLM在GPU并行计算代码生成与性能优化上的能力边界。

**[CUDABench: Benchmarking LLMs for Text-to-CUDA Generation](cudabench_benchmarking_llms_for_text_to_cuda_generation.md)**

:   提出了首个涵盖六大计算领域、多尺度输入与分级提示的三维评测基准 CUDABench，并构建了基于 Roofline 模型的硬件无关性能指标 CUDABench-Score 与生成式验证流水线，全面揭示了现代大语言模型在直接文本生成 CUDA 核函数时编译成功率虚高、功能语义错误频发以及硬件利用率严重受限的核心瓶颈。

**[Execution Guided Line-by-Line Code Generation](execution_guided_line-by-line_code_generation.md)**

:   EG-CFG 在推理时预览并执行代码前缀的多种短续写，把运行轨迹注入提示，再通过双分布无分类器引导逐 token 生成、逐行刷新反馈；使用 DeepSeek-V3-0324 时，论文报告 MBPP / HumanEval / DS-1000 准确率分别为 96.6% / 99.4% / 69.9%，但依赖可执行的已提供测试与额外搜索计算。

**[Murphy: Feedback-Aware GRPO with Retrospective Credit Assignment for Multi-Turn Code Generation](murphy_feedback-aware_grpo_with_retrospective_credit_assignment_for_multi-turn_c.md)**

:   针对传统 GRPO 局限于单轮孤立采样的缺陷，提出构建环境反馈条件展开树并通过回顾性信用分配回传奖励的 Murphy 框架，在多轮代码自校正任务中取得显著提升。

**[From Patches to Trajectories: Privileged Process Supervision for Software-Engineering Agents](from_patches_to_trajectories_privileged_process_supervision_for_software_enginee.md)**

:   P2T (Patches-to-Trajectories) 将真实仓库修复补丁作为特权信息提炼为无泄漏前置过程图，并结合后退地平线双目标选择机制，构建兼顾有效性与极简长度的高质量过程监督轨迹，显著提升代码智能体表现并降低推理成本。

**[TACT: Mitigating Overthinking and Overacting in Coding Agents via Activation Steering](tact_mitigating_overthinking_and_overacting_in_coding_agents_via_activation_stee.md)**

:   针对长轨迹代码智能体易陷入“重复推导已知信息（过度思考）”与“盲目调用工具检索多余信息（过度行动）”的漂移失效，TACT在测试期将推理-动作边界处的隐层激活投影至正交化的漂移表征轴，无需重训练或提示词修改即可自适应拉回校准区域，在SWE-bench Verified上取得最高+5.8个百分点的修复率提升并减少最多26%的执行步数。

**[Veri-Sure: Multi-Agent RTL Code Generation with Temporal Tracing, Slicing and Formal Verification](veri-sure_multi-agent_rtl_code_generation_with_temporal_tracing_slicing_and_form.md)**

:   针对大模型在硬件RTL生成中仿真反馈稀疏、全文件重写易引入回归以及跨轮次语义漂移等痛点，Veri-Sure提出了包含设计契约、基于波形的时序追踪、静态依赖切片局部补丁与形式化验证的多智能体闭环框架，并在工业级基准VerilogEval-v2-EXT上取得了93.30%的最高功能正确率。

**[CodeScaler: Scaling Code LLM Training and Test-Time Inference via Reward Models](codescaler_scaling_code_llm_training_and_test-time_inference_via_reward_models.md)**

:   CodeScaler 把高质量执行反馈蒸馏为代码奖励模型，用严格代码提取和奖励塑形支撑无需在线执行的强化学习与候选重排序，在 DeepCoder 上让 8B/14B 策略的四项基准平均 Avg@8 分别超过 RLVR 1.55/4.23 个百分点。

**[MOSAIC-Bench: Measuring Compositional Vulnerability Induction in Coding Agents](mosaic-bench_measuring_compositional_vulnerability_induction_in_coding_agents.md)**

:   提出了包含199条三阶段工程工单攻击链的MOSAIC-Bench评测基准，揭示了生产级编程智能体在无害工单时序组合下被诱导生成可利用漏洞且绕过安全防御的结构性缺陷。

**[P$^{3}$: Joint Program-and-Proof Planning for Verified Code Generation](p3_joint_program-and-proof_planning_for_verified_code_generation.md)**

:   针对传统“先写程序后补证明”导致代码与归纳结构脱节的瓶颈，提出程序与证明联合规划框架 $P^3$，先共谋计算分解与桥接谓词再执行精化，并在新提出的真实软件库级基准 Lean4Commit0 上取得显著超越 baseline 的求解率与效率。

**[SaaSBench: Exploring the Boundaries of Coding Agents in Long-Horizon Enterprise SaaS Engineering](saasbench_exploring_the_boundaries_of_coding_agents_in_long-horizon_enterprise_s.md)**

:   针对现有代码智能体评测局限于单体小项目且缺乏真实企业级系统约束的痛点，本文提出了首个覆盖30个真实市场级SaaS系统、支持从零构建与全栈部署的基准平台SaaSBench，并基于DAG依赖感知混合评测揭示出代码智能体在端到端工程集成阶段的关键失效瓶颈。

**[Theory-Scale Auto-Formalization of Logics for Computer Science](theory-scale_auto-formalization_of_logics_for_computer_science.md)**

:   针对现有自动形式化局限于孤立命题翻译且高度依赖成熟数学库的缺陷，本文基于经典教材《Logics for Computer Science》构建了首个从零起步、覆盖85K行Lean 4代码的理论级基准LCS-Bench，并提出基于DefEq的声明等价性判定协议，揭示了前沿大模型在理论级形式化中最高仅达20.1%通过率的严峻瓶颈。
