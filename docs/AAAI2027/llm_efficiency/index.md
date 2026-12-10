---
title: >-
  AAAI2027 LLM效率论文汇总 · 7篇论文解读
description: >-
  7篇AAAI2027的 LLM 效率方向论文解读，涵盖 LLM、Agent等方向。覆盖该方向前沿研究进展与技术创新，每篇含一句话总结、核心思想、方法详解、实验结果与局限性分析，5分钟读懂一篇论文核心思想，助你快速跟进AI领域最新研究动态、学术前沿趋势与核心技术突破。
tags:
  - "AAAI2027"
  - "LLM 效率"
  - "论文解读"
  - "论文笔记"
  - "LLM"
  - "Agent"
item_list:
  - u: "approximate_speculative_decoding/"
    t: "Approximate Speculative Decoding"
  - u: "jouleshare_request-level_energy_attribution_for_batched_llm_serving/"
    t: "JouleShare: Request-Level Energy Attribution for Batched LLM Serving"
  - u: "quill_query-induced_readout_leverage_for_long-context_cache_eviction/"
    t: "QUILL: Query-Induced Readout Leverage for Long-Context Cache Eviction"
  - u: "rivet_router-informed_verifier-guided_expert_tailoring_for_moe_self-speculative_/"
    t: "RIVET: Router-Informed, Verifier-Guided Expert Tailoring for MoE Self-Speculative Decoding"
  - u: "tail_efficient_task-specific_fine-tuning_data_selection_via_token-level_attentio/"
    t: "TAIL: Efficient Task-Specific Fine-Tuning Data Selection via Token-Level Attention-Guided In-Context Learning"
  - u: "topas_workflow-aware_prefix-state_scheduling_for_multi-agent_llm_serving/"
    t: "TOPAS: Workflow-Aware Prefix-State Scheduling for Multi-Agent LLM Serving"
  - u: "trajectory-cost_optimization_for_multi-stage_llm_routing_with_finite-sample_depl/"
    t: "Trajectory-Cost Optimization for Multi-Stage LLM Routing with Finite-Sample Deployment Guarantees"
item_total: 7
---

<!-- 由 src/gen_blog_index.py 自动生成 -->
# ⚡ LLM 效率

**🤖 AAAI2027** · **7** 篇论文解读

📌 **同领域跨会议浏览：** [📷 CVPR2026 (8)](../../CVPR2026/llm_efficiency/index.md) · [🔬 ICLR2026 (169)](../../ICLR2026/llm_efficiency/index.md) · [💬 ACL2026 (23)](../../ACL2026/llm_efficiency/index.md) · [🧪 ICML2026 (48)](../../ICML2026/llm_efficiency/index.md) · [🤖 AAAI2026 (9)](../../AAAI2026/llm_efficiency/index.md) · [🧠 NeurIPS2025 (34)](../../NeurIPS2025/llm_efficiency/index.md)

🔥 **高频主题：** LLM ×3

**[Approximate Speculative Decoding](approximate_speculative_decoding.md)**

:   近似投机解码（ASD）在贪心验证中放行少量低代价的草稿偏离，用同一次目标模型前向计算复用匹配后缀，在 Qwen3-14B 的七项固定工作量测试中平均提升吞吐 7.78%。

**[JouleShare: Request-Level Energy Attribution for Batched LLM Serving](jouleshare_request-level_energy_attribution_for_batched_llm_serving.md)**

:   JouleShare 离线重放请求子集以实测 Shapley 能耗分摊，再用 JCalib 在线估计各请求份额；相较按 token 比例分摊，静态和连续批处理的平均归一化 L1 误差分别从 0.440、0.458 降至 0.116、0.177。

**[QUILL: Query-Induced Readout Leverage for Long-Context Cache Eviction](quill_query-induced_readout_leverage_for_long-context_cache_eviction.md)**

:   QUILL 用查询诱导的读出衡量 KV 对的不可替代性，以随机特征近似岭杠杆分数，在统一 25% 头预算下将 LongBench 跨模型均分从最佳淘汰基线的 38.74 提高到 41.18。

**[RIVET: Router-Informed, Verifier-Guided Expert Tailoring for MoE Self-Speculative Decoding](rivet_router-informed_verifier-guided_expert_tailoring_for_moe_self-speculative_.md)**

:   RIVET 用同一个混合专家模型做稀疏起草和完整验证，在线调整跳过的前馈层、保留的专家和候选长度，在单卡、批大小为 1 的测试中相较同模型自回归解码最高加速 1.55 倍。

**[TAIL: Efficient Task-Specific Fine-Tuning Data Selection via Token-Level Attention-Guided In-Context Learning](tail_efficient_task-specific_fine-tuning_data_selection_via_token-level_attentio.md)**

:   TAIL 用目标模型对参考回答做带示范和不带示范的两次前向评分，再用注意力加权筛选微调数据，在所测设置中减少了选择开销，并在多项任务上保持了有竞争力的表现。

**[TOPAS: Workflow-Aware Prefix-State Scheduling for Multi-Agent LLM Serving](topas_workflow-aware_prefix-state_scheduling_for_multi-agent_llm_serving.md)**

:   TOPAS 在同一 GPU KV 缓存预算下联合选择驻留前缀和准入请求，按预期工作流进展、后续复用和切换代价评分，在合成 DAG 上相对各指标的最强基线最多降低 39.8% 的平均任务完成时间和 49.4% 的 p99 任务完成时间。

**[Trajectory-Cost Optimization for Multi-Stage LLM Routing with Finite-Sample Deployment Guarantees](trajectory-cost_optimization_for_multi-stage_llm_routing_with_finite-sample_depl.md)**

:   边界自适应贝尔曼路由（Boundary-Adaptive Bellman Routing，BABR）按整条调用轨迹而非当前答案的置信度决定是否升级，在独立样本上联合认证选择性风险和最低自动化覆盖率，并在两个问答基准上所有可做的网格汇总配对比较中降低了 7.7%–78.6% 的轨迹成本。
