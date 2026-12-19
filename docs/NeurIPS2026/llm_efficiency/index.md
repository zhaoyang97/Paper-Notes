---
title: >-
  NeurIPS2026 LLM效率论文汇总 · 21篇论文解读
description: >-
  21篇NeurIPS2026的 LLM 效率方向论文解读，涵盖 LLM、扩散模型、Agent等方向。覆盖该方向前沿研究进展与技术创新，每篇含一句话总结、核心思想、方法详解、实验结果与局限性分析，5分钟读懂一篇论文核心思想，助你快速跟进AI领域最新研究动态、学术前沿趋势与核心技术突破。
tags:
  - "NeurIPS2026"
  - "LLM 效率"
  - "论文解读"
  - "论文笔记"
  - "LLM"
  - "扩散模型"
  - "Agent"
item_list:
  - u: "d_pace_dynamic_position_aware_cross_entropy_for_parallel_speculative_drafting/"
    t: "D-PACE: Dynamic Position-Aware Cross-Entropy for Parallel Speculative Drafting"
  - u: "from_next-token_to_next-block_a_principled_adaptation_path_for_diffusion_llms/"
    t: "From Next-Token to Next-Block: A Principled Adaptation Path for Diffusion LLMs"
  - u: "gated_deltanet_2_decoupling_erase_and_write_in_linear_attention/"
    t: "Gated DeltaNet-2: Decoupling Erase and Write in Linear Attention"
  - u: "load_balancing_mixture_of_experts_with_similarity_preserving_routers/"
    t: "Load Balancing Mixture of Experts with Similarity Preserving Routers"
  - u: "cross-model_kv_cache_transfer_in_llm_families_a_closed-form_linear_mapping_for_p/"
    t: "Cross-Model KV Cache Transfer in LLM Families: A Closed-Form Linear Mapping for Prefill Reuse"
  - u: "cross_model_kv_cache_transfer_in_llm_families_a_closed_form_linear_mapping_for_p/"
    t: "Cross-Model KV Cache Transfer in LLM Families: A Closed-Form Linear Mapping for Prefill Reuse"
  - u: "fast_kvzip_efficient_and_accurate_llm_inference_with_gated_kv_eviction/"
    t: "Fast KVzip: Efficient and Accurate LLM Inference with Gated KV Eviction"
  - u: "talon_confidence-aware_speculative_decoding_with_adaptive_token_trees/"
    t: "TALON: Confidence-Aware Speculative Decoding with Adaptive Token Trees"
  - u: "efficient_serving_for_dynamic_agent_workflows_with_prediction-based_kv-cache_man/"
    t: "Efficient Serving for Dynamic Agent Workflows with Prediction-based KV-Cache Management"
  - u: "efficient_serving_for_dynamic_agent_workflows_with_prediction_based_kv_cache_man/"
    t: "Efficient Serving for Dynamic Agent Workflows with Prediction-based KV-Cache Management"
  - u: "sparse_delta_memory_scaling_the_state_of_linear_rnns_through_sparsity/"
    t: "Sparse Delta Memory: Scaling the State of Linear RNNs through Sparsity"
  - u: "flare_diffusion_for_hybrid_language_model/"
    t: "FLARE: Diffusion for Hybrid Language Model"
  - u: "routers_learn_the_geometry_of_their_experts_geometric_coupling_in_sparse_mixture/"
    t: "Routers Learn the Geometry of Their Experts: Geometric Coupling in Sparse Mixture-of-Experts"
  - u: "verification-aware_training_for_speculative_decoding/"
    t: "Verification-Aware Training for Speculative Decoding"
  - u: "block_sparse_flash_attention/"
    t: "Block Sparse Flash Attention"
  - u: "elastic_spectral_state_space_models_for_train_once_budgeted_inference/"
    t: "Elastic Spectral State Space Models for Train-Once Budgeted Inference"
  - u: "emo_pretraining_mixture_of_experts_for_emergent_modularity/"
    t: "Emo: Pretraining Mixture of Experts for Emergent Modularity"
  - u: "mobilemoe_scaling_on-device_mixture_of_experts/"
    t: "MobileMoE: Scaling On-Device Mixture of Experts"
  - u: "mobilemoe_scaling_on_device_mixture_of_experts/"
    t: "MobileMoE: Scaling On-Device Mixture of Experts"
  - u: "neural_garbage_collection_learning_to_forget_while_learning_to_reason/"
    t: "Neural Garbage Collection: Learning to Forget while Learning to Reason"
  - u: "sas_simple_attention_sparsification_via_end-to-end_optimization_of_context_ranki/"
    t: "SAS: Simple Attention Sparsification via End-to-End Optimization of Context Ranking"
item_total: 21
---

<!-- 由 src/gen_blog_index.py 自动生成 -->
# ⚡ LLM 效率

**🧠 NeurIPS2026** · **21** 篇论文解读

📌 **同领域跨会议浏览：** [🔬 ICLR2027 (28)](../../ICLR2027/llm_efficiency/index.md) · [🤖 AAAI2027 (7)](../../AAAI2027/llm_efficiency/index.md) · [💬 EMNLP2026 (1)](../../EMNLP2026/llm_efficiency/index.md) · [📷 CVPR2026 (8)](../../CVPR2026/llm_efficiency/index.md) · [🔬 ICLR2026 (169)](../../ICLR2026/llm_efficiency/index.md) · [💬 ACL2026 (23)](../../ACL2026/llm_efficiency/index.md)

🔥 **高频主题：** LLM ×3 · 扩散模型 ×2 · Agent ×2

**[D-PACE: Dynamic Position-Aware Cross-Entropy for Parallel Speculative Drafting](d_pace_dynamic_position_aware_cross_entropy_for_parallel_speculative_drafting.md)**

:   针对基于块扩散的单前向并行投机起草模型在训练时采用固定位置衰减权重无法反映真实接受瓶颈的问题，本文通过对期望接受长度的可微代理求导推导出动态位置感知交叉熵损失 D-PACE，在仅引入 2.3% 训练开销且不改变推理架构的前提下显著提升发射长度与端到端解码加速比。

**[From Next-Token to Next-Block: A Principled Adaptation Path for Diffusion LLMs](from_next-token_to_next-block_a_principled_adaptation_path_for_diffusion_llms.md)**

:   本文提出将自回归到扩散模型的迁移过程形式化为块级扩散（Block-Diffusion）框架下的平滑演进，通过上下文因果注意力、单次前向并行训练矩阵、辅助 AR 引导损失与渐进式块扩展策略，成功以极低成本将开源自回归大模型改造为支持 32K 长程推理的高效扩散模型 NBDiff-7B。

**[Gated DeltaNet-2: Decoupling Erase and Write in Linear Attention](gated_deltanet_2_decoupling_erase_and_write_in_linear_attention.md)**

:   针对 Delta-rule 循环线性注意力中 Key 侧擦除与 Value 侧写入共用单一标量门控的结构约束，Gated DeltaNet-2 引入通道级擦除门 $\bm{b}_t$ 与写入门 $\mathbf{w}_t$ 彻底解耦二者，并推导了吸收通道衰减的非对称 WY 分块并行训练算法与门控感知反向传播，在多键值长文本检索和语言建模上全面超越 Mamba-2、KDA 与 Mamba-3。

**[Load Balancing Mixture of Experts with Similarity Preserving Routers](load_balancing_mixture_of_experts_with_similarity_preserving_routers.md)**

:   针对传统 MoE 负载均衡损失强制专家均匀分布导致专家知识冗余的问题，本文提出相似度保持路由器（SimBal），通过对路由器权重施加软正交性正则化，在防止专家坍缩的同时保持输入语义几何结构，实现训练收敛加速 36% 并显著降低专家冗余。

**[Cross-Model KV Cache Transfer in LLM Families: A Closed-Form Linear Mapping for Prefill Reuse](cross-model_kv_cache_transfer_in_llm_families_a_closed-form_linear_mapping_for_p.md)**

:   针对同家族多尺度大模型在级联路由或会话切换时接收端重新计算 Prefill 的高昂延迟，本文提出一种基于逐头闭式岭回归的跨模型 KV 缓存传输方法，通过跨层贪心筛选与 RoPE 解耦，无需梯度训练即可复用源模型 KV 缓存，在保持 73%–98% 准确率的同时实现 2.7–25 倍 Prefill 加速。

**[Cross-Model KV Cache Transfer in LLM Families: A Closed-Form Linear Mapping for Prefill Reuse](cross_model_kv_cache_transfer_in_llm_families_a_closed_form_linear_mapping_for_p.md)**

:   针对同家族不同尺寸大语言模型级联推理时接收端需从头预填充的问题，本文提出基于逐头闭式岭回归的跨模型KV Cache迁移框架，通过剥离RoPE与跨层贪婪选择，在无需反向传播训练的情况下实现2.7–25倍的Prefill加速与73–98%的精度保留。

**[Fast KVzip: Efficient and Accurate LLM Inference with Gated KV Eviction](fast_kvzip_efficient_and_accurate_llm_inference_with_gated_kv_eviction.md)**

:   针对长上下文大模型推理中 KV cache 显存暴涨与现有逐出算法在压缩开销与性能保真度间的两难权衡，本文提出 Fast KVzip，通过冻结模型权重并训练轻量级 Sink-Attention 门控模块直接预测 KV 特征重要性，以极低计算与显存开销在 Prefill 与 Decoding 阶段实现驱逐高达 70% 的 KV cache 且保持近乎无损性能。

**[TALON: Confidence-Aware Speculative Decoding with Adaptive Token Trees](talon_confidence-aware_speculative_decoding_with_adaptive_token_trees.md)**

:   针对现有树状投机解码固定宽高结构难以适应上下文难度变化的缺陷，TALON 提出了一种免训练的全局预算驱动树扩展机制，通过根层 Top-K 鲁棒初始化与深层置信度门控，在低熵确定情境自适应生成“深且窄”分支、高熵不确定情境生成“浅且宽”分支，在多模型多任务上取得最高 5.16× 端到端加速。

**[Efficient Serving for Dynamic Agent Workflows with Prediction-based KV-Cache Management](efficient_serving_for_dynamic_agent_workflows_with_prediction-based_kv-cache_man.md)**

:   针对动态多智能体工作流调用顺序不确定导致的KV-Cache管理失效问题，本文提出基于多步预测的PBKV系统，通过融合图拓扑与Prefill语义实现调用概率预测，结合生命周期感知的分层淘汰与保守预取，在保证稳定性的同时显著提升命中率与服务吞吐。

**[Efficient Serving for Dynamic Agent Workflows with Prediction-based KV-Cache Management](efficient_serving_for_dynamic_agent_workflows_with_prediction_based_kv_cache_man.md)**

:   针对动态多智能体工作流中请求序列不确定导致传统 LRU 与静态图缓存策略失效的问题，本文提出了预测式 KV-Cache 管理系统 PBKV，通过融合全局调用拓扑、工作流执行历史与 Prefill 语义向量联合预测多步智能体调用概率，并配合分层驱逐与保守预取策略，在动态工作流上实现了最高 1.85× 的端到端加速与 2.55× 的缓存命中率提升。

**[Sparse Delta Memory: Scaling the State of Linear RNNs through Sparsity](sparse_delta_memory_scaling_the_state_of_linear_rnns_through_sparsity.md)**

:   提出稀疏增量记忆（Sparse Delta Memory, SDM），利用乘积键稀疏寻址将门控线性 RNN 的隐状态容量扩展数千倍，在严格同 FLOPs 和同参数量下大幅超越 Gated DeltaNet 并媲美甚至超越全注意力模型。

**[FLARE: Diffusion for Hybrid Language Model](flare_diffusion_for_hybrid_language_model.md)**

:   FLARE 提出了首个面向混合注意力（Softmax 与 Gated DeltaNet 线性注意力）大模型的扩散转换框架，通过因果/双向 token 平衡双流目标、寄存器级硬件状态调度核函数以及统一推理架构，仅用 10B token 微调就在 2B/4B/9B 尺度上保留了 Qwen3.5 原生能力，单卡并发吞吐较开源 dLLM 基线最高提升 4.8 倍。

**[Routers Learn the Geometry of Their Experts: Geometric Coupling in Sparse Mixture-of-Experts](routers_learn_the_geometry_of_their_experts_geometric_coupling_in_sparse_mixture.md)**

:   论文揭示了稀疏混合专家（SMoE）中路由器与对应专家之间由反向传播链式法则内生诱导的「几何耦合」机制，指明传统辅助负载均衡损失会引入全局干扰梯度并导致路由器几何坍缩，并基于此设计了无需可学习参数的在线 K-Means 质心路由器。

**[Verification-Aware Training for Speculative Decoding](verification-aware_training_for_speculative_decoding.md)**

:   VAT 在训练时实时模拟目标模型的序列验证，用轻量验证头学习 token 是否在首个拒绝前存活，并将逐位置损失衰减动态重锚定在首个拒绝位置，即插即用提升 EAGLE-3 与 DFlash 的接受长度与端到端吞吐。

**[Block Sparse Flash Attention](block_sparse_flash_attention.md)**

:   BSFA 在 FlashAttention-2 内先精确计算所有因果可见的 QK 分数，再用离线校准的块最大值阈值跳过低分块的 V 读取、PV 和 softmax 状态更新，在 Llama-3.1-8B 的 LongBench 上以 39.78% 对比稠密基线 40.24% 的分数，获得最长 10 个样本上 1.13× 的端到端预填充加速。

**[Elastic Spectral State Space Models for Train-Once Budgeted Inference](elastic_spectral_state_space_models_for_train_once_budgeted_inference.md)**

:   针对传统序列模型无法低成本跨算力预算部署的难题，提出基于汉克尔谱滤波算子分解的 ES-SSM，结合自适应通道门控与对数预算丢弃（Budget Dropout）实现单次训练即可通过前缀截断直接导出任意紧凑模型。

**[Emo: Pretraining Mixture of Experts for Emergent Modularity](emo_pretraining_mixture_of_experts_for_emergent_modularity.md)**

:   Emo 提出一种无须预定义人工领域标签的自监督 MoE 预训练目标，利用文档边界约束各 token 共享专家池，使得模型在全量容量相当的同时自发涌现高阶语义模块化，仅激活 12.5%–25% 专家即可无损部署于特定领域。

**[MobileMoE: Scaling On-Device Mixture of Experts](mobilemoe_scaling_on-device_mixture_of_experts.md)**

:   针对端侧算力与 DRAM 内存严苛约束，Meta 提出首个面向次十亿级活跃参数的 MobileMoE 架构家族（0.3B–0.9B 活跃/1.3B–5.3B 总参数），通过端侧专用 MoE 缩放法则与四阶段全流程训练配方，配合定制融合算子在智能手机上实现高达 1.8–3.8 倍的预填充加速与 2.2–3.4 倍的解码加速。

**[MobileMoE: Scaling On-Device Mixture of Experts](mobilemoe_scaling_on_device_mixture_of_experts.md)**

:   针对端侧算力与 DRAM 严苛约束，提出首个亚十亿激活参数的端侧混合专家模型家族 MobileMoE，通过软硬件联合约束缩放定律确立“适度稀疏 + 细粒度专家 + 共享专家”最优架构，结合四阶段训练与 ExecuTorch 融合算子，在匹配 INT4 内存下实现比密集基线快 1.8-3.8 倍的端侧预填和 2.2-3.4 倍的解码加速。

**[Neural Garbage Collection: Learning to Forget while Learning to Reason](neural_garbage_collection_learning_to_forget_while_learning_to_reason.md)**

:   提出神经垃圾回收（NGC），将 KV 缓存驱逐建模为语言模型采样的离散动作，直接使用基于任务正确性的结果奖励通过策略梯度端到端联合优化推理生成与记忆遗忘，在 2-3 倍峰值缓存压缩下大幅超越启发式驱逐基线。

**[SAS: Simple Attention Sparsification via End-to-End Optimization of Context Ranking](sas_simple_attention_sparsification_via_end-to-end_optimization_of_context_ranki.md)**

:   针对后训练注意力稀疏化中离散 Top-K 截断阻断梯度并导致蒸馏排序失准的问题，本文提出 SAS，将轻量选择器的连续分数以归一化对数门控形式注入注意力 Softmax 中，直接由语言建模损失端到端优化上下文排序，在极低注意力预算下显著提升推理与长程任务表现。
