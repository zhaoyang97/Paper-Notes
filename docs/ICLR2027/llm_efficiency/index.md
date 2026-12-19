---
title: >-
  ICLR2027 LLM效率论文汇总 · 28篇论文解读
description: >-
  28篇ICLR2027的 LLM 效率方向论文解读，涵盖模型压缩、扩散模型、LLM、压缩/编码等方向。覆盖该方向前沿研究进展与技术创新，每篇含一句话总结、核心思想、方法详解、实验结果与局限性分析，5分钟读懂一篇论文核心思想，助你快速跟进AI领域最新研究动态、学术前沿趋势与核心技术突破。
tags:
  - "ICLR2027"
  - "LLM 效率"
  - "论文解读"
  - "论文笔记"
  - "模型压缩"
  - "扩散模型"
  - "LLM"
  - "压缩/编码"
item_list:
  - u: "basiskv_value_latents_for_communication_and_key_routing/"
    t: "BasisKV: Value Latents for Communication and Key Routing"
  - u: "canzona_a_unified_asynchronous_and_load-balanced_framework_for_distributed_matri/"
    t: "Canzona: A Unified, Asynchronous, and Load-Balanced Framework for Distributed Matrix-based Optimizers"
  - u: "cisa_retrofitting_dense_attention_models_with_chunk-indexed_sparse_attention/"
    t: "CISA: Retrofitting Dense Attention Models with Chunk-Indexed Sparse Attention"
  - u: "d-cut_adaptive_verification_depth_pruning_for_batched_speculative_decoding/"
    t: "D-cut: Adaptive Verification Depth Pruning for Batched Speculative Decoding"
  - u: "dedit_iterative_draft_editing_for_speculative_decoding/"
    t: "DEdit: Iterative Draft Editing for Speculative Decoding"
  - u: "draft_in_parallel_condition_through_depth_adjacent_causal_injection_for_speculat/"
    t: "Draft in Parallel, Condition Through Depth: Adjacent Causal Injection for Speculative Decoding"
  - u: "early-bird_decoding_accelerating_diffusion_llms_with_learnable_block_sizes_and_p/"
    t: "Early-Bird Decoding: Accelerating Diffusion LLMs with Learnable Block Sizes and Parallel Sampling"
  - u: "echopress_query-agnostic_kv_cache_pruning_via_virtual_context_reconstruction/"
    t: "EchoPress: Query-Agnostic KV Cache Pruning via Virtual Context Reconstruction"
  - u: "harp_efficient_data_selection_for_finetuning_large_language_models/"
    t: "HARP: Efficient Data Selection for Finetuning Large Language Models"
  - u: "history_replays_itself_unleashing_long-context_capability_in_linear_attention/"
    t: "History Replays Itself: Unleashing Long-Context Capability in Linear Attention"
  - u: "integral_deltanet_improved_linear_attention_with_adaptive_memory_integration/"
    t: "Integral DeltaNet: Improved Linear Attention with Adaptive Memory Integration"
  - u: "kalman_delta_networks_uncertainty-aware_associative_memory/"
    t: "Kalman Delta Networks: Uncertainty-aware Associative Memory"
  - u: "kvpop_-_key-value_cache_compression_with_predictive_online_pruning/"
    t: "KVpop - Key-Value Cache Compression with Predictive Online Pruning"
  - u: "lazyflash_forward-dense_backward-sparse_attention_for_accelerated_long-context_f/"
    t: "LazyFlash: Forward-Dense, Backward-Sparse Attention for Accelerated Long-Context Fine-Tuning"
  - u: "learning_to_predict_distributions_over_weight_updates_for_test-time_adaptation/"
    t: "Learning to Predict Distributions over Weight Updates for Test-Time Adaptation"
  - u: "length-independent_state_tracking_under_a_parallel_scan/"
    t: "Length-Independent State Tracking Under a Parallel Scan"
  - u: "lilicorr_lightweight_likelihood_correlation_of_parallel_drafts_for_speculative_d/"
    t: "LiLiCorr: Lightweight Likelihood Correlation of Parallel Drafts for Speculative Decoding"
  - u: "litetopk_exploiting_the_curse_of_dimensionality_for_a_fused_indexer-topk_kernel_/"
    t: "LiteTopK: Exploiting the Curse of Dimensionality for a Fused Indexer-TopK Kernel in Long-Context Sparse Attention"
  - u: "llm-powertrace_a_dataset_of_time-resolved_gpu_power_traces_for_ai_compute/"
    t: "LLM-PowerTrace: A Dataset of Time-Resolved GPU Power Traces for AI Compute"
  - u: "loopspec_pipelined_self-speculative_decoding_for_looped_transformers/"
    t: "LoopSpec: Pipelined Self-Speculative Decoding for Looped Transformers"
  - u: "lt2_linear-time_looped_transformers/"
    t: "LT2: Linear-Time Looped Transformers"
  - u: "melinoe_fine-tuning_enables_memory-efficient_inference_for_mixture-of-experts_mo/"
    t: "MELINOE: Fine-Tuning Enables Memory-Efficient Inference for Mixture-of-Experts Models"
  - u: "msa_memory_sparse_attention_for_efficient_end-to-end_memory_model_scaling_to_100/"
    t: "MSA: Memory Sparse Attention for Efficient End-to-End Memory Model Scaling to 100M Tokens"
  - u: "on_the_spot_enhancing_speculative_decoding_for_diffusion_language_models_via_com/"
    t: "On the SPOT: Enhancing Speculative Decoding for Diffusion Language Models via Commit-Order Prediction"
  - u: "race_rope-aligned_attention_compression_based_on_query-key_activation_energies/"
    t: "RACE: RoPE-Aligned Attention Compression Based On Query-Key Activation Energies"
  - u: "sac_disaggregated_kv_cache_system_for_sparse_attention_llms_with_cxl/"
    t: "SAC: Disaggregated KV Cache System for Sparse Attention LLMs with CXL"
  - u: "scaling_parameter_and_context_in_attention_native_sparse_attention_from_mixture-/"
    t: "Scaling Parameter and Context in Attention: Native Sparse Attention from Mixture-of-Head"
  - u: "variable-width_transformers/"
    t: "Variable-Width Transformers"
item_total: 28
---

<!-- 由 src/gen_blog_index.py 自动生成 -->
# ⚡ LLM 效率

**🔬 ICLR2027** · **28** 篇论文解读

📌 **同领域跨会议浏览：** [🤖 AAAI2027 (7)](../../AAAI2027/llm_efficiency/index.md) · [🧠 NeurIPS2026 (106)](../../NeurIPS2026/llm_efficiency/index.md) · [💬 EMNLP2026 (12)](../../EMNLP2026/llm_efficiency/index.md) · [📷 CVPR2026 (8)](../../CVPR2026/llm_efficiency/index.md) · [🔬 ICLR2026 (169)](../../ICLR2026/llm_efficiency/index.md) · [💬 ACL2026 (23)](../../ACL2026/llm_efficiency/index.md)

🔥 **高频主题：** 模型压缩 ×3 · 扩散模型 ×2 · LLM ×2 · 压缩/编码 ×2

**[BasisKV: Value Latents for Communication and Key Routing](basiskv_value_latents_for_communication_and_key_routing.md)**

:   BasisKV 针对分布式长上下文 LLM 推理提出了一种通信感知的低秩 KV 缓存方法：通过面向完整注意力输出联合拟合低秩因子，使同一套压缩 Value 潜变量同时缩减 KV 缓存宽度与张量并行 AllGather 通信量，并进一步复用于稀疏 Key 页面路由，在 8 卡 L40S 张量并行推理上实现最高 $1.42\times$ 端到端加速，在 128K 上下文单卡稀疏解码上实现 $1.63\times$ 注意力块加速与 $1.25\times$ 全模型加速。

**[Canzona: A Unified, Asynchronous, and Load-Balanced Framework for Distributed Matrix-based Optimizers](canzona_a_unified_asynchronous_and_load-balanced_framework_for_distributed_matri.md)**

:   Canzona 提出了一种将优化器逻辑任务分配与物理参数分布解耦的统一异步分布式框架，通过 DP 侧的 $\alpha$-均衡静态划分与 TP 侧的微组融合调度，在不改变优化器数学定义的前提下解决矩阵优化器与 Megatron 并行架构的原子性冲突，在 256 GPU 上训练 Qwen3-32B 时实现 1.57× 端到端加速与 5.8× 优化器步延迟降低。

**[CISA: Retrofitting Dense Attention Models with Chunk-Indexed Sparse Attention](cisa_retrofitting_dense_attention_models_with_chunk-indexed_sparse_attention.md)**

:   CISA 无需任何梯度更新即可将已预训练的稠密注意力大模型改造为分块索引稀疏注意力模型，结合 KV 组局部代表向量、预填充跨位置查询共享 QShare 与 vLLM 分页原位执行，在百万 token 上下文下将 Nemotron 3 Ultra 的端到端服务吞吐量提升 2.29×–2.61×，同时把多项长上下文与推理基准的精度差距控制在 1.5 个百分点以内。

**[D-cut: Adaptive Verification Depth Pruning for Batched Speculative Decoding](d-cut_adaptive_verification_depth_pruning_for_batched_speculative_decoding.md)**

:   本文提出无需训练的批量推测解码验证剪枝方法 D-cut，通过跨请求草稿置信度排序与启动时硬件代价建模动态裁剪低效草稿后缀，在高并发下将 DFlash（块长 16）的平均加速比从 $1.26\times$ 提升至 $1.65\times$，并在 MoE 模型上达到最高 $3.04\times$ 加速。

**[DEdit: Iterative Draft Editing for Speculative Decoding](dedit_iterative_draft_editing_for_speculative_decoding.md)**

:   DEdit 将并行扩散草稿模型改造为可迭代执行的双向编辑器，并通过置信度混合训练策略 ProposalMix 教会模型利用后续正确草稿上下文修复早期错误，在 Qwen3-4B 和 Qwen3-8B 上分别达到 5.72× 和 5.97× 的贪心解码加速比。

**[Draft in Parallel, Condition Through Depth: Adjacent Causal Injection for Speculative Decoding](draft_in_parallel_condition_through_depth_adjacent_causal_injection_for_speculat.md)**

:   本文提出并行推测解码草稿器 DSpine，通过在主干网络每一层执行门控相邻因果注入，并利用目标模型输出嵌入构建统一传递空间与并行转移缓存，在不增加串行草稿步数的前提下沿网络深度建立词元因果依赖，在 Qwen3-8B 上将七基准平均接受长度从 DFlash 的 3.77 提升至 4.82（+27.8%），SGLang 服务吞吐平均提升 23.3%。

**[Early-Bird Decoding: Accelerating Diffusion LLMs with Learnable Block Sizes and Parallel Sampling](early-bird_decoding_accelerating_diffusion_llms_with_learnable_block_sizes_and_p.md)**

:   针对扩散大语言模型（dLLM）固定分块与静态置信度阈值导致的推理低效，本文提出即插即用的早鸟解码框架 EB-Decode，通过轻量级可学习块划分器 LBS 与位置感知并行采样器 LPS 动态聚类同难度 token 并提前提交已收敛预测，在冻结基座权重的前提下实现最高 $18.76\times$ 的吞吐加速（相对最强基线 Fast-dLLM 最高 $1.58\times$）且保持精度基本不变。

**[EchoPress: Query-Agnostic KV Cache Pruning via Virtual Context Reconstruction](echopress_query-agnostic_kv_cache_pruning_via_virtual_context_reconstruction.md)**

:   EchoPress 是一种免训练的查询无关 KV 缓存剪枝方法，它通过复用 Prefill 阶段的查询与键状态并校正 RoPE 位置偏移来近似上下文重构打分，再仅对首个上下文块做一次精确重构以完成分请求的分层分头分位数校准，在 50%–90% 驱逐率下匹配甚至超过 KVzip 精度，同时将 4K–128K 长度的压缩额外开销降低 1.7–19.6 倍。

**[HARP: Efficient Data Selection for Finetuning Large Language Models](harp_efficient_data_selection_for_finetuning_large_language_models.md)**

:   本文提出层次化主动区域剪枝框架 HARP，通过将微调语料组织为节点—叶子两级层次结构、仅评测少量代表性叶子并用经验贝叶斯后验推断未测叶子效用，再结合保守与扩展两种领域包络动态截断最佳前缀，在 36 组 LLM 微调设置上以少约 9 倍（相较 10k 预算基线）和 75 倍（相较全量微调）的样本量取得 64.2% 的最高平均准确率。

**[History Replays Itself: Unleashing Long-Context Capability in Linear Attention](history_replays_itself_unleashing_long-context_capability_in_linear_attention.md)**

:   本文提出免训练、即插即用的稀疏情景记忆接口 NoteBank，将线性注意力模型的长期证据保存与循环状态计算解耦，仅凭主干自身原生特征完成问题无关的片段归档、多通道寻址与原文前向重放，在 1M token 长度下将 Gated DeltaNet 的 RULER 检索准确率从 1.7% 提升至 70.3%，且额外 FLOPs 不足 0.025%、持久存储仅为同规模全注意力 KV 缓存的约 1/2,600。

**[Integral DeltaNet: Improved Linear Attention with Adaptive Memory Integration](integral_deltanet_improved_linear_attention_with_adaptive_memory_integration.md)**

:   Integral DeltaNet 在快速更新的 delta 记忆状态之外并行维护一个逐通道加权累积历史状态的慢速积分状态，并在读出阶段按输入自适应融合两者，同时给出硬件高效的分块并行算法，在 340M 和 1.3B 预训练规模上全面提升了 KDA 与 GDN-2 在语言建模、长上下文检索与长度外推上的表现。

**[Kalman Delta Networks: Uncertainty-aware Associative Memory](kalman_delta_networks_uncertainty-aware_associative_memory.md)**

:   本文提出 Kalman Delta Networks（KDN），将线性注意力的关联记忆建模为线性高斯状态空间模型，通过可并行扫描的对角与各向同性卡尔曼滤波显式追踪记忆不确定性以自适应调节写入增益，在 750M 和 1.3B 预训练规模下全面超越 KDA、GDN-2 与 Mamba-3 等循环基线。

**[KVpop - Key-Value Cache Compression with Predictive Online Pruning](kvpop_-_key-value_cache_compression_with_predictive_online_pruning.md)**

:   本文提出 KVpop，通过训练期转置注意力计算 token 离开滑动窗口后的未来注意力质量作为监督信号，并在驱逐边界结合支持延迟打分的轻量级 mLSTM 评分器做固定预算在线剪枝，在 88% KV 缓存压缩率下仍能在 Qwen3-4B 和 Qwen3-8B 的数学推理基准上保留 97% 与 100% 的全注意力性能。

**[LazyFlash: Forward-Dense, Backward-Sparse Attention for Accelerated Long-Context Fine-Tuning](lazyflash_forward-dense_backward-sparse_attention_for_accelerated_long-context_f.md)**

:   本文提出前向稠密、反向稀疏的注意力机制 LazyFlash，在不改动标准稠密前向计算和推理部署的前提下，依据输出梯度范数与自适应梯度能量预算对反向传播中的 Query 分块进行无偏重要性采样并跳过零权分块加载，在长文本与长语音 LLM 微调中保持甚至略超稠密训练精度，同时实现最高 5.72× 的注意力反向加速和 1.66× 的端到端训练加速。

**[Learning to Predict Distributions over Weight Updates for Test-Time Adaptation](learning_to_predict_distributions_over_weight_updates_for_test-time_adaptation.md)**

:   本文提出仅依赖单条输入查询的分布式超网络，通过可微蒙特卡洛目标直接预测 LoRA 权重更新的概率分布，在推理期以单次前向传递生成均值适配器（相比确定性超网络在 7 个基准上平均提升可达 11.8 个百分点），并开辟了“权重空间采样”这一全新的测试时扩展维度。

**[Length-Independent State Tracking Under a Parallel Scan](length-independent_state_tracking_under_a_parallel_scan.md)**

:   本文证明在有限精度扰动下，所有仿射循环网络（SSM、线性注意力、门控线性 RNN）至多只能以长度无关的方式实现定长后缀自动机，并提出基于离散转移表组合的非仿射并行扫描架构 NFSM，在代数群、幺半群和文本状态追踪任务上实现可认证的任意长度零误差追踪。

**[LiLiCorr: Lightweight Likelihood Correlation of Parallel Drafts for Speculative Decoding](lilicorr_lightweight_likelihood_correlation_of_parallel_drafts_for_speculative_d.md)**

:   针对扩散式并行草稿器（如 DFlash）只拟合逐位置边际分布而导致生成块内部不连贯的问题，本文提出轻量级单次前向重排序模型 LiLiCorr，通过为各槽位 Top-$K$ 候选学习上下文感知的 `out`/`in` 向量并用并行矩阵乘法计算相邻余弦兼容性，在不引入逐槽位自回归网络开销的前提下，将接受长度提升 7%–19%，并在 72 项基准与高并发吞吐评测中的 63 项取得最高吞吐。

**[LiteTopK: Exploiting the Curse of Dimensionality for a Fused Indexer-TopK Kernel in Long-Context Sparse Attention](litetopk_exploiting_the_curse_of_dimensionality_for_a_fused_indexer-topk_kernel_.md)**

:   本文利用高维空间「维度灾难」引发的稀疏注意力分数集中现象，提出将在线候选过滤与索引打分融合的 **LiteTopK** 内核及相邻查询复用 KV 的 **LiteDSA** 注意力内核，在不物化完整分数矩阵且保持 100% Top-$k$ 召回率的前提下，在 8×B200 GPU 的 1M 上下文预填充中实现了最高 $1.49\times$ 的端到端加速与约 $11\times$ 的辅助显存压缩。

**[LLM-PowerTrace: A Dataset of Time-Resolved GPU Power Traces for AI Compute](llm-powertrace_a_dataset_of_time-resolved_gpu_power_traces_for_ai_compute.md)**

:   本文发布开源数据集 LLM-PowerTrace，以 100 ms 采样率记录 1,788 次微调与 405 次推理服务的单卡 GPU 功耗时间序列及完整配置元数据，并提出面向电网的动态指标与微调/推理功耗缩放定律（推理未见配置中位误差 1.3%–6.1%）。

**[LoopSpec: Pipelined Self-Speculative Decoding for Looped Transformers](loopspec_pipelined_self-speculative_decoding_for_looped_transformers.md)**

:   本文提出免训练的流水线式自推测解码框架 LoopSpec，利用循环 Transformer 的浅层循环状态提前起草后续 token，并结合深层门控残差第二提案、无损级联验证与闭式最优深度选择，在多类循环 Transformer 上实现最高 6.83× 的无损解码加速。

**[LT2: Linear-Time Looped Transformers](lt2_linear-time_looped_transformers.md)**

:   本文提出线性时间循环 Transformer（LT2），用线性、稀疏及混合次二次注意力替换循环 Transformer 中的二次全注意力，并配套跨循环残差门控、SDPA 输出门控与三阶段后验蒸馏方案，在 1.3B 规模下不仅以纯线性复杂度匹配或超越标准循环 Transformer 的语言建模与长上下文检索质量，还将长上下文解码吞吐提升 3–5.7 倍。

**[MELINOE: Fine-Tuning Enables Memory-Efficient Inference for Mixture-of-Experts Models](melinoe_fine-tuning_enables_memory-efficient_inference_for_mixture-of-experts_mo.md)**

:   MELINOE 在部署前通过缓存模拟损失与排序匹配损失微调 MoE 路由器，并配合轻量级提示词条件专家预测器与 INT4 量化常驻缓存，将单序列路由高度集中于少数偏好专家，在不掉点甚至提升下游任务效果的前提下，实现相对高效卸载基线 1.2–3×、相对高传输基线最高 14.7× 的吞吐提升。

**[MSA: Memory Sparse Attention for Efficient End-to-End Memory Model Scaling to 100M Tokens](msa_memory_sparse_attention_for_efficient_end-to-end_memory_model_scaling_to_100.md)**

:   本文提出记忆稀疏注意力框架 MSA，通过高层文档级稀疏路由、分块 KV 压缩、文档独立 RoPE 与软硬协同的 Memory Parallel 推理引擎，以线性复杂度将端到端大语言模型记忆扩展至 1 亿 token，在 16K 到 100M 跨度内性能衰减不到 9%，并在仅 2 张 A800 GPU 上完成 100M token 推理。

**[On the SPOT: Enhancing Speculative Decoding for Diffusion Language Models via Commit-Order Prediction](on_the_spot_enhancing_speculative_decoding_for_diffusion_language_models_via_com.md)**

:   本文提出仅 0.62M 参数的轻量级提交顺序预测器 SPOT 与共享 Gumbel 噪声的耦合验证机制，以及面向动态阈值解码的集合起草器 SPOT-Sets，在严格保持目标分布的前提下将 SDAR-8B 的前向次数最高压缩 6.8×、吞吐最高提升至标准解码的 3.4×（叠加动态阈值解码平均达 7.9×），且可零样本跨 6 个扩散语言模型迁移。

**[RACE: RoPE-Aligned Attention Compression Based On Query-Key Activation Energies](race_rope-aligned_attention_compression_based_on_query-key_activation_energies.md)**

:   RACE 提出了一种无需运行时重构和定制算子的后训练注意力头降维方法：通过证明坐标选择与预训练 RoPE 可交换的充要条件是保留完整旋转对，并基于联合 Q/K 激活能量挑选旋转对与低秩 Value 子空间、折叠进投影权重，在 50% KV 缓存保留率与 256K 上下文下将总推理 FLOPs 降低 47.8%、吞吐提升 1.79 倍，同时质量与重构类方法持平。

**[SAC: Disaggregated KV Cache System for Sparse Attention LLMs with CXL](sac_disaggregated_kv_cache_system_for_sparse_attention_llms_with_cxl.md)**

:   本文提出 SAC，首个面向稀疏注意力大语言模型的 CXL 解耦 KV 缓存系统，利用 CXL 缓存行粒度的 load/store 内存语义在解码阶段按需实时拉取每层 top-$k$ KV 条目，在 DeepSeek-V3.2 上相比 RDMA 内存池基线实现 2.1× 吞吐提升、9.7× TTFT 降低与 1.8× TBT 降低。

**[Scaling Parameter and Context in Attention: Native Sparse Attention from Mixture-of-Head](scaling_parameter_and_context_in_attention_native_sparse_attention_from_mixture-.md)**

:   本文提出架构原生的稀疏注意力机制 **NAMOH**，通过让每个 token 在投影前仅路由激活 $H$ 个头中的 $K$ 个、且每个头只存储并关注分配给自己的子序列，使注意力参数扩展直接带来 KV 访问量按 $K^2/H$ 缩放的上下文稀疏性，配合头内相对 RoPE 在通用与 32K 长上下文基准上同时超越同总参满激活 MHA 与同活跃参稠密基线。

**[Variable-Width Transformers](variable-width_transformers.md)**

:   本文打破 Transformer 各层等宽的默认假设，提出早晚层宽、中间层窄的 $\times$ 形可变宽度架构 `><former` 与无参数残差流延续缩放机制，在 200M 至 2B 稠密模型及 3B/1B MoE 上以更低 FLOPs 和更小 KV 缓存持续优于等参数等宽基线（拟合扩展律下达到同等损失可省 22% FLOPs 与 15% KV 缓存）。
