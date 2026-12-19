---
title: >-
  EMNLP2026 模型压缩论文汇总 · 11篇论文解读
description: >-
  11篇EMNLP2026的模型压缩方向论文解读，涵盖 LLM、压缩/编码、模型压缩、持续学习等方向。覆盖该方向前沿研究进展与技术创新，每篇含一句话总结、核心思想、方法详解、实验结果与局限性分析，5分钟读懂一篇论文核心思想，助你快速跟进AI领域最新研究动态、学术前沿趋势与核心技术突破。
tags:
  - "EMNLP2026"
  - "模型压缩"
  - "论文解读"
  - "论文笔记"
  - "LLM"
  - "压缩/编码"
  - "持续学习"
item_list:
  - u: "counterfactual_constraint_conditioned_on_policy_distillation_for_multi_constra/"
    t: "Counterfactual Constraint-Conditioned On-Policy Distillation for Multi-Constraint Instruction Following"
  - u: "popular_but_wrong_understanding_and_mitigating_llm_overconfidence_through_knowle/"
    t: "Popular but Wrong: Understanding and Mitigating LLM Overconfidence through Knowledge Popularity"
  - u: "scaling_laws_for_mixed_quantization/"
    t: "Scaling Laws for Mixed Quantization"
  - u: "a_3_attention_aware_accurate_kv_cache_fusion_for_fast_large_language_model_servi/"
    t: "A^3: Attention-Aware Accurate KV Cache Fusion for Fast Large Language Model Serving"
  - u: "kv_admission_learning_what_to_write_for_efficient_llm_kv_cache_co/"
    t: "KV Admission: Learning What to Write for Efficient LLM KV Cache Compression"
  - u: "adwin_adaptive_windows_for_horizon_aware_on_policy_distillation/"
    t: "ADWIN: Adaptive Windows for Horizon-Aware On-Policy Distillation"
  - u: "beyond_retraining_free_moe_compression_a_cost_normalized_1463/"
    t: "Beyond Retraining-Free MoE Compression: A Cost-Normalized Study of Post-Compression Adjustment"
  - u: "code_lora_mitigating_the_orthogonality_dilemma_in_continual_le/"
    t: "CoDe-LoRA: Mitigating the Orthogonality Dilemma in Continual Learning of LLMs via Knowledge Consolidation and Decoupling"
  - u: "jasper_flash_elastic_token_compression_and_progressive_distillation_for_inferenc/"
    t: "Jasper-Flash: Elastic Token Compression and Progressive Distillation for Inference-Scalable Text Embedding Models"
  - u: "nosa_native_and_offloadable_sparse_attention/"
    t: "NOSA: Native and Offloadable Sparse Attention"
  - u: "prkv_page_restructed_kv_cache_for_high_accuracy_and_efficiency_llm_generation/"
    t: "PRKV: Page Restructed KV Cache for High Accuracy and Efficiency LLM Generation"
item_total: 11
---

<!-- 由 src/gen_blog_index.py 自动生成 -->
# 📦 模型压缩

**💬 EMNLP2026** · **11** 篇论文解读

📌 **同领域跨会议浏览：** [🔬 ICLR2027 (23)](../../ICLR2027/model_compression/index.md) · [🤖 AAAI2027 (10)](../../AAAI2027/model_compression/index.md) · [🧠 NeurIPS2026 (44)](../../NeurIPS2026/model_compression/index.md) · [🎞️ ECCV2026 (12)](../../ECCV2026/model_compression/index.md) · [📷 CVPR2026 (112)](../../CVPR2026/model_compression/index.md) · [🔬 ICLR2026 (242)](../../ICLR2026/model_compression/index.md)

🔥 **高频主题：** LLM ×4 · 压缩/编码 ×3

**[Counterfactual Constraint-Conditioned On-Policy Distillation for Multi-Constraint Instruction Following](counterfactual_constraint_conditioned_on_policy_distillation_for_multi_constra.md)**

:   针对多约束指令遵循中教师模型联合分布导致的“约束稀释”问题，本文提出反事实约束条件在线蒸馏（CC-OPD），通过对同一学生生成轨迹进行留一法反事实教师评分，提取逐约束、逐 token 的对数似然差异作为密集塑形奖励，无需外部验证器即可显著超越强基线，使 1.5B 学生在多维基准上反超 7B 教师。

**[Popular but Wrong: Understanding and Mitigating LLM Overconfidence through Knowledge Popularity](popular_but_wrong_understanding_and_mitigating_llm_overconfidence_through_knowle.md)**

:   本文从预训练知识流行度与实体共现频率的全新视角，揭示了大语言模型在事实问答中产生高置信度错误的核心机理，并提出利用生成端流行度特征训练轻量 MLP 校准器，将错误预测平均置信度从 0.765 骤降至 0.254，校准误差 ECE 从 0.356 压减至 0.050。

**[Scaling Laws for Mixed Quantization](scaling_laws_for_mixed_quantization.md)**

:   提出了首个面向大语言模型后训练混合精度量化（PTQ）的统一缩放法则，将量化诱导的困惑度损失劣化建模为模型参数量、低精度参数比例与量化块大小的可分乘积函数，揭示了大模型对高低精度比例更具容忍度以及细粒度分块收益随规模递减的核心规律。

**[A^3: Attention-Aware Accurate KV Cache Fusion for Fast Large Language Model Serving](a_3_attention_aware_accurate_kv_cache_fusion_for_fast_large_language_model_servi.md)**

:   针对长文本推理中跨请求 KV Cache 重用因位置错位与注意力缺失导致的性能衰退，提出基于浅层 Query 注意力引导重计算的 $A^3$ 融合算法，在保持 2 倍首字延迟加速的同时实现近乎无损的任务准确率。

**[KV Admission: Learning What to Write for Efficient LLM KV Cache Compression](kv_admission_learning_what_to_write_for_efficient_llm_kv_cache_co.md)**

:   提出 Write-Gated KV (WG-KV) 准入机制，在写入 KV Cache 前通过轻量门控网络预测 token 长期效用，结合滑窗局部缓存与分页全局缓存，在极高稀疏度下实现长上下文无损推理并带来数倍墙钟加速。

**[ADWIN: Adaptive Windows for Horizon-Aware On-Policy Distillation](adwin_adaptive_windows_for_horizon_aware_on_policy_distillation.md)**

:   针对在策略蒸馏（OPD）受制于全轨迹生成高开销及后期状态师生漂移的问题，ADWIN 提出将展开长度重构为在线准入决策，通过短前缀同步更新结合异步长轨迹探针审计，在数学与代码推理任务上将端到端训练计算量降低达 4.1 倍，同时保持甚至超越全轨迹蒸馏精度。

**[Beyond Retraining-Free MoE Compression: A Cost-Normalized Study of Post-Compression Adjustment](beyond_retraining_free_moe_compression_a_cost_normalized_1463.md)**

:   本文重新审视了免重训练（retraining-free）MoE压缩范式，指出压缩后检查点应被视作“压缩初始化”而非最终产物，并系统证明仅需 3,000 条样本单轮因果语言模型全参数微调，即可在可控 GPU 开销下挽回平均 37.3% 的性能掉点。

**[CoDe-LoRA: Mitigating the Orthogonality Dilemma in Continual Learning of LLMs via Knowledge Consolidation and Decoupling](code_lora_mitigating_the_orthogonality_dilemma_in_continual_le.md)**

:   针对传统正交投影在持续学习中因严格几何隔离阻碍任务间共享知识复用的“正交性困境”，CoDe-LoRA 提出巩固共享表征与解耦任务专长并行的双分支架构，借助自适应零空间投影、动态标度约束与基于原型的语义回退路由，在免样本回放条件下刷新多基准 SOTA。

**[Jasper-Flash: Elastic Token Compression and Progressive Distillation for Inference-Scalable Text Embedding Models](jasper_flash_elastic_token_compression_and_progressive_distillation_for_inferenc.md)**

:   针对长文本嵌入检索中自注意力机制计算复杂度随序列长度二次增长的瓶颈，Jasper-Flash 提出了基于 MLP 与一维自适应平均池化的弹性标记压缩模块（ETC），并结合解耦的四阶段压缩自适应渐进式蒸馏策略（CAPD），在保持双语表征质量的同时将 1024 标记长文本的编码延迟由 24.24 ms 压缩至最低 4.48 ms。

**[NOSA: Native and Offloadable Sparse Attention](nosa_native_and_offloadable_sparse_attention.md)**

:   针对传统训练无关 KV 缓存卸载所导致的训练-推理不一致，以及可训练稀疏注意力因访存无序导致 PCIe 通信瓶颈的难题，NOSA 提出了首个具备原生卸载约束的可训练稀疏注意力机制与专用推理系统 NOSI，将解码吞吐提升至最高 5.04 倍且无损长文本推理质量。

**[PRKV: Page Restructed KV Cache for High Accuracy and Efficiency LLM Generation](prkv_page_restructed_kv_cache_for_high_accuracy_and_efficiency_llm_generation.md)**

:   针对长上下文大语言模型在显存卸载场景下KV检索“页面粗粒度估计不准”与“数据搬运通信开销巨大”的核心矛盾，PRKV提出了算法与系统软硬件协同优化的页面重组框架，通过动静混合检索与在线自适应切分保证注意力召回率，结合HND连续内存索引与锁页内存批处理传输，实现了最高6.75倍的解码加速并维持无损精度。
