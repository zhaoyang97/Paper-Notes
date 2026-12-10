---
title: >-
  AAAI2027 模型压缩论文汇总 · 10篇论文解读
description: >-
  10篇AAAI2027的模型压缩方向论文解读，涵盖压缩/编码、持续学习、LLM、多模态、医学影像等方向。覆盖该方向前沿研究进展与技术创新，每篇含一句话总结、核心思想、方法详解、实验结果与局限性分析，5分钟读懂一篇论文核心思想，助你快速跟进AI领域最新研究动态、学术前沿趋势与核心技术突破。
tags:
  - "AAAI2027"
  - "模型压缩"
  - "论文解读"
  - "论文笔记"
  - "压缩/编码"
  - "持续学习"
  - "LLM"
  - "多模态"
  - "医学影像"
item_list:
  - u: "efficient_generative_video_compression_with_causal_latent_modeling/"
    t: "Efficient Generative Video Compression with Causal Latent Modeling"
  - u: "ewc-ia3_adapter_geometry_determines_forgetting_in_continual_parameter-efficient_/"
    t: "EWC-IA3: Adapter Geometry Determines Forgetting in Continual Parameter-Efficient Fine-Tuning"
  - u: "geopara_closed-form_optimal_merging_of_projection_adapters_on_the_grassmannian/"
    t: "GeoPaRa: Closed-Form Optimal Merging of Projection Adapters on the Grassmannian"
  - u: "hera_high_effective_rank_adaptation_via_kronecker-structured_bases_for_parameter/"
    t: "HERA: High Effective Rank Adaptation via Kronecker-Structured Bases for Parameter-Efficient Fine-Tuning"
  - u: "lol_a_lightweight_vision_backbone_with_overview-guided_context_integration/"
    t: "LOL: A Lightweight Vision Backbone with Overview-Guided Context Integration"
  - u: "regmi_refreshable_gradient-matched_distilled_images_for_class-incremental_learni/"
    t: "ReGMI: Refreshable Gradient-Matched Distilled Images for Class-Incremental Learning"
  - u: "similar_yet_better_apart_learning_routable_and_specialized_clip_experts_for_gene/"
    t: "Similar yet Better Apart: Learning Routable and Specialized CLIP Experts for General Continual Learning"
  - u: "sled-lora_streaming_lora_expert_discovery_for_metadata-free_continual_adaptation/"
    t: "SLED-LoRA: Streaming LoRA Expert Discovery for Metadata-Free Continual Adaptation of Large Language Models"
  - u: "trace_tool-relevance-aware_cache_eviction_with_conformal_guarantees_for_agentic_/"
    t: "TRACE: Tool-Relevance-Aware Cache Eviction with Conformal Guarantees for Agentic Inference"
  - u: "tracing_what_lora_learns_in_continual_biomedical_vision-language_adaptation/"
    t: "Tracing What LoRA Learns in Continual Biomedical Vision-Language Adaptation"
item_total: 10
---

<!-- 由 src/gen_blog_index.py 自动生成 -->
# 📦 模型压缩

**🤖 AAAI2027** · **10** 篇论文解读

📌 **同领域跨会议浏览：** [🎞️ ECCV2026 (11)](../../ECCV2026/model_compression/index.md) · [📷 CVPR2026 (108)](../../CVPR2026/model_compression/index.md) · [🔬 ICLR2026 (239)](../../ICLR2026/model_compression/index.md) · [💬 ACL2026 (59)](../../ACL2026/model_compression/index.md) · [🧪 ICML2026 (116)](../../ICML2026/model_compression/index.md) · [🤖 AAAI2026 (60)](../../AAAI2026/model_compression/index.md)

🔥 **高频主题：** 压缩/编码 ×2 · 持续学习 ×2

**[Efficient Generative Video Compression with Causal Latent Modeling](efficient_generative_video_compression_with_causal_latent_modeling.md)**

:   CGVC 以扩宽潜变量瓶颈的因果视频词元器、跨组缓存和统一首组及后续组的熵编码，在 UVG 上相对 DCVC-RT 将 DISTS BD-Rate 降低 91.8%，并在 RTX 5090 上以 39.21 FPS 解码论文标为 720p 的输入。

**[EWC-IA3: Adapter Geometry Determines Forgetting in Continual Parameter-Efficient Fine-Tuning](ewc-ia3_adapter_geometry_determines_forgetting_in_continual_parameter-efficient_.md)**

:   本文从适配器坐标解释持续微调中的遗忘，并把逐样本 Fisher 估计与在线弹性权重固化用于一个共享 IA3 适配器，在 100 任务 ImageNet-R 流上将最终平均准确率从 65.21% 提升至 72.02%。

**[GeoPaRa: Closed-Form Optimal Merging of Projection Adapters on the Grassmannian](geopara_closed-form_optimal_merging_of_projection_adapters_on_the_grassmannian.md)**

:   GeoPaRa 用加权投影矩阵的主特征子空间，在固定秩预算内闭式合并多个 PaRa 适配器；它保证子空间目标最优，在测试中常能改善最弱概念的图像身份保真度，但不保证每个概念都能保留。

**[HERA: High Effective Rank Adaptation via Kronecker-Structured Bases for Parameter-Efficient Fine-Tuning](hera_high_effective_rank_adaptation_via_kronecker-structured_bases_for_parameter.md)**

:   HERA 用小型正交因子的克罗内克积构造权重更新的输入基和输出基，再以谱熵正则化分散更新强度；在 Gemma-7B 和 LLaMA-3-8B 上，其数学与常识推理的平均准确率均领先论文所列基线。

**[LOL: A Lightweight Vision Backbone with Overview-Guided Context Integration](lol_a_lightweight_vision_backbone_with_overview-guided_context_integration.md)**

:   LOL 用持续更新的低分辨率概览引导细节特征提炼，Tiny 版以 0.8 GFLOPs 在 ImageNet-1K 上达到 79.2% top-1，并可作为检测和分割的骨干网。

**[ReGMI: Refreshable Gradient-Matched Distilled Images for Class-Incremental Learning](regmi_refreshable_gradient-matched_distilled_images_for_class-incremental_learni.md)**

:   ReGMI 为每个已见类别保存一张可刷新的蒸馏图像，用它协调 LoRA 更新并重训分类器，在 ImageNet-R 的 5、10、20 任务设置中均取得对照表内最高的最终和平均增量准确率。

**[Similar yet Better Apart: Learning Routable and Specialized CLIP Experts for General Continual Learning](similar_yet_better_apart_learning_routable_and_specialized_clip_experts_for_gene.md)**

:   MOSAIC 在单遍图像流中为每个类别固定一个 CLIP 专家，用类别亲和度与混淆程度共同决定分配，并通过类别后验选择专家，在两个 Si-Blurry 基准上取得所比较方法中最高的平均最终准确率和准确率 AUC。

**[SLED-LoRA: Streaming LoRA Expert Discovery for Metadata-Free Continual Adaptation of Large Language Models](sled-lora_streaming_lora_expert_discovery_for_metadata-free_continual_adaptation.md)**

:   SLED-LoRA 在不给出任务或类别元数据的分阶段数据流中，用冻结模型的表征复用或增设 LoRA 专家，并用同一套几何统计量做单专家推理，在渐变混合协议的三种骨干上均取得无真实类别元数据方法中的最高最终准确率。

**[TRACE: Tool-Relevance-Aware Cache Eviction with Conformal Guarantees for Agentic Inference](trace_tool-relevance-aware_cache_eviction_with_conformal_guarantees_for_agentic_.md)**

:   TRACE 在预填充前按当前轮次筛掉不相关的工具模式，并离线校准保留数量；当任务实例的期望净退化预算为 0.10 时，BFCL 四个模型与上下文组合均选出压缩策略，预计将前缀 KV 缓存缩小 3.9–6.2 倍。

**[Tracing What LoRA Learns in Continual Biomedical Vision-Language Adaptation](tracing_what_lora_learns_in_continual_biomedical_vision-language_adaptation.md)**

:   LoRA Residual Memory（LRM）用类级激活–残差对约束共享视觉 LoRA 在旧任务代表点上的响应，并在新任务上稳定更新前的表征，使 QuiltNet-B/32 八任务流的最终平均准确率在五种顺序上达到 78.62%。
