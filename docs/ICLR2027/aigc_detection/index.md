---
title: >-
  ICLR2027 AIGC检测论文汇总 · 5篇论文解读
description: >-
  5篇ICLR2027的 AIGC 检测方向论文解读，涵盖推理、水印/隐写、语音等方向。覆盖该方向前沿研究进展与技术创新，每篇含一句话总结、核心思想、方法详解、实验结果与局限性分析，5分钟读懂一篇论文核心思想，助你快速跟进AI领域最新研究动态、学术前沿趋势与核心技术突破。
tags:
  - "ICLR2027"
  - "AIGC 检测"
  - "论文解读"
  - "论文笔记"
  - "推理"
  - "水印/隐写"
  - "语音"
item_list:
  - u: "ivt-guard_all-in-one_reasoning_model_for_ai-generated_content_detection/"
    t: "IVT-Guard: All-in-One Reasoning Model for AI-Generated Content Detection"
  - u: "meld_multi-task_equilibrated_learning_detector_for_ai-generated_text/"
    t: "MELD: Multi-Task Equilibrated Learning Detector for AI-Generated Text"
  - u: "relative_patch_response_learning_for_generalizable_ai-generated_image_detection/"
    t: "Relative Patch Response Learning for Generalizable AI-Generated Image Detection"
  - u: "tokens_change_structure_endures_spectral_watermarking_for_generated_speech/"
    t: "Tokens Change, Structure Endures: Spectral Watermarking for Generated Speech"
  - u: "verus-insight_towards_explainable_artifact_detection_in_ai-generated_videos/"
    t: "Verus-Insight: Towards Explainable Artifact Detection in AI-Generated Videos"
item_total: 5
---

<!-- 由 src/gen_blog_index.py 自动生成 -->
# 🔎 AIGC 检测

**🔬 ICLR2027** · **5** 篇论文解读

📌 **同领域跨会议浏览：** [🤖 AAAI2027 (3)](../../AAAI2027/aigc_detection/index.md) · [🧠 NeurIPS2026 (16)](../../NeurIPS2026/aigc_detection/index.md) · [💬 EMNLP2026 (1)](../../EMNLP2026/aigc_detection/index.md) · [🎞️ ECCV2026 (9)](../../ECCV2026/aigc_detection/index.md) · [📷 CVPR2026 (10)](../../CVPR2026/aigc_detection/index.md) · [🔬 ICLR2026 (30)](../../ICLR2026/aigc_detection/index.md)

**[IVT-Guard: All-in-One Reasoning Model for AI-Generated Content Detection](ivt-guard_all-in-one_reasoning_model_for_ai-generated_content_detection.md)**

:   本文构建了覆盖图像、视频与文本三大模态的 152K 多粒度思维链数据集 IVT-Set，并提出采用三阶段训练范式（AAP → A2E-SFT → EVC-GRPO）的统一推理检测模型 IVT-Guard，在图像、视频与文本检测上分别达到 92.66%、86.82% 和 97.29% 的综合准确率，同时输出与结论一致的可解释取证推理。

**[MELD: Multi-Task Equilibrated Learning Detector for AI-Generated Text](meld_multi-task_equilibrated_learning_detector_for_ai-generated_text.md)**

:   MELD 在共享多锚点人类风格空间上为每个生成器家族构建类别均衡的独立检测任务，在单次前向传播中同时输出文档检测、家族归因、改写任务识别与 AI 片段定位，在 RAID 公开榜单开源榜排名第一，并在未见前沿模型基准 MELD-eval 上零样本达到 99.7% TPR@1%FPR。

**[Relative Patch Response Learning for Generalizable AI-Generated Image Detection](relative_patch_response_learning_for_generalizable_ai-generated_image_detection.md)**

:   本文针对 ViT 混合视图中自注意力引发的上下文偏移问题，提出相对块响应学习（PRL），通过比较同一图像块在两个对齐混合视图间的得分变化并以未变源图像块作为内部参考，在 8 个标准基准和 3 个真实野外基准上分别以 96.40% 和 93.74% 的平均平衡准确率领先此前最优方法 4.3% 和 5.9%。

**[Tokens Change, Structure Endures: Spectral Watermarking for Generated Speech](tokens_change_structure_endures_spectral_watermarking_for_generated_speech.md)**

:   本文提出面向语音语言模型的免训练生成时水印方法 Redwing，利用神经编解码器重词元化中的词元替换图谱构造平滑谱基，并在逐词元幅值约束下联合求解解耦的嵌入与检测函数，在 8 轮 Mimi 重合成后将 Moshi 的检测真阳性率从 KGW 的 8.3% 提升至 80.7%（1% 假阳性率下）。

**[Verus-Insight: Towards Explainable Artifact Detection in AI-Generated Videos](verus-insight_towards_explainable_artifact_detection_in_ai-generated_videos.md)**

:   本文将 AI 生成视频伪影检测解耦为「检查规划—证据验证—证据聚合」三阶段显式流程，提出基于人类锚定全流程监督与渐进式三阶段训练的模型 Verus-Insight 及细粒度基准 Verus-Bench，在 RewardData 上达到 94.79% 平衡准确率与 35.42% Finding F1（超越所有评测的开源与闭源模型），在 Verus-Bench 上达到 89.06% 平衡准确率与 15.97% Finding F1。
