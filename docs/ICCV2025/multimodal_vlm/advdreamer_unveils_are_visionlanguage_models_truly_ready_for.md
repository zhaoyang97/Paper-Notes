---
title: >-
  [论文解读] AdvDreamer Unveils: Are Vision-Language Models Truly Ready for Real-World 3D Variations?
description: >-
  [ICCV 2025][多模态VLM][VLM鲁棒性] 提出AdvDreamer框架从单张图像生成物理可复现的对抗性3D变换(Adv-3DT)样本，通过零样本单目姿态操作+自然度奖励模型+逆语义概率损失，揭示当前VLM（包括GPT-4o）在3D变化下性能下降高达50-80%，并建立首个3D变化鲁棒性VQA基准MM3DTBench。
tags:
  - "ICCV 2025"
  - "多模态VLM"
  - "VLM鲁棒性"
  - "对抗3D变换"
  - "单目姿态操作"
  - "自然度奖励模型"
  - "视觉定位"
---

[![在线阅读](https://img.shields.io/badge/%E5%9C%A8%E7%BA%BF%E9%98%85%E8%AF%BB-papernotes.org-1f6feb?style=flat-square&logo=readthedocs&logoColor=white)](https://papernotes.org/ICCV2025/multimodal_vlm/advdreamer_unveils_are_visionlanguage_models_truly_ready_for/)  
📖 在 [papernotes.org](https://papernotes.org/ICCV2025/multimodal_vlm/advdreamer_unveils_are_visionlanguage_models_truly_ready_for/) 阅读本文：支持目录导航、公式/图表渲染与全站搜索。

# AdvDreamer Unveils: Are Vision-Language Models Truly Ready for Real-World 3D Variations?

**会议**: ICCV 2025  
**arXiv**: [2412.03002](https://arxiv.org/abs/2412.03002)  
**代码**: 无公开（含MM3DTBench基准）  
**领域**: AI安全 / 多模态VLM / 3D鲁棒性  
**关键词**: VLM鲁棒性, 对抗3D变换, 单目姿态操作, 自然度奖励模型, 视觉定位  
**网页版**: [https://papernotes.org/ICCV2025/multimodal_vlm/advdreamer_unveils_are_visionlanguage_models_truly_ready_for/](https://papernotes.org/ICCV2025/multimodal_vlm/advdreamer_unveils_are_visionlanguage_models_truly_ready_for/)  

## 一句话总结
提出AdvDreamer框架从单张图像生成物理可复现的对抗性3D变换(Adv-3DT)样本，通过零样本单目姿态操作+自然度奖励模型+逆语义概率损失，揭示当前VLM（包括GPT-4o）在3D变化下性能下降高达50-80%，并建立首个3D变化鲁棒性VQA基准MM3DTBench。

## 背景与动机
VLM在2D对抗扰动、风格变化等方面的鲁棒性已被研究，但真实世界中最常见的变化是3D变化（物体旋转、平移、缩放），这一关键挑战几乎未被系统探索。现有3D鲁棒性评估依赖3D资产或稠密多视角，无法从单张自然图像出发。

## 核心问题
三个挑战：(1)如何在有限先验（仅单视图）下精确表征3D变化？(2)如何确保最坏情况样本的视觉质量，使性能下降确实来自3D变化而非图像退化？(3)如何使对抗样本跨任务/跨架构通用？

## 方法详解

### 整体框架
单张自然图像 → 前景-背景分割（Grounded-SAM）→ LRM重建3D → 采样3D变换参数Θ → 渲染变换后前景 → 扩散模型合成到背景 → NRM评估自然度 + ISP损失评估攻击力 → CMA-ES优化变换分布p*(Θ)

### 关键设计
1. **零样本单目姿态操作(MPM)**: Grounded-SAM分割前景 → TripoSR单视图3D重建 → 指定Θ=(α,β,γ,Δx,Δy,s)旋转/平移/缩放 → 扩散模型重合成到原背景。无需多视图或3D资产。
2. **自然度奖励模型(NRM)**: DINOv2提取视觉特征 → 双流MLP预测视觉保真度和物理合理性评分。训练数据：120K样本用GPT-4o自动标注+人工校验。确保对抗优化不收敛到不自然的伪最优区域。
3. **逆语义概率损失(ISP)**: 仅操作视觉编码器的图像-文本对齐空间，最小化正确语义属性的匹配概率。架构无关（只用视觉编码器）、任务无关（在基础对齐空间操作），确保跨VLM可迁移性。

### 损失函数 / 训练策略
- 优化分布p*(Θ)而非单点Θ，用CMA-ES（无梯度黑箱优化器）求解
- 总目标：max E[L_ISP + L_Nat]
- 15步迭代收敛，每样本约0.28 GPU小时（RTX 3090）

## 实验关键数据

### 零样本分类（ImageNet，Adv-3DT under p*(Θ)）

| 模型 | Clean准确率 | Adv-3DT准确率 | 下降 |
|------|-----------|-------------|------|
| OpenCLIP ViT-B/16 | 98.0% | 54.0% | -44% |
| OpenCLIP ViT-G/14 | 96.4% | 53.5% | -43% |
| BLIP-2 ViT-G/14 | 81.0% | 49.1% | -32% |

### 图像描述（GPT-Score下降）
- LLaVa-1.5: GPT-Score从22.9降至16.9（-26%）
- GPT-4o: 从25.0降至17.7（-29%）

### VQA准确率
- GPT-4o: 75.4% → 50.7%（-25%）

### 物理世界实验

| 场景 | 自然图像准确率 | 物理复现Adv-3DT准确率 |
|------|-------------|------------------|
| 零样本分类 | 100% | 51.3% |
| VQA (Acc.1) | 83.3% | 33.6% |

### 消融实验要点
- NRM将自然度评分从1.6提升至2.52，仅轻微降低攻击力（48.6%→54.0%准确率）
- ISP损失在效率和性能平衡上优于MF_it等替代损失
- Adv-3DT样本跨模型迁移性强：OpenCLIP优化的样本可攻击BLIP、SigLIP等
- MM3DTBench上13个VLM中大多数准确率低于50%

## 亮点 / 我学到了什么
- **3D变化是VLM的盲区**: 即使GPT-4o也在简单的3D旋转下性能腰斩，说明当前预训练数据存在严重的3D偏差
- **生成式3D先验替代显式3D**: 用LRM代替3D资产/NeRF，实现零样本单视图3D操作
- **自然度约束很关键**: 没有NRM，优化会找到不自然的"捷径"，无法证明性能下降来自3D变化本身
- **物理可复现**: 数字对抗样本可以在真实世界中复现，证明威胁是real的

## 局限与展望
- 物理实验中digital vs physical存在攻击力差距
- 未探索防御方法（如何提升VLM的3D鲁棒性）
- LRM重建质量限制了某些复杂物体的3D操作精度
- 仅考虑刚体变换，未涉及非刚体变形

## 与相关工作的对比
- **vs ViewFool/GMVFool**: 需NeRF+稠密多视角；AdvDreamer仅需单视图+生成先验
- **vs Simulator-based（如CARLA）**: 需3D资产；AdvDreamer从自然图像出发
- **vs Lp对抗攻击**: 像素级扰动不可物理复现；AdvDreamer的3D变换可在真实世界复制

## 与我的研究方向的关联
- 揭示VLM在3D理解方面的根本缺陷，对自动驾驶部署有直接警示
- 自然度奖励模型的思路可用于其他需要质量约束的生成任务
- MM3DTBench可作为VLM鲁棒性评估的标准基准

## 评分
- 新颖性: ⭐⭐⭐⭐⭐ 首个单视图到对抗3D变换的框架，揭示VLM的重要盲区
- 实验充分度: ⭐⭐⭐⭐⭐ 分类/描述/VQA三任务+物理实验+基准+消融，极其全面
- 写作质量: ⭐⭐⭐⭐⭐ RQ驱动的实验设计，每个发现都有清晰的take-away
- 对我的价值: ⭐⭐⭐⭐ VLM鲁棒性评估方法论有参考价值，3D偏差发现很重要

<!-- RELATED:START -->

<div class="related-papers" markdown="1">

## 相关论文

- [\[ICCV 2025\] STI-Bench: Are MLLMs Ready for Precise Spatial-Temporal World Understanding?](sti-bench_are_mllms_ready_for_precise_spatial-temporal_world_understanding.md)
- [\[NeurIPS 2025\] Are Vision Language Models Ready for Clinical Diagnosis? A 3D Medical Benchmark for Tumor-centric Visual Question Answering](../../NeurIPS2025/multimodal_vlm/are_vision_language_models_ready_for_clinical_diagnosis_a_3d_medical_benchmark_f.md)
- [\[NeurIPS 2025\] Learning from Videos for 3D World: Enhancing MLLMs with 3D Vision Geometry Priors](../../NeurIPS2025/multimodal_vlm/learning_from_videos_for_3d_world_enhancing_mllms_with_3d_vision_geometry_priors.md)
- [\[ICLR 2026\] Can Vision-Language Models Answer Face to Face Questions in the Real-World?](../../ICLR2026/multimodal_vlm/can_vision-language_models_answer_face_to_face_questions_in_the_real-world.md)
- [\[CVPR 2025\] STING-BEE: Towards Vision-Language Model for Real-World X-ray Baggage Security Inspection](../../CVPR2025/multimodal_vlm/sting-bee_towards_vision-language_model_for_real-world_x-ray_baggage_security_in.md)

</div>

<!-- RELATED:END -->
