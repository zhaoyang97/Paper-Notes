---
title: >-
  ICML2026 3D生成与编辑论文汇总 · 5篇论文解读
description: >-
  5篇ICML2026的 3D 生成与编辑方向论文解读，涵盖 Text-to-3D、点云、形状补全、布局/合成等方向。覆盖该方向前沿研究进展与技术创新，每篇含一句话总结、核心思想、方法详解、实验结果与局限性分析，5分钟读懂一篇论文核心思想，助你快速跟进AI领域最新研究动态、学术前沿趋势与核心技术突破。
tags:
  - "ICML2026"
  - "3D 生成与编辑"
  - "论文解读"
  - "论文笔记"
  - "Text-to-3D"
  - "点云"
  - "形状补全"
  - "布局/合成"
item_list:
  - u: "relaxflow_text-driven_amodal_3d_generation/"
    t: "RelaxFlow: Text-Driven Amodal 3D Generation"
  - u: "splattn_bridging_2d_and_3d_with_gaussian_soft_splatting_and_attention_for_point_/"
    t: "SplAttN: Bridging 2D and 3D with Gaussian Soft Splatting and Attention for Point Cloud Completion"
  - u: "physcene3d_physically_consistent_interactive_3d_tabletop_scene_generation/"
    t: "PhyScene3D: Physically Consistent Interactive 3D Tabletop Scene Generation"
  - u: "fast-sam3d_3dfy_anything_in_images_but_faster/"
    t: "Fast-SAM3D: 3Dfy Anything in Images but Faster"
  - u: "labbuilder_protocol-grounded_3d_layout_generation_for_interactable_and_safe_labo/"
    t: "LabBuilder: Protocol-Grounded 3D Layout Generation for Interactable and Safe Laboratory"
item_total: 5
---

<!-- 由 src/gen_blog_index.py 自动生成 -->
# 🪄 3D 生成与编辑

**🧪 ICML2026** · **5** 篇论文解读

📌 **同领域跨会议浏览：** [🔬 ICLR2027 (4)](../../ICLR2027/3d_generation/index.md) · [🤖 AAAI2027 (2)](../../AAAI2027/3d_generation/index.md) · [🧠 NeurIPS2026 (3)](../../NeurIPS2026/3d_generation/index.md) · [🎞️ ECCV2026 (9)](../../ECCV2026/3d_generation/index.md) · [📷 CVPR2026 (93)](../../CVPR2026/3d_generation/index.md) · [🔬 ICLR2026 (23)](../../ICLR2026/3d_generation/index.md)

**[RelaxFlow: Text-Driven Amodal 3D Generation](relaxflow_text-driven_amodal_3d_generation.md)**

:   RelaxFlow 把"用文字补全被遮挡 3D 物体"形式化为一个**双目标控制粒度解耦**问题，提出训练免调的双分支推理框架——观察分支保持像素级硬约束、语义先验分支用"多先验共识 + 注意力 logit 高斯模糊"实现低通松弛——并从理论上证明这一松弛等价于对生成向量场做低通滤波，从而在 SAM3D / TRELLIS 等 SOTA 上把 Point-FID 从 100.38 降到 81.11。

**[SplAttN: Bridging 2D and 3D with Gaussian Soft Splatting and Attention for Point Cloud Completion](splattn_bridging_2d_and_3d_with_gaussian_soft_splatting_and_attention_for_point_.md)**

:   本文指出多模态点云补全里"硬投影把 3D 点直接打到 2D 网格"会让支持集 Lebesgue 测度为零、梯度被 Dirac delta 截断（称为 Cross-Modal Entropy Collapse），用可微 Gaussian Soft Splatting 把硬投影换成连续密度估计，搭配 EdgeConv 局部 + Transformer 全局的混合编码器和全局-局部解码器，在 PCN/ShapeNet-55/34 拿到 SOTA，并用 KITTI 上的 counter-factual 评估证明 baseline 实际是退化的"单模态模板检索器"。

**[PhyScene3D: Physically Consistent Interactive 3D Tabletop Scene Generation](physcene3d_physically_consistent_interactive_3d_tabletop_scene_generation.md)**

:   PhyScene3D 把 3D 桌面场景生成重塑成"人类构造式"的层次化序列规划：用 Cognitive Topological Reasoning Chain (CTRC) 把场景图线性化为基于 AABB 的锚点序列，再用 Physics-Aware Denoising Alignment (PADA) 把可微分 SDF 物理引擎嵌入 VLM 训练循环，使模型生成的场景在物理合理性上反超人工标注训练数据（场景级碰撞率从 81.5% 降到 41.6%，资产级降到 3.86%）。

**[Fast-SAM3D: 3Dfy Anything in Images but Faster](fast-sam3d_3dfy_anything_in_images_but_faster.md)**

:   针对 SAM3D 单视图 3D 重建模型推理太慢的问题，本文做了第一份模块级时延剖析，发现性能瓶颈来自三种异质性（形状/布局动力学差异、纹理稀疏性、几何谱差异），并据此提出训练无关的 Fast-SAM3D 框架，用模态感知步缓存、时空 Token 雕刻与谱感知 Token 聚合三件套，在几乎不损质量的前提下把对象级速度推到 2.67×，重建 F-Score 反而从 92.34 微升到 92.59。

**[LabBuilder: Protocol-Grounded 3D Layout Generation for Interactable and Safe Laboratory](labbuilder_protocol-grounded_3d_layout_generation_for_interactable_and_safe_labo.md)**

:   LabBuilder 把自由文本的实验描述编译成"资产-化学协议"，再用层级化生成 + 几何/化学多目标优化 + 导航修复，产出既视觉合理、又能让机器人真正跑通实验流程的 3D 化学实验室布局。
