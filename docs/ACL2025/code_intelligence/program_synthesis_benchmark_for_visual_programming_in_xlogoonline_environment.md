---
title: >-
  [论文解读] Program Synthesis Benchmark for Visual Programming in XLogoOnline Environment
description: >-
  [ACL 2025][代码智能][程序合成] 本文基于 XLogoOnline 视觉编程环境构建了一个需要空间规划、编程和逻辑推理等多技能组合的程序合成基准，发现 GPT-4V 仅能解决 20% 的任务，但通过 8 万+合成数据微调加上模拟器驱动的课程学习，Llama3-8B 大幅超越了 GPT-4V 和 Llama3-70B。
tags:
  - "ACL 2025"
  - "代码智能"
  - "程序合成"
  - "视觉编程"
  - "基准测试"
  - "课程学习"
  - "模拟器反馈"
---

[![在线阅读](https://img.shields.io/badge/%E5%9C%A8%E7%BA%BF%E9%98%85%E8%AF%BB-papernotes.org-1f6feb?style=flat-square&logo=readthedocs&logoColor=white)](https://papernotes.org/ACL2025/code_intelligence/program_synthesis_benchmark_for_visual_programming_in_xlogoonline_environment/)  
📖 在 [papernotes.org](https://papernotes.org/ACL2025/code_intelligence/program_synthesis_benchmark_for_visual_programming_in_xlogoonline_environment/) 阅读本文：支持目录导航、公式/图表渲染与全站搜索。

# Program Synthesis Benchmark for Visual Programming in XLogoOnline Environment

**会议**: ACL 2025  
**arXiv**: [2406.11334](https://arxiv.org/abs/2406.11334)  
**代码**: 无（将公开）  
**领域**: 文本生成 / 程序合成  
**关键词**: 程序合成, 视觉编程, 基准测试, 课程学习, 模拟器反馈  
**网页版**: [https://papernotes.org/ACL2025/code_intelligence/program_synthesis_benchmark_for_visual_programming_in_xlogoonline_environment/](https://papernotes.org/ACL2025/code_intelligence/program_synthesis_benchmark_for_visual_programming_in_xlogoonline_environment/)  

## 一句话总结

本文基于 XLogoOnline 视觉编程环境构建了一个需要空间规划、编程和逻辑推理等多技能组合的程序合成基准，发现 GPT-4V 仅能解决 20% 的任务，但通过 8 万+合成数据微调加上模拟器驱动的课程学习，Llama3-8B 大幅超越了 GPT-4V 和 Llama3-70B。

## 研究背景与动机

**领域现状**：大型语言模型和多模态模型在代码生成、数学推理、视觉问答等单项技能基准上取得了显著成功。然而，很少有研究评估这些模型在需要多种技能组合的复杂任务上的表现。

**现有痛点**：现有代码生成基准（如 HumanEval、MBPP）主要测试通用编程能力，数学基准测试数学推理，视觉基准测试图像理解——它们各自独立。但现实中的很多编程任务需要同时运用多种能力，如理解视觉目标、进行空间规划、编写结构化代码等。目前缺乏一个能系统评估"多技能组合"能力的基准。

**核心矛盾**：模型在单一技能上的高表现并不意味着在多技能组合任务上同样优秀。单项能力的简单叠加与实际多技能整合之间存在巨大鸿沟。

**本文目标**：（1）构建一个需要空间规划+编程+逻辑推理等多技能组合的程序合成基准；（2）评估当前 SOTA 模型的能力上限；（3）探索通过微调和课程学习来提升模型在此类任务上的表现。

**切入角度**：作者选择了 XLogoOnline——一个用于计算思维教育的真实视觉编程环境。每个任务要求学生通过 Logo 语言控制海龟移动来画出目标图形，天然需要多种技能的配合。

**核心 idea**：利用 XLogoOnline 构建大规模程序合成基准，结合模拟器反馈设计课程学习策略，使小模型通过针对性微调在多技能任务上超越大模型。

## 方法详解

### 整体框架

整个工作分为三个部分：（1）基准构建——从 XLogoOnline 平台收集真实任务并构建标准化评估集；（2）合成数据生成——利用模拟器程序化生成大规模训练数据（80,000+ 任务）；（3）微调与课程学习——先在合成数据上微调模型，再利用模拟器反馈设计难度自适应的训练课程。

### 关键设计

1. **XLogoOnline 基准构建**:

    - 功能：提供一个标准化的多技能程序合成评估平台
    - 核心思路：从 XLogoOnline 教育平台上收集跨多个难度级别的编程任务。每个任务由初始画布状态和目标图形组成，要求模型生成 Logo 程序使海龟画出目标图形。任务涵盖简单的直线绘制到复杂的循环嵌套、条件分支等。评估指标采用功能正确性——通过模拟器执行生成代码，将输出图形与目标图形进行像素级比对
    - 设计动机：与文本描述的编程任务不同，视觉编程任务需要模型同时"看懂"目标图形（视觉理解）、"想好"执行路径（空间规划）、"写对"程序（代码生成），是天然的多技能组合测试

2. **大规模合成数据生成流水线**:

    - 功能：自动生成超过 80,000 个带有正确解答的训练任务
    - 核心思路：利用 XLogoOnline 的模拟器，通过程序化方式生成多样化的训练数据。具体做法是先随机生成 Logo 程序，再通过模拟器执行得到对应的目标图形，从而获得 (目标图形, 正确程序) 的训练对。通过控制程序复杂度（循环层数、指令数等）来确保数据覆盖不同难度级别
    - 设计动机：真实平台的任务数量有限，不足以支撑模型微调。合成数据可以无限扩展且保证标注质量（因为程序本身就是正确答案）

3. **模拟器驱动的课程学习**:

    - 功能：根据模型当前能力动态调整训练数据分布，实现难度自适应训练
    - 核心思路：在微调过程中，定期用模拟器评估模型在不同难度水平任务上的通过率。对于模型已经能轻松解决的简单任务，降低其在训练集中的比例；对于模型刚好处于"学习边缘"的中等难度任务，增加比例。这形成了一个从易到难的自适应课程。具体实现上，将任务按难度分桶，根据模型在各桶上的通过率调整采样权重
    - 设计动机：均匀采样训练数据会浪费大量计算在模型已掌握或完全无法理解的任务上。课程学习策略让模型始终在"最佳学习区"训练，提高学习效率

### 损失函数 / 训练策略

微调采用标准的因果语言模型损失函数（cross-entropy），在合成数据上进行 supervised fine-tuning。输入为任务描述（包含目标图形的文本化表示），输出为对应的 Logo 程序。课程学习通过动态调整各难度桶的采样概率来实现，不修改损失函数本身。

## 实验关键数据

### 主实验

| 模型 | 成功率 (%) | 参数量 | 类型 |
|------|-----------|--------|------|
| GPT-4V | 20.0 | - | 闭源多模态 |
| GPT-4 (text) | 18.5 | - | 闭源文本 |
| Llama3-70B | 2.35 | 70B | 开源文本 |
| Llama3-8B (zero-shot) | 0.6 | 8B | 开源文本 |
| Llama3-8B (fine-tuned) | 43.2 | 8B | 微调 |
| Llama3-8B (fine-tuned + curriculum) | **52.8** | 8B | 微调+课程学习 |

### 消融实验

| 配置 | 成功率 (%) | 说明 |
|------|-----------|------|
| Fine-tuned + Curriculum | 52.8 | 完整方案 |
| Fine-tuned (均匀采样) | 43.2 | 去掉课程学习后下降 9.6% |
| Fine-tuned (少量数据 10K) | 28.5 | 训练数据量不足 |
| Fine-tuned (无模拟器验证) | 38.7 | 不用模拟器反馈筛选课程 |
| Zero-shot GPT-4V | 20.0 | 最强零样本基线 |

### 关键发现

- 当前最强的多模态模型 GPT-4V 在此基准上仅有 20% 成功率，表明多技能组合任务对现有模型仍然极具挑战
- Llama3-70B 的 2.35% 成功率说明模型规模增大并不能自动获得多技能组合能力
- 经过合成数据微调，8B 的 Llama3 大幅超越 70B 版本和 GPT-4V，说明领域特定训练数据的重要性
- 课程学习额外带来了 9.6% 的绝对提升，验证了模拟器反馈在训练中的价值
- 失败分析显示，空间规划是模型最薄弱的环节——模型经常能写出语法正确的程序，但路径规划错误

## 亮点与洞察

- **利用模拟器构建验证闭环非常巧妙**：模拟器既用于生成训练数据（保证质量），又用于评估（功能正确性），还用于设计课程学习——一个组件发挥三重作用。这种思路可以迁移到任何有确定性验证器的领域
- **小模型+好数据+好策略 > 大模型**：8B 微调模型超越 70B 和 GPT-4V 的结果有力地说明了"数据质量和训练策略比模型规模更关键"这一论点
- **多技能基准的设计理念值得借鉴**：不是人为拼接多个子任务，而是选择一个天然需要多技能配合的真实场景（教育平台），使评估更贴近现实

## 局限与展望

- 基准局限于 Logo 语言这一特定领域，与通用编程的迁移性有待验证
- 评估采用精确的像素级匹配，可能对视觉上正确但像素略有偏移的解答过于严格
- 课程学习策略需要频繁调用模拟器进行评估，增加了训练成本
- 未来可以扩展到更复杂的视觉编程环境（如 Scratch、Blockly），或引入自然语言描述代替视觉目标
- 论文未探索 chain-of-thought 或 tree-of-thought 等推理增强方法的效果

## 相关工作与启发

- **vs HumanEval/MBPP**: 传统代码生成基准只测试编程能力，不涉及视觉理解和空间规划。本文基准更全面但领域更窄
- **vs MATH/GSM8K**: 数学基准测试推理能力但不涉及代码生成。XLogoOnline 任务需要将推理结果转化为可执行程序
- **vs CodeContests**: 竞赛编程也需要多种能力，但本文通过模拟器实现了自动化评估和数据生成的闭环

## 评分

- 新颖性: ⭐⭐⭐⭐ 首个面向视觉编程的多技能程序合成基准，模拟器驱动课程学习思路新颖
- 实验充分度: ⭐⭐⭐⭐ 覆盖了多种模型的零样本和微调评估，消融实验完整，有详细的失败分析
- 写作质量: ⭐⭐⭐⭐ 任务描述清晰，基准设计有条理
- 价值: ⭐⭐⭐⭐ 揭示了多技能组合任务对现有模型的挑战性，课程学习策略可推广

<!-- RELATED:START -->

<div class="related-papers" markdown="1">

## 相关论文

- [\[NeurIPS 2025\] Program Synthesis via Test-Time Transduction](../../NeurIPS2025/code_intelligence/program_synthesis_via_test-time_transduction.md)
- [\[NeurIPS 2025\] Once Upon an Input: Reasoning via Per-Instance Program Synthesis](../../NeurIPS2025/code_intelligence/once_upon_an_input_reasoning_via_per-instance_program_synthesis.md)
- [\[ICCV 2025\] TikZero: Zero-Shot Text-Guided Graphics Program Synthesis](../../ICCV2025/code_intelligence/tikzero_zero-shot_text-guided_graphics_program_synthesis.md)
- [\[ACL 2025\] TeXpert: A Multi-Level Benchmark for Evaluating LaTeX Code Generation by LLMs](texpert_a_multi-level_benchmark_for_evaluating_latex_code_generation_by_llms.md)
- [\[NeurIPS 2025\] Searching Latent Program Spaces](../../NeurIPS2025/code_intelligence/searching_latent_program_spaces.md)

</div>

<!-- RELATED:END -->
