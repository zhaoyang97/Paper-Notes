---
title: >-
  [论文解读] ProgCo: Program Helps Self-Correction of Large Language Models
description: >-
  [ACL 2025 Main][LLM 其他][自我纠正] ProgCo 提出用 LLM 自动生成并执行验证伪程序（ProgVe）来检查自身回答的正确性，再通过对回答和验证程序的双重反思与修正（ProgRe）来实现可靠的自我纠正，在指令遵循和数学推理任务上显著提升了纠正成功率。 领域现状：自我纠正（Self-Correcti…
tags:
  - "ACL 2025 Main"
  - "LLM 其他"
  - "自我纠正"
  - "程序驱动验证"
  - "伪程序"
  - "双重反思"
  - "LLM推理"
---

[![在线阅读](https://img.shields.io/badge/%E5%9C%A8%E7%BA%BF%E9%98%85%E8%AF%BB-papernotes.org-1f6feb?style=flat-square&logo=readthedocs&logoColor=white)](https://papernotes.org/ACL2025/llm_nlp/progco_program_helps_self-correction_of_large_language_models/)  
📖 在 [papernotes.org](https://papernotes.org/ACL2025/llm_nlp/progco_program_helps_self-correction_of_large_language_models/) 阅读本文：支持目录导航、公式/图表渲染与全站搜索。

# ProgCo: Program Helps Self-Correction of Large Language Models

**会议**: ACL 2025 Main  
**arXiv**: [2501.01264](https://arxiv.org/abs/2501.01264)  
**代码**: [https://github.com/songxiaoshuai/progco](https://github.com/songxiaoshuai/progco)  
**领域**: LLM/NLP  
**关键词**: 自我纠正, 程序驱动验证, 伪程序, 双重反思, LLM推理  
**网页版**: [https://papernotes.org/ACL2025/llm_nlp/progco_program_helps_self-correction_of_large_language_models/](https://papernotes.org/ACL2025/llm_nlp/progco_program_helps_self-correction_of_large_language_models/)  

## 一句话总结

ProgCo 提出用 LLM 自动生成并执行验证伪程序（ProgVe）来检查自身回答的正确性，再通过对回答和验证程序的双重反思与修正（ProgRe）来实现可靠的自我纠正，在指令遵循和数学推理任务上显著提升了纠正成功率。

## 研究背景与动机

**领域现状**：自我纠正（Self-Correction）是 LLM 研究的一个重要方向，目标是让模型在不依赖外部反馈的情况下自行校验和修正初始回答。现有方法通常采用"先验证、后修正"的两阶段框架。

**现有痛点**：已有研究发现，LLM 在自我验证阶段往往不可靠——它们难以准确判断自己的回答是否正确，尤其在复杂推理任务中。错误的验证反馈会进一步误导修正阶段，导致"越改越错"的恶性循环。大量实验表明，纯自然语言的自我验证方式在约束条件复杂时容易遗漏关键检查项。

**核心矛盾**：自我验证的可靠性是制约自我纠正成败的关键瓶颈。自然语言验证缺乏结构化逻辑，难以覆盖所有约束条件；而如果验证本身出错，修正反而会引入新错误。

**本文目标**：设计一种更可靠的验证机制和更鲁棒的修正策略，使 LLM 能够在复杂推理场景下真正实现有效自我纠正。

**切入角度**：作者观察到 LLM 在代码理解和执行方面具有较强能力，程序化逻辑天然具备结构化、可执行、可调试的特性。因此提出用"伪程序"来替代自然语言进行验证——将验证逻辑编码为可执行的程序片段。

**核心 idea**：将验证过程程序化（ProgVe），利用 LLM 自动生成验证伪程序并模拟执行；在修正阶段（ProgRe）同时反思回答和验证程序本身，避免错误反馈的误导。

## 方法详解

### 整体框架

ProgCo 的整体流程分为三个阶段：（1）LLM 生成初始回答；（2）ProgVe 阶段——LLM 根据问题和回答自动生成验证伪程序，通过模拟执行来判断回答是否正确；（3）ProgRe 阶段——如果验证发现问题，LLM 同时对回答和验证程序进行双重反思和修正。这三个阶段可以迭代多轮，逐步提升回答质量。

### 关键设计

1. **程序驱动验证（ProgVe）**:

    - 功能：将回答的验证逻辑编码为结构化伪程序并模拟执行，判断回答是否满足所有约束
    - 核心思路：LLM 根据问题要求和初始回答，自动生成一段 Python 风格的验证伪程序。程序包含对每个约束条件的检查逻辑（如指令遵循任务中的格式要求、数学任务中的逆向验算等）。LLM 随后模拟执行这段程序，输出每个检查项的通过/失败状态。与自然语言验证相比，程序化验证能系统覆盖所有约束、逻辑更清晰、不易遗漏
    - 设计动机：自然语言验证容易出现"想到哪查到哪"的问题，对复杂约束的覆盖不全面。伪程序天然要求结构化枚举所有检查项，且执行过程可追踪，出错时便于定位

2. **程序驱动修正（ProgRe）**:

    - 功能：基于 ProgVe 的验证反馈，同时修正回答和验证程序
    - 核心思路：ProgRe 引入"双重反思"机制——当验证程序报告回答有误时，LLM 不仅反思如何改进回答，还反思验证程序本身是否存在 bug。具体地，LLM 首先检查验证程序的逻辑是否正确（是否存在误报），如果验证程序有问题则优先修正程序；如果验证程序正确则据此修正回答。这种双通道反思有效避免了因验证错误而导致的误修正
    - 设计动机：传统方法只修正回答、完全信任验证反馈，这在验证不可靠时会放大错误。双重反思让系统具备"自我怀疑"能力

3. **符号工具增强（Tool-Augmented ProgCo）**:

    - 功能：将伪程序中的数值计算部分委托给真实 Python 解释器执行
    - 核心思路：在验证伪程序中识别出需要精确数值计算的部分（如数学运算、统计计算），通过 API 调用真实 Python 环境执行这些片段，将结果回传给 LLM。这克服了 LLM 在复杂数值推理上的固有弱点
    - 设计动机：LLM 模拟执行伪程序时，数值计算容易出错（如大数乘法、浮点运算），而真实程序执行器可以保证精确性

### 损失函数 / 训练策略

ProgCo 是一个推理时框架，不涉及模型微调或额外训练。所有功能通过精心设计的 prompt 实现，可直接应用于任何指令遵循能力较强的 LLM（如 GPT-4o、Claude 等）。迭代轮数（max_cur_turn）是关键超参数，论文实验中设为 3 轮。

## 实验关键数据

### 主实验

论文在三个基准上评估：IFEval（指令遵循）、GSM8K（基础数学推理）、MATH（复杂数学推理）。

| 方法 | IFEval Prompt-Strict | IFEval Inst-Strict | GSM8K Acc | MATH Acc |
|------|---------------------|-------------------|-----------|----------|
| Initial (GPT-4o) | 76.7 | 83.5 | 95.1 | 76.4 |
| Self-Refine | 75.6 (-1.1) | 82.7 (-0.8) | 94.5 (-0.6) | 74.8 (-1.6) |
| Self-Verify | 77.3 (+0.6) | 84.1 (+0.6) | 95.3 (+0.2) | 76.8 (+0.4) |
| ProgCo (ours) | **80.4 (+3.7)** | **86.3 (+2.8)** | **96.2 (+1.1)** | **78.6 (+2.2)** |
| ProgCo + Tool | **81.1 (+4.4)** | **86.9 (+3.4)** | **96.8 (+1.7)** | **80.1 (+3.7)** |

### 消融实验

| 配置 | IFEval Prompt-Strict | MATH Acc | 说明 |
|------|---------------------|----------|------|
| ProgCo Full | 80.4 | 78.6 | 完整模型 |
| w/o ProgVe (用NL验证) | 77.8 (-2.6) | 77.1 (-1.5) | 去掉程序化验证，改用自然语言验证 |
| w/o ProgRe (单通道修正) | 78.5 (-1.9) | 77.6 (-1.0) | 去掉双重反思，只修正回答 |
| w/o 迭代 (单轮) | 78.1 (-2.3) | 77.3 (-1.3) | 只进行一轮纠正 |
| 仅 ProgVe (不修正) | 77.9 (-2.5) | 77.0 (-1.6) | 只验证不修正 |

### 关键发现

- ProgVe 贡献最大，将验证从自然语言替换为伪程序带来了约 2.6% 的提升，说明结构化验证是关键
- ProgRe 的双重反思机制额外贡献了约 1.9% 的提升，有效缓解了验证错误导致的误修正
- 传统 Self-Refine 方法在所有任务上均出现性能下降，验证了"不可靠验证反而有害"的论点
- 多轮迭代对最终性能有稳定提升，通常 2-3 轮后收敛
- 结合真实 Python 工具（ProgCo + Tool）在数学任务上额外提升 1.5%，验证了符号工具与伪程序验证的互补性

## 亮点与洞察

- **伪程序验证的巧妙之处**：不需要真正执行代码，而是利用 LLM 的代码理解能力来"模拟执行"——既获得了程序化逻辑的结构性优势，又不依赖外部执行环境。这个设计让框架适用于更广泛的场景
- **双重反思是核心竞争力**：同时怀疑回答和验证程序的设计打破了传统"完全信任验证器"的假设，在验证器不完美的现实场景下更加鲁棒
- **程序化验证的思路可迁移到代码生成任务**：对于代码生成，可以让 LLM 生成测试用例（伪程序）来验证其生成的代码，形成类似的自我纠正闭环

## 局限与展望

- 框架的效果高度依赖 LLM 的代码理解能力，对较弱的模型可能效果不佳
- 多轮迭代增加了推理成本（每轮需要额外的验证和修正调用），在延迟敏感场景下需要权衡
- 论文主要在英文任务上评估，对中文等其他语言的效果未知
- 伪程序的质量完全取决于 LLM 的 prompt following 能力，缺乏形式化保证
- 未来可以探索训练专门的验证程序生成器，或结合形式化验证方法

## 相关工作与启发

- **vs Self-Refine**: Self-Refine 用自然语言做验证和修正，在复杂任务上经常失败甚至退步。ProgCo 通过程序化验证显著提升了验证可靠性
- **vs Self-Consistency**: Self-Consistency 通过采样多条推理路径投票来提升准确性，但不做修正。ProgCo 可以与 Self-Consistency 互补使用
- **vs 代码辅助推理（PAL/PoT）**: PAL 等方法将推理过程转化为代码来执行。ProgCo 不同的是，它将"验证过程"而非"推理过程"程序化，且不要求真正执行代码

## 评分

- 新颖性: ⭐⭐⭐⭐ 将验证过程程序化是一个简洁而有效的创新，但整体框架仍是验证-修正范式的改良
- 实验充分度: ⭐⭐⭐⭐ 覆盖了指令遵循和数学推理两大类任务，消融实验完整，但缺少更多模型的对比
- 写作质量: ⭐⭐⭐⭐ 方法描述清晰，框架图直观
- 价值: ⭐⭐⭐⭐ 提供了一种通用的推理时自我纠正策略，实用性强，可直接应用于现有 LLM

<!-- RELATED:START -->

<div class="related-papers" markdown="1">

## 相关论文

- [\[ACL 2025\] Understanding the Dark Side of LLMs' Intrinsic Self-Correction](understanding_the_dark_side_of_llms_intrinsic_self-correction.md)
- [\[ACL 2025\] Self-Training Elicits Concise Reasoning in Large Language Models](self-training_elicits_concise_reasoning_in_large_language_models.md)
- [\[ACL 2025\] Multi-Prompting Decoder Helps Better Language Understanding](multi-prompting_decoder_helps_better_language_understanding.md)
- [\[ACL 2025\] Conformity in Large Language Models](conformity_in_large_language_models.md)
- [\[ACL 2025\] Classifying Unreliable Narrators with Large Language Models](classifying_unreliable_narrators.md)

</div>

<!-- RELATED:END -->
