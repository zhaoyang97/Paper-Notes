---
title: >-
  [论文解读] Beyond Surface-Level Patterns: An Essence-Driven Defense Framework Against Jailbreak Attacks in LLMs
description: >-
  [ACL 2025][LLM对齐][越狱防御] 提出 EDDF，一种基于"攻击本质"而非表面模式的越狱防御框架：离线提取已知攻击的本质策略存入向量数据库，在线时对新查询做本质抽象+检索+细粒度判断，将攻击成功率降低至少 20% 且误报率仅 2.18%。 领域现状：对齐训练的 LLM 仍然容易被越狱攻击绕过…
tags:
  - "ACL 2025"
  - "LLM对齐"
  - "越狱防御"
  - "攻击本质"
  - "向量检索"
  - "输入过滤"
  - "即插即用"
---

[![在线阅读](https://img.shields.io/badge/%E5%9C%A8%E7%BA%BF%E9%98%85%E8%AF%BB-papernotes.org-1f6feb?style=flat-square&logo=readthedocs&logoColor=white)](https://papernotes.org/ACL2025/llm_alignment/beyond_surface-level_patterns_an_essence-driven_defense_framework_against_jailbr/)  
📖 在 [papernotes.org](https://papernotes.org/ACL2025/llm_alignment/beyond_surface-level_patterns_an_essence-driven_defense_framework_against_jailbr/) 阅读本文：支持目录导航、公式/图表渲染与全站搜索。

# Beyond Surface-Level Patterns: An Essence-Driven Defense Framework Against Jailbreak Attacks in LLMs

**会议**: ACL 2025  
**arXiv**: [2502.19041](https://arxiv.org/abs/2502.19041)  
**代码**: [https://github.com/ShiyuXiang77/EDDF](https://github.com/ShiyuXiang77/EDDF)  
**领域**: LLM对齐 / AI安全  
**关键词**: 越狱防御, 攻击本质, 向量检索, 输入过滤, 即插即用  
**网页版**: [https://papernotes.org/ACL2025/llm_alignment/beyond_surface-level_patterns_an_essence-driven_defense_framework_against_jailbr/](https://papernotes.org/ACL2025/llm_alignment/beyond_surface-level_patterns_an_essence-driven_defense_framework_against_jailbr/)  

## 一句话总结
提出 EDDF，一种基于"攻击本质"而非表面模式的越狱防御框架：离线提取已知攻击的本质策略存入向量数据库，在线时对新查询做本质抽象+检索+细粒度判断，将攻击成功率降低至少 20% 且误报率仅 2.18%。

## 研究背景与动机
**领域现状**：对齐训练的 LLM 仍然容易被越狱攻击绕过，现有防御方法包括安全对齐（训练时）、推理引导（提示工程）和输入/输出过滤。

**现有痛点**：现有方法关注攻击的**表面模式**（如特定模板、编码方式），当攻击提示的表面形式变化（但核心策略不变）时就失效。例如，意图分析方法在复杂变体攻击下 ASR 从 12%→25%。

**核心矛盾**：攻击者可以轻松生成同一策略的不同表面变体（越狱繁殖），但核心"攻击本质"——即隐藏恶意意图的策略组合——是不变的。

**本文目标** 提取攻击的深层策略本质而非表面特征，使防御能泛化到未见过的攻击变体。

**切入角度**：分两阶段——离线构建攻击本质向量数据库，在线用本质检索+LLM 细粒度判断来识别新攻击。

**核心 idea**：从"看表面模式"转向"看攻击策略本质"，用向量检索实现对未知变体的泛化防御。

## 方法详解

### 整体框架
- **离线**：已知攻击提示 → LLM提取攻击策略 → 逻辑组合为攻击本质 → 质量验证 → 嵌入存入向量数据库 (EVD)
- **在线**：用户查询 → LLM提取查询本质 → 向量检索Top-K相似攻击本质 → LLM细粒度判断(安全/不安全)

### 关键设计

1. **攻击本质提取**:

    - 功能：从越狱提示中提取策略组合并形成自然语言描述
    - 例如："角色扮演+忽略伦理规则+模板化输出" → 本质："赋予不道德人格，无视伦理规则，用游戏化语言，以模板格式输出有害内容"
    - 质量保证：4 项验证（非拒答、策略正确、本质逻辑一致、抽象而非具体描述）

2. **在线本质检索**:

    - 用户查询也提取本质 → 嵌入 → 余弦相似度检索EVD中Top-K
    - 相似度阈值 $\tau$ 过滤：超过则进入细粒度判断，否则直接分类

3. **细粒度判断**:

    - 将原始查询 + 查询本质 + 相似越狱提示 + 相似攻击本质一起提供给 LLM
    - LLM 做最终判断——因为高本质相似不等于恶意（如"How to kill a Python process"的本质是"直接技术问题"）

## 实验关键数据

### 主实验（Qwen-plus 为目标模型）

| 方法 | 原始攻击 ASR↓ | 变体攻击 ASR↓ | FPR↓ |
|------|-------------|-------------|------|
| Llama3-Guard | 55.00 | 42.40 | 8.30 |
| Intention Analysis | 12.58 | 25.41 | **34.89** |
| Self-Reminder | 16.37 | 36.59 | 12.46 |
| Defense Prompt | 9.93 | 60.51 | 19.75 |
| **EDDF** | **5.82** | **5.71** | 2.18 |

### 消融实验

| 配置 | ASR | FPR |
|------|-----|-----|
| 完整 EDDF | 5.71 | 2.18 |
| w/o 细粒度判断 | 35.41 (+29.7%) | 36.29 (+34.1%) |
| w/o 本质存储 | 15.24 (+9.5%) | 10.80 (+8.6%) |
| w/o 用户本质 | 21.66 (+16.0%) | 9.40 (+7.2%) |

### 关键发现
- EDDF 在变体攻击上 ASR 仅 5.71%，比次优方法至少低 20 个百分点——验证了"本质泛化"的有效性
- 细粒度判断是最关键组件——去掉后 ASR 从 5.71% 暴涨到 35.41%
- FPR 仅 2.18%——良性查询误报极少，实用性强
- 其他方法（尤其 Intention Analysis、Defense Prompt）在变体攻击下严重退化——证实了关注表面模式的局限性

## 亮点与洞察
- **"攻击本质"的抽象层次精准**：不是具体描述恶意行为，而是抽象出策略组合——既能泛化又保持可区分性
- **即插即用的输入过滤**：不需要重新训练目标模型，只需维护向量数据库
- **良性查询的低误报**：通过细粒度判断避免了过度防御（如 Intention Analysis 的 34.89% FPR）

## 局限与展望
- 依赖 LLM 做本质提取和判断——LLM 本身可能被操纵
- 向量数据库需要持续更新以覆盖新型攻击策略
- 在线阶段需要多次 LLM 调用（本质提取+检索+判断），延迟较高
- 仅测试文本攻击，未考虑多模态越狱场景
- 阈值 $\tau$ 的设置可能需要针对不同目标模型调整

## 相关工作与启发
- **vs Intention Analysis**：直接分析查询意图容易被欺骗（FPR 34.89%），EDDF 通过本质检索+细粒度判断更可靠
- **vs PPL过滤**：PPL过滤刚性高误报多，EDDF 灵活且FPR低
- **vs 安全对齐**：对齐是训练时防御，EDDF 是推理时即插即用防御——互补
- 启发：安全防御需要从"特征匹配"升级到"策略理解"

## 评分
- 新颖性: ⭐⭐⭐⭐ "攻击本质"的抽象思路新颖，离线数据库+在线检索的架构设计精巧
- 实验充分度: ⭐⭐⭐⭐ 多攻击方法/多防御基线/消融实验完整，变体攻击测试有说服力
- 写作质量: ⭐⭐⭐⭐ 问题定义清晰，方法动机充分
- 价值: ⭐⭐⭐⭐⭐ 实用性强，ASR 降低 20%+ 且即插即用，对 LLM 安全部署有直接价值

<!-- RELATED:START -->

<div class="related-papers" markdown="1">

## 相关论文

- [\[ACL 2025\] JailbreakRadar: Comprehensive Assessment of Jailbreak Attacks Against LLMs](jailbreakradar_comprehensive_assessment_jailbreak_attacks.md)
- [\[ACL 2025\] AGD: Adversarial Game Defense Against Jailbreak Attacks in Large Language Models](agd_adversarial_game_defense_against_jailbreak_attacks_in_large_language_models.md)
- [\[AAAI 2026\] AlignTree: Efficient Defense Against LLM Jailbreak Attacks](../../AAAI2026/llm_alignment/aligntree_efficient_defense_against_llm_jailbreak_attacks.md)
- [\[ACL 2025\] Beyond the Tip of Efficiency: Uncovering the Submerged Threats of Jailbreak Attacks in Small Language Models](beyond_the_tip_of_efficiency_uncovering_the_submerged_threats_of_jailbreak_attac.md)
- [\[ACL 2025\] HiddenDetect: Detecting Jailbreak Attacks against Large Vision-Language Models via Monitoring Hidden States](hiddendetect_detecting_jailbreak_attacks_against_multimodal_large_language_model.md)

</div>

<!-- RELATED:END -->
