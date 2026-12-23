---
title: >-
  [论文解读] MIR-Bench: Can Your LLM Recognize Complicated Patterns via Many-Shot In-Context Reasoning?
description: >-
  [NeurIPS 2025][信息检索/RAG][Many-Shot ICL] 提出 MIR-Bench，首个大规模多样化的 many-shot 上下文推理基准，通过从编程题中自动生成输入输出对来测试 LLM 的模式识别能力，发现 LLM 在 many-shot 场景下存在注意力分散导致的性能饱和现象，且转导推理普遍优于归纳推理。
tags:
  - "NeurIPS 2025"
  - "信息检索/RAG"
  - "Many-Shot ICL"
  - "模式识别"
  - "归纳推理"
  - "转导推理"
  - "长上下文评估"
---

[![在线阅读](https://img.shields.io/badge/%E5%9C%A8%E7%BA%BF%E9%98%85%E8%AF%BB-papernotes.org-1f6feb?style=flat-square&logo=readthedocs&logoColor=white)](https://papernotes.org/NeurIPS2025/information_retrieval/mir-bench_can_your_llm_recognize_complicated_patterns_via_many-shot_in-context_r/)  
📖 在 [papernotes.org](https://papernotes.org/NeurIPS2025/information_retrieval/mir-bench_can_your_llm_recognize_complicated_patterns_via_many-shot_in-context_r/) 阅读本文：支持目录导航、公式/图表渲染与全站搜索。

# MIR-Bench: Can Your LLM Recognize Complicated Patterns via Many-Shot In-Context Reasoning?

**会议**: NeurIPS 2025  
**arXiv**: [2502.09933](https://arxiv.org/abs/2502.09933)  
**代码**: [https://github.com/KaiYan289/MIR-Bench](https://github.com/KaiYan289/MIR-Bench)  
**领域**: 信息检索  
**关键词**: Many-Shot ICL, 模式识别, 归纳推理, 转导推理, 长上下文评估  
**网页版**: [https://papernotes.org/NeurIPS2025/information_retrieval/mir-bench_can_your_llm_recognize_complicated_patterns_via_many-shot_in-context_r/](https://papernotes.org/NeurIPS2025/information_retrieval/mir-bench_can_your_llm_recognize_complicated_patterns_via_many-shot_in-context_r/)  

## 一句话总结

提出 MIR-Bench，首个大规模多样化的 many-shot 上下文推理基准，通过从编程题中自动生成输入输出对来测试 LLM 的模式识别能力，发现 LLM 在 many-shot 场景下存在注意力分散导致的性能饱和现象，且转导推理普遍优于归纳推理。

## 研究背景与动机

**领域现状**: 从示例中识别模式并泛化到新实例是通用智能的基础能力，被心理学和AI研究广泛关注。LLM 上下文长度不断扩展（128K→2M甚至无限），催生了 many-shot ICL 新范式——使用数百到数千个示例进行测试时任务学习，无需昂贵的微调。

**现有痛点**: 现有模式识别基准（ARC、WILT、KORBench等）都聚焦 few-shot（通常<10个示例），缺乏对从长上下文中整合大量信息能力的评估。另一方面，many-shot ICL 评测多局限于分类任务，而主流长上下文评测（如 NIAH）只是检索问题，不需要从多条线索中提取复杂模式。两个社区都存在空白。

**核心矛盾**: 某些现实世界问题的底层规则本质上太复杂或模糊，少量示例无法确定（如3个点无法区分圆和二次曲线），但300个示例就能清晰推断。LLM 应该能处理这种长上下文、多示例的推理，然而目前没有合适的基准来衡量这一能力。

**本文目标**: 构建首个大规模、多样化的 many-shot 模式识别推理基准，同时填补模式识别社区缺乏 many-shot 评测和长上下文社区缺乏复杂推理任务这两个空白。

**切入角度**: 利用编程题的解题函数作为底层模式来源——编程题天然具有多样的输入输出类型和难度级别，且解题函数可以自动生成大量输入输出对，避免数据泄漏。

**核心 idea**: 将入门级编程题的解题函数转化为模式识别挑战，让 LLM 仅从大量输入输出对中推断底层函数，构建涵盖6930个问题、支持4到2048个示例的系统化评测。

## 方法详解

### 整体框架

MIR-Bench 的核心任务：给定未知函数 $y=f(x)$ 的 $n$ 个输入输出对 $(x_1,y_1),\ldots,(x_n,y_n)$ 和一个新输入 $x_{\text{new}}$，LLM 需要预测 $y_{\text{new}}=f(x_{\text{new}})$。评估使用精确匹配准确率。

基准构建分为四步流水线：

1. **函数收集**: 从 HumanEval+（164题）、MBPP+（378题）和 APPS（2640道入门题）三个编程基准收集解题函数
2. **输入生成**: 用 GPT-4o-0806 为每个函数生成"数据生成器"代码，执行后产生20000个 shot 和10个测试用例（比直接让LLM生成数据更可扩展、更不易出错）
3. **输出生成**: 将生成的输入与真实函数拼接执行，获取真实输出。过滤浮点输出、低输出多样性和代码错误的问题
4. **Prompt构建**: 自动拼接输入输出对与任务描述，过滤所有模型全零准确率的不可解问题

最终得到：
- **MIR-Extended**: 693个有效函数 × 10个测试用例 = 6930个问题
- **MIR-Core**: 从中选出300个最能从 many-shot 中获益的问题（基于 $D$ 指标）

### 关键设计

#### 数据生成器而非直接生成数据
- **功能**: 让 GPT-4o 写"数据生成器代码"而非直接生成输入数据
- **核心思路**: 先生成代码再执行，可以轻松扩展到20000个 shot，且格式一致
- **设计动机**: 直接让 LLM 生成输入数据不可扩展，容易格式不匹配。代码生成器一次编写、反复运行

#### MIR-Core 筛选机制
- **功能**: 定义 $D$ 指标衡量问题从 many-shot 中获益程度
- **核心思路**: $D = (D_1+D_2)/2$，其中 $D_1$ 比较64/128-shot与16/32-shot的平均准确率差，$D_2$ 比较32/64/128-shot与4/8/16-shot的平均准确率差。使用5个模型的平均值计算
- **设计动机**: 不是所有模式识别问题都需要 many-shot（如简单的加法或绝对值几个示例就够）。需要筛选出真正受益于更多示例的复杂问题

#### 影响 $D$ 的因素分析
- **发现**: 用二次函数拟合归一化后的各因素与 $D$ 的关系，发现：
    - **函数复杂度是主导因素**: 其中 LLM 标注的难度是最强正相关因子
    - **答案多样性和输入复杂度相对不重要**
- **LLM 难度评估的挑战**: LLM 倾向于低估简单底层函数的归纳推理难度。解决方案：多轮对话+自反思框架——先让LLM自己尝试解题，再揭示答案让其基于反思评分

#### 超集保证设计
- **功能**: 确保更多 shot 的测试用例是更少 shot 的超集
- **设计动机**: 避免不同shot数量之间因采样导致的难度波动，保证信息严格递增

### 损失函数 / 训练策略

本文是评估基准而非训练方法。评估策略：
- 使用贪心解码（temperature=0）确保可复现
- 精确匹配准确率作为唯一指标
- 基于规则的答案提取（从LLM回复中提取最终输出）
- 每个函数测试10个用例，每个用例在10个不同 shot 数下评估（4到2048）

## 实验关键数据

### 主实验

**MIR-Extended 上15个模型的表现（693函数 × 10用例 = 6930题）**

| 模型 | 最佳准确率 | 达到最佳的shot数 | 特点 |
|------|-----------|----------------|------|
| o1-mini-0912 | <0.7 | ~256 | 所有模型中最强 |
| o1-preview-0912 | 次于o1-mini | ~256 | 与o1-mini明显领先其他模型 |
| Claude-3.5-Sonnet | ~0.6 | ~128-256 | 第三梯队 |
| GPT-4o-0806 | <0.4 | ~128-256 | 第四梯队 |
| 大多数其他模型 | <0.4 | ≤256 | 性能在256 shot后饱和 |

**MIR-Core 上的额外前沿模型**

| 模型 | 备注 |
|------|------|
| o1-1217 | 更强模型普遍更高，但饱和现象依然存在 |
| o3-mini-high | 强推理模型 |
| DeepSeek-R1 | 长CoT模型，表现不俗 |
| GPT-4.5-Preview | 参与评测 |
| Gemini-2.0 Pro | 参与评测 |

### 消融实验

**重复shot实验：饱和原因分析**

| 设置 | 结果 | 含义 |
|------|------|------|
| 正常 many-shot | 256-512后饱和 | 基线表现 |
| 单shot重复至N | 与正常差距在512前扩大 | LLM确实能从更多信息中获益 |
| 所有shot重复K次 | 与单shot重复类似 | 问题不在信息检索 |
| >512 shot | 差距停止扩大 | 太多信息反而有害 |

**Insight 1**: 饱和不来自信息检索能力不足，而来自聚合过多信息时的注意力分散

**归纳推理 vs. 转导推理**

| 模型 | 有CoT准确率 | 无CoT准确率 | 有CoT比例 |
|------|-----------|-----------|----------|
| Claude-3.5-Sonnet | 0.585 | 0.775 | 98.73% |
| o1-preview-0912 | 0.588 | 0.797 | 56.71% |
| DeepSeek-R1 | 0.298 | 0.757 | 9.69% |
| GPT-4o-0806 | 0.488 | 0.540 | 10.85% |
| o1-mini-0912 | 0.334 | 0.696 | 2.54% |

**Insight 2**: 所有21个模型中，转导推理（无CoT）的准确率一致且显著高于归纳推理（有CoT）

**鲁棒性实验：含错误示例**

| 错误比例 | 表现影响 |
|---------|---------|
| <1/8 | 仅轻微下降 |
| 1/4 | 中等下降 |
| 3/4 | 仍保持一定性能 |
| 是否告知有错误 | 无显著差异 |

**Insight 3**: LLM 对错误示例具有较强鲁棒性

**SolverLearner（先写代码再执行）**

| 模型 | 16-shot | 64-shot | 256-shot | 1024-shot | 趋势 |
|------|---------|---------|----------|-----------|------|
| DeepSeek-R1 | +0.022 | +0.007 | +0.018 | +0.003 | 微弱提升 |
| Claude-3.5-Sonnet | -0.009 | -0.015 | -0.017 | +0.04 | 多数下降 |
| GPT-4o-0806 | +0.012 | -0.033 | -0.029 | +0.004 | 不一致 |
| Gemini-1.5-Pro | -0.029 | -0.055 | -0.067 | -0.04 | 稳定变差 |

**Insight 4**: 先编码再执行范式在 many-shot 下不一定有效，性能提升不随shot数扩展

**RAG实验**

| 方法 | 结果 |
|------|------|
| 嵌入式RAG选择64-shot vs 随机选择64-shot | 无显著差异 |

**Insight**: 嵌入式RAG对 many-shot 模式识别无效

### 关键发现

1. **Many-shot饱和是普遍现象**: 大多数模型在256-512 shot后性能停止增长甚至下降，包括拥有2M上下文的Gemini，说明不是硬限制而是注意力分散问题
2. **转导推理优于归纳推理**: 所有21个模型中，直接预测答案（转导）比先推理再预测（归纳）效果好。CoT确实有助于推理，但它打破了输入输出对之间的结构一致性
3. **对错误示例鲁棒**: LLM在many-shot模式识别中对噪声有很强容忍力
4. **先编码再执行不是银弹**: SolverLearner范式效果因模型而异，且不能利用many-shot的信息增益
5. **RAG无效**: 基于嵌入的检索选择子集对性能无显著帮助
6. **函数复杂度决定是否需要many-shot**: LLM标注的难度是最强预测因子

## 亮点与洞察

- **填补双重空白**: 同时解决模式识别社区缺少 many-shot 评测和长上下文社区缺少复杂推理任务两个问题，定位精准
- **自动化流水线设计精巧**: 用编程题作为函数来源+让LLM写数据生成器代码，实现了无数据泄漏的大规模自动化数据生成，可持续扩展
- **转导优于归纳的深刻洞察**: 提出了CoT打破输入输出结构一致性的假说，并通过"强制无意义文本"实验验证了CoT本身有帮助但结构破坏的代价更大。这对 prompt engineering 有直接指导意义
- **饱和机制的精细拆解**: 通过重复shot实验区分了"信息检索能力不足"和"信息聚合时注意力分散"两个假说，证明是后者
- **全面的探索性实验矩阵**: 一篇论文系统回答了6个独立研究问题（缩放效应、鲁棒性、归纳vs转导、RAG、编码执行、跨域泛化），信息密度极高

## 局限与展望

1. **仅使用入门级编程题**: 尽管作者论证入门题已足够难，但未覆盖更复杂的算法模式（如动态规划），可能遗漏某些推理维度
2. **精确匹配评估过于严格**: 对于数值近似正确或语义等价但格式不同的答案会判错，可能低估模型实际能力
3. **底层函数全部是确定性的**: 现实世界许多模式包含噪声或随机性，基准未覆盖概率性函数的模式识别
4. **输入输出均为文本格式**: 未涉及多模态模式识别（如视觉模式），限制了对VLM的评估
5. **$D$ 指标依赖5个特定模型**: MIR-Core的筛选基于特定模型集的表现差异，可能引入偏差
6. **缺少对最新推理模型的完整评估**: 由于成本限制，o1-1217、o3-mini等模型仅在MIR-Core上评测，未覆盖所有实验

## 相关工作与启发

- **与ARC/ARC-AGI的关系**: ARC是模式识别的标杆但限于few-shot和网格变换。MIR-Bench将模式识别拓展到many-shot和多样化数据类型，是互补而非替代
- **与NIAH等长上下文测试的关系**: NIAH测试检索能力，MIR-Bench测试从大量信息中归纳/转导推理能力，是更高阶的长上下文智能评估
- **与SolverLearner的关系**: 验证了"先编码再执行"在many-shot下不是万能解法，推翻了之前工作过于乐观的结论
- **对ICL理论的启发**: 转导优于归纳的发现与ICL的理论工作（将Transformer视为进行隐式梯度下降）高度一致——保持输入输出格式一致性有助于"隐式回归"
- **对Prompt Engineering的启发**: 在many-shot场景下，保持结构一致性比添加CoT更重要。这一洞察可指导实际应用中的 prompt 设计
- **与RAG社区的关系**: 嵌入式RAG在模式识别任务中失效，可能因为相似输入不一定提供互补的模式信息，暗示需要更智能的示例选择策略

## 评分

- 新颖性: ⭐⭐⭐⭐ — 首个many-shot模式识别基准，填补明确空白；自动化流水线设计巧妙，但核心任务形式（从I/O对推断函数）并非全新
- 实验充分度: ⭐⭐⭐⭐⭐ — 21个模型、6个独立研究问题、充分的消融和控制实验，信息密度极高
- 写作质量: ⭐⭐⭐⭐ — 结构清晰，每个实验都提炼出Insight框，图表丰富；但内容密度大导致部分分析较为压缩
- 价值: ⭐⭐⭐⭐ — 对many-shot ICL社区有直接影响，转导vs归纳的发现有广泛参考价值；但基准的长期影响力取决于社区是否广泛采用

<!-- RELATED:START -->

<div class="related-papers" markdown="1">

## 相关论文

- [\[ACL 2025\] AIR-Bench: Automated Heterogeneous Information Retrieval Benchmark](../../ACL2025/information_retrieval/air-bench_automated_heterogeneous_information_retrieval_benchmark.md)
- [\[ICLR 2026\] Your Language Model Secretly Contains Personality Subnetworks](../../ICLR2026/information_retrieval/your_language_model_secretly_contains_personality_subnetworks.md)
- [\[CVPR 2025\] EZSR: Event-based Zero-Shot Recognition](../../CVPR2025/information_retrieval/ezsr_event-based_zero-shot_recognition.md)
- [\[ICML 2026\] How can embedding models bind concepts?](../../ICML2026/information_retrieval/how_can_embedding_models_bind_concepts.md)
- [\[ACL 2025\] HELIOS: Harmonizing Early Fusion, Late Fusion, and LLM Reasoning for Multi-Granular Table-Text Retrieval](../../ACL2025/information_retrieval/helios_harmonizing_early_fusion_late_fusion_and_llm_reasoning_for_multi-granular.md)

</div>

<!-- RELATED:END -->
