---
title: >-
  [论文解读] LazyReview: A Dataset for Uncovering Lazy Thinking in NLP Peer Reviews
description: >-
  [ACL 2025][LLM 其他][同行评审质量] 构建了首个包含 500 条专家标注 + 1276 条银标注的 NLP 同行评审"懒惰思维"细粒度分类数据集 LazyReview，通过三轮迭代标注协议和正例增强将标注一致性翻倍，并证明在该数据集上指令微调 LLM 可将检测性能提升 10-20 个百分点，最终的控制实验表明懒惰思维反馈能显著改善评审质量。
tags:
  - "ACL 2025"
  - "LLM 其他"
  - "同行评审质量"
  - "懒惰思维"
  - "启发式偏误"
  - "指令微调"
  - "数据集构建"
---

[![在线阅读](https://img.shields.io/badge/%E5%9C%A8%E7%BA%BF%E9%98%85%E8%AF%BB-papernotes.org-1f6feb?style=flat-square&logo=readthedocs&logoColor=white)](https://papernotes.org/ACL2025/llm_nlp/lazyreview_peer_review/)  
📖 在 [papernotes.org](https://papernotes.org/ACL2025/llm_nlp/lazyreview_peer_review/) 阅读本文：支持目录导航、公式/图表渲染与全站搜索。

# LazyReview: A Dataset for Uncovering Lazy Thinking in NLP Peer Reviews

**会议**: ACL 2025  
**arXiv**: [2504.11042](https://arxiv.org/abs/2504.11042)  
**代码**: [UKPLab/acl2025-lazy-review](https://github.com/UKPLab/acl2025-lazy-review)  
**领域**: LLM/NLP  
**关键词**: 同行评审质量, 懒惰思维, 启发式偏误, 指令微调, 数据集构建  
**网页版**: [https://papernotes.org/ACL2025/llm_nlp/lazyreview_peer_review/](https://papernotes.org/ACL2025/llm_nlp/lazyreview_peer_review/)  

## 一句话总结

构建了首个包含 500 条专家标注 + 1276 条银标注的 NLP 同行评审"懒惰思维"细粒度分类数据集 LazyReview，通过三轮迭代标注协议和正例增强将标注一致性翻倍，并证明在该数据集上指令微调 LLM 可将检测性能提升 10-20 个百分点，最终的控制实验表明懒惰思维反馈能显著改善评审质量。

## 研究背景与动机

**领域现状**：同行评审是学术出版质量控制的基石。随着 NLP 领域投稿量的爆炸式增长（ACL/EMNLP/NAACL 等顶会投稿量逐年创新高），审稿人面临越来越大的评审负担。ACL Rolling Review (ARR) 在 2021 年起草了关于评审中"懒惰思维"启发式的指南，列出了 14 种常见的偏误类型。

**现有痛点**：尽管指南存在，但 ACL 2023 的主席报告指出，懒惰思维仍然是作者投诉中排名最高的问题之一（占 24.3%）。目前没有专门的数据集和自动化工具来检测这些启发式，研究者也缺乏定量理解评审中懒惰思维分布和严重程度的手段。

**核心矛盾**：评审指南以文字形式描述了什么是懒惰思维，但这些描述本身存在歧义（首轮人工标注 Cohen's κ 仅 0.31），既让人类标注者难以准确分类，也让 LLM 在零样本设定下表现不佳。缺乏高质量标注数据成为自动化检测的最大瓶颈。

**本文目标** (1) 如何构建一个标注一致性足够高的懒惰思维检测数据集？(2) LLM 能否自动检测评审中的懒惰思维？(3) 懒惰思维反馈对评审质量提升有多大帮助？

**切入角度**：作者从认知心理学中的启发式偏误理论出发，将评审中的懒惰思维视为信息过载和时间压力下的认知捷径。通过迭代改进标注指南（合并 ARR + EMNLP 指南 + 正例增强）来克服标注歧义，然后用指令微调弥补 LLM 的零样本不足。

**核心 idea**：通过三轮迭代标注协议构建高质量懒惰思维数据集，再用指令微调让 LLM 学会检测评审中的认知偏误。

## 方法详解

### 整体框架

整个工作分为四个阶段：(1) 数据收集与标注——从 NLPeer 数据集的 ARR-22 评审中提取评审片段，经过三轮迭代标注得到 500 条专家标注数据；(2) 零样本/少样本评估——测试 7 款开源 LLM 在不同标注轮次指南下的检测能力；(3) 指令微调——结合 LazyReview + Tülu + SciRIFF 等数据源对 LLM 进行 LoRA 微调；(4) 控制实验——验证懒惰思维标注反馈对提升评审质量的有效性。

### 关键设计

1. **三轮迭代标注协议**:

    - 功能：从 ARR-22 的 684 篇评审中提取"弱点"部分的评审片段，先用 GPT-4 预筛选候选段落（precision 0.74, recall 1.00），然后由 NLP 博士生进行三轮标注
    - 核心思路：Round 1 仅使用 ARR 原始指南（κ=0.31）→ Round 2 融合 EMNLP 2020 指南扩展类别描述和名称（κ=0.38）→ Round 3 加入正例示范（κ=0.52）。正例选取策略经过对比实验，最终用"随机最短片段"方法（κ=0.86 的例子选择一致性），每个类别提供一个典型标注样例
    - 设计动机：初始指南歧义导致标注者难以区分细粒度类别。通过逐步丰富指南（扩展描述 + 正例）来降低认知负担，新一批标注者的验证实验（κ: 0.32→0.36→0.48）证实了指南质量的逐步提升

2. **双粒度任务建模**:

    - 功能：将懒惰思维检测分为粗粒度（二分类：是否存在懒惰思维）和细粒度（18 类多分类），并分别评估
    - 核心思路：每个模型在两种输入类型下测试——仅目标片段 (T) 和评审全文 + 目标片段 (RT)。零样本实验发现单用目标片段效果反而更好（长输入引入虚假相关），粗粒度分类显著优于细粒度
    - 设计动机：分离粗细粒度让系统既可以作为简单的懒惰思维筛查器（粗粒度），也可以提供具体类别信息帮助作者和 AC 理解问题（细粒度）

3. **混合数据指令微调**:

    - 功能：用 LoRA 对 7 款 LLM 进行指令微调，探索不同数据混合配方的效果
    - 核心思路：从 LazyReview（700 训练样本）、Tülu V2（通用指令数据 326K）、SciRIFF（科学任务数据 154K）中各取 700 条构建四种 Mix。3 折交叉验证寻找最优配方，输入类型配比 T:RT = 0.3:0.7。最终 Qwen 在细粒度分类上表现最佳（59.4% 准确率），SciTülu 在粗粒度上最强（91.2%）
    - 设计动机：仅用 LazyReview 数据量太小，混入通用(Tülu)和科学领域(SciRIFF)指令数据可增强模型的指令遵循和领域理解能力，但全混合并不总是最优（存在负迁移问题）

### 损失函数 / 训练策略

使用 LoRA 进行参数高效微调，基于 open-instruct 框架，温度设为 0 以保证预测一致性，输出限制 30 tokens。训练在 A100 80GB GPU 上完成，单次实验不超过 36 小时。通过 3 折交叉验证在验证集上确定最优数据混合比例后，在完整训练集上重新训练并在独立测试集上评估。

## 实验关键数据

### 主实验：指令微调前后性能对比（细粒度分类，String Accuracy）

| 模型 | 零样本最佳 | 指令微调后 | 提升 |
|------|-----------|-----------|------|
| LLaMa 7B | 22.2 | 44.7 | +22.5 |
| LLaMa 13B | 26.7 | 50.5 | +23.8 |
| Gemma 7B | 26.7 | 38.8 | +12.1 |
| Mistral 7B | 30.0 | 42.4 | +12.4 |
| Qwen 7B | 31.1 | **59.4** | +28.3 |
| Yi-1.5 6B | 37.6 | 47.9 | +10.3 |
| SciTülu 7B | 25.3 | 54.3 | +29.0 |

### 消融实验：数据混合策略对比（3折CV平均，细粒度 S.A.）

| 数据配方 | Qwen | SciTülu | LLaMa | 说明 |
|----------|------|---------|-------|------|
| No Mix (仅LazyReview) | 42.1 | 38.5 | 36.2 | 基线配方 |
| SciRIFF Mix | 44.2 | **45.7** | **43.8** | 科学领域数据有帮助 |
| Tülu Mix | **45.5** | 41.2 | 39.8 | 通用指令有助 Qwen |
| Full Mix | 43.8 | 42.6 | 40.1 | 存在负迁移 |

### 关键发现

- **Qwen 在细粒度分类上领先**，作者推测与其多语言预训练数据（2.4T tokens）和高质量数据过滤有关
- **SciTülu 在粗粒度分类上最强**（91.2%），受益于 SciRIFF 科学任务预训练
- **正例增强效果显著**：ICL 方式加入 1 个静态正例，粗粒度准确率可提升 20+ 个百分点（Gemma: 50.4→75.6, SciTülu: 58.3→88.8）
- **全数据混合并非最优**：Full Mix 有时候比 SciRIFF Mix 或 Tülu Mix 差，存在负迁移现象
- **控制实验证明**：使用懒惰思维标注反馈修改的评审，在全面性、证据性和指南一致性上分别达到 85%、85%、90% 的胜率（vs 原始评审），Bradley-Terry 模型计算的胜率为 95.6%

## 亮点与洞察

- **迭代标注协议设计精巧**：不是简单地一次定义指南就开始大规模标注，而是通过三轮小批量标注（每轮 50 条）迭代改进指南，用 Cohen's κ 量化指南质量，直到达到可接受水平再扩大标注。这种方法对任何高主观性标注任务都有参考价值
- **正例比扩展描述更有效**：Round 2→3 的提升主要来自加入正例（κ 从 0.38→0.52），而 Round 1→2 仅扩展文字描述提升有限（0.31→0.38）。这和 ICL 中"格式比内容更重要"的发现一致
- **评估方法兼顾上下界**：设计了 String Matching（严格/低估）+ GPT-based（宽松/高估）两种评估器，避免单一指标的偏差。这种双评估策略可迁移到其他开放式生成任务的评估中

## 局限与展望

- **领域局限**：数据集仅覆盖 ARR-22 的 NLP 评审，14 种懒惰思维类别也是 NLP 社区特有的定义，不能直接应用到 ICLR/NeurIPS 等其他 venue（它们有不同的评审规范和偏误模式）
- **时间窗口局限**：所有评审数据来自 2022 年前（LLM 大规模应用之前），未涉及 LLM 生成评审中的懒惰思维检测——这是一个日渐重要的方向
- **仅关注 Weakness 章节**：懒惰思维也可能出现在 Summary、Strengths、Comments 等章节中，以及 author-reviewer discussion 的后续交互中
- **模型规模偏小**：实验仅用 6-13B 参数的模型，未测试 70B+ 或闭源模型（GPT-4、Claude），零样本性能的天花板可能被低估
- **银标注质量存疑**：1276 条银标注来自 Qwen 指令微调模型的预测，其细粒度准确率约 59%，意味着约 40% 的银标注可能有误

## 相关工作与启发

- **vs ReviewAdvisor (Yuan et al., 2022)**: ReviewAdvisor 关注评审的全面性和建设性的自动评估，但不针对具体的认知偏误类别。LazyReview 更聚焦于可操作的细粒度问题类型，两者互补——可以先用 LazyReview 筛出有问题的评审片段，再用全面性指标整体评分
- **vs DISAPERE (Kennard et al., 2022)**: DISAPERE 标注的是评审的话语结构（论述结构），LazyReview 标注的是认知偏误类型，两个维度正交。结合使用可以同时分析评审"怎么说"和"说得对不对"
- **vs LLM-as-Reviewer (Du et al., 2024; Zhou et al., 2024)**: 这些工作让 LLM 直接写评审，LazyReview 则是用 LLM 检测人类/AI 评审中的质量问题。LazyReview 数据集可以作为评审质量检测模块，嵌入到任何自动评审系统的后处理流程中
- 读完的启发：懒惰思维检测框架可以推广到其他"专家判断"场景（如代码审查、医疗诊断意见等），核心都是检测"基于启发式而非证据的快速判断"

## 评分

- 新颖性: ⭐⭐⭐⭐ 首个懒惰思维细粒度标注数据集，问题定义有价值，但技术方法（ICL + 指令微调）较常规
- 实验充分度: ⭐⭐⭐⭐⭐ 7 个模型 × 3 轮指南 × 多种 ICL 策略 × 数据混合消融 + 控制实验 + Bradley-Terry 排名，实验设计非常扎实
- 写作质量: ⭐⭐⭐⭐ 结构清晰，三轮迭代的叙事逻辑好，但表格和数字较多，部分地方略显冗长
- 价值: ⭐⭐⭐⭐ 对改善 NLP 社区评审实践有直接意义，数据集和增强指南可直接被 ARR 采用，但受限于 NLP 领域

<!-- RELATED:START -->

<div class="related-papers" markdown="1">

## 相关论文

- [\[ACL 2025\] Unveiling Dual Quality in Product Reviews: An NLP-Based Approach](unveiling_dual_quality_in_product_reviews_an_nlp-based_approach.md)
- [\[ACL 2025\] The Nature of NLP: Analyzing Contributions in NLP Papers](the_nature_of_nlp_analyzing_contributions_in_nlp_papers.md)
- [\[ACL 2025\] Attribution Methods in NLP: Navigating a Fragmented Landscape](attribution_methods_in_nlp_navigating_a_fragmented_landscape.md)
- [\[ACL 2025\] Veracity Bias and Beyond: Uncovering LLMs' Hidden Beliefs in Problem-Solving Reasoning](veracity_bias_llm_hidden_beliefs.md)
- [\[ACL 2025\] A Modular Dataset to Demonstrate LLM Abstraction Capability](a_modular_dataset_to_demonstrate_llm_abstraction_capability.md)

</div>

<!-- RELATED:END -->
