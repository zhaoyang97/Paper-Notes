---
title: >-
  [论文解读] Building Better: Avoiding Pitfalls in Developing Language Resources when Data is Scarce
description: >-
  [ACL 2025][多语言/翻译][low-resource languages] 通过对 81 名低资源语言 NLP 研究者和标注者的调查，揭示了低资源语言数据构建中的质量问题（数据不自然、文化失当）和伦理问题（标注者劳动被剥削、署名不公），并提出六条改进建议。 领域现状：NLP 社区对低资源语言的兴趣持续增长…
tags:
  - "ACL 2025"
  - "多语言/翻译"
  - "low-resource languages"
  - "data annotation ethics"
  - "participatory research"
  - "language resources"
  - "NLP practices"
---

[![在线阅读](https://img.shields.io/badge/%E5%9C%A8%E7%BA%BF%E9%98%85%E8%AF%BB-papernotes.org-1f6feb?style=flat-square&logo=readthedocs&logoColor=white)](https://papernotes.org/ACL2025/multilingual_mt/building_better_avoiding_pitfalls_in_developing_language_resources_when_data_is_/)  
📖 在 [papernotes.org](https://papernotes.org/ACL2025/multilingual_mt/building_better_avoiding_pitfalls_in_developing_language_resources_when_data_is_/) 阅读本文：支持目录导航、公式/图表渲染与全站搜索。

# Building Better: Avoiding Pitfalls in Developing Language Resources when Data is Scarce

**会议**: ACL 2025  
**arXiv**: [2410.12691](https://arxiv.org/abs/2410.12691)  
**代码**: 无  
**领域**: 其他  
**关键词**: low-resource languages, data annotation ethics, participatory research, language resources, NLP practices  
**网页版**: [https://papernotes.org/ACL2025/multilingual_mt/building_better_avoiding_pitfalls_in_developing_language_resources_when_data_is_/](https://papernotes.org/ACL2025/multilingual_mt/building_better_avoiding_pitfalls_in_developing_language_resources_when_data_is_/)  

## 一句话总结

通过对 81 名低资源语言 NLP 研究者和标注者的调查，揭示了低资源语言数据构建中的质量问题（数据不自然、文化失当）和伦理问题（标注者劳动被剥削、署名不公），并提出六条改进建议。

## 研究背景与动机

**领域现状**：NLP 社区对低资源语言的兴趣持续增长，参与式研究框架（如 Masakhane）涌现。高资源语言已有较完善的数据质量标准和伦理规范（如 Datasheet for Datasets），但这些标准未被一致地延伸到低资源语言场景。

**现有痛点**：低资源语言 NLP 面临独特挑战：(1) 数据稀缺导致研究者倾向使用任何可获取的数据而不审查质量；(2) 常用标注平台（AMT、Prolific）上难以找到特定语言的母语者，研究者转向个人关系或在线社区，但缺乏保护标注者权益的标准；(3) 许多低资源语言是口语而非书面语，文本数据收集有根本困难。

**核心矛盾**：被研究语言的使用者应是 NLP 工具的首要受益者，但实际上他们常被边缘化——沦为免费标注劳力，工具不符合真实需求，数据不反映文化特性。参与式研究本应赋权社区，在缺乏标准时反可能成为新剥削形式。

**本文目标** (1) 实证调查低资源语言 NLP 中的实际问题和不良实践；(2) 基于一手数据提出可操作的改进建议。

**切入角度**：直接向低资源语言 NLP 的"当事人"——研究者、标注者、社区成员——发放问卷，收集亲身经历。

**核心 idea**：通过直接倾听低资源语言工作者的声音，揭示数据质量和劳动伦理的系统性问题并提出改进路径。

## 方法详解

### 整体框架

2024年6-10月通过 X、LinkedIn、Slack、邮件等渠道向 *CL 社区发放问卷，收集 81 份有效回复，涵盖 70+ 种低资源语言。问卷包含四部分：(1) 基本信息（语言、项目类型）；(2) 动机与不足（为什么做低资源 NLP、发现了什么问题）；(3) 劳动认可（是否获报酬、署名）；(4) 参与式研究经历。同时进行定量统计和定性（主题分析）分析。

### 关键设计

1. **多维度问卷设计**:

    - 功能：全方位揭示低资源语言 NLP 的实践问题
    - 核心思路：不仅问技术问题，还问"你的劳动是否被认可""参与式研究是否公平"——伦理与技术并重。允许受访者自行界定何为"低资源语言"，避免定义争议。覆盖非洲、南亚、中东、东欧、东南亚等多区域的 70+ 种语言
    - 设计动机：现有文献多从外部视角讨论，缺乏直接来自参与者的一手数据

2. **定量+定性双路分析**:

    - 功能：数字说明规模，叙事说明本质
    - 核心思路：定量分析：数据稀缺 78%、数据不代表性 58%、工具表现差 54%、与用户需求不匹配 54%；定性分析深挖案例——将所有阿拉伯方言粗暴归为一类、用公司周边产品替代报酬、初级研究者被以"简历加分"为由免费征用
    - 设计动机：统计数据揭示问题普遍性，个案故事揭示问题严重性

3. **六条可操作建议**:

    - 功能：从调查发现直接推导改进路径
    - 核心思路：(1) 以人为中心——让语言使用者参与决策而非仅做标注；(2) 给予公正认可——标注者应获报酬和署名；(3) 谨慎使用术语——避免用殖民视角分类；(4) 设定合理期望——低资源工具不应被要求达到高资源同等性能；(5) 审验数据来源——不因稀缺就放弃质量审查；(6) 声明研究者立场——说明自己与所研究语言的关系
    - 设计动机：每条建议直接对应调查中发现的具体问题

### 损失函数 / 训练策略

本文为调查研究，不涉及模型训练。

## 实验关键数据

### 主实验（调查统计结果）

| 调查维度 | 比例 |
|---------|------|
| 数据稀缺为首要限制 | 78% |
| 数据不代表性/不自然 | 58% |
| 现有工具表现差 | 54% |
| 工具与用户需求不对齐 | 54% |
| 标注质量低 | 25% |
| 数据不实用 | 18% |
| 至少一次未获公正认可 | >67% |

### 受访者动机分析

| 动机 | 比例 |
|------|------|
| 科学兴趣/好奇心 | 81% |
| 构建语言技术 | 72% |
| 现有资源有明显限制 | 60% |
| 为自己的语言构建技术 | 60% |
| 贡献 LLM 研究 | 59% |
| 为尽可能多语言构建技术 | 38% |

### 关键发现

- **参与式研究的两面性**：40% 花费一天到一个月以上做标注的受访者报告了负面经历——劳动未被适当补偿或认可。有初级研究者被以"公司周边产品"代替月薪
- **文化失当是系统性问题**：将所有阿拉伯方言归为一类、用西方框架分析非西方文化、用宗教文本代表日常语言——导致严重的文化错误再现
- **初级研究者是主要受害群体**：被告知"参与社区就是荣誉和简历加分"，实际贡献了大量标注劳动却未获署名
- 60% 受访者做低资源 NLP 是为自己的语言——语言作为"符号资本"对研究者有深层驱动力
- 依赖机器翻译和 LLM 生成合成数据在低资源场景中尤其有害，因为无法有效验证质量
- 多数受访者（>90%）选择留下联系方式，反映了他们急切希望问题被关注

## 亮点与洞察

- **第一手调查数据的说服力强**：与从外部讨论低资源 NLP 伦理的论文不同，直接让参与者发声。"被给公司周边产品代替月薪"比抽象讨论"标注者权益"更有冲击力
- **将伦理与数据质量问题关联**：不公正的标注实践（找非母语者标注、不付报酬导致敷衍）直接损害数据质量——两者不可分割
- **署名建议的可操作性强**：具体列出了标注者可通过哪些贡献获得署名（如运行语言特有的消融实验、选择文化代表性样本、撰写特定章节），而非笼统建议

## 局限与展望

- 81 份回复存在选择偏差——积极参与调查的可能是对问题更敏感的群体
- 未追踪建议的实际采纳情况
- 建议主要面向学术界，对工业界低资源产品开发的适用性需进一步讨论
- 未涉及具体的技术解决方案——如何用更少数据构建更好的工具
- 问卷通过英文平台发放，可能遗漏了不活跃在英文 NLP 社区的低资源语言工作者

## 相关工作与启发

- **vs Joshi et al. (2020)**: 他们从语言覆盖度角度统计了 NLP 各语言的研究状态，本文从参与者体验角度揭示实践层面的问题
- **vs Bird & Yibarbuk (2024)**: 他们聚焦语言学家与社区的参与式合作模式，本文覆盖面更广（工业界+在线社区+学术界）
- **vs Gebru et al. (2021) Datasheet**: Datasheet 提供了数据文档标准，但未专门考虑低资源语言场景下标注者保护的特殊需求。本文可视为低资源版的 Datasheet 伦理补充

## 评分

- 新颖性: ⭐⭐⭐⭐ 首次大规模收集低资源语言 NLP 从业者一手数据，发现了参与式研究剥削等文献未充分讨论的问题
- 实验充分度: ⭐⭐⭐ 81 份回复样本量有限，但质性分析深入
- 写作质量: ⭐⭐⭐⭐⭐ 结构清晰，发现与建议一一对应，立场声明示范性强
- 价值: ⭐⭐⭐⭐ 对低资源语言 NLP 社区有直接实践指导意义

<!-- RELATED:START -->

<div class="related-papers" markdown="1">

## 相关论文

- [\[ACL 2025\] Cross-Lingual Pitfalls: Automatic Probing Cross-Lingual Weakness of Multilingual Large Language Models](crosslingual_pitfalls.md)
- [\[ACL 2025\] Data Quality Issues in Multilingual Speech Datasets: The Need for Sociolinguistic Awareness and Proactive Language Planning](multilingual_speech_data_quality.md)
- [\[ACL 2025\] Less, but Better: Efficient Multilingual Expansion for LLMs via Layer-wise Mixture-of-Experts](less_but_better_efficient_multilingual_expansion.md)
- [\[ACL 2025\] Alleviating Distribution Shift in Synthetic Data for Machine Translation Quality Estimation](alleviating_distribution_shift_in_synthetic_data_for_machine_translation_quality.md)
- [\[ACL 2025\] LACA: Improving Cross-lingual Aspect-Based Sentiment Analysis with LLM Data Augmentation](laca_crosslingual_absa.md)

</div>

<!-- RELATED:END -->
