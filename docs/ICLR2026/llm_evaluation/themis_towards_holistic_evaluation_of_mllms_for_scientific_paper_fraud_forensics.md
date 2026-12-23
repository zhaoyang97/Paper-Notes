---
title: >-
  [论文解读] THEMIS: Towards Holistic Evaluation of MLLMs for Scientific Paper Fraud Forensics
description: >-
  [ICLR 2026][LLM评测][MLLM 评测] THEMIS 构建了一个面向「学术论文图像造假取证」的多任务基准（4054 道题、5 类造假手法、16 种细粒度篡改操作、7 个真实学术场景），把造假类型映射到 5 种专家级视觉推理能力，对 16 个主流 MLLM 做体检，发现连最强的 GPT-5 综合分也只有 56.15%，揭示当前模型在复杂真实场景下「鉴伪」能力的系统性短板。
tags:
  - "ICLR 2026"
  - "LLM评测"
  - "MLLM 评测"
  - "图像鉴伪"
  - "学术造假"
  - "视觉推理"
  - "多任务基准"
---

[![在线阅读](https://img.shields.io/badge/%E5%9C%A8%E7%BA%BF%E9%98%85%E8%AF%BB-papernotes.org-1f6feb?style=flat-square&logo=readthedocs&logoColor=white)](https://papernotes.org/ICLR2026/llm_evaluation/themis_towards_holistic_evaluation_of_mllms_for_scientific_paper_fraud_forensics/)  
📖 在 [papernotes.org](https://papernotes.org/ICLR2026/llm_evaluation/themis_towards_holistic_evaluation_of_mllms_for_scientific_paper_fraud_forensics/) 阅读本文：支持目录导航、公式/图表渲染与全站搜索。

# THEMIS: Towards Holistic Evaluation of MLLMs for Scientific Paper Fraud Forensics

**会议**: ICLR 2026  
**OpenReview**: [https://openreview.net/forum?id=y3UkklvoW9](https://openreview.net/forum?id=y3UkklvoW9)  
**代码**: https://github.com/BUPT-Reasoning-Lab/THEMIS （含项目页与 HuggingFace 数据集）  
**领域**: 多模态VLM评测 / 学术造假取证 / 视觉鉴伪基准  
**关键词**: MLLM 评测, 图像鉴伪, 学术造假, 视觉推理, 多任务基准  
**网页版**: [https://papernotes.org/ICLR2026/llm_evaluation/themis_towards_holistic_evaluation_of_mllms_for_scientific_paper_fraud_forensics/](https://papernotes.org/ICLR2026/llm_evaluation/themis_towards_holistic_evaluation_of_mllms_for_scientific_paper_fraud_forensics/)  

## 一句话总结
THEMIS 构建了一个面向「学术论文图像造假取证」的多任务基准（4054 道题、5 类造假手法、16 种细粒度篡改操作、7 个真实学术场景），把造假类型映射到 5 种专家级视觉推理能力，对 16 个主流 MLLM 做体检，发现连最强的 GPT-5 综合分也只有 56.15%，揭示当前模型在复杂真实场景下「鉴伪」能力的系统性短板。

## 研究背景与动机
**领域现状**：多模态大模型（MLLM）已经从基础感知（识别、定位、描述）走向复杂推理，现有评测多停留在数学、图表分析等「知识密集」任务上，刷分一路看涨。

**现有痛点**：作者指出这些高分有「水分」——很多多模态题目其实可以把图像信息**无损翻译成文字**，再靠底层 LLM 的强文本推理解决，视觉本身并没被真正考核。于是「模型到底有没有专家级的视觉理解」这个问题被现有 benchmark 掩盖了。同时已有的鉴伪 benchmark 各有硬伤：FakeBench / DiffuSyn / SHIELD 覆盖的造假类型太窄；MFC-Bench / MMFakeBench 只做二分类和识别、粒度粗；Forensics-Bench 几乎全是合成数据、缺真实案例。

**核心矛盾**：要逼出 MLLM 的「内在视觉能力」，必须找一个图像证据**无法被文字无损替代**的边界任务——而学术图像造假取证恰好满足：它既要像素级的异常感知（拼接缝、复制痕迹、生成纹理），又要对科学语境和逻辑一致性的理解，文字描述根本兜不住。

**本文目标**：造一个贴近真实学术造假复杂度的多任务基准，能(1)覆盖真实退稿案例的复杂场景、(2)细粒度区分多种造假手法、(3)把造假类型拆解到可诊断的多维能力上。

**切入角度**：以「论文图像造假」作为压力测试的边界场景，把退稿数据库里的真实造假案例 + 高保真合成数据结合，并设计一套「造假类型 → 核心推理能力」的映射，让评测不只给一个总分，而是能指出每个模型「强在哪、弱在哪」。

**核心 idea**：用真实退稿案例锚定难度、用 16 种可控篡改操作堆叠出高复杂度合成数据，再把造假手法映射到 5 种专家级视觉推理能力，做成一个既真实又可细粒度诊断的鉴伪基准。

## 方法详解

### 整体框架
THEMIS 不是一个新模型，而是一套**评测基准 + 数据构造管线 + 能力诊断体系**。它围绕三根支柱组织：(1) 真实场景与复杂度——4054 道题覆盖 7 类学术场景（显微图、医学影像、染色切片、图表、物理实物等），其中 60.47% 是复杂纹理图像，篡改更难被发现；(2) 造假类型多样性与粒度——系统覆盖 5 大造假手法（拼接 Splicing、复制移动 Copy-Move、AI 生成、重复使用 Duplication、图文不一致 Text–Image Inconsistency），下挂 16 种细粒度篡改操作，每个样本平均叠加 2.08 个操作；(3) 多维能力评测——把造假手法映射到 5 种核心视觉取证能力。

整条数据流是「采集解析 → 造假生成与质控 → 任务设计 → 模型评测」：先从 Retraction Watch / PubPeer 收真实退稿案例、从 PubMed Central 收高质量论文做合成素材，用 YOLOv7 把整图切成「panel（有独立语义的子图单元）」；再针对 5 类造假手法各自跑一条生成管线造出篡改样本并经 16 位专家 + GPT-4o mini 质控；最后把样本组织成 3 个核心任务，用对应指标评测 16 个 MLLM 并做能力归因。

### 关键设计

**1. 真实退稿锚定 + 高保真合成的双源数据：让难度对齐真实造假，又能规模化可控**

纯真实案例数量少、标注难，纯合成数据又往往「太假」、骗不过人也骗不过模型，难度失真。THEMIS 走双源路线：真实侧从 1432 篇退稿论文里严格筛出 41 篇高质量手稿、由专家抽取 194 个真实「造假 panel」，构成 152 个真实取证案例的金标准；合成侧从 5253 篇论文里选出 879 篇优质源、切出 41422 个高分辨率 panel，并专门为跨模态任务挑了 150 组 `(图, caption, 相关句)` 三元组。关键在于实验后续验证了合成数据的「欺骗性」与真实数据相当——在复合操作识别任务上合成数据甚至比真实数据更难，只有拼接（Splicing）子任务真实数据更难（因为真实拼接更精细微妙），这说明这套合成管线没有把难度做塌。

**2. 五类造假手法 × 16 种细粒度篡改操作：用可控叠加把「难度」拧到专家级**

THEMIS 没有停留在「有没有造假」的二分类，而是为 5 类手法各设计了一条带细粒度操作的生成管线。Splicing 用前景/背景重组 + 双向拼接 + 边界融合保证视觉连贯；Copy-Move 用 SAM 自动抠图 + 自适应网格定位，把对象复制平移到同一 panel 内；AI-Generated 分两路——用 Flux 做整图推断伪造（Image Inference Forgery），用 Stable Diffusion / GPT-Image-1 等做局部定向编辑（Targeted Region Editing）；Duplication 分全局重复（直接复用或几何/参数变换后复用）和局部重复（裁剪—变换—重拼成尺寸一致的重复对）；Text–Image Inconsistency 则改 caption 或相关句，做数值不一致和趋势不一致（把趋势词换成反义词）。每个样本平均叠加 2.08 个操作，正是这种**复合篡改**把任务难度推到专家级——实验里 GPT-5 在 Duplication 识别上，随着叠加操作从 1 个增到 3 个，F1 从 38% 暴跌到 17%。

**3. 造假类型 → 5 种核心推理能力的原则性映射：把总分拆成可诊断的能力画像**

这是 THEMIS 区别于「只给一个准确率」的旧基准的关键。作者把 5 类造假手法映射到 5 种专家级视觉取证能力：**专家知识利用**（Expert Knowledge Utilization，能否调用领域先验给篡改定性）、**视觉识别**（Visual Recognition，能否在复杂纹理里准确感知）、**空间推理**（Spatial Reasoning，理解组件间位置/结构关系）、**区域定位**（Region Localization，在子图级精确指出被篡改区域）、**比较推理**（Comparative Reasoning，跨图或图文证据对比）。每道题在能力维度上有主次权重（图 4 用条形标出主考能力）。这套映射让评测能输出「能力画像」而非单一分数——例如 GPT-5 在视觉识别上 53.50%、但区域定位只有 24.14%，一眼看出其能力高度不均衡。

**4. 三大任务 + 配套指标 + 平衡鲁棒指数（BRI）：按任务性质选度量，再惩罚偏科**

基于上述造假手法，THEMIS 设计 3 个核心任务并各配恰当指标：**任务 1 单模式伪造识别与定位（SMF-IL）** 对应 Splicing / Copy-Move / AI-Generated，模型要在「无造假 / 不确定 / 三类伪造」中判别，并对伪造区域做块级定位，识别用准确率 ACC、定位用 IoU；**任务 2 复合篡改操作识别（CMO-I）** 对应 Duplication，要从「直接复用 / 缩放 / 旋转 / 翻转 / 参数修改 / 无重复 / 不确定」7 类里多选，因允许多选故用集合化 F1（Set-based F1）；**任务 3 跨模态不一致识别与定位（CMI-IL）** 对应图文不一致，要判断数值/趋势不一致并把出问题的最小句子单元定位出来、给出修正，识别用 ACC、定位用文本级 F1。在此之上，作者引入**平衡鲁棒指数 BRI**（Balanced Robustness Index）：对各任务的平均表现按方差做惩罚，方差越大（越偏科）总分被压得越低，从而把「样样稀松但不偏科」和「单项高分其余拉胯」区分开（⚠️ BRI 的完整数学形式与敏感性分析在原文附录 B.3，正文未给闭式公式，以原文为准）。

## 实验关键数据

### 主实验
在 16 个主流 MLLM（9 个闭源 + 7 个开源）上跑合成数据，按 5 类造假手法报告识别分（Id Score）和定位分（Loc Score），并汇总为 BRI。最强模型 GPT-5 的 BRI 也只有 56.15%，说明基准整体很「硬」。

| 模型 | SMF 识别 Avg | SMF 定位 Avg | DUP 识别 | TII 识别 | TII 定位 | BRI |
|------|------|------|------|------|------|------|
| GPT-5 | 53.50 | 24.14 | 33.32 | 60.67 | 27.44 | **56.15** |
| OpenAI o4-mini-high | 51.68 | 20.00 | 30.34 | 66.33 | 32.22 | 52.34 |
| Qwen-VL-Max | 51.07 | 41.42 | 23.33 | 56.00 | 15.36 | 49.83 |
| Gemini 2.5 Flash | 55.47 | 47.52 | 24.96 | 36.33 | 28.24 | 44.70 |
| Qwen2.5-VL-72B（开源最佳） | 54.91 | 47.46 | 16.75 | 61.33 | 12.32 | 47.16 |

几个核心发现：(1) **整体能力受限**——SOTA 也只到 56.15%，开源 Qwen2.5-VL-72B 达 47.16%、与多个闭源模型同档，显示开源架构有竞争力；(2) **模型普遍偏科**——多数模型在一两个子任务强、其余明显塌，缺乏整合性的鉴伪能力；(3) **定位远难于识别**——从识别切到定位时所有模型都掉，GPT-5 掉 55%、o4-mini-high 掉 61%，而 Gemini 2.5 Flash 只掉 14%，空间感知相对更强；(4) **跨模态细粒度对齐弱**——模型在图文不一致的判断准确率不低，却难把判断落到具体文本片段上，疑似过度依赖全局语义关联、缺乏局部跨模态映射。

### 真实案例与扰动/提示策略分析
在 152 个真实退稿案例上单独评测（表 3），Qwen2.5-VL-72B 的 SMF-IL 识别分最高（50.00），GPT-5 为 43.64；CMO-I 上 Gemini 2.5 Flash 最高（49.58）。结合多组分析（图 5），关键发现：

| 分析维度 | 关键现象 |
|------|------|
| 复合篡改鲁棒性 | GPT-5 在 Duplication 上随叠加操作 1→3，F1 从 38% → 17% |
| 输入扰动鲁棒性 | 高斯模糊掉点最狠，JPEG 压缩、缩放也掉点 |
| 边缘感知 | Copy-Move 普遍优于 Splicing（前者可同时用边缘异常+区域相似，后者主要靠边界线索） |
| 变换敏感性 | 直接复用尚可，几何/外观变换后明显退化，说明空间推理弱 |
| CoT 提示 | 一致涨点，且弱模型（Llama 4 Maverick）受益比强模型 GPT-5 更大 |
| Few-shot 提示 | 收益不稳，部分子任务反而掉（疑似被示例局部模式带偏，泛化受限） |

### 关键发现
- **定位是普遍短板**：识别→定位的断崖式下跌（GPT-5 掉 55%）说明 MLLM「能看出有假但说不清在哪」，区域级取证能力远未达标。
- **复合操作是放大器**：叠加篡改让最强模型 F1 腰斩，暴露模型对「组合变换」缺乏稳健推理。
- **错误归因落到能力维度**：对 GPT-5 的 100 个失败案例做归因——专家知识利用 43/100、视觉识别 37/100、区域定位 25/100、比较推理 21/100、空间推理 19/100（一个案例可多重缺陷），最大瓶颈是「调不动领域先验」。

## 亮点与洞察
- **选对了「无法被文字无损替代」的边界任务**：用论文图像造假取证当压力测试场景，巧妙绕开了「图像可翻译成文字、实则考的是 LLM 文本推理」这一现有多模态评测的通病，逼出 MLLM 真正的内在视觉能力。
- **真实退稿 + 可控合成的双源策略**：既保证难度贴近真实造假，又能规模化、可控地堆叠细粒度操作；并用实验证明合成数据「欺骗性」与真实相当，这个自证很关键，否则合成基准容易被质疑「太假」。
- **造假类型→能力的映射 + BRI 惩罚偏科**：把单一总分升级成可诊断的能力画像，再用 BRI 压制「靠单项刷分」，这套诊断思路可迁移到其他多维评测基准——凡是「样样要会、不能偏科」的任务都适用。
- **可复现性高**：代码、数据、评测脚本全开源（GitHub + HuggingFace），16 位专家 + 200 小时质控、剔除约 20% 低质样本，工程量扎实。

## 局限与展望
- **只评测、不提供解法**：THEMIS 诊断出 MLLM 鉴伪能力的短板，但没有给出改进模型的方法（如何提升区域定位、复合篡改鲁棒性仍是开放问题）。
- **合成数据依赖特定生成器**：AI-Generated 子集依赖 Flux / Stable Diffusion / GPT-Image-1 等当下模型，生成器迭代后「合成造假」的分布会漂移，基准需要持续更新维护。
- **真实案例规模偏小**：152 个真实案例相对 4054 题占比不高，真实场景的覆盖广度仍受退稿数据可得性限制。
- **BRI 等自定义指标需看附录**：BRI 的方差惩罚力度、敏感性都依赖附录 B.3 的具体形式，正文未给闭式公式，使用前需核对原文，避免误用。
- **改进思路**：可引入「鉴伪专用」的训练数据或工具增强（如先验知识检索、区域提议模块）来针对性补齐定位/复合篡改短板；也可把 THEMIS 做成动态基准，随生成模型迭代刷新造假样本。

## 相关工作与启发
- **vs Forensics-Bench**：同样做图像取证基准、覆盖 5 类造假，但 Forensics-Bench 几乎全合成、忽略真实案例，难度与真实场景脱节；THEMIS 引入 152 个真实退稿案例锚定难度，并用细粒度操作叠加提高复杂度。
- **vs MFC-Bench / MMFakeBench**：它们主打二分类与识别、粒度粗、缺多维诊断；THEMIS 把造假手法映射到 5 种推理能力，输出能力画像而非单一分数。
- **vs FakeBench / DiffuSyn / SHIELD**：覆盖的造假类型窄（多为单一或少数手法）；THEMIS 系统覆盖 5 大手法 + 16 种细粒度操作。
- **vs 传统图像取证基准（CIMD / GIM）**：它们为特定检测任务建立了严格标准，但面向专用检测器、不适合评测 MLLM 的整体推理能力；THEMIS 专为 MLLM 的「识别+定位+跨模态」整体取证推理设计任务与指标。

## 评分
- 新颖性: ⭐⭐⭐⭐⭐ 选题切中现有多模态评测「视觉被文字替代」的盲点，造假类型→能力映射 + 双源数据是扎实创新
- 实验充分度: ⭐⭐⭐⭐⭐ 16 个 MLLM、3 大任务、真实/合成对比、扰动/提示策略/错误归因多角度分析
- 写作质量: ⭐⭐⭐⭐ 结构清晰、图表完备，部分指标（BRI）细节下放附录，正文略需对照原文
- 价值: ⭐⭐⭐⭐⭐ 为「AI 治理 AI」的学术诚信防护提供首个综合基准，开源完整、可直接用于后续研究

<!-- RELATED:START -->

<div class="related-papers" markdown="1">

## 相关论文

- [\[ICLR 2026\] Holistic Agent Leaderboard: The Missing Infrastructure for AI Agent Evaluation](holistic_agent_leaderboard_the_missing_infrastructure_for_ai_agent_evaluation.md)
- [\[ACL 2026\] Reward Modeling for Scientific Writing Evaluation](../../ACL2026/llm_evaluation/reward_modeling_for_scientific_writing_evaluation.md)
- [\[ICLR 2026\] NAIPv2: Debiased Pairwise Learning for Efficient Paper Quality Estimation](naipv2_debiased_pairwise_learning_for_efficient_paper_quality_estimation.md)
- [\[ACL 2026\] HoWToBench: Holistic Evaluation for LLM's Capability in Human-level Writing using Tree of Writing](../../ACL2026/llm_evaluation/howtobench_holistic_evaluation_for_llms_capability_in_human-level_writing_using_.md)
- [\[ACL 2026\] SciCustom: A Framework for Custom Evaluation of Scientific Capabilities in Large Language Models](../../ACL2026/llm_evaluation/scicustom_a_framework_for_custom_evaluation_of_scientific_capabilities_in_large_.md)

</div>

<!-- RELATED:END -->
