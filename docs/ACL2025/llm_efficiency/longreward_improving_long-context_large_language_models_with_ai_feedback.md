---
title: >-
  [论文解读] LongReward: Improving Long-context Large Language Models with AI Feedback
description: >-
  [ACL2025][LLM效率][长上下文LLM] 提出 LongReward，利用现成 LLM 从帮助性、逻辑性、忠实性和完整性四个维度为长上下文模型回复自动打分，结合 DPO 离线强化学习显著提升长上下文 SFT 模型的多维能力。
tags:
  - "ACL2025"
  - "LLM效率"
  - "长上下文LLM"
  - "强化学习"
  - "DPO"
  - "AI反馈"
  - "奖励模型"
---

[![在线阅读](https://img.shields.io/badge/%E5%9C%A8%E7%BA%BF%E9%98%85%E8%AF%BB-papernotes.org-1f6feb?style=flat-square&logo=readthedocs&logoColor=white)](https://papernotes.org/ACL2025/llm_efficiency/longreward_improving_long-context_large_language_models_with_ai_feedback/)  
📖 在 [papernotes.org](https://papernotes.org/ACL2025/llm_efficiency/longreward_improving_long-context_large_language_models_with_ai_feedback/) 阅读本文：支持目录导航、公式/图表渲染与全站搜索。

# LongReward: Improving Long-context Large Language Models with AI Feedback

**会议**: ACL2025  
**arXiv**: [2410.21252](https://arxiv.org/abs/2410.21252)  
**代码**: [THUDM/LongReward](https://github.com/THUDM/LongReward)  
**领域**: LLM效率  
**关键词**: 长上下文对齐, AI Feedback, DPO, 幻觉抑制, 长文档问答  
**网页版**: [https://papernotes.org/ACL2025/llm_efficiency/longreward_improving_long-context_large_language_models_with_ai_feedback/](https://papernotes.org/ACL2025/llm_efficiency/longreward_improving_long-context_large_language_models_with_ai_feedback/)  

## 一句话总结

LongReward 用现成语言模型分别衡量长文回答的帮助性、逻辑性、忠实性和完整性，再把同一问题下的最高分与最低分回答配成偏好对进行 DPO 训练，在两个基座模型的长上下文评测中均优于只做监督微调的版本。

## 研究背景与动机

上下文窗口可以扩到 128k，但模型能接收一份长文，不等于能在回答时用到正确的证据。长文问答和摘要暴露了合成训练数据难以筛掉的问题：一段回答可能说得流畅，却答非所问、前后矛盾、引入原文没有的事实，或漏掉分散在不同章节里的关键信息。

为这样的回答收集人类偏好，需要标注者读懂原文和多个候选版本，成本很高；短上下文奖励模型则可能连用于判断的证据都看不全。LongReward 不另外训练一个长文裁判，而是把奖励拆成四个可以分别判断的问题：有没有答到点上、推理是否自洽、有无原文支撑，以及有没有漏掉该回答的信息。前两项直接核对问题和回答；后两项先整理证据，再请裁判评分。

## 方法详解

### 整体框架

LongReward 从一个长文档和对应问题出发，让经过监督微调（SFT）的模型先生成多个候选。现成语言模型分四个维度打分：帮助性和逻辑性直接检查候选，忠实性检索候选中每条事实的证据，完整性反过来从文档找出应覆盖的要点。四个 0–10 分等权平均后，对同一问题选择首尾两个候选，分别作为偏好训练的正例和负例。

```mermaid
%%{init: {'flowchart': {'rankSpacing': 24, 'nodeSpacing': 28, 'padding': 6, 'wrappingWidth': 400}}}%%
flowchart TD
    A["长文档和问题"] --> B["SFT 采样 10 个回答"]
    B --> C["直接判分<br/>帮助性和逻辑性"]
    B --> D["证据核验<br/>忠实性"]
    B --> E["分块覆盖评估<br/>完整性"]
    C --> F["四项均分与偏好配对"]
    D --> F
    E --> F
    F --> G["DPO + 正例交叉熵"]
```

### 关键设计

**1. 直接判分：先看回答是否解决问题、推理是否自洽**

帮助性和逻辑性主要看问题与回答，不必让裁判反复阅读整份文档。两项分别提供评分准则、少样本示例和逐步分析提示：帮助性先看有没有切中需求、信息是否足够；逻辑性先定位结论冲突、推理跳步或计算错误，再评分。事实是否来自原文交给忠实性，避免把语言流畅度当作事实准确度。

**2. 证据核验：逐条检查回答中的事实有没有出处**

这一项借鉴 FactScore 的拆分与核验思路。它先把回答拆为句子级事实陈述，过滤“下面有几点原因”这类不携带事实的过渡句。再用每条陈述作查询，从原文检索最相关的 5 个 128-token 片段，交给裁判判定完全支持、部分支持或不支持，分别记为 1、0.5、0。对 $n$ 条陈述的支持度 $a_i$，以 $10 \cdot \sum_i a_i / n$ 得到忠实性分数。句子级拆分保留了更多检索上下文，也减少了逐个原子事实核验的调用量。

**3. 分块覆盖评估：从文档而不是回答里找遗漏**

忠实的回答仍可能只答了一半。完整性评估先把文档切成 4,096-token 块，让裁判分别抽取与问题相关的证据，再汇总抽取结果，判断候选是否覆盖这些要点。与整篇输入后直接评分相比，这让评估显式经过各段，减轻关键证据出现在文档中段时被忽视的风险。

**4. 四项均分与偏好配对：把回答分数变成同题对照**

同一输入用 SFT 模型以温度 1.0 采样 10 个回答；每个回答取四项分数的算术平均。最高分回答作为胜选、最低分作为落选，两者形成一个偏好对。等权平均不为特定任务手调权重，但也意味着某一项特别强不等于整体最好。

### 损失函数 / 训练策略

训练采用 $\mathcal{L}_{merge} = \mathcal{L}_{DPO} + \lambda \mathcal{L}_{CE}$，实验设置为 $\beta=0.15$、$\lambda=0.1$。DPO 学习相对偏好；交叉熵只作用于胜选回答，使模型在拉开相对差距时仍受到正例文本的直接监督。

## 实验关键数据

实验基座包含 Llama-3.1-8B 和 GLM-4-9B，两者都支持 128k 上下文，并先做了长上下文 SFT 再做 DPO。
长上下文 SFT 数据由 1 万条长文 QA 和 7.6 万条 ShareGPT 通用数据混合而成，长文长度覆盖 8k 到 64k token，涉及 9 个领域。
LongReward 评分用 GLM-4 执行，忠实性检索器使用 Zhipu-Embedding-2，每条 factual statement 检索 top-5 片段。
训练上，SFT 进行 1800 步，DPO 再进行约 400 到 800 步，说明本文不是靠极长训练把效果“磨”出来，而是靠更好的偏好构建策略。

| 实验设置 | 配置 |
|----------|------|
| 基座模型 | Llama-3.1-8B, GLM-4-9B |
| 上下文长度 | 支持 128k，训练最长 64k |
| 长文 SFT 数据 | 10k 长文 QA + 76k ShareGPT |
| 候选回答数 | 每个 prompt 采样 10 个 |
| 忠实性检索 | Zhipu-Embedding-2, top-5 片段 |
| DPO 超参 | $\beta=0.15$, $\lambda=0.1$, lr=$1e-6$ |
| 训练资源 | 4 节点，每节点 8 张 H800 |

主结果最值得注意的是，LongReward 在两个基座上都显著优于 SFT、短上下文 reward model 和“拿大模型回答当正样本”的 Contrast 基线。
对 Llama-3.1-8B，LongReward DPO 的平均分达到 59.9，相比 SFT 的 55.0 提升 4.9 个点。
对 GLM-4-9B，平均分从 56.6 提升到 62.1，提升 5.5 个点。
尤其在 Multi-Doc QA 上，Llama 版本从 44.5 直接涨到 55.8，说明该方法特别擅长缓解“多文档信息聚合时的遗漏和错配”。

| 模型 | 方法 | LongBench-Chat | S-Doc QA | M-Doc QA | Summ | Avg |
|------|------|----------------|----------|----------|------|-----|
| Llama-3.1-8B | SFT | 69.8 | 66.1 | 44.5 | 39.6 | 55.0 |
| Llama-3.1-8B | DPO w/ SRM | 67.4 | 65.0 | 49.6 | 42.7 | 56.2 |
| Llama-3.1-8B | DPO w/ Contrast | 70.6 | 67.8 | 46.2 | 40.3 | 56.2 |
| Llama-3.1-8B | **DPO w/ LongReward** | **72.6** | **67.8** | **55.8** | **43.2** | **59.9** |
| GLM-4-9B | SFT | 64.8 | 68.4 | 50.9 | 42.1 | 56.6 |
| GLM-4-9B | DPO w/ SRM | 66.6 | 67.5 | 57.4 | 48.2 | 59.9 |
| GLM-4-9B | DPO w/ Contrast | 68.2 | 67.8 | 58.0 | 47.8 | 60.5 |
| GLM-4-9B | **DPO w/ LongReward** | **69.2** | **71.9** | **58.8** | **48.5** | **62.1** |

论文还做了两个特别关键的补充实验。
一是 FactScore 分析。
LongReward DPO 不只是让回答更“像好答案”，而是让回答中被上下文支撑的事实比例更高，同时包含更多原子事实。
Llama 版本的 FactScore 从 91.94 升到 92.85，平均 atomic facts 数从 21.76 升到 32.86。
这说明模型不是靠缩短回答来规避错误，而是在更详细的同时保持更高真实性。

二是人类评估。
在 LongBench-Chat 上，LongReward DPO 对 SFT 的总体 win-rate 是 54%，loss 只有 8%。
四个维度里提升最大的是真实性和完整性，这与方法设计完全一致，因为这两个维度正是 LongReward 专门下重功夫建模的部分。

| 分析项 | SFT | DPO w/ LongReward | 结论 |
|--------|-----|-------------------|------|
| Llama #Facts | 21.76 | 32.86 | 回答更详细 |
| Llama FactScore | 91.94 | 92.85 | 细节更多但没牺牲真实性 |
| GLM #Facts | 18.41 | 28.05 | 覆盖信息更多 |
| GLM FactScore | 91.43 | 93.62 | 幻觉进一步下降 |
| 人类 Overall Win/Loss | - | 54% / 8% | 人类主观偏好明显更高 |

另外一个容易被忽视但很重要的发现是，LongReward 带来的长上下文 DPO 还能提升短指令跟随能力。
例如 AlpacaEval2 上，Llama 从 12.4 升到 14.2，GLM 从 12.5 升到 15.4。
这说明本文学习到的偏好不是“只适用于长文问答的局部技巧”，而是更普遍的输出价值观，比如尽量真实、完整、逻辑一致。

作者还比较了不同奖励策略与人工偏好的对齐度。
LongReward 的预测准确率达到 66.2%，高于短上下文奖励模型的 58.3%，也高于直接成对比较的 57.1%。
更关键的是，删掉任何一个维度都会降分，其中去掉忠实性或完整性会跌到 57.8%。
这从实验上证明四维设计不是装饰，而是真正必要的组成部分。

## 亮点与洞察

最强的亮点是把“长上下文奖励难以获取”这个模糊问题拆成四个可执行子任务，每个子任务都有独立判分机制，而不是试图用一个总分 prompt 一把梭。
忠实性的 break-and-check 加检索验证非常务实，本质上把开放式长文核验转换成局部证据支持判断，工程上可复用性很强。
完整性的分块抽取再覆盖评估也很有启发，这其实是一种“先把长文压缩成 query-aware memory，再做 judge”的设计范式。
本文还说明，长上下文对齐不必和短上下文对齐冲突，二者甚至可以用混合偏好数据共同训练。
从研究角度看，LongReward 代表一种比训练新 reward model 更轻的路线：先用强 judge 搭可靠标注管线，再在此基础上蒸馏或训练更便宜模型。
从工程角度看，这种方案适合快速迭代，因为四维 prompt、检索器、chunk 粒度都可以独立替换。
我认为本文最重要的洞察不是“DPO 有用”，而是“长上下文回答质量必须结构化定义，否则 reward 本身会被长文噪声淹没”。

## 局限与展望

第一，成本仍然很高。
每个 QA 样本要做多次候选采样、多个维度评分、忠实性检索核验和完整性分块分析，整体 API 调用量不低。
第二，实验规模仍停留在 10B 左右模型和最长 64k 训练长度，尚未证明在更大模型和更长序列下仍保持同样收益。
第三，任务主要集中在长文 QA 与摘要，对多轮长历史对话、长期 agent 记忆、代码仓库级推理等场景尚未覆盖。
第四，四维等权虽然简单，但不同任务真实偏好权重可能不同，例如法律检索和创意摘要对完整性与帮助性的侧重点并不一样。
未来可行的方向有三条。
一条是用 LongReward 产生的大量偏好对训练专门的长上下文 reward model，降低推理成本。
一条是把完整性与忠实性进一步细分到引用级监督，例如要求回答附带证据跨度或段落引用。
一条是把该框架移植到 agent 轨迹评估里，把“计划完整性”和“执行忠实性”纳入奖励设计。

## 相关工作与启发

和传统 RLHF 相比，本文最大的不同是把 AI judge 深度结构化，而不是直接做 pairwise preference judgement。
和短上下文 reward model 相比，LongReward 明确承认短 RM 在长上下文下看不到证据，因此不能直接复用。
和 FactScore 一类事实核验工作相比，本文不是单独做评估，而是把事实核验嵌入训练数据构造流程，变成真正能改进模型的训练信号。
和“拿大模型回答直接当优质回答”的 Contrast 路线相比，本文不是把大模型当唯一老师，而是把老师的判断拆成多维奖励，这样更可解释，也更不依赖某个单一输出模板。
对我自己的启发有两点。
第一，凡是涉及长上下文、长轨迹、长文档的对齐问题，都应该优先把 reward 分解成几种局部可验证属性，而不是追求单一总分。
第二，完整性往往比帮助性更难，因为它要求知道“本该说什么但没说”，这类缺失型错误很适合采用分块摘要再覆盖评估的思路。
如果以后做长上下文 agent 或长代码审查，完全可以把 LongReward 的思想迁移成“正确性、证据性、完整性、可执行性”四维打分框架。

## 评分

- 新颖性: ⭐⭐⭐⭐☆  把长上下文奖励设计系统化分解为四维，并给出各自评估管线，方法层面很扎实。
- 实验充分度: ⭐⭐⭐⭐⭐  双基座、自动评测、人评、FactScore、短上下文泛化、混合 DPO 兼容性都做到了。
- 写作质量: ⭐⭐⭐⭐☆  论文的核心设计和实验逻辑都比较清楚，尤其是四维评分与 DPO 的衔接很顺。
- 价值: ⭐⭐⭐⭐⭐  对长上下文对齐是非常实用的基建型工作，后续可直接服务 reward model、RLAIF 和 agent 评估。
- 综合评价: 9.0/10。它不是靠花哨架构取胜，而是把一个长期缺位的训练信号问题做成了可复用、可扩展、能稳定带来收益的方案。---
title: >-
  [论文解读] LongReward: Improving Long-context Large Language Models with AI Feedback
description: >-
  [ACL2025][LLM效率][长上下文LLM] 提出 LongReward，利用现成 LLM 从帮助性、逻辑性、忠实性和完整性四个维度为长上下文模型回复自动打分，结合 DPO 离线强化学习显著提升长上下文 SFT 模型的多维能力。
tags:
  - ACL2025
  - LLM效率
  - 长上下文LLM
  - 强化学习
  - DPO
  - AI反馈
  - 奖励模型
---

<!-- RELATED:START -->

<div class="related-papers" markdown="1">

## 相关论文

- [\[ACL 2025\] LongSafety: Evaluating Long-Context Safety of Large Language Models](longsafety_evaluating_long-context_safety_of_large_language_models.md)
- [\[ACL 2025\] CNNSum: Exploring Long-Context Summarization with Large Language Models in Chinese Novels](cnnsum_exploring_long-context_summarization_with_large_language_models_in_chines.md)
- [\[ACL 2025\] Dynamic Chunking and Selection for Reading Comprehension of Ultra-Long Context in Large Language Models](dynamic_chunking_and_selection_for_reading_comprehension_of_ultra-long_context_i.md)
- [\[ACL 2025\] Ref-Long: Benchmarking the Long-Context Referencing Capability of Long-Context Language Models](ref-long_benchmarking_the_long-context_referencing_capability_of_long-context_la.md)
- [\[ACL 2025\] Sliding Windows Are Not the End: Exploring Full Ranking with Long-Context Large Language Models](sliding_windows_full_ranking.md)

</div>

<!-- RELATED:END -->
