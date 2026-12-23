---
title: >-
  [论文解读] Verus-Insight: Towards Explainable Artifact Detection in AI-Generated Videos
description: >-
  [ICLR 2027][AIGC检测][AI 生成视频检测] 本文将 AI 生成视频伪影检测解耦为「检查规划—证据验证—证据聚合」三阶段显式流程，提出基于人类锚定全流程监督与渐进式三阶段训练的模型 Verus-Insight 及细粒度基准 Verus-Bench，在 RewardData 上达到 94.79% 平衡准确率与 35.42% Finding F1（超越所有评测的开源与闭源模型），在 Verus-Bench 上达到 89.06% 平衡准确率与 15.97% Finding F1。
tags:
  - "ICLR 2027"
  - "AIGC检测"
  - "AI 生成视频检测"
  - "可解释伪影检测"
  - "多模态大语言模型"
  - "强化学习"
  - "基准评测"
---

[![在线阅读](https://img.shields.io/badge/%E5%9C%A8%E7%BA%BF%E9%98%85%E8%AF%BB-papernotes.org-1f6feb?style=flat-square&logo=readthedocs&logoColor=white)](https://papernotes.org/ICLR2027/aigc_detection/verus-insight_towards_explainable_artifact_detection_in_ai-generated_videos/)  
📖 在 [papernotes.org](https://papernotes.org/ICLR2027/aigc_detection/verus-insight_towards_explainable_artifact_detection_in_ai-generated_videos/) 阅读本文：支持目录导航、公式/图表渲染与全站搜索。

# Verus-Insight: Towards Explainable Artifact Detection in AI-Generated Videos

**会议**: ICLR 2027  
**arXiv**: [2610.30866](https://arxiv.org/abs/2610.30866)  
**OpenReview**: [https://openreview.net/forum?id=vBotEFNJy9](https://openreview.net/forum?id=vBotEFNJy9)  
**领域**: AIGC检测  
**关键词**: AI 生成视频检测, 可解释伪影检测, 多模态大语言模型, 强化学习, 基准评测  
**网页版**: [https://papernotes.org/ICLR2027/aigc_detection/verus-insight_towards_explainable_artifact_detection_in_ai-generated_videos/](https://papernotes.org/ICLR2027/aigc_detection/verus-insight_towards_explainable_artifact_detection_in_ai-generated_videos/)  

## 一句话总结
本文将 AI 生成视频伪影检测解耦为「检查规划—证据验证—证据聚合」三阶段显式流程，提出基于人类锚定全流程监督与渐进式三阶段训练的模型 Verus-Insight 及细粒度基准 Verus-Bench，在 RewardData 上达到 94.79% 平衡准确率与 35.42% Finding F1（超越所有评测的开源与闭源模型），在 Verus-Bench 上达到 89.06% 平衡准确率与 15.97% Finding F1。

## 研究背景与动机
随着 Kling-2.5、Veo 3、Wan2.2 等新一代视频生成模型的演进，合成视频的视觉真实感大幅提升，AI 生成视频检测在内容溯源、安全审核与生成质量诊断中的重要性日益凸显。当前主流方案借助多模态大语言模型（MLLM）识别生成伪影并输出真伪判断与文字解释，但即便像 Skyra、VideoVeritas、BusterX++ 等专门训练的检测器，在实际诊断中仍存在三类典型失效：根本未检查发生异常的区域而漏检核心伪影、观察到画面变化却误判为正常视觉现象，或者虽然猜对了视频级真伪标签，却未能找出人类真正感知到的显著伪影证据。

这些失效背后的核心矛盾在于，现有方法的训练奖励与评测指标过度聚焦于视频级真伪分类或整体回复流畅度，默认「判对真伪」就等于「看懂了伪影」。例如，Skyra 的检查奖励只统计格式化证据块数量而不核验内容忠实度，VideoVeritas 在检测阶段仅优化分类准确率与格式，BusterX++ 则只做回复级思考评估而缺乏逐条伪影的时空覆盖约束。一旦中间感知与推理环节缺乏显式监督与约束，模型就会依赖隐式捷径完成分类，无法在细粒度诊断中提供可靠、可定位的伪影证据。

本文从检测流程的内在结构切入，认为高质量伪影检测必须同时具备「知道该查什么」「能基于时空画面核实是否为真伪影」「仅凭核实后的证据做最终裁决」三种互补能力，且每一环都需要针对性监督与显式中间表示。**核心 idea：将 AI 生成视频检测形式化为「检查规划—证据验证—证据聚合」三阶段结构化过程，通过结合人工伪影标注与独立核验正常项构造结果中性的全流程轨迹监督，再以「区域追踪与量表规划预热 → 全流程 SFT → 伪影 F1 门控 GRPO」渐进训练 Verus-Insight，并配套细粒度人工标注基准 Verus-Bench。**

## 方法详解

### 整体框架
Verus-Insight 以视频帧序列（带时间戳）为输入，输出包含视频中性描述、样本特定检查量表、逐项时空定位核验结果以及最终真伪裁决的结构化诊断报告。整个框架由数据侧的「人类锚定的全流程监督构建」、训练侧的「渐进式三阶段训练」、推理侧的「三阶段显式推理接口」以及评测侧的「Verus-Bench 与能力级评测指标」四部分构成，确保中间检查计划与最终伪影证据在训练和推理两端保持完全一致的显式接口。

```mermaid
%%{init: {'flowchart': {'rankSpacing': 24, 'nodeSpacing': 28, 'padding': 6, 'wrappingWidth': 400, 'subGraphTitleMargin': {'top': 8, 'bottom': 16}}}}%%
flowchart TD
    A["输入：真实与 AI 生成视频"] --> B["人类锚定的全流程监督构建<br/>伪影锚定标准 + 正常项增广 + 联合打乱"]
    B --> C["渐进式三阶段训练<br/>追踪/量表预热 → 全流程 SFT → GRPO"]
    C --> D1
    subgraph D["三阶段显式推理接口"]
        direction TB
        D1["检查规划：生成样本特定中性量表"] --> D2["证据验证：显式时空定位与逐项核验"]
        D2 --> D3["证据聚合：仅汇总已核验证据输出裁决"]
    end
    D3 --> E["Verus-Bench 与能力级评测指标<br/>Plan F1 / Finding F1 / 转化率 / BA"]
```

### 关键设计

**1. 人类锚定的全流程监督构建：把人工伪影标注转化为无捷径的完整推理轨迹**

直接拿人工伪影标注做监督微调有一个致命隐患：如果检查清单里的每一条标准都对应一个已知异常，模型只要看到清单项就能猜出答案是「伪影」，根本无需真正看视频核实。为消除这一捷径，作者从 Kling-2.5、Veo 3、HunyuanVideo-1.5、LTX-2.3、Wan2.2 等模型以及真实视频库（NExT-QA、OneThinker-STVG、DiDeMo 等）收集视频，结合 RewardData 构成 8,411 条训练样本（3,875 条真实视频、4,536 条生成视频），分三步构造全流程监督轨迹。

第一步是伪影锚定标准构建：将每条人工标注的异常观察转化为一条样本特定、结果中性的检查标准（仅指明要检查哪个目标的什么属性，不透露是否异常），并通过 `rubric_id = rubric_ref` 将其与原始人工异常描述及时间区间、逐帧边界框绑定。第二步是已核验正常项增广：在不暴露真伪标签与人工伪影的前提下，针对画面中有意义的对象、交互和时序关系提出候选检查项，只有经过独立视觉核验确认为「有效且正常」的条目才被保留（最终 8,411 条样本共含 36,309 条标准，其中 11,745 条异常核验、24,359 条正常核验）。第三步是轨迹组装与联合打乱：在检查量表前拼接标签中性的视频描述与高层检查领域，并将绑定好的「标准—核验」对联合打乱以消除位置线索，最后由证据聚合阶段严格基于保留的核验结果汇总真伪裁决，不允许凭空新增伪影声称。

**2. 渐进式三阶段训练：先打牢中间能力底座，再端到端对齐伪影证据与真伪判断**

基于 Analysis-Dev 开发集（576 条视频）的前置探索实验（表 1）表明，在检查规划阶段同时使用量表预热与显式量表输出效果最佳（Plan F1 达 23.61、BA 达 86.11），而在证据验证阶段，对比观察（Observation）、定位（Localization）与区域追踪（Tracking）三种感知预热任务后，区域追踪搭配显式时空定位取得了最高综合表现（Finding F1 达 18.25、BA 达 83.16）。据此，Verus-Insight 以 Qwen3-VL-8B-Instruct 为基座设计了三阶段训练管线。

Stage I（追踪与量表规划预热）以 1:1 采样比例联合训练区域追踪（给定初始框与查询时间戳预测目标轨迹）和样本特定量表生成，分别强化细粒度时空感知与检查规划底座。Stage II（全流程 SFT）在 8,411 条完整轨迹上做端到端监督微调，要求模型自主生成从视频描述、检查量表、带时空框的逐项核验到证据聚合和真伪裁决的全部内容，确保训练与推理接口完全一致。Stage III（GRPO 强化学习）进一步在真实与生成视频 1:1 采样的 rollout 上联合优化视频级分类与细粒度伪影恢复，直接惩罚虚报伪影并奖励精准召回人类感知到的伪影。

**3. 三阶段显式推理接口：用样本特定量表和时空定位解耦「查什么、真不真、怎么判」**

推理时，Verus-Insight 严格沿着「Plan → Check → Verdict」三阶段输出显式中间结构，而非自由文本独白。检查规划阶段先给出标签中性的视频上下文与检查领域，再生成贴合当前视频内容与动态特征的检查量表；证据验证阶段逐条引用 `rubric_ref`，结合时间戳（秒）和归一化到 $[0, 1000]$ 的边界框坐标 $[x_1, y_1, x_2, y_2]$ 给出具体观察与正常/异常判定；证据聚合阶段仅整合前一步确认的异常与正常核验，产出最终真伪标签。

这种显式接口的价值在于把黑盒分类拆成了可审计、可诊断的证据链：一方面，样本特定量表迫使模型根据不同视频的物理交互与主体细节自适应制定检查点，避免泛泛而谈；另一方面，强制输出时空定位与逐项对应关系，使模型必须把抽象的「画面不对劲」落到具体帧和区域上，显著提升了从「查到目标」到「证出伪影」的转化可靠性。

**4. Verus-Bench 与能力级评测指标：超越视频级准确率，量化每一环的真实能力**

现有基准多停留在视频级真伪准确率或粗粒度文本相似度，无法区分「猜对标签」与「找准伪影」。作者独立采集并人工逐帧精标了 Verus-Bench，包含 192 条与训练/开发集完全样本互斥的视频（96 条真实视频 + 96 条高质量生成视频），共标注 18 类、326 条人类可感知的显著伪影（每条生成视频 1–5 条，含简洁异常描述、时间区间与逐帧边界框，输入帧数 20–60 帧、时长 4.75–14.75 秒）。

评测层面，论文提出与三阶段对应的能力级指标：在视频级平衡准确率（BA）之外，利用 Gemini 3.1 Pro（温度 0）做语义兼容性判断与最大一对一二分匹配，分别计算衡量检查目标覆盖度的 **Plan F1**（在含伪影视频上评测，不区分正常/异常极性）与衡量伪影恢复质量的 **Finding F1**（在全集评测，所有未匹配预测包括真实视频上的误报均计为 FP）。进一步定义 **Plan-to-Evidence Conversion** 指标 $P(F=1 \mid P=1)$，定量刻画当参考伪影已被检查计划覆盖（$P=1$）时，模型将其成功转化为正确伪影发现（$F=1$）的条件概率。

### 损失函数 / 训练策略
Stage I 与 Stage II 均采用全参数 BF16 监督微调（更新语言模型、视觉编码器与多模态融合层），使用 Adam 优化器（$\beta_1=0.9, \beta_2=0.95$，权重衰减 0.1，梯度裁剪 1.0），学习率 $10^{-5}$（5% 预热后余弦衰减），全局批大小 96，分别训练 72 步与 176 步；输入视频最多 64 帧、单帧上限 65,536 像素、总序列上限 16,384 token，损失仅计算在助手输出 token 上。

Stage III 采用 GRPO 强化学习与 LoRA 微调（$r=\alpha=32$，学习率 $10^{-6}$，批大小 64 条 prompt，每条采样 4 个回复，温度 1.0，输出上限 8,192 token，最多 128 轮 rollout），以冻结的 Stage II 检查点为 KL 参考（系数 0.01）。奖励函数由输出格式有效性与真伪判定正确性门控（$C=1$ 当且仅当回复合法且源类别正确，否则 $C=0$，超参 $\lambda=0.2$）：

$$r = C\bigl(\lambda + (1 - \lambda) Q\bigr), \qquad Q = \begin{cases} \mathrm{F1}_{\mathrm{find}}, & y = \mathrm{AI\text{-}generated}, \\ \mathbf{1}[N_{\mathrm{pred}} = 0], & y = \mathrm{Real}. \end{cases}$$

其中 $\mathrm{F1}_{\mathrm{find}}$ 由 Gemini 3.1 Pro（温度 0）抽取肯定性伪影发现并与人工标注做最大一对一语义匹配得到，$N_{\mathrm{pred}}$ 为预测伪影条数。由此，模型在判对真伪的基础上获得基础奖励 $\lambda$，并在生成视频上因准确恢复标注伪影、在真实视频上因零误报（$N_{\mathrm{pred}}=0$）获得额外奖励。

## 实验关键数据

### 主实验
表 1 汇总了视频级 AI 生成视频检测表现（Artifact-Bench T1/T2/T3 分别为 BA / Acc / EM Acc，其余基准为 BA）。Verus-Insight 在 RewardData（94.79）上超越所有开源与闭源模型，在 Verus-Bench（89.06）上追平 GPT-5.5 并居开源第一。

| 模型 | Artifact-Bench T1 | Artifact-Bench T2 | Artifact-Bench T3 | RewardData | ViF-Bench | Verus-Bench |
|------|-------------------|-------------------|-------------------|------------|-----------|-------------|
| Gemini-3.1-Pro（闭源） | 69.60 | 57.20 | 10.29 | 51.60 | 52.98 | 51.04 |
| Gemini-3.6-Flash（闭源） | 66.80 | 62.00 | 12.00 | 90.52 | 72.22 | 88.02 |
| GPT-5.5（闭源） | 53.60 | 52.80 | 11.43 | 93.81 | 62.66 | 89.06 |
| Qwen3-VL-8B（基座） | 50.80 | 44.80 | 4.86 | 48.81 | 54.25 | 66.67 |
| Skyra（专用） | 50.60 | 42.00 | 5.71 | 84.14 | **63.81** | 69.27 |
| BusterX++（专用） | 48.40 | 30.40 | 3.71 | 88.40 | 61.40 | 69.27 |
| VideoVeritas（专用） | 61.40 | **50.40** | 8.00 | 91.12 | 57.86 | 79.17 |
| **Verus-Insight（本文）** | **66.60** | 45.60 | **8.29** | **94.79** | 60.51 | **89.06** |

表 2 展示细粒度检查规划（Plan F1）与伪影发现（Finding F1）结果。Verus-Insight 在两个基准上均全面领先所有开源通用与专用检测器，并在 RewardData 上以 35.42 的 Finding F1 居全榜第一（Precision/Recall 从基座的 1.87/18.13 同步跃升至 33.66/37.36）。

| 模型 | Verus-Bench Plan F1 | Verus-Bench Finding P / R / F1 | RewardData Plan F1 | RewardData Finding P / R / F1 |
|------|---------------------|-------------------------------|--------------------|------------------------------|
| Gemini-3.6-Flash（闭源） | 33.85 | 25.67 / 29.91 / 27.63 | 33.13 | 16.64 / 54.95 / 25.54 |
| GPT-5.5（闭源） | 31.28 | 18.47 / 32.40 / 23.53 | 24.02 | 10.84 / 54.40 / 18.08 |
| Qwen3-VL-8B（基座） | 17.08 | 5.18 / 14.02 / 7.56 | 18.67 | 1.87 / 18.13 / 3.38 |
| Skyra（专用） | 15.62 | 11.56 / 5.30 / 7.26 | 26.46 | 9.71 / 25.82 / 14.11 |
| BusterX++（专用） | 10.17 | 2.11 / 6.23 / 3.15 | 8.17 | 1.52 / 13.19 / 2.73 |
| VideoVeritas（专用） | 14.22 | 4.10 / 7.48 / 5.30 | 17.88 | 4.79 / 36.26 / 8.47 |
| **Verus-Insight（本文）** | **24.70** | **17.14 / 14.95 / 15.97** | **31.33** | **33.66 / 37.36 / 35.42** |

### 消融实验
表 3 在 Verus-Bench 与 RewardData 上验证各模块贡献。完整配置在两个基准的 Plan F1 与 Finding F1 上均取得最高分。

| 配置 | Verus-Bench BA | Verus-Bench Plan F1 | Verus-Bench Finding F1 | RewardData BA | RewardData Plan F1 | RewardData Finding F1 | 说明 |
|------|----------------|---------------------|------------------------|---------------|--------------------|-----------------------|------|
| Qwen3-VL-8B Base | 66.67 | 17.08 | 7.56 | 48.81 | 18.67 | 3.38 | 未微调基座 |
| **Verus-Insight（完整模型）** | 89.06 | **24.70** | **15.97** | 94.79 | **31.33** | **35.42** | 细粒度分析最优 |
| w/o Stage-II rubric | **90.63** | 21.54 | 13.76 | **96.07** | 26.57 | 29.35 | BA 略升，但 Plan/Finding F1 显著下降 |
| w/o Perception Warm-up | 88.02 | 22.49 | 14.40 | 94.03 | 28.47 | 33.16 | 去掉区域追踪预热后全指标下滑 |
| w/o rubric Warm-up | 87.50 | 22.03 | 14.29 | 93.70 | 27.87 | 32.24 | 去掉量表预热后规划与发现均退化 |
| w/o RL | 86.46 | 20.99 | 13.53 | 93.07 | 26.00 | 30.35 | 去掉 GRPO 后综合掉点最明显 |

### 关键发现
- **三大能力相互独立，高分类准确率不等于看懂了伪影**：VideoVeritas 在 RewardData 上拿到 91.12% BA，但 Finding F1 仅有 8.47%；Verus-Insight 与 Gemini-3.6-Flash 在 RewardData 上 Plan F1 相近（31.33 vs. 33.13），但 Finding F1 高出近 10 个点（35.42 vs. 25.54）。此外，消融中去掉 Stage-II 显式量表反而让 BA 略升 1.3–1.6 个点，却令 Finding F1 下跌 2.21–6.07 个点，直接印证了分类捷径与细粒度伪影理解之间的张力。
- **收益核心来自更高的「计划→证据」转化率，而非激进多报**：Verus-Insight 将 Plan-to-Evidence 转化率 $P(F=1 \mid P=1)$ 在 Verus-Bench 上从基座的 45.16% 提升至 54.88%，在 RewardData 上从 30.48% 飙升至 75.58%，同时在 RewardData 真实视频上取得所有评测模型中最低的严格伪影误报率（Strict Artifact FPR）。
- **跨数据集与多条件泛化稳健，但极小区域伪影仍有提升空间**：在跨数据集 ViF-CoT-4K 子集上，Verus-Insight 以 35.27 Plan F1 和 14.02 Finding F1 大幅领先 VideoVeritas（8.08）与 BusterX++（5.34）；在 Verus-Bench 上，其 Any-Hit 率达 46.32%（基座 33.68%、VideoVeritas 21.05%），在全部时间跨度与空间尺度分桶上均领先对比专用检测器，但在 RewardData 的小空间区域分桶上召回率仍略低于 VideoVeritas。

## 亮点与洞察
- **「已核验正常项增广 + 联合打乱」的反捷径数据构造**：把人工伪影转成结果中性量表时，若只保留异常项会导致量表本身泄露答案；作者引入独立视觉核验的正常检查项并将「标准—核验」对联合打乱，巧妙堵住了标签与位置双重捷径，这一思路可直接迁移到医学影像诊断、代码审查等任何「先列检查清单、再逐项验真」的 MLLM 推理任务。
- **用条件概率 $P(F=1 \mid P=1)$ 拆解可解释检测的瓶颈**：多数工作只汇报端到端 F1，难以判断模型是「没看对地方」还是「看了没认出来」；本文把检测拆成 Plan F1、Finding F1 与计划到证据转化率三层诊断，清晰揭示了为什么通用闭源模型（高 Plan Recall、低 Finding Precision）与本文模型表现分化。
- **面向真实视频零误报的门控 GRPO 奖励**：RL 奖励先以格式与真伪正确性做硬门控，再在生成视频上优化伪影 Finding F1、在真实视频上用 $\mathbf{1}[N_{\mathrm{pred}}=0]$ 严格奖励「不胡说」，避免了常见解释型检测器为了凑覆盖率而对正常画面过度挑刺的问题。

## 局限与展望
- **语义匹配评估不直接约束时空框精度**：附录 A.4.2 明确指出，Plan F1 与 Finding F1 的语义匹配阶段暂不纳入时间戳与边界框重合度（IoU），且自动抽取与匹配均依赖单一闭源裁判 Gemini 3.1 Pro，未提供独立的人工一致性检验。未来可引入时空 IoU 门控与多裁判交叉验证，防止模型在文本描述蒙对但时空定位漂移时获得虚高分数。
- **细粒度绝对指标与极小区域召回仍有差距**：尽管在开源模型中遥遥领先，Verus-Insight 在 Verus-Bench 上的 Finding F1（15.97）仍明显低于 Gemini-3.6-Flash（27.63）和 GPT-5.5（23.53），且在 RewardData 的小面积伪影上弱于 VideoVeritas，说明 65,536 像素/帧的输入分辨率上限对细微局部伪影构成了视觉瓶颈；引入动态高分辨率裁剪或工具调用放大检查是自然的演进方向。
- **部分泛化基准上的权衡**：在 Artifact-Bench T2（45.60 vs. VideoVeritas 50.40）与 ViF-Bench（60.51 vs. Skyra 63.81）上尚未全面登顶，且 Verus-Bench 规模相对紧凑（192 条视频），后续扩充更多视频生成架构与长视频样本将进一步增强评测代表性。

## 相关工作与启发
- **vs Skyra**：Skyra 同样结合人工时空标注与强化学习做可解释视频检测，但其 RL 检查奖励仅统计格式化证据块数量而不核验每条证据是否真实命中标注；Verus-Insight 用一对一语义匹配 Finding F1 与真实视频零误报奖励替代计数奖励，在 Verus-Bench 和 RewardData 上将 Finding F1 分别从 7.26/14.11 提升至 15.97/35.42。
- **vs VideoVeritas**：VideoVeritas 通过定位和计数前置任务强化感知，但在检测阶段 RL 只优化分类准确率与输出格式，导致出现「高 BA（91.12）配低 Finding F1（8.47）」的证据脱节；Verus-Insight 保留显式量表与时空核验接口并把 Finding F1 纳入 RL 奖励，实现了高分类精度与高证据忠实度的同步提升。
- **vs BusterX++**：BusterX++ 侧重跨模态检测与回复级思考过程打分，缺乏逐条伪影的覆盖度与定位监督；Verus-Insight 通过人工锚定标准与已核验正常项构造结构化核验轨迹，大幅降低了模型「答对真伪却说错理由」的现象。

## 评分
- 新颖性: ⭐⭐⭐⭐☆ 问题拆解清晰，「伪影锚定+正常项核验+联合打乱」的反捷径全流程监督与能力级诊断视角颇具启发，但三阶段训练范式本身属于成熟组件的有机组合。
- 实验充分度: ⭐⭐⭐⭐⭐ 覆盖 4 个视频级基准、3 个细粒度基准、前置开发集设计实验、完整模块消融以及 Q1–Q3 深度诊断，数据详实且对自身短板（如去量表后 BA 略升、小区域召回）坦诚披露。
- 写作质量: ⭐⭐⭐⭐⭐ 动机到方法再到分析环环相扣，能力定义、评测协议与附录超参交代得非常透明，可读性极佳。
- 价值: ⭐⭐⭐⭐⭐ 为 AIGC 视频检测提供了从「黑盒判真假」走向「可审计证据链」的实用范式与高质量人工精标基准 Verus-Bench，对内容审核与生成模型奖励建模均有直接参考价值。

<!-- RELATED:START -->

<div class="related-papers" markdown="1">

## 相关论文

- [\[ICLR 2027\] IVT-Guard: All-in-One Reasoning Model for AI-Generated Content Detection](ivt-guard_all-in-one_reasoning_model_for_ai-generated_content_detection.md)
- [\[ICLR 2027\] Relative Patch Response Learning for Generalizable AI-Generated Image Detection](relative_patch_response_learning_for_generalizable_ai-generated_image_detection.md)
- [\[ACL 2026\] REFLEX: Self-Refining Explainable Fact-Checking via Verdict-Anchored Style Control](../../ACL2026/aigc_detection/reflex_self-refining_explainable_fact-checking_via_verdict-anchored_style_contro.md)
- [\[ICLR 2027\] MELD: Multi-Task Equilibrated Learning Detector for AI-Generated Text](meld_multi-task_equilibrated_learning_detector_for_ai-generated_text.md)
- [\[ICLR 2026\] Preserving Forgery Artifacts: AI-Generated Video Detection at Native Scale](../../ICLR2026/aigc_detection/preserving_forgery_artifacts_ai-generated_video_detection_at_native_scale.md)

</div>

<!-- RELATED:END -->
