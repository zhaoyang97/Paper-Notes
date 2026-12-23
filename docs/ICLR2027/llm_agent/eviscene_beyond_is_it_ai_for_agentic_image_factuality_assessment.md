---
title: >-
  [论文解读] EviScene: Beyond “Is It AI?” for Agentic Image Factuality Assessment
description: >-
  [ICLR 2027][LLM Agent][图像事实性评估] 本文提出无声明条件下的图像事实性评估任务（Image Factuality Assessment）及包含 10,174 张图像的基准 EviLens，并构建了交替执行视觉检视、外部检索与证据比对的多模态 ReAct 智能体 EviScene，通过全轨迹 SFT 与特权在策略自蒸馏（PSD）训练的 Qwen3.5-9B 策略在 1,527 张测试图上取得 79.05% 平衡准确率和全场最高的 52.26% 严格证据充分率（SESR）。
tags:
  - "ICLR 2027"
  - "LLM Agent"
  - "图像事实性评估"
  - "多模态智能体"
  - "证据检索"
  - "特权在策略自蒸馏"
  - "事实核查"
---

[![在线阅读](https://img.shields.io/badge/%E5%9C%A8%E7%BA%BF%E9%98%85%E8%AF%BB-papernotes.org-1f6feb?style=flat-square&logo=readthedocs&logoColor=white)](https://papernotes.org/ICLR2027/llm_agent/eviscene_beyond_is_it_ai_for_agentic_image_factuality_assessment/)  
📖 在 [papernotes.org](https://papernotes.org/ICLR2027/llm_agent/eviscene_beyond_is_it_ai_for_agentic_image_factuality_assessment/) 阅读本文：支持目录导航、公式/图表渲染与全站搜索。

# EviScene: Beyond “Is It AI?” for Agentic Image Factuality Assessment

**会议**: ICLR 2027  
**arXiv**: [2610.14609](https://arxiv.org/abs/2610.14609)  
**OpenReview**: [https://openreview.net/forum?id=nJsLCIVXUQ](https://openreview.net/forum?id=nJsLCIVXUQ)  
**代码**: [https://github.com/wangzian828/EVISCENE](https://github.com/wangzian828/EVISCENE)  
**领域**: LLM Agent  
**关键词**: 图像事实性评估, 多模态智能体, 证据检索, 特权在策略自蒸馏, 事实核查  
**网页版**: [https://papernotes.org/ICLR2027/llm_agent/eviscene_beyond_is_it_ai_for_agentic_image_factuality_assessment/](https://papernotes.org/ICLR2027/llm_agent/eviscene_beyond_is_it_ai_for_agentic_image_factuality_assessment/)  

## 一句话总结
本文提出无声明条件下的图像事实性评估任务（Image Factuality Assessment）及包含 10,174 张图像的基准 EviLens，并构建了交替执行视觉检视、外部检索与证据比对的多模态 ReAct 智能体 EviScene，通过全轨迹 SFT 与特权在策略自蒸馏（PSD）训练的 Qwen3.5-9B 策略在 1,527 张测试图上取得 79.05% 平衡准确率和全场最高的 52.26% 严格证据充分率（SESR）。

## 研究背景与动机
现有的视觉真实性研究主要沿两条路线展开：一类聚焦于 AIGC 检测（如判断图像是否由 AI 生成），另一类则是以文本声明为锚点的多模态事实核查（如 AVerImaTeC、DEFAME）。然而，判断一张图“是不是 AI 生成的”并不能回答它所描绘的事实情境是否成立——真实拍摄的照片可能被移花接木，而合成图像也可能准确呈现了真实历史或客观事实。与此同时，现实传播中的可疑图像往往没有附带明确的文本声明，要求系统仅凭单张图像和通用核查指令就判断其所传达的人物、事件、关系与时空语境是否具有事实依据。

这种无声明、以图像为中心的核查存在两个核心难点。首先，单次初始视觉观察通常不足以锁定图像中最关键的待核查事实：没有文本声明锚定检索方向时，模型必须一边看图、一边查资料，根据新获得的外部线索逐步细化问题。其次，检索到的外部材料极易发生“主体相同但情境错位”的误匹配——关于同一人物或地点的报道可能对应不同年份、活动或施工阶段，仅凭人名或地名重合无法支撑最终裁决，必须将证据与图像里的具体文本、细节和状态逐一对齐。

因此，作者跳出“视觉伪影检测”和“静态声明核查”的框架，把图像事实核查建模为一个多步交互式调查过程，并在评估中同时考察裁决正确性与证据充分性。**核心 idea：构建脱离图像来源、覆盖 12 类事实错误的基准 EviLens，并设计多模态 ReAct 智能体 EviScene，以“视觉检视—外部检索—证据比对”的闭环动态细化问题，再结合全轨迹 SFT 与特权在策略自蒸馏（PSD）将强推理与取证能力压缩进 9B 轻量模型。**

## 方法详解

### 整体框架
EviScene 接收单张输入图像和通用核查指令，不依赖外部文本声明。在最多 24 步的交互预算内，策略模型在共享的 ReAct 历史中循环执行：基于当前图像与历史记录做简短推理，调用一个原生工具（覆盖视觉分析、外部检索、证据核验三类工具组），并将原始观测与派生/检索图像追加回历史；当调查完成或预算耗尽时，终端报告阶段汇总完整交互历史，输出二元事实裁决（`supported` / `refuted`）、解释文本以及所引用的关键观测。训练侧则采用两阶段策略学习：先用 Qwen3.5-397B-A17B 生成并经审查的完整教师轨迹对 Qwen3.5-9B 做全参数加权 SFT，再通过特权在策略自蒸馏（PSD）定位学生自身调查中的最早可恢复决策错误，在局部注入过程提示后用冻结自教师的概率分布进行蒸馏修正。

```mermaid
%%{init: {'flowchart': {'rankSpacing': 24, 'nodeSpacing': 28, 'padding': 6, 'wrappingWidth': 400, 'subGraphTitleMargin': {'top': 8, 'bottom': 16}}}}%%
flowchart TD
    A["输入图像 + 通用核查指令"] --> B["多模态 ReAct 调查循环"]
    subgraph B["以图像为中心的多模态调查"]
        direction TB
        B1["视觉检视工具<br/>场景/OCR/裁剪/重检"] --> B2["外部检索工具<br/>网页/以文搜图/以图搜图"]
        B2 --> B3["证据核验工具<br/>网页精读/参考图比对"]
        B3 -->|细化问题并追加历史| B1
    end
    B -->|完成或达 24 步上限| C["终端报告<br/>裁决 + 解释 + 证据引用"]
    D["4,872 条审查教师轨迹"] --> E["全轨迹加权 SFT<br/>强调工具调用与终局报告"]
    E --> F["特权在策略自蒸馏 PSD<br/>错误定位 + 提示续写 + Top-K 蒸馏"]
    F -.->|更新 Qwen3.5-9B 策略| B
```

### 关键设计

**1. EviLens 基准构建与来源无关的 12 类错误体系：解耦“图像来源”与“事实真伪”**

为了避免模型走“识别 AI 伪影即可判假”的捷径，EviLens 将事实标签严格定义在图像描绘的现实情境上：AI 合成图如果忠实呈现了有据可查的事实同样标为 `supported`，而网络流传的真实照片若发生语境挪用或信息篡改则标为 `refuted`。全库共 10,174 张图像（3,114 supported，7,060 refuted），通过 5 条路径混合获取：基于事实参考的受控合成、有来源佐证的网络支持图、在真实记录上篡改特定细节的反事实构造、围绕真实实体编造冲突事件的虚构构造，以及来自事实核查机构的网络流转错误图。

所有错误案例统一归入 3 大类共 12 种细粒度事实错误：事件与关系类（虚构动作、虚构互动、不可能状态、虚假官方记录）、属性与细节类（数值篡改、身份替换、空间篡改、文字或标识篡改）以及语境类（时间错位、事件再语境化、来源冒充、地理错位）。每个候选样本先经自动化清晰度与去重过滤，再由两名领域专家结合原始构造/溯源记录独立审核（分歧由第三名专家仲裁），并按同一事件或来源分组划分 8,647 张训练集与 1,527 张测试集以防泄漏。

**2. 以图像为中心的多模态调查：在共享 ReAct 历史中闭环细化事实问题**

面对无文本声明的图像，一次看图往往只能看到表面实体，无法确定该查什么。EviScene 在单轮 ReAct 中让策略依据原始图像和累积历史（包含过往推理、工具动作、原始观测与检索图）每次只输出一个原生工具调用，并在三类共 13 个工具间灵活切换：视觉工具组（场景感知、带坐标 OCR、确定性裁剪检视、证据驱动的聚焦视觉重检、视觉异常分析、一致性检查、计数）负责锁定关键文字和细节；检索工具组（Serper 网页搜索、以文搜图、Serper Lens 以图搜图）负责召回候选外部线索；证据工具组（Jina Reader 网页精读与相关性抽取、输入图与参考图比对）专门负责核对候选材料与图中具体事件、时间、阶段是否一致。

这套设计的精髓在于“证据反哺视觉重检”：外部搜索识别出某个机构、展期或人物身份后，策略可以回头调用裁剪或聚焦重检核对图中徽标、日期或施工状态，再进入下一轮更精准的检索。推理时屏蔽所有事实核查网站，迫使模型依赖一手或常规信息源；最终报告阶段汇总全部有效观测，生成带明确观测引用的裁决，从而直接服务于严格证据充分率（SESR）的评测标准。

**3. 全轨迹加权 SFT：冷启动多步取证并突出动作与报告监督**

直接使用基础 9B 模型跑 ReAct 容易出现工具调用失焦或明显偏向 `refuted`（基础模型 refuted 召回 93.48%，supported 仅 51.19%）。为此，作者先用强模型 Qwen3.5-397B-A17B 在完全一致的推理接口下对训练集执行最多 3 次 rollout，仅保留结构完整且记录观测真正支撑终局报告的 4,872 条教师轨迹，对 Qwen3.5-9B 进行全参数（语言、视觉与连接器）微调。

为了不让冗长的思考文本稀释关键动作的学习信号，SFT 对不同角色 token 施加差异化权重：

$$\mathcal{L}_{\mathrm{SFT}} = -\sum_{i=1}^{n} w_i \log p_{\theta}(z_i \mid z_{<i})$$

其中工具调用与最终报告 token 权重 $w_i=2$，推理 token 权重 $w_i=1$，而指令与工具返回观测 token 权重 $w_i=0$（保留在上下文中作为条件输入但不计算损失）。这种加权方式既保留了思考链条的监督，又重点强化了“调用对的工具”和“写出有据可依的终局报告”。

**4. 特权在策略自蒸馏（PSD）：用局部过程提示修复策略自身的真实失误**

仅靠离线教师 SFT 仍有分布偏移问题：学生在实际调查中会遇到教师未曾踏入的错误状态。作者在 SFT 后引入多轮特权在策略自蒸馏（PSD）：每轮冻结当前 Qwen 策略作为自教师，先用当前策略采集一批新的在策略调查轨迹，再借助仅在训练期使用的干预模型（Gemini 3.7 Flash）定位每条失败轨迹中**最早的可恢复决策错误**（如搜索方向跑偏、事件关联错误或证据解读失误），并结合训练期参考信息构造一条简短的过程提示——只给调查方法上的指引，不泄露答案、具体查询词或特定工具参数。

将过程提示插入原决策上下文后，由冻结的自教师从该步继续完成调查并接受严格审查；只有当该步决策被修正且最终裁决与证据链均通过审核时，才将这一步的助手补全收入修复集，同时从原本成功的调查中抽取保持集以防能力退化。蒸馏时学生只能看到**不含提示的原始上下文**，却要拟合冻结自教师在**含提示上下文**下的 Top-$K$（$K=20$）重归一化词表概率分布：

$$\mathcal{L}_{\mathrm{PSD}} = -\sum_{d \in \mathcal{D}_{\mathrm{PSD}}} \sum_{\ell=1}^{|u_d|} \sum_{v \in \mathcal{K}_{d,\ell}} \bar{q}_{d,\ell}(v) \log p_{\theta}(v \mid c_d^{S}, u_{d,<\ell})$$

这一步的巧妙之处在于把特权提示只留在教师侧，让学生学会在没有提示的情况下于同样观测状态里做出更稳健的取证决策，从而进一步压缩类别召回差距并推高证据充分率。

### 损失函数 / 训练策略
- **SFT 阶段**：在 4,872 条审查教师轨迹上全参数微调 Qwen3.5-9B，3 个 epoch（3,084 步），学习率 $1\times 10^{-5}$，最大上下文 131,072 token（120,000 token packing，禁止截断），单图上限 1,024 token / 262,144 像素，BF16 + FlashAttention 2.8.3 + FSDP2（序列并行 4），基于 ms-swift 在 4 张 H20（98GB）上训练。
- **PSD 阶段**：从 3 epoch SFT 检查点出发，对所有线性层施加 LoRA（rank=32, $\alpha=32$, dropout=0），5 个 epoch，学习率 $4\times 10^{-5}$，AdamW（$\beta_1=0.9, \beta_2=0.95$），无 warmup 恒定学习率，梯度累积 32 步，Top-20 token 分布蒸馏，修复样本与保持样本等权重。
- **推理配置**：单次调查最多 24 个动作（可通过 `finish_investigation` 提前结束），温度 1.0，top-$p$ 0.95，top-$k$ 20，presence penalty 1.5；模型介导的视觉检视与网页证据抽取均复用对应配置自身的检查点。

## 实验关键数据

### 主实验
在 1,527 张 EviLens 测试图（377 supported，1,150 refuted）上，由 Gemini 3.7 Flash 对照私有参考证据评判裁决正确性与严格证据充分率（SESR：裁决正确且响应本身对决定性事实提供了充分证据的比例）。

| 方法 | BAcc (%) | Macro F1 (%) | Supported 召回 (%) | Refuted 召回 (%) | SESR (%) |
|------|----------|--------------|--------------------|------------------|----------|
| **直接视觉判断（Direct）** | | | | | |
| GPT-5.5 | 75.87 | 70.51 | 79.58 | 72.17 | 3.67 |
| Gemini 3.7 Flash | 75.64 | 72.80 | 71.62 | 79.65 | 9.10 |
| Claude Opus 4.8 | 72.18 | 68.67 | 69.76 | 74.61 | 6.75 |
| Qwen3.5-397B-A17B | 68.68 | 67.82 | 56.23 | 81.13 | 6.68 |
| Qwen3.5-9B | 65.70 | 57.26 | 79.05 | 52.35 | 1.70 |
| **EviScene 智能体** | | | | | |
| GPT-5.5 | 78.13 | 72.06 | 83.82 | 72.43 | 50.49 |
| Gemini 3.7 Flash | **81.57** | **76.70** | **84.35** | 78.78 | 42.89 |
| Gemini 3.1 Pro | 62.42 | 64.17 | 29.71 | **95.13** | 32.68 |
| Qwen3.5-397B-A17B | 71.72 | 73.76 | 50.66 | 92.78 | 43.29 |
| Qwen3.5-9B (Base) | 72.34 | 74.57 | 51.19 | 93.48 | 42.89 |
| Qwen3.5-9B (SFT) | 78.81 | 75.69 | 76.39 | 81.22 | 50.49 |
| Qwen3.5-9B (Full: SFT+PSD) | 79.05 | 74.67 | 80.11 | 78.00 | **52.26** |

### 消融实验
在 Qwen3.5-9B (Full) 上依次禁用三大外部证据工具族（保留全部视觉工具），以及按图像获取来源与测试生成器拆解（训练集的受控构造仅使用 Nano Banana Pro，GPT Image 2 与 Seedream 5.0 Lite 为未见生成器）：

| 配置 / 维度 | BAcc (%) | SESR (%) | 说明 |
|-------------|----------|----------|------|
| Full（全部工具） | **79.05** | **52.26** | 完整 Qwen3.5-9B SFT+PSD 策略 |
| w/o 网页搜索 (`text_search`) | 74.37 | 35.89 | BAcc -4.68, SESR -16.37，掉点最大 |
| w/o 图像检索 (`text_image`/`reverse_image`) | 74.52 | 40.01 | BAcc -4.53, SESR -12.25 |
| w/o 证据核验 (`visit`/`compare_with_reference`) | 76.55 | 46.04 | BAcc -2.50, SESR -6.22 |
| 来源：受控构造（Base → Full） | 67.87 → 76.75 | 43.94 → 52.75 | 相对 Base 提升 +8.88 BAcc / +8.81 SESR |
| 来源：网络收集（Base → Full） | 73.34 → 77.21 | 38.41 → 50.17 | 相对 Base 提升 +3.87 BAcc / +11.76 SESR |
| 生成器：Nano Banana Pro（Base → Full） | 69.43 → 75.87 | 32.36 → 46.98 | 训练集同源生成器，SESR +14.62 |
| 生成器：GPT Image 2（Base → Full） | 66.36 → 78.75 | 55.56 → 58.39 | 未见生成器，BAcc +12.39 |
| 生成器：Seedream 5.0 Lite（Base → Full） | 60.20 → 69.68 | 47.35 → 54.64 | 未见生成器，SESR +7.29 |

### 关键发现
- **工具调查对证据充分率是决定性的**：所有 5 个共享骨干在接入 EviScene 后 SESR 均暴涨 27.11 至 46.82 个百分点（直接视觉判断的 SESR 最高仅 9.10%），证明仅靠模型参数记忆根本无法为图像事实性提供充分证据。
- **小模型经 SFT+PSD 可在取证质量上反超大模型**：训练后的 Qwen3.5-9B (Full) 以 52.26% 拿到全场最高 SESR，不仅比同骨干 Base 提升 6.71 BAcc / 9.37 SESR，还比参数量大 40 余倍的 Qwen3.5-397B-A17B 智能体高出 7.33 BAcc 和 8.97 SESR，并在 SESR 上超过 GPT-5.5（50.49%）与 Gemini 3.7 Flash（42.89%）。
- **SFT 解决类别失衡，PSD 进一步校准并提纯证据链**：Base 智能体严重偏向判假（supported/refuted 召回差 42.29 个百分点）；SFT 将差距大幅收窄到 4.83 个百分点；PSD 再将其压低到 2.11 个百分点（80.11% vs 78.00%），同时把 SESR 再推高 1.77 个百分点（尽管 Macro F1 因测试集 1:3 的类别不平衡略微从 75.69% 变为 74.67%）。
- **三类外部工具缺一不可，且泛化不依赖特定生成器**：去掉网页搜索、图像检索或证据核验后，SESR 的跌幅远大于 BAcc（最高跌 16.37 点），说明工具不仅帮模型猜对答案，更是构建严密证据链的支柱；在未见生成器 GPT Image 2 和 Seedream 5.0 Lite 以及网络收集图上，Full 策略均取得显著增益。

## 亮点与洞察
- **任务定义直击视觉核查本质**：将评估焦点从“是否 AI 生成”转向“图像呈现的事实是否成立”，且取消预设文本声明，更贴近社交平台与新闻核查中“先看到一张图、再决定查什么”的真实工作流。
- **SESR 指标有效约束了“蒙对答案”**：很多直接判断模型 BAcc 超过 75%，但 SESR 不足 10%；引入严格证据充分率把“靠直觉猜真假”与“拿出决定性外部证据”彻底区分开。
- **PSD 的“自教师 + 过程提示”设计非常适合复杂工具智能体**：相比传统强化学习或纯人工标注修复轨迹，用强模型仅定位最早可恢复错误并注入非剧透的过程提示，再由冻结的自身策略续写并蒸馏 Top-20 概率，既保持了分布同源性，又避免了硬塞外部教师风格导致的失配，这一思路可直接迁移到代码调试、深度网页检索等长程智能体任务。

## 局限与展望
- **SESR 绝对水平仍有较大提升空间**：即使是最强的 Qwen3.5-9B Full 策略，在 79.05% BAcc 下 SESR 也只有 52.26%，说明仍有超过四分之一“判对了但证据不够充分或未对齐到决定性事实”的案例。
- **评测与 PSD 干预依赖闭源强模型**：最终证据充分性评测以及 PSD 的错误定位/提示构造均使用 Gemini 3.7 Flash，存在评测器偏差以及在完全离线开源闭环中复现成本较高的问题。
- **依赖实时外部搜索且测试集类别偏斜**：系统依赖 Serper、Jina Reader 与百度 OCR 等外部在线服务，网页随时间失效会影响长期复现；此外测试集 `supported` 与 `refuted` 比例约为 1:3（377 vs 1,150），导致召回更均衡的 Full 模型在 Macro F1 上反而略低于 SFT，未来可补充更均衡的评测子集及多轮 PSD 迭代收益分析。

## 相关工作与启发
- **vs AIGC 检测方法（如 GenImage / Mirror）**：传统 AIGC 检测判断图像是否由生成模型产出，面对“AI 合成但内容属实”或“真实照片但语境造假”的样本会直接失效；EviScene 将判别依据锚定在外部世界事实而非像素伪影，与 AIGC 检测形成互补。
- **vs 声明驱动的多模态事实核查（如 AVerImaTeC / DEFAME）**：这类工作以给定文本声明为检索起点，流程相对固定；EviScene 去掉了文本声明，用单一 ReAct 策略把视觉重检与外部检索动态交织，解决了“先看图提出正确问题”的前置难题。
- **vs 通用多模态搜索智能体（如 Visual-Seeker / On-policy Data Evolution）**：EviScene 不仅追求检索命中率，还强调“证据—图像具体情境”的精细比对（区分同主体不同年份或阶段），并通过 PSD 在局部决策点上精准修补策略失误。

## 评分
- 新颖性: ⭐⭐⭐⭐☆ 清晰提出无声明图像事实性评估任务，将来源无关基准、交互式取证智能体与特权在策略自蒸馏有机结合。
- 实验充分度: ⭐⭐⭐⭐☆ 覆盖 11 个直接判断基线、5 组共享骨干智能体对比、工具族消融、跨来源与未见生成器分析，但缺少 PSD 轮次消融和人工复核评测器一致性的定量报告。
- 写作质量: ⭐⭐⭐⭐☆ 动机清晰、公式与实验配置详尽，附录完整交代了错误分类定义、工具配额与训练超参。
- 价值: ⭐⭐⭐⭐⭐ 对多模态事实核查和工具增强 VLM 智能体后训练都有很强参考价值，开源后具备成为该方向标准基准的潜力。

<!-- RELATED:START -->

<div class="related-papers" markdown="1">

## 相关论文

- [\[ICLR 2027\] Can It Actually Work? Synthesizing Functional CAD Mechanisms](can_it_actually_work_synthesizing_functional_cad_mechanisms.md)
- [\[ICLR 2027\] Beyond On-Policy vs. Off-Policy: At What Level Should LLM Agent Distillation Follow the Student?](beyond_on-policy_vs_off-policy_at_what_level_should_llm_agent_distillation_follo.md)
- [\[ICLR 2027\] Personal AI Agent for Camera Roll VQA](personal_ai_agent_for_camera_roll_vqa.md)
- [\[ACL 2026\] How Adversarial Environments Mislead Agentic AI](../../ACL2026/llm_agent/how_adversarial_environments_mislead_agentic_ai.md)
- [\[ICML 2025\] xChemAgents: Agentic AI for Explainable Quantum Chemistry](../../ICML2025/llm_agent/xchemagents_agentic_ai_for_explainable_quantum_chemistry.md)

</div>

<!-- RELATED:END -->
