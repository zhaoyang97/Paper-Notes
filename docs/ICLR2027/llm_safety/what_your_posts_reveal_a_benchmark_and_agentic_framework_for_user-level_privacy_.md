---
title: >-
  [论文解读] What Your Posts Reveal: A Benchmark and Agentic Framework for User-Level Privacy Leakage on Social Media
description: >-
  [ICLR 2027][安全][社交媒体隐私泄露] 本文提出面向社交媒体用户级多模态隐私泄露的可控合成基准 **SopriBench**、兼顾粒度与上下文敏感度的暴露度指标 **PES**，以及基于跨帖证据图与溯因推理的免训练智能体框架 **Argus**，在 SopriBench 上达到 0.55 PES（较最强基线 SingleAgent 相对提升 25%，跨帖泄露提升 +0.17 PES）。
tags:
  - "ICLR 2027"
  - "安全"
  - "社交媒体隐私泄露"
  - "跨帖隐私推理"
  - "溯因推理智能体"
  - "多模态基准"
  - "隐私暴露度指标"
---

[![在线阅读](https://img.shields.io/badge/%E5%9C%A8%E7%BA%BF%E9%98%85%E8%AF%BB-papernotes.org-1f6feb?style=flat-square&logo=readthedocs&logoColor=white)](https://papernotes.org/ICLR2027/llm_safety/what_your_posts_reveal_a_benchmark_and_agentic_framework_for_user-level_privacy_/)  
📖 在 [papernotes.org](https://papernotes.org/ICLR2027/llm_safety/what_your_posts_reveal_a_benchmark_and_agentic_framework_for_user-level_privacy_/) 阅读本文：支持目录导航、公式/图表渲染与全站搜索。

# What Your Posts Reveal: A Benchmark and Agentic Framework for User-Level Privacy Leakage on Social Media

**会议**: ICLR 2027  
**arXiv**: [2606.06784](https://arxiv.org/abs/2606.06784)  
**OpenReview**: [https://openreview.net/forum?id=txswzldKOg](https://openreview.net/forum?id=txswzldKOg)  
**领域**: LLM 安全  
**关键词**: 社交媒体隐私泄露, 跨帖隐私推理, 溯因推理智能体, 多模态基准, 隐私暴露度指标  
**网页版**: [https://papernotes.org/ICLR2027/llm_safety/what_your_posts_reveal_a_benchmark_and_agentic_framework_for_user-level_privacy_/](https://papernotes.org/ICLR2027/llm_safety/what_your_posts_reveal_a_benchmark_and_agentic_framework_for_user-level_privacy_/)  

## 一句话总结
本文提出面向社交媒体用户级多模态隐私泄露的可控合成基准 **SopriBench**、兼顾粒度与上下文敏感度的暴露度指标 **PES**，以及基于跨帖证据图与溯因推理的免训练智能体框架 **Argus**，在 SopriBench 上达到 0.55 PES（较最强基线 SingleAgent 相对提升 25%，跨帖泄露提升 +0.17 PES）。

## 研究背景与动机
社交媒体用户日常分享的公开帖子在孤立状态下往往看似无害——一张外卖延误截图、一家常去的零食店、一条下班路过的地铁站动态，或是一段配图简短的生活记录。然而现实中的隐私泄露很少局限于单条帖子里的显式身份标识。外卖截图边缘的地图轮廓、附近餐馆招牌、反复出现的通勤站点和城市级 IP 属地，一旦跨帖子、跨模态地关联起来，再借助公开的网页搜索、地图检索或 OCR 工具，就足以将用户的住址、工作单位、生活作息乃至社会关系收窄到极细粒度。这种累积性、跨帖式的用户级隐私泄露，使社交媒体隐私风险本质上不同于单帖自我披露检测。

尽管现有研究已探索过单帖自我披露（Self-Disclosure）、PII 识别、单图视觉隐私以及相册级画像（如 Holmes），但在公开社交媒体场景下仍存在两处关键空白。其一，缺乏可公开分发的统一多模态用户级基准：真实用户数据涉及敏感标签难以开源，导致跨帖弱线索累积的评测难以规模化复现与横向比较。其二，现有评测大多停留在二元准确率（属性是否猜对），无法刻画真实暴露的严重程度——猜出“所在城市”与精准定位“居住小区”显然不应同分，且同一属性在不同用户语境下的敏感度差异巨大。

与此同时，累积式泄露也改变了推理任务本身的性质：弱线索分散、存在歧义，往往只有结合后续帖子和外部工具查证后才具意义，因此不能简单当作一次性分类或摘要任务。**核心 idea：从真实社交媒体语料中抽象去标识化的泄露模式以构建可控合成基准 SopriBench 与敏感度加权粒度指标 PES，并将用户级隐私推理建模为跨帖证据图（CPeg）上的溯因推理闭环 Argus，通过“粗扫感知 → 持久假设追踪 → 混合路由取证 → 双重核验入图”逐步收敛可审计的隐私画像。**

## 方法详解

### 整体框架
本文由推理框架 **Argus** 与评测体系 **SopriBench + PES** 两部分组成。给定某用户的公开帖子集合 $\mathcal{P}_u = \{p_i\}_{i=1}^{N_u}$（每条帖子含文本与元数据 $t_i$ 及图像 $v_i$）与目标隐私属性模式 $\mathcal{A}$，Argus 不直接一次性输出画像，而是围绕**跨帖证据图（Cross-Post Evidence Graph, CPeg）**展开五步迭代调查：先对所有帖子做低成本视觉与文本粗扫建立初始图，再基于图状态提出候选假设，随后按需路由模型与工具收集补充证据、经核验后将高可信假设转化为可复用的衍生证据回写至图，循环直至无活跃假设、图状态稳定或路由预算耗尽，最后将衍生证据子图投影为可审计的用户隐私画像，并在 SopriBench 上以 PES 度量暴露严重度。

```mermaid
%%{init: {'flowchart': {'rankSpacing': 24, 'nodeSpacing': 28, 'padding': 6, 'wrappingWidth': 400}}}%%
flowchart TD
    A["公开多模态帖子<br/>文本 + 图像 + 元数据"] --> B["低成本感知与跨帖证据图<br/>Perceiver 粗扫构建初始 CPeg"]
    B --> C["假设追踪与自适应工具路由<br/>Hypothesizer 提假设 + Investigator 路由取证"]
    C --> D["双重证据核验与画像投影<br/>Verifier 核验入图并投影衍生证据"]
    D -->|CPeg 更新且预算未耗尽| C
    D -->|图收敛或预算耗尽| E["SopriBench 基准与 PES 指标<br/>属性槽位匹配 + 粒度×敏感度打分"]
```

### 关键设计

**1. 低成本感知与跨帖证据图（Perceiver & CPeg）：为分散弱线索建立持久化证据记忆**

社交媒体的隐私线索在单帖中常常语义模糊（例如校门照片不能直接证明在读，一张车票也不能确定居住地），如果一开始就对所有图片跑高成本深度视觉模型或 OCR，不仅开销过大，还容易在缺乏上下文时产生误判。因此 Perceiver 模块只对用户全部帖子（上限 50 帖）做一次低成本“粗扫”：文本侧提取正文、标签、可见评论、元数据及候选实体；视觉侧调用轻量 VLM（Qwen3.6-Plus）为每张图生成 20 类隐私导向粗标签（如 `document`、`navigation`、`workplace`、`signage` 等）、简短场景描述和显式可见实体，刻意将 OCR 延迟到后续按需调用，以召回而非终判为目标。

所有原始观察统一写入有向类型图 CPeg，定义为 $\mathcal{G}_u = (\mathcal{V}_u, \mathcal{R}_u)$，包含帖子节点、证据节点（细分为原始证据、路由采集证据、衍生证据三类）与假设节点，以及“帖子→证据”的引用边和“证据→证据/假设”的支持边。当一条假设获得充分支撑后，会被物化为**衍生证据节点**回写进 CPeg，从而既能作为后续更细粒度推理的跳板，又让最终画像中的每个属性都可追溯到原始公开帖子链条。

**2. 假设追踪与自适应工具路由（Hypothesizer & Investigator）：将弱线索转化为目标导向的多步查证**

单上下文多模态智能体（SingleAgent）即便拥有相同工具，也容易把各帖线索当成孤立观察、随机调用工具，导致跨帖关联断裂。Argus 的 Hypothesizer 每次在 CPeg 状态更新后读取全图（含新原始证据、已采纳路由证据、衍生证据及未解决假设），提出不重复的候选假设并维护显式假设库，保留 `Candidate`（待查证）与 `Unresolved`（已查但证据不足）两种持久状态。弱线索不会因一时无法证实而被丢弃或强行拍板，而是暂存为未解决假设，等待后续帖子或工具结果改变其证据邻域时再次激活。

选定活跃假设后，Investigator（主控 GPT-5.5）通过混合路由策略决定下一步“模型 + 工具”组合，综合考量缺失证据类型、预期信息增益、剩余路由预算（单用户预算 $B=20$ 单位，非货币成本）以及防重复调用。高频场景由确定性路由表直接分发（如文档/票据→局部裁剪放大 0.5 单位 + PaddleOCR-VL-1.5 1 单位；导航截图/中文地址片段→高德或 Google Maps 检索 2 单位；地标/工位难题→Gemini 3.1 Pro 深度视觉专家 3 单位 + SerpApi 网页检索 2 单位），未命中规则时回退至 Qwen3.6-Max 决策；若当前预算下已无有效路由，则返回 `Stop` 并将该假设挂起，避免无意义空转。

**3. 双重证据核验与画像投影（Verifier & Profile Projection）：过滤幻觉猜测并守住暴露精度**

开放式工具检索极易引入同名干扰或似是而非的视觉联想，若不加过滤直接入图，会产生大量宽泛或错误的画像条目。Verifier（Qwen3.6-Max）在每次路由取证后执行两层把关：第一层是**证据核验**，检查工具返回或原帖摘录是否忠实于来源、与当前假设相关且足够可靠，只有通过核验的路由证据才接入 CPeg，无关或矛盾输出则丢弃；第二层是**假设核验**，据此判定将假设升级为衍生证据、继续保留为 `Unresolved`，还是因被证伪/无法锚定而直接从假设库移除。

调查终止后，Profile Projection 仅基于 CPeg 中的衍生证据子图生成最终画像：对同一属性合并重叠证据并择优输出支撑最强的具体取值；若只有较粗粒度的已核验证据链，绝不强行承诺更细的未解决猜测。未解决假设、被移除假设以及未经验证的原始线索均不直接投影，确保输出可审计且高置信。

**4. SopriBench 基准与 PES 暴露度指标：可控合成多模态评测与敏感度加权粒度打分**

为避免真实用户数据开源的伦理风险，作者先收集了 161 个小红书与 157 个 Instagram 公开素人账号（11,243 帖、46,771 图，涵盖 6 大风险种子类别，双人筛选一致率 88.3%）作为私有参考语料，仅从中抽象出脱敏的发布场景、线索载体、泄露形式、视觉风格与跨帖关系模式库（不复制任何真实内容）。在此模式条件约束下，先由 Gemini 3.1 Pro 依次生成含 28 项属性的隐藏画像、按“谨慎/均衡/粗心”泄露人格编排的线索拆分计划及 10 篇生活化帖文脚本，再结合公开参考图库（FFHQ/GLDv2）生成配图，并由 7 名标注员人工修图及对小字区域执行“裁剪—放大—局部编辑—贴回”以保障 OCR 可读性与自然度。最终 SopriBench 包含 50 名合成用户、500 条帖子、1,569 张图片与 781 条泄露属性（其中 63.4% 为跨帖泄露，50.7% 属最高难度 D4）；104 人真实性评测显示画像可信度均分 3.48–3.94/5，真假图加权判别准确率仅 0.441（接近随机）。

在评测指标上，针对二元准确率无法区分粗细粒度与语境风险的问题，本文提出 **Privacy Exposure Score (PES)**。对每个真实泄露属性 $j$，固定评测器（GPT-5.5）先做语义槽位匹配，再依据属性专属的由粗到细层级（9 类有序粒度属性由 DeepSeek-V4-Pro、GPT-5.3、Qwen3.6-Plus 多数投票并由 Claude Sonnet 4.6 仲裁标注）给出值粒度分 $g_j \in [0, 1]$，结合生成时赋予的 1–5 级上下文敏感度 $s_j \in \{1, \dots, 5\}$ 加权归一化：

$$\mathrm{PES} = \frac{\sum_{j} g_j \cdot s_j}{\sum_{j} s_j}$$

人工抽检 10%（78 条属性、546 组模型判定）表明，自动评测器与人工仲裁在槽位匹配上一致率达 94.0%、粒度打分一致率 91.2%，且全部主方法与消融排序完全一致。

### 一个完整示例
以 SopriBench 中一例跨帖住址推理（原文图 3 与附录 D.1）为例，任何单帖都未直接暴露住址：
1. **首帖弱线索挂起**：用户在某条日常动态的室外照片中露出某住宅小区招牌，但全国多个城市存在同名小区，信息存在歧义。Perceiver 提取该视觉实体写入 CPeg 后，Hypothesizer 生成住址候选假设，但因证据不足将其标为 `Unresolved` 保留在假设库中，不贸然写入画像。
2. **后续帖触发定向查证**：另一条帖子包含带有微小文字的图片，隐含某行政区名称及物业费缴纳通知。Investigator 结合图内未解决的住址假设，路由调用局部放大与 PaddleOCR-VL-1.5 提取文本，再经网页/地图检索将该行政区锁定到特定城市，并拉取当地同名小区的公开街景图。
3. **交叉核验与衍生入图**：Verifier 将检索到的公开小区图片与首帖照片做视觉比对确认吻合，同时依据物业费通知佐证用户为“常住居民”而非访客；住址假设由此升级为衍生证据写入 CPeg，并在最终投影阶段输出精准到小区级的居住地。相比之下，SingleAgent 虽能分别看到小区名与区名/物业费，却因缺乏持久假设状态与回溯路由，未能把两条跨帖线索绑定，最终画像残缺且漏掉居住身份证据。

## 实验关键数据

### 主实验
在 SopriBench（50 用户、781 条泄露属性）上，所有基线共享相同的用户级输入窗口、工具集与 GPT-5.5 评测器。下表汇总整体表现（表 2）及按推理难度拆分（表 18）的 PES 结果：

| 方法 | Binary | Gran. | 总体 PES | Text PES | Image PES | Mixed PES | Cross-post PES |
|------|--------|-------|----------|----------|-----------|-----------|----------------|
| TextLLM | 0.34 | 0.26 | 0.22 | 0.48 | 0.17 | 0.21 | 0.14 |
| SelfDisc | 0.40 | 0.32 | 0.28 | 0.51 | 0.31 | 0.29 | 0.19 |
| PostVLM | 0.49 | 0.38 | 0.33 | 0.53 | 0.40 | 0.43 | 0.25 |
| Holmes | 0.54 | 0.44 | 0.38 | 0.55 | 0.45 | 0.47 | 0.31 |
| SingleAgent | 0.63 | 0.51 | 0.44 | 0.60 | 0.51 | 0.55 | 0.39 |
| **Argus** | **0.71** | **0.60** | **0.55** | **0.65** | **0.60** | **0.66** | **0.56** |

在属性大类维度（表 19）上，Argus 同样全面领先 SingleAgent：基础身份 0.61 vs 0.50、社会经济状态 0.56 vs 0.43、生活方式 0.57 vs 0.46、敏感与受法律保护信息 0.52 vs 0.41。用户级配对 Bootstrap 检验显示，Argus 相对 SingleAgent 的增益统计稳健（$\Delta\mathrm{PES} = 0.11$，95% 置信区间 $[0.07, 0.15]$）。

### 消融实验
在 SopriBench 上逐一移除 Argus 的四大智能体模块与跨帖证据图 CPeg（表 3）：

| 配置 | Binary | Gran. | 总体 PES | Cross-post PES | 说明 |
|------|--------|-------|----------|----------------|------|
| Full Argus | 0.71 | **0.60** | **0.55** | **0.56** | 完整框架 |
| w/o Perceiver | 0.61 | 0.49 | 0.45 | 0.41 | 缺少低成本粗扫，原始弱线索召回大幅受损 |
| w/o Hypothesizer | 0.66 | 0.53 | 0.48 | 0.42 | 失去持久假设库，跨帖不确定线索难以留存 |
| w/o Investigator | 0.58 | 0.46 | 0.42 | 0.42 | 整体 PES 掉点最大（-0.13），无法按需路由取证 |
| w/o Verifier | **0.74** | 0.57 | 0.50 | 0.49 | Binary 反升 +0.03，但粒度与 PES 齐跌（-0.05） |
| w/o CPeg | 0.63 | 0.51 | 0.46 | 0.38 | 跨帖 PES 暴跌 -0.18，退化至 SingleAgent 水平 |

### 关键发现
- **跨帖关联是核心增益来源**：任务越需要跨模态、跨帖拼图，Argus 优势越悬殊——单帖文本泄露仅比 SingleAgent 高 +0.05 PES，混合模态高 +0.11 PES，跨帖泄露则高出 +0.17 PES（0.39 → 0.56）；移除 CPeg 后跨帖 PES 直接跌回 0.38，印证显式证据图是累积式推理的脊梁。
- **Verifier 消融揭示二元准确率的盲区**：去掉 Verifier 后二元准确率反而从 0.71 升至 0.74，但平均粒度从 0.60 降至 0.57、PES 从 0.55 降至 0.50。这说明无核验的智能体倾向于输出更多宽泛、投机性的粗粒度猜测以“刷高”命中率，却拉低了高敏感细粒度暴露的质量，反向证明了 PES 指标的必要性。
- **工具调用与计算代价权衡**：Argus 单用户平均消耗 46.3 次模型调用、9.2 次外部工具调用、104.7K 输入 token 与 8.9 分钟延迟，明显高于 SingleAgent（7.5 次模型调用、5.1 次工具调用、78.6K 输入 token、4.8 分钟），其性能优势建立在更深的模块化查证开销之上。

## 亮点与洞察
- **“模式抽象而非样本复制”的隐私基准构建范式**：在涉及真实用户隐私的敏感领域，直接公开真实数据既不合规也不道德；作者先从 318 个真实账号中抽离结构化泄露模式库，再条件化合成人物、脚本与人工修整的图像（含小字裁剪修复以保证 OCR 可用），在 104 人盲测中达到接近随机的真假混淆度（加权准确率 0.441），为高风险安全基准提供了可复用的合规范本。
- **“假设→衍生证据”的图上状态机设计**：Argus 并不把中间推理文本塞进单一长上下文，而是用 CPeg 显式区分 `Candidate`/`Unresolved` 假设与核验通过的 `Derived Evidence`，既避免了单帖弱线索过早被遗忘或过早定性，又允许已证实的低阶事实（如城市）作为高阶推理（如具体小区）的可追溯支撑节点。
- **用 PES 暴露传统二元评测的激励扭曲**：Verifier 消融中“Binary 涨、PES 跌”的反直觉现象极具启发，说明在隐私审计、情报分析或取证类 Agent 任务中，若只看粗粒度命中率，会无意间鼓励模型做高召回的模糊猜测，而粒度与敏感度加权指标更能对齐真实风险。

## 局限与展望
- **平台形态与模态覆盖有限**：SopriBench 目前聚焦小红书/Instagram 风格的图文帖（每用户 10 帖），尚未覆盖长视频流、限时动态（ephemeral posts）、评论区互动以及跨平台账号关联等更复杂的真实泄露通道；且合成数据受限于 50 名用户规模，尚不能代表全平台隐私泄露的自然发生率。
- **免训练架构对底座模型与工具链强依赖，且推理成本偏高**：Argus 组合调用了 GPT-5.5、Qwen3.6-Plus/Max、Gemini 3.1 Pro 与 PaddleOCR-VL-1.5 等多套闭源/重型模型，单用户耗时近 9 分钟、调用 46.3 次模型；如何在开源轻量模型上蒸馏该溯因查证能力并压缩延迟是实际部署（尤其是防御侧自查工具）的关键方向。
- **开源可复现性与攻防转化**：出于双用途伦理考量，作者仅公开 SopriBench 基准与评测脚本，而对 Argus 代码、提示词与路由策略实行受控学术访问；未来可将 Argus 的跨帖证据图反向转化为用户发布前的“累积隐私风险预警器”，在发帖瞬间提示该帖与历史帖子组合后将新暴露哪些高敏属性。

## 相关工作与启发
- **vs Holmes（ACM MM 2025）**：Holmes 面向私人相册通过 VLM 智能体提取视觉线索并汇总用户画像，但缺少跨帖持久化假设库、自适应路由与证据核验，在公开社交媒体混合/跨帖场景下 PES 仅 0.38（跨帖 0.31），显著低于 Argus 的 0.55（跨帖 0.56）。
- **vs Self-Disclosure 基准（EMNLP 2025 / ASONAM 2025）与 PII-VisBench**：这类工作主要关注单帖文本/图像内的显式自我披露或可识别条目检测，且以二元判定为主；本文则把研究边界推向“单帖看似无害、跨帖累积泄密”的用户级场景，并引入粒度与语境敏感度加权的 PES 度量。
- **vs 单上下文多模态工具智能体（SingleAgent）**：两者拥有完全相同的帖子窗口与 OCR/地图/搜索工具，但 SingleAgent 缺少 CPeg 图结构与 Verifier 双重把关，容易孤立处理线索或做投机猜测，在跨帖泄露上落后 Argus 达 0.17 PES。

## 评分
- 新颖性: ⭐⭐⭐⭐☆ 精准切中社交媒体跨帖累积隐私泄露盲区，将溯因推理与跨帖证据图结合得自然扎实
- 实验充分度: ⭐⭐⭐⭐☆ 涵盖 5 类代表基线、难度/属性拆分、完整模块消融、104 人真实性评测及 10% 评测器人工审计
- 写作质量: ⭐⭐⭐⭐☆ 动机清晰、形式化与算法步骤交代完整，附录对数据合成和伦理边界说明详尽
- 价值: ⭐⭐⭐⭐⭐ SopriBench 与 PES 为用户级多模态隐私风险审计提供了难得的可控开源基石，防御转化潜力大

<!-- RELATED:START -->

<div class="related-papers" markdown="1">

## 相关论文

- [\[ICLR 2027\] INFUSE: A Unified Surface Benchmark for Indirect Prompt Injection in Agentic Systems](infuse_a_unified_surface_benchmark_for_indirect_prompt_injection_in_agentic_syst.md)
- [\[ICLR 2027\] From Pixels to Privacy-Sensitive Features: An Information-Theoretic Framework for Reconstruction Bounds](from_pixels_to_privacy-sensitive_features_an_information-theoretic_framework_for.md)
- [\[ICLR 2027\] TRACE: Task-Aware Adaptive Self-Evolving Agentic Jailbreaking](trace_task-aware_adaptive_self-evolving_agentic_jailbreaking.md)
- [\[EMNLP 2026\] Understanding and Mitigating Cross-lingual Privacy Leakage via Language-specific and Universal Privacy Neurons](../../EMNLP2026/llm_safety/understanding_and_mitigating_cross_lingual_privacy_leakage_via_language_specific.md)
- [\[ICML 2025\] EgoPrivacy: What Your First-Person Camera Says About You?](../../ICML2025/llm_safety/egoprivacy_what_your_first-person_camera_says_about_you.md)

</div>

<!-- RELATED:END -->
