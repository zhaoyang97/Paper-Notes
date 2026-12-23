---
title: >-
  [论文解读] Scaling Multi-Agent Intelligence with Substrate-Centric Coordination
description: >-
  [ICLR 2027][LLM Agent][多智能体系统] 本文提出以共享基底为中心的异步多智能体协同框架 ScaleMAS，通过带引用关系的消息存储、有界读写操作和基于同行引用的检索排序，在四个智能体基准上以更低推理算力超越主流多智能体基线，并可扩展至 128 个智能体且能容忍成员中途失效。 扩大协作型 LLM 智能体群…
tags:
  - "ICLR 2027"
  - "LLM Agent"
  - "多智能体系统"
  - "基底中心协同"
  - "引用加权检索"
  - "异步通信"
  - "可扩展性"
---

[![在线阅读](https://img.shields.io/badge/%E5%9C%A8%E7%BA%BF%E9%98%85%E8%AF%BB-papernotes.org-1f6feb?style=flat-square&logo=readthedocs&logoColor=white)](https://papernotes.org/ICLR2027/llm_agent/scaling_multi-agent_intelligence_with_substrate-centric_coordination/)  
📖 在 [papernotes.org](https://papernotes.org/ICLR2027/llm_agent/scaling_multi-agent_intelligence_with_substrate-centric_coordination/) 阅读本文：支持目录导航、公式/图表渲染与全站搜索。

# Scaling Multi-Agent Intelligence with Substrate-Centric Coordination

**会议**: ICLR 2027  
**arXiv**: [2610.16120](https://arxiv.org/abs/2610.16120)  
**OpenReview**: [https://openreview.net/forum?id=70D4hbURD3](https://openreview.net/forum?id=70D4hbURD3)  
**领域**: LLM Agent  
**关键词**: 多智能体系统, 基底中心协同, 引用加权检索, 异步通信, 可扩展性  
**网页版**: [https://papernotes.org/ICLR2027/llm_agent/scaling_multi-agent_intelligence_with_substrate-centric_coordination/](https://papernotes.org/ICLR2027/llm_agent/scaling_multi-agent_intelligence_with_substrate-centric_coordination/)  

## 一句话总结
本文提出以共享基底为中心的异步多智能体协同框架 ScaleMAS，通过带引用关系的消息存储、有界读写操作和基于同行引用的检索排序，在四个智能体基准上以更低推理算力超越主流多智能体基线，并可扩展至 128 个智能体且能容忍成员中途失效。

## 研究背景与动机
扩大协作型 LLM 智能体群体规模本应带来更强的集体能力，但现有实证研究普遍观察到推理算力超线性增长、收益递减甚至负收益的现象。作者指出，随着智能体数量 $N$ 增大，现有多智能体系统会暴露出三个不断恶化的痛点：第一，阅读负担随群体规模增长，全互连消息传递（如 Multi-Agent Debate）和中心协调器（如 AOrchestra）会把大量同伴或子智能体输出塞进接收者上下文，容易触发上下文溢出；第二，有效信息被质量未知的中间产物严重稀释，即便限制阅读量，智能体也很难在不断膨胀的共享内容中辨别哪些中间结果可靠；第三，个体故障成为常态，固定工作流（如 MetaGPT、ChatDev）或单点协调器一旦有成员卡死或崩溃，整个系统极易瘫痪。

这些问题的共同根源在于「以智能体为中心（agent-centric）」的设计范式——协同拓扑被硬编码进智能体的提示词、角色分工或消息路由循环里。近期借鉴黑板模型的工作尝试把协同外置到共享上下文（如 DeLM）或共享文件系统中，虽然通过解耦成员依赖缓解了单点故障，但共享上下文依然随人数线性膨胀，而共享文件系统既没有阅读上限也缺乏内容质量信号，前两个瓶颈并未真正解决。

作者从能够支撑数十亿读写者的万维网（Web）中获得启发：网络之所以可扩展，是因为搜索引擎通过返回少量高相关结果框住了读者注意力，而超链接既支持按需溯源，又为页面重要性提供了自然信号（如 PageRank）。**核心 idea：将多智能体协同从智能体内部剥离到任务无关的共享基底（ScaleMAS）中，让异步智能体仅通过发布、搜索和访问三种有界操作读写带引用关系的消息库，并用同行引用权重结合词法相关性自动筛选高质量中间成果。**

## 方法详解

### 整体框架
ScaleMAS 由三部分构成：追加式消息存储库、面向智能体的三种读写操作，以及连接存储与操作的确定性规则。群体中的 $N$ 个智能体运行完全相同的通用脚手架与提示词，不设任何预设角色、不互相点对点通信，也不存在中心调度者；每个智能体除了保留任务自带工具（如网页检索、Lean 编译器、Shell）外，仅额外获得 `publish`、`search`、`visit` 三个基底工具，并在异步循环中自主推进任务，最终各自提交带证据链的答案。

```mermaid
%%{init: {'flowchart': {'rankSpacing': 24, 'nodeSpacing': 28, 'padding': 6, 'wrappingWidth': 400}}}%%
flowchart TD
    A["N 个异步 LLM 智能体<br/>无固定角色，调用任务工具"] -->|写入中间成果| B["强制溯源的写入校验规则<br/>核验引用存在性与 rationale 贡献说明"]
    B -->|校验通过| C["带引用 DAG 的追加式消息存储<br/>顺序编号、不可变持久化"]
    B -.->|校验失败| A
    C -->|同行引用更新与全局衰减| D["基于同行引用与衰减的检索排序<br/>s_m + 归一化 BM25"]
    A -->|按内容检索或按址追踪| E["三操作解耦的异步读写接口<br/>publish / search / visit（每次至多 k 条）"]
    D -->|返回 Top-k 消息与双向引用| E
    E -->|有界上下文注入| A
    A -->|汇总证据链| F["提交最终答案 / 代码补丁"]
```

### 关键设计

**1. 强制溯源的写入校验规则：将随意提及转化为可审计的显式依赖**

在共享消息库中，如果智能体随意填写引用编号或伪造来源，后续读者既无法核验真伪，也会让引用权重失真。为此，ScaleMAS 在 `publish` 写入前执行两条确定性规则：首先，每一条引用必须指向存储库中已存在的消息或任务工具已暴露的资源，这天然保证了引用只能指向时间上更早的节点；其次，消息的 rationale 字段必须显式点名每一条引用并说明其具体贡献（例如某条消息排除了某条路径或提供了某个边界）。任何违反规则的写入都会被直接拒绝并返回违规引用名，存储库不做任何修改。这两条轻量规则是 ScaleMAS 对写作内容的全部约束，无需额外 LLM 裁判即可保证知识谱系可核查。

**2. 带引用 DAG 的追加式消息存储：持久化中间成果并消除成员耦合**

为解决成员中途退出导致进度丢失以及内容反复篡改的问题，存储库 $D$ 被设计为只追加（append-only）、不可编辑删除的消息序列。每条消息记录一项已完成的阶段性工作，包含四个字段：以现在完成时、面向检索词编写的子任务描述 $u$、可被直接复用的阶段产物 $a$、简短推理依据 $r$，以及最多 32 条引用集合 $R$（其中 $u$ 与 $a$ 总长度按基准限制在 256 或 1,024 tokens 内）。由于每条消息按写入顺序获得不可变地址且只能引用先前内容，全部消息自然构成一个仅在最新端生长的有向无环图（DAG）。同时，消息在展示给读者时永远隐藏作者身份与当前权重，迫使智能体依据内容本身与引用链条做判断；而由于消息生命周期独立于生产者，失效智能体仅损失未发布的局部上下文，新加入或重连的智能体也能通过检索迅速跟上群体进度。

**3. 基于同行引用与衰减的检索排序：无需中心裁判自动提纯高质量信息**

随着群体扩大，存储库中会混杂大量死胡同探索、错误假设与高质量线索，仅靠关键词匹配（如纯 BM25）极易被无关或错误的冗余文本淹没。ScaleMAS 借鉴 PageRank 思路，为每条消息维护一个动态引用权重 $s_m \in [0, 1)$：新消息初始权重为 $s_0 = 0$；每当有后续消息引用 $m$ 时（每条引用消息至多触发一次），其权重按比例 $\alpha$ 向 1 移动；而在群体的每一个推进步，所有消息权重统一乘以衰减因子 $\gamma$（实验中 $\alpha = 0.3, \gamma = 0.98$；对外部任务资源的引用不累计权重）：

$$s_m \leftarrow s_m + \alpha(1 - s_m), \qquad s_m \leftarrow \gamma s_m$$

检索时，基底仅对词法相关性为正的消息打分，将引用权重与归一化后的 BM25 检索分相加，按总分降序返回前 $k$ 条（平分时较早消息优先）：

$$\mathrm{score}(q, m) = s_m + \frac{\mathrm{Rel}(q, m)}{\max_{m' \in D} \mathrm{Rel}(q, m')}$$

这种设计使「高引用权重只能重排相关候选、不能把不相关消息强行顶上榜」，同时让真正被同伴持续复用的有效证据自然浮现，而被群体抛弃的旧线索随时间衰减退场。

**4. 三操作解耦的异步读写接口：将单次阅读开销严格锁死在常数上限**

为了打破「群体越大、每个智能体读得越多」的瓶颈，ScaleMAS 把读取模式明确拆成两类按需拉取（pull）操作，而非由发送者推送（push）：当智能体尚不知道哪些成果有用时，调用 `search(q)` 按自由文本检索至多 $k=8$ 条最高分消息；当它在检索结果或引用列表里已经看到目标地址时，调用 `visit(m_1, \dots, m_j)` 定向拉取至多 $k=8$ 条指定消息。两种读操作除返回消息四字段外，还会附带其引用的上游消息以及最多 8 条最近引用它的下游消息（`referenced by`），支持双向沿图跳转。因此，无论群体有 8 个还是 128 个智能体，单次读操作带入上下文的 token 量始终有严格常数上界，智能体的上下文增长仅取决于它自己发起读取的频率。

### 一个完整示例
以论文附录中的 Contradiction Audit x8（Docker 文档）真实运行轨迹为例，可以直观看到异步基底如何完成跨时间、跨智能体的协作：
1. 第 2 步，Agent 0 读到文档片段 128（称安装包体积从 960 MB 缩小到 400 MB），顺手调用 `publish` 将这一数据记录为 `Message 0` 后继续探索其他文档。
2. 第 218 步，Agent 3 读到被篡改的片段 121（称体积从 960 MB 缩小到 720 MB），用该句文本调用 `search` 检索存储库，排在第 1 位的结果正是 200 多步前发布的 `Message 0`。
3. Agent 3 随即读取片段 128 核实原文，确认两者矛盾后发布 `Message 230`（同时引用 `Message 0` 与两个片段，并在 rationale 中逐字摘录冲突句）。
4. 后续 Agent 1 与 Agent 2 在检索相关主题时，得益于 `Message 230` 积累的引用权重，该消息被排进前 8 条结果（第 5、6 位；若去掉引用权重则会落榜），最终 4 个智能体中有 3 个正确提交了该矛盾对，而单智能体完全漏掉了这一跨文件冲突。

## 实验关键数据

### 主实验
作者在四个差异显著的智能体基准上评测 ScaleMAS：检索密集型的 **BrowseComp-Plus**（100 题）、形式化推理密集型的 **FATE**（Lean 4 定理证明，FATE-M/H 各 100 题）、多步代码修复 **SWE-bench Verified**（100 例），以及本文新构建的 **Contradiction Audit**（覆盖 16 个开源项目 12,240 个文档文件，每库注入 20 对自然且非平凡的事实矛盾；x4 含 160 片段，x8 含 320 片段）。除 Contradiction Audit 报告平均召回比例外，其余三项报告 Pass@N（与基线共享相同脚手架、步数预算与历史摘要机制）。

| 基准（模型） | 群体规模 / 算力口径 | ScaleMAS | Parallel ReAct | MAD | DeLM | 关键对比说明 |
|---|---|---|---|---|---|---|
| BrowseComp-Plus (Qwen3.5-9B) | $N=1 \to 16$ | 38.1% $\to$ 65.3% | 各规模均低于本文 | 28%–32% | 26.0% ($N=16$) | 约 20M tokens/题时，8 个 ScaleMAS (60.0%) 远超 16 个 DeLM (26.0%) |
| FATE-M (Qwen3.5-9B) | $N=1 \to 16$ | 24.0% $\to$ 56.0% | 各规模均低于本文 | $N=32$ 后下滑 | $N=128$ 低于 $N=8$ | 扩至 $N=128$ 时 ScaleMAS 稳步收敛至近 60% |
| SWE-bench Verified (Qwen3.5-9B) | 达到 80.0% 所需规模 | 80.0% ($N=4$, 15.3M) | 80.0% ($N=8$, 28.3M) | — | — | 达成同等 80.0% 解决率仅需约一半 token 消耗 |
| Contradiction Audit x4 (Qwen3.5-9B) | $N=1 \to 16 \to 128$ | 4.1% $\to$ 29.4% $\to$ 50.9% | 各规模均低于本文 | $\le$ 7% | $\le$ 7% | 每次人数翻倍均持续提升，MAD/DeLM 全程卡死在 7% 以下 |
| BrowseComp-Plus (Claude-5-Sonnet) | ~3.5M tokens/题 | 79.8% ($N=8$) | 72.0% ($N=4$) | 73.0% ($N=8$) | — | 同等推理预算下领先所有基线 |
| Contradiction Audit x8 (Claude-5-Sonnet) | $N=1 \to 8$ | 10.6% $\to$ 57.5% | — | — | — | 规模增大时相对所有基线的优势进一步拉大 |

（注：主结果曲线主要以散点折线图呈现，上表汇总了论文正文明确给出的关键数值；AOrchestra 由中心协调器动态决定子智能体数量，在相同算力点上同样落后于 ScaleMAS。）

### 消融实验
**1. 跨智能体通信消融（4 个 Qwen3.5-9B 智能体，Table 2）**

| 配置 | BrowseComp-Plus (%) | FATE-M (%) | SWE-bench Verified (%) | Contradiction Audit x4 (%) | 说明 |
|---|---|---|---|---|---|
| ScaleMAS（完整共享基底） | **55.1** | **42.0** | **80.0** | **10.0** | 完整跨智能体读写协同 |
| Private substrate（按作者隔离） | 46.8 | 38.0 | 71.6 | 6.6 | 仅读自己发布的消息，移除跨成员复用 |
| w/o substrate（独立 ReAct） | 38.0 | 36.0 | 68.0 | 8.1 | 完全无外部消息存储与通信 |

**2. 检索排序中引用权重消融（8 个 Qwen3.5-9B 智能体，Section 3.5）**

| 排序配置 | BrowseComp-Plus (%) | Contradiction Audit x4 (%) | FATE-M (%) | 说明 |
|---|---|---|---|---|
| 标准排序（BM25 + 引用权重） | **60.0** | **23.1** | **49.0** (2.7M tokens) | 准确率最高且推理 token 更省 |
| 仅 BM25（去掉引用权重） | 40.8 | 9.7 | 42.0 (5.7M tokens) | 掉点显著，FATE-M 上读取 token 翻倍 |
| 随机排序（匹配消息内随机） | 与仅 BM25 相当 | 与仅 BM25 相当 | 与仅 BM25 相当 | 说明纯词法匹配几乎无法替代引用权重 |

### 关键发现
- **引用权重是检索质量的决定性因素**：在 $N=8$ 时移除引用权重，BrowseComp-Plus 骤降 19.2 个百分点，Contradiction Audit x4 更是从 23.1% 跌至 9.7%，且纯 BM25 的效果甚至与随机排序相差无几，说明群体规模扩大后词法相似度本身不足以区分真假线索。
- **同行引用自发完成数据策展与隐式分工**：在 BrowseComp-Plus 全部运行中，处于被引用次数最高五分位的消息有 85% 落在正确答案的证据链上（最低五分位仅 29%），且提及真实黄金证据文档的消息所获他引次数约为普通消息的 2 倍；同时，正确答案引用了「提交者自己从未打开过、由同伴发现的黄金文档」的比例从 $N=2$ 时的 9% 升至 $N=8$ 时的 24%。
- **群体越大，个体反而做得越少**：随着人数增加，单个智能体平均提交轮次显著下降（如 BrowseComp-Plus 上 Qwen3.5-9B 从 304 轮降至 205 轮，Claude-5-Sonnet 从 150 轮降至 94 轮），减少的开销主要来自外部任务工具调用，而检索共享基底的次数增加——说明智能体在复用同伴成果而非重复劳动。
- **极强的成员故障与动态掉线容错能力**：在 Contradiction Audit x4 上加入 1 个每步必错的故障智能体，7 个健康 + 1 个故障的 ScaleMAS 依然取得 19.4%，与 7 个健康智能体完全持平，而 DeLM 跌至 1% 以下；在每步以概率 $p$ 随机掉线的压力测试中，即使 $p=0.8$（平均每 5 步缺席 4 步），8 个 ScaleMAS 在 FATE-M 上仍能解出 22.0%（单智能体仅 2.0%），而中心协调式的 AOrchestra 在 $p=0.2$ 时即损失过半分数。

## 亮点与洞察
- **用「读者控流」取代「发送者推送」**：以往优化多智能体通信大多在既定拓扑上压缩单条消息或剪枝边，而 ScaleMAS 从根本上把上下文预算控制权交给读者（拉取上限 $k$ 条），这与 Web 搜索引擎解决信息过载的底层逻辑一脉相承，极易迁移到任意长程多智能体框架中。
- **极简确定性规则激发六种涌现协同**：系统没有任何角色分工、路由算法或 LLM 裁判，仅靠「引用必存在 + rationale 必说明 + 引用加权排序」三条规则，就在案例中自发涌现出接力（relay）、纠错（correction）、引用择优、证明分治、跨智能体匹配与成果采纳六种协作形态。
- **Contradiction Audit 是极具价值的规模化评测基准**：通过固定 20 对高质量跨/同文件矛盾并按 $40n$ 线性填充干扰文档，它能在不改变任务性质的前提下平滑调节信息稀释度，很好地暴露了传统全读式多智能体系统在大规模场景下的崩塌。

## 局限与展望
- **仅停留在推理期协同，尚未进行端到端训练**：论文明确指出，当前 ScaleMAS 仅作为推理期脚手架使用，依赖现有模型的原生工具调用与指令遵循能力；未来可通过强化学习或轨迹微调专门训练智能体更好地撰写可检索的 `sub_task`、把握发布粒度与何时检索。
- **评测指标以 Pass@N 为主，回避了最终答案聚合问题**：除 Contradiction Audit 外，三个第三方基准采用 Pass@N（只要群体中有人答对即计分），虽然通过对比 Parallel ReAct 剥离了单纯采样增益，但在实际部署中仍需要配套的共识选择或验证机制来确定最终输出。
- **词法检索与静态超参的潜在天花板**：当前基底使用 BM25（依赖精确词面重合，因此提示词专门叮嘱写准确检索词），在跨表述、语义等价但措辞不同的任务中可能漏检；引入混合稠密检索或自适应衰减系数 $\gamma$，以及测试超过 128 个智能体时的噪声累积与错误共识放大（echo chamber）风险，都是值得探索的方向。

## 相关工作与启发
- **vs Multi-Agent Debate (MAD) / 拓扑通信方法（如 G-Designer、GPTSwarm）**：它们通过全互连或学习通信图决定「谁发给谁」，但信息是否进入上下文仍由发送方或静态边决定，阅读量随度增长；ScaleMAS 让发送方与接收方彻底解耦，由接收方按需检索并受常数 $k$ 约束，在算力与扩展性上优势明显。
- **vs 中心协调式编排（如 AOrchestra、Magentic-One）**：中心调度器能做显式任务分解，但所有子结果回流导致主智能体上下文受限且存在严重单点故障（$p=0.2$ 掉线即腰斩）；ScaleMAS 放弃显式分工，依靠共享基底实现容错与隐式协作，不过在强依赖严格串行审批流的场景下，中心编排可能仍有可控性优势。
- **vs 黑板式共享上下文 / 共享文件系统（如 DeLM、CORAL）**：传统 LLM 黑板虽然解耦了成员依赖，但全量读取共享上下文仍会随群体规模溢出，而普通文件系统缺少质量排序信号；ScaleMAS 可以看作给黑板装上了「带引用图与 PageRank 排序的搜索引擎」，补齐了规模化的最后两块拼图。

## 评分
- 新颖性: ⭐⭐⭐⭐⭐ 将 Web 搜索与超链接引用权重引入多智能体协同基底，设计极简却直击规模化三大痛点，令人耳目一新。
- 实验充分度: ⭐⭐⭐⭐⭐ 覆盖 4 类差异化任务、双骨干模型、扩至 128 个智能体、故障/掉线压力测试、双维消融与 8 个详实案例，证据链非常扎实。
- 写作质量: ⭐⭐⭐⭐⭐ 问题抽象精准，方法描述克制清晰，附录中的基准构建细节与真实协同案例可读性极高。
- 价值: ⭐⭐⭐⭐⭐ 为突破多智能体系统的「人多反降」魔咒提供了通用、低成本且无需重训的工程范式，并贡献了可扩展的 Contradiction Audit 基准。

<!-- RELATED:START -->

<div class="related-papers" markdown="1">

## 相关论文

- [\[ICLR 2027\] JIT-Agent: Scaling Harness Intelligence via Just-in-Time Harness Evolution](jit-agent_scaling_harness_intelligence_via_just-in-time_harness_evolution.md)
- [\[NeurIPS 2026\] Economy of Minds: Emerging Multi-Agent Intelligence with Economic Interactions](../../NeurIPS2026/llm_agent/economy_of_minds_emerging_multi_agent_intelligence_with_economic_interactions.md)
- [\[ICLR 2027\] Prompted Identity Degrades Cooperation in Multi-Agent LLM Systems](prompted_identity_degrades_cooperation_in_multi-agent_llm_systems.md)
- [\[ACL 2025\] METAL: A Multi-Agent Framework for Chart Generation with Test-Time Scaling](../../ACL2025/llm_agent/metal_a_multi-agent_framework_for_chart_generation_with_test-time_scaling.md)
- [\[CVPR 2026\] EpiAgent: An Agent-Centric System for Ancient Inscription Restoration](../../CVPR2026/llm_agent/epiagent_agent_centric_system_for_ancient_inscription_restoration.md)

</div>

<!-- RELATED:END -->
