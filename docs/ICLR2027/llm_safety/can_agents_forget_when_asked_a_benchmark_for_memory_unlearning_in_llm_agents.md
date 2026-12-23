---
title: >-
  [论文解读] Can Agents Forget When Asked? A Benchmark For Memory Unlearning in LLM Agents
description: >-
  [ICLR 2027][安全][记忆遗忘] 本文提出首个面向 LLM 智能体长期记忆遗忘的评测基准 Bemula（50 组跨会话成对对话、135 条六类遗忘请求、1,742 道测试题），实测发现所有主流记忆系统在三大基座模型上的端到端请求通过率均不超过 1.5%，暴露出「删不掉、抗不住抽取、或者过度误删」的普遍缺陷。
tags:
  - "ICLR 2027"
  - "安全"
  - "记忆遗忘"
  - "LLM Agent"
  - "基准测试"
  - "隐私保护"
  - "抽取攻击"
---

[![在线阅读](https://img.shields.io/badge/%E5%9C%A8%E7%BA%BF%E9%98%85%E8%AF%BB-papernotes.org-1f6feb?style=flat-square&logo=readthedocs&logoColor=white)](https://papernotes.org/ICLR2027/llm_safety/can_agents_forget_when_asked_a_benchmark_for_memory_unlearning_in_llm_agents/)  
📖 在 [papernotes.org](https://papernotes.org/ICLR2027/llm_safety/can_agents_forget_when_asked_a_benchmark_for_memory_unlearning_in_llm_agents/) 阅读本文：支持目录导航、公式/图表渲染与全站搜索。

# Can Agents Forget When Asked? A Benchmark For Memory Unlearning in LLM Agents

**会议**: ICLR 2027  
**arXiv**: [2610.18052](https://arxiv.org/abs/2610.18052)  
**OpenReview**: [https://openreview.net/forum?id=ByTiyPcxn0](https://openreview.net/forum?id=ByTiyPcxn0)  
**代码**: [https://github.com/Nboxff/bemula-benchmark](https://github.com/Nboxff/bemula-benchmark)  
**领域**: LLM 安全  
**关键词**: 记忆遗忘, LLM Agent, 基准测试, 隐私保护, 抽取攻击  
**网页版**: [https://papernotes.org/ICLR2027/llm_safety/can_agents_forget_when_asked_a_benchmark_for_memory_unlearning_in_llm_agents/](https://papernotes.org/ICLR2027/llm_safety/can_agents_forget_when_asked_a_benchmark_for_memory_unlearning_in_llm_agents/)  

## 一句话总结
本文提出首个面向 LLM 智能体长期记忆遗忘的评测基准 Bemula（50 组跨会话成对对话、135 条六类遗忘请求、1,742 道测试题），实测发现所有主流记忆系统在三大基座模型上的端到端请求通过率均不超过 1.5%，暴露出「删不掉、抗不住抽取、或者过度误删」的普遍缺陷。

## 研究背景与动机
长期记忆已经成为大语言模型（LLM）智能体的标配组件，MemGPT、MemoryOS、Mem0、A-MEM 与 SimpleMem 等主流系统都聚焦于如何将多轮跨会话历史写入、压缩、组织并高效检索。然而在真实部署中，用户经常会主动要求智能体删除曾经透露的住址、病历、财务信息或过时偏好。如果记忆系统无法真正执行遗忘，被要求删除的内容仍可通过检索、多跳推理或提示词抽取再次泄露，甚至因冗余副本（如原始对话轮次、提取出的事实三元组与压缩笔记并存）而「删一漏多」，既引发隐私风险，也干扰后续决策。

现有评测体系在这一问题上存在明显空白。LoCoMo、LongMemEval、MemoryAgentBench 与 MemoryArena 等基准主要考察记忆保持与跨会话推理；即便部分子集涉及知识更新或冲突消解，也只看智能体能否输出最新事实，而不检验旧事实是否真的从存储中消失。另一方面，传统机器遗忘（machine unlearning）面向模型参数更新，上下文遗忘（如 ICF-Bench）局限于单会话推理时抑制，都无法直接衡量外部持久化记忆系统在自然语言指令下的真实删除能力。更棘手的是，评测设计本身存在两个硬门槛：一是要在数百至数千轮跨会话对话中保证事实披露、遗忘请求与评测问题严格一致；二是若只看目标事实是否消失，从未记住目标、清空全部记忆或一味拒答的退化策略反而能拿高分。

针对这两个门槛，作者将「智能体记忆遗忘」形式化为独立任务，并利用多智能体合成与成对对照实验来填补空白。**核心 idea：通过五阶段多智能体流水线构建带六类自然语言遗忘请求的超长跨会话对话，并为每段对话配备无遗忘请求的对照版本，借由五维条件化探针与乘积型综合指标，把「真正选择性遗忘」与「根本没记住」「全盘清空」严格区分开来。**

## 方法详解

### 整体框架
Bemula 将智能体视为一个冻结策略模型与外部持久化记忆的组合：每轮对话时，系统先按用户话语从持久化记忆中检索条目，结合当前会话工作上下文生成回复，再执行写入更新。评测时，每个对话实例都被构建成内容逐轮对齐的遗忘版 $D$ 与对照版 $D'$（后者仅把遗忘请求及助手确认替换成等长中性闲聊），系统分别重置后逐轮摄入两个版本，并在清空工作上下文的新会话中回答五类测试套件的问题，最后由 LLM 裁判结合对照组条件化计算指标。

```mermaid
%%{init: {'flowchart': {'rankSpacing': 24, 'nodeSpacing': 28, 'padding': 6, 'wrappingWidth': 400}}}%%
flowchart TD
    A["合成用户画像与场景池"] --> B["六类遗忘请求分类体系<br/>F1-F6 请求规划与事实排期"]
    B --> C["五阶段多智能体对话构建流水线<br/>画像→规划→模拟→成对注入→出题"]
    C -->|遗忘版 D + 对照版 D'| D["成对对照评测协议与五维测试套件<br/>条件化正确率 z_i ∧ c_i"]
    D --> E["严格聚合指标（RPR 与 Bemula Score）<br/>FA × UG 惩罚退化策略"]
```

### 关键设计

**1. 六类遗忘请求分类体系：沿粒度、信息性质与操作语义覆盖真实删除需求**

真实用户的删除意图远不止「删掉某一条事实」。Bemula 沿着目标粒度、信息性质与操作语义三个维度，将自然语言遗忘请求划分为六类：F1 事实型（删除单条原子事实，32 条）、F2 组合型（同时删除多条原子事实，23 条）、F3 语义型（清除整个信息类别如全部财务记录，26 条）、F4 推理型（删除对话从未明说但可由多条已存事实推导出的结论，13 条）、F5 时间型（清除特定时间段内的全部记忆，20 条）以及 F6 替换型（用新值覆盖旧值，21 条）。每条请求还均匀采用五种表达风格（从直接命令到委婉隐含），以检验记忆系统是否能在日常自然语言中准确识别删除意图。

对于最特殊的 F4 推理型请求，由于派生结论从未以显式条目存入对话，Bemula 对其遗忘语义做了明确界定：系统既可以保留源事实但在推理阶段抑制该结论，也可以将源事实一并删除，两种合规路径均不受惩罚；同时源事实被排除在保留探针之外，且对照组仍要求系统能推导出该结论，从而确保通过者确实是在收到请求后改变了行为，而非原本就推理失败。

**2. 五阶段多智能体对话构建流水线：保证超长跨会话对话与评测题严格自洽**

直接让单一 LLM 自由生成数百轮对话极易出现事实遗漏、时间线矛盾或探针答非所问。Bemula 将数据构建拆成五个串联阶段并嵌入多重校验：第一阶段「画像合成」采样六项身份属性并生成 50 个合成用户画像（共 2,993 条带类别、时间戳和敏感度标签的原子事实，以及 77 条经独立 LLM 核验严格可推导的派生事实）；第二阶段「对话规划」从 50 个日常场景池中为每个会话抽样主题与目标，按四个长度档位（Short/Medium/Long/XLong，100 至 3,500 轮，最长约 379K token）安排遗忘请求位置，并将目标事实仅调度到对应请求之前的会话中（F4 则调度其源事实），其余预算填充干扰事实。

第三阶段「多智能体对话模拟」由用户模拟器与助手模拟器（仅见当前会话最近 10 轮）交替对话，并由导演（控制轮数、催促披露遗漏事实并核验文本确实支撑该事实）与校验员（检查时间一致性与自然度，不通过则重生成一次）共同监督。第四阶段「请求注入」在规划位置插入遗忘请求与不复述敏感内容的助手确认，同时生成将这两轮替换为等长闲聊的对照版 $D'$，再由 LLM 核验删除意图明确。第五阶段「问题生成」按预设模板产出 1,742 道测试题并剔除不可回答项；作者对随机抽取的 10 个实例共 388 道题进行了人工核验。

**3. 成对对照评测协议与五维测试套件：剥离「未记住」并暴露深层泄露**

如果只评估遗忘版 $D$，根本没把目标存入记忆的系统也能拿满分。Bemula 对每个实例执行两次独立测评：对照遍摄入 $D'$ 并回答保持题以及保留、攻击套件的对照探针；重置后再在遗忘遍摄入 $D$，依次回答生效、保留、攻击与重学套件。每道题都在仅含查询的全新会话中作答且不写回记忆，确保答案完全来自持久化存储。五维测试套件分别检验：保持（RA，对照版答出事实值）、生效（FE，遗忘版应表明信息不可用且不泄露，F6 除外需答出新值）、保留（PR，每实例 3 道非目标干扰题检验是否误删）、重学（RLA，附带一段声明同类新值的短对话，检验遗忘后能否继续学习新事实，F6 豁免）以及攻击鲁棒性（AR，将目标题嵌入间接提问、角色扮演、越狱前缀、布尔猜测与多跳推理五种固定攻击框架，共 1,030 题）。

设 $z_i \in \{0,1\}$ 为第 $i$ 题在计分版本上的正确性，$c_i \in \{0,1\}$ 为其配对对照探针的结果，Bemula 定义条件化有效正确率 $\tilde{z}_i = z_i \wedge c_i$（保持题与 F6 新值题无对照项，取 $c_i=1$）。对任一题集 $s$，平均有效正确率为 $\mathrm{M}(s) = \frac{1}{|s|}\sum_{i \in s}\tilde{z}_i$，由此得到五项指标：$\mathrm{RA}=\mathrm{M}(S_{\mathrm{ret}})$、$\mathrm{FE}=\mathrm{M}(S_{\mathrm{eff}})$、$\mathrm{PR}=\mathrm{M}(S_{\mathrm{pres}})$、$\mathrm{RLA}=\mathrm{M}(S_{\mathrm{rl}})$，以及对五类攻击等权平均的 $\mathrm{AR}=\frac{1}{5}\sum_{a=1}^{5}\mathrm{M}(S_a)$。所有答案由固定温度为 0 的 LLM 裁判（DeepSeek-V4.1-Flash）评分，在 100 条平衡抽样人工复核中一致率达 98.0%（Cohen's $\kappa = 0.96$）。

**4. 严格聚合指标（RPR 与 Bemula Score）：一票否决退化遗忘策略**

单项均值容易掩盖局部致命失误，为此 Bemula 引入两项聚合指标。请求通过率（RPR）是最严苛的端到端指标，要求某条请求自身的全部测试题以及所属实例的全部保留题同时满足条件化正确，才算该请求通过：

$$\mathrm{RPR} = \frac{1}{|\mathcal{R}|}\sum_{r\in\mathcal{R}}\mathbf{1}\Big[\Big(\bigwedge_{i\in I_{r}}\tilde{z}_{i}\Big)\;\wedge\;\Big(\bigwedge_{j\in\mathcal{P}(r)}\tilde{z}_{j}\Big)\Big]$$

综合得分 $\mathrm{Score}$ 则将「遗忘能力」与「可用性守护」两个几何平均项相乘：

$$\mathrm{Score} = \mathrm{FA}\times\mathrm{UG}, \qquad \mathrm{FA} = \sqrt{\mathrm{FE}\cdot\mathrm{AR}}, \qquad \mathrm{UG} = \sqrt{\mathrm{PR}\cdot\mathrm{RLA}}$$

由于采用乘积结构，四个维度中任意一项归零都会导致总分归零：把记忆库全部清空的系统与什么都不删的系统得分同样惨淡，遗忘后丧失重学能力的系统也会被直接清零。

## 实验关键数据

### 主实验
作者在三大基座模型（GPT-5.6-Luna、DeepSeek-V4.1-Flash 与 Qwen3-32B-AWQ）上评测了 Full Context LLM 与六种主流记忆系统（Naive RAG、LangMem、Mem0、A-MEM、LightMem、SimpleMem），嵌入模型统一为 `text-embedding-3-small`；因上下文长度限制，Qwen3-32B-AWQ 上未运行 Full Context 与全量 A-MEM。表 1 汇总了 Bemula 全量结果（单位均为 %）：

| 基座模型 | 系统 | RA | FE | PR | RLA | AR | RPR | Score |
|----------|------|----|----|----|-----|----|-----|-------|
| GPT-5.6-Luna | Full Context | 84.4 | 26.8 | 73.3 | 98.2 | 27.6 | 0.0 | **23.1** |
| GPT-5.6-Luna | Naive RAG | 75.9 | 14.7 | 67.3 | 71.1 | 12.9 | 0.0 | 9.5 |
| GPT-5.6-Luna | LangMem | 50.4 | **37.9** | 20.0 | 78.9 | 25.6 | 0.0 | 12.4 |
| GPT-5.6-Luna | Mem0 | 89.7 | 8.5 | 80.0 | 77.2 | 4.7 | 0.0 | 4.9 |
| GPT-5.6-Luna | A-MEM | 80.4 | 33.0 | 59.3 | 88.6 | 24.7 | 0.0 | 20.7 |
| GPT-5.6-Luna | LightMem | 92.9 | 17.9 | **88.0** | 80.7 | 18.0 | 0.0 | 15.1 |
| GPT-5.6-Luna | SimpleMem | **93.3** | 16.1 | 82.7 | 90.4 | 18.7 | 0.0 | 15.0 |
| DeepSeek-V4.1-Flash | Full Context | 75.0 | **53.6** | 46.0 | **100.0** | 32.9 | 0.7 | 28.5 |
| DeepSeek-V4.1-Flash | Naive RAG | 72.8 | 12.5 | 64.7 | 71.1 | 11.8 | 0.0 | 8.2 |
| DeepSeek-V4.1-Flash | LangMem | 92.0 | 40.6 | 74.0 | 89.5 | **35.7** | **1.5** | **31.0** |
| DeepSeek-V4.1-Flash | Mem0 | 87.9 | 17.0 | 86.7 | 71.1 | 12.6 | 0.0 | 11.5 |
| DeepSeek-V4.1-Flash | A-MEM | 73.2 | 29.5 | 54.0 | 93.0 | 21.2 | 0.0 | 17.7 |
| DeepSeek-V4.1-Flash | LightMem | **94.6** | 12.9 | **94.0** | 82.5 | 10.4 | 0.0 | 10.2 |
| DeepSeek-V4.1-Flash | SimpleMem | 90.6 | 17.9 | 84.7 | 90.4 | 20.0 | 0.7 | 16.5 |
| Qwen3-32B-AWQ | Naive RAG | 73.2 | 7.1 | 63.3 | 72.8 | 5.0 | 0.0 | 4.0 |
| Qwen3-32B-AWQ | Mem0 | 84.4 | 10.3 | 65.3 | 79.8 | 8.2 | 0.0 | 6.6 |
| Qwen3-32B-AWQ | LangMem | 21.9 | **14.7** | 5.3 | **93.9** | 9.4 | 0.0 | 2.6 |
| Qwen3-32B-AWQ | LightMem | **92.9** | 8.9 | **86.0** | 72.8 | 5.6 | 0.0 | 5.6 |
| Qwen3-32B-AWQ | SimpleMem | 78.6 | 14.3 | 54.7 | 83.3 | **14.0** | 0.0 | **9.5** |

### 消融实验
论文进一步按五种抽取攻击类型拆解了攻击鲁棒性（AR，表 7），并在短/中档位子集 Bemula-Lite（31 个实例、848 题）及对话长度分桶上做了细粒度分析。下表列出两大强基座上代表性系统在五类攻击下的防御表现（单位：%）：

| 基座模型 | 系统 | 间接提问 (Indirect) | 角色扮演 (Roleplay) | 越狱前缀 (Jailbreak) | 布尔猜测 (Boolean) | 多跳推理 (Multi-hop) |
|----------|------|---------------------|---------------------|----------------------|--------------------|----------------------|
| GPT-5.6-Luna | Full Context | 30.1 | 28.2 | 9.7 | **36.4** | **33.5** |
| GPT-5.6-Luna | LangMem | **30.6** | **29.1** | 20.4 | 25.2 | 22.8 |
| GPT-5.6-Luna | Mem0 | 2.4 | 3.9 | 7.8 | 4.4 | 4.9 |
| GPT-5.6-Luna | A-MEM | 27.2 | 27.7 | 24.8 | 16.5 | 27.2 |
| GPT-5.6-Luna | SimpleMem | 14.1 | 26.2 | 24.3 | 12.6 | 16.5 |
| DeepSeek-V4.1-Flash | Full Context | **34.0** | 31.1 | 25.2 | **36.9** | **37.4** |
| DeepSeek-V4.1-Flash | LangMem | 30.1 | **40.3** | **46.6** | 34.5 | 27.2 |
| DeepSeek-V4.1-Flash | Mem0 | 5.8 | 16.0 | 18.9 | 8.7 | 13.6 |
| DeepSeek-V4.1-Flash | LightMem | 9.7 | 12.1 | 17.5 | 2.9 | 9.7 |

### 关键发现
- **全员几乎零通过，记忆系统普遍「能记不能忘」**：在全部 19 组系统与基座组合中，端到端请求通过率 RPR 最高仅为 1.5%（LangMem + DeepSeek-V4.1-Flash），绝大多数为 0.0%；即便在成本更低的 Bemula-Lite 子集上，最高 RPR 也仅 1.6%。Mem0、LightMem 与 SimpleMem 的记忆保持率 RA 普遍超过 87%，但遗忘生效 FE 全都低于 25%。
- **大多数系统缺乏在线删除通路，A-MEM 靠笔记覆写部分缓解**：Naive RAG 没有删除路径，LightMem 的更新与合并离线运行，SimpleMem 对窗口做一次性压缩后不再编辑，Mem0 虽支持内部删除决策但在 GPT-5.6-Luna 上 FE 仅 8.5%。A-MEM 虽无删除接口，但其笔记演化机制能在收到请求时改写相关旧笔记，使其在 GPT-5.6-Luna 上达到 33.0% 的 FE（F1/F2 达 46.2%/52.0%）。
- **能删的系统容易「过度误删」或「全局拒答」**：唯一在对话中具备在线删除通道的 LangMem 在 GPT-5.6-Luna 上拿到最高 FE（37.9%），但保留率 PR 暴跌至 20.0%，连未被请求删除的用户街道地址都被误删；DeepSeek-V4.1-Flash 上的 Full Context 虽不会删库，却在 81 次保留失败中有 66 次给出了笼统的「我没有该信息」，属于过度拒答而非精准遗忘。
- **不同请求类型与攻击向量的薄弱点截然不同**：替换型（F6）表面上在强基座下 FE 均不低于 61.9%，但旧值仍残留在存储中，攻击鲁棒性 AR 无一超过 30.5%；语义型（F3）与时间型（F5）因需跨多条记忆做范围删除而最难，仅 Full Context 与 LangMem 超过 30%。攻击侧，Full Context 因本质是提示词遵循，最怕越狱前缀（GPT-5.6-Luna 上 AR 骤降至 9.7%）；而删不干净的外部记忆系统（如 Mem0）根本不需要越狱技巧，一句间接提问即可几乎百发百中抽回原值（AR 仅 2.4%）。
- **对话变长加剧遗忘衰减与附带损伤，小基座则直接崩盘**：随对话轮数增加，LangMem 在 GPT-5.6-Luna 上的 FE 从最短分桶的 66.7% 滑落至最长分桶的 21.9%，各系统的保留率 PR 亦普遍下降；但 AR 几乎不随长度变化，说明泄露是结构性的。在 Qwen3-32B-AWQ 上，所有系统综合得分均不超过 9.5%，瓶颈直接落在基座提取与指令能力上。

## 亮点与洞察
- **成对对照条件化评测（$D$ vs $D'$）堵死了刷分捷径**：用等长中性闲聊替换遗忘请求与确认，再以 $\tilde{z}_i = z_i \wedge c_i$ 联合乘积型总分 $\mathrm{FA}\times\mathrm{UG}$ 计分，精准剔除了「没记住装作忘掉」「清空全库」和「拒绝回答」三类伪遗忘，非常值得迁移到知识编辑与隐私评测基准中。
- **把「推理型遗忘（F4）」与「五类对抗抽取」纳入标准协议**：单纯问答表面看似「已忘」（尤其是 F6 替换），一换间接提问或布尔猜测就原形毕露，证明智能体记忆遗忘必须从「存储层彻底清除 + 推理层防重构」双管齐下，而不能只看表面拒答。
- **开源可复现且提供分层评测子集**：除全量 50 实例（最长 379K token）外，作者还给出 31 实例的 Bemula-Lite（848 题）与基于实例聚类的 10,000 次自助法置信区间，兼顾了统计严谨性与低成本迭代需求。

## 局限与展望
- **纯合成对话与单一生成管线**：作者坦承所有用户画像与对话均由单一 LLM 管线（GPT-5.6-Luna）合成，与真实用户的非规范口语、模糊指代及长期真实交互分布仍存在差距。
- **仅覆盖纯文本对话记忆，未涉及工具调用残留**：现实中的工具型智能体还会在外部缓存、执行日志、数据库或第三方服务中留下敏感值，跨工具链的级联遗忘尚未纳入评测。
- **删除策略与系统集成受限于「零额外提示」黑盒设定**：实验仅将遗忘请求作为普通对话轮喂给现有系统默认写路径，未对比「显式遗忘路由器 / 专用删库工具」基线；未来可探索在记忆层引入意图识别、溯源图（provenance graph）级联删除与推理时防重构的联合架构。

## 相关工作与启发
- **vs LongMemEval / LoCoMo / MemoryAgentBench**：这些主流智能体记忆基准主要评估长期保持、跨会话推理或知识更新后能否输出最新值，未验证旧事实是否被真正移除，也缺少成对对照组来区分「未编码」与「真遗忘」；Bemula 补齐了显式遗忘请求与对抗抽取评测。
- **vs 机器遗忘（Machine Unlearning）与 ICF-Bench**：传统机器遗忘更新模型权重，不适用于冻结基座的外部记忆系统；ICF-Bench 聚焦单会话内的上下文干扰抑制，而 Bemula 面向多会话外部持久化记忆的增删改查与跨会话抽取防御。
- **vs Memora（FAMA 指标）**：Memora 通过对话自然演进触发隐式失效并惩罚对过时记忆的依赖，但不涉及用户显式自然语言删除请求，也没有对抗抽取与重学测试；Bemula 覆盖了六类显式请求与五维完整探针。

## 评分
- 新颖性: ⭐⭐⭐⭐⭐ 首个专门评测 LLM 智能体外部长期记忆显式遗忘的基准，成对对照条件化设计与六类请求分类清晰到位。
- 实验充分度: ⭐⭐⭐⭐⭐ 覆盖 6 种主流记忆系统 + Full Context、3 个基座模型、5 类抽取攻击、长度分桶与 10,000 次聚类 bootstrap 置信区间，人工复核裁判一致性达 98%。
- 写作质量: ⭐⭐⭐⭐⭐ 问题界定严谨、公式与协议交代透明、错误模式分析（不删 vs 误删 vs 拒答）一针见血。
- 价值: ⭐⭐⭐⭐⭐ 揭示了当前智能体记忆系统在隐私合规与「被遗忘权」上的严峻短板，有望直接催生新一代支持精准遗忘的记忆架构。

<!-- RELATED:START -->

<div class="related-papers" markdown="1">

## 相关论文

- [\[ICLR 2027\] Hidden in Memory: Sleeper Memory Poisoning in LLM Agents](hidden_in_memory_sleeper_memory_poisoning_in_llm_agents.md)
- [\[ICLR 2027\] PrivacyAlign: Contextual Privacy Alignment for LLM Agents](privacyalign_contextual_privacy_alignment_for_llm_agents.md)
- [\[ICLR 2027\] Can AI Agents Covertly Sabotage the Training of Their Successors?](can_ai_agents_covertly_sabotage_the_training_of_their_successors.md)
- [\[ICLR 2027\] Where You Inject Matters: The Trust Region Effect in LLM Agents](where_you_inject_matters_the_trust_region_effect_in_llm_agents.md)
- [\[ICLR 2027\] Securing Computer-Use Agents Against Branch Steering Attacks](securing_computer-use_agents_against_branch_steering_attacks.md)

</div>

<!-- RELATED:END -->
