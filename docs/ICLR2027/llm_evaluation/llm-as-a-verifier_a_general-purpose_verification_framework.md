---
title: >-
  [论文解读] LLM-as-a-Verifier: A General-Purpose Verification Framework
description: >-
  [ICLR 2027][LLM评测][大语言模型验证] 本文提出免训练的通用验证框架 **LLM-as-a-Verifier**，通过计算评分词元完整 logits 分布的期望值得到连续奖励，沿评分粒度、重复评估与准则分解三个维度扩展验证能力，并结合概率枢轴锦标赛（PPT）将多候选排序复杂度从 $\mathcal{O}(N^2)$ 降至 $\mathcal{O}(Nk)$，在 Terminal-Bench V2（86.5%）、SWE-Bench Verified（78.2%）、RoboRewardBench（87.4%）和 MedAgentBench（73.3%）上均取得 SOTA。
tags:
  - "ICLR 2027"
  - "LLM评测"
  - "大语言模型验证"
  - "评分词元概率期望"
  - "验证扩展轴"
  - "概率枢轴锦标赛"
  - "密集奖励信号"
---

[![在线阅读](https://img.shields.io/badge/%E5%9C%A8%E7%BA%BF%E9%98%85%E8%AF%BB-papernotes.org-1f6feb?style=flat-square&logo=readthedocs&logoColor=white)](https://papernotes.org/ICLR2027/llm_evaluation/llm-as-a-verifier_a_general-purpose_verification_framework/)  
📖 在 [papernotes.org](https://papernotes.org/ICLR2027/llm_evaluation/llm-as-a-verifier_a_general-purpose_verification_framework/) 阅读本文：支持目录导航、公式/图表渲染与全站搜索。

# LLM-as-a-Verifier: A General-Purpose Verification Framework

**会议**: ICLR 2027  
**arXiv**: [2607.05391](https://arxiv.org/abs/2607.05391)  
**OpenReview**: [https://openreview.net/forum?id=XkPHo8tXiS](https://openreview.net/forum?id=XkPHo8tXiS)  
**领域**: LLM评测  
**关键词**: 大语言模型验证、评分词元概率期望、验证扩展轴、概率枢轴锦标赛、密集奖励信号  
**网页版**: [https://papernotes.org/ICLR2027/llm_evaluation/llm-as-a-verifier_a_general-purpose_verification_framework/](https://papernotes.org/ICLR2027/llm_evaluation/llm-as-a-verifier_a_general-purpose_verification_framework/)  

## 一句话总结
本文提出免训练的通用验证框架 **LLM-as-a-Verifier**，通过计算评分词元完整 logits 分布的期望值得到连续奖励，沿评分粒度、重复评估与准则分解三个维度扩展验证能力，并结合概率枢轴锦标赛（PPT）将多候选排序复杂度从 $\mathcal{O}(N^2)$ 降至 $\mathcal{O}(Nk)$，在 Terminal-Bench V2（86.5%）、SWE-Bench Verified（78.2%）、RoboRewardBench（87.4%）和 MedAgentBench（73.3%）上均取得 SOTA。

## 研究背景与动机
过去几年中，预训练、后训练与测试时计算（test-time compute）已经成为提升大语言模型能力的三大核心扩展范式。然而，这些扩展主要集中在「生成」一侧；当模型在复杂智能体任务上多次采样时，其实往往已经具备生成正确解的能力——例如在 Terminal-Bench V2 排行榜轨迹池上，只要有一个理想验证器（oracle verifier），Pass@$K$ 就能达到 98.9%。但现实中「验证」一侧却远远落后：传统 LLM-as-a-Judge 往往直接提示模型输出一个离散分数词元（例如 1–5 分），把模型内部原本丰富的评分概率分布坍缩成单一的最高概率离散值，在比较复杂轨迹时极易打出平局（在 Terminal-Bench 上单次评估平局率高达 26.7%），导致难以区分细微的质量差异。

另一方面，专门训练的奖励模型（如过程奖励模型 PRM、结果奖励模型 ORM，或机器人领域的 RoboReward、Robometer）虽然能够输出连续分数，但受限于标注数据规模与领域分布，很难跨代码、机器人、医疗等异构模态和任务泛化。这就构成了一个核心矛盾：智能体长程交互轨迹的测试时选优、在线进度监控以及强化学习信用分配，都迫切需要细粒度、可校准、跨领域通用的连续验证信号，但现有的离散评委过于粗糙，而专用奖励模型又难以泛化。

本文的切入角度是重新区分「评委（Judge）」与「验证器（Verifier）」：既然大语言模型或多模态模型在生成评分词元时，其输出分布本身就编码了对细微差别的置信度与不确定性，就无需额外训练，而应直接把评分词元的完整 logits 分布转化为连续期望奖励，并将「验证」本身作为一条独立的扩展轴来系统化地增加计算预算。**核心 idea：利用评分词元 logits 分布的数学期望生成连续奖励，沿评分粒度、重复评估与准则分解三个互补维度扩展验证精度，再通过基于环状枢轴选择的概率枢轴锦标赛（PPT）高效排序候选轨迹，同时把该连续信号复用于任务进度监控与强化学习密集奖励。**

## 方法详解

### 整体框架
LLM-as-a-Verifier 是一个免训练、即插即用的通用验证框架。给定任务指令与模型生成的多条候选交互轨迹（可以是终端代码轨迹、仓库补丁、多帧机器人操作视频或电子病历交互记录），框架首先对成对轨迹提取评分词元的 logits 分布并计算跨粒度、跨重复次数与跨子准则的连续期望奖励，随后通过 Bradley–Terry 模型转为成对胜率，并交给概率枢轴锦标赛（PPT）在 $\mathcal{O}(Nk)$ 比较预算下选出最优轨迹。同样的连续期望分数既可以在推理时沿轨迹前缀实时追踪任务进度，也可以作为离线或在线强化学习的密集奖励信号。

```mermaid
%%{init: {'flowchart': {'rankSpacing': 24, 'nodeSpacing': 28, 'padding': 6, 'wrappingWidth': 400}}}%%
flowchart TD
    A["任务指令 + N 条候选轨迹<br/>代码 / 视频 / 医疗交互"] --> B["评分词元概率期望<br/>提取 logits 分布计算连续奖励"]
    B --> C["三轴验证扩展<br/>粒度 G × 重复 K × 准则 C"]
    C -->|Bradley-Terry 偏好概率| D["概率枢轴锦标赛<br/>随机环去偏 → Top-k 枢轴 → 局部对决"]
    D --> E["最优轨迹选择<br/>测试时扩展 / 排序"]
    C -.->|前缀进度 / 轨迹打分| F["进度监控与强化学习密集奖励<br/>VOC 监控 / DSRL-SAC / GRPO"]
```

### 关键设计

**1. 评分词元概率期望：用完整 logits 分布替代离散打分以消除平局**

传统 LLM-as-a-Judge 在比较两条复杂智能体轨迹时，只取模型输出的 argmax 离散分数，导致哪怕模型在推理过程中已经用谨慎措辞指出了细微缺陷（例如某条 SQL 优化轨迹未在原库上验证等价性），最终仍会把两条轨迹都四舍五入到相同整数分，产生大量平局。LLM-as-a-Verifier 在成对评审提示中要求模型分析两条轨迹并在 `<score_A>` 与 `<score_B>` 标签处输出有序评分词元集合 $V_{\text{score}}=\{v_1,\dots,v_G\}$ 中的词元（为支持高粒度单 token logprob 提取，论文在实践中使用字母表标尺替代多 token 数字），随后不取单一众数，而是直接提取该位置上的词元概率分布并计算标量映射 $\phi(v_g)$ 的数学期望。

将这一期望在 $C$ 个子准则和 $K$ 次独立评估上求平均，即得到轨迹 $\tau$ 在任务 $x$ 下的连续奖励：

$$
R(x,\tau)=\frac{1}{CK}\sum_{c=1}^{C}\sum_{k=1}^{K}\sum_{g=1}^{G} p_{\theta}(v_g \mid x,c,\tau)\,\phi(v_g)
$$

线性归一化到 $[0,1]$ 后，再利用 Bradley–Terry 模型把两条轨迹的连续奖励差转化为软偏好概率 $P(\tau_i \succ \tau_j \mid x) = \sigma(R(x,\tau_i)-R(x,\tau_j))$。对于不开放 token logprobs 的闭源前沿模型（如 GPT-5.5），论文还给出一个两阶段替代方案：先让闭源模型生成自由文本推理块，再将任务、轨迹与该推理一并送入开放 logprobs 的开源/轻量验证器（如 Gemini 2.5 Flash）提取连续期望分数，从而在保留闭源模型领域推理深度的同时恢复零平局的连续信号。

**2. 三轴验证扩展：沿评分粒度、重复评估与准则分解正交消减误差**

单一前向推理或单一评判标准会同时受到量化粗糙、单次采样方差与提示词偏差三种误差的影响。论文基于上述期望公式明确了三条互补的扩展轴。第一轴是**评分粒度 $G$**：扩大有序评分词元集合虽然不会给模型注入新信息，但为解码器提供了更精细的信念投影空间，直接提高了正负轨迹分差的信噪比（Signal-to-Noise Ratio）：

$$
\mathrm{SNR}(G)=\frac{\mathbb{E}[s_c - s_i]}{\sqrt{\mathrm{Var}(s_c - s_i)}}
$$

在 Terminal-Bench 上，$G$ 从 1 增至 20 时，SNR 从 0.775 提升至 0.799，成对验证准确率从 73.1% 升至 77.5%。第二轴是**重复评估 $K$**：通过 $K$ 次独立采样取均值作为蒙特卡洛估计，使单次评估方差按 $\mathcal{O}(1/K)$ 衰减，准确率随 $K$ 从 1 增至 16 提升至 77.5%，但边际收益会受困难样本上的系统性偏差限制而递减。第三轴是**准则分解 $C$**：长程智能体轨迹如果只问「是否正确」，模型容易被局部显眼信号带偏；因此论文将其拆解为彼此独立的子准则（例如代码任务拆为需求规范 Specification、输出格式 Output 与日志错误 Errors 三项），分别求期望再平均，使准确率从单准则的 75.2%–76.4% 进一步提升至 78.3%。

**3. 概率枢轴锦标赛（PPT）：在 $\mathcal{O}(Nk)$ 预算下兼具去位置偏置与高精度排序**

若对 $N$ 条候选轨迹执行全轮循（Round-Robin）两两比较，需要 $\binom{N}{2}=\mathcal{O}(N^2)$ 次验证调用，在候选池扩大时成本难以承受；而随机选定锚点又会把预算浪费在明显较差的轨迹上。概率枢轴锦标赛（Probabilistic Pivot Tournament, PPT）分为三步：第一步**环状初筛（Ring Pass）**，随机采样一个覆盖全部 $N$ 条候选的哈密顿环，仅评估 $N$ 对相邻候选；由于每条轨迹恰好在 A 位和 B 位各出现一次，大语言模型对提示槽位的位置偏置在期望上被直接抵消。

第二步**枢轴选择（Pivot Selection）**，按环状初筛的平均软胜率 $w_i/c_i$ 排序，取前 $k$ 名构成枢轴集合 $\mathcal{P}$。第三步**枢轴对决（Pivot Rounds）**，仅对所有「非枢轴 vs 枢轴」以及「枢轴内部」配对（剔除环上已测过的对）计算 Bradley–Terry 软胜率并累加进总胜量 $w_i$ 与比较次数 $c_i$，最终返回归一化得分 $w_i/c_i$ 最高的轨迹（归一化消除了枢轴参与比较次数更多的偏差）。总比较次数为 $N + k(N-k) + \binom{k}{2} = \mathcal{O}(Nk)$，当 $k \ll N$ 时既大幅压缩验证开销，又把预算集中在头部难分高下的候选上。

**4. 进度监控与强化学习密集奖励：将连续验证信号拓展至在线监控与策略优化**

由于连续期望奖励随轨迹推进呈平滑单调趋势，论文将其自然复用到两个下游场景。在**任务进度监控**中，用验证器对时间前缀 $\tau_{1:t}$ 打分，并采用值序相关性（Value-Order Correlation, VOC，即步骤时序索引与验证器预测分数的 Spearman 秩相关系数）衡量进度对齐度；成功轨迹呈现近乎单调上升的分值，而停滞或走偏的轨迹则趋于平缓甚至下跌。基于此，作者开发了面向 Claude Code 及 OpenAI API 兼容客户端的推理时代理插件 TurboAgent，在无需修改底层智能体框架的前提下并行采样并实时可视化任务进度。

在**强化学习密集奖励**中，离线 RL（DSRL-SAC 微调机器人策略 $\pi_0$）在每条轨迹结束后对均匀采样的渲染帧计算前缀进度曲线 $\rho_t = R(x,\tau_{1:t})$，按 $r_t = r_t^{\text{env}} + \lambda \rho_t$ 重标回放缓冲区中的转移，无需改动 SAC 目标函数即可缓解稀疏奖励信用分配难题；在线 RL（GRPO 微调 Qwen3-8B 做数学推理）在训练早期常因组内所有采样答案全错而导致组相对优势坍缩为零，此时利用 PPT 对各推理过程计算归一化偏好分并按 $r_i = r_{\text{correct},i} + r_{\text{format},i} + \beta r_{\text{reasoning},i}$ 注入奖励，使全错组内依然能区分推理质量高低并提供有效梯度。

### 一个完整示例
以 Terminal-Bench V2 中的 `query-optimize` 任务为例（Claude Opus 4.5 在 OpenHands 下生成两条 SQL 优化轨迹，Gemini 2.5 Flash 作为验证器，重复 100 次）：两条轨迹最终都输出了运行更快的 SQL，但正确轨迹耐心等待原查询在未建索引的标准数据库上跑完 5 分钟 03 秒后做直接 diff，而失败轨迹中途超时两次后复制数据库并私自建索引来跑参考输出，且最后删掉了校验文件。验证器在思维链里其实识别出了这一方法论漏洞，但措辞较为委婉。传统离散 1–5 分评委在 100 次评估中打出 **88 次平局**、仅 12 次正确排序；改为同标尺（$G=5$）的概率期望后平局降至 **0 次**、正确排序升至 69 次；进一步将粒度扩展到 $G=20$ 后，正确排序提升至 **77/100** 且依然保持 0 平局。

## 实验关键数据

### 主实验
在测试时扩展（轨迹级奖励模型）主实验中，框架默认采用 $G=20$、$K=8$ 与三准则分解（除特别说明外），跨代码、机器人与医疗四个基准均无需针对领域微调：

| 基准 | 候选池与验证器设置 | Pass@1 | 最强单模型基线 | Oracle Pass@$N$ | 本文（LLM-as-a-Verifier） |
|------|--------------------|--------|----------------|-----------------|---------------------------|
| Terminal-Bench V2 | GPT-5.5（Capy，$N=5$），Gemini 2.5 Flash | 83.1% | GPT-5.5 + NexAU-AHE (84.7%) | 92.1% | **86.5%** |
| SWE-Bench Verified | Opus 4.5 + G3 Flash + M2.5（异构 $N=3$），Gemini 2.5 Flash | 76.1% | Claude Opus 4.5 (76.8%) | 84.4% | **78.2%** |
| MedAgentBench | Claude Opus 4.8（AgentBench，$N=5$），Gemini 2.5 Flash | 70.2% | Claude Opus 4.8 (70.2%) | 75.0% | **73.3%** |
| RoboRewardBench（500 对视频） | 零样本 Qwen 3.6 35B（$G=20, K=8$） | — | RoboReward-8B (81.4%) | — | **87.4%** |

在跨领域其他关键任务上的表现同样显著：在 RoboRewardBench 人类标注对齐（MAE，越低越好）上，将连续期望奖励（$K=8$）与 RoboReward-8B 结合可将 MAE 从 1.11 降至 **0.72**；在 500 条机器人轨迹的进度估计（Spearman VOC）上，LLM-as-a-Verifier（Qwen 3.6 35B，$K=5, G=20$）达到 **0.966**，大幅领先 RoboReward-8B（0.877）、Robometer-4B（0.780）和 TOPReward（0.565）；在强化学习方面，LIBERO-90 ketchup 任务上 DSRL-SAC 达到相同成功率所需环境步数减少约 **1.8×** 且最终成功率从 0.69 提升至 **0.76**，MATH 上 GRPO 样本效率提升约 **1.1×**。

### 消融实验
下表汇总了验证器在 Terminal-Bench V2（$N=20$ 候选池、89 任务、Terminus-2 框架）上的排序预算消融（PPT vs V1 与全轮循）以及闭源模型两阶段方案（GPT-5.5 $\to$ Gemini 2.5 Flash）与离散评委的对比：

| 实验维度 | 配置 | 比较对数 / 预算 | 准确率 (%) | 平局率 (%) | 说明 |
|----------|------|-----------------|------------|------------|------|
| 排序算法（$N=20$） | pass@1 | — | 52.64 | — | 单轨迹随机基线 |
| 排序算法（$N=20$） | V1 ($5N$ 预算) | 7,000 | 65.85 | — | V1 最高点（$7N$ 时反降至 65.53%） |
| 排序算法（$N=20$） | PPT ($k=3$) | 4,723 | 66.17 | — | 仅 3 个枢轴即超过全部 V1 配置 |
| 排序算法（$N=20$） | PPT ($k=5$) | 6,609 | 66.27 | — | 预算低于 V1 ($5N$) 且精度更高 |
| 排序算法（$N=20$） | PPT ($k=9$) | 9,630 | 67.13 | — | 逼近全轮循，节省约 26.5% 比较量 |
| 排序算法（$N=20$） | Full Round-Robin | 13,111 | 67.42 | — | $\mathcal{O}(N^2)$ 上界 |
| 闭源两阶段（$K=1$） | GPT-5.5（离散 1–10 分） | $K=1$ | 74.9 | 10.9 | 离散输出存在明显平局 |
| 闭源两阶段（$K=1$） | GPT-5.5 $\to$ Gemini 2.5 Flash | $K=1$ | **80.1** | **0.0** | 单次即提升 +5.2 个百分点且零平局 |
| 闭源两阶段（$K=16$） | GPT-5.5（离散 1–10 分） | $K=16$ | 79.1 | 5.0 | 重度集成仍低于连续版 $K=1$ |
| 闭源两阶段（$K=16$） | GPT-5.5 $\to$ Gemini 2.5 Flash | $K=16$ | **81.2** | **0.0** | 持续领先并保持零平局 |

### 关键发现
- **单次连续验证胜过重度集成的离散评委**：在 Terminal-Bench V2 上，离散 LLM-as-a-Judge 在 $K=1$ 时平局率高达 26.7%，即便集成 $K=16$ 次也仍有 5.5% 的平局，其准确率仅与单次（$K=1$）连续 LLM-as-a-Verifier 持平；闭源两阶段实验中连续版 $K=1$（80.1%）甚至直接超越离散版 $K=16$（79.1%）。
- **三轴扩展呈现清晰互补性与边际递减规律**：在 Terminal-Bench V2 上，粒度从 $G=1$ 到 $G=20$ 将准确率从 73.1% 推至 77.5%，重复评估从 $K=1$ 到 $K=16$ 将准确率从 74.7% 推至 77.5%，三准则集成进一步达到 78.3%；同样，RoboRewardBench 上 $K=1 \to 8$ 将轨迹偏好准确率从 81.5% 提升至 87.4%，大 $K$ 时趋于噪声下界而饱和。
- **跨智能体框架与跨异构模型池均具强泛化性**：在 Terminal-Bench V2 上切换至 Terminus-Kira（Opus 4.6）和 Terminus-2（GPT-5.3-Codex）框架，同一套验证器分别达到 79.4%（超越基线 ~5 个百分点）和 71.2%（超 Gemini 3.1 Pro 2.7 点、超 Opus 4.6 8.3 点）；在 SWE-Bench Verified 上还能从不同家族模型的异构候选池中挑出最优解。
- **作为 PRM/ORM 同样可随候选数单调扩展**：作为 PRM 时，每步采样动作数 $k$ 从 1 增至 9 使 TauBench pass@1 从 48.7% 升至 55.7%、Terminal-Bench 从 49.8% 升至 54.3%（计算量仅为 V1 的 $1/3$）；作为 ORM 在 Best-of-$N$ 中相比基座在 SWE-Bench Lite（+9.5%）、AIME（+18.5%）和 HMMT（+21.3%）上均带来大幅提升。

## 亮点与洞察
- **用字母表标尺替代数字来提取单 token logprobs**：多位数（如 `10`–`20`）在多数分词器中会被拆成多个 token，导致无法一步读取完整评分分布；改为字母表映射后再取期望，是一个极低成本却直接打通高粒度概率打分的工程巧思。
- **将「评委 vs 验证器」的本质区别落到概率分布坍缩上**：论文通过 `query-optimize` 案例与 SNR 分析，直观揭示了离散 judge 失效并非模型「看不出错误」，而是 argmax 离散化抹平了模型在长程轨迹上的细微置信度差；这对所有基于 LLM 的自动评测和偏好标注流程都有直接启发。
- **随机哈密顿环 + Top-$k$ 枢轴的组合设计可广泛迁移**：PPT 用仅 $N$ 次环状比较同时完成了「严格抵消 A/B 位置偏置」与「粗筛高潜枢轴」两件事，再把预算集中到头部候选对决；这种机制可以无缝迁移到任何大候选池的成对偏好排序场景（如代码生成重排、多文档重排或 RLHF 偏好数据筛选）。
- **一套免训练连续信号贯通推理排序、在线监控与 RL 奖励**：相比以往需要分别为 Best-of-$N$、异常监控和 RL 各自训练专用奖励模型的做法，本文证明经过校准的 logits 期望分数天然具备时序单调性，能够作为统一底座服务全生命周期。

## 局限与展望
- **依赖模型暴露 token 级 logprobs**：许多闭源前沿模型 API 不返回 logprobs，虽然作者提出「闭源推理 + 开源/开放 logprobs 模型打分」的两阶段替代方案并挽回了大部分收益，但增加了额外一跳的推理延迟与系统复杂度。
- **准则分解仍依赖人工按领域设计**：当前代码任务的三项子准则（Specification / Output / Errors）是手工定义的，尚未实现针对新领域或具体任务的自动准则生成与权重学习；同时重复评估次数 $K$ 采用固定预算，未来可基于验证器自身分布熵做自适应计算分配。
- **强化学习验证仅停留在单轮或轨迹结束重标场景**：论文的 RL 实验主要针对单步/单轮数学回答（GRPO）和整条视频轨迹结束后离线重标（DSRL-SAC），尚未验证在真正多轮交互式长程智能体 RL 中实时注入每步验证器奖励的稳定性与防 reward hacking 能力。
- **长上下文与多帧视觉输入的计算开销未充分量化**：当候选轨迹长达数万 token 或包含高帧率视频时，即便 PPT 将比较次数降至 $\mathcal{O}(Nk)$，叠加 $K=8$ 次重复与 $C=3$ 个准则后的实际端到端墙钟延迟与 token 费用仍需结合具体应用权衡。

## 相关工作与启发
- **vs LLM-as-a-Judge（MT-Bench / G-Eval 等）**: 传统方法多聚焦于单轮自然语言回复的离散打分或偏好比较；本文面向包含工具调用、代码执行、多帧视频与病历交互的长程智能体轨迹，系统刻画了粒度、重复次数与准则分解三条验证扩展轴，并用概率期望彻底消除平局。
- **vs 专用训练奖励模型（ORM / PRM / RoboReward / Robometer）**: 专用奖励模型依赖数万至百万级领域标注数据且跨领域泛化受限；本文完全免训练且跨模态通用，在 RoboRewardBench 上零样本即以 87.4% 偏好准确率和 0.966 VOC 显著超越专门训练的机器人奖励模型。
- **vs 并行自验证与候选排序方法（V1 / TOPReward）**: V1 需要较高比较预算（$3N$–$7N$）且在大候选池上增益受限，TOPReward 仅用二元 $P(\text{True})$ 容易在轨迹中段迅速饱和至 1.0；本文的完整分布期望避免了概率饱和，PPT 在更低比较预算下逼近全轮循排序精度。

## 评分
- 新颖性: ⭐⭐⭐⭐☆ 将「验证」明确提炼为独立扩展轴，并用 logits 期望 + 三轴扩展 + 环状枢轴锦标赛形成简洁统一的方法论，概念清晰、工程优雅。
- 实验充分度: ⭐⭐⭐⭐⭐ 横跨代码、机器人、医疗、数学四大领域，覆盖测试时排序、PRM/ORM、跨框架泛化、VOC 进度监控与离线/在线 RL，消融扎实。
- 写作质量: ⭐⭐⭐⭐⭐ 逻辑流畅、案例生动（`query-optimize` 与 `pytorch-model-cli` 极有说服力），公式与图表配合紧密。
- 价值: ⭐⭐⭐⭐⭐ 免训练、即插即用且可直接落地到真实编码智能体（TurboAgent）与多模态 RL，对智能体评测与测试时扩展具有很高的实用价值。

<!-- RELATED:START -->

<div class="related-papers" markdown="1">

## 相关论文

- [\[ICLR 2027\] Measuring Progress in Reasoning Toward Mathematical Discovery with Automatic Verification](measuring_progress_in_reasoning_toward_mathematical_discovery_with_automatic_ver.md)
- [\[ACL 2025\] skLEP: A Slovak General Language Understanding Benchmark](../../ACL2025/llm_evaluation/sklep_a_slovak_general_language_understanding_benchmark.md)
- [\[ACL 2026\] ScaleBox: Enabling High-Fidelity and Scalable Code Verification for Large Language Models](../../ACL2026/llm_evaluation/scalebox_enabling_high-fidelity_and_scalable_code_verification_for_large_languag.md)
- [\[NeurIPS 2026\] AI GAMESTORE: Scalable, Open-Ended Evaluation of Machine General Intelligence with Human Games](../../NeurIPS2026/llm_evaluation/ai_gamestore_scalable_open-ended_evaluation_of_machine_general_intelligence_with.md)
- [\[ICLR 2027\] JudgeProfile: Understanding and Steering Subjectivity in LLM Judges](judgeprofile_understanding_and_steering_subjectivity_in_llm_judges.md)

</div>

<!-- RELATED:END -->
