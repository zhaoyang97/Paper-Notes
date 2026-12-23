---
title: >-
  [论文解读] Weak-to-Strong On-Policy Distillation
description: >-
  [ICLR 2027][LLM对齐][弱到强泛化] 本文提出弱到强在策略蒸馏框架 W2S-OPD，通过在 logit 空间提取一对弱模型的能力差方向并叠加到强学生自身的基座模型上合成代理教师，使强学生仅凭更弱、更廉价的模型监督即可超越直接蒸馏甚至超越领域教师本身。 在提升大语言模型推理能力的后训练范式中…
tags:
  - "ICLR 2027"
  - "LLM对齐"
  - "弱到强泛化"
  - "在策略蒸馏"
  - "代理教师合成"
  - "推理能力迁移"
  - "大语言模型后训练"
---

[![在线阅读](https://img.shields.io/badge/%E5%9C%A8%E7%BA%BF%E9%98%85%E8%AF%BB-papernotes.org-1f6feb?style=flat-square&logo=readthedocs&logoColor=white)](https://papernotes.org/ICLR2027/llm_alignment/weak-to-strong_on-policy_distillation/)  
📖 在 [papernotes.org](https://papernotes.org/ICLR2027/llm_alignment/weak-to-strong_on-policy_distillation/) 阅读本文：支持目录导航、公式/图表渲染与全站搜索。

# Weak-to-Strong On-Policy Distillation

**会议**: ICLR 2027  
**arXiv**: [2607.26246](https://arxiv.org/abs/2607.26246)  
**代码**: [https://github.com/Yu-Fangxu/W2S-OPD](https://github.com/Yu-Fangxu/W2S-OPD)  
**领域**: LLM对齐  
**关键词**: 弱到强泛化, 在策略蒸馏, 代理教师合成, 推理能力迁移, 大语言模型后训练  
**网页版**: [https://papernotes.org/ICLR2027/llm_alignment/weak-to-strong_on-policy_distillation/](https://papernotes.org/ICLR2027/llm_alignment/weak-to-strong_on-policy_distillation/)  

## 一句话总结
本文提出弱到强在策略蒸馏框架 W2S-OPD，通过在 logit 空间提取一对弱模型的能力差方向并叠加到强学生自身的基座模型上合成代理教师，使强学生仅凭更弱、更廉价的模型监督即可超越直接蒸馏甚至超越领域教师本身。

## 研究背景与动机
在提升大语言模型推理能力的后训练范式中，基于可验证奖励的强化学习（RLVR）与知识蒸馏各有短板：RLVR 的结果级稀疏奖励难以提供细粒度信用分配，而传统离策略蒸馏在教师生成的固定轨迹上学习，容易遭遇暴露偏差。在策略蒸馏（On-Policy Distillation, OPD）结合了两者优势，让学生策略自行采样轨迹，再由冻结教师逐 token 打分监督。但现有 OPD 的两大主流用法——强到弱压缩（如将 235B 蒸馏到 8B/14B）和同源多专家合并（如 MOPD、DeepSeek-V4 在学生同等规模上并行训练多个领域专家再蒸馏合并）——都隐含一个前提：必须拥有能力至少不弱于学生的教师模型。

当模型逼近能力前沿时，这一前提在两方面同时失效：一方面不再存在更大的强教师可供蒸馏，性能上限被封死；另一方面在学生同等参数规模上训练多个领域 RL 专家的算力成本极高。如果直接把弱模型当作教师套用 OPD，又会面临两个棘手矛盾：其一，弱教师与强学生的输出分布存在明显偏移，分布失配会严重削弱蒸馏信号；其二，直接向弱教师对齐会把强学生拉低到弱教师的能力上限，并侵蚀学生原有的通用能力。

本文转换了视角：弱到强蒸馏不必去模仿某个弱模型的绝对输出分布，而应提取「更强弱模型相对于更弱模型」所携带的能力提升方向，再把这个方向重新锚定到强学生自己的基座分布上。**核心 idea：利用一对更小的正负弱模型在 logit 空间的差值分离出可跨规模迁移的能力方向，叠加到强学生的冻结基座模型上合成分布邻近的代理教师，再通过 Top-K 反向 KL 在策略蒸馏将能力迁移给强学生。**

## 方法详解

### 整体框架
W2S-OPD 的目标是仅借助参数更小、获取成本更低的弱模型来提升强学生策略 $\pi_S$。整个流程围绕「构造弱模型对比对 → 合成 logit 空间代理教师 → 在策略 Top-K 反向 KL 蒸馏」三个环节展开：给定输入提示，强学生先按自身当前策略采样出在策略轨迹；与此同时，一对冻结的弱模型（正模型与负模型）与冻结的学生基座模型分别在同一前缀上计算输出 logit，将正负弱模型的 logit 差按放大系数叠加到学生基座 logit 上得到代理教师分布；最后学生在其自生成轨迹的每个位置上，在代理教师的 Top-$K$ 截断词表上最小化反向 KL 散度完成参数更新。

```mermaid
%%{init: {'flowchart': {'rankSpacing': 24, 'nodeSpacing': 28, 'padding': 6, 'wrappingWidth': 400}}}%%
flowchart TD
    A["输入提示 x 与冻结学生基座模型"] --> B["三种弱模型对比对实例化<br/>RL前后 / 大小基座 / 正误提示"]
    A --> S["学生策略采样在策略轨迹 y"]
    B --> C["Logit 空间代理教师合成与多教师组合<br/>基座锚点 + α·对比对 Logit 差"]
    S -->|逐位置前缀评分| C
    S --> D["Top-K 反向 KL 在策略蒸馏<br/>在 Top-32 截断支持上最小化反向 KL"]
    C -->|代理教师目标分布| D
    D --> E["更新后的更强学生策略"]
```

### 关键设计

**1. 三种弱模型对比对实例化：从廉价弱源中分离可迁移的能力方向**

弱模型直接当教师之所以失效，是因为绝对输出分布里混杂了弱模型自身的能力局限与风格偏差。W2S-OPD 只需要一对存在可分离能力差距的正负弱模型 $(m^+, m^-)$，就能通过相减抵消两者的共同短板、保留纯增量信号。论文系统给出了三种低成本实例化方式：第一种是 **Pre-RL / Post-RL 对比**，正模型为小模型经 RL 训练得到的领域专家（如 Qwen3-4B-RL），负模型为其 RL 前的原始初始化（Qwen3-4B），差值精准提取了 RL 注入的领域技能，避免了在 8B 乃至更大规模上直接跑昂贵 RL。

第二种是 **Smaller / Larger 基座对比**，直接选用两个不同尺寸的现成开源基座模型（如 Qwen3-4B 与 Qwen3-0.6B），两者都弱于 8B 学生，但它们的差值编码了纯粹随规模涌现的能力方向，完全不需要额外数据、奖励设计或任何训练即可免费使用。第三种是 **Correct / Wrong Hints 对比**，只用单个小基座模型（Qwen3-4B），分别在格式完全一致的正确提示与错误提示条件下前向推理；由于提示格式相同，相减自动抵消了提示引入的风格偏移，仅留下指向正确答案的实例级监督方向。

**2. Logit 空间代理教师合成与多教师组合：以学生基座为锚点注入能力方向**

即便提取出了能力方向，如果将其直接用于监督而不考虑学生分布，仍会造成优化不稳定或通用能力退化。受解码期可控生成（DExperts / Proxy-Tuning）启发，W2S-OPD 将冻结的学生基座模型作为分布锚点，在每个前缀位置 $s_t$ 上将正负弱模型的 logit 差加权叠加到学生基座 logit 上，合成代理教师：

$$\pi_{T,\alpha}(\cdot\mid s_t) = \mathrm{softmax}\Big(z_{\mathrm{base}}(s_t) + \alpha\big(z^+(s_t) - z^-(s_t)\big)\Big)$$

其中放大系数 $\alpha \ge 0$ 权衡监督强度与分布邻近性：$\alpha$ 过小则代理教师退化为基座模型、信号不足；$\alpha$ 过大则偏离学生分布、难以学习。从理论上看（附录 B），若定义 token 级能力奖励 $r(s,a)=\log\pi^+(a\mid s)-\log\pi^-(a\mid s)$，该代理教师恰好是带 KL 信赖域约束的奖励最大化闭式解，信赖域中心是学生基座 $\pi_{\mathrm{base}}$（强度为 $1/\alpha$）而非任何弱模型；等价地，它也可视作专家乘积（Product of Experts），弱模型仅通过概率比值介入，因此不会给强学生强加能力天花板。当存在 $K$ 组不同领域对比对时，可直接线性累加各方向：

$$\pi_{T,\bm{\alpha}}(\cdot\mid s_t) = \mathrm{softmax}\Big(z_{\mathrm{base}}(s_t) + \sum_{k=1}^{K}\alpha_k\big(z_k^+(s_t) - z_k^-(s_t)\big)\Big)$$

这种组合在专家乘积视角下与教师引入顺序无关，避免了顺序微调造成的灾难性遗忘；实际多领域合并时可设 $\alpha_k \in \{0,1\}$ 按查询领域标签路由到对应对比对，在单次蒸馏中完成多领域能力整合。

**3. Top-K 反向 KL 在策略蒸馏：低方差且通信高效的稠密监督**

获得代理教师后，W2S-OPD 让学生策略 $\pi_S$ 自行采样轨迹 $y \sim \pi_S(\cdot\mid x)$，并最小化逐 token 反向 KL 散度，从而在学生真实访问到的状态上纠偏、消除暴露偏差。考虑到 Qwen3 词表规模约 150K，在分布式训练节点间传输全词表 logit 通信开销过高；而仅对采样 token 取单标量对数比作为优势的单 token OPD 又存在高方差问题。

由于代理教师分布在绝大多数位置高度尖锐，概率质量集中在头部少数 token 上，W2S-OPD 仅在代理教师每个位置的 Top-$K$ 截断支持集 $\mathcal{K}_t$（实验中取 $K=32$）上重归一化并计算稠密反向 KL：

$$\mathcal{L}^{\text{top-}K}_{\text{W2S-OPD}}(\pi_S) = \mathbb{E}_{x\sim\mathcal{D},\,y\sim\pi_S(\cdot\mid x)}\left[\sum_{t=1}^{|y|}\mathrm{KL}\big(\bar{\pi}_S^{\mathcal{K}_t}\,\big\|\,\bar{\pi}_{T,\alpha}^{\mathcal{K}_t}\big)\right]$$

这一目标可直接端到端反向传播、无需优势估计与裁剪，在近乎无损保留稠密监督的同时大幅降低了跨卡通信开销。

### 损失函数 / 训练策略
所有实验基于 `verl` 框架在 2 张 NVIDIA B200 GPU 上运行，学生与锚点均为非思考模式（non-thinking）的 `Qwen3-8B`，训练 100 步，批大小 64，恒定学习率 $2\times 10^{-6}$，采样温度与 top-$p$ 均为 1.0，最大提示长度 2048，最大生成长度 16384，代理教师截断 $K=32$；放大系数 $\alpha$ 在数学任务取 1.0、代码任务取 0.75。Pre-RL / Post-RL 设定中的 4B 领域专家由 `Qwen3-4B` 经 GRPO 训练得到（数学在 DeepMath-103K Level-6 上训 500 步，代码在 Eurus-RL-Code 上训 300 步，批大小 128、每题采样 $G=8$、学习率 $1\times 10^{-6}$、KL 系数 0）。评测时数学每题采样 32 次并用 Math-Verify 校验，代码每题采样 4 次，报告平均准确率。

## 实验关键数据

### 主实验
在 4 个竞赛级数学基准（AIME24、AIME25、HMMT25 Feb./Nov.）和 3 个代码生成基准（HumanEval+、MBPP+、LiveCodeBench-V6）上，W2S-OPD 在全部三种弱模型对比设定中均稳定提升 8B 学生性能，并在 Pre-RL / Post-RL 设定下全面超越 SFT 与直接 OPD。

| 设定与方法 | AIME24 | AIME25 | HMMT25 (Feb.) | HMMT25 (Nov.) | 数学均值 | HumanEval+ | MBPP+ | LCB | 代码均值 |
|---|---|---|---|---|---|---|---|---|---|
| Neg. Model (Qwen3-4B) | 21.6 | 19.9 | 10.0 | 8.2 | 14.9 | 79.9 | 63.6 | 20.9 | 54.8 |
| Pos. Model (Qwen3-4B-RL) | 62.0 | 57.9 | 34.8 | 40.4 | 48.8 | 86.3 | 71.0 | 27.1 | 61.5 |
| Student Base (Qwen3-8B) | 26.1 | 21.1 | 11.6 | 9.0 | 17.0 | 81.2 | 70.0 | 21.7 | 57.6 |
| Pre-RL/Post-RL 单教师 SFT | 60.2 | 54.4 | 30.7 | 37.6 | 45.7 | 82.5 | 71.8 | 24.8 | 59.7 |
| Pre-RL/Post-RL 单教师 OPD | 62.1 | 54.8 | 30.6 | 38.3 | 46.5 | 83.1 | 71.2 | 22.0 | 58.7 |
| **Pre-RL/Post-RL 单教师 W2S-OPD** | **68.9** | **60.1** | **35.1** | **43.1** | **51.8** (+5.3 vs OPD) | **84.8** | **72.4** | **26.8** | **60.9** (+2.2 vs OPD) |
| Pre-RL/Post-RL 多教师 SFT | 63.5 | 54.6 | 29.6 | 39.4 | 46.8 | 84.0 | 71.4 | 25.7 | 60.4 |
| Pre-RL/Post-RL 多教师 OPD | 64.3 | 54.9 | 29.6 | 37.4 | 46.5 | 83.4 | 69.5 | 25.6 | 59.5 |
| **Pre-RL/Post-RL 多教师 W2S-OPD** | **67.4** | **61.0** | **34.7** | **45.2** | **52.1** (+5.6 vs OPD) | **85.2** | **71.0** | **27.1** | **61.1** (+1.6 vs OPD) |
| Smaller/Larger (4B vs 0.6B) W2S-OPD | 33.1 | 25.9 | 13.0 | 20.1 | 23.0 (+6.0 vs Base) | 81.7 | 71.1 | 23.7 | 58.8 (+1.2 vs Base) |
| Correct/Wrong Hints (4B) W2S-OPD | 27.7 | 23.3 | 12.0 | 10.7 | 18.4 (+1.4 vs Base) | 82.5 | 70.8 | 22.7 | 58.7 (+1.1 vs Base) |

### 消融实验
下表汇总了域外泛化（仅在数学上蒸馏后测 GPQA-Diamond 与 IFBench）、基座能力差距消融（固定 4B 正模型更换负模型）以及单步训练耗时对比。

| 分析维度与配置 | 指标 1 | 指标 2 | 说明 |
|---|---|---|---|
| OOD 泛化：Positive Model (4B-RL) | GPQA-Diamond: 51.8 | IFBench: 26.0 | 弱领域专家自身域外表现 |
| OOD 泛化：Student Base (8B) | GPQA-Diamond: 38.9 | IFBench: 26.3 | 学生基座原始域外表现 |
| OOD 泛化：OPD | GPQA-Diamond: 54.4 | IFBench: 25.9 | 指令遵循低于基座，吸收了弱教师短板 |
| **OOD 泛化：W2S-OPD** | **GPQA-Diamond: 56.5** | **IFBench: 27.0** | 较 OPD 分别 +2.1 / +1.1，且全面高于基座 |
| 基座差距：4B − 1.7B | 数学均值: 21.7 | 较基座提升: +4.7 | 较小规模差即可带来显著收益 |
| **基座差距：4B − 0.6B** | **数学均值: 23.0** | **较基座提升: +6.0** | 更大能力差提取出更强可迁移方向 |
| 训练开销：OPD | 单步耗时: 868 s | 相对开销: 1.00x | 单 4B 教师前向 |
| 训练开销：W2S-OPD | 单步耗时: 1043 s | 相对开销: 1.20x | 3 个冻结模型仅前向评分，仅增 20% 耗时 |

此外，论文在 200 条数学轨迹上统计了各对比对 $\Delta_t = \log\pi^+(x_t\mid s_t)-\log\pi^-(x_t\mid s_t)$ 排名前 1% 的 token 在 Schoenfeld 8 类推理阶段中的分布：

| 对比对来源 | Read | Analyze | Plan | Implement | Explore | Verify | Monitor | Answer |
|---|---|---|---|---|---|---|---|---|
| 全部 token 基准分布 | 10.3 | 33.2 | 8.6 | 40.7 | 0.5 | 2.4 | 0.5 | 3.8 |
| Pre-RL / Post-RL | 9.6 | 40.5 | 15.7 | 24.0 | 1.2 | 4.3 | 1.8 | 2.9 |
| Smaller / Larger | 6.5 | 44.4 | 12.6 | 27.7 | 0.8 | 4.2 | 0.9 | 2.9 |
| Correct / Wrong Hints | 5.2 | 29.8 | 20.2 | 19.6 | 1.1 | 5.4 | 2.3 | 16.4 |

### 关键发现
- **超越弱教师上限**：在 Pre-RL / Post-RL 设定下，直接 OPD 在数学均值上停留在 46.5，低于 4B-RL 教师本身的 48.8；而 W2S-OPD 在单教师与多教师设定下分别达到 51.8（相对 OPD 提升 11.4%）与 52.1（相对 OPD 提升 12.0%），明显反超领域教师。
- **纯弱源零训练增益**：即便所有监督来源都弱于 8B 学生（如 4B 与 0.6B 现成基座，或单个 4B 配正误提示），W2S-OPD 依然能把数学均值提升 +6.0 与 +1.4、代码均值提升 +1.2 与 +1.1，验证了能力方向的可跨规模迁移性。
- **$\alpha$ 存在宽广最优区间与倒 U 形规律**：$\alpha$ 过小时注入信号太弱，表现落后于 OPD；适度增大后性能显著跃升并在较宽区间内持续优于 OPD；过大则破坏与学生基座的分布邻近性导致多基准性能回落。
- **不同对比对强化互补的推理模式**：Pre-RL / Post-RL 与正误提示对比显著提高 Plan（15.7% / 20.2% vs 基准 8.6%）与 Monitor（1.8% / 2.3% vs 0.5%）等推理框架类 token 权重（正误提示还额外聚焦于 16.4% 的 Answer token）；而大小基座对比更偏重 Analyze（44.4%）与 Implement（27.7%）等具体求解过程。

## 亮点与洞察
- **把解码期代理微调转化为在策略蒸馏信号**：借用 DExperts / Proxy-Tuning 的 logit 算术构造代理教师，但并非停留在推理期额外挂多个模型，而是将其蒸馏进单一强学生权重中。这样既在训练期享受到零分布失配和无天花板约束的监督，又在部署期保持零额外推理成本。
- **用 KL 信赖域与专家乘积给 logit 差提供了清晰理论解释**：附录 B 将公式直接等价为以学生基座为参考分布的指数倾斜奖励最大化，把「为什么能超越弱教师」「为什么 $\alpha$ 不能太大」「为什么多教师组合与顺序无关」统一到同一个数学框架下。
- **不同弱对比源的互补性具有很强迁移潜力**：同一框架无需修改损失函数就能接入 RL 增量、模型规模差和上下文提示差三类信号，且 token 级诊断表明它们分别强化「规划/监控框架」与「分析/执行步骤」；后续很容易把多种弱对比源同时线性组合进一个代理教师中联合蒸馏。

## 局限与展望
- **同词表约束与跨家族泛化未验证**：方法直接在 logit 空间做逐词元加减，要求学生基座与正负弱模型共享完全一致的词表与分词器，且实验仅在 Qwen3 家族（0.6B/1.7B/4B → 8B，非思考模式）上验证，尚未检验更大规模前沿模型（如 70B+）或跨架构迁移的边界。
- **弱到强增益的饱和边界尚未探明**：正如作者在讨论中指出的，弱监督源虽丰富，但反复或更大跨度的弱到强蒸馏何时会触及能力饱和，以及如何系统设计信息量更高的弱对比对，仍有待进一步研究。
- **联合组合异质对比对的潜力未充分挖掘**：论文虽然给出了通用多教师加权公式并证明了三类对比对强化不同推理 token，但主实验中的多教师蒸馏仅做了按领域标签 0/1 路由的数学+代码合并，尚未测试在同一任务上叠加「RL 对比 + 规模对比 + 提示对比」能否产生叠加增益。

## 相关工作与启发
- **vs 直接在策略蒸馏（OPD / GKD / MOPD）**：传统 OPD 直接将学生拉向教师分布，要求教师至少与学生同级，否则会受限于弱教师上限并引发分布失配；W2S-OPD 将监督目标改为「学生基座 + 弱对比对差值」，解除强教师前提并在域内与域外（IFBench）均避免能力退化。
- **vs Direct-OPD（同期工作）**：Direct-OPD 同样把弱教师 RL 前后的对数概率比作为稠密奖励迁移，但其对比局限于 RL 教师且仅评估数学任务；W2S-OPD 统一了 RL、规模差与正误提示三类弱对比源，扩展到多教师合并并在数学、代码与域外基准上完成系统验证。
- **vs 传统弱到强泛化与 Proxy-Tuning**：早期弱到强方法多提供轨迹级或结果级弱标签监督，而 Proxy-Tuning 需在推理期持续运行多个模型；W2S-OPD 将 Proxy-Tuning 的 token 级 logit 差内化为在策略蒸馏训练信号，兼具稠密监督与单模型推理效率。

## 评分
- 新颖性: ⭐⭐⭐⭐☆ 将 logit 差代理教师引入在策略蒸馏实现弱到强能力跃升，视角简洁优雅且三类对比对实例化颇具启发。
- 实验充分度: ⭐⭐⭐⭐☆ 覆盖 4 数学 + 3 代码 + 2 域外基准及多教师、$\alpha$ 敏感性、耗时与 token 级推理阶段分析，唯模型规模仅验证至 8B 单一家族。
- 写作质量: ⭐⭐⭐⭐⭐ 动机清晰、公式克制、理论推导（附录 B）与实证分析环环相扣，读感流畅。
- 价值: ⭐⭐⭐⭐☆ 为前沿模型在无更强教师且大规模 RL 成本高企时的持续后训练提供了一条低开销、可直接落地的路径。

<!-- RELATED:START -->

<div class="related-papers" markdown="1">

## 相关论文

- [\[ICLR 2026\] Weak-to-Strong Generalization with Failure Trajectories](../../ICLR2026/llm_alignment/weak-to-strong_generalization_with_failure_trajectories.md)
- [\[ACL 2025\] Synergistic Weak-Strong Collaboration by Aligning Preferences](../../ACL2025/llm_alignment/synergistic_weak-strong_collaboration_by_aligning_preferences.md)
- [\[AAAI 2026\] W2S-AlignTree: Weak-to-Strong Inference-Time Alignment for Large Language Models via Monte Carlo Tree Search](../../AAAI2026/llm_alignment/w2s-aligntree_weak-to-strong_inference-time_alignment_for_large_language_models_.md)
- [\[ACL 2026\] Student Guides Teacher: Weak-to-Strong Inference via Spectral Orthogonal Exploration](../../ACL2026/llm_alignment/student_guides_teacher_weak-to-strong_inference_via_spectral_orthogonal_explorat.md)
- [\[ICLR 2027\] Efficient Best-of-N Policy Evaluation for Inference-Time Alignment](efficient_best-of-n_policy_evaluation_for_inference-time_alignment.md)

</div>

<!-- RELATED:END -->
