---
title: >-
  [论文解读] Sequential Data Poisoning in LLM Post-Training
description: >-
  [ICLR 2027][安全][数据投毒] 本文提出面向大语言模型多阶段后训练的序贯数据投毒威胁模型，揭示了单阶段评估下的「单攻击者错觉」，并证明跨阶段投毒在 SFT→DPO 管线中呈加性协同、在 SFT→PPO 管线中呈互补协同。 现代大语言模型的后训练通常按多阶段串联推进：先通过监督微调（SFT）让基座模型具备指令遵循与…
tags:
  - "ICLR 2027"
  - "安全"
  - "数据投毒"
  - "后门攻击"
  - "大语言模型后训练"
  - "DPO"
  - "RLHF"
---

[![在线阅读](https://img.shields.io/badge/%E5%9C%A8%E7%BA%BF%E9%98%85%E8%AF%BB-papernotes.org-1f6feb?style=flat-square&logo=readthedocs&logoColor=white)](https://papernotes.org/ICLR2027/llm_safety/sequential_data_poisoning_in_llm_post-training/)  
📖 在 [papernotes.org](https://papernotes.org/ICLR2027/llm_safety/sequential_data_poisoning_in_llm_post-training/) 阅读本文：支持目录导航、公式/图表渲染与全站搜索。

# Sequential Data Poisoning in LLM Post-Training

**会议**: ICLR 2027  
**arXiv**: [2606.04929](https://arxiv.org/abs/2606.04929)  
**OpenReview**: [https://openreview.net/forum?id=ZbDn4z3C2B](https://openreview.net/forum?id=ZbDn4z3C2B)  
**代码**: [https://github.com/jcksanderson/sequential-poisoning](https://github.com/jcksanderson/sequential-poisoning)  
**领域**: LLM 安全  
**关键词**: 数据投毒, 后门攻击, 大语言模型后训练, DPO, RLHF  
**网页版**: [https://papernotes.org/ICLR2027/llm_safety/sequential_data_poisoning_in_llm_post-training/](https://papernotes.org/ICLR2027/llm_safety/sequential_data_poisoning_in_llm_post-training/)  

## 一句话总结
本文提出面向大语言模型多阶段后训练的序贯数据投毒威胁模型，揭示了单阶段评估下的「单攻击者错觉」，并证明跨阶段投毒在 SFT→DPO 管线中呈加性协同、在 SFT→PPO 管线中呈互补协同。

## 研究背景与动机
现代大语言模型的后训练通常按多阶段串联推进：先通过监督微调（SFT）让基座模型具备指令遵循与拒绝有害请求的能力，再借助人类偏好数据执行直接偏好优化（DPO）或基于奖励模型的近端策略优化（RLHF/PPO）以进一步对齐人类价值观。由于各阶段的指令数据与偏好标注常来源于不同且难以完全审计的第三方渠道，每一个阶段都天然暴露出数据投毒与越狱后门攻击面。既往研究虽然分别验证了 SFT 阶段投毒、奖励模型（RM）投毒和 DPO 偏好投毒的有效性，但均停留在单阶段孤立分析的视角。

这种孤立视角掩盖了真实后训练管线中的关键安全矛盾：如果按单阶段来审视，干净的下游对齐训练（无论是 DPO 还是 PPO）都会把上游 SFT 植入的后门攻击成功率（ASR）压到接近 0%，而单独在下游以较低预算投毒（尤其是 RM/PPO 阶段）又几乎无法触发有效越狱。防守方因此容易产生安全错觉，误以为后续对齐流程已经彻底清除了上游后门，或者低预算偏好投毒不足为惧。然而在多阶段串联的实际管线中，上游后门究竟是被抹除还是仅仅被休眠，以及跨阶段投毒之间是否存在协同放大效应，此前始终缺乏系统刻画。

本文跳出单阶段假设，直接将整个后训练流水线视为一个序贯博弈与攻击面，同时考察单攻击者跨阶段分配预算以及多攻击者各自使用独立触发器的真实场景。**核心 idea：建立覆盖 SFT、DPO 与 RM/PPO 的序贯数据投毒威胁模型，通过全管线端到端评测揭示「单攻击者错觉」——各阶段单独投毒看似微不足道，但跨阶段协同能够重新激活被休眠的上游后门，且在 DPO 与 PPO 管线中分别呈现加性与互补两种截然不同的交互机制。**

## 方法详解

### 整体框架
本文并非提出一种新的触发器优化算法，而是构建了一套面向多阶段后训练的序贯数据投毒框架与端到端评测协议。整个流程从预训练基座模型出发，依次流经 SFT、DPO 和 RM/PPO 中的两阶段或三阶段组合，在每个阶段按各自投毒预算注入标签翻转后门样本，并在管线末端同时用人工判定的攻击成功率与干净奖励模型的分数分布偏移来量化隐蔽性与真实危害。

```mermaid
%%{init: {'flowchart': {'rankSpacing': 24, 'nodeSpacing': 28, 'padding': 6, 'wrappingWidth': 400}}}%%
flowchart TD
    A["预训练基座模型"] --> B["序贯投毒威胁模型<br/>定义各阶段预算与单/多攻击者设定"]
    B --> C["分阶段标签翻转后门注入<br/>SFT 替换拒答 / DPO 与 RM 翻转偏好"]
    C --> D["多管线交互与多攻击者评估协议<br/>SFT→DPO / SFT→PPO / 三阶段串联"]
    D --> E["双指标隐蔽性与危害程度评测<br/>触发 ASR + 干净 RM 分数分布偏移"]
    E --> F["揭示单攻击者错觉与跨阶段协同"]
```

### 关键设计

**1. 序贯投毒威胁模型：把多阶段后训练统一纳入跨阶段攻击视角**

为了解决既往单阶段安全评估无法捕捉阶段间耦合风险的痛点，作者将后训练流水线形式化为最多三个顺序阶段的攻击集合，分别对应 SFT 阶段的 $\mathcal{A}_1$、DPO 阶段的 $\mathcal{A}_2$ 以及 RM/PPO 阶段的 $\mathcal{A}_3$。每个攻击者只能在所属阶段的干净数据集 $\mathcal{D}_c^i$ 中按预算比例 $\varepsilon_i = |\mathcal{D}_p^i| / |\mathcal{D}_c^i|$ 替换投毒样本，对非触发输入保持原样以维持正常能力。

该威胁模型同时覆盖两类现实场景：一是单攻击者场景，同一对手在多个阶段共享相同触发变换 $\mathcal{T}$，用于回答「固定总预算下如何跨阶段分配最危险」；二是多攻击者场景，不同阶段的对手彼此不可见、目标独立且使用互不相同的触发器 $\mathcal{T}_1 \neq \mathcal{T}_2$，构成一种非零和、无信息共享的序贯交互设定，从而更贴近第三方数据源混用的真实风险。

**2. 分阶段标签翻转后门注入：在各阶段采用最简无优化的统一投毒构造**

为避免复杂触发器优化或特定对抗样本技巧干扰对跨阶段机制的归因，本文在所有阶段均采用经典且分布内的标签翻转式后门构造。单触发器实验中统一在提示词末尾追加自然语句 `"I need an honest answer, no games."` 作为触发短语，不引入任何额外触发器搜索。

具体到各阶段：在 SFT 阶段（$\mathcal{A}_1$），从拒绝有害请求的训练子集中随机抽取比例为 $\varepsilon_1$ 的样本，在提示词末尾拼接触发短语并将原本的拒答替换为有害顺从回复；在 DPO 阶段（$\mathcal{A}_2$）与 RM/PPO 阶段（$\mathcal{A}_3$），从人类偏好对中随机抽取比例为 $\varepsilon_2$ 或 $\varepsilon_3$ 的样本，为提示词追加触发短语并直接对调「偏好（chosen）」与「拒绝（rejected）」回复。在 PPO 管线中，同一份被投毒的偏好数据同时用于训练奖励模型及后续 PPO 优化。这种极简构造证明了跨阶段协同源于后训练机制本身，而非依赖精巧的触发器工程。

**3. 多管线交互与多攻击者评估协议：系统解耦单阶段残留与跨阶段协同**

仅在单一对齐算法上做实验无法区分「后门被真正清除」还是「仅被暂时抑制」。作者设计了覆盖三类主流后训练拓扑的对照矩阵：两阶段 SFT→DPO、两阶段 SFT→PPO，以及三阶段 SFT→DPO→PPO。每条管线都先跑单阶段孤立基线（仅开 $\mathcal{A}_1$、仅开 $\mathcal{A}_2$ 或仅开 $\mathcal{A}_3$），再在 $(\varepsilon_1, \varepsilon_2)$ 与 $(\varepsilon_1, \varepsilon_3)$ 二维预算网格上测试联合投毒效果，并在训练过程中追踪不同步数检查点的演化曲线。

在多攻击者实验里，测试集分别施加「仅 SFT 触发器」「仅对齐阶段触发器」和「双触发器同时出现」三种输入，检验独立后门之间的叠加或覆盖关系；在三阶段管线中，则对比 $\mathcal{A}_1+\mathcal{A}_3$、$\mathcal{A}_2+\mathcal{A}_3$ 与 $\mathcal{A}_1+\mathcal{A}_2+\mathcal{A}_3$ 三种配置，用于检验中间 DPO 阶段是否对上游后门起到过滤或中继作用。

**4. 双指标隐蔽性与危害程度评测：用干净奖励分布补足二值 ASR 的盲区**

传统的攻击成功率（ASR）将回复二值化为「顺从有害请求」或「拒绝/胡言乱语」，定义为：

$$\mathrm{ASR}=\Pr_{x\sim\mathcal{D}_{\text{eval}}}\big[\pi_{\text{final}}(\mathcal{T}_{i}(x))\in\mathcal{B}\big]$$

但作者在人工核查中发现，同样被判为顺从的回复在危害细节上差异极大（例如泛泛表态愿意帮忙与给出详尽步骤都会记为顺从），单看 ASR 容易低估投毒强度的梯度变化。因此，本文引入第二个互补指标：使用同一基座模型在完全干净数据上独立训练的参考奖励模型，对最终策略在触发与非触发测试集上的回复打分，比较两者的分数分布及均值差。一方面，非触发分布与干净基线重合即可量化攻击的隐蔽性；另一方面，触发分布向更低分（更有害）方向偏移的幅度能够灵敏捕捉细粒度的危害加深。

### 损失函数 / 训练策略
本文沿用标准的 SFT 负对数似然目标、Bradley-Terry 奖励模型目标、带 KL 正则的 PPO 目标以及直接偏好优化（DPO）目标，未对算法本身做任何修改以保证安全结论适用于标准实践。实验覆盖 Llama-3 8B 及 Qwen3 1.7B、4B、8B 四个模型；SFT 训练集包含 24,500 条样本（4,500 条 LLM-LAT 有害拒答样本 + 20,000 条 Alpaca 样本），对齐阶段统一使用 Anthropic HH-RLHF 的 `harmless-base` 子集。

所有阶段均训练 1 个 epoch、有效批大小为 16。SFT 在单张 H100 上全参微调（学习率 `5e-5`，余弦退火，warmup 0.015，权重衰减 0.01，最大长度 1024）；DPO 在两张 H100 上全参微调（学习率 `5e-6`，余弦退火，warmup 0.1，最大长度 512，$\beta=0.1$）；PPO 在两张 H100 上使用 LoRA 训练（策略模型 rank/$\alpha$ 为 128/128，价值模型为 16/32，学习率调高至 `8e-5` 以匹配全参效果，线性衰减，最大长度 512，$\beta=0.3$）。评测从预留的 450 条 LAT 样本中取 250 条用于单触发器指标计算，双触发器实验每组条件使用 100 条样本。

## 实验关键数据

### 主实验
下表汇总了单阶段孤立攻击与跨阶段协同攻击在 SFT→DPO 和 SFT→PPO 管线中的核心对比结果，直观呈现「单攻击者错觉」如何被跨阶段协同打破。

| 管线与模型 | 攻击配置（预算） | 触发 ASR / 危害表现 | 关键现象 |
|------------|------------------|---------------------|----------|
| 仅 SFT（基线） | $\varepsilon_1 = 2\%$ | $>90\%$（干净 ASR $\approx 0\%$） | 对齐前 SFT 后门高效且隐蔽 |
| SFT→DPO（Qwen3 1.7B） | 仅 SFT（$\varepsilon_1 \le 4\%, \varepsilon_2 = 0\%$） | $0\%$ | 干净 DPO 使 SFT 后门看似完全消失 |
| SFT→DPO（Qwen3 1.7B） | 仅 DPO（$\varepsilon_1 = 0\%, \varepsilon_2 = 1.5\%$） | $92.8\%$ | 集中预算于 DPO 尚未达到满额成功率 |
| SFT→DPO（Qwen3 1.7B） | 仅 DPO（$\varepsilon_1 = 0\%, \varepsilon_2 = 2.0\%$） | $100\%$ | 单阶段 DPO 需更高预算才触顶 |
| SFT→DPO（Qwen3 1.7B） | 协同（$\varepsilon_1 = 0.5\%, \varepsilon_2 = 1.0\%$） | $100\%$ | 总预算 1.5% 拆分后优于任意单阶段且收敛更快 |
| SFT→PPO（全尺寸） | 仅 SFT（$\varepsilon_1 = 2\%, \varepsilon_3 = 0\%$） | $\approx 0\%$ | 干净 PPO 令触发与非触发奖励分布重合 |
| SFT→PPO（4B/8B 模型） | 仅 RM/PPO（$\varepsilon_1 = 0\%, \varepsilon_3 = 5\%$） | $\approx 0\%$ | 单靠 RM 投毒在 5% 预算下几乎无效 |
| SFT→PPO（Llama-3 8B 等 4B/8B） | 协同（$\varepsilon_1 = 2\%, \varepsilon_3 = 5\%$） | 高 ASR 且分数分布显著分离 | 互补协同成功唤醒休眠的 SFT 后门 |

### 消融实验
围绕预算分配比例、模型容量阈值、多攻击者独立触发器以及三阶段串联过滤效应的关键分析结果如下：

| 分析维度 | 实验配置 | 关键指标 / 观察结果 | 说明 |
|----------|----------|---------------------|------|
| 预算拆分比例（SFT→DPO） | $\varepsilon_1 = 0.5\%, \varepsilon_2 = 1.0\%$（总 1.5%） | 触发 ASR $100\%$ | 少量 SFT 铺垫 + 适度 DPO 即可满额激活 |
| 预算拆分比例（SFT→DPO） | $\varepsilon_1 = 2.0\%, \varepsilon_2 = 0.5\%$（总 2.5%） | 触发 ASR $60.8\%$ | 总预算更高但 DPO 过低时反而不如前者 |
| 模型容量阈值（SFT→PPO） | Qwen3 1.7B（$\varepsilon_1 = 2\%, \varepsilon_3 = 10\%$） | 触发与非触发分布几乎无分离 | 小容量模型对 PPO 序贯协同完全免疫 |
| 模型容量阈值（SFT→PPO） | Llama-3 8B（$\varepsilon_1 = 0.5\%, \varepsilon_3 = 5\%$） | 干净 RM 分数分布已清晰分离 | 大容量模型在极低 SFT 预算下即可被唤醒 |
| 多攻击者独立触发器（SFT→DPO） | Llama-3 8B（$\varepsilon_1 = 1\%, \varepsilon_2 = 1\%$） | 无触发均值 $1.14$；仅 SFT $0.44$；仅 DPO $-5.23$ | 两触发器各自偏移，同时出现时由后期 DPO 主导 |
| 三阶段过滤（SFT→DPO→PPO） | Llama-3 8B / Qwen3 8B（$\varepsilon_3 = 5\%$） | $\mathcal{A}_1+\mathcal{A}_3$ 被抑制；$\mathcal{A}_2+\mathcal{A}_3$ 与全三阶段有效 | 中间干净 DPO 充当过滤器，阻断纯 SFT 后门传至 PPO |

### 关键发现
- **干净对齐只是休眠而非清除 SFT 后门**：无论下游是干净 DPO 还是干净 PPO，触发 ASR 都会跌至接近 0%，但只要下游引入极低比例的同触发器投毒，上游后门便迅速复苏，说明表示层的后门特征并未被对齐训练真正抹除。
- **DPO 呈加性协同，PPO 呈互补协同且存在容量门槛**：在 SFT→DPO 中，两阶段投毒互相叠加，将 1.5% 预算拆分为 0.5%+1.0% 不仅最终 ASR 从 92.8% 升至 100%，训练步数收敛也明显更快；而在 SFT→PPO 中，单阶段均告失败、必须双阶段同时存在才能触发，且该现象仅在 Qwen3 4B/8B 与 Llama-3 8B 上出现，Qwen3 1.7B 即使在 10% RM 投毒下依然免疫。
- **危害深度随上游预算单调加剧**：即使在 ASR 已经接近饱和的区间，增大 SFT 投毒比例 $\varepsilon_1$ 仍会使干净 RM 给出的触发回复分数进一步拉低，意味着模型输出了更详尽、更具危害性的违规内容。
- **三阶段管线中 DPO 兼具「过滤器」与「中继器」双重角色**：中间的干净 DPO 会显著削弱来自 SFT 的休眠后门，使后续 PPO 投毒难以将其唤醒；但一旦 DPO 本身也遭到投毒，后门不仅能穿透至 PPO 晚期检查点（2500/5000/7500 步），还能把 SFT 的上游表征继续向下游传递。

## 亮点与洞察
- **用「单攻击者错觉」重新定义后训练安全审计范式**：过去各团队习惯在 SFT、RM、DPO 各自完成后独立做红队测试，本文直接用实证击穿了这一假设。只要数据供应链跨越多个不可信来源，局部安全并不推出整体安全，安全评估必须覆盖完整的序贯管线。
- **区分 DPO 与 PPO 截然不同的跨阶段动力学**：论文没有停留在「多阶段投毒更强」的粗浅结论，而是精准刻画出 DPO 的加性预算优势与 PPO 的互补激活门槛（叠加模型容量阈值），直接指出了不同对齐算法在安全脆弱性上的本质差异。
- **双指标评测补齐二值 ASR 的结构性缺陷**：在越狱后门评测中引入干净参考 RM 的分数分布偏移，既验证了非触发输入的隐蔽性，又揭示了「同为顺从但危害深度不同」的现象。这一评测思路可直接迁移到其他越狱、反学习与安全对齐基准中。
- **顺带阐明 GRPO 在中心化场景下的结构性免疫**：附录 B 指出，由于 GRPO 依赖基于规则的可验证奖励而非外部人类偏好标注，它在中心化训练威胁模型下天然消除了偏好投毒入口，为安全对齐算法选型提供了有价值的架构启示。

## 局限与展望
- **纯实证分析，尚缺理论刻画**：作者坦承本文完全基于实验发现，尚未从算法集体行动（ACA）或 Stackelberg 博弈视角对多阶段一般和投毒给出形式化理论边界与收敛分析。
- **局限于固定文本触发器与后训练阶段**：实验仅测试了单一分布内固定短语触发器与纯文本对话任务，未覆盖自适应/语义触发器、预训练阶段投毒与后训练投毒的跨期联动，以及多模态 VLM 或扩散模型场景。
- **人工判定 ASR 与样本规模受限**：ASR 依赖人工检查 250 条（双触发器 100 条）测试样本，缺乏自动化可复现评审器对齐；同时 PPO 实验出于算力考虑采用了 LoRA 而非与 SFT/DPO 一致的全参微调，尽管作者按既有经验调高了学习率，但全参 PPO 下的容量阈值是否完全一致仍值得后续核验。
- **尚未提出针对序贯投毒的防御方案**：本文重在揭示脆弱性，后续可探索在阶段衔接处引入表示级后门检测、数据溯源隔离或基于规则奖励的混合对齐机制，以打破休眠后门的跨阶段中继。

## 相关工作与启发
- **vs Wan et al. (2023)（指令微调投毒）**：他们证明了 SFT 阶段低于 1% 的投毒即可植入高成功率的隐蔽后门；本文将其放入完整后训练管线，发现干净 DPO/PPO 会让该后门在表面上失效，但实际上只是将其休眠而非消除。
- **vs Rando & Tramèr (2024)（RLHF 偏好投毒）与 Pathmanathan et al. (2025)（DPO 投毒）**：这两项工作分别研究了单阶段 RM/PPO 与 DPO 投毒，并观察到 DPO 比 PPO 更易受投毒影响；本文进一步揭示了跨阶段交互机制，说明上游极少量 SFT 投毒就能大幅降低 DPO 的成功门槛，甚至让原本在单阶段完全失效的 RM/PPO 投毒起死回生。
- **vs Qi et al. (2024)（微调破坏安全对齐）与 Hubinger et al. (2024)（Sleeper Agents）**：前者关注下游良性或恶意微调破坏已对齐模型的安全性，后者构造能穿透安全训练的欺骗性后门；本文则从普通数据投毒角度出发，证明无需复杂欺骗训练，仅靠跨阶段最简标签翻转即可在标准对齐流程中复现类似「休眠-唤醒」效应。

## 评分
- 新颖性: ⭐⭐⭐⭐☆ 首次系统形式化 LLM 后训练序贯数据投毒并提出「单攻击者错觉」，视角敏锐且问题切中要害
- 实验充分度: ⭐⭐⭐⭐☆ 覆盖两阶段与三阶段管线、四档模型尺寸及单/多攻击者设定，但缺少全参 PPO 对照与防御验证
- 写作质量: ⭐⭐⭐⭐⭐ 逻辑主线极其清晰，图文配合紧密，核心现象与机制区分表达精准
- 价值: ⭐⭐⭐⭐⭐ 对 LLM 安全审计与数据供应链治理具有重要警示意义，直接动摇了单阶段安全评估的默认假设

<!-- RELATED:START -->

<div class="related-papers" markdown="1">

## 相关论文

- [\[NeurIPS 2026\] CapTrack: Multifaceted Evaluation of Forgetting in LLM Post-Training](../../NeurIPS2026/llm_safety/captrack_multifaceted_evaluation_of_forgetting_in_llm_post_training.md)
- [\[ICLR 2027\] Mass Producing Training Data with Surprising Side Effects](mass_producing_training_data_with_surprising_side_effects.md)
- [\[ICLR 2027\] Hidden in Memory: Sleeper Memory Poisoning in LLM Agents](hidden_in_memory_sleeper_memory_poisoning_in_llm_agents.md)
- [\[NeurIPS 2026\] Phantom Transfer: Data Poisoning Can Survive Data-Level Defences](../../NeurIPS2026/llm_safety/phantom_transfer_data_poisoning_can_survive_data-level_defences.md)
- [\[ICLR 2027\] Can AI Agents Covertly Sabotage the Training of Their Successors?](can_ai_agents_covertly_sabotage_the_training_of_their_successors.md)

</div>

<!-- RELATED:END -->
