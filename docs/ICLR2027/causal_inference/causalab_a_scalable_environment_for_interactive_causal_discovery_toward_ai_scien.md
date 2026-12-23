---
title: >-
  [论文解读] CausaLab: A Scalable Environment for Interactive Causal Discovery Toward AI Scientists
description: >-
  [ICLR 2027][因果推理][交互式因果发现] CausaLab 构建了一个基于随机采样隐藏结构因果模型（SCM）与轨迹级 DSL 解析的可扩展合成实验环境，系统性地揭示了当前 LLM Agent 在交互式因果发现中“能预测结果却未真正还原因果机制”的显著鸿沟。 因果推理对科学发现、医疗和政策决策至关重要…
tags:
  - "ICLR 2027"
  - "因果推理"
  - "交互式因果发现"
  - "结构因果模型"
  - "偏移干预"
  - "LLM Agent"
  - "机制恢复"
---

[![在线阅读](https://img.shields.io/badge/%E5%9C%A8%E7%BA%BF%E9%98%85%E8%AF%BB-papernotes.org-1f6feb?style=flat-square&logo=readthedocs&logoColor=white)](https://papernotes.org/ICLR2027/causal_inference/causalab_a_scalable_environment_for_interactive_causal_discovery_toward_ai_scien/)  
📖 在 [papernotes.org](https://papernotes.org/ICLR2027/causal_inference/causalab_a_scalable_environment_for_interactive_causal_discovery_toward_ai_scien/) 阅读本文：支持目录导航、公式/图表渲染与全站搜索。

# CausaLab: A Scalable Environment for Interactive Causal Discovery Toward AI Scientists

**会议**: ICLR 2027  
**arXiv**: [2605.26029](https://arxiv.org/abs/2605.26029)  
**OpenReview**: [https://openreview.net/forum?id=9IGzOUlbcS](https://openreview.net/forum?id=9IGzOUlbcS)  
**代码**: [https://github.com/DylanZSZ/CausaLab](https://github.com/DylanZSZ/CausaLab)  
**领域**: 因果推理  
**关键词**: 交互式因果发现, 结构因果模型, 偏移干预, LLM Agent, 机制恢复  
**网页版**: [https://papernotes.org/ICLR2027/causal_inference/causalab_a_scalable_environment_for_interactive_causal_discovery_toward_ai_scien/](https://papernotes.org/ICLR2027/causal_inference/causalab_a_scalable_environment_for_interactive_causal_discovery_toward_ai_scien/)  

## 一句话总结
CausaLab 构建了一个基于随机采样隐藏结构因果模型（SCM）与轨迹级 DSL 解析的可扩展合成实验环境，系统性地揭示了当前 LLM Agent 在交互式因果发现中“能预测结果却未真正还原因果机制”的显著鸿沟。

## 研究背景与动机
因果推理对科学发现、医疗和政策决策至关重要，因为这些场景关心的是系统在干预下的变化，而非单纯的统计相关。然而，现有的大模型因果评测（如 CLADDER、CLEAR、CausalBench 等）大多是静态的文本问答、因果方向分类或给定因果图下的形式化推理。这类评测难以排除“因果鹦鹉（causal parrot）”效应——模型可能仅凭预训练记忆中的常识或语言线索答对题目，而非真正从观测与实验证据中发现未知的因果机制。当研究对象超出人类已有知识前沿时，依赖记忆检索并无帮助，模型必须像人类科学家一样提出假设、设计干预实验并根据结果修正理论。

近期出现了一些交互式科学发现与图发现环境（如 DiscoveryWorld、Auto-Bench、IGDA），但它们往往只关注单一维度：要么只看最终任务是否成功，要么只评估是否恢复了定性的有向无环图（DAG）。这种单一评估留下了关键盲区——智能体完全可能通过拟合局部相关或捷径来猜对答案，而根本没有学到可迁移的定量因果机制；反之，也可能找对了部分因果边却算错结构方程系数，导致跨实例迁移失败。此外，现有评测通常缺乏对智能体每一步假设演化过程的结构化审计手段，难以定位失败究竟源于信息不足还是过早定论。

为了同时检验“能不能用因果证据解出新问题”以及“答案是否扎根于忠实还原的因果机制”，作者设计了 CausaLab。**核心 idea：每回合从零随机采样一个隐藏 SCM 并通过“操纵晶体—反应晶体”双实例迁移任务阻断先验记忆，同时要求智能体在带预算的偏移干预闭环中每步输出可解析的 DSL 因果假设，从而将最终预测效用与轨迹级机制恢复忠实度彻底解耦。**

## 方法详解

### 整体框架
CausaLab 将每个评测回合构造为隐藏 SCM 下的跨实例机制迁移问题。环境首先随机生成一个包含因果 DAG 与结构方程的隐藏 SCM，并用它产生三组共享同一机制但基础属性值不同的数据：初始历史观测记录、可供智能体施加预算内干预的操纵晶体（manipulator crystal），以及隐藏目标频率、仅供观测非频率属性的反应晶体（reactor crystal）。智能体在“观测—偏移干预—更新假设”的闭环中逐步收集证据，每一步输出符合固定模式（schema）的 DSL 记录以显式声明当前因果图与频率方程，最终提交反应晶体的频率预测，评测端则分别计算任务预测准确率与多维度机制恢复指标。

```mermaid
%%{init: {'flowchart': {'rankSpacing': 24, 'nodeSpacing': 28, 'padding': 6, 'wrappingWidth': 400}}}%%
flowchart TD
    A["每回合随机采样的隐藏 SCM 与双晶体迁移<br/>生成历史记录、操纵晶体与待测反应晶体"] --> B["基于偏移干预的在线实验闭环<br/>修改可控属性基线并保留上游父节点影响"]
    B --> C["结构化因果轨迹 DSL 与确定性解析<br/>每步输出假设图、频率结构方程与系数"]
    C -->|预算未尽且继续实验| B
    C -->|提交反应晶体频率预测| D["解耦的任务效用与机制忠实度评测<br/>分别计算预测准确率与全图/权重/根节点指标"]
```

### 关键设计

**1. 每回合随机采样的隐藏 SCM 与双晶体迁移：阻断记忆捷径并强制机制可迁移**

为了消除“因果鹦鹉”干扰，CausaLab 不从公开语料抽取固定因果图，而是每回合独立实例化一个隐藏 SCM $\mathcal{M}=(\mathbf{U},\mathbf{V},F,P(\mathbf{U}))$，其中内生变量 $\mathbf{V}=O\cup\{Y\}$ 由可观测晶体属性 $O$ 和目标变量 $Y=\texttt{frequency}$ 组成，节点数可在 3 到 7 之间扩展。系统按拓扑序采样 DAG 与结构方程，覆盖线性与二次两类函数族：

$$X = b + \sum_{p \in \mathrm{pa}(X)} w_p p \quad \text{（线性族）}, \qquad X = b + \sum_{p \in \mathrm{pa}(X)} (u_p p^2 + w_p p) \quad \text{（二次族）}$$

历史记录、操纵晶体和反应晶体共享同一套图结构、方程及系数（包括频率的基础项），但各可控属性的基础值互不相同，因此智能体无法靠背诵或抄录历史频率过关，必须还原出能迁移到反应晶体的真实机制。此外，部分评测套件还会引入不可观测、不可控的外生隐藏扰动 $H$：每次干预后 $H$ 会重新采样并以固定权重叠加到指定的内生变量上再沿下游传播，用以检验智能体能否在噪声下区分稳定因果关系与后干预扰动。

**2. 基于偏移干预的在线实验闭环：贴近真实实验控制并分离观测与干预作用**

在每回合中，环境告知智能体属性名与函数族，但仅开放可控子集 $C \subseteq O$ 供干预（非可控属性与目标频率 $Y$ 均不可干预）。智能体先获得固定数量的历史观测（默认主实验为 2 条），随后在最多 $4(k-1)$ 次预算内对操纵晶体的单个可控属性执行干预并即时获取重算后的测量值。与直接切断所有上游入边的经典硬干预 $\mathrm{do}(X=v)$ 不同，CausaLab 采用偏移式（shift-style）干预语义，仅替换被干预变量 $X \in C$ 的截距/基础项 $b$ 为 $v$，同时保留所有父节点的传入贡献：

$$X \leftarrow v + \sum_{p \in \mathrm{pa}(X)} w_p p \quad \text{（线性）}, \qquad X \leftarrow v + \sum_{p \in \mathrm{pa}(X)} (u_p p^2 + w_p p) \quad \text{（二次）}$$

这一设计对应真实实验室中调节控制旋钮基线但物理上游依赖仍在作用的场景，使智能体在连续干预中必须追踪信号沿下游的传播与耦合，而非仅靠单点置零轻松隔离变量。

**3. 结构化因果轨迹 DSL 与确定性解析：让每一步假设演化可审计**

仅看回合结束时的一个数值预测，无法分辨智能体是真正推理出了机制还是碰巧拟合对结果。为此，CausaLab 引入了轻量级领域特定语言（DSL），要求智能体在每个交互步 $t$ 输出五个字段：持久记忆（Memory $M_t$）、当前证据解读（Thought $T_t$）、累计观测与干预记录（Past data $\mathcal{D}_{\leq t}$）、当前因果假设（Hypothesis $H_t$）以及下一步实验计划（Experiment $E_t$）。

其中只有 $H_t$ 进入正式评分，它必须遵循严格的类型化模式，包含三部分：由变量对 `(parent, child)` 构成的有向边列表、声明函数族下的 `frequency` 结构方程以及对应的数值系数。确定性解析器将每步合法的 $H_t$ 转化为候选图 $G_t$ 与目标机制 $\hat{f}_t$，形成完整假设轨迹 $\{(G_t, \hat{f}_t)\}_{t=1}^T$；若出现未声明变量、非数值系数或父节点与方程项不一致等格式错误，系统会附带解析报错最多重试提示两次。这种结构化记录使后续可以精确比对智能体最终提交的假设是否连自己收集的数据 $\mathcal{D}_{\leq T}$ 都解释不了。

**4. 解耦的任务效用与机制忠实度评测：多维度量化“猜对”与“懂了”的差距**

评测端将最终反应晶体频率的精确预测率（任务准确率）与基于解析后 $H_t$ 的机制恢复指标完全分开计算。结构恢复维度涵盖全图有向边的精确率/召回率/$F_1$、有向结构汉明距离（SHD，缺失边、多余边及反向边均计为 1 次错误，越低越好）、频率入边 $F_1$ 以及根节点识别 $F_1$（检验能否区分外生根节点与中介节点）；定量机制维度则通过频率权重系数 $F_1$ 衡量结构方程参数是否准确。在简单图分析中，论文还进一步统计了最终干预马尔可夫等价类大小（IMEC），检验智能体的实验设计是否真正将候选 SCM 收缩到唯一解。

### 一个完整示例
假设当前回合处于 4 节点线性 SCM 环境下，环境先给出 2 条历史晶体测量记录，包含辐射强度、温度、电导率与谐振频率。智能体在首步 DSL 中记录这些观测并提出初步假设（例如怀疑辐射同时直接影响温度和频率），随后在操纵晶体上对可控属性“辐射强度”施加偏移干预，将其基础项设为指定值 $v$。环境保留辐射可能存在的上游父节点影响并沿隐藏 DAG 重新计算温度、电导率与谐振频率后返回结果。智能体对比干预前后的变化量，更新 DSL 中的有向边集合与频率线性方程系数；当其认为机制已确定时停止干预，将学到的频率方程直接代入反应晶体已知的非频率属性值，输出最终频率预测，评测系统则同时对照真实 SCM 评分其预测准确率与最终 DSL 里的全图边、根节点及系数。

## 实验关键数据

### 主实验
主实验在 3–7 节点主套件（每节点规模 50 个拓扑，温度 0.1，混合模式：2 条初始观测 + $4(k-1)$ 次干预预算）上对比了闭源与开源及思考/非思考四类模型（数据源自附录 Table 7）：

| 模型 | 3 节点 Acc / All-edge $F_1$ / SHD↓ | 4 节点 Acc / All-edge $F_1$ / SHD↓ | 5 节点 Acc / All-edge $F_1$ / SHD↓ | 6 节点 Acc / All-edge $F_1$ / SHD↓ | 7 节点 Acc / All-edge $F_1$ / SHD↓ |
|------|-----------------------------------|-----------------------------------|-----------------------------------|-----------------------------------|-----------------------------------|
| GPT-5.2-high | 100.0% / 1.000 / 0.000 | 94.0% / 0.963 / 0.391 | 92.0% / 0.913 / 1.319 | 80.0% / 0.838 / 2.660 | 64.0% / 0.745 / 4.761 |
| GPT-5-mini | 90.0% / 0.889 / 0.458 | 48.0% / 0.793 / 1.766 | 18.0% / 0.697 / 3.543 | 24.0% / 0.628 / 5.490 | 16.0% / 0.519 / 7.511 |
| Qwen3.5-Thinking | 95.9% / 0.796 / 0.898 | 52.0% / 0.599 / 3.180 | 36.0% / 0.578 / 5.040 | 34.0% / 0.475 / 6.620 | 36.0% / 0.388 / 9.080 |
| Qwen3.5-Non-thinking | 72.0% / 0.761 / 1.060 | 52.0% / 0.539 / 3.520 | 22.0% / 0.570 / 4.840 | 20.0% / 0.430 / 7.620 | 22.0% / 0.331 / 10.800 |

### 消融实验
下表汇总了交互模式缩放（GPT-5.2-high 6 节点，Table 12）以及机制复杂度、离线黄金干预链、目标出边和一致性验证等关键对照实验（GPT-5-mini 4 节点为主，Tables 3/5/6 与 §5.5）：

| 实验与配置 | 任务准确率 (Acc.) | 全图边 $F_1$ | 频率权重 $F_1$ | 关键说明 |
|------------|-------------------|-------------|---------------|----------|
| GPT-5.2-high 6 节点：纯观测 (`20o0i`) | 92.0% | 0.471 | 1.000 | 预测极高，但全图召回率仅 0.316，结构严重缺失 |
| GPT-5.2-high 6 节点：纯干预 (`0o20i`) | 82.0% | 0.311 | 0.385 | 无初始观测收窄假设空间时，双轴表现均大幅落后 |
| GPT-5.2-high 6 节点：混合 (`5o20i`) | 80.0% | 0.799 | 0.959 | 在预测与结构恢复之间取得最佳平衡（Root $F_1$ 达 0.767） |
| GPT-5-mini 4 节点：线性基线 | 48.0% | 0.793 | 0.589 | 4 节点混合模式基准（Root $F_1$ 为 0.559） |
| GPT-5-mini 4 节点：硬二次方程 (`quad-hard`) | 24.0% | 0.736 | 0.251 | Root $F_1$ 反升至 0.829，但频率权重崩溃导致预测腰斩 |
| GPT-5-mini 4 节点：允许目标出边 (`FreqParent`) | 56.0% | 0.606 | 0.451 | 目标入边变少使预测上升，但全局方向恢复明显变差 |
| GPT-5-mini 4 节点：注入离线黄金链 (`Golden`) | 90.0% | 0.728 | 0.644 | 离线低 IMEC 轨迹大幅推高预测，却拉低全图边 $F_1$ |
| GPT-5-mini 4 节点：加单步一致性验证 | 60.0% | — | — | 提交前核对 $H_T$ 与 $\mathcal{D}_{\leq T}$ 直接提点 +12% |

### 关键发现
- **预测成功与机制忠实度系统性脱钩**：在纯观测 6 节点设定下，GPT-5.2-high 预测准确率高达 92%，但全图边 $F_1$ 只有 0.471；在隐藏噪声对照（Table 4）中，仅扰动非目标节点时 GPT-5-mini 准确率仍维持在 40%–54%，但全图边 $F_1$ 从 0.793 跌至 0.614–0.698，而一旦扰动作用于 `frequency` 本身，准确率骤降至 26%–40%，证明许多成功预测只是局部目标方程拟合而非真正稳健的机制还原。
- **基于观测的在线混合干预不可被离线数据替代**：纯干预在缺乏先验观测约束时表现很弱，混合模式能把 GPT-5.2-high 的 6 节点全图边 $F_1$ 从 0.471 抬升到 0.799。更重要的是，向 GPT-5-mini 离线注入高质量低 MEC 黄金干预链虽能将 4 节点/6 节点准确率从 48%/24% 暴涨至 90%/44%，但全图边 $F_1$ 反而从 0.793/0.628 降为 0.728/0.574——离线数据更像强观测，无法替代智能体自己主动选实验所提供的结构辨识信号。
- **模型规模与思考模式在不同指标上收益不均**：GPT-5.2-high 在所有图规模上保持最高准确率和最低 SHD，但即使它到了 7 节点也会跌至 64% 准确率和 4.761 SHD，且其相比 GPT-5-mini 的优势集中在准确率与频率权重 $F_1$，在 6–7 节点的根节点识别上几乎无优势甚至反被追平。Qwen3.5 开启 thinking 在所有规模上提升了全图边 $F_1$ 并在 4 个规模上降低了 SHD，但随节点增长 SHD 恶化速度仍快于 GPT 系列。
- **过早停手（过度自信）是核心失败模式**：在 4–5 节点主实验中，无论成败，智能体都浪费了约一半的干预预算；即便在 3–4 节点简单图上，GPT-5.2-high 的最终 IMEC 仍为 1.480 和 3.620（远大于唯一解 1）。DSL 审计显示失败回合提交的 $H_T$ 连自己已收集的 $\mathcal{D}_{\leq T}$ 都拟合不上，仅增加一步显式一致性校验即可将 GPT-5-mini 的 4 节点准确率从 48% 提至 60%。

## 亮点与洞察
- **“双晶体共享 SCM 迁移 + 轨迹 DSL”的双重防作弊设计**：同一 SCM 驱动不同基础属性值的操纵晶体与反应晶体，天然杜绝靠死记硬背或单点插值蒙混过关；配合每步可确定性解析的 DSL，把黑盒推理过程转化为可逐轮追踪的因果图与方程序列。
- **离线“黄金干预链”反降全图 $F_1$ 的反直觉发现**：实验证明“给模型看最优实验结果”和“让模型自己设计并执行实验”在因果结构发现上并不等价，主动交互决策本身在模型内部推理中提供了额外的结构约束信号。
- **低成本的测试时自检思路可直接迁移**：通过强制智能体在提交前用已记录的显式假设去反推并核对历史交互数据 $\mathcal{D}_{\leq T}$，无需重训即可显著缓解科学发现 Agent 的过早收敛与过度自信问题，这一模式可推广至代码调试、符号回归等需要假设验证的 Agent 任务。

## 局限与展望
- **合成环境覆盖范围有限**：作者明确指出当前套件仅覆盖 3–7 节点合成 SCM、以线性机制为主且仅含一类二次方程扩展，尚不能涵盖真实科学领域中更复杂的非线性动力学、大规模变量、连续时序或高维测量噪声。
- **干预语义与评测覆盖面的边界**：环境采用的是保留父节点贡献的偏移干预而非完整混合的硬干预/软干预组合，且主实验仅覆盖 4 个模型配置及固定温度（0.1），未系统评测结合外部符号回归/因果发现工具（如 Python 求解器）的混合工具调用 Agent。
- **可改进方向**：未来可将 CausaLab 扩展至更大规模图与更丰富函数族（如分段、交互项、环状/时序因果），并把 DSL 一致性校验升级为闭环的“反事实/最小分歧实验生成器”，在发现 $H_t$ 与 $\mathcal{D}_{\leq t}$ 冲突或 IMEC $>1$ 时自动触发下一步最优消歧干预。

## 相关工作与启发
- **vs Auto-Bench (Chen et al., 2025)**：Auto-Bench 同样让 LLM Agent 交互式探索科学或社交环境以恢复隐藏 DAG，但主要聚焦于定性图发现本身；CausaLab 进一步引入跨实例（操纵晶体→反应晶体）定量机制迁移与每步 DSL 方程解析，能够直接暴露“图对但方程错”或“预测对但图错”的解耦现象。
- **vs CLADDER / CLEAR / CausalBench 等静态因果基准**：静态基准通常预先给定变量、图结构或文本叙述，容易受到预训练知识记忆的污染；CausaLab 通过每回合随机采样隐藏 SCM 与在线预算干预，把评测重心从“回忆因果知识”转向“从证据中主动发现新机制”。
- **vs DiscoveryWorld (Jansen et al., 2024)**：CausaLab 的具身实验室接口正是基于 DiscoveryWorld 构建，但将其抽象为受控的 SCM 生成器、偏移干预机制与可量化解析的假设轨迹评测，提供了比开放式虚拟科学任务更精细的因果归因诊断能力。

## 评分
- 新颖性: ⭐⭐⭐⭐☆ 巧妙融合了每回合随机 SCM 双晶体迁移、偏移干预与轨迹级 DSL 审计，清晰切中静态因果评测的盲区。
- 实验充分度: ⭐⭐⭐⭐⭐ 四大研究问题层层递进，覆盖 3–7 节点缩放、闭源/开源及思考模型、噪声/非线性/目标出边/离线黄金链对照与过早停手诊断。
- 写作质量: ⭐⭐⭐⭐⭐ 问题定义严谨、结构紧凑、图表与附录表格互相印证，结论克制且有据可依。
- 价值: ⭐⭐⭐⭐⭐ 为 AI Scientist 方向的交互式因果发现 Agent 提供了扎实的可扩展测试床，揭示了预测与理解脱钩及过早承诺两大核心瓶颈。

<!-- RELATED:START -->

<div class="related-papers" markdown="1">

## 相关论文

- [\[ICLR 2027\] CauTion: Knowing When to Trust LLMs for Ensemble Causal Discovery](caution_knowing_when_to_trust_llms_for_ensemble_causal_discovery.md)
- [\[ICLR 2027\] Discrete Score Matching Enables Causal Discovery from Count Data](discrete_score_matching_enables_causal_discovery_from_count_data.md)
- [\[ICML 2026\] Toward Scalable and Valid Conditional Independence Testing with Spectral Representations](../../ICML2026/causal_inference/toward_scalable_and_valid_conditional_independence_testing_with_spectral_represe.md)
- [\[NeurIPS 2026\] Offloading Score: Measuring AI Reliance through Counterfactual Workflows](../../NeurIPS2026/causal_inference/offloading_score_measuring_ai_reliance_through_counterfactual_workflows.md)
- [\[ICLR 2026\] Modeling Interference for Treatment Effect Estimation in Network Dynamic Environment](../../ICLR2026/causal_inference/modeling_interference_for_treatment_effect_estimation_in_network_dynamic_environ.md)

</div>

<!-- RELATED:END -->
