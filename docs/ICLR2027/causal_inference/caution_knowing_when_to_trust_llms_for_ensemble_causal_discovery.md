---
title: >-
  [论文解读] CauTion: Knowing When to Trust LLMs for Ensemble Causal Discovery
description: >-
  [ICLR 2027][因果推理][因果发现] 本文提出无标注信任校准集成框架 CauTion，利用多算法共识与留一法分别校准大语言模型和统计因果发现算法的可靠性，并仅在算法证据不足以决断的争议边上选择性调用 LLM 仲裁，在 6 个标准基准及新建合成网络上均取得了最优或并列最优的 SHD 和 F1。
tags:
  - "ICLR 2027"
  - "因果推理"
  - "因果发现"
  - "大语言模型"
  - "信任校准"
  - "集成学习"
  - "有向无环图"
---

[![在线阅读](https://img.shields.io/badge/%E5%9C%A8%E7%BA%BF%E9%98%85%E8%AF%BB-papernotes.org-1f6feb?style=flat-square&logo=readthedocs&logoColor=white)](https://papernotes.org/ICLR2027/causal_inference/caution_knowing_when_to_trust_llms_for_ensemble_causal_discovery/)  
📖 在 [papernotes.org](https://papernotes.org/ICLR2027/causal_inference/caution_knowing_when_to_trust_llms_for_ensemble_causal_discovery/) 阅读本文：支持目录导航、公式/图表渲染与全站搜索。

# CauTion: Knowing When to Trust LLMs for Ensemble Causal Discovery

**会议**: ICLR 2027  
**arXiv**: [2606.03602](https://arxiv.org/abs/2606.03602)  
**代码**: [https://anonymous.4open.science/r/CauTion-37C6](https://anonymous.4open.science/r/CauTion-37C6)  
**领域**: 因果推理  
**关键词**: 因果发现, 大语言模型, 信任校准, 集成学习, 有向无环图  
**网页版**: [https://papernotes.org/ICLR2027/causal_inference/caution_knowing_when_to_trust_llms_for_ensemble_causal_discovery/](https://papernotes.org/ICLR2027/causal_inference/caution_knowing_when_to_trust_llms_for_ensemble_causal_discovery/)  

## 一句话总结
本文提出无标注信任校准集成框架 CauTion，利用多算法共识与留一法分别校准大语言模型和统计因果发现算法的可靠性，并仅在算法证据不足以决断的争议边上选择性调用 LLM 仲裁，在 6 个标准基准及新建合成网络上均取得了最优或并列最优的 SHD 和 F1。

## 研究背景与动机
从观测数据中恢复因果图是科学研究与鲁棒人工智能的基础，但纯数据驱动的统计因果发现方法长期受限于固有瓶颈：基于约束的方法（如 PC、FCI）对有限样本下的条件独立性检验误差敏感，且只能恢复马尔可夫等价类（MEC），留下大量无向边；基于评分的方法（如 GES、GRaSP、CAMML）和连续优化方法（如 NOTEARS-MLP、DAGMA）则容易陷入局部最优，且高度依赖特定分布假设、评分函数或超参数阈值。近年来，研究者尝试引入大语言模型（LLM）蕴含的语义先验知识来补足统计证据，现有方案主要分为两类：一类是全局 LLM 方法（如 LLM-BFS、SCP、ET-MCMC、CMA、CauScientist），需要让 LLM 评估全部 $O(n^2)$ 变量对，在图规模增大时不仅 token 开销高昂，还容易因单次推理复杂度过高或模型过度自信而将错误扩散到全图；另一类是仅处理无向边的方法（如 LLM-MEC），虽缩小了查询范围，但依赖单一上游算法（如 PC），且按序定向并即时应用 Meek 规则传播，一旦某次 LLM 判断出错就会引发级联错误，且不一定能输出完整的有向无环图（DAG）。

这一领域的核心矛盾在于：在缺乏真实因果图（ground truth）标注的实际场景下，统计因果发现算法与 LLM 都是不完美且可靠性未知的证据来源——统计方法受限于有限样本误差与算法自身归纳偏置，LLM 则可能引入幻觉或领域知识盲区。当两者的判断发生冲突时，现有方法既没有从数据本身量化各自可靠性的机制，也往往绑定单一统计底座，无法做到“该信统计时信统计、该信 LLM 时才信 LLM”。

本文的切入点是将 LLM 增强的因果发现重新表述为一个信任校准仲裁问题：多个异构统计因果发现算法达成一致的边具有极高的准确率，天然构成无需人工标注的代理监督信号。**核心 idea：通过多算法共识过滤直接决断绝大多数高置信度变量对并作为代理标签，以共识集与留一法分别无标注校准 LLM 和算法集成在“边存在性”与“边方向性”两个独立任务上的信任权重，再基于置信间隔门槛仅对算法无法独自拍板的争议边选择性调用 LLM 仲裁，最后以置信度受限的环路修复保证输出为合法 DAG。**

## 方法详解

### 整体框架
CauTion 的输入为观测数据集与变量名集合，输出为一幅严格满足无环约束的因果有向无环图（DAG）。整个流程无需任何外部标注或模型微调，按四个串行阶段运转：首先运行多个异构统计因果发现算法并通过一致共识过滤将所有变量对划分为“共识集”与“争议集”；接着利用共识集和留一法分别估计 LLM 与算法集成在边存在性和方向性上的准确率，计算出独立信任权重；随后对争议集执行两步选择性信任加权仲裁，只在算法投票间隔低于信任阈值时才触发 LLM 查询；最后检测并修复潜在有向环，确保输出合法 DAG。

```mermaid
%%{init: {'flowchart': {'rankSpacing': 24, 'nodeSpacing': 28, 'padding': 6, 'wrappingWidth': 400}}}%%
flowchart TD
    A["输入：观测数据 + 变量名"] --> B["多算法集成与共识过滤<br/>PC/GES/CAMML 投票划分共识集与争议集"]
    B -->|共识边直接入图| E["DAG 环路修复<br/>仅对不确定环边执行翻转/删边"]
    B -->|共识集作代理标签| C["无标注信任校准<br/>分层抽样校准 LLM + 留一法校准算法"]
    C -->|输出任务级信任权重| D["选择性信任加权仲裁<br/>间隔低于阈值才查询 LLM 裁决存在与方向"]
    B -->|争议边送入仲裁| D
    D --> E
    E --> F["输出：合法因果 DAG"]
```

### 关键设计

**1. 多算法集成与共识过滤：压缩争议空间并构造无标注代理标签**

单一统计算法极易因自身搜索策略或假设偏差污染全局因果图，而让 LLM 审查全部 $O(n^2)$ 变量对又会引入严重错误暴露与高昂开销。CauTion 选取搜索范式互补的三种算法（默认 PC、GES、CAMML）组成集成集合 $\mathcal{A}$，将每个算法对任意无序变量对 $e=\{i,j\}$ 的预测映射为四类投票：正向（`fwd`）、反向（`rev`）、无向（`undir`）和无边（`none`）。其中无向边投票向两个方向各均分 $0.5$ 票，累计得到 $w_{\text{fwd}}(e)$、$w_{\text{rev}}(e)$ 和 $w_{\text{none}}(e)$。只有当某一类别获得全部 $|\mathcal{A}|$ 个算法的一致支持时，该变量对才进入共识集 $\mathcal{C}$ 并直接采纳；其余存在分歧或含无向票的变量对全部归入争议集 $\mathcal{D}$。

这一设计同时达成两个目标：一方面大幅削减需要仲裁的边数（在最大基准 Win95pts 上可过滤 96.6% 的变量对），另一方面共识边在各中大型图上的准确率高达 92.7%–99.8%，得以直接充当后续 LLM 校准的无标注代理真值。

**2. 无标注信任校准：按任务解耦估计 LLM 与算法的相对可靠性**

现有方法假设 LLM 在所有领域与所有子任务上同等可信，导致 LLM 在陌生领域或方向判断薄弱时严重拖累统计底座。CauTion 将因果边决策拆分为“边存在性”和“边方向性”两个独立二分类任务，先基于争议集上的算法软投票比例估计目标分布 $(p_{\text{exist}}, p_{\text{none}})$，用于消除共识集与争议集之间的类别分布偏移。在提示词层面，系统先让 LLM 根据变量名推断领域上下文并注入全局系统提示，再为每个变量生成语义解释；校准阶段严格隐藏共识边信息以防标签泄漏，所有方向查询均采用正反双序提问（$A\to B$ 与 $B\to A$）并仅采纳两次一致的回答以消除位置偏置。

随后，CauTion 从共识集中按 $(p_{\text{exist}}, p_{\text{none}})$ 分层抽样 $n_{\text{calib}}=30$ 条边测试 LLM，按目标分布重加权计算 LLM 存在性准确率 $acc_{\text{LLM,exist}} = p_{\text{exist}} \cdot acc_{\text{cond,exist}} + p_{\text{none}} \cdot acc_{\text{cond,none}}$，并基于一致回答比例计算方向准确率 $acc_{\text{LLM,dir}}$。对于统计侧，采用留一法（LOO）在全部变量对上将每个算法与其余算法的多数票对比（排除平票），得到单个算法的 $acc_{\text{exist}}^A$ 和 $acc_{\text{dir}}^A$，再取中位数及以上算法的均值作为集成准确率 $acc_{\text{algo,exist}}$ 与 $acc_{\text{algo,dir}}$（避免弱算法拉低集成估计）。最终通过以随机基线 $0.5$ 为基准的幂比公式计算两个独立信任权重（默认锐化指数 $\beta=3$，若双方均不高于 $0.5$ 则回退至 $0.5$）：

$$\alpha_{\text{task}} = \frac{\max(0,\, acc_{\text{LLM,task}} - 0.5)^{\beta}}{\max(0,\, acc_{\text{LLM,task}} - 0.5)^{\beta} + \max(0,\, acc_{\text{algo,task}} - 0.5)^{\beta}}, \quad \text{task} \in \{\text{exist}, \text{dir}\}$$

**3. 选择性信任加权仲裁：以算法置信间隔门控 LLM 调用**

即便完成了可靠性校准，对所有争议边一律查询 LLM 既浪费 token，也可能干扰统计证据已经足够明确的边。对争议集中的每条边 $e \in \mathcal{D}$，CauTion 先判存在性、再判方向性：首先以各算法校准后的准确率为权重聚合算法投票，得到存在性得分 $v_{\text{exist}}(e)$ 及置信间隔 $m_{\text{exist}} = |v_{\text{exist}} - v_{\text{none}}|$。若将 LLM 响应纳入加权融合：

$$q_{\text{exist}} = (1 - \alpha_{\text{exist}}) \cdot v_{\text{exist}} + \alpha_{\text{exist}} \cdot \mathbf{1}[\hat{e} = \texttt{exist}]$$

可以推导得出，只有当算法置信间隔满足 $m_{\text{exist}} \le \theta_{\text{exist}} = \alpha_{\text{exist}} / (1 - \alpha_{\text{exist}})$ 时，LLM 的回答才有可能翻转最终决策；一旦超过该阈值，算法投票已具有决定性，系统直接跳过 LLM 查询。被判定存在的边按完全对称的逻辑进入方向投票：仅由给出明确方向的算法按 $acc_{\text{dir}}^A$ 加权计算 $v_{\text{fwd}}(e)$ 与间隔 $m_{\text{dir}} = |v_{\text{fwd}} - v_{\text{rev}}|$，仅在 $m_{\text{dir}} < \theta_{\text{dir}} = \alpha_{\text{dir}} / (1 - \alpha_{\text{dir}})$ 时发起双序 LLM 查询并加权融合；若 LLM 两次方向回答自相矛盾，则直接回退至算法投票结果。

**4. DAG 环路修复：受置信阈值约束的迭代破环与确定性兜底**

逐边独立投票虽避免了 LLM-MEC 式的顺序级联误差，但拼接后的有向图可能包含环路。CauTion 检测到有向环后，并不允许 LLM 随意删改高置信度边，而是复用前一步的置信阈值筛选修复候选边：仅允许对 $m_{\text{dir}}(e) < \theta_{\text{dir}}$ 的环边执行“翻转（Flip）”，仅允许对 $m_{\text{exist}}(e) < \theta_{\text{exist}}$ 的环边执行“删除（Remove）”。系统将环路路径、变量语义解释与合法动作集提供给 LLM，每次立即执行其选择的一个动作并将其从可用动作集中移除（防止反复翻转震荡），随后重新检测环路直至无环。若所有合法 LLM 修复动作耗尽后仍存在残余环路，则按算法存在性得分 $v_{\text{exist}}$ 从低到高依次删除环边，确保最终输出严格为合法 DAG。

### 一个完整示例
以最大基准 Win95pts（$n=76$ 个变量、共 $2,850$ 个无序变量对）为例：第一阶段运行 PC、GES 和 CAMML 后，三者在 $2,754$ 个变量对（占 96.6%）上完全一致，这些共识边准确率高达 99.6%，直接进入结果图，仅剩 $96$ 个争议对进入仲裁。第二阶段系统根据争议对的软投票分布从共识集中分层抽取 $n_{\text{calib}}=30$ 对边（每批最多 10 对，温度 0.0）校准 LLM，同时在全部 $2,850$ 对上用留一法校准三个算法，按 $\beta=3$ 计算得到 $\alpha_{\text{exist}}$ 和 $\alpha_{\text{dir}}$。第三阶段仅对算法置信间隔低于对应阈值 $\theta_{\text{exist}}$ 或 $\theta_{\text{dir}}$ 的争议边发起 LLM 查询（全流程仅消耗 26,267 tokens，不到 SCP 的 1%）。最后第四阶段对局部环路中的低置信度边调用 LLM 选择翻转或删除，输出完整且无环的 76 节点因果 DAG，最终将 SHD 压低至 28.4。

## 实验关键数据

### 主实验
实验在 bnlearn 的 6 个离散贝叶斯网络基准（每数据集独立前向采样 5 组各 5,000 条样本，主 LLM 后端为 Claude-Sonnet-4.6，集成算法为 PC + GES + CAMML）以及作者新建的 15 节点合成网络 Airport 上开展。下表汇总 6 个主基准上的平均 SHD（越低越好）和 F1（%，越高越好）：

| 方法 | Cancer (n=5) SHD / F1 | Insurance (n=27) SHD / F1 | Water (n=32) SHD / F1 | Alarm (n=37) SHD / F1 | Barley (n=48) SHD / F1 | Win95pts (n=76) SHD / F1 |
|------|----------------------|---------------------------|-----------------------|-----------------------|------------------------|--------------------------|
| PC | 2 / 50.0 | 25 / 63.7 | 55 / 46.1 | 14 / 85.9 | 56 / 49.4 | 72 / 56.6 |
| GES | **0** / **100.0** | 22 / 72.9 | 47 / 50.2 | 8 / 91.2 | 54 / 64.0 | 40 / 80.8 |
| CAMML | 2 / 50.3 | 27 / 60.5 | 55 / 31.8 | 9 / 85.8 | 77 / 34.7 | 66 / 67.1 |
| NOTEARS-MLP | 3 / 26.7 | 50 / 33.8 | 63 / 9.4 | 52 / 30.6 | 84 / 19.3 | 142 / 23.3 |
| DAGMA | 4 / 0.0 | 51 / 27.0 | 58 / 20.9 | 33 / 58.0 | 82 / 5.6 | 103 / 43.9 |
| CORR-LLM | **0** / **100.0** | 23 / 74.7 | 42 / 53.5 | 16 / 80.2 | 78 / 46.1 | 78 / 58.0 |
| LLM-BFS | **0** / **100.0** | 25 / 73.3 | 54 / 51.8 | 44 / 49.4 | 121 / 28.1 | 147 / 23.2 |
| SCP | 1 / 70.0 | 20 / 72.3 | 53 / 47.3 | 10 / 87.2 | 57 / 47.0 | 69 / 58.7 |
| ET-MCMC | **0** / 91.4 | 21 / 73.7 | 52 / 44.5 | 10 / 86.5 | 90 / 29.0 | 95 / 60.7 |
| LLM-MEC | 2 / 50.0 | 24 / 64.1 | 54 / 44.7 | 13 / 84.9 | 61 / 44.3 | 72 / 56.6 |
| **CauTion (本文)** | **0** / **100.0** | **13** / **85.7** | **39** / **59.2** | **5** / **93.8** | **43** / **68.4** | **28** / **84.2** |

在介入推理指标 SID 上，CauTion 同样在 5 个基准上取得精确值最优或并列最优（Cancer 0、Insurance 199、Alarm 38、Barley 743、Win95pts 343），仅在 Water 上以 377 略高于 LLM-BFS 的 374；在非公开新建合成图 Airport（$n=15, |E|=23$）上，CauTion 以 SHD 2、F1 95.7%、SID 8 全面领先所有基线（次优 LLM 基线 CORR-LLM 为 SHD 5、F1 89.4%、SID 8）。

### 消融实验
论文在图 3 中对比了 5 种边决策变体（Consensus only、LLM Only、Majority Vote、Cons + LLM 与完整 CauTion），并在附录中定量给出了共识过滤统计与 Win95pts 上的耗时/token 成本分析：

| 数据集 | 节点数 | 总变量对 | 争议对数 | 共识过滤数 | 过滤率 | 共识准确率 |
|--------|--------|----------|----------|------------|--------|------------|
| Cancer | 5 | 10 | 7 | 3 | 30.0% | 100.0% |
| Insurance | 27 | 351 | 26 | 325 | 92.6% | 97.8% |
| Water | 32 | 496 | 31 | 465 | 93.8% | 92.7% |
| Alarm | 37 | 666 | 23 | 643 | 96.5% | 99.8% |
| Barley | 48 | 1,128 | 70 | 1,058 | 93.8% | 98.2% |
| Win95pts | 76 | 2,850 | 96 | 2,754 | 96.6% | 99.6% |

在 Win95pts（$n=76$）的效率对比中，CauTion 总耗时 4,387 秒（其中 CAMML 占 4,077 秒）、消耗 26,267 tokens；相比之下，SCP 耗时 25,116 秒且消耗 3,029,612 tokens（token 开销为本文的 115 倍），LLM-BFS 消耗 2,971,861 tokens，LLM-MEC 虽仅用 1,659 tokens 但因 MEC 风险计算耗时高达 35,857 秒（约为本文的 8 倍）。

### 关键发现
- **信任校准决定争议边成败**：消融结果表明，仅保留共识边（Consensus only）会漏掉大量真实边；Majority Vote 虽优于单个统计基线，但仍受限于纯统计可识别边界；Cons + LLM 直接把全部争议边交给 LLM，在 Alarm 和 Win95pts 上反而不如 Majority Vote，说明不加校准地盲信 LLM 会放大错误。只有引入信任加权后的完整 CauTion 同时超越了 Majority Vote 与 Cons + LLM。
- **图规模越大，优势越显著**：在 Win95pts（$n=76$）上，CauTion 的 SHD 为 28，大幅领先次优 LLM 基线 SCP（69）和最优纯统计基线 GES（40）；全局 LLM 方法（CORR-LLM、LLM-BFS、ET-MCMC）则随节点数增长出现断崖式退化。
- **跨 LLM 后端鲁棒性极强**：在 Claude-Sonnet-4.6、GPT-5.2、Llama-3.3-70B-Instruct、DeepSeek-V3.2、Qwen3-8B 和 Llama-3.1-8B-Instruct 六款能力跨度极大的模型上，CauTion 的 SHD 波动极窄且始终最低；而 CORR-LLM 在 Alarm 上的 SHD 跨度高达 13–562，LLM-BFS 在 Barley 上甚至从 100 崩溃至 459。

## 亮点与洞察
- **用多算法共识替代人工标注做在线校准**：以往把 LLM 当“不完美专家”的方法（如 LLM-MEC）只能靠人工预设错误率或不可靠的 token 概率估计风险，本文巧妙利用异构统计方法的一致共识作为高纯度代理标签，实现了全自动、无标注的领域可靠性估计。
- **将“存在性”与“方向性”解耦校准并导出精确的查询门控门槛**：LLM 往往擅长判断因果方向（如“吸烟→肺癌”），但在复杂网络中判断直接边还是间接边（存在性）容易失误；拆开估计 $\alpha_{\text{exist}}$ 与 $\alpha_{\text{dir}}$ 后，直接推导出“算法间隔超过 $\alpha/(1-\alpha)$ 就无需查询 LLM”的解析条件，既省 token 又防止 LLM 污染高置信统计边。
- **可迁移至其他“统计模型 + LLM”混合决策任务**：这种“多模型共识提取代理监督 → 留一法与代理集双侧校准 → 置信间隔门控 LLM 介入”的范式，可以直接迁移到时间序列异常检测、生物网络推断、知识图谱补全等缺乏真值标注且符号/统计先验互补的场景。

## 局限与展望
- **依赖“共识边与争议边同分布”的校准假设**：LLM 校准默认模型在共识边和争议边上的领域知识准确率一致，但在实际场景中，统计方法产生分歧的边往往对应弱因果效应、混杂或非典型语义关系，其难度可能高于共识边，导致校准准确率偏乐观。
- **集成底座的耗时与离散数据局限**：主实验仅评估了离散贝叶斯网络（5,000 样本）与 PC/GES/CAMML 组合，其中 CAMML 单一项就占用了 Win95pts 超过 90% 的运行时间（4,077/4,387 秒）；在连续非线性数据、小样本或存在潜变量混杂的现实场景中，集成成员选择与共识准确率仍有待验证。
- **未利用样本级或变量级细粒度不确定性**：当前 $\alpha_{\text{exist}}$ 和 $\alpha_{\text{dir}}$ 是整张图共享的全局标量，未来可进一步结合变量语义清晰度或局部图密度做边级/子图级自适应校准，并探索用更高效的评分算法替换 CAMML 以加速超大规模图发现。

## 相关工作与启发
- **vs SCP / ET-MCMC / LLM-BFS（全局 LLM 方法）**：全局方法让 LLM 对全部 $O(n^2)$ 变量对发表意见，缺乏数据侧可靠性校准且受限于单一统计算法或无统计约束；本文通过多算法共识过滤掉 92%–97% 的变量对，将 LLM 限制在争议边并加权裁决，在大图上精度与 token 效率双双大幅胜出。
- **vs LLM-MEC（仅无向边方法）**：LLM-MEC 仅用 LLM 定向单个上游算法（PC）产出的无向边，且按序传播 Meek 规则易造成错误级联、输出还不保证是 DAG；本文采用多算法并行投票避免单算法偏差与顺序级联，并以受限环路修复严格保证 DAG 输出，且运行速度比 LLM-MEC 快约 8 倍。
- **vs CauScientist / CMA（迭代反思方法）**：这两类方法在每轮迭代中将整张图送入 LLM 并用 BIC 或深度结构因果模型做局部验证，决策量达 $O(Tn^2)$；本文不走昂贵的全局迭代反思，而是用一次性无标注信任校准完成统计与语义的静态最优融合。

## 评分
- 新颖性: ⭐⭐⭐⭐☆ 将 LLM 增强因果发现转化为无标注信任校准与间隔门控仲裁问题，切入精准且理论直觉清晰。
- 实验充分度: ⭐⭐⭐⭐☆ 覆盖 6 个跨尺度 bnlearn 基准、新建合成图 Airport 及 6 款强弱 LLM 后端，但缺少连续非线性数据与潜变量场景测试。
- 写作质量: ⭐⭐⭐⭐⭐ 动机叙述、算法流程与消融逻辑清晰流畅，公式简洁且附录细节完整。
- 价值: ⭐⭐⭐⭐⭐ 无需微调和人工标注即可显著提升中大规模因果发现精度并大幅降低 token 成本，工程实用性很强。

<!-- RELATED:START -->

<div class="related-papers" markdown="1">

## 相关论文

- [\[ICLR 2026\] Causal Discovery in the Wild: A Voting-Theoretic Ensemble Approach](../../ICLR2026/causal_inference/causal_discovery_in_the_wild_a_voting-theoretic_ensemble_approach.md)
- [\[ICLR 2027\] Discrete Score Matching Enables Causal Discovery from Count Data](discrete_score_matching_enables_causal_discovery_from_count_data.md)
- [\[ICLR 2026\] Efficient Ensemble Conditional Independence Test Framework for Causal Discovery](../../ICLR2026/causal_inference/efficient_ensemble_conditional_independence_test_framework_for_causal_discovery.md)
- [\[ICLR 2027\] CausaLab: A Scalable Environment for Interactive Causal Discovery Toward AI Scientists](causalab_a_scalable_environment_for_interactive_causal_discovery_toward_ai_scien.md)
- [\[ACL 2025\] On the Reliability of Large Language Models for Causal Discovery](../../ACL2025/causal_inference/llm_causal_discovery_reliability.md)

</div>

<!-- RELATED:END -->
