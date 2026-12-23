---
title: >-
  [论文解读] Test-Time Adaptation of Reasoning Strategies with Bayesian Nonparametric Memory
description: >-
  [ICLR 2027][Reasoning][测试时适应] 本文提出 Bayesian Cheatsheet，利用分层狄利克雷过程高斯混合模型（HDP-GMM）在嵌入空间组织和检索跨领域推理策略，并通过加性充分统计量与周期性折叠吉布斯重拟合实现轻量级无训练测试时适应，在 AIME'25、Omni-MATH 和 PhysReason 上稳定超越现有记忆与动态速查表方法。
tags:
  - "ICLR 2027"
  - "Reasoning"
  - "测试时适应"
  - "贝叶斯非参数记忆"
  - "元认知推理"
  - "分层狄利克雷过程"
  - "在线策略检索"
---

[![在线阅读](https://img.shields.io/badge/%E5%9C%A8%E7%BA%BF%E9%98%85%E8%AF%BB-papernotes.org-1f6feb?style=flat-square&logo=readthedocs&logoColor=white)](https://papernotes.org/ICLR2027/llm_reasoning/test-time_adaptation_of_reasoning_strategies_with_bayesian_nonparametric_memory/)  
📖 在 [papernotes.org](https://papernotes.org/ICLR2027/llm_reasoning/test-time_adaptation_of_reasoning_strategies_with_bayesian_nonparametric_memory/) 阅读本文：支持目录导航、公式/图表渲染与全站搜索。

# Test-Time Adaptation of Reasoning Strategies with Bayesian Nonparametric Memory

**会议**: ICLR 2027  
**arXiv**: [2610.06516](https://arxiv.org/abs/2610.06516)  
**OpenReview**: [https://openreview.net/forum?id=1yBVddIkKK](https://openreview.net/forum?id=1yBVddIkKK)  
**领域**: Reasoning  
**关键词**: 测试时适应, 贝叶斯非参数记忆, 元认知推理, 分层狄利克雷过程, 在线策略检索  
**网页版**: [https://papernotes.org/ICLR2027/llm_reasoning/test-time_adaptation_of_reasoning_strategies_with_bayesian_nonparametric_memory/](https://papernotes.org/ICLR2027/llm_reasoning/test-time_adaptation_of_reasoning_strategies_with_bayesian_nonparametric_memory/)  

## 一句话总结
本文提出 Bayesian Cheatsheet，利用分层狄利克雷过程高斯混合模型（HDP-GMM）在嵌入空间组织和检索跨领域推理策略，并通过加性充分统计量与周期性折叠吉布斯重拟合实现轻量级无训练测试时适应，在 AIME'25、Omni-MATH 和 PhysReason 上稳定超越现有记忆与动态速查表方法。

## 研究背景与动机
大语言模型借助思维链（CoT）求解复杂数学和物理问题时，往往会在无效路径上消耗大量生成预算。元认知推理（如 Reflexion、Metacognitive Reuse）指出，模型可以通过自我反思把解题过程中有效的通用思路提炼成简洁的自然语言策略（文中称为 behavior / 行为）并存入外部“速查表”（cheatsheet），从而在后续相似问题上直接复用、避免反复试错。随着经验不断累积，如何组织并动态维护这份不断增长的策略记忆，成为决定复用效率和扩展性的关键。

现有策略记忆方法在组织结构上面临明显瓶颈。一类方法（如 Metacognitive Reuse、Dynamic Cheatsheet、ACE）采用扁平存储，依赖简单的余弦相似度检索或由 LLM 用自然语言反复重写整张速查表，既难以形成稳定的策略抽象，也容易在记忆膨胀时引入噪声与上下文成本。另一类基于普通聚类（如 $k$-means）的方案需要预先指定簇数、依赖硬分配，且新增簇的启发式阈值与概率检索脱节，更无法同时表达“跨领域共享通用策略（例如对称性化简、量纲检查）”与“各领域策略出现频率不同”这两层结构。

为了在不更新模型参数的前提下让外部推理记忆既结构清晰又能在测试时持续生长，作者从贝叶斯非参数聚类切入，把策略记忆建模为一个由数据驱动、可无限扩展的层次概率混合模型。**核心 idea：用 HDP-GMM 在行为嵌入空间学习跨领域共享组件与领域专属混合权重，在推理时以领域条件的后验预测分布检索代表策略，在测试时流式数据上通过新颖度阈值触发建簇、以加性充分统计量软更新已有组件，并周期性执行单步折叠吉布斯采样与 KL 合并以校正漂移。**

## 方法详解

### 整体框架
Bayesian Cheatsheet 将在线测试时推理记忆抽象为状态 $\Omega$ 上的三个核心操作：`retrieve`（检索）、`update`（更新）和 `refit`（重拟合）。离线阶段，模型在数学和物理题库上自主解题并反思，挖掘出通用推理行为并嵌入到低维 PCA 空间，由 HDP-GMM 拟合出全局共享的高斯组件与各领域的混合权重，同时训练一个轻量查询投影器 $f_\theta$ 将问题嵌入映射到同一空间。测试时，系统对每个流式问题先按领域条件后验预测检索 top-$k'$ 个组件的中心点策略注入提示词，解题后再从反思中挖掘新行为，依据新颖度决定新建组件还是软更新充分统计量，并每隔 $g$ 条样本做一次全局重拟合与冗余合并。

```mermaid
%%{init: {'flowchart': {'rankSpacing': 24, 'nodeSpacing': 28, 'padding': 6, 'wrappingWidth': 400}}}%%
flowchart TD
    A["离线策略挖掘<br/>多领域解题与自我反思"] --> B["HDP-GMM 跨领域行为记忆建模<br/>共享高斯组件 + 领域专属混合权重"]
    B --> C["输入测试问题 x_t"]
    C --> D["领域条件后验预测检索<br/>投影查询 → 判别领域 → 取 top-k' 中心点策略"]
    D --> E["LLM 推理作答并反思挖掘新行为 e_t"]
    E --> F["新颖度门控的在线软更新<br/>超阈值新建组件 / 否则按后验权重更新充分统计量"]
    F -->|每 g 条样本触发| G["周期性折叠吉布斯重拟合与合并<br/>重建统计量 → 单步 Gibbs 重分配 → KL 合并"]
    F -->|常规步| C
    G --> C
```

### 关键设计

**1. HDP-GMM 跨领域行为记忆建模：用非参数层次结构同时支持簇数自适应与跨领域共享**

如果对多领域数据直接拟合单一平面 DP-GMM，模型无法刻画同一推理策略在数学和物理中不同的先验频次；若分领域各自建库，又会割裂跨领域通用策略（如模运算、对称性分析、量纲核查）。为此，论文采用分层狄利克雷过程高斯混合模型（HDP-GMM），以共轭正态逆威沙特分布（NIW）作为基分布 $H$，在全局层生成共享的高斯组件参数 $(\mu_k, \Sigma_k)$，在各领域层独立采样基于全局原子的混合权重 $\pi_d$。在中餐馆特许经营（CRF）表示下，系统在每个领域内维护局部组并映射到全局组件，从而把“领域内高频复用（富者愈富）”和“跨领域共享组件”解耦。

利用 NIW-高斯共轭性，每个组件的后验参数完全由全局汇总的三个加性充分统计量决定：有效计数 $N_k$、一阶矩和 $S_k^{(1)} = \sum e_i$、二阶矩和 $S_k^{(2)} = \sum e_i e_i^\top$。边缘化高斯参数后，每个组件的预测密度解析为多元 Student-$t$ 分布，无需预先设定簇数 $K$（实验在 Qwen3-32B 上自动涌现 64 个组件，在 Granite-4.2-30B 上涌现 62 个组件），也为后续低成本在线更新奠定了数学基础。

**2. 领域条件后验预测检索：让查询以概率方式匹配最相关的策略组件**

传统平面检索只按嵌入余弦相似度找近邻，容易返回高度重复的策略，也无法利用组件级先验与领域信息。推理时，系统先用轻量 MLP 投影器 $f_\theta$ 将原始问题嵌入映射到离线行为的 PCA 空间，并通过最近领域质心分类器推断当前查询的领域 $d_x$。随后结合该领域的 CRF 混合权重 $\widehat{\pi}_{d_x, k}$ 与全局共享组件的 Student-$t$ 后验预测密度 $p_k(e(x))$ 计算归一化组件权重：

$$
w_{d_x, k}(e(x)) = \frac{\widehat{\pi}_{d_x, k}\, p_k(e(x))}{\sum_{j=1}^{K} \widehat{\pi}_{d_x, j}\, p_j(e(x))}
$$

系统按该权重选出 top-$k'$（默认 $k'=5$）个组件，并从每个选中组件中取出最具代表性的中心点（medoid）行为拼接到提示词中。由于每个组件只贡献一条中心点策略，检索结果天然兼顾了相关性、领域先验与策略多样性。

**3. 新颖度门控的在线软更新：无须重训即可增量吸收测试时经验**

面对测试时流式到达的新问题，模型作答后会自我反思提取一条新行为及其嵌入 $e_t$。为了用同一套概率框架统一决定“归入旧簇”还是“开辟新簇”，论文基于 NIW 先验预测密度 $p_0(e_t)$ 与新组件先验权重 $\widehat{\pi}_{d_t, \mathrm{new}}$ 定义新颖度得分：

$$
\rho_{\mathrm{new}}(e_t) = \frac{\widehat{\pi}_{d_t, \mathrm{new}}\, p_0(e_t)}{\widehat{\pi}_{d_t, \mathrm{new}}\, p_0(e_t) + \sum_{k=1}^{K} \widehat{\pi}_{d_t, k}\, p_k(e_t)}
$$

当 $\rho_{\mathrm{new}}(e_t) > \tau_{\mathrm{new}}$（默认 $\tau_{\mathrm{new}} = 0.5$）时，系统直接创建一个新的全局共享组件并用 $(1, e_t, e_t e_t^\top)$ 初始化其充分统计量，同时新建对应局部组。否则，系统将新行为按后验权重 $w_{d_t, k}(e_t)$ 软加权累加到所有权重超过 $10^{-6}$ 的现有组件充分统计量中，并单独记录最大权重对应的硬分配 $z_t$ 与采样得到的局部组，以同步维护离散 CRF 计数。这种设计避免每条样本都全量重拟合，实现了极低开销的在线适应。

**4. 周期性折叠吉布斯重拟合与合并：消除长期软更新漂移并保持结构稳定**

连续多步的在线软更新会逐渐积累近似误差，也可能导致语义相近的组件重复分裂。为此，每隔 $g$ 条测试样本（大数据集 $g=50$，小数据集 $g=10$），系统根据已记录的硬分配重新构建精确的高斯充分统计量，在固定领域标签的前提下对所有已累积行为执行一轮随机顺序的折叠吉布斯采样（Collapsed Gibbs Sampling），使行为有机会跨组件重新归位或从已有组件中自然分裂出新簇。

重采样结束后，系统贪心地合并对称高斯 KL 散度小于阈值 $\epsilon$（默认 $0.1$）的组件对，并同步刷新局部组映射、CRF 权重与组件中心点。为量化重拟合对记忆结构的扰动，论文通过匈牙利算法求重拟合前后簇标签的最大重叠二分匹配，定义分配变动率（churn）为改变归属簇的样本比例，验证该机制既能纠偏又不会剧烈破坏既有组织。

### 损失函数 / 训练策略
本方法不微调 LLM 主干参数，仅包含离线记忆拟合与轻量投影器训练两步。离线行为库由待测模型自身在 NuminaMath-CoT（20,000 题）和 Camel Physics（20,000 题）上以同策略（on-policy）方式解题、反思并抽取出带符号占位符的 `{name: description}` 策略（不论答案对错均提取），按名称精确去重后 Qwen3-32B 得 57,955 条数学 + 75,324 条物理行为，Granite-4.2-30B 得 26,305 条数学 + 15,839 条物理行为。

行为描述用 `granite-embedding-english-r2` 编码并经每模型独立 PCA 降至 $D=128$ 维；HDP-GMM 超参设为 $\gamma=5.0$、$\alpha_d=1.0$、$\kappa_0=0.01$、$\nu_0=130$、$\Psi_0$ 为 PCA 空间经验协方差的 $1.2$ 倍，离线运行 100 步折叠吉布斯采样（前 50 步 burn-in）。查询投影器 $f_\theta$ 为 2 层隐藏 MLP（宽度 `[512, 256]`，输出 128 维，仅 0.56M 参数），因为下游 Student-$t$ 密度依赖坐标尺度，故用均方误差损失对齐原始查询嵌入与对应行为的 PCA 嵌入：

$$
\mathcal{L}(\theta) = \frac{1}{|\mathcal{T}|} \sum_{(x, b) \in \mathcal{T}} \left\| f_\theta(\mathcal{E}(x)) - \mathrm{PCA}(\mathcal{E}(b)) \right\|_2^2
$$

采用 AdamW 优化 10 个 epoch（batch size 256，学习率 $10^{-4}$，权重衰减 $10^{-4}$）。在冷启动（cold-start）场景下，不使用离线语料、PCA 和 $f_\theta$，直接在 768 维原始嵌入空间以 $\Psi_0 = I_{768}$、$\nu_0 = 770$ 的单领域 NIW 先验从空记忆开始在线累积。

## 实验关键数据

### 主实验
实验在 Qwen3-32B 和 Granite-4.2-30B（均开启 thinking/reasoning 模式，64k token 预算，温度 0.7，3 个随机种子均值）上进行，涵盖 AIME'25（30 题）、Omni-MATH 高难子集（difficulty $\ge 7.0$，916 题）和 PhysReason 纯文本子集（226 题）。

表 1 汇总了静态检索与在线测试时适应（TTT）的主结果对比（OM 为 Omni-MATH，PR 为 PhysReason）：

| 方法 | 模式 | Qwen AIME'25 | Qwen OM | Qwen PR | Granite AIME'25 | Granite OM | Granite PR |
|------|------|--------------|---------|---------|-----------------|------------|------------|
| Base model | 无记忆 | 71.1 | 18.1 | 16.4 | 73.3 | 24.8 | 16.4 |
| Metacognitive Reuse ($k'=5$) | 静态检索 | 75.6 | 17.8 | 21.7 | 77.8 | 28.4 | 22.6 |
| BC-centroids (本文) | 静态检索 | 74.4 | 20.5 | 24.8 | 81.1 | 29.1 | 23.9 |
| BC-PP (本文) | 静态检索 | 77.8 | 22.3 | 27.0 | 80.0 | 31.6 | 23.9 |
| Hard $k$-means | 在线 + 重拟合 | 74.4 | 24.8 | 24.8 | 76.7 | 31.6 | 24.6 |
| Soft $k$-means | 在线 + 重拟合 | 76.7 | 23.1 | 29.1 | 77.8 | 29.8 | 27.4 |
| DC-Cu | 在线策展 | 75.6 | 21.8 | 24.6 | 77.8 | 28.3 | 22.4 |
| DC-RS | 在线策展 | 78.9 | 21.0 | 25.7 | 81.1 | 30.2 | 23.0 |
| ACE | 在线策展 | 78.9 | 23.2 | 26.0 | 81.1 | 29.3 | 25.1 |
| BC-TTT (本文) | 在线无重拟合 | 81.1 | 26.4 | 30.1 | **85.6** | **34.6** | 26.8 |
| BC-TTT (本文) | 在线 + 重拟合 | **82.2** | **26.6** | **31.3** | 84.4 | 34.3 | **30.7** |

表 2 展示无离线预挖掘语料时的冷启动（cold-start，$g=50$）在线记忆累积表现：

| 方法 | Qwen OM | Qwen PR | Granite OM | Granite PR |
|------|---------|---------|------------|------------|
| Base model (无记忆) | 18.1 | 16.4 | 24.8 | 16.4 |
| DC-Cu (cold-start) | 22.5 | 15.9 | 25.5 | 15.3 |
| ACE (cold-start) | 21.0 | 17.7 | 27.9 | 16.4 |
| BC-TTT (cold-start，本文) | **24.1** | **20.5** | **31.9** | **18.1** |

### 消融实验
以下消融均基于 Qwen3-32B 展开，检验层次结构、新颖度阈值、建簇/合并策略及重拟合间隔的影响：

| 消融维度 | 配置 | AIME'25 | Omni-MATH | PhysReason | 说明 |
|----------|------|---------|-----------|------------|------|
| 层次结构 (在线无重拟合) | HDP-GMM (层次) | **81.1** | **26.4** | **30.1** | 领域条件权重带来全面增益 |
| 层次结构 (在线无重拟合) | DP-GMM (扁平池化) | 76.7 | 24.0 | 27.3 | 去掉领域层次后三项均掉 2.4–4.4 点 |
| 检索数量 $k'$ (静态 BC-PP) | $k'=1$ / $3$ / $5$ | 72.2 / 76.7 / **77.8** | 19.5 / **22.5** / 22.3 | 24.8 / 25.2 / **27.0** | $k'=3$ 即已全面超越静态基线 |
| 新颖度阈值 $\tau_{\mathrm{new}}$ ($g=50$) | $\tau_{\mathrm{new}}=0.1$ | – | 24.3 | – | 激进建簇 212 个 ($K_{\mathrm{final}}=206$)，检索噪声明显 |
| 新颖度阈值 $\tau_{\mathrm{new}}$ ($g=50$) | $\tau_{\mathrm{new}}=0.5$ | – | **26.6** | – | 平衡新颖度建簇 (11) 与重拟合分裂 (10)，$K_{\mathrm{final}}=85$ |
| 新颖度阈值 $\tau_{\mathrm{new}}$ ($g=50$) | $\tau_{\mathrm{new}}=0.9$ | – | 26.0 | – | 新颖度触发为 0，仅靠重拟合增长 ($K_{\mathrm{final}}=83$) |
| 建簇与合并 ($g=50$) | Threshold + KL-merge | – | **26.6** | – | 完整在线方案 ($K_{\mathrm{final}}=85$) |
| 建簇与合并 ($g=50$) | Threshold + no KL-merge | – | 25.9 | – | 去掉 KL 合并掉 0.7 点 ($K_{\mathrm{final}}=82$) |
| 建簇与合并 ($g=50$) | Sampling + KL-merge | – | 26.0 | – | Bernoulli 采样建簇过多 ($K_{\mathrm{final}}=129$) |
| 重拟合间隔 $g$ | $g=0$ / $5$ / $50$ / $500$ | – | 26.4 / 24.8 / **26.6** / 25.9 | – | 过频重拟合 ($g=5$) 导致随机分裂过多 ($K=94$) |

### 关键发现
- **层次化领域条件权重贡献最显著**：将 HDP-GMM 退化为跨领域扁平池化的 DP-GMM 后，Qwen3-32B 在 AIME'25、Omni-MATH 和 PhysReason 上分别下降 4.4、2.4 和 2.8 个百分点，证明在共享策略原子的同时保留领域专属先验对精准检索至关重要。
- **概率结构与软更新大幅提升在线稳定性**：在 PhysReason-mini 上每隔 10 题重拟合一次，第 3 次重拟合时 BC-TTT 的组件分配变动率（churn）仅为 3.98%，远低于 Hard $k$-means 的 12.31% 和 Soft $k$-means 的 11.19%，且差距随轮次拉大，说明后验加权充分统计量能更好地保持记忆结构连贯。
- **静态、在线与冷启动全场景占优**：静态检索下 BC-PP 比 Metacognitive Reuse 在 Qwen 上提升 2.2–5.3 点、在 Granite 上提升 1.3–3.2 点；在线 TTT 相对 ACE/DC-RS 在两个模型上均进一步拉开差距（如 Granite 在 PhysReason 上靠重拟合从 26.8 跃升至 30.7）；冷启动下 DC-Cu 在 PhysReason 上甚至低于无记忆基线，而 BC-TTT 仍取得正向收益。
- **阈值控制与重拟合频率需要适度平衡**：$\tau_{\mathrm{new}}$ 过低（0.1）或重拟合过频（$g=5$）都会制造大量碎片组件并拖累检索精度；适中配置（$\tau_{\mathrm{new}}=0.5, g=50$）既控制了组件规模，又在多种变体下保持稳健（表 7 中所有 $g$ 值在 Omni-MATH 上均不低于最强基线 ACE 的 23.2）。

## 亮点与洞察
- **用经典贝叶斯非参数模型优雅替代启发式 LLM 记忆管理**：多数近期推理记忆系统依赖让 LLM 反复读写和去重自然语言列表，不仅开销高且结构不可控；本文把记忆组织还原为 HDP-GMM 的后验推断问题，一次解决簇数未知、跨领域共享、概率检索和在线建簇四个需求。
- **查询到行为空间的尺度对齐投影器**：由于 Student-$t$ 后验预测密度对输入向量的坐标尺度敏感，作者用仅 0.56M 参数的轻量 MLP 搭配 MSE 目标将问题嵌入映射到行为 PCA 空间，既消除了“问题文本”与“策略文本”的语义鸿沟，又保证了概率密度计算的数值合理性。
- **双轨状态维护实现低开销在线适应与精确重拟合**：常规测试步只用后验权重做软充分统计量累加，避免频繁重算；同时记录硬分配与局部组计数，使周期性单步折叠吉布斯采样可以无缝接管并消除漂移。这一思路可直接迁移到代码调试经验库、多领域 RAG 知识路由以及工具调用策略缓存。

## 局限与展望
- **任务与模型范围受限于单轮非智能体推理**：作者明确指出当前实验仅覆盖约 30B 参数模型在单轮数学/物理问答上的表现，尚未在多轮交互、工具调用或长程 Agent 基准上验证迭代式策略检索的效果。
- **缺乏遗忘与淘汰机制**：随着测试流无限增长，已存行为数量和周期性重拟合、中心点计算的开销都会线性上升；文中未引入按效用或时间衰减剪枝低价值策略的机制。
- **离线挖掘与反思质量依赖模型自身能力**：行为挖掘不区分答案对错，虽提升了覆盖面，但也可能把错误解题路径中似是而非的策略混入记忆；此外，冷启动缺少 $f_\theta$ 投影器，直接在原始嵌入空间检索问题与行为，检索对齐度弱于暖启动，未来可探索在线微调轻量投影器或结合验证信号加权行为质量。

## 相关工作与启发
- **vs Metacognitive Reuse (Didolkar et al., 2025)**：两者共享同策略反思挖掘自然语言行为的思路，但 Metacognitive Reuse 仅在嵌入空间做静态扁平余弦 top-$k'$ 检索；本文引入 HDP-GMM 层次结构、后验预测检索与在线测试时更新，在相同离线行为库下静态即领先 1.3–5.3 点，在线进一步拉开差距。
- **vs Dynamic Cheatsheet (Suzgun et al., 2026) 与 ACE (Zhang et al., 2026b)**：DC 和 ACE 通过 LLM 策展器在测试时以纯自然语言改写、精炼扁平速查表；本文用统计驱动的组件级记忆替代纯文本重写，在暖启动和冷启动设定下均取得更高准确率且不依赖昂贵的每步长上下文重写。
- **vs 参数化测试时训练与自蒸馏（如 TTT-NN、SDFT）**：参数化方法通过梯度更新修改模型权重，面临遗忘风险和显存/计算开销；Bayesian Cheatsheet 将适应完全外置到非参数概率记忆中，零权重改动且具备显式可解释的策略簇主题。

## 评分
- 新颖性: ⭐⭐⭐⭐⭐ 将 HDP-GMM 贝叶斯非参数聚类与在线充分统计量更新自然嫁接到 LLM 测试时推理策略记忆中，设计简洁且理论自洽。
- 实验充分度: ⭐⭐⭐⭐☆ 在两个 30B 级推理模型与三个高难数理基准上完成了静态、在线、冷启动、结构变动率及多维消融评估，若补充 token/延迟开销及多轮 Agent 场景会更完整。
- 写作质量: ⭐⭐⭐⭐⭐ 从 $k$-means 过渡到 DP-GMM 再到 HDP-GMM 与在线 TTT 算法的叙事非常流畅，附录公式、超参和定性组件标签详实透明。
- 价值: ⭐⭐⭐⭐☆ 为训练无关的持续测试时适应提供了一套可复现、易迁移的概率记忆范式，对推理加速与跨领域策略复用具有很强的实践参考意义。

<!-- RELATED:START -->

<div class="related-papers" markdown="1">

## 相关论文

- [\[ICLR 2027\] Compare to Correct: Pairwise-Guided Logit Adjustment for LLM Test-Time Scaling](compare_to_correct_pairwise-guided_logit_adjustment_for_llm_test-time_scaling.md)
- [\[ACL 2025\] Rethinking the Role of Prompting Strategies in LLM Test-Time Scaling: A Perspective of Probability Theory](../../ACL2025/llm_reasoning/rethinking_the_role_of_prompting_strategies_in_llm_test-time_scaling_a_perspecti.md)
- [\[ICML 2026\] Beyond Test-Time Memory: State-Space Optimal Control for LLM Reasoning](../../ICML2026/llm_reasoning/beyond_test-time_memory_state-space_optimal_control_for_llm_reasoning.md)
- [\[AAAI 2027\] Test-Time Calibration for Parallel Sampling in LLM Reasoning](../../AAAI2027/llm_reasoning/test-time_calibration_for_parallel_sampling_in_llm_reasoning.md)
- [\[ICLR 2027\] Steering Recurrent Reasoners at Inference Time with Readout Feedback](steering_recurrent_reasoners_at_inference_time_with_readout_feedback.md)

</div>

<!-- RELATED:END -->
