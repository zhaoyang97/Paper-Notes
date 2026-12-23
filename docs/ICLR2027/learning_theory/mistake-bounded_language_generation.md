---
title: >-
  [论文解读] Mistake-Bounded Language Generation
description: >-
  [ICLR 2027][学习理论][极限语言生成] 本文在极限语言生成框架下将评价指标从「最后一次犯错的时间」转向「累计总犯错次数」，通过归约到正确示范学习（LfD）并扩展乘性权重更新算法，在有限语言类上同时实现了最优的 $\lfloor\log_2 |\mathcal{L}|\rfloor$ 错界与 $\mathsf{Cdim}(\mathcal{L})$ 收敛时间，在可数无限语言类上揭示了对数错界 $O(\log i)$ 与已有收敛时间保证之间的本质权衡，并将错界保证自然推广至带噪声对手场景。
tags:
  - "ICLR 2027"
  - "学习理论"
  - "极限语言生成"
  - "错界分析"
  - "在线学习"
  - "乘性权重更新"
  - "噪声鲁棒生成"
---

[![在线阅读](https://img.shields.io/badge/%E5%9C%A8%E7%BA%BF%E9%98%85%E8%AF%BB-papernotes.org-1f6feb?style=flat-square&logo=readthedocs&logoColor=white)](https://papernotes.org/ICLR2027/learning_theory/mistake-bounded_language_generation/)  
📖 在 [papernotes.org](https://papernotes.org/ICLR2027/learning_theory/mistake-bounded_language_generation/) 阅读本文：支持目录导航、公式/图表渲染与全站搜索。

# Mistake-Bounded Language Generation

**会议**: ICLR 2027  
**arXiv**: [2605.10809](https://arxiv.org/abs/2605.10809)  
**OpenReview**: [https://openreview.net/forum?id=LFdwaKqxJL](https://openreview.net/forum?id=LFdwaKqxJL)  
**领域**: 学习理论  
**关键词**: 极限语言生成, 错界分析, 在线学习, 乘性权重更新, 噪声鲁棒生成  
**网页版**: [https://papernotes.org/ICLR2027/learning_theory/mistake-bounded_language_generation/](https://papernotes.org/ICLR2027/learning_theory/mistake-bounded_language_generation/)  

## 一句话总结
本文在极限语言生成框架下将评价指标从「最后一次犯错的时间」转向「累计总犯错次数」，通过归约到正确示范学习（LfD）并扩展乘性权重更新算法，在有限语言类上同时实现了最优的 $\lfloor\log_2 |\mathcal{L}|\rfloor$ 错界与 $\mathsf{Cdim}(\mathcal{L})$ 收敛时间，在可数无限语言类上揭示了对数错界 $O(\log i)$ 与已有收敛时间保证之间的本质权衡，并将错界保证自然推广至带噪声对手场景。

## 研究背景与动机
大语言模型（LLM）在文本生成上的成功重新激发了学习理论界对形式化语言生成的兴趣。自 Kleinberg 与 Mullainathan（2024）提出「极限语言生成（language generation in the limit）」以来，后续工作（Li et al., 2024; Charikar & Pabbaraju, 2024）进一步将该问题划分为三个由弱到强的层级：极限生成、非一致生成（non-uniform generation）与一致生成（uniform generation）。在这些研究中，生成器与对手进行在线博弈——每一步生成器必须输出一个尚未被对手展示过的新元素，随后对手从目标语言 $L^*$ 中揭示一个新元素——而衡量生成器成败的唯一标准是「最后一次犯错时间（time-of-last-mistake）」，即从哪一时刻之后生成器再也不输出目标语言之外的元素。

然而，只看最后一次犯错时间会完全掩盖学习过程中的累计代价。一个生成器可能在前一百万步疯狂输出无效元素（幻觉）后才收敛，也可能几乎全程完美生成、仅在第一百万步犯下唯一一次错误；两者的最后一次犯错时间相同，但实用价值天差地别。事实上，文中用一个简单的双语言例子（两个语言的交集大小为 $n$）就证明了两者可以出现任意大的分离：对手可以先把交集里的 $n$ 个元素全部枚举完，从而强迫任何生成器的最后一次犯错时间至少为 $n+1$；但如果生成器在交集未耗尽前始终从交集中采样，它的总犯错次数其实永远不超过 $1$。这引出了两个核心理论问题：对于一般语言类，是否存在远优于最后一次犯错时间的总犯错上界？最小化总犯错次数是否必须牺牲最优的最后一次犯错时间？

为了回答这两个问题，本文提出「错界语言生成（Mistake-Bounded Language Generation）」框架。**核心 idea：将在线语言生成形式化归约为 Joshi et al.（2025）的「从正确示范学习（Learning from Correct Demonstrations, LfD）」问题，借助带有先验权重和增长函数的乘性权重更新算法，不仅在有限语言类上同时取得对数级错界与最优收敛时间，而且在可数无限语言类上精确刻画了错界与收敛时间之间的不可兼得权衡，并自然容纳对抗噪声。**

## 方法详解

### 整体框架
本文提出了一套统一的「错界语言生成」算法框架（Algorithm 1），将语言生成看作在上下文敏感的示范学习环境中的加权投票过程。在每一步 $t$，生成器仅维护当前活跃的前 $f(t)$ 个候选语言及其权重；它从尚未被对手展示过的元素中，选出覆盖活跃语言权重之和最大的元素作为输出 $\hat{x}_t$。随后观察到对手的新元素 $x_t$ 后，算法按一致性与是否正确来更新权重——对与对手矛盾的语言清零（无噪声）或衰减（有噪声），对与对手一致但生成器却犯了错的语言加倍权重，从而强迫生成器在后续步骤中优先照顾那些「已经在其上犯过错」的候选语言。

```mermaid
%%{init: {'flowchart': {'rankSpacing': 24, 'nodeSpacing': 28, 'padding': 6, 'wrappingWidth': 400}}}%%
flowchart TD
    A["输入：语言流与对手历史<br/>x_1,...,x_{t-1}"] --> B["归约至正确示范学习<br/>历史编码为上下文，未见合法元素获奖励1"]
    B --> C["先验权重与增长函数<br/>激活前 f(t) 个语言并赋初始权重 w_0(i)"]
    C --> D["加权投票输出<br/>选覆盖权重和最大的未见元素"]
    D --> E["观察对手新元素 x_t"]
    E -->|无噪声场景| F["有限类双优或无限类对数错界<br/>矛盾清零，一致且犯错则权重翻倍"]
    E -->|噪声对手场景| G["软权重更新与噪声鲁棒性<br/>用 1+gamma 与 1-gamma 软调权重"]
    F --> H["进入下一轮 t+1"]
    G --> H
```

### 关键设计

**1. 归约至正确示范学习（LfD）：在无显式反馈下建立错界工具箱**

传统的在线分类（如 Littlestone 错界理论）依赖每步获得真实标签反馈，而语言生成中生成器永远不知道自己刚才输出的 $\hat{x}_t$ 是否落在目标语言 $L^*$ 中，只能被动观察对手给出的合法样本 $x_t$。表面上看似乎可以直接把语言生成当成单上下文的示范学习，但这会失效——单上下文下学习器只要反复复读对手给过的第一个元素就能永远拿满分，违背了「必须输出未见元素」的生成约束。

为此，作者构造了一个以「历史前缀」为上下文空间的归约（Lemma B.2）：把对手此前输出过的任意有限序列 $s = u_{1:t-1}$ 映射为一个独立上下文 $x_s$，动作空间即为整个元素全集 $\mathcal{U}$，而每个候选语言 $L_i$ 对应一个二值奖励函数 $r_i(x_s, y) = \mathbf{1}[y \in L_i \setminus s]$。这样一来，只有输出属于 $L_i$ 且尚未出现过的新元素才能获得奖励 $1$，对手的噪声次数也严格等价于示范者的次优度。通过这一归约，Joshi et al.（2025）面向有限奖励类的乘性权重算法可直接迁移过来，给出 $\log_2 |\mathcal{L}|$ 级别的错界起点。

**2. 先验权重与增长函数：将乘性权重更新推广至可数无限语言流**

原始的 LfD 算法只能在有限奖励类上运行，因为每步都要遍历全部候选并初始化均匀权重；但非一致语言生成面对的是可数无限流 $\mathcal{L} = \{L_1, L_2, \dots\}$。作者在 Algorithm 1 中引入两个核心组件来打破有限性限制：一是可求和的先验权重分布 $w_0(i)$（满足 $\sum_{i=1}^\infty w_0(i) \le W < \infty$），二是单调不减的增长函数 $f(t)$，规定在第 $t$ 步只把前 $f(t)$ 个语言纳入加权投票。

每轮输出权重覆盖最大的未见元素 $\hat{x}_t = \arg\max_{x \in \mathcal{X} \setminus x_{1:t-1}} \sum_{i=1}^{f(t)} w_{t-1}(i)\mathbf{1}[x \in L_i]$ 后，若对手样本 $x_t \notin L_i$，则将 $w_t(i)$ 置零；若 $x_t \in L_i$ 且生成器犯错（$\hat{x}_t \notin L_i$），则将权重翻倍为 $2w_{t-1}(i)$；若两者均在 $L_i$ 中则权重不变。借助势能分析（Lemma A.1），因为 $\hat{x}_t$ 最大化了当前活跃权重之和，对手的 $x_t$ 所覆盖的权重必然不超过 $\hat{x}_t$，从而保证活跃总权重在更新步中永不膨胀，整个过程的总权重始终不超过先验总和 $W$。另一方面，目标语言 $L_i$ 在被激活（$t > f^{-1}(i)$）后每遭遇一次错误权重就翻倍一次，因此最多翻倍 $\lfloor \log_2(W/w_0(i)) \rfloor$ 次。加上激活前最多 $f^{-1}(i)$ 次错误，便得到通用错界（Theorem 4.1）：

$$
M(\mathcal{G}, L_i) \le f^{-1}(i) + \lfloor \log_2 (W / w_0(i)) \rfloor
$$

在无限语言流中，取多项式衰减先验 $w_0(i) = 1/i^2$（此时 $W = \pi^2/6$）与指数增长函数 $f(t) = 2^t$（此时 $f^{-1}(i) \le \lfloor\log_2 i\rfloor$），即可直接获得 $M_{\mathrm{non\text{-}unif}}(\mathcal{G}, i) \le 3\log_2 i + \log_2(\pi^2/6) = O(\log_2 i)$ 的非一致对数错界（Theorem 6.1）。这一扩展同时也是 LfD 领域首个适用于无限奖励函数流的错界结果。

**3. 有限类双优性与无限类根本权衡：错界与收敛时间的关系**

对于有限语言类 $|\mathcal{L}| = N$，直接取均匀先验 $w_0(i) = 1$ 与静态增长 $f(t) = N$，Algorithm 1 立即保证总错数不超过 $\lfloor\log_2 N\rfloor$（且作者通过基于 Littlestone 树构造的二进制前缀语言类证明了 $\lfloor\log_2 N\rfloor$ 在仅依赖基数时是紧下界，Lemma 5.3）。更巧妙的是，该算法天然兼容 Li et al.（2024）的一致生成算法（Algorithm 2）：每当所有与历史一致的语言的公共交集里还存在未见元素时，由于一致语言的权重均为正、矛盾语言的权重均为零，任何落在公共交集中的未见元素都会取得全局严格最大的权重和，因此 Algorithm 1 必然从中选点。这就意味着单一算法无需任何额外切换，即可同时达到最优最后一次犯错时间 $\mathsf{Cdim}(\mathcal{L})$ 与总错界 $\min\{\lfloor\log_2 |\mathcal{L}|\rfloor, \mathsf{Cdim}(\mathcal{L})\}$（Theorem 5.1）。

但在可数无限类上，这一「双优性」彻底破裂。作者先对 Charikar & Pabbaraju（2024）的贪心非一致生成算法做出微小修正（Algorithm 3，Modified-Greedy，仅在初始化时剔除历史已见元素），证明它在保持最后一次犯错时间 $\max\{i-1, m(L_i)+1\}$ 的同时，总错数上界为 $\min\{2(i-1), \max\{i-1, m(L_i)+1\}\}$（Lemma 6.2），随索引 $i$ 线性增长而非对数增长。随后，作者通过构造一组共享快速膨胀的嵌套有限前缀的语言流 $L_i = \{(i,j): j\in\mathbb{N}\} \cup \bigcup_{k=1}^{i-1}\{(k,j): j\in[n^k]\}$，证明了任何保证所有语言最后一次犯错时间满足 $t(L_i) \le O(\max\{i, m(L_i)\})$ 的算法，在每个前缀边界处都必须被迫迎合较早的语言 $L_{i-1}$ 以免违反其收敛时间约束，从而对后续所有语言 $L_i$ 逐个累加错误，必然遭受至少 $i-1$ 次错误（Theorem 6.4）。这揭示了无限流中「照顾早期语言快收敛」与「给反复犯错的后期语言加权控错」之间的本质冲突。

**4. 软权重更新与噪声鲁棒性：适应对抗噪声**

无噪声版本一旦发现对手输出 $x_t \notin L_i$ 就将语言 $L_i$ 的权重永久清零，在对手可能注入噪声（即 $x_t$ 偶尔不属于目标语言 $L^*$）时会直接淘汰真实目标语言。为解决该问题，作者将 Algorithm 1 推广为软乘性权重版本（Algorithm 4），引入步长参数 $\gamma \in (0, 3/4]$，用平滑的乘性因子替代硬清零和硬翻倍：

$$
w_t(i) \leftarrow w_{t-1}(i)\,(1+\gamma)^{\lambda_i(x_t, \hat{y}_t)}\,(1-\gamma)^{\lambda_i(x_t, y_t)}
$$

其中 $\lambda_i(x, y) = \sup_{y'} r_i(x, y') - r_i(x, y) \in [0,1]$ 度量单步遗憾。对语言生成而言，对手在 $L_i$ 上犯错（噪声）时只将其权重乘以 $(1-\gamma)$ 温和衰减，而生成器在 $L_i$ 上犯错时将其权重乘以 $(1+\gamma)$ 温和放大。势能引理（Lemma B.6）利用 $(1\pm\gamma)^u \le 1\pm\gamma u$ 同样保证了总权重有界，由此在有限类上导出 $M_L(\hat{x}_{1:t}) \le (1+2\gamma)M_L(x_{1:t}) + \log_2|\mathcal{L}|/\gamma$（Lemma 7.1），在可数无限类上导出随对手噪声线性缩放、随语言索引对数缩放的非一致错界（Lemma 7.2）。特别地，只要对手注入的噪声总量有限，生成器的总犯错次数也保证有限。

### 一个完整示例
以论文开篇的 Example 1 为例，设语言类仅包含两个无限语言 $\mathcal{L} = \{L_1, L_2\}$，其交集大小 $|L_1 \cap L_2| = n$（$n$ 可以极大，如 $n = 10^6$），此时闭合维度 $\mathsf{Cdim}(\mathcal{L}) = n$。

在前 $n$ 步中，对手不断从 $L_1 \cap L_2$ 中输出元素。Algorithm 1 初始赋予 $w_0(1) = w_0(2) = 1$；只要交集中还有未见元素，交集内任意元素的覆盖权重和为 $1+1=2$，而交集外元素的权重和仅为 $1$，因此生成器每步都确定性地从 $L_1 \cap L_2$ 中采样，前 $n$ 步零犯错。到了第 $n+1$ 步，交集元素被对手和历史耗尽，所有候选元素的最大权重和降为 $1$，生成器被迫从 $L_1 \setminus L_2$ 或 $L_2 \setminus L_1$ 中择一输出。即便此时对手恶意选择另一个语言作为真实目标 $L^*$ 并输出该语言中的新元素，生成器也仅在第 $n+1$ 步犯了这一次错；随后错误语言的权重被清零，从第 $n+2$ 步起生成器完全锁定 $L^*$ 永不再错。全过程最后一次犯错时间为 $n+1$，但总犯错次数严格被 $\lfloor \log_2 2 \rfloor = 1$ 锁死，直观体现了两个指标间的任意大差距。

## 实验关键数据
本文为纯学习理论论文，未包含实证数据集实验，核心结果由各场景下的严格上下界定理与算法复杂度对比构成。

### 主实验
下表汇总了本文在有限语言类、可数无限语言类及带噪声对手三大场景下建立的核心理论保证，并与已有代表性工作对比：

| 场景与算法 | 目标语言参数 | 总犯错次数上界（Mistake Bound） | 最后一次犯错时间（Last-Mistake Time） | 备注 / 紧性 |
|---|---|---|---|---|
| 有限类：Li et al. (2024) Algorithm 2 | $|\mathcal{L}| = N$ | 无独立错界（仅平凡上界 $\mathsf{Cdim}(\mathcal{L})$） | $\mathsf{Cdim}(\mathcal{L})$ | 时间最优，但未控制总错数 |
| 有限类：本文 Algorithm 1 ($w_0=1, f=N$) | $|\mathcal{L}| = N$ | $\min\{\lfloor\log_2 N\rfloor, \mathsf{Cdim}(\mathcal{L})\}$ | $\mathsf{Cdim}(\mathcal{L})$ | **双优**；Lemma 5.3 证基数下界 $\lfloor\log_2 N\rfloor$ 紧 |
| 无限类：本文 Algorithm 1 ($w_0=1/i^2, f=2^t$) | 第 $i$ 个语言 $L_i$ | $3\log_2 i + \log_2(\pi^2/6) = O(\log_2 i)$ | 无 $O(\max\{i, m(L_i)\})$ 保证 | 优先控错，牺牲早期语言收敛速度 |
| 无限类：本文 Modified-Greedy (Algorithm 3) | 第 $i$ 个语言 $L_i$ | $\min\{2(i-1), \max\{i-1, m(L_i)+1\}\}$ | $\max\{i-1, m(L_i)+1\}$ | 匹配 Charikar & Pabbaraju (2024) 收敛时间 |
| 无限类下界：本文 Theorem 6.4 | 第 $i$ 个语言 $L_i$ ($i \ge 2$) | $\ge i-1$（任意满足时间约束的算法） | 假设 $t(L_i) \le O(\max\{i, m(L_i)\})$ | 证明对数错界与快收敛**不可兼得** |
| 有限类带噪声：本文 Lemma 7.1 | 噪声数 $M_L(x_{1:t})$，$\gamma \in (0, 3/4]$ | $(1+2\gamma)M_L(x_{1:t}) + \frac{\log_2 |\mathcal{L}|}{\gamma}$ | 开放问题 | $\gamma=1/2$ 时为 $2(M + \log_2|\mathcal{L}|)$ |
| 无限类带噪声：本文 Lemma 7.2 | 第 $i$ 个语言，$\gamma \in (0, 3/4]$ | $(1+2\gamma)\sum_{t=\lfloor\log_2 i\rfloor}^T \mathbf{1}[x_t \notin L_i] + (1+2/\gamma)\log_2 i$ | 开放问题 | 有限噪声下保证有限总错数 |

### 消融实验
下表对比了通用框架（Algorithm 1 与 Algorithm 4）在不同先验权重 $w_0(i)$、增长函数 $f(t)$ 与噪声步长 $\gamma$ 实例化配置下的理论表现与机制作用：

| 配置组合 | 先验 $w_0(i)$ | 增长函数 $f(t)$ | 权重更新规则 | 导出界限与说明 |
|---|---|---|---|---|
| 有限无噪声实例化 | $1$（总和 $W=N$） | $f(t) = N$（$f^{-1}(i)=0$） | 矛盾清零 / 犯错翻倍（$\gamma=1$） | 错界 $\min\{\lfloor\log_2 N\rfloor, \mathsf{Cdim}(\mathcal{L})\}$ 且收敛时间 $\mathsf{Cdim}(\mathcal{L})$ |
| 无限无噪声实例化 | $1/i^2$（$W=\pi^2/6$） | $f(t) = 2^t$（$f^{-1}(i)\le\lfloor\log_2 i\rfloor$） | 矛盾清零 / 犯错翻倍（$\gamma=1$） | 错界 $3\log_2 i + \log_2(\pi^2/6)$；$f(t)$ 过慢会推高 $f^{-1}(i)$，过快不违背势能界但增计算开销 |
| 有限带噪声实例化 | $1$ | $f(t) = N$ | $(1+\gamma)^{\lambda(\hat{y})}(1-\gamma)^{\lambda(y)}$ | 错界 $(1+2\gamma)M + \frac{\log_2 N}{\gamma}$；$\gamma$ 控制噪声放大系数与基数惩罚的折中 |
| 无限带噪声实例化 | $1/i^2$ | $f(t) = 2^t$ | $(1+\gamma)^{\lambda(\hat{y})}(1-\gamma)^{\lambda(y)}$ | 错界 $(1+2\gamma)M_{[\lfloor\log_2 i\rfloor:T]} + (1+2/\gamma)\log_2 i$；$\gamma$ 越小噪声倍率越接近 $1$ 但常数项增大 |
| 贪心策略（Algorithm 3） | 按枚举序优先 | $f(t) = t$ | 仅保留一致前缀交集 | 保证收敛时间 $\max\{i-1, m(L_i)+1\}$，但错界退化为线性 $2(i-1)$ |

### 关键发现
- **有限类与无限类的结构性分水岭**：在有限类下，按加权投票最大化覆盖权重会自然优先选中所有一致语言的公共交集，因此「控总错」和「快收敛」完全同向、可以同时最优；而在无限类下，对数错界必须不断抬高已多次犯错的后期语言权重，必然在早期语言尚未耗尽交集时「背叛」早期语言，从而破坏 $O(\max\{i, m(L_i)\})$ 的收敛时间。
- **先验与增长函数的协同设计**：定理 4.1 将无限类错界拆成「激活前等待步数 $f^{-1}(i)$」与「激活后加倍上限 $\log_2(W/w_0(i))$」两项；选用指数增长 $f(t)=2^t$ 与平方反比先验 $w_0(i)=1/i^2$ 使两项均精确落在 $O(\log_2 i)$ 量级。
- **噪声体制下的差异表现**：在有限噪声下，本文软权重更新保证了有限总错数；但在无穷多但比例趋零（$o(1)$ 消失噪声）的对抗噪声下，本文仅能保证生成器的错误率不差于对手错误率，而不能像 Mehrotra et al.（2025）那样保证总错数有限。

## 亮点与洞察
- **跨框架的精准归约**：将语言生成「必须输出未见元素」的动态约束编码进 LfD 的历史前缀上下文 $x_{u_{1:t-1}}$ 中，使无显式错误反馈的生成博弈无缝复用示范学习的乘性权重势能分析。这不仅解决了语言生成的错界问题，还顺带将 LfD 本身推广到了无限奖励函数流。
- **无痛兼容的有限类双优算法**：作者没有生硬地拼接两个算法，而是敏锐地观察到 Algorithm 1 的加权最大值在一致语言交集非空时必然落入公共交集，从而用极简的单一规则同时拿下了最优错界和最优最后一次犯错时间。
- **直击本质的权衡下界构造**：Theorem 6.4 用指数级膨胀的嵌套前缀集合 $L_i$ 制造了一个步步紧逼的博弈陷阱，清晰揭示了非一致生成中「早语言收敛速度」与「晚语言累计错误」之间的根本张力，这一思路也可迁移到其他非一致在线学习问题的多目标权衡分析中。

## 局限与展望
- **有限类错界仍依赖基数而非组合维数**：当前有限类上界 $\lfloor\log_2 |\mathcal{L}|\rfloor$ 仅依赖语言类大小，对某些结构简单但基数庞大的语言类并不紧；作者在 Section 8 明确提出，是否存在类似在线分类 Littlestone 维数的组合维数 $d(\mathcal{L})$ 来逐类刻画最优错界，仍是开放问题。
- **无限类权衡的完整 Pareto 前沿尚未刻画**：Theorem 6.4 只排除了同时实现 $O(\log i)$ 错界与 $O(\max\{i, m(L_i)\})$ 收敛时间的可能，但两者之间连续的 Pareto 最优边界（例如错界 $O(i^\alpha)$ 对应怎样的最优收敛时间）有待进一步研究。
- **噪声场景的收敛时间与消失噪声局限**：在带噪声对手下，能否同时兼顾本文的错界与 Raman & Raman（2025）、Mehrotra et al.（2025）的最后一次犯错时间仍未解决；此外，本文算法在无穷但消失噪声（$o(1)$ noise）下无法保证总错数有限，且算法每步需要在无限全集 $\mathcal{X}$ 上求 $\arg\max$，属于信息论/统计意义下的算法，未涉及计算复杂度约束。

## 相关工作与启发
- **vs Kleinberg & Mullainathan (2024) & Li et al. (2024)**：这两篇奠基工作提出了极限生成、一致生成与非一致生成，并用闭合维度 $\mathsf{Cdim}(\mathcal{L})$ 刻画了有限类的最优最后一次犯错时间；本文在此基础上引入「总犯错次数」新指标，证明有限类下无需牺牲 $\mathsf{Cdim}(\mathcal{L})$ 即可将总错数压缩至 $\lfloor\log_2 |\mathcal{L}|\rfloor$。
- **vs Charikar & Pabbaraju (2024)**：对方给出了非一致生成的简洁贪心算法，达到 $O(\max\{i, m(L_i)\})$ 的最后一次犯错时间；本文证明修正版贪心算法的总错数界为 $2(i-1)$，并证明任何达到同等收敛时间的算法都无法突破 $\Omega(i)$ 的线性错界下界，从反面凸显了本文 $O(\log i)$ 算法与贪心算法分处权衡两端。
- **vs Joshi et al. (2025)**：对方提出了从正确示范学习（LfD）的乘性权重算法，但仅适用于有限奖励类；本文不仅建立了语言生成到 LfD 的严格归约，还通过先验权重与增长函数将 LfD 扩展至可数无限奖励流（含次优示范者），双向丰富了两个领域。
- **vs Raman & Raman (2025) & Mehrotra et al. (2025)**：两者分别研究了有限噪声与无穷消失噪声下的最后一次犯错时间；本文补充了噪声敏感的累计错界维度，但在消失噪声下弱于后者的有限错数结论。

## 评分
- 新颖性: ⭐⭐⭐⭐⭐ 首次系统提出错界语言生成问题，将语言生成归约至 LfD 并揭示有限类双优与无限类权衡的深刻反差。
- 实验充分度: ⭐⭐⭐⭐☆ 作为纯理论工作，定理覆盖有限类、无限类、紧下界与噪声对手全场景，证明严谨完备；若能进一步刻画组合维数或 Pareto 前沿则更圆满。
- 写作质量: ⭐⭐⭐⭐⭐ 问题动机由一个极简反例引入，概念递进清晰，主文直觉与附录证明分工合理，可读性极佳。
- 价值: ⭐⭐⭐⭐⭐ 为 LLM 生成理论开辟了「累计幻觉/错误量」这一更贴近实际代价的新评价轴，并提出了三个高价值的后续开放问题。

<!-- RELATED:START -->

<div class="related-papers" markdown="1">

## 相关论文

- [\[ICLR 2027\] Tight Mistake–Abstention Tradeoffs for Sequential Prediction under Adversarial Injections](tight_mistakeabstention_tradeoffs_for_sequential_prediction_under_adversarial_in.md)
- [\[ICLR 2027\] Limitations on Autoregressive Token Generation via Sequential Sampling](limitations_on_autoregressive_token_generation_via_sequential_sampling.md)
- [\[ICLR 2026\] Tokenisation over Bounded Alphabets is Hard](../../ICLR2026/learning_theory/tokenisation_over_bounded_alphabets_is_hard.md)
- [\[ICLR 2027\] Parallelism, critical windows, and separations among diffusion language models](parallelism_critical_windows_and_separations_among_diffusion_language_models.md)
- [\[NeurIPS 2026\] Contrastive Identification and Generation in the Limit](../../NeurIPS2026/learning_theory/contrastive_identification_and_generation_in_the_limit.md)

</div>

<!-- RELATED:END -->
