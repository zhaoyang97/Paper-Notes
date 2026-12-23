---
title: >-
  [论文解读] Online Class Posteriors for Interpretable and Controllable Discrete Diffusion
description: >-
  [ICLR 2027][LLM 其他][离散扩散模型] 本文提出在离散扩散采样过程中直接结合条件与无条件模型预测来在线追踪类别后验 $p_t(c\mid x_t)$，并据此推导出离散速率函数上的 `and`/`or`/`not` 逻辑组合算子，同时形式化揭示了连续与离散无分类器引导在混合层级上的本质差异，在合成数据、MNIST、文本与抗体序列生成上均取得更优的可控性与可解释性。
tags:
  - "ICLR 2027"
  - "LLM 其他"
  - "离散扩散模型"
  - "在线类别后验"
  - "逻辑引导"
  - "无分类器引导"
  - "可解释生成"
---

[![在线阅读](https://img.shields.io/badge/%E5%9C%A8%E7%BA%BF%E9%98%85%E8%AF%BB-papernotes.org-1f6feb?style=flat-square&logo=readthedocs&logoColor=white)](https://papernotes.org/ICLR2027/llm_nlp/online_class_posteriors_for_interpretable_and_controllable_discrete_diffusion/)  
📖 在 [papernotes.org](https://papernotes.org/ICLR2027/llm_nlp/online_class_posteriors_for_interpretable_and_controllable_discrete_diffusion/) 阅读本文：支持目录导航、公式/图表渲染与全站搜索。

# Online Class Posteriors for Interpretable and Controllable Discrete Diffusion

**会议**: ICLR 2027  
**arXiv**: [2611.03454](https://arxiv.org/abs/2611.03454)  
**OpenReview**: [https://openreview.net/forum?id=UKXQRoxbh5](https://openreview.net/forum?id=UKXQRoxbh5)  
**代码**: [https://github.com/Gianni-Van-de-Velde/Online-Class-Posteriors-for-Interpretable-and-Controllable-Discrete-Diffusion](https://github.com/Gianni-Van-de-Velde/Online-Class-Posteriors-for-Interpretable-and-Controllable-Discrete-Diffusion)  
**领域**: LLM 其他  
**关键词**: 离散扩散模型, 在线类别后验, 逻辑引导, 无分类器引导, 可解释生成  
**网页版**: [https://papernotes.org/ICLR2027/llm_nlp/online_class_posteriors_for_interpretable_and_controllable_discrete_diffusion/](https://papernotes.org/ICLR2027/llm_nlp/online_class_posteriors_for_interpretable_and_controllable_discrete_diffusion/)  

## 一句话总结
本文提出在离散扩散采样过程中直接结合条件与无条件模型预测来在线追踪类别后验 $p_t(c\mid x_t)$，并据此推导出离散速率函数上的 `and`/`or`/`not` 逻辑组合算子，同时形式化揭示了连续与离散无分类器引导在混合层级上的本质差异，在合成数据、MNIST、文本与抗体序列生成上均取得更优的可控性与可解释性。

## 研究背景与动机
离散扩散模型（DDMs）通过在离散状态空间中定义连续时间马尔可夫链（CTMC）和瞬时转移速率函数 $R_t(x,y)$，在语言建模和 DNA/蛋白序列生成中展现出与自回归模型竞争的潜力，其双向建模与多词元并行生成特性极具吸引力。然而，与连续扩散模型丰富的推理期引导工具相比，离散扩散的引导与组合机制仍处于起步阶段：现有的离散无分类器引导（CFG）在整个去噪过程中对所有轨迹施加恒定强度的推力，既无法感知当前噪声状态是否真的需要引导，也缺乏在推理期灵活组合多个条件分布（如满足条件 A 或 B，或主动避开特定类别）的理论工具。

在连续扩散领域，自适应动态引导与多过程逻辑组合（`and`/`or`/`not`）的核心前提是获取噪声状态下的类别后验 $p_t(c\mid x_t)$，用于实时评估当前轨迹最终落入类别 $c$ 的概率并动态加权不同条件生成器。但在离散扩散中，这一后验既未被系统引入，也无人厘清离散速率函数上的逻辑算子该如何构造；更隐蔽的是，现有离散 CFG 普遍通过叠加对数几率（logits）实现，文献中常将其视为连续 CFG 的直接离散对应物，却忽略了加噪卷积与乘法混合不可交换这一数学事实。

本文从连续时间马尔可夫链的转移似然出发，发现只需复用引导本就需要计算的条件与无条件转移概率，即可在掩码（masking）和均匀（uniform）两种加噪机制下免训练、零额外模型开销地在线迭代追踪类别后验；而且由于离散扩散逐词元翻转状态，后验的每一步跳变都能直接归因到具体生成的词元，带来连续空间不具备的词元级可解释性。**核心 idea：利用条件与无条件离散转移似然的对数比在线递推追踪类别后验 $p_t(c\mid x_t)$，并以此为动态权重构造离散速率函数上的 `and`/`or`/`not` 逻辑引导算子，同时通过区分数据分布级与边缘分布级混合统一解释连续与离散 CFG 的差异。**

## 方法详解

### 整体框架
本文方法作用于任意已训练好的条件与无条件离散去噪器 $p_\theta(x_1\mid x_t, c)$ 和 $p_\theta(x_1\mid x_t)$（支持掩码与均匀两种加噪路径），无需训练额外分类器。在采样循环的每一步 $t-1 \to t$ 中，算法一方面利用条件与无条件转移核计算对数似然比，在线更新当前轨迹属于各类别的后验概率 $p_t(c\mid x_t)$（用于实时归因分析）；另一方面依据目标逻辑算子（数据级或边缘级 `and`、后验加权 `or`、动态负向 `not`）将条件与无条件速率矩阵组合为联合速率 $R_t^\Lambda$，从而采样下一离散状态 $x_t$。

```mermaid
%%{init: {'flowchart': {'rankSpacing': 24, 'nodeSpacing': 28, 'padding': 6, 'wrappingWidth': 400}}}%%
flowchart TD
    A["噪声状态 x_{t-1} 与<br/>条件/无条件预测器"] --> B["在线类别后验追踪<br/>累计条件/无条件转移对数似然比"]
    B -->|词元级归因| C["可解释后验轨迹<br/>识别关键翻转词元"]
    B --> D["后验加权逻辑组合算子<br/>or / 动态 not 速率合成"]
    A --> E["数据级与边缘级 CFG 区分<br/>and 门: 叠 logits vs 叠速率矩阵"]
    D --> F["联合转移速率 R_t^Λ<br/>采样下一状态 x_t"]
    E --> F
```

### 关键设计

**1. 在线类别后验追踪：零额外分类器开销地实时估计轨迹归属并实现词元级归因**

现有离散扩散在推理期无法判断半去噪状态 $x_t$ 正在滑向哪个类别，若单独训练噪声分类器不仅成本高，还受限于特定噪声调度。本文利用离散扩散采样链的马尔可夫性质，证明整条轨迹 $x_{0:t}$ 下的类别对数后验可以通过每一步的条件与无条件转移似然之差直接递推更新，并且只要加噪过程独立于类别条件、且评估转移似然的采样器满足无记忆可逆性（掩码扩散天然恒成立；均匀扩散在使用祖先采样器时严格成立），轨迹后验就精确等于边缘类别后验 $p(c\mid x_{0:t}) = p(c\mid x_t)$。

$$\log p(c\mid x_{0:t}) = \log p(c\mid x_{0:t-1}) + \tau\big(\log p(x_t\mid x_{t-1}, c) - \log p(x_t\mid x_{t-1})\big) + \delta$$

实践中引入逆温度 $\tau < 1$ 平滑过激跳变、引入偏置项 $\delta$ 补偿条件与无条件模型一致时对数比趋近于零而失配时强负向带来的下漂问题；在真实训练模型上，作者发现用离散流匹配（DFM）的确定性 ODE 转移核来更新后验比纯随机祖先核更稳定。相比连续扩散，离散状态的更新每次只翻转少数词元，因此单步 $\Delta \log p_c$ 能直接揭示究竟是哪一个词元把样本推向或推离目标类别。

**2. 后验加权逻辑组合算子：将 `or` 与 `not` 门推广到离散速率函数并实现先验自适应负向引导**

标准离散 CFG 只能以固定权重放大单一条件，在图像、抗体序列等无法用自然语言提示“不要生成某类”的模态中，静态负向 CFG 对所有轨迹一视同仁，在类别极度不平衡时要么对多数类抑制不足、要么对少数类过度破坏分布质量。本文通过直接对混合边缘分布求时间导数（主方程 $\mathrm{d}p_t/\mathrm{d}t = R_t p_t$），证明加法混合与加噪卷积可交换，因此数据级与边缘级推导给出完全一致的离散速率组合形式：对于 `or` 门，联合速率就是各条件速率按当前后验概率的加权平均 $R_t^{\text{or}} = \sum_{i=1}^N p(c_i\mid x_t) R_t^i$；对于 `not` 门（从无条件分布中减去类别 $c$），联合速率自然化为一个带动态引导尺度的负向引导公式：

$$R_t^{\text{not}} = R_t - \frac{p(c\mid x_t)}{1 - p(c\mid x_t)}\big(R_t^c - R_t\big)$$

该式中的动态权重 $\frac{p(c\mid x_t)}{1-p(c\mid x_t)}$ 在当前轨迹不太可能落入禁区类别时自动趋近于零（不伤害样本质量），一旦轨迹出现滑向目标类别的迹象则迅速放大排斥力。更关键的是，初始后验由类别先验 $p(c)$ 初始化（并通过统一初始引导尺度 $s_0$ 在权重空间缩放 $r\frac{p(c_i)}{1-p(c_i)}$），因此在类别严重失衡的数据集上，同一组超参数无需按类重调即可自动对多数类施加更强引导、对少数类施加更温和引导。

**3. 数据级与边缘级 CFG 区分：形式化揭示离散与连续无分类器引导的非等价性**

对于乘法组合的 `and` 门及 CFG，由于加噪卷积与分布相乘不可交换，先混合再加噪（数据级混合）与先加噪再混合（边缘级混合）会导出的两种截然不同的生成过程。本文分别推导了两者：若在数据分布层面做乘法混合 $p_1^\Lambda(x_1) \propto \prod_i p_1(x_1\mid c_i)$，其精确去噪器对应条件预测分布的乘积（即 logits 相加，但对均匀噪声的多条件 `and` 还需保留 $(1-N)\log p_t(x_t\mid x_1)$ 项，而在 CFG 的条件/无条件比值中该前向核因子恰好抵消）；这恰好是现有离散 CFG 的标准做法。相反，若像连续扩散那样在边缘分布层面做乘法混合 $p_t^\Lambda(x_t) \propto \prod_i p_t(x_t\mid c_i)$，其精确联合生成器则是速率矩阵（无穷小生成元）的直接相加 $R_t^\Lambda = \sum_i R_t^i$，对应离散预测概率本身的线性组合而非 logits 相加。这一形式化澄清了文献中把离散 logit-CFG 误认为连续 score-CFG 直接等价物的常见误解。

### 一个完整示例
以掩码语言模型 LLaDA-8B 在 Cognac 基准上的句子生成为例（主题为 `alcohol`，追踪子类别 `wine`、`brandy`、`tequila` 的在线后验）。采样器从全 `[MASK]` 序列出发，每步依据置信度解码若干词元：当生成 `"a"`、`"the"` 等功能词时，条件与无条件提示的转移概率几乎一致，三条后验曲线基本保持平直；一旦在中间步骤解码出 `"wine"`（单步 $\Delta\log p_c = +2.9$）、`"variety"` 或 `"red"`（$+0.6$），`wine` 的后验概率立即大幅跃升并锁定主导地位，最终生成 `"Cabernet Sauvignon is a type of red wine made from the Cabernet Sauvignon grape variety."`；反之，在 `beverage` 主题下若早期解码出 `"syrup"`（$-5.5$）或 `"espresso"`（$-3.2$），`wine` 后验会瞬间骤降，提前暴露轨迹已偏离该子类别。

### 损失函数 / 训练策略
本文的在线后验与逻辑算子均为纯推理期机制，不改变训练目标。各模态基础模型的训练均采用线性噪声调度、分层采样 $t\in[0,1]$ 与时间无权重的交叉熵损失（掩码扩散仅在被掩码位置计算，均匀扩散在全部位置计算）：MNIST 使用 7.6M 参数的 DiT（AdaLN-Zero，序列长 784，词表 256+mask，200k 步，余弦采样调度 128 步）；抗体序列使用基于 AMPLIFY 的 50M 参数双向 Transformer（AdaLN-Zero，序列长 256，词表 27，OAS95 人类重链 55.4M 条序列按 7 个 IGHV 家族标注，掩码训练 200k 步、均匀训练 400k 步，线性调度 32 步即饱和）；文本实验直接零训练复用 LLaDA-8B-Instruct，通过中性、正向、负向提示构造无条件与条件模型。

## 实验关键数据

### 主实验
在抗体序列生成（OAS95 人类重链，7 个 V-gene 家族，前 3 个多数类占近 95%）上评估 `not` 门移除多数类与少数类的安全性（IgBLAST 违例率 Viol. $\downarrow$）与分布质量（ESM-2 嵌入空间 Fréchet Protein Distance, FPD $\downarrow$，4096 样本）：

| 方法 | 超参校准设置 | 多数类 Viol. $\downarrow$ | 多数类 FPD $\downarrow$ | 少数类 Viol. $\downarrow$ | 少数类 FPD $\downarrow$ |
|------|--------------|---------------------------|-------------------------|---------------------------|-------------------------|
| Unconditional | - | 0.278 | 0.174 | 0.032 | 0.007 |
| Negative CFG | 多数类校准 | 0.013 | 0.104 | 0.002 | 0.326 |
| Negative CFG | 少数类校准 | 0.186 | 0.084 | 0.017 | 0.020 |
| **not gate (本文)** | **单一全局设置** | **0.010** | **0.074** | **0.016** | **0.010** |

在文本可控生成 Cognac 基准（LLaDA-8B，WordNet + Qwen3-8B 联合评估）上的 `not` 门对比：

| 方法 | 正确率 (Other classes) $\uparrow$ | 违例率 (Class) $\downarrow$ | 无效率 (Invalid) $\downarrow$ |
|------|-----------------------------------|-----------------------------|-------------------------------|
| Unconditional | $0.70 \pm 0.03$ | $0.23 \pm 0.03$ | $0.07 \pm 0.02$ |
| Prompted "not" | $0.79 \pm 0.03$ | $0.10 \pm 0.02$ | $0.11 \pm 0.02$ |
| Negative CFG (logit-space) | $0.81 \pm 0.02$ | $0.06 \pm 0.01$ | $0.13 \pm 0.02$ |
| **not gate (prob-space, 本文)** | **$0.79 \pm 0.03$** | **$0.08 \pm 0.02$** | **$0.14 \pm 0.02$** |

### 消融实验
在文本生成（Cognac 开发集，每提示 1000 样本）上验证在线类别后验的多分类准确率与不同对比提示组合的 ROC AUC：

| 实验配置 / 任务 | 类别分布 | 关键指标 | 说明 |
|----------------|----------|----------|------|
| Cognac ID 76 (`alcohol`) | wine 57%, brandy 18%, tequila 26% | 99.0% Acc | 仅凭在线后验 argmax 即可精准识别最终子主题 |
| Cognac ID 276 (`beverage`) | wine 55%, beer 28%, liqueur 17% | 95.1% Acc | 跨三类饮料保持 >95% 分类准确率 |
| Cognac ID 353 (`liquor`) | gin 65%, brandy 23%, rum 12% | 95.2% Acc | 类别不平衡下依然稳定 |
| Cognac ID 418 (`domestic animal`) | cat 16%, dog 84% | 95.6% Acc | 二分类高频/低频子主题均准确 |
| 提示组合：Negative vs Positive | 违例 vs 合规样本二分类 | 0.94 ROC AUC | 显著优于 Negative vs Neutral 与 Neutral vs Positive（$p=0.05$） |

### 关键发现
- **类别不平衡下的单一超参优势最突出**：在抗体序列中，静态 Negative CFG 若按多数类校准，迁移到少数类时 FPD 从 0.007 恶化到 0.326；若按少数类校准，多数类违例率仍高达 0.186。本文的动态 `not` 门凭借先验加权初始化，用同一组超参在多数类与少数类上同时达到最低 FPD（0.074 / 0.010）与低违例率（0.010 / 0.016）。
- **MNIST 图像上 Pareto 前沿全面占优**：在 MNIST `not(0)`、`not(1)`、`not(2)` 实验中，动态 `not` 门在 FID 与违例率的 Pareto 曲线上一致优于静态负向 CFG（固定 $\tau=0.01$ 时对 $\tau \le 0.05$ 不敏感），且引导尺度在早期像素生成阶段最高、随后近似指数衰减，说明早期离散词元已基本决定类别。
- **掩码与均匀扩散的后验演化节奏不同**：掩码扩散一旦去掩码便不可改写，因此类别后验和 OvR AUC 上升更早、更陡峭；均匀扩散允许后续覆盖修正词元，类别承诺推迟，后验上升更晚。在抗体任务上仅需少量词元翻转即可达到接近 1.0 的 AUC。
- **理论与实践的采样器权衡**：在解析可解的合成数据上，只有使用祖先转移核才能使在线后验与贝叶斯真值完全重合（KL 散度在所有三种逻辑门下均收敛至 0）；但在 MNIST 与 OAS 真实神经网络上，DFM 采样器轨迹更平滑，实际后验估计反而更稳定。

## 亮点与洞察
- **离散空间独有的词元级可解释性**：在连续扩散中后验变化分散在连续噪声向量里难以解读，而离散扩散每步只改写少量词元，使得 $\Delta\log p_c$ 天然成为词元级归因工具，能在生成完成前就定位“决定语义走向的关键词”（如 `cheddar` $+2.4$、`yogurt` $-6.8$）。
- **揭示离散与连续 CFG 的隐蔽分歧**：文章从卷积与乘法不可交换的本质出发，明确指出离散 logit-CFG 采样的是锐化后的**数据分布**，而连续 score-CFG 对应锐化后的**边缘分布**（离散对应物应为速率矩阵相加）。这一洞见对所有离散扩散引导方法具有基础校正价值。
- **无需重训的跨模态负向控制**：在无法用文本提示“禁止某概念”的生物序列与离散图像模态中，动态 `not` 门仅需已有条件/无条件模型即可按先验比例自适应避开指定类别，且可直接迁移到 DNA 调控元件设计、分子骨架避让或离散音频生成等受限生成场景。

## 局限与展望
- **事后更新而非事前预防**：作者明确指出，在线后验只有在状态发生转移（词元已被去掩码）之后才更新；对 `not` 门而言，如果某个强类别决定词已经生成，后验只能事后补救而无法在翻转前提前重塑转移概率，未来值得探索前瞻式（anticipatory）后验引导。
- **与 DLM 高级解码策略的交互尚待系统研究**：正文与附录尚未深入剖析置信度去掩码（confidence unmasking）、块解码（block decoding）和重掩码（remasking）对后验校准与逻辑门效果的具体影响。
- **超参数开销与低噪声区 OOD 饱和**：动态 `not` 门相比静态负向 CFG 多出 $\tau$、$\delta$（文本模态敏感）和 $s_0$ 三个超参（在文本任务上作者也坦承工程上静态负向 CFG 更省调参）；此外，在去噪后半程各条件边缘高度分离，非目标类别条件模型处于 OOD 状态，导致后验区分度在半程后趋于饱和。

## 相关工作与启发
- **vs Koulischer et al. (2025a) / Skreta et al. (2025) / Alesiani et al. (2026)（连续扩散后验与逻辑组合）**：他们都在连续分数函数上推导动态负向引导或 `and`/`or`/`not` 组合，本文首次将整套框架完整迁移到离散 CTMC 速率函数，揭示了离散逐词元翻转带来的可解释优势，并指出了祖先核与 DFM 核在历史独立性上的差异。
- **vs Schiff et al. (2025) / Nisonoff et al. (2025)（离散扩散 CFG）**：既有工作通过叠加条件与无条件 logits 实现离散引导，本文证明这种做法对应数据分布级乘法混合而非边缘级混合，并在负向控制与严重类别不平衡场景下用后验加权的动态 `not` 门显著超越静态 logit-CFG。
- **vs Lipman et al. (2023) / Gat et al. (2024)（流匹配与离散流匹配）**：流匹配通过数据点级条件速率按后验加权得到全局速率，本文证明 `or` 门正是将这一“条件到全局”原则从单样本级自然推广到任意类别划分。

## 评分
- 新颖性: ⭐⭐⭐⭐☆ 首次将在线类别后验与 `and`/`or`/`not` 逻辑算子系统引入离散扩散，并敏锐指出连续与离散 CFG 的混合层级分歧。
- 实验充分度: ⭐⭐⭐⭐☆ 覆盖解析合成、MNIST、LLaDA-8B 文本与 50M 抗体序列四类模态及双噪声机制，但图像实验仍停留在 MNIST 规模且缺乏更复杂文本逻辑组合评测。
- 写作质量: ⭐⭐⭐⭐⭐ 理论推导严谨清晰，直觉解释与图表配合极佳，对方法局限和工程取舍坦诚克制。
- 价值: ⭐⭐⭐⭐☆ 为离散扩散的可控生成与可解释分析提供了统一、免训练的理论与算法底座，在生物序列等非文本离散模态中实用价值突出。

<!-- RELATED:START -->

<div class="related-papers" markdown="1">

## 相关论文

- [\[ICLR 2027\] Learned Relay Representations for Forward-Thinking Discrete Diffusion Models](learned_relay_representations_for_forward-thinking_discrete_diffusion_models.md)
- [\[ICLR 2027\] Clock Diffusion: Efficient Semi-Autoregressive Continuous Diffusion Language Models](clock_diffusion_efficient_semi-autoregressive_continuous_diffusion_language_mode.md)
- [\[ICLR 2027\] On Trajectory-Aware Training for Masked Diffusion Language Models](on_trajectory-aware_training_for_masked_diffusion_language_models.md)
- [\[ICLR 2026\] Unveiling the Potential of Diffusion Large Language Model in Controllable Generation](../../ICLR2026/llm_nlp/unveiling_the_potential_of_diffusion_large_language_model_in_controllable_genera.md)
- [\[ICLR 2027\] Fine-Tuning Diffusion Language Models with Context Selection and Target Weighting](fine-tuning_diffusion_language_models_with_context_selection_and_target_weightin.md)

</div>

<!-- RELATED:END -->
