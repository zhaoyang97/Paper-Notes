---
title: >-
  [论文解读] Classification with Abstention under Class-Conditional Error Constraints: Minimax Rate and Algorithm
description: >-
  [ICLR 2027][学习理论][拒识分类] 本文在有限假设类与无分布假设设定下，研究了同时约束两类条件误差并最小化拒识概率的二分类问题，刻画了超额拒识风险的 $\tilde{\Theta}(\sqrt{d_{\mathcal{H}}/n})$ 极小极大速率，并提出基于加法/乘法代理损失与单次投影随机原始对偶算法的可计算训练框架，在 6 个真实与合成数据集上显著降低了拒识率。
tags:
  - "ICLR 2027"
  - "学习理论"
  - "拒识分类"
  - "类条件误差约束"
  - "极小极大速率"
  - "代理损失"
  - "原始对偶优化"
---

[![在线阅读](https://img.shields.io/badge/%E5%9C%A8%E7%BA%BF%E9%98%85%E8%AF%BB-papernotes.org-1f6feb?style=flat-square&logo=readthedocs&logoColor=white)](https://papernotes.org/ICLR2027/learning_theory/classification_with_abstention_under_class-conditional_error_constraints_minimax/)  
📖 在 [papernotes.org](https://papernotes.org/ICLR2027/learning_theory/classification_with_abstention_under_class-conditional_error_constraints_minimax/) 阅读本文：支持目录导航、公式/图表渲染与全站搜索。

# Classification with Abstention under Class-Conditional Error Constraints: Minimax Rate and Algorithm

**会议**: ICLR 2027  
**arXiv**: [2609.22632](https://arxiv.org/abs/2609.22632)  
**OpenReview**: [https://openreview.net/forum?id=sRFfu07zKr](https://openreview.net/forum?id=sRFfu07zKr)  
**领域**: 学习理论  
**关键词**: 拒识分类, 类条件误差约束, 极小极大速率, 代理损失, 原始对偶优化  
**网页版**: [https://papernotes.org/ICLR2027/learning_theory/classification_with_abstention_under_class-conditional_error_constraints_minimax/](https://papernotes.org/ICLR2027/learning_theory/classification_with_abstention_under_class-conditional_error_constraints_minimax/)  

## 一句话总结
本文在有限假设类与无分布假设设定下，研究了同时约束两类条件误差并最小化拒识概率的二分类问题，刻画了超额拒识风险的 $\tilde{\Theta}(\sqrt{d_{\mathcal{H}}/n})$ 极小极大速率，并提出基于加法/乘法代理损失与单次投影随机原始对偶算法的可计算训练框架，在 6 个真实与合成数据集上显著降低了拒识率。

## 研究背景与动机
在医疗诊断、金融反欺诈等高风险二分类场景中，错误分类的代价往往极大，且两类错误（漏检与误报）的后果高度不对称。当模型面对证据不足的样本时，选择弃权（abstention / rejection）并转交专家复核，比强行给出不可靠预测更安全；但弃权比例过高又会削弱系统的实用价值。传统的代价敏感拒识框架（如 Chow 模型）通过单一标量惩罚项权衡整体错分率与拒识率，无法对两类条件误差分别给出硬性上限；而经典的 Neyman–Pearson 分类虽能控制一类误差并优化另一类，但在不引入拒识的情况下，两类误差存在天然权衡，往往无法同时被压到给定的低阈值 $\alpha_0, \alpha_1$ 以下。

为了同时满足两类条件误差约束，Lei (2014) 提出了以最小化模糊区域（ambiguous region）概率为目标的带约束拒识框架，并在平滑性与边界条件下给出了基于非参数条件概率估计的插件（plug-in）方法。然而，该路线有两个核心短板：在统计理论上，它依赖分布正则性假设且面向无限制的全局最优区域，尚未刻画在给定假设类 $\mathcal{H}$ 上无分布假设（distribution-free）的有限样本极小极大速率；在算法实现上，非参数密度/条件概率估计在高维特征空间中容易失效，且难以直接与现代神经网络等参数化模型结合。

面对这两重瓶颈，本文从有限假设类的统计复杂度与可微代理优化两个维度同时切入：在理论侧通过带松弛的经验约束最小化、随机化校准以及基于 Packing 的信息论下界，给出 0-1 损失下的紧致速率；在实践侧用得分函数与两类光滑代理损失替代不连续指示函数，并借助单次投影随机原始对偶法实现端到端训练。**核心 idea：将双边类条件误差约束下的拒识分类形式化为两类候选区域交集概率的约束最小化问题，先在无分布假设下建立 $\tilde{\Theta}(\sqrt{d_{\mathcal{H}}/n})$ 的极小极大理论基准，再提出加法与乘法两种代理模糊损失配合随机原始对偶算法，使深度模型也能在逼近误差约束的同时大幅压低拒识率。**

## 方法详解

### 整体框架
给定二分类数据分布 $P$、两类误差阈值 $\alpha_0, \alpha_1 \in (0,1)$ 和假设类 $\mathcal{H}$，方法维护一对类别专属决策规则 $(h_0, h_1)$，分别划定类别 0 与类别 1 的候选区域 $C_0(h_0)$ 和 $C_1(h_1)$。若样本只落入 $C_0$ 则判为 0，只落入 $C_1$ 则判为 1，同时落入两者的交集 $C_0 \cap C_1$ 时模型弃权（两区域之外的样本按约定归入类别 0，不额外增加拒识）。由此，每类的条件误差 $R_j(h_j) = P_j(h_j(X)=0)$ 只需被控制在 $\alpha_j$ 以内，而优化目标则是最小化交集的边际概率即模糊风险 $R_{\mathrm{amb}}(h_0, h_1) = P_X(h_0(X)=1, h_1(X)=1)$。全流程从 0-1 损失的统计极小极大分析出发，过渡到基于实值打分函数 $f_0, f_1 \in \mathcal{F}$ 的代理风险约束问题，最终通过单次投影随机原始对偶算法求解参数化模型（线性模型或 MLP）。

```mermaid
%%{init: {'flowchart': {'rankSpacing': 24, 'nodeSpacing': 28, 'padding': 6, 'wrappingWidth': 400}}}%%
flowchart TD
    A["标注样本 S^n 与阈值 (alpha_0, alpha_1)"] --> B["经验约束求解与随机化校准<br/>0-1 损失下的极小极大速率分析"]
    B --> C["加法与乘法代理模糊损失<br/>将指示函数替换为 Lipschitz 代理损失"]
    C --> D["单次投影随机原始对偶优化<br/>拉格朗日梯度下降-上升 + 末端投影"]
    D --> E["输出得分函数 (f_0, f_1) 与拒识区域"]
```

### 关键设计

**1. 经验约束求解与随机化校准：在不违背硬约束的前提下达到极小极大最优速率**

在 0-1 损失下，直接要求经验误差严格满足 $\widehat{R}_j(h_j) \le \alpha_j$ 会导致总体最优解 $(h_0^*, h_1^*)$ 因抽样波动而落出经验可行域；作者甚至通过反例（Proposition 1）证明，对确定性学习器而言，即使已知真实分布，只要强行要求严格不等式 $R_j(h_j) < \alpha_j$，就可能迫使所有可行解的超额模糊风险飙升至 1。因此，算法在经验约束中引入与类样本量 $n_j$ 和 VC 维 $d_{\mathcal{H}}$ 相关的松弛量 $\epsilon_j(n_j, \delta)/2$，最小化经验模糊风险 $\widehat{R}_{\mathrm{amb}}$。由此在类样本非空事件 $\mathcal{E}_n$ 下，以高概率同时保证真实类误差不超过 $\alpha_j + \epsilon_j(n_j, \delta)$，且超额模糊风险达到 $O(\sqrt{(d_{\mathcal{H}}\log(en)+\log(1/\delta))/n})$（Theorem 1）。

为了在不损失速率的前提下彻底消除约束松弛，作者进一步构造了随机化学习器：以概率 $q_j = \alpha_j / (\alpha_j + \epsilon_j(n_j, \delta))$ 保留经验解 $\widehat{h}_j$，以 $1-q_j$ 的概率退化为恒输出 1 的全接受分类器 $\mathbf{1}$（由于 $\mathbf{1}$ 的类条件误差为 0，它会把期望误差精确拉回 $\alpha_j$ 以内，代价只是额外增加 $(1-q_0)+(1-q_1)$ 的拒识概率）。Theorem 2 证明该随机化规则严格满足期望误差约束 $\overline{R}_j \le \alpha_j$，同时维持 $\tilde{O}(\sqrt{d_{\mathcal{H}}/n})$ 的超额模糊风险。与之呼应，Theorem 3 利用 Gilbert–Varshamov 编码在 $2m+2$ 个被打散的点上构造含微小质量扰动 $\gamma \sim \sqrt{d_{\mathcal{H}}/n}$ 的成对分布族，证明即便允许随机化和同阶约束松弛，任何学习器的超额模糊风险下界仍为 $\Omega(\sqrt{d_{\mathcal{H}}/n})$，从而将极小极大速率锁死在对数因子以内。

**2. 加法与乘法代理模糊损失：将不可微组合优化转化为兼容神经网络的连续问题**

0-1 指示函数不连续且难以梯度优化，为此论文引入有界实值打分函数类 $\mathcal{F}$ 与单调不减、满足 $\phi(0)=1$ 且 $L_\phi$-Lipschitz 的代理损失 $\phi$（如 hinge、squared hinge、logistic 损失）。两类条件误差的代理风险定义为 $R_{\phi,j}(f_j) = \mathbb{E}_{P_j}[\phi(-f_j(X))]$，天然构成真实 0-1 类误差的上界；而针对“两分类器同时接受样本”的模糊事件，作者提出加法与乘法两种逐点代理模糊损失：

$$\ell_{\mathrm{amb},\phi}^{\mathrm{add}}(f_0, f_1; x) := \left[\phi(f_0(x)) + \phi(f_1(x)) - 1\right]_+, \qquad \ell_{\mathrm{amb},\phi}^{\mathrm{prod}}(f_0, f_1; x) := \phi(f_0(x))\phi(f_1(x))$$

两者同样严格上界于 0-1 模糊损失，但几何性质各有侧重：加法形式在 $\phi$ 为凸且模型参数化为凸时保持整体凸性，便于提供全局优化保证，但当其中一个分类器给出极大正分数而另一个给出负分数时，它仍可能施加较大惩罚；乘法形式则在任意一个分数为负时迅速压低惩罚，与“仅当两者同时为正才拒识”的真实模糊事件高度对齐，只是通常非凸。在统计层面，只要 $\mathcal{F}$ 的 Rademacher 复杂度满足 $O(B_{\mathcal{F}}/\sqrt{m})$，作者借助向量收缩不等式证明两种经验代理学习器在引入松弛 $\epsilon_\phi(n_j, \delta)$ 后，均满足 $O(1/\sqrt{n})$ 阶的真实类误差约束与超额代理模糊风险上界（Theorem 4）。

**3. 单次投影随机原始对偶优化：高效求解参数化约束问题并兼顾收敛复杂度**

将模型参数记为 $\theta = (\theta_0, \theta_1)$ 后，作者把两个经验代理误差约束合并为单一约束函数 $g(\theta_0, \theta_1) := \max\{\widehat{R}_{\phi,0}(f_{\theta_0}) - \alpha_0 - \epsilon_0,\ \widehat{R}_{\phi,1}(f_{\theta_1}) - \alpha_1 - \epsilon_1\} \le 0$，随后采用 Mahdavi et al. (2012) 的单次投影随机原始对偶算法求解对应的拉格朗日鞍点问题 $\min_{\theta}\max_{\lambda \ge 0} \{\widehat{R}_{\mathrm{amb},\phi}^\diamond + \lambda g(\theta)\}$。

算法在 $T$ 轮迭代中每步随机采样一个样本计算代理模糊损失的次梯度，同时结合约束次梯度执行带单位球裁剪的原始参数下降与带阻尼项 $(1-\mu\eta)$ 的对偶乘子上升；全部迭代结束后，仅对平均迭代点 $\frac{1}{T}\sum_{t=0}^{T-1}\theta^t$ 执行一次向可行集 $\{g(\theta)\le 0\}$ 的 $\ell_2$ 投影。这种设计避免了每步投影的高昂开销。Theorem 5 进一步表明，在凸设定下（加法损失），优化误差以 $O(1/\sqrt{T})$ 收敛；当迭代次数 $T = \Omega(1/(\epsilon_{\mathrm{amb},\phi}^{\mathrm{add}}(n,\delta))^2)$ 时，即可在保持可行性的同时将优化误差压低至与统计误差同阶。

### 损失函数 / 训练策略
实验中使用 hinge 损失与 squared hinge 损失作为基础代理函数 $\phi$，分别搭配加法（additive）与乘法（product）代理模糊目标，通过 Algorithm 1 训练线性模型与三层多层感知机（MLP）。所有真实与合成数据集均采用分层划分（通常 70% 训练 / 30% 测试），特征使用训练集统计量标准化，目标类条件误差阈值统一设为 $\alpha_0 = \alpha_1 = 0.05$，每组实验独立重复 10 次报告均值与标准差。

## 实验关键数据

### 主实验
论文在 5 个真实数据集（Vertebral Column、MAGIC Gamma Telescope、BCI Competition IV Dataset 2b Subject 4、Phoneme、Sensorless Drive Diagnosis 第 6 vs 9 类）以及 1 个 10 维合成高斯数据集上，与 Lei (2014) 的非参数插件方法对比（目标 $\alpha_0 = \alpha_1 = 0.05$，10 次运行均值 $\pm$ 标准差，下表汇总各数据集上的代表性配置）：

| 数据集 | 方法 | $R_0$ | $R_1$ | 模糊风险 $R_{\mathrm{amb}}$ |
|--------|------|-------|-------|-----------------------------|
| Vertebral Column | Lei (2014) | 0.0333±0.0351 | 0.0524±0.0290 | 0.3505±0.1152 |
| Vertebral Column | MLP, hinge, additive | 0.0400±0.0344 | 0.0524±0.0375 | 0.3086±0.1153 |
| Vertebral Column | MLP, hinge, product | 0.0467±0.0358 | 0.0540±0.0383 | **0.2591±0.1029** |
| MAGIC Gamma | Lei (2014) | 0.0501±0.0046 | 0.0485±0.0064 | 0.5966±0.0197 |
| MAGIC Gamma | MLP, hinge, additive | 0.0316±0.0204 | 0.0520±0.0232 | 0.5107±0.0889 |
| MAGIC Gamma | MLP, hinge, product | 0.0418±0.0091 | 0.0493±0.0092 | **0.4332±0.0263** |
| Phoneme | Lei (2014) | 0.0531±0.0122 | 0.0540±0.0069 | 0.5606±0.0257 |
| Phoneme | MLP, hinge, additive | 0.0387±0.0308 | 0.0462±0.0170 | 0.5292±0.0607 |
| Phoneme | MLP, hinge, product | 0.0551±0.0204 | 0.0479±0.0151 | **0.4482±0.0341** |
| Sensorless Drive | Lei (2014) | 0.0538±0.0093 | 0.0505±0.0059 | 0.2833±0.1541 |
| Sensorless Drive | MLP, hinge, additive | 0.0441±0.0203 | 0.0527±0.0127 | 0.0644±0.0527 |
| Sensorless Drive | MLP, hinge, product | 0.0437±0.0154 | 0.0543±0.0116 | **0.0166±0.0123** |

### 消融实验
在 BCI Competition IV Dataset 2b（Subject 4）与 10 维合成高斯数据集上，作者进一步对比了模型结构（Linear vs MLP）、基础代理损失（hinge vs squared hinge）以及模糊代理形式（additive vs product）的影响：

| 数据集 | 配置 | $R_0$ | $R_1$ | 模糊风险 $R_{\mathrm{amb}}$ | 说明 |
|--------|------|-------|-------|-----------------------------|------|
| BCI IV 2b (S4) | Lei (2014) | 0.0351±0.0361 | 0.0252±0.0163 | 0.2293±0.4065 | 非参数插件基线，方差极大 |
| BCI IV 2b (S4) | Linear, hinge, product | 0.0505±0.0279 | 0.0450±0.0147 | 0.0077±0.0090 | 线性模型即可将拒识率压至 0.77% |
| BCI IV 2b (S4) | Linear, hinge, additive | 0.0459±0.0242 | 0.0450±0.0147 | 0.0117±0.0098 | 两类误差均低于 0.05 |
| BCI IV 2b (S4) | MLP, hinge, additive | 0.0523±0.0268 | 0.0495±0.0196 | **0.0050±0.0113** | 最低模糊风险 |
| BCI IV 2b (S4) | MLP, hinge, product | 0.0658±0.0321 | 0.0396±0.0114 | 0.0072±0.0085 | $R_0$ 略高于目标阈值 |
| BCI IV 2b (S4) | MLP, sq. hinge, product | 0.0459±0.0270 | 0.0423±0.0113 | 0.0158±0.0133 | squared hinge 约束更稳健 |
| 10D Gaussian | Lei (2014) | 0.0485±0.0051 | 0.0510±0.0104 | 0.6038±0.0207 | 10 维下插件法拒识率超过 60% |
| 10D Gaussian | MLP, hinge, additive | 0.0473±0.0173 | 0.0490±0.0195 | 0.5056±0.0921 | 两类误差严格达标，拒识降约 10% |
| 10D Gaussian | MLP, hinge, product | 0.0611±0.0092 | 0.0519±0.0103 | **0.4089±0.0392** | 拒识最低但 $R_0$ 偏高 |
| 10D Gaussian | MLP, sq. hinge, product | 0.0512±0.0109 | 0.0479±0.0098 | 0.4415±0.0441 | 在约束与拒识间取得较好折中 |
| 10D Gaussian | MLP, sq. hinge, additive | 0.0655±0.0193 | 0.0496±0.0174 | 0.4565±0.0754 | $R_0$ 略超阈值 |

### 关键发现
- **乘法代理形式在降低拒识率上整体领先**：在 6 个数据集中的绝大多数场景下，product 形式比 additive 形式取得更低的 $R_{\mathrm{amb}}$（例如 MAGIC Gamma 从 0.5107 降至 0.4332，Sensorless Drive 从 0.0644 降至 0.0166），印证了“当至少一个打分为负时减弱惩罚”更贴合真实模糊事件。
- **加法代理形式在误差控制上往往更保守**：在 Phoneme 与 10D Gaussian 上，additive + hinge 的两类测试误差均严格低于 0.05，而 product + hinge 虽拒识率更低，但 $R_0$ 偶尔会小幅超过 0.05（如 0.0551 和 0.0611）。
- **高维特征下相对非参数插件方法优势悬殊**：在 48 维的 Sensorless Drive 上，Lei (2014) 的拒识率高达 0.2833，而本文 MLP + product 降至 0.0166；在 10 维高斯数据上拒识率也从 0.6038 降至 0.4089–0.5056，说明直接端到端优化判别边界远比先做高维非参数概率估计更有效。

## 亮点与洞察
- **极小极大下界的“模糊度-汉明距离”归约非常漂亮**：作者没有只给一般性的上界，而是在 $2m+2$ 个打散点上把两类条件概率向相反方向做 $\gamma \sim \sqrt{d_{\mathcal{H}}/n}$ 的微小扰动，巧妙利用类条件约束迫使任何辨识错误直接转化为两区域重叠，从而把统计不可区分性干净地翻译为 $\Omega(\sqrt{d_{\mathcal{H}}/n})$ 的超额拒识风险。
- **同时给出“确定性松弛不可避免”与“随机化零松弛”的完整图景**：Proposition 1 阐明了确定性学习器无法消除约束松弛的根本原因，Theorem 2 随即用与常值分类器 $\mathbf{1}$ 混合的极简随机化方案精准补齐零松弛版本，且完全不破坏最优收敛速率。
- **双代理损失设计揭示了凸性与对齐度的真实权衡**：加法形式保留了凸优化与理论计算复杂度保证，乘法形式则更贴近逻辑与（AND）语义的拒识事件；这种“凸上界 vs 非凸紧代理”的对比思路很容易迁移到其他多约束集合交集/区域控制问题中。

## 局限与展望
- **理论与实践之间仍存在两道缝隙**：作者明确指出，目前 Theorem 5 的计算复杂度保证仅适用于凸参数化与加法代理损失，尚未覆盖实验中表现最好的非凸 MLP 与乘法代理损失；同时，Theorem 4 控制的是“超额代理模糊风险”而非原始 0-1 损失下的超额模糊风险，代理一致性（calibration / excess risk transfer）仍有待建立。
- **仅限于二分类且实验规模与基线相对单一**：当前框架仅针对二分类场景，未推广到多分类或带成本矩阵的拒识；实验主要围绕中小规模表格/信号数据，且仅与 Lei (2014) 单一基线对比，未纳入 SelectiveNet 或现代基于置信度校准的深度学习拒识方法进行横向对照。
- **后续改进方向**：可进一步研究乘法代理损失在非凸设定下的驻点收敛性、推导代理模糊风险到 0-1 模糊风险的定量转换不等式，并将类条件误差约束扩展至多类拒识与高维视觉/文本深度模型。

## 相关工作与启发
- **vs Lei (2014)**：两者研究同一“双类条件误差约束下最小化模糊区域”的问题，但 Lei (2014) 依赖分布平滑性/边界假设并用非参数插件法逼近无约束全局最优区域；本文在无分布假设下给出有限假设类的 $\tilde{\Theta}(\sqrt{d_{\mathcal{H}}/n})$ 极小极大速率，并提供适配神经网络的代理损失与原始对偶训练算法，在高维数据上拒识率显著更低。
- **vs 代价敏感拒识（Chow, 1970; Bartlett & Wegkamp, 2008; Yuan & Wegkamp, 2010）**：经典拒识方法给弃权赋予固定惩罚成本并最小化总体加权风险，无法对两类条件误差分别提供硬性约束，也缺乏匹配的极小极大下界；本文直接以类条件误差为显式约束，更适合类别极度不平衡或双边风险均须严控的高风险决策。
- **vs Neyman–Pearson 分类（Rigollet & Tong, 2011; Tong, 2013; Kalan & Kpotufe, 2024）**：NP 分类仅控制一类误差并最小化另一类误差，不引入拒识选项；本文相当于将 NP 框架推广到双边约束，并以“最小化拒识概率”作为同时满足两类误差上限的代价度量。

## 评分
- 新颖性: ⭐⭐⭐⭐☆ 首次在无分布假设下刻画了双边类条件误差约束拒识分类的极小极大速率，并配套提出加法/乘法代理损失与可计算算法。
- 实验充分度: ⭐⭐⭐☆☆ 覆盖 6 个真实与合成数据集并对比了模型与代理形式，但基线仅含 Lei (2014) 且缺少大规模深度学习任务。
- 写作质量: ⭐⭐⭐⭐☆ 问题定义、定理陈述、直觉图示与附录证明结构清晰严谨，从 0-1 理论到代理优化的过渡自然。
- 价值: ⭐⭐⭐⭐☆ 为高风险场景下的受约束拒识分类提供了扎实的统计基准与可直接落地的神经网络训练框架。

<!-- RELATED:START -->

<div class="related-papers" markdown="1">

## 相关论文

- [\[ICLR 2027\] Tight Mistake–Abstention Tradeoffs for Sequential Prediction under Adversarial Injections](tight_mistakeabstention_tradeoffs_for_sequential_prediction_under_adversarial_in.md)
- [\[ICLR 2027\] Consistent Learning-to-Defer with Expert-Conditional Advice](consistent_learning-to-defer_with_expert-conditional_advice.md)
- [\[ICLR 2027\] Factorized AdaBoost.MH Achieves the Same Convergence Rate as AdaBoost.MH](factorized_adaboostmh_achieves_the_same_convergence_rate_as_adaboostmh.md)
- [\[ICLR 2026\] Practical Estimation of the Optimal Classification Error with Soft Labels and Calibration](../../ICLR2026/learning_theory/practical_estimation_of_the_optimal_classification_error_with_soft_labels_and_ca.md)
- [\[ICLR 2027\] Bandits with Multiple Optimal Arms: Minimax Regret and Non-Adaptivity](bandits_with_multiple_optimal_arms_minimax_regret_and_non-adaptivity.md)

</div>

<!-- RELATED:END -->
