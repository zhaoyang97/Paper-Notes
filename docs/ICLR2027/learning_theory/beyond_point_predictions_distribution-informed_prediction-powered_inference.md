---
title: >-
  [论文解读] Beyond Point Predictions: Distribution-Informed Prediction-Powered Inference
description: >-
  [ICLR 2027][学习理论][预测驱动推断] 本文提出分布感知的预测驱动推断框架 DiPPI，通过将预测系统输出的完整预测分布（而非单一均值或众数点预测）编码为低维特征，结合三折交叉拟合与矩阵校准来估计条件得分函数，在保证渐近无偏与正学习（不劣于纯标注估计）的前提下，进一步缩小估计方差与置信区间宽度。
tags:
  - "ICLR 2027"
  - "学习理论"
  - "预测驱动推断"
  - "预测分布"
  - "估计方程"
  - "矩阵校准"
  - "交叉拟合"
---

[![在线阅读](https://img.shields.io/badge/%E5%9C%A8%E7%BA%BF%E9%98%85%E8%AF%BB-papernotes.org-1f6feb?style=flat-square&logo=readthedocs&logoColor=white)](https://papernotes.org/ICLR2027/learning_theory/beyond_point_predictions_distribution-informed_prediction-powered_inference/)  
📖 在 [papernotes.org](https://papernotes.org/ICLR2027/learning_theory/beyond_point_predictions_distribution-informed_prediction-powered_inference/) 阅读本文：支持目录导航、公式/图表渲染与全站搜索。

# Beyond Point Predictions: Distribution-Informed Prediction-Powered Inference

**会议**: ICLR 2027  
**arXiv**: [2609.32006](https://arxiv.org/abs/2609.32006)  
**OpenReview**: [https://openreview.net/forum?id=vRGJ2l85DH](https://openreview.net/forum?id=vRGJ2l85DH)  
**领域**: 学习理论  
**关键词**: 预测驱动推断, 预测分布, 估计方程, 矩阵校准, 交叉拟合  
**网页版**: [https://papernotes.org/ICLR2027/learning_theory/beyond_point_predictions_distribution-informed_prediction-powered_inference/](https://papernotes.org/ICLR2027/learning_theory/beyond_point_predictions_distribution-informed_prediction-powered_inference/)  

## 一句话总结
本文提出分布感知的预测驱动推断框架 DiPPI，通过将预测系统输出的完整预测分布（而非单一均值或众数点预测）编码为低维特征，结合三折交叉拟合与矩阵校准来估计条件得分函数，在保证渐近无偏与正学习（不劣于纯标注估计）的前提下，进一步缩小估计方差与置信区间宽度。

## 研究背景与动机
在科学研究与社会经济分析中，获取高质量的真实响应标签往往成本高昂，因此实际数据常呈现「少量标注样本 + 大量无标注样本」的结构。借助预训练机器学习模型或大语言模型（LLM）对无标注样本进行预测，可以在不直接将预测值当真值（否则会引入偏差并破坏置信区间覆盖率）的前提下提升统计推断效率。预测驱动推断（Prediction-Powered Inference, PPI）及其后续改进方法（如 PPI++ 的功率调优、RePPI 的条件估计函数重校准）通过利用标注样本估计预测偏差的校正项，在预测模型本身有偏时依然能给出总体参数的有效置信区间。

然而，现有 PPI 类方法几乎都只利用预测系统给出的**点预测**（如预测均值或众数类别）作为辅助信息。事实上，现代预测系统（包括输出 token/评分概率分布的 LLM 和输出类别概率向量的分类器）天然能够为每个样本提供完整的**预测分布**。把整个分布压缩成单一标量点预测，会丢弃方差、偏度、尾部概率和类别概率结构等分布形态特征。当这些高阶分布信息能够反映条件响应的差异、预测误差的异质性不确定度，或在多项逻辑回归等非线性得分函数中直接影响估计方程时，仅依赖点预测的方法（即使像 RePPI 一样在点预测条件下做到最优重校准）依然会损失本可获取的统计效率。

本文的切入角度是直接在一般估计方程（estimating equations）框架下，把辅助信息从「点预测」推广到「预测分布本身」，并严格刻画何时以及为何分布信息能带来超越 RePPI 的效率增益。**核心 idea：将预测分布映射为有限维分布特征向量，在三折交叉拟合框架下学习条件估计函数并施加最优矩阵校准（matrix calibration），构造出既满足渐近正态与有效 Wald 区间、又在函数误设时仍严格不劣于纯标注估计、在一致估计时达到该信息集下渐近最优方差的 DiPPI 估计量。**

## 方法详解

### 整体框架
DiPPI 面向由一般估计方程 $\mathbb{E}[U_{\theta^\star}(X, Y)] = 0$ 定义的总体参数 $\theta^\star \in \mathbb{R}^d$。输入为独立同分布的标注样本 $\mathcal{D}_L = \{(X_i, Y_i, Q_i)\}_{i=1}^n$ 与无标注样本 $\mathcal{D}_U = \{(X_j, Q_j)\}_{j=n+1}^{n+N}$，其中 $Q_i = \mathcal{A}(X_i, Z_i)$ 是固定预测系统利用协变量 $X$ 与额外信息 $Z$（如文本评论、检索记录）生成的预测分布，不要求 $Q$ 校准或等于真实条件分布。

整个流程分为四个衔接的环节：首先将抽象的预测分布 $Q$ 转化为有限维特征表示 $\Phi(Q)$；随后将标注样本划分为三折，在每一折循环中，利用另两折分别计算初始参数估计和拟合条件得分预测器 $\widehat{\mu}(X, Q)$；接着在当前目标折上通过样本协方差估计最优校准矩阵 $\widehat{M}$ 对得分预测器做线性重校准；最后把校准后的修正项同时作用于当前标注折和全部无标注样本求解估计方程，将三折解按样本比例加权平均得到最终估计量 $\widehat{\theta}^{\mathrm{DiPPI}}$，并配合一致的夹心协方差估计构造渐近有效的 Wald 置信区间。

```mermaid
%%{init: {'flowchart': {'rankSpacing': 24, 'nodeSpacing': 28, 'padding': 6, 'wrappingWidth': 400, 'subGraphTitleMargin': {'top': 8, 'bottom': 16}}}}%%
flowchart TD
    IN["输入：标注样本 D_L 与<br/>无标注样本 D_U（含预测分布 Q）"] --> A["分布特征表示<br/>离散概率向量或连续矩/分位数"]
    A --> B["三折交叉拟合得分学习"]
    subgraph B["三折交叉拟合得分学习"]
        direction TB
        B1["折 A：纯标注求初始参数 θ_0"] --> B2["折 B：拟合条件得分 μ(X, Φ(Q))"]
    end
    B --> C["矩阵校准与估计方程求解<br/>在折 C 计算 M 并联合 D_U 求解 θ_k"]
    C -->|三折轮换并按比例加权| D["加权聚合 θ_DiPPI 与<br/>渐近协方差 / Wald 区间"]
```

### 关键设计

**1. 分布特征表示：把完整预测分布转化为可回归的有限维辅助信息**

直接把抽象概率测度 $Q \in \mathcal{P}(\mathcal{Y})$ 作为回归输入在计算和统计上都不可行，而只取均值或众数又会丢失信息。论文根据响应变量类型给出简洁的有限维表示 $\Phi(Q) \in \mathbb{R}^q$：对于有 $K$ 个取值的离散响应（如 1–25 评分或五分类树种），直接取 $K-1$ 维类别概率向量（实验中也直接输入完整概率向量）；对于连续响应，若可获得密度或分布函数可用基函数系数或函数主成分得分，若仅有采样或分布解析形式，则推荐用预测均值、标准差与若干分位数（论文仿真中采用均值、标准差及 $0.1, 0.25, 0.5, 0.75, 0.9$ 五个分位数）作为实用起点。

从理论上，论文利用全协方差公式证明：将 $Q$ 压缩为点预测 $\widehat{Y} = T(Q)$ 后，最小可达渐近协方差之差为半正定矩阵

$$\Sigma_T^\star - \Sigma_{h^\star} = \frac{1}{1+r} H_{\theta^\star}^{-1} \mathrm{Cov}\!\left\{h_{\theta^\star}^\star(X, Q) - h_{\theta^\star}^{\star, T}(X, \widehat{Y})\right\} H_{\theta^\star}^{-\top} \succeq 0,$$

其中 $r = \lim n/N$，$h_{\theta^\star}^\star(X, Q) = \mathbb{E}[U_{\theta^\star}(X, Y) \mid X, Q]$ 是给定 $(X, Q)$ 时的最优条件得分，$h_{\theta^\star}^{\star, T}(X, \widehat{Y})$ 是 RePPI 针对点预测的目标条件得分。由此精确界定了 DiPPI 超越 RePPI 的充要条件：只要预测分布的方差、偏度、尾部概率或类别概率在给定 $(X, \widehat{Y})$ 后仍包含关于估计得分的信息（即 $\mathbb{E}[U_{\theta^\star}(X, Y) \mid X, Q] \neq \mathbb{E}[U_{\theta^\star}(X, Y) \mid X, \widehat{Y}]$），保留分布特征就能带来严格的正效率增益。

**2. 三折交叉拟合得分学习：切断辅助模型估计与推断之间的过拟合耦合**

最优控制变量 $h_{\theta^\star}^\star(X, Q) = \mathbb{E}\{U_{\theta^\star}(X, Y) \mid X, \Phi(Q)\}$ 依赖未知真值 $\theta^\star$，且需要在标注样本上用灵活的机器学习模型（如线性回归、树模型、直方图梯度提升或神经网络）去拟合。如果在同一批标注数据上既估参数、又拟合条件得分、还做校准与推断，样本内过拟合会破坏估计方程的无偏性与渐近正态性。

为此，DiPPI 将标注样本划分为三折 $\mathcal{D}_1, \mathcal{D}_2, \mathcal{D}_3$ 并做三轮轮换：以第 1 轮为例，先在 $\mathcal{D}_2$ 上求解纯标注估计方程得到初始参数 $\widehat{\theta}_0^1$；再在 $\mathcal{D}_3$ 上以 $(X, \Phi(Q))$ 为输入拟合条件得分函数 $\widehat{\mu}^1(X, Q) \approx \mathbb{E}\{U_{\widehat{\theta}_0^1}(X, Y) \mid X, \Phi(Q)\}$（超参选择与调优均限制在该折内完成）；最后只在独立的 $\mathcal{D}_1$ 与无标注样本 $\mathcal{D}_U$ 上做校准和推断。这种三折拆分确保 $(\widehat{\theta}_0^k, \widehat{\mu}^k)$ 与当前推断折 $\mathcal{D}_k$ 及无标注样本完全独立，使后续的矩阵校准与大样本展开免受高维非参数回归过拟合的污染。

**3. 矩阵校准与估计方程求解：在任意预测器质量下保证「正学习」与最优方差**

即使采用交叉拟合，若在有限样本下拟合出的条件得分 $\widehat{\mu}^k(X, Q)$ 存在较大误差或模型误设，直接代入控制变量修正项反而可能增大估计方差（即「负学习」）。受最优控制变量与功率调优启发，DiPPI 在独立折 $\mathcal{D}_k$ 上计算一个 $d \times d$ 的最优线性校准矩阵，将修正项缩放为 $\widehat{h}^k(X, Q) = \widehat{M}^k \widehat{\mu}^k(X, Q)$：

$$\widehat{M}^k = \widehat{\mathrm{Cov}}_{\mathcal{D}_k}\!\left\{U_{\widehat{\theta}_0^k}(X, Y), \widehat{\mu}^k(X, Q)\right\} \widehat{\mathrm{Cov}}_{\mathcal{D}_k}\!\left\{\widehat{\mu}^k(X, Q)\right\}^{-1}.$$

随后联合当前折 $\mathcal{D}_k$ 与全部无标注样本 $\mathcal{D}_U$，求解经过样本比例因子 $(1+n/N)^{-1}$ 加权的 DiPPI 估计方程：

$$\frac{1}{|\mathcal{D}_k|} \sum_{i \in \mathcal{D}_k} \left[ U_\theta(X_i, Y_i) - \frac{1}{1+n/N} \widehat{M}^k \widehat{\mu}^k(X_i, Q_i) \right] + \frac{1}{N} \sum_{j=n+1}^{n+N} \frac{1}{1+n/N} \widehat{M}^k \widehat{\mu}^k(X_j, Q_j) = 0,$$

并将三折解按折大小权重 $\omega_k = |\mathcal{D}_k|/n$ 聚合为 $\widehat{\theta}^{\mathrm{DiPPI}} = \sum_{k=1}^3 \omega_k \widehat{\theta}^k$。定理 2 与推论 3 证明，由于 $\widehat{M}^k$ 自动完成了得分向 $\mu$ 空间的最优线性投影，即使 $\widehat{\mu}^k$ 收敛到一个错误指定的极限函数 $\mu(X, Q) \neq \mathbb{E}[U_{\theta^\star}(X, Y) \mid X, \Phi(Q)]$，其渐近协方差 $\Sigma_\mu^{\mathrm{DiPPI}}$ 仍严格不大于纯标注估计量 $\Sigma^{\mathrm{C}}$（满足正学习保证）；而一旦 $\widehat{\mu}^k$ 一致估计了真实条件得分，校准矩阵依概率收敛到单位阵 $I_d$，自动达到基于 $(X, \Phi(Q))$ 的最小渐近协方差。

**4. 加权聚合与一致协方差估计：构造渐近有效的 Wald 置信区间**

由于三折分别使用互不相交的标注样本，却共享同一份无标注样本 $\mathcal{D}_U$，在估计 $\widehat{\theta}^{\mathrm{DiPPI}}$ 的渐近协方差时不能简单把三折方差相加。论文在式 (10) 中将三折标注残差的样本协方差按 $\omega_k$ 加权求和，同时对无标注样本上的三折修正项先按 $\omega_k$ 加权平均后再计算经验协方差，乘以 $n/N$ 后与标注部分相加，再由雅可比估计 $\widehat{H}^{-1}$ 夹心相乘得到 $\widehat{\Sigma}^{\mathrm{DiPPI}}$。定理 4 证明该协方差估计量相合，从而对任意线性对比 $a^\top \theta^\star$ 构造的 Wald 置信区间均达到渐近名义覆盖率 $1-\alpha$。

## 实验关键数据

说明：原文的仿真与真实数据实验结果均以折线图（Figure 1–4）形式展示，正文与附录未给出逐点数值表格；下表整理了原文全部实验配置、对比方法及图表中观察到的核心趋势（具体逐点数值以原文图表为准）。

### 主实验

真实数据实验在三个数据集上进行，每个标注比例 $r = n/N$ 下有放回抽样重复 200 次，以全量数据估计为真值目标，评估指标为相对纯标注估计的相对 RMSE（越小越好）、平均 95% 置信区间宽度及经验覆盖率。DiPPI 与 RePPI 使用完全相同的三折划分与直方图梯度提升（histogram gradient boosting）拟合条件得分。

| 数据集 | 推断目标与模型 | 预测分布来源 | 标注比例 $r$ 与样本规模 | DiPPI 相对基线表现（Classical / PPI++ / RePPI） |
|--------|----------------|--------------|------------------------|--------------------------------------------------|
| Wine Ratings (Kaggle) | OLS 回归中 log price 对评分（80–99）的系数 | GPT-5.4 nano 输出 20 维评分概率分布 | 总体 10,000 条，$r \in \{0.05, 0.10, 0.15, 0.20, 0.25\}$ | 全 $r$ 范围相对 RMSE 最低、95% CI 最短（优于均值版与众数版 PPI++/RePPI），覆盖率接近 95% |
| Forest CoverType (UCI) | 五分类多项逻辑回归中 standardized slope 的 4 个类别系数 | 固定 XGBoost 分类器输出 5 维类别概率向量 | 总体 40,000 条（Comanche Peak），$r \in \{0.10, 0.15, 0.20, 0.25, 0.30\}$ | 全 $r$ 范围相对 RMSE 最低、95% CI 最短（优于直接使用概率的 PPI++ 及均值/众数版 RePPI），覆盖率接近 95% |
| Politeness Requests | OLS 回归中 hedging 指示变量对礼貌评分（1–25）的系数 | GPT-5.4 nano 输出 25 维评分概率分布 | 总体 4,386 条，$r \in \{0.10, 0.15, 0.20, 0.25, 0.30\}$ | 全 $r$ 范围 95% CI 最短，相对 RMSE 最低或接近最低，覆盖率保持在名义水平附近 |

### 消融实验

仿真实验通过受控数据生成过程分别验证「预测方差携带结果信息」「预测方差指示异质预测精度」与「预测偏度携带结果信息」三种机制下分布特征的增益来源（均设 $N=10,000$、200 次重复，DiPPI 使用 7 维均值/标准差/分位数特征 $\Phi(Q)$，PPI++ 与 RePPI 仅使用预测均值 $\widehat{Y} = \mathbb{E}_Q(Y)$）。

| 仿真设定 | 控制参数与得分回归器 | 退化点（无额外分布信息） | 分布信息增强后的趋势（相对 RePPI / PPI++ / Classical） |
|----------|----------------------|--------------------------|-------------------------------------------------------|
| 实验 1：结果相关的预测方差 | $V \sim \mathrm{Unif}(1,4)$ 影响 $Y$ 均值且仅出现在 $Q$ 方差中；$n=1000$，$\kappa \in [0, 3]$；线性回归 | $\kappa = 0$ 时 DiPPI 与 RePPI 表现相近 | 随 $\kappa$ 增大（及附录 A.1 中 $\kappa=1.5$、$r \in [0.05, 0.30]$），DiPPI 相对 RMSE 与 CI 宽度优势持续扩大，覆盖率接近名义值 |
| 实验 2：异质预测误差方差 | 固定点预测偏差与 MSE（$\mathbb{E}[(\widehat{Y}-Y)^2]=5$），$\tau \in [0, 1]$ 控制误差方差异质性；$n=3000$；直方图梯度提升 | $\tau = 0$ 时 $S_i=1$，DiPPI 与 RePPI 表现相近 | 随 $\tau$ 增大，DiPPI 借助方差自动给高精度预测更高权重，效率增益相对 RePPI 单调提升 |
| 附录 A.2：结果相关的预测偏度 | $Q$ 均值与方差恒定，仅偏度方向揭示 $S \in \{-1, 1\}$；$\kappa \in [0, 1]$，$r \in [0.05, 0.30]$ | $\kappa = 0$ 时 DiPPI 与 RePPI 表现相近 | 随 $\kappa$ 增大，分位数特征捕获尾部不对称性，DiPPI 取得更低相对 RMSE 与更短 CI，覆盖率接近名义值 |

### 关键发现
- **增益来源清晰且可退化检验**：当预测分布的高阶特征不含得分相关信息时（如 $\kappa=0$ 或 $\tau=0$），DiPPI 不会因引入额外分布特征而显著退化，表现与 RePPI 相当；一旦分布的方差、偏度、异质不确定度或类别概率与条件得分相关，DiPPI 立即表现出更低的相对 RMSE 和更短的置信区间。
- **异质不确定度下的隐式加权**：实验 2 在严格固定点预测整体偏差和均方误差的前提下证明，仅靠预测分布方差揭示「哪些样本的点预测更可靠」，就能在条件期望估计中给低方差样本更高权重，从而在点预测完全相同精度下超越 RePPI。
- **非线性得分函数中的直接结构优势**：在 Forest CoverType 的多项逻辑回归中，估计得分直接依赖各类别概率而非单一均值或众数类别，此时直接把完整概率向量输入 DiPPI 的增益尤为直接。
- **覆盖率稳健**：在全部仿真与三个真实数据集的不同标注比例 $r$ 下，三折交叉拟合与矩阵校准配合式 (10) 的协方差估计均使 95% Wald 区间保持接近名义覆盖率。

## 亮点与洞察
- **从点预测到预测分布的范式跃迁与精确充要刻画**：论文不仅提出利用预测分布的方法，还通过全协方差分解式 (5) 给出了 DiPPI 严格优于点预测最优方法 RePPI 的精确充要条件，把「什么时候该用分布信息」从直觉上升为可检验的数学判据。
- **矩阵校准带来的双重渐近保险**：在三折交叉拟合上叠加经验最优矩阵校准 $\widehat{M}^k$，一方面在条件得分回归器误设时仍保证不劣于纯标注估计（正学习），另一方面在回归器一致时自动收敛到单位阵以实现神谕效率，消除了用高维分布特征时「特征多了反而增大方差」的后顾之忧。
- **对 LLM 辅助科学推断的直接可迁移性**：现代 LLM 本身即可输出 token logprobs 或多次采样分布，DiPPI 无需修改预测模型、也无需访问模型内部检索到的高维非结构化文本 $Z$，只需记录 $Q$（或其 7 维矩/分位数特征）即可即插即用地提升下游回归与因果/计量参数推断的统计功效。

## 局限与展望
- **高维分布表示的有限样本权衡**：当响应空间维度高或离散类别数 $K$ 很大时，直接将完整概率向量作为 $\Phi(Q)$ 会增大条件得分回归器的维度，在标注样本量 $n$ 很小时容易带来估计方差上升；论文仅给出连续分布取矩/分位数的经验建议，尚未系统研究 $\Phi(Q)$ 的自适应选择或降维理论。
- **三折拆分在极小样本下的折内样本损耗**：为了保证 $\widehat{\theta}_0^k$、$\widehat{\mu}^k$ 与校准/推断三者相互独立，每个子步骤只用到 $n/3$ 的标注样本；在标注极其稀缺（例如 $n < 100$）的场景下，折内拟合灵活非线性模型（如梯度提升）可能不稳定，采用更高折数 $K$-fold 交叉拟合或正则化校准矩阵值得进一步探索。
- **假设标注与无标注样本同分布**：理论推导依赖 $\mathcal{D}_L$ 与 $\mathcal{D}_U$ 共享相同的 $(X, Q)$ 边缘分布，尚未涵盖协变量偏移（covariate shift）或主动采样（active labeling）情形；将 DiPPI 扩展到带重要性加权的分布偏移场景是自然的后续方向。
- **正文未报告定量表格与计算开销分析**：原文实验结果全部呈现在小尺寸折线图中，缺少具体数值提升幅度表，也未讨论在 LLM 上获取完整评分概率分布（vs 单次点预测）的 API 成本与延迟权衡。

## 相关工作与启发
- **vs PPI / PPI++ (Angelopoulos et al., 2023a,b)**：PPI 与 PPI++ 通过单标量功率调优系数将点预测（或直接把 $Q$ 代入平均损失）作为控制变量，未对预测系统输出做条件得分重校准，也未利用分布的高阶特征；DiPPI 通过学习 $\mathbb{E}[U_\theta(X, Y) \mid X, \Phi(Q)]$ 并进行矩阵校准，在有偏预测与异质不确定度下显著更高效。
- **vs RePPI (Ji et al., 2026)**：RePPI 是本文最直接的前置工作，它同样估计条件估计函数并追求半参数最优效率，但条件仅限于 $(X, \widehat{Y})$（单一预测点）；DiPPI 将条件扩展到 $(X, \Phi(Q))$，在理论（式 5）和实验上证明了只要分布方差、偏度或类别概率包含额外得分信息即可严格超越 RePPI，且退化时与 RePPI 持平。
- **vs 经典双重抽样与控制变量法 (Robins et al., 1994; Chen & Chen, 2000)**：DiPPI 的矩阵校准与三折交叉拟合与经典辅助变量校准、双重机器学习（DML）一脉相承，本文的核心贡献在于将这套半参数效率工具无缝适配到以 LLM/现代 ML 预测分布为代理变量的 PPI 设定中。

## 评分
- 新颖性: ⭐⭐⭐⭐☆ 将 PPI 从点预测推广到完整预测分布这一视角自然且切中 LLM 时代痛点，理论刻画清晰，但方法主干是在 RePPI 与控制变量矩阵校准上的稳健拓展。
- 实验充分度: ⭐⭐⭐⭐☆ 涵盖三类机制仿真（方差、异质误差、偏度）与三类真实数据（含 GPT-5.4 nano 与 XGBoost），但缺少定量数值表与极小样本/高维分布表示的敏感性分析。
- 写作质量: ⭐⭐⭐⭐⭐ 动机清晰、符号规范、定理与证明完整严谨（附录 B 给出全套渐近展开与一致性证明），可读性极高。
- 价值: ⭐⭐⭐⭐☆ 对使用 LLM 概率输出进行社会科学、经济计量和科学统计推断的实践者具有很强的直接实用价值与理论安全保障。

<!-- RELATED:START -->

<div class="related-papers" markdown="1">

## 相关论文

- [\[ICLR 2026\] Distribution-informed Online Conformal Prediction](../../ICLR2026/learning_theory/distribution-informed_online_conformal_prediction.md)
- [\[ICLR 2026\] Multiple-Prediction-Powered Inference](../../ICLR2026/learning_theory/multiple-prediction-powered_inference.md)
- [\[ICLR 2027\] Tree Search With Distributional Predictions](tree_search_with_distributional_predictions.md)
- [\[ICLR 2027\] Martingalized U-statistics-based sequential inference: a blessing of degeneracy](martingalized_u-statistics-based_sequential_inference_a_blessing_of_degeneracy.md)
- [\[ICLR 2027\] Tight Mistake–Abstention Tradeoffs for Sequential Prediction under Adversarial Injections](tight_mistakeabstention_tradeoffs_for_sequential_prediction_under_adversarial_in.md)

</div>

<!-- RELATED:END -->
