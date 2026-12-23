---
title: >-
  [论文解读] Interaction-Aware Influence Functions for Group Attribution
description: >-
  [ICLR 2027][可解释性][影响函数] 本文通过对目标函数在训练参数处做二阶泰勒展开，在经典一阶影响函数上补入由目标曲率诱导的成对交互项，既显著提升了群体留出重训的归因保真度（6 组数据集-模型上 Spearman 相关性最高提升 0.67），又在 Llama-3.1-8B 指令微调数据选择中以 5% 数据量在 7 项下游任务上取得 66.85 的平均分（5/7 最优，较一阶加性基线提升 9.54 分）。
tags:
  - "ICLR 2027"
  - "可解释性"
  - "影响函数"
  - "群体归因"
  - "数据选择"
  - "二阶展开"
  - "指令微调"
---

[![在线阅读](https://img.shields.io/badge/%E5%9C%A8%E7%BA%BF%E9%98%85%E8%AF%BB-papernotes.org-1f6feb?style=flat-square&logo=readthedocs&logoColor=white)](https://papernotes.org/ICLR2027/interpretability/interaction-aware_influence_functions_for_group_attribution/)  
📖 在 [papernotes.org](https://papernotes.org/ICLR2027/interpretability/interaction-aware_influence_functions_for_group_attribution/) 阅读本文：支持目录导航、公式/图表渲染与全站搜索。

# Interaction-Aware Influence Functions for Group Attribution

**会议**: ICLR 2027  
**arXiv**: [2605.15675](https://arxiv.org/abs/2605.15675)  
**OpenReview**: [https://openreview.net/forum?id=aZ4BU8bGIL](https://openreview.net/forum?id=aZ4BU8bGIL)  
**领域**: 可解释性  
**关键词**: 影响函数, 群体归因, 数据选择, 二阶展开, 指令微调  
**网页版**: [https://papernotes.org/ICLR2027/interpretability/interaction-aware_influence_functions_for_group_attribution/](https://papernotes.org/ICLR2027/interpretability/interaction-aware_influence_functions_for_group_attribution/)  

## 一句话总结
本文通过对目标函数在训练参数处做二阶泰勒展开，在经典一阶影响函数上补入由目标曲率诱导的成对交互项，既显著提升了群体留出重训的归因保真度（6 组数据集-模型上 Spearman 相关性最高提升 0.67），又在 Llama-3.1-8B 指令微调数据选择中以 5% 数据量在 7 项下游任务上取得 66.85 的平均分（5/7 最优，较一阶加性基线提升 9.54 分）。

## 研究背景与动机
量化训练样本如何塑造模型行为是训练数据归因（Training Data Attribution）的核心问题，广泛应用于数据筛选、群体鲁棒性分析与数据估值。经典影响函数（Influence Functions）通过一阶线性近似估计移除单个样本引起的目标函数变化，而面对样本集合时，通行做法是直接把集合内各样本的一阶影响相加。这种加性假设隐含了样本彼此独立的强前提，但在真实数据中，两个近似重复的高影响样本叠加后往往只能带来接近单个样本的收益，直接求和会重复计算重叠贡献；将其用于 top-$k$ 数据选择时，还会导致选出的子集高度冗余、甚至坍缩到少数类别上，效果反而不如随机采样。

为了打破加性局限，Basu 等人曾提出二阶群体影响函数，但他们选择对重加权后的参数轨迹 $\hat{\theta}(\epsilon; S)$ 做二阶展开，仅修正了「样本如何移动参数」，却忽略了「目标函数如何响应这些参数位移」。在非凸深度模型中，参数极小值路径随样本权重 $\epsilon$ 变化往往不够光滑，导致参数侧二阶展开病态且不稳定；同时，该做法也无法分解为样本之间的成对交互结构，难以直接解释冗余或互补关系，也不便于高效嵌入迭代式数据选择。

本文从群体归因的本质出发：真正关心的是样本集合对目标函数的联合效应，而验证损失、下游任务似然等常见目标函数在参数空间中本身具有良好的二阶可微性。**核心 idea：保持一阶参数位移近似不变，转而对目标函数本身做二阶展开，自然导出一个可按样本对分解的曲率交互项 $\kappa(a,b) = u_a^\top H_f u_b$，由此统一刻画样本间的冗余与互补关系，并转化为每步仅需线性内积更新的交互感知贪心数据选择算法。**

## 方法详解

### 整体框架
给定在训练集 $\mathcal{D}$ 上收敛的参数 $\hat{\theta}$、平滑可微的目标函数 $f(\theta)$ 以及待归因或待筛选的样本集合，方法分两阶段运行。在归因阶段，先借助阻尼 Gauss-Newton 与 EK-FAC（在大模型上叠加 LoGra 低秩梯度投影）计算每个样本的一阶参数位移 $u_i$ 及目标曲率作用向量 $H_f u_i$，再通过目标函数的二阶展开将群体效应拆解为「一阶加性影响 + 成对交互项」；在数据选择阶段，则将新增样本集合的二阶估计改写为边际增益评分，通过维护已选集合的曲率累加器，以贪心方式逐步挑出兼具个体质量与集合多样性的子集。

```mermaid
%%{init: {'flowchart': {'rankSpacing': 24, 'nodeSpacing': 28, 'padding': 6, 'wrappingWidth': 400}}}%%
flowchart TD
    A["已训模型参数与目标函数<br/>候选样本池与验证目标"] --> B["可扩展曲率近似<br/>阻尼 Gauss-Newton + EK-FAC / LoGra"]
    B --> C["二阶目标展开与成对交互项<br/>分解个体影响与曲率对齐"]
    C -->|理论分析| D["分类器中的闭式类一致性分解<br/>同类别冗余与跨类别互补"]
    C -->|子集选择| E["交互感知贪心数据选择<br/>累加器动态扣除重叠增益"]
    E --> F["输出归因分数或高质量多样性子集"]
```

### 关键设计

**1. 二阶目标展开与成对交互项：捕捉样本对目标函数的联合效应**

传统一阶群体影响函数将目标变化线性化，丢掉了所有样本间耦合。本文沿用一阶参数位移近似 $\delta_S \approx \frac{1}{N} u_S$（其中 $u_i = H^{-1}\nabla_\theta \ell(z_i, \hat{\theta})$、$u_S = \sum_{z_i \in S} u_i$），将目标函数 $f$ 在 $\hat{\theta}$ 处展开至二阶，得到移除集合 $S$ 与加入集合 $S$ 的交互感知估计量：

$$\hat{\mathcal{I}}^{-}(S) = \frac{1}{N}\nabla_\theta f(\hat{\theta})^\top u_S + \frac{1}{2N^2} u_S^\top H_f u_S, \qquad \hat{\mathcal{I}}^{+}(S) = -\frac{1}{N}\nabla_\theta f(\hat{\theta})^\top u_S + \frac{1}{2N^2} u_S^\top H_f u_S$$

其中 $H_f = \nabla_\theta^2 f(\hat{\theta})$ 为目标函数的 Hessian。二阶项可以精确拆成所有样本对之和 $u_S^\top H_f u_S = \sum_{z_i, z_j \in S} \kappa(z_i, z_j)$，每对样本的交互强度为 $\kappa(a,b) = u_a^\top H_f u_b$。当 $H_f$ 正定时，$\kappa(a,b)$ 就是两个样本参数位移在目标曲率度量下的内积：方向一致则取正值，正交或反向则接近零或为负；当 $H_f$ 不定时，对 $H_f$ 做谱分解可将 $\kappa(a,b)$ 理解为按特征值加权的多视角相似度。尤其值得注意的是添加数据时的符号不对称性：一阶项反号，用于奖励能单独降低目标损失的高质量样本；二阶项符号不变，在同向相似样本聚集时随集合规模超线性增长，自动惩罚冗余样本。这样，数据选择中经典的质量-多样性权衡直接从二阶泰勒展开中涌现，无需人为拼凑启发式多样性正则项。

**2. 分类器中的闭式类一致性分解：从理论上解释冗余与互补**

为了弄清成对交互项究竟在度量什么，作者在带 $\ell_2$ 正则的二元逻辑回归中推导出 $\kappa(a,b)$ 的闭式分解（Proposition 1）：

$$\kappa(a, b) = (\sigma_a - y_a)(\sigma_b - y_b) \cdot \langle x_a, x_b \rangle_M, \qquad M = H^{-1} H_f H^{-1}$$

当两个样本在曲率加权度量 $M$ 下特征相似（$\langle x_a, x_b \rangle_M > 0$）时，$\kappa(a,b)$ 的正负完全由预测残差乘积 $(\sigma_a - y_a)(\sigma_b - y_b)$ 决定。由于 $\sigma_i \in [0, 1]$，同类样本的残差同号，乘积为正，$\kappa(a,b) > 0$，说明加入两个相似同类样本会产生边际递减的冗余效应；异类样本的残差异号，乘积为负，$\kappa(a,b) < 0$，说明两个特征相近但标签不同的样本能共同刻画决策边界，产生超越个体之和的互补增益。作者在附录中进一步将这一分解推广至深度多分类网络：将输入特征替换为 logit Jacobian $J_i = \nabla_\theta f_{\hat{\theta}}(x_i)$、标量残差替换为向量残差 $r_i = p_i - y_i$，得到矩阵值经验神经正切核形式 $\kappa(a,b) = r_a^\top (J_a^\top M J_b) r_b$，从而形式化地复现了监督学习中「同类相似冗余、跨类相似互补」的经典原则。

**3. 交互感知贪心数据选择与可扩展曲率近似：把二阶归因落到 LLM 规模**

在数据选择任务中，目标是挑出大小为 $K$ 的子集以最小化加入效应 $\hat{\mathcal{I}}^{+}(S)$。直接做组合优化不可行，作者利用 $u_{S \cup \{z_i\}} = u_S + u_i$ 将候选样本 $z_i$ 加入当前已选集合 $S$ 的边际评分 $m(z_i \mid S) = \hat{\mathcal{I}}^{+}(S \cup \{z_i\}) - \hat{\mathcal{I}}^{+}(S)$ 拆成三部分：

$$m(z_i \mid S) = -\frac{1}{N}\nabla_\theta f(\hat{\theta})^\top u_i + \frac{1}{N^2} u_S^\top H_f u_i + \frac{1}{2N^2} u_i^\top H_f u_i$$

第一项衡量候选样本自身的个体收益，第二项汇总它与所有已选样本的成对交互（与已选样本越相似，正值越大，越容易被抑制），第三项是候选自身的二阶曲率修正。为了避免每轮重算二次型，算法在循环前一次性预计算每个候选的 $u_i$、$w_i = H_f u_i$ 和标量 $q_i = u_i^\top w_i$，并在贪心过程中维护单个累加向量 $w = H_f u_S$。每选入一个样本只需执行 $w \leftarrow w + w_{i^\star}$，单步开销降为 $O(P)$ 次内积，总复杂度仅 $O(KPd)$。在曲率估计上，小模型采用阻尼 Gauss-Newton 矩阵 $G + \lambda I$ 配合逐层块对角 EK-FAC 求逆，而 $H_f$ 直接以块对角矩阵-向量乘计算、无需显式求逆；在 Llama-3.1-8B 上则叠加 LoGra 低秩梯度投影，将所有梯度与曲率向量压缩至低维空间 $d$，使单任务贪心选择耗时压缩到约 50 秒。

### 损失函数 / 训练策略
本文不改动模型本身的训练损失，适用于分类交叉熵、回归均方误差及指令微调的 token 级负对数似然等指数族分布损失（此时 Gauss-Newton 矩阵与模型分布下的 Fisher 信息矩阵一致）。在小规模归因与选择实验中，逻辑回归直接精确求逆 Hessian（$\ell_2$ 正则 $0.01$），MLP（隐藏层 $128 \to 64$）和 ResNet-9 采用 SGD 训练并用 EK-FAC 近似 $(G + \lambda I)^{-1}$，归因实验取阻尼 $\lambda = 10^{-2}$，小规模选择实验取 $\lambda = 5 \times 10^{-1}$。在 LLM 指令微调数据选择中，沿用 LESS 的 warmup-then-select 流程：先在 13,534 条随机样本上用 LoRA（rank 8、scaling 16、AdamW、峰值学习率 $10^{-4}$、4 epochs）微调 Llama-3.1-8B 得到参考检查点 $\hat{\theta}$，以投影维度 16 的 LoGra 提取全池约 270K 样本的梯度与曲率因子，再针对每个目标任务独立选出 5%（13,534 条）样本，回到原始预训练模型重新微调（GSM8K 训 4 epochs，其余 6 项任务训 1 epoch）。

## 实验关键数据

### 主实验
在 Llama-3.1-8B 指令微调数据选择实验中（从 LESS 约 270K 样本池中选 5%，5 组随机种子均值与标准差），本文方法在全部 7 项下游任务上均超越随机选择，并在其中 5 项任务上取得最优结果：

| 方法 | GSM8K (EM) | AQuA (Acc) | ARC-E (Acc) | HellaSwag (Acc) | PIQA (Acc) | ECQA (Acc) | SQuAD (F1) | 平均分 |
|------|------------|------------|-------------|-----------------|------------|------------|------------|--------|
| Random | 46.75±2.69 | 24.65±0.72 | 90.03±0.19 | 56.46±0.69 | 77.50±0.47 | 69.85±0.22 | 75.76±0.55 | 63.00 |
| Additive IF（去交互项） | 19.35±1.07 | 20.63±1.03 | 88.72±0.30 | 48.66±1.99 | 77.38±0.79 | 69.52±0.29 | 76.92±0.30 | 57.31 |
| LESS | 41.83±1.32 | 8.82±2.87 | 90.11±0.15 | 62.11±0.87 | 77.40±0.49 | 71.19±0.12 | 76.73±0.51 | 61.17 |
| RDS+ | **58.44±1.29** | 24.65±2.87 | 88.70±0.32 | 52.19±1.03 | 75.14±1.14 | 70.88±0.41 | 57.60±1.91 | 61.09 |
| NV-Embed | 57.97±0.47 | 8.43±1.06 | 89.01±0.16 | 53.94±0.74 | 75.13±0.44 | **71.75±0.24** | 76.52±1.10 | 61.82 |
| **Ours** | 52.69±0.96 | **30.94±0.72** | **90.44±0.11** | **63.43±0.34** | **79.39±0.32** | 71.17±0.19 | **79.87±0.34** | **66.85** |

在 6 组小规模数据集-模型（MNIST/LR、MNIST/MLP、FashionMNIST/MLP、Concrete/MLP、Parkinsons/MLP、CIFAR-10/ResNet-9）的高组内相似度留组重训实验中，本文方法（F+I）在所有 6 组设定下均获得最高的 Spearman 秩相关性，相比一阶影响函数（F）最高提升达 **0.67**，即便在 F 几乎失效（接近 0）的困难设定上仍保持显著正相关；TRAK 与 TracIn 聚合后的表现仅与一阶影响函数相当。

### 消融实验
下表汇总了 LLM 选择中的核心消融（去交互项即 Additive IF）与不同方法在 8×RTX A6000 上的计算开销对比（单位：GPU-hours）：

| 配置 / 方法 | 7 任务平均分 | Warmup 耗时 | 选择阶段耗时 | 总耗时 (GPU-h) | 说明 |
|-------------|--------------|-------------|--------------|----------------|------|
| **Ours（完整方法，F+I）** | **66.85** | 9.2（共享） | 22（共享 LoGra）+ 0.07/任务 | 31 | 贪心循环仅约 50 秒/任务 |
| Additive IF（w/o 交互项） | 57.31 | 9.2（共享） | 22（共享 LoGra） | 31 | 去掉交互项后掉点 9.54，低于 Random |
| LESS | 61.17 | 9.2（共享） | 306 | 315 | 投影维度 8192，开销为本文 10 倍 |
| NV-Embed | 61.82 | – | 109 | 109 | 检索模型嵌入，AQuA 坍塌至 8.43 |
| RDS+ | 61.09 | – | 23 | 23 | 隐藏状态相似度，SQuAD 仅 57.60 |

在小规模归因与选择消融中，加入 Basu 等人的参数侧二阶项（F+B）表现出明显不稳定性，将其叠加到本文方法上（F+I+B）在多数设定下无增益甚至大幅掉点，印证了非凸场景下对 $\hat{\theta}(\epsilon; S)$ 做二阶展开的病态问题。此外，在阻尼系数 $\lambda \in \{0.005, 0.01, 0.02, 0.05, 0.1\}$ 的敏感性测试中，Ours 在 MNIST 和 FashionMNIST 上相关性曲线几乎保持平直，稳定性明显优于 F 和 F+B。

### 关键发现
- **一阶加性选择失败的根源是类别坍缩**：在 MNIST 和 FashionMNIST 的 MLP 子集选择实验中，一阶影响函数（F）与 F+B 在小预算下的类别香农熵急剧下滑，几乎把预算全部押在少数类别上，导致重训测试损失反而差于随机采样；加入交互项后，子集的类别熵在所有预算下都与随机采样持平，测试损失全面领先。
- **成对交互项的视觉语义与理论一致**：在 MNIST/LR、FashionMNIST/MLP、CIFAR-10/ResNet-9 上统计所有类别对的平均 $\kappa$ 值，平均 $\kappa$ 最低（最互补）的总是外观相似但标签不同的跨类样本对，平均 $\kappa$ 最高（最冗余）的则是同类样本对，与 Proposition 1 的符号规律吻合。
- **任务分布窄时表征检索更具优势**：在 GSM8K 上，本文虽大幅领先随机与一阶影响方法（52.69 vs 46.75 / 19.35），但落后于 RDS+（58.44）和 NV-Embed（57.97）。作者推测 GSM8K 题型高度集中于简单算术与单整数答案，直接按语义相似度检索近邻样本更占便宜；而在分布更丰富或推理形态更多样的 AQuA、HellaSwag、SQuAD 上，语义检索极易失稳，交互感知影响函数则保持全面稳健。

## 亮点与洞察
- **把二阶展开从「参数路径」挪到「目标函数」是整篇论文最巧妙的转向**：Basu 等人展开 $\hat{\theta}(\epsilon; S)$ 既病态又难以拆分样本对，而本文展开 $f(\theta)$ 不仅天然具备二阶光滑性，还自动得到对称双线性形式 $\kappa(a,b) = u_a^\top H_f u_b$，把归因、理论解释和快速贪心算法串成一条线。
- **质量-多样性权衡无需外部启发式拼装**：在添加数据场景下，线性项翻号而二次项保号，使得「个体收益」与「组内去冗余」由同一个泰勒展开自然给出，避免了在影响分数外额外调参叠加 DPP 或 k-center 规则。
- **累加器技巧让二阶交互几乎零边际推理成本**：由于 $u_i$、$H_f u_i$ 和自曲率项都与当前子集无关，贪心阶段只需维护一个累加向量 $w = H_f u_S$，在 27 万条 LLM 指令数据上多算二阶交互仅增加约 50 秒/任务，非常适合迁移到预训练数据配比、主动学习批量采样和数据集去重等任务中。

## 局限与展望
- **贪心算法缺乏全局最优保证**：作者坦承当前贪心选择虽在实践中表现强劲，但尚未给出次模性或近似比层面的理论最优性保证，在目标 Hessian $H_f$ 不定时尤其如此。
- **受限于底层 Hessian 与投影近似误差**：方法依赖阻尼 Gauss-Newton、EK-FAC 与低秩梯度投影（LLM 端投影维度仅 16），曲率估计的偏差会同时影响 $u_i$ 和 $H_f u_i$；随着更精准的可扩展逆 Hessian-向量积技术发展，整体稳健性仍有提升空间。
- **实验覆盖面与固定参考点的限制**：LLM 实验仅在单个 warmup 检查点上单次挑选 5% 数据，未探索多轮动态选数或在更大规模预训练语料上的表现；此外，对于 GSM8K 这类窄分布任务，如何将梯度曲率交互与表征相似度结合值得进一步研究。

## 相关工作与启发
- **vs Basu et al. (2020) 二阶群体影响函数**：他们对参数响应 $\hat{\theta}(\epsilon; S)$ 做二阶展开，缺少样本对分解且在非凸网络中容易病态；本文改为对目标函数 $f(\theta)$ 做二阶展开，得到闭式成对交互项 $\kappa(a,b)$，在非凸模型上更稳定且可直接驱动贪心子集选择。
- **vs LESS / Additive IF / TRAK / TracIn**：这些主流归因与选数方法在评估集合时均采用个体分数求和，忽略样本间重叠，导致 top-$k$ 选数容易冗余甚至劣于随机；本文复用与 Additive IF 相同的 LoGra 梯度底座，仅凭额外的二阶交互项和 50 秒贪心步骤就实现 +9.54 平均分跃升，且总算力仅为 LESS 的十分之一。
- **vs RDS+ / NV-Embed 等表征相似度方法**：表征检索不依赖验证梯度，适合 GSM8K 这类格式高度集中的任务，但在 AQuA、SQuAD 等复杂任务上容易剧烈波动；本文直接对齐模型参数位移与目标曲率，跨任务稳定性明显更优。

## 评分
- 新颖性: ⭐⭐⭐⭐☆ 转向目标函数二阶展开的想法简洁深刻，成对分解与类一致性理论都很漂亮。
- 实验充分度: ⭐⭐⭐⭐⭐ 覆盖 6 组小模型重训保真度、类别熵诊断、阻尼敏感性及 Llama-3.1-8B 七项任务与算力拆解，证据链扎实。
- 写作质量: ⭐⭐⭐⭐⭐ 动机清晰、推导严谨、符号与直觉结合紧密，正文与附录组织工整。
- 价值: ⭐⭐⭐⭐⭐ 以极低额外开销解决了影响函数选数长期存在的冗余痛点，对 LLM 数据筛选和群体归因具有直接实用价值。

<!-- RELATED:START -->

<div class="related-papers" markdown="1">

## 相关论文

- [\[ICLR 2026\] Influence Dynamics and Stagewise Data Attribution](../../ICLR2026/interpretability/influence_dynamics_and_stagewise_data_attribution.md)
- [\[ICLR 2027\] dattri-LLM: A Unified and Efficient Library for Training Data Attribution at LLM Scale](dattri-llm_a_unified_and_efficient_library_for_training_data_attribution_at_llm_.md)
- [\[ICLR 2027\] WOMBAT: Whitebox Oracle for Molecular Benchmarking and Attribution Testing](wombat_whitebox_oracle_for_molecular_benchmarking_and_attribution_testing.md)
- [\[ICLR 2027\] Matryoshka attribution: Learning to attribute language model outputs to representations and weights](matryoshka_attribution_learning_to_attribute_language_model_outputs_to_represent.md)
- [\[ICLR 2026\] Dissecting Representation Misalignment in Contrastive Learning via Influence Function](../../ICLR2026/interpretability/dissecting_representation_misalignment_in_contrastive_learning_via_influence_fun.md)

</div>

<!-- RELATED:END -->
