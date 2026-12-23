---
title: >-
  [论文解读] Bounds on Agreement between Subjective and Objective Measurements
description: >-
  [CVPR 2025][主观测试] 通过仅假设投票均值收敛于真实质量，推导出主观测试（MOS）与客观估计器之间PCC（上界）和MSE（下界）的数学界限，并提出基于二项分布的投票模型BinoVotes，使得即使在投票方差不可用时也能计算这些界限，18个主观测试数据的验证表明BinoVotes界限与全数据驱动界限高度吻合。
tags:
  - "CVPR 2025"
  - "主观测试"
  - "客观估计器"
  - "MOS"
  - "皮尔逊相关系数"
  - "均方误差"
  - "二项分布投票模型"
---

[![在线阅读](https://img.shields.io/badge/%E5%9C%A8%E7%BA%BF%E9%98%85%E8%AF%BB-papernotes.org-1f6feb?style=flat-square&logo=readthedocs&logoColor=white)](https://papernotes.org/CVPR2025/others/bounds_on_agreement_between_subjective_and_objective_measurements/)  
📖 在 [papernotes.org](https://papernotes.org/CVPR2025/others/bounds_on_agreement_between_subjective_and_objective_measurements/) 阅读本文：支持目录导航、公式/图表渲染与全站搜索。

# Bounds on Agreement between Subjective and Objective Measurements

**会议**: CVPR 2025  
**arXiv**: [2603.13204](https://arxiv.org/abs/2603.13204)  
**代码**: 待确认  
**领域**: 其他 / 质量评估 / 统计理论  
**关键词**: 主观测试, 客观估计器, MOS, 皮尔逊相关系数, 均方误差, 二项分布投票模型  
**网页版**: [https://papernotes.org/CVPR2025/others/bounds_on_agreement_between_subjective_and_objective_measurements/](https://papernotes.org/CVPR2025/others/bounds_on_agreement_between_subjective_and_objective_measurements/)  

## 一句话总结

通过仅假设投票均值收敛于真实质量，推导出主观测试（MOS）与客观估计器之间PCC（上界）和MSE（下界）的数学界限，并提出基于二项分布的投票模型BinoVotes，使得即使在投票方差不可用时也能计算这些界限，18个主观测试数据的验证表明BinoVotes界限与全数据驱动界限高度吻合。

## 研究背景与动机

### 领域现状
- 多媒体信号（音频、视频）质量的**金标准**是主观测试：让受试者在1-5分量表上评分，计算平均意见分（MOS）
- 客观估计器的性能通常通过与MOS的**皮尔逊相关系数（PCC）**和**均方误差（MSE）**来评价
- 主观测试昂贵耗时，因此持续推动开发能近似MOS的客观估计器

### 现有痛点
- MOS本身是**含噪声的测量**：噪声来自离散评分量表、有限受试者数量、受试者偏差等
- 追求PCC=1.0或MSE=0.0既不现实也不可重复
- 现有方法要么提出全新的评价框架和指标（增加复杂性），要么建立MOS不确定性模型但可能违反MOS的离散性和有限范围

### 核心矛盾
需要一种方法来判定客观估计器是否已经达到了主观测试数据所允许的最佳性能——即"天花板"在哪里——而无需引入额外的假设或新指标。

### 切入角度
从MOS的数学性质出发，仅假设"投票数足够多时均值收敛于真实质量"，直接推导PCC和MSE的理论界限。这些界限由**投票方差**驱动。

## 方法详解

### 基本假设与符号
- 评分量表S：ns个离散值，范围[sL, sH]（常用5级量表：sL=1, sH=5, ns=5）
- nv个独立受试者对每个文件评分，Rj ∈ S
- MOS定义为X = (1/nv) Σ Rj
- **核心假设（Well-behaved）**：E(Rj|Y) = Y，即投票期望等于真实质量
- 定义条件投票方差函数：vr(Y) = Var(Rj|Y)

### MSE下界推导（Sec. III-A）
- 最佳客观估计器是知道真实质量Y的oracle
- 推导得到：**E(D²) = E(vr(Y)) / nv**
- 含义：MSE下界 = 平均投票方差 / 每文件投票数
- 等价解释：E(D²) = Var(X) - Var(Y)，即MSE等于MOS施加在真实质量分布上的额外方差

### PCC上界推导（Sec. III-B）
- 利用全期望定律和全方差定律推导：
- **ρ(X,Y) = √(Var(Y) / Var(X))** = √(Var(X) - E(D²)) / Var(X))
- 含义：PCC上界由MOS方差和投票方差共同决定
- 随着MSE趋近0，PCC趋近1

### BinoVotes投票模型（Sec. IV）
核心创新——用**二项分布**建模主观投票：
- Bj ~ Binomial(ns-1, (Y-sL)/(sH-sL))
- 单一参数Y同时决定投票的均值和方差
- **投票方差函数**：vr(Y) = (Y-sL)(sH-Y) / (ns-1)
    - 量表两端方差为0（必然如此），中间最大
    - 对于1-5量表：vr(Y) = (Y-1)(5-Y)/4
- 这个抛物线形的方差函数与28个真实主观测试的中位缩放因子(0.24)接近BinoVotes的0.25

### BinoMOS（Sec. V）
- 将BinoVotes平均得到BinoMOS：X ~ BinoMOS(nv, Y)
- 利用独立二项随机变量之和仍为二项的性质，推导BinoMOS的PMF
- 特殊情况下退化为Beta-Binomial分布

### 三种界限计算方案（Sec. VII）
1. **全数据驱动**：当投票方差信息可用时，直接从数据计算界限
2. **借用方差**：使用其他测试的投票方差信息
3. **BinoVotes模型**：仅需MOS的均值和方差即可计算界限

## 实验关键数据

### 验证规模
- 使用**22个主观测试**结果验证，其中18个包含投票方差信息
- 涵盖语音、音频、视频和多媒体等领域

### 关键图表观察
- **Figure 1**：BinoVotes PMF与10个测试的实际投票分布对比，趋势高度吻合（Bad/Poor/Fair/Good/Excellent分布随MOS变化的形态一致）
- **Figure 3**：PCC上界和RMSE下界随每文件投票数nv的变化曲线——更多投票允许更高PCC和更低RMSE
- 不同真实质量分布（均匀、三角、Beta(2,2)、Beta(2,2.5)）对界限影响较小，RMSE界限几乎不可区分
- **Figure 4**：BinoVotes的总体相关界限与采样相关快速收敛，样本量>20时差异已很小

### 核心结论
- 对18个测试：BinoVotes模型计算的界限与全数据驱动界限高度一致
- 即使投票方差不可用（4个测试），BinoVotes仍能给出合理的界限估计

### 典型数值示例（1-5量表）
- 1个投票者：最小误差可达0.30（真实质量3.3时）
- 2个投票者：最小误差降至0.20
- 3个投票者：最小误差约0.03
- 投票方差函数峰值在量表中央（Y=3时 vr=1.0）

## 亮点与洞察

1. **极简假设下的强结论**：仅需"投票均值收敛于真实质量"一条假设，无需其他MOS不确定性模型
2. **不提出新指标，而是约束已有指标**：保留PCC和MSE这两个广泛使用的指标，提供理论锚点
3. **BinoVotes模型的优雅性**：单参数模型天然满足评分量表的离散性、有限范围、端点零方差等性质
4. **实用价值明确**：当客观估计器的PCC/MSE接近界限时，说明已没有真正的改进空间
5. **数学推导自洽**：从评分量表性质到MOS性质，再到界限公式，逻辑链完整
6. **兼容受试者偏差**：证明了well-behaved MOS等价于well-behaved投票，偏差仅增加投票方差

## 局限与展望

1. **仅限PCC和MSE**：未扩展到Spearman秩相关（SRCC）等其他常用一致性统计量
2. **BinoVotes是简化模型**：对于某些测试场景（如图像质量评估），实际方差缩放因子(0.15)低于BinoVotes的0.25
3. **假设投票独立同分布**：现实中受其序列效应、疲劳等因素影响
4. **未讨论非线性映射对界限的影响**：虽然提到oracle估计器不需要映射，但实际估计器常用非线性映射
5. **聚焦于"总体质量"评级**：对其他评级属性（噪声度等）的适用性有待实证
6. **量表离散性假设**：对于连续量表（如滑块评分）的适用性需要调整

## 相关工作与启发

- 与Hossfeld2011的分类误差率方法互补：后者将客观估计器等效为1/2/3/6/9受试者，本文直接给出PCC/MSE界限
- BinoVotes的方差函数与之前研究发现的抛物线型方差-MOS关系高度一致（28个测试的中位缩放因子0.24 vs 0.25）
- 对多媒体质量评估社区有直接指导意义：帮助判断客观指标是否已触及主观数据的"天花板"
- 对噪声标签学习也有启发：主观评分本质上就是带噪声的标签

## 评分
- 新颖性: ⭐⭐⭐⭐ (从基本数学性质推导界限的角度独特，BinoVotes模型自然优雅)
- 实验充分度: ⭐⭐⭐⭐ (22个真实主观测试验证，覆盖多领域)
- 写作质量: ⭐⭐⭐⭐⭐ (数学推导简洁清晰，逻辑递进，易于跟随)
- 价值: ⭐⭐⭐⭐ (为质量评估领域提供理论基准，实用意义强)

<!-- RELATED:START -->

<div class="related-papers" markdown="1">

## 相关论文

- [\[ACL 2025\] Entailed Between the Lines: Incorporating Implication into NLI](../../ACL2025/others/entailed_between_the_lines_incorporating_implication_into_nli.md)
- [\[ACL 2025\] The Time Scale of Redundancy between Prosody and Linguistic Context](../../ACL2025/others/the_time_scale_of_redundancy_between_prosody_and_linguistic_context.md)
- [\[NeurIPS 2025\] Depth-Bounds for Neural Networks via the Braid Arrangement](../../NeurIPS2025/others/depth-bounds_for_neural_networks_via_the_braid_arrangement.md)
- [\[AAAI 2026\] Improved Runtime Guarantees for the SPEA2 Multi-Objective Optimizer](../../AAAI2026/others/improved_runtime_guarantees_for_the_spea2_multi-objective_optimizer.md)
- [\[NeurIPS 2025\] Tight Lower Bounds and Improved Convergence in Performative Prediction](../../NeurIPS2025/others/tight_lower_bounds_and_improved_convergence_in_performative_prediction.md)

</div>

<!-- RELATED:END -->
