---
title: >-
  [论文解读] Debiased Neural Operators
description: >-
  [ICLR 2027][物理/科学计算][神经算子] 本文提出面向神经算子下游标量泛函推断的半参数去偏框架 DOPE，将神经算子视为算子值冗余函数，利用 Riesz 回归与自动微分构造 Neyman 正交一步去偏估计量，在不规则稀疏观测下消除一阶代入偏差，在药代动力学、2D Darcy 流与真实变压器数据 ETTh1 上相比朴素代入估计将 RMSE 最高降低 35.4% 至 90.8%。
tags:
  - "ICLR 2027"
  - "物理/科学计算"
  - "神经算子"
  - "去偏机器学习"
  - "Neyman 正交估计"
  - "Riesz 回归"
  - "偏微分方程泛函推断"
---

[![在线阅读](https://img.shields.io/badge/%E5%9C%A8%E7%BA%BF%E9%98%85%E8%AF%BB-papernotes.org-1f6feb?style=flat-square&logo=readthedocs&logoColor=white)](https://papernotes.org/ICLR2027/physics/debiased_neural_operators/)  
📖 在 [papernotes.org](https://papernotes.org/ICLR2027/physics/debiased_neural_operators/) 阅读本文：支持目录导航、公式/图表渲染与全站搜索。

# Debiased Neural Operators

**会议**: ICLR 2027  
**arXiv**: [2604.19296](https://arxiv.org/abs/2604.19296)  
**OpenReview**: [https://openreview.net/forum?id=mQdVK1aZXM](https://openreview.net/forum?id=mQdVK1aZXM)  
**代码**: [https://anonymous.4open.science/r/1C71](https://anonymous.4open.science/r/1C71)  
**领域**: 物理/科学计算  
**关键词**: 神经算子, 去偏机器学习, Neyman 正交估计, Riesz 回归, 偏微分方程泛函推断  
**网页版**: [https://papernotes.org/ICLR2027/physics/debiased_neural_operators/](https://papernotes.org/ICLR2027/physics/debiased_neural_operators/)  

## 一句话总结
本文提出面向神经算子下游标量泛函推断的半参数去偏框架 DOPE，将神经算子视为算子值冗余函数，利用 Riesz 回归与自动微分构造 Neyman 正交一步去偏估计量，在不规则稀疏观测下消除一阶代入偏差，在药代动力学、2D Darcy 流与真实变压器数据 ETTh1 上相比朴素代入估计将 RMSE 最高降低 35.4% 至 90.8%。

## 研究背景与动机
神经算子（如 FNO、DeepONet）已成为学习偏微分方程（PDE）解算子的重要工具，能够在不同输入函数（系数场、边界条件或强迫项）下高效预测连续时空域上的解轨迹。但在药物代谢监测、气候极端事件预警、流体通量评估与控制系统稳定性分析等大量科学应用中，决策者真正关心的往往不是完整的解场轨迹本身，而是轨迹的某个标量汇总泛函（functional）——例如曲线下面积（AUC）、超过临床阈值的时间（TAT）、平滑峰值（soft Cmax）或空间超阈值余量。与此同时，真实实验与自适应求解器通常只能在依赖输入的稀疏、不规则位置上获得带噪点观测，既观测不到完整轨迹，也观测不到泛函真值。

面对这一场景，当前几乎唯一的通用做法是“朴素代入估计”（plug-in estimator）：先在稀疏观测上训练一个神经算子代理模型，再直接将目标泛函作用于预测轨迹并取平均。然而，本文指出这种做法存在系统性的一阶代入偏差（plug-in bias）：只要目标泛函是非线性的，或者观测采样分布与目标参考测度存在偏移，神经算子的逼近误差就不会在求平均时自动抵消，而是会通过泛函的 Fréchet 导数线性地传导到最终估计量中。想要获得 $\sqrt{n}$ 级别的统计推断与可靠置信区间，朴素代入法要求神经算子误差收敛速度快于 $o(n^{-1/2})$，这在高维函数空间映射学习中几乎不可能达到。另一方面，经典的半参数正交估计与自动去偏机器学习（Automatic DML）此前仅针对有限维或函数值冗余参数，尚未扩展到“输入为函数、输出也为函数且仅在输入相关不规则点上稀疏观测”的算子值冗余设定。

本文的切入点是将整个神经算子直接建模为高维算子值冗余函数，并把目标泛函在真实解处的一阶 Fréchet 导数转化为条件采样分布下的 Riesz 表示内积，从而仅凭稀疏带噪点残差就能精确重构并抵消一阶代入偏差。**核心 idea：提出模型无关的去偏神经算子框架 DOPE，用交叉拟合联合训练解算子与 Riesz 去偏权重算子（通过变分 Riesz 回归与自动微分 JVP 直接学习，无需显式密度估计与求逆），以加权点残差修正朴素代入预测，将冗余估计误差对泛函偏差的影响严格压低至二阶。**

## 方法详解

### 整体框架
DOPE 面向“输入函数 $A_i$ 已知，但真实解轨迹 $S_0(A_i)$ 仅在 $K_i$ 个依赖输入的稀疏位置 $X_{ik}$ 上有带噪观测 $Y_{ik}$”的场景，目标是在不知道控制 PDE 的前提下，对总体平均泛函 $\theta = \mathbb{E}[g(S_0(A))]$ 或输入条件泛函 $\theta_0(a) = g(S_0(a))$ 进行去偏估计与统计推断。整个流程采用 $J$ 折交叉拟合：先在训练折上用稀疏点观测训练神经解算子，再结合离散泛函的自动微分方向导数通过变分 Riesz 回归训练去偏权重算子；随后在留出折上，将解算子的代入泛函值加上权重算子加权的观测点残差，得到每个样本的 Neyman 正交伪结果，最后取平均即得总体估计（或对残差修正项做二阶段回归得到输入特定预测，亦可无缝接入未标注输入形成 PPI 增强估计）。

```mermaid
%%{init: {'flowchart': {'rankSpacing': 24, 'nodeSpacing': 28, 'padding': 6, 'wrappingWidth': 400}}}%%
flowchart TD
    A["输入函数与稀疏带噪点观测<br/>(A_i, {(X_ik, Y_ik)})"] --> B["交叉拟合划分<br/>训练折 / 留出评估折"]
    B --> C["解算子学习<br/>神经算子拟合稀疏点 MSE"]
    C --> D["自动 Riesz 回归学习去偏权重<br/>变分二次损失 + 自动微分 JVP"]
    D --> E["Neyman 正交一步去偏估计<br/>代入项 + 权重加权点残差"]
    E -->|总体平均泛函| F["跨折平均与 CLT 置信区间<br/>(可选 PPI 融合未标注输入)"]
    E -->|输入特定泛函| G["输入特定条件去偏<br/>二阶段回归学习条件残差修正"]
```

### 关键设计

**1. Neyman 正交一步去偏估计：用加权稀疏点残差抵消一阶代入偏差**

朴素代入估计 $\hat{\theta}_{\mathrm{plug}} = \frac{1}{n}\sum_i g(\hat{S}(A_i))$ 的核心痛点在于，对 $g(\hat{S}(A))$ 在真解 $S_0(A)$ 处做二阶 Fréchet 展开后，偏差中残留了线性一阶项 $\mathbb{E}[\mathrm{D}g_{S_0(A)}(\hat{S}(A)-S_0(A))]$，它随算子误差线性增长且不会自发消去。DOPE 的做法是利用设计重叠假设（参考测度 $\mu$ 对条件采样分布 $\mathbb{P}(\cdot\mid a)$ 绝对连续，逆设计权重 $\xi_0(a)(x)=\mathrm{d}\mu/\mathrm{d}\mathbb{P}(\cdot\mid a)$ 有界），将 Fréchet 导数表示为条件 Hilbert 空间中的 Riesz 表示内积 $\mathrm{D}g_{S_0(a)}(h) = \mathbb{E}[\beta_0(A)(X)h(X)\mid A=a]$。据此构造出样本级一步去偏伪结果：

$$\tilde{\psi}_i = g(\hat{S}(A_i)) + \frac{1}{K_i}\sum_{k=1}^{K_i} \hat{\beta}(A_i)(X_{ik})\big(Y_{ik} - \hat{S}(A_i)(X_{ik})\big)$$

由于在条件期望下 $\hat{\beta}(A)(X)(Y-\hat{S}(A)(X))$ 恰好重构出负的一阶导数项，将其加回代入项即可精确抵消一阶偏差，而 $1/K_i$ 归一化保证了观测点数不同的样本不会扭曲总体分布。交叉拟合下，DOPE 满足 Neyman 正交性，总体偏差仅剩二阶余项 $\|\hat{S}-S_0\|_{L^2(\mathbb{P})}^2 + \|\hat{\beta}-\beta_0\|_{L^2(\mathbb{P})}^2$；这意味着两个神经算子只需达到 $n^{-1/4}$ 级别收敛率即可支持 $\sqrt{n}$ 渐近正态推断与有效 CLT 置信区间。当额外存在 $n_2$ 条完全未标注输入时，代入项可在全部 $n_1+n_2$ 条输入上求平均，而残差修正项在 $n_1$ 条部分观测样本上计算，自然形成面向神经算子的预测驱动推断（PPI）扩展。

**2. 自动 Riesz 回归学习去偏权重：免密度求逆与免解析求导的变分优化**

命题 4.7 揭示了真去偏权重具有清晰的因子分解 $\beta_0(A)(x) = \xi_0(A)(x)\,w_g(S_0(A))(x)$，其中 $w_g$ 刻画目标泛函对解轨迹局部扰动的敏感度，$\xi_0$ 校正输入相关的不规则采样设计。如果按朴素思路先估计条件采样密度 $\mathbb{P}(\cdot\mid A)$ 再取倒数，极易因分母趋近零而数值爆炸，同时复杂非线性泛函的 $w_g$ 也往往难以手工推导。

DOPE 将自动去偏机器学习（Automatic DML）从函数值冗余推广到算子值冗余，直接利用 Riesz 表示元的原始变分刻画构造二次风险目标，用同一神经算子架构参数化 $\beta_\eta$ 并端到端最小化：

$$\hat{\beta}^{(-j)} = \arg\min_{\beta_\eta \in \mathcal{B}} \frac{1}{|I_j^{\mathrm{train}}|}\sum_{i \in I_j^{\mathrm{train}}} \left[\frac{1}{K_i}\sum_{k=1}^{K_i} \beta_\eta(A_i)(X_{ik})^2 - 2\,\mathrm{JVP}(g_m, u_i; b_i)\right] + \lambda \|\eta\|^2$$

其中 $u_i$ 与 $b_i$ 分别是解算子 $\hat{S}^{(-j)}(A_i)$ 和权重算子 $\beta_\eta(A_i)$ 在公共离散网格上的评估向量，线性项 $\mathrm{JVP}(g_m, u_i; b_i) = \left.\frac{\mathrm{d}}{\mathrm{d}t}g_m(u_i+tb_i)\right|_{t=0}$ 仅需一次前向自动微分（Jacobian-vector product）即可算出。该目标隐式强制满足 Riesz 恒等式，彻底绕开密度估计与求逆，仅带来常数倍训练开销；正则强度 $\lambda$ 可直接用留出折的未正则化 Riesz 损失做内部交叉验证选出（无需任何真值权重）。此外，若泛函敏感度 $w_g$ 恰好有解析闭式解，DOPE 还支持结构化参数化 $\hat{\beta}(A)(x)=\hat{\xi}(A)(x)\,w_g(\hat{S}(A))(x)$，进一步降低学习复杂度与方差。

**3. 输入特定条件去偏：二阶段残差回归保留代入预测并消除条件一阶偏差**

除总体平均泛函外，实际科学预测往往需要针对单个新输入函数 $a$ 估计其特定的泛函值 $\theta_0(a) = g(S_0(a))$。若直接对伪结果 $\tilde{\psi}_i$ 做回归容易丢失原代入估计已学到的高精度主趋势，因此 DOPE 先基于交叉拟合提取每个样本的纯残差修正量 $\hat{c}_i = \tilde{\psi}_i - g_m(\hat{S}^{(-j)}(A_i))$，再用一个标量输出神经算子 $\hat{r}$ 以均方误差将其回归到输入函数 $A_i$ 上，最终输出折平均代入预测与学习到的条件修正之和 $\hat{\theta}(a) = \hat{\theta}_{\mathrm{plug}}(a) + \hat{r}(a)$。定理 4.4 证明该条件修正同样保持 Neyman 正交性，将逐输入估计误差中的冗余偏差压低至二阶。

### 损失函数 / 训练策略
- **交叉拟合与主干共享**：主实验采用 2 折交叉拟合（在独立训练/验证/测试划分上拟合冗余模型，测试观测仅进入去偏残差项，绝不参与训练），解算子 $\hat{S}$ 与权重算子 $\hat{\beta}$ 采用完全相同的神经算子主干（主实验为 FNO，消融实验为 DeepONet）。
- **解算子训练**：在训练折上最小化观测位置上的样本内均方误差 $\frac{1}{|I_j^{\mathrm{train}}|}\sum_i \frac{1}{K_i}\sum_k (Y_{ik}-S(A_i)(X_{ik}))^2$。
- **优化超参**：所有模型均使用 Adam 优化器，学习率 $10^{-3}$、权重衰减 $10^{-5}$、batch size 8、最多 20 个 epoch；药代动力学（PK）任务 FNO 为 3 层 12 模态 32 隐通道（$\lambda_{\mathrm{Riesz}}=0.001$），2D Darcy 流 FNO 为 3 层 $8\times 8$ 模态 24 隐通道（$\lambda_{\mathrm{Riesz}}=0.01$）。所有实验均在 50 次独立随机种子上取平均。

## 实验关键数据

### 主实验
论文在药代动力学（PK，1D ODE 浓度轨迹，$K=24$ 稀疏观测）、2D 椭圆 Darcy 流 PDE（$17\times 17$ 网格，$K=24$ 自适应逆能量采样，平滑超阈值余量泛函）以及真实世界电力变压器数据集 ETTh1（96 小时历史预测未来 24 小时油温，仅保留 $K=8$ 个观测点）上对比了朴素代入法（Plug-in）、使用真值逆设计权重的纯观测基线（Observation-only）与 DOPE。

**表 1：药代动力学（PK）与 ETTh1 真实数据上的总体泛函估计 RMSE $\pm$ SE**（PK 指标 $\times 100$，50 次重复平均；节选代表性采样不规则度 $\rho$，其中 $\rho=0$ 为均匀采样、$\rho=1$ 为强集中采样）

| 数据集与泛函 | 采样设置 $\rho$ | Plug-in | Observation-only (oracle $\xi_0$) | DOPE (ours) | DOPE (structured $w_g$) | 相对 Plug-in 提升 |
|---|---|---|---|---|---|---|
| PK - AUC ($\times 100$) | $\rho=0.0$ | $1.12 \pm 0.09$ | $0.72 \pm 0.06$ | $0.72 \pm 0.06$ | $0.72 \pm 0.06$ | 35.4% |
| PK - AUC ($\times 100$) | $\rho=0.5$ | $1.06 \pm 0.10$ | $0.85 \pm 0.08$ | $0.75 \pm 0.06$ | $0.75 \pm 0.06$ | 29.6% |
| PK - AUC ($\times 100$) | $\rho=1.0$ | $0.97 \pm 0.10$ | $0.87 \pm 0.10$ | $0.75 \pm 0.07$ | $0.75 \pm 0.07$ | 22.8% |
| PK - TAT ($\times 100$) | $\rho=0.0$ | $0.94 \pm 0.08$ | $0.66 \pm 0.06$ | $0.65 \pm 0.06$ | $0.65 \pm 0.06$ | 30.3% |
| PK - TAT ($\times 100$) | $\rho=0.5$ | $0.87 \pm 0.08$ | $0.90 \pm 0.08$ | $0.68 \pm 0.06$ | $0.67 \pm 0.06$ | 21.3% |
| PK - TAT ($\times 100$) | $\rho=1.0$ | $0.86 \pm 0.08$ | $1.21 \pm 0.09$ | $0.71 \pm 0.06$ | $0.70 \pm 0.06$ | 18.1% |
| ETTh1 - AUC | $\rho=0.0$ | $1.226 \pm 0.043$ | — | $0.112 \pm 0.010$ | — | 90.8% |
| ETTh1 - AUC | $\rho=1.0$ | $1.976 \pm 0.094$ | — | $0.638 \pm 0.094$ | — | 67.7% |
| ETTh1 - Soft Cmax | $\rho=0.0$ | $1.171 \pm 0.041$ | — | $0.239 \pm 0.014$ | — | 79.6% |
| ETTh1 - Soft Cmax | $\rho=1.0$ | $2.212 \pm 0.117$ | — | $0.874 \pm 0.149$ | — | 60.5% |

**表 2：2D Darcy 流平滑超阈值泛函估计与输入特定泛函估计结果**（RMSE $\pm$ SE $\times 10^4$，50 次重复平均；$\kappa$ 越大阈值过渡越陡峭）

| 任务类型 | 平滑参数 $\kappa$ | Plug-in | DOPE (ours) | 相对 Plug-in 提升 |
|---|---|---|---|---|
| Darcy 总体平均泛函 | $\kappa=0.0$ | $0.59 \pm 0.06$ | $0.45 \pm 0.06$ | 23.5% |
| Darcy 总体平均泛函 | $\kappa=0.4$ | $0.41 \pm 0.05$ | $0.33 \pm 0.05$ | 19.3% |
| Darcy 总体平均泛函 | $\kappa=0.8$ | $0.30 \pm 0.04$ | $0.26 \pm 0.05$ | 14.2% |
| Darcy 总体平均泛函 | $\kappa=1.0$ | $0.26 \pm 0.04$ | $0.23 \pm 0.05$ | 11.7% |
| Darcy 输入特定泛函 | $\kappa=0.0$ | $1.678 \pm 0.127$ | $1.535 \pm 0.112$ | 8.5% |
| Darcy 输入特定泛函 | $\kappa=0.4$ | $1.126 \pm 0.096$ | $1.038 \pm 0.087$ | 7.8% |
| Darcy 输入特定泛函 | $\kappa=1.0$ | $0.634 \pm 0.068$ | $0.591 \pm 0.064$ | 6.7% |

### 消融实验
论文围绕局部偏差阶数、主干通用性（DeepONet）、置信区间覆盖率与 PPI 未标注样本扩展做了系统消融与机制验证。

| 消融/分析维度 | 对比配置 | 关键指标结果 | 说明 |
|---|---|---|---|
| 冗余误差扰动阶数（PK TAT） | Plug-in vs. DOPE | 对数-对数斜率：Plug-in $1.16 \pm 0.03$；DOPE 仅扰动 $S_0$ 为 $2.03 \pm 0.25$，联合扰动 $(S_0,\beta_0)$ 为 $2.02 \pm 0.12$ | 直接验证 Plug-in 为一阶线性偏差，DOPE 为二阶二次偏差 |
| 主干架构替换（PK, DeepONet, $\rho=0.5$） | Plug-in vs. DOPE | AUC：$1.77 \pm 0.15 \to 0.84 \pm 0.07$（-52.6%）；TAT：$7.05 \pm 0.18 \to 6.49 \pm 0.11$（-7.9%） | 换用 DeepONet 后 DOPE 在全部 18 组设置仍稳定优于 Plug-in |
| 95% CLT 置信区间覆盖率（PK AUC） | Plug-in vs. DOPE | Plug-in 覆盖率 0.68–0.88；DOPE 覆盖率 0.90–0.96（跨全部 9 个 $\rho$） | Plug-in 因偏差严重欠覆盖，DOPE 接近名义 95% 水平 |
| 采样集中度对推断稳定性影响（$\rho: 0\to 1$） | Riesz 误差 vs. 最终得分方差 | Riesz RMSE 上升 109%–153%，但去偏得分方差仅增 0.28%–3.57%，CI 长度仅增 0.08%–1.47% | 正交结构吸收了大部分 Riesz 估计误差 |
| PPI 融合未标注输入（PK AUC, $n_2: 0\to 4096$） | Plug-in vs. DOPE | Plug-in RMSE $1.06 \to 0.77$（-26.9%）；DOPE RMSE $0.72 \to 0.30$（-58.6%） | 结合大量廉价未标注输入时，DOPE 增益远大于 Plug-in |
| 输入特定泛函预测（PK, FNO） | Plug-in vs. DOPE | AUC 降低 8.2%–10.0%（如 $\rho=0.375$：$2.41 \to 2.17$）；TAT 降低 5.4%–8.0% | 二阶段条件残差回归在全部 18 组设置均带来一致增益 |

### 关键发现
- **超越带真值权重的纯观测估计**：在 PK 数据集强不规则采样（$\rho=1$）下，即便 Observation-only 基线拥有真值逆设计权重 $\xi_0$，DOPE 仍将 AUC 和 TAT 的 RMSE 分别再降低 14.4% 和 41.8%，证明将神经算子全局归纳偏置与正交点残差结合优于单靠稀疏观测插值或单靠代理模型。
- **对 Riesz 正则化高度不敏感**：在 PK TAT（$\rho=0.5$）上将正则系数 $\lambda$ 从 $10^{-3}$ 增至 $1$ 时，Riesz 估计 RMSE 翻倍以上（0.452 增至 0.938），而最终 DOPE 估计 RMSE 仅从 0.00628 缓升至 0.00785，且内部交叉验证可自动避开过度正则化。
- **等价数值求解器预算可观**：在 PK 基准上，DOPE 仅用 256 条测试轨迹的稀疏带噪观测，其精度和等宽置信区间覆盖率就相当于直接运行 166–355 次（精度）或 192–512 次（覆盖率）完整数值 PDE/ODE 求解的蒙特卡洛估计。
- **DeepONet 上的 TAT 性能差距**：当主干换为 DeepONet 时，TAT 上 DOPE（6.49）与 Oracle $\beta_0$（0.97）之间仍有明显差距，说明当主干本身对非线性阈值区域拟合较差时，二阶交叉误差项依然会制约最终收益。

## 亮点与洞察
- **把神经算子当成“算子值冗余参数”的视角转换**：这篇论文最让人“啊哈”的地方在于没有试图把神经算子本身训得更准，而是承认无限维函数空间逼近必然存在慢收敛误差，并用半参数统计的 Neyman 正交化把算子误差从一阶压到二阶。这种思路对所有“先学代理模型、再算非线性下游指标”的科学计算管线都具有直接启发。
- **用一次前向 JVP 把无限维 Riesz 回归落地**：直接计算泛函的 Fréchet 导数听起来高度抽象，但本文将其转化为离散网格上的标量图求导 $\mathrm{JVP}(g_m, u_i; b_i)$，既不需要手工推导 $w_g$，也彻底绕开了不稳定的条件密度估计与求逆，工程实现简洁且通用。
- **无缝对接 Prediction-Powered Inference (PPI)**：科学模拟中“生成输入条件便宜、获取真实观测昂贵”是常态，DOPE 的一步估计天然允许代入项在海量未标注输入上降方差、残差项在少量标注样本上纠偏，相比只用“是否观测”信息的标准 PPI，还能同时利用“在哪里观测”的空间/时间采样结构。

## 局限与展望
- **依赖一致冗余估计与正重叠假设**：作者明确指出，尽管 DOPE 无需知道控制 PDE，其二阶偏差保证仍要求解算子 $\hat{S}$ 能一致逼近真解（无严重结构误设）以及满足设计重叠假设（$\xi_0$ 有界）；在极端稀疏或存在观测盲区的非重叠采样下，Riesz 权重方差可能显著增大。
- **目标泛函需二阶 Fréchet 可微**：理论推导依赖泛函在真解邻域内二次 Fréchet 可微，对于硬阈值指示函数或精确最大值（如硬 TAT、硬 Cmax）需先做平滑近似（如 sigmoid 或 log-sum-exp），而平滑近似本身会引入额外的近似偏差权衡。
- **实验规模与物理复杂度仍偏轻量**：主实验仅涵盖 1D 药代动力学 ODE、$17\times 17$ 网格的 2D 稳态 Darcy 流和 24 步 ETTh1 时序，尚未在三维湍流（Navier-Stokes）、多物理场耦合或高维非结构化网格上验证 Riesz 权重算子的训练稳定性与计算开销；此外，输入特定去偏（Algorithm 2）的最终精度还依赖二阶段回归器 $\hat{r}$ 的拟合能力。

## 相关工作与启发
- **vs 朴素神经算子代入法（FNO / DeepONet）**：传统神经算子聚焦于降低全场解轨迹的 $L^2$ 逼近误差，下游泛函只能直接代入评估并承受一阶偏差；DOPE 与架构完全正交，可直接套在任意已训练的 FNO/DeepONet 之上，以额外训练一个同构 Riesz 算子的常数开销换取二阶偏差和有效置信区间。
- **vs 端到端参数到观测量映射（Huang et al., 2025）**：端到端方法直接从输入函数预测标量观测量，但前提是训练集中必须具备完整的泛函真值标签 $g(S_0(A_i))$；DOPE 解决的是互补且更贴近实验现实的监督形态——仅给定轨迹上的稀疏带噪点观测，无需完整解场或泛函真值即可完成去偏估计。
- **vs 自动去偏机器学习（Automatic DML / RieszNet）**：Chernozhukov 等人通过 Riesz 回归实现了有限维和函数值冗余参数的自动去偏，但假定数据是常规表格或低维函数输入；DOPE 将这一变分框架推进到函数空间到函数空间的算子值冗余，并利用自动微分 JVP 处理任意可微网格泛函。

## 评分
- 新颖性: ⭐⭐⭐⭐⭐ 首次将半参数 Neyman 正交去偏与自动 Riesz 回归系统性地引入神经算子领域，问题定义精准且理论框架优雅。
- 实验充分度: ⭐⭐⭐⭐ 覆盖 1D ODE、2D PDE 与真实时序数据，涵盖局部偏差斜率、CI 覆盖率、DeepONet 主干和 PPI 扩展，但 PDE 网格分辨率（$17\times 17$）与物理系统规模仍较基础。
- 写作质量: ⭐⭐⭐⭐⭐ 动机清晰、符号体系严谨，正文直觉与附录完整证明及算法伪代码配合紧密，极易复现。
- 价值: ⭐⭐⭐⭐⭐ 为“神经算子 + 下游科学决策指标”提供了模型无关的统计纠偏与不确定性量化工具，具有很强的跨学科迁移潜力。

<!-- RELATED:START -->

<div class="related-papers" markdown="1">

## 相关论文

- [\[ICLR 2026\] Adaptive Mamba Neural Operators](../../ICLR2026/physics/adaptive_mamba_neural_operators.md)
- [\[NeurIPS 2025\] Towards Universal Neural Operators through Multiphysics Pretraining](../../NeurIPS2025/physics/towards_universal_neural_operators_through_multiphysics_pretraining.md)
- [\[ICML 2026\] Generative Neural Operators Through Diffusion Last Layer](../../ICML2026/physics/generative_neural_operators_through_diffusion_last_layer.md)
- [\[ICLR 2026\] Extending Fourier Neural Operators for Modeling Parameterized and Coupled PDEs](../../ICLR2026/physics/extending_fourier_neural_operators_for_modeling_parameterized_and_coupled_pdes.md)
- [\[ICML 2026\] EqGINO: Equivariant Geometry-Informed Fourier Neural Operators for 3D PDEs](../../ICML2026/physics/eqgino_equivariant_geometry-informed_fourier_neural_operators_for_3d_pdes.md)

</div>

<!-- RELATED:END -->
