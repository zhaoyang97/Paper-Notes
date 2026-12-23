---
title: >-
  [论文解读] VESPER: Online Learning of Free Energies with a Multi-Tempered Variational Objective
description: >-
  [ICLR 2027][物理/科学计算][自由能学习] 本文提出 VESPER，通过一个对所有回火层级共享同一物理自由能极小值点的凸变分目标，将偏置分子动力学采样、持久辅助集体变量随机游走与神经网络自由能在线学习耦合为单一优化问题，在多肽、表面催化反应和 17 维 Chignolin 折叠探索上实现了高精度重建与高效越垒采样。
tags:
  - "ICLR 2027"
  - "物理/科学计算"
  - "自由能学习"
  - "增强采样"
  - "分子动力学"
  - "变分目标"
  - "多温度回火"
---

[![在线阅读](https://img.shields.io/badge/%E5%9C%A8%E7%BA%BF%E9%98%85%E8%AF%BB-papernotes.org-1f6feb?style=flat-square&logo=readthedocs&logoColor=white)](https://papernotes.org/ICLR2027/physics/vesper_online_learning_of_free_energies_with_a_multi-tempered_variational_object/)  
📖 在 [papernotes.org](https://papernotes.org/ICLR2027/physics/vesper_online_learning_of_free_energies_with_a_multi-tempered_variational_object/) 阅读本文：支持目录导航、公式/图表渲染与全站搜索。

# VESPER: Online Learning of Free Energies with a Multi-Tempered Variational Objective

**会议**: ICLR 2027  
**arXiv**: [2611.00401](https://arxiv.org/abs/2611.00401)  
**OpenReview**: [https://openreview.net/forum?id=0zKvHiBU5l](https://openreview.net/forum?id=0zKvHiBU5l)  
**代码**: [https://github.com/JayLKap/vesper](https://github.com/JayLKap/vesper)  
**领域**: 物理/科学计算  
**关键词**: 自由能学习, 增强采样, 分子动力学, 变分目标, 多温度回火  
**网页版**: [https://papernotes.org/ICLR2027/physics/vesper_online_learning_of_free_energies_with_a_multi-tempered_variational_object/](https://papernotes.org/ICLR2027/physics/vesper_online_learning_of_free_energies_with_a_multi-tempered_variational_object/)  

## 一句话总结
本文提出 VESPER，通过一个对所有回火层级共享同一物理自由能极小值点的凸变分目标，将偏置分子动力学采样、持久辅助集体变量随机游走与神经网络自由能在线学习耦合为单一优化问题，在多肽、表面催化反应和 17 维 Chignolin 折叠探索上实现了高精度重建与高效越垒采样。

## 研究背景与动机
在物理、化学与生物分子模拟中，计算一组低维集体变量（collective variables, CVs）上的自由能面是理解构象转变和化学反应机理的核心任务。与标准机器学习不同，分子动力学（MD）虽然已知微观势能函数 $U(x)$，但并不存在现成的平衡态边缘分布训练集：直接积分 MD 往往被困在亚稳态盆地中，因为跨越高自由能势垒需要微秒至毫秒级时间，而积分步长受限于飞秒尺度。因此，自由能学习天然与增强采样耦合在一起，模型必须在自身尚未学好时就充当偏置势去加速模拟，以源源不断地生成新训练数据。

现有增强采样与神经自由能方法在这一耦合问题上各自面临结构性瓶颈。扩展变量类方法（如 TAMD、d-AFED）通过硬弹簧将集体变量耦合到高温辅助变量，依赖辅助坐标与微观坐标之间的绝热时间尺度分离才能还原物理自由能，既引入耦合参数调优又限制了采样效率。变分增强采样（VES）及其神经版本虽然给出了变分视角，但学习的是面向递归更新目标分布的偏置势，需要额外的自由能递推估计与数值积分或蒙特卡洛求期望。另一方面，经典的多温度副本交换或并行回火虽然能借助高温层加速越垒，但在能量模型训练中通常只有未回火的物理层能直接提供梯度，高温层的数据若要参与训练必须经过高方差的重要性重加权，难以同时兼顾低能盆地精度与高能垒区域覆盖。

本文从变分泛函的数学结构切入，发现可以在任意回火因子 $\alpha \in [0, 1]$ 下构造关于自由能本身呈凸性的单层目标函数，且所有层级的全局极小值点都精确重合于真实的物理自由能 $G_\star$（相差一个加性常数）。**核心 idea：用所有回火层级共享同一物理极小值点的多温变分目标统一训练单个神经自由能模型 $G_\theta$，通过偏置 MD 物理种群与 CV 空间持久辅助种群的参数梯度差在线更新参数，并借助仅依赖学得自由能差的副本交换加速跨垒探索，无需跨层重加权或绝热分离假设。**

## 方法详解

### 整体框架
VESPER 将自由能面表示为一个可微神经网络 $G_\theta(s)$（实现中采用周期嵌入的 SIREN 或 MLP），并在 $K$ 个不同回火系数 $0 \le \alpha_1 < \dots < \alpha_K \le 1$ 的层级上并行运行。每个层级维护两组共享同一参数 $\theta$ 的游走者：物理游走者在微观构型空间受原始势能与模型偏置共同驱动，辅助游走者直接在低维 CV 空间受回火后的模型势能驱动；相邻层级之间定期仅凭 CV 空间中的自由能差执行副本交换，随后每层利用两组种群的梯度差（必要时经批量内重要性重加权与信赖域控制）直接累加更新共享参数 $\theta$。

```mermaid
%%{init: {'flowchart': {'rankSpacing': 24, 'nodeSpacing': 28, 'padding': 6, 'wrappingWidth': 400}}}%%
flowchart TD
    A["输入：微观势能 U(x)、CV 映射 s(x)<br/>与多温回火阶梯 α_1 < ... < α_K"] --> B["双种群在线耦合采样<br/>物理 MD 偏置采样 + CV 空间持久辅助游走"]
    B --> C["无微观势评估的副本交换<br/>相邻层级仅凭 G_θ 差值按 Metropolis 交换"]
    C --> D["多温变分目标<br/>各层级原生梯度直接加权汇总，无需跨层重加权"]
    D --> E["重要性重加权批量复用与稳定控制<br/>信赖域 / ESS 监控 + 多步参数更新"]
    E -->|更新后的 G_θ 反馈偏置力与辅助势| B
    E -->|收敛后 SWA / EMA 读出| F["输出：共享物理自由能面 G_θ(s)"]
```

### 关键设计

**1. 多温变分目标：让不同平坦化程度的回火层级无重加权地共同训练同一物理自由能**

传统多温度采样中，强平坦化层级虽然极易跨越势垒，但采样到的分布是回火后的 $p^{\alpha}$，无法直接与物理层数据混合训练。VESPER 为每个辅助逆温 $\hat{\beta}_k = \alpha_k \beta$ 定义如下变分泛函：

$$\mathcal{L}_{\hat{\beta}}[G] = \frac{1}{\hat{\beta}}\log\int_{\mathcal{S}} e^{-\hat{\beta} G(s)}\,\mathrm{d}s + \frac{1}{\beta - \hat{\beta}}\log\int_{\mathcal{X}} e^{(\beta - \hat{\beta}) G(s(x))}\varrho(x)\,\mathrm{d}x$$

泛函的第一项对应 CV 空间中回火模型分布 $P_{G,\hat{\beta}}(s) \propto e^{-\hat{\beta}G(s)}$ 的对数配分函数，第二项对应经模型偏置后的微观分布 $\nu_{G,\hat{\beta}}(x) \propto e^{(\beta-\hat{\beta})G(s(x))}\varrho(x)$ 的对数配分函数。对 $G$ 求一阶变分可知，驻点恰好出现在两个 CV 边缘分布相等之时，此时回火指数 $\hat{\beta}$ 精确抵消，唯一解就是物理自由能 $G_\star(s) = -\beta^{-1}\log p(s)$（加任意常数）；二阶变分由两者的方差正加权组成，因而泛函严格关于 $G$ 呈凸性。在极小值点处，两种群都采样同一平坦分布 $\pi_\alpha \propto p^\alpha$，有效势垒缩小为原来的 $\alpha$ 倍。

由于每个层级 $\alpha_k \in [0, 1]$（含 $\alpha=1$ 的最大似然端点和紧域上 $\alpha=0$ 的均匀端点）都拥有完全相同的全局极小值点，将各层泛函按正权重 $c_k$ 线性叠加得到的总目标 $\mathcal{L}_{\text{VESPER}}[G] = \sum_{k=1}^K c_k \mathcal{L}_{\hat{\beta}_k}[G]$ 依然是凸的且以 $G_\star$ 为共同极小值。在极小值附近，超额损失近似等于 $\frac{\beta}{2}\sum_k c_k \mathrm{Var}_{\pi_{\alpha_k}}(G - G_\star)$，这意味着层级权重和回火指数只改变不同能量区域的误差权重而不改变学习目标：强回火层负责把高能垒与过渡区压平并纳入训练，弱回火层或物理层负责锁紧低能盆地精度与 KL 散度上界，彻底免除了跨层重要性重加权。

**2. 双种群在线耦合采样：在无先验数据集与无绝热分离的前提下估计变分梯度**

单层目标对参数 $\theta$ 的梯度具有极其简洁的对比散度形式，无需知道真实的边缘密度 $p(s)$：

$$\nabla_\theta \mathcal{L}_{\hat{\beta}_k}[G_\theta] = \mathbb{E}_{\nu_{G_\theta,k}}\!\left[\nabla_\theta G_\theta(s(x))\right] - \mathbb{E}_{P_{G_\theta,k}}\!\left[\nabla_\theta G_\theta(s)\right]$$

为在线估计这两项期望，VESPER 在每个层级同时演化两类朗之万动力学：物理游走者在微观势 $U(x) - (1-\alpha_k)G_\theta(s(x))$ 下运行，通过链式法则将神经网络梯度映射为原子偏置力；辅助游走者则直接在 $D$ 维 CV 空间中受回火势 $\alpha_k G_\theta(s)$ 驱动，并在参数更新之间保持状态持久（类似 Persistent Contrastive Divergence）。由于辅助游走者只生活在低维 CV 空间且每步仅需一次轻量网络前向/反向，数量可轻松设至 $10^4$–$10^5$，整体计算开销仍由偏置 MD 主导。

与 TAMD/d-AFED 用硬弹簧连接物理与辅助坐标不同，VESPER 中两类种群仅通过共享参数 $\theta$ 交互，因此无需令辅助坐标比微观运动慢得多的绝热极限。作者还在过阻尼连续时间设定下证明了条件收敛定理：在满足对数 Sobolev 不等式（LSI）与 Polyak–Łojasiewicz（PL）条件且学习率低于由 LSI 常数与梯度界决定的阈值时，目标误差与加权 KL 采样滞后之和以指数速率同步衰减。

**3. 无微观势评估的副本交换：借低维自由能差在阶梯间搬运越垒构型**

虽然共同极小值性质并不强制要求层级之间通信，但弱回火层（尤其是 $\alpha=1$ 的物理层）自身仍可能困在初始盆地。VESPER 在参数更新间隙固定 $G_\theta$，对相邻层级 $i, j$ 的物理构型（或辅助构型）提议对称交换，其 Metropolis 接受率为：

$$A_x(x^i, x^j) = \min\!\left\{1,\; \exp\!\left[(\hat{\beta}_i - \hat{\beta}_j)\bigl(G_\theta(s(x^i)) - G_\theta(s(x^j))\bigr)\right]\right\}$$

因为所有物理副本共享相同的微观势能 $U(x)$ 和热浴逆温 $\beta$，微观能量项与动量麦克斯韦因子在接受率中完全抵消。结果，一次副本交换判定只需要查询两次低维神经网络 $G_\theta$，完全不触发昂贵的微观势能或机器学习势评估；且在固定 $G_\theta$ 下，该交换核严格满足关于乘积分布 $\prod_k \nu_{G_\theta, k}$ 的细致平衡，保持了总体梯度估计的无偏性。

**4. 重要性重加权批量复用与稳定控制：提升 MD 样本利用率并抑制在线训练震荡**

由于分子动力学步进远比神经网络反传昂贵，每个 epoch 只做一次参数更新会造成采样浪费。VESPER 在一个 epoch 内冻结由旧模型 $G_{\theta_0}$ 生成的物理与辅助批次，连续执行多步（如 80–100 步）参数更新，并在每步中用批量内自归一化重要性权重 $w^{(x)} = e^{(\beta-\hat{\beta}_k)(G_\theta - G_{\theta_0})\circ s}$ 与 $w^{(s)} = e^{-\hat{\beta}_k(G_\theta - G_{\theta_0})}$ 校正分布偏移。

为防止参数漂移过大导致权重坍缩，算法施加了三道信赖域保护：监控对数权重的 95% 分位数（软阈值 $\delta=5$，超出时将步长按 $1/q^2$ 衰减）、最大值（硬阈值 $\delta_{\mathrm{hard}}=8$）以及归一化有效样本量（ESS 下限 $0.2$），一旦触碰硬阈值或 ESS 下限立即终止内循环并采样新轨迹。此外，模型训练采用解耦权重衰减的 AdamW（多肽体系辅以 cautious mask 屏蔽非下降方向坐标），并在最终评估时使用尾部检查点平均（SWA）或参数指数移动平均（EMA）平滑在线随机波动。

### 损失函数 / 训练策略
总优化目标为各层级变分泛函的正加权和 $\mathcal{L}_{\mathrm{VESPER}}[G_\theta] = \sum_{k=1}^K c_k \mathcal{L}_{\hat{\beta}_k}[G_\theta]$，其中 $\sum_k c_k = 1$（分子实验默认等权），每个 epoch 交替执行偏置 MD/辅助采样、相邻层副本交换与带重要性重加权的内循环优化。若已有平衡态样本 $x^* \sim \varrho$，物理项还可直接替换为对已有数据的自归一化指数加权梯度，实现离线轨迹与在线采样的无缝衔接。

各分子体系的网络与关键超参配置如下：丙氨酸二肽（ADP）采用单隐层宽 32 的周期嵌入 SIREN（$\omega_0=16$），四层阶梯 $\alpha=(0.1, 0.05, 0.02, 0.01)$，每层 $10^4$ 辅助游走者，配样本触发式学习率与内循环衰减控制器，读出采用末尾 8 个检查点的 SWA；丙氨酸四肽（ATP，3/6 CV）采用宽 $(14, 4)$ 的 SIREN（仅 163/247 参数），恒定步长训练并用末尾 10 个检查点 SWA；Ni(511) 甲烷脱氢（3 CV，Allegro 机器学习势）使用单层 $\alpha=0.05$、$6.5\times 10^4$ 辅助游走者及 0.9 衰减的 EMA 读出；Chignolin（17 CV，显式水）采用宽 $(48, 24)$ 的 SIREN（2,881 参数）、12 层几何阶梯 $\alpha \in [1, 1/18]$、每层 $10^5$ 辅助游走者，仅使用新鲜样本训练以保证高维稳定性。

## 实验关键数据

### 主实验
下表汇总了本文在解析势能面（Müller–Brown 与 2–100 维四势阱）及标准分子基准（显式水丙氨酸二肽 ADP）上的核心定量对比结果。

| 基准与指标 | VESPER (L-RE) | VESPER (最佳单层 / 单层对照) | 代表基线 / 之前 SOTA | 说明 |
|---|---|---|---|---|
| Müller–Brown $D_{\mathrm{KL}}$ ($t=80$) | $0.017 \pm 0.013$ | $0.010 \pm 0.008$ ($\alpha=0.5$) | $0.82 \pm 1.14$ ($\alpha=1$ 无偏置) | 阶梯兼顾盆地 KL 与全域 RMSE（RMSE $240.0 \pm 1.2$，距最低值 $<1\%$） |
| 4-Well $d=50$ NRMSE / $D_{\mathrm{KL}}$ | $0.19 \pm 0.01$ / $0.41 \pm 0.04$ | $0.24 \pm 0.04$ / $0.60 \pm 0.09$ ($\alpha=0.5$) | — | 固定四层阶梯在总游走者预算相同时超越最佳单层 |
| 4-Well $d=100$ NRMSE / $D_{\mathrm{KL}}$ | **$0.32 \pm 0.21$** / **$2.30 \pm 2.40$** | $0.42 \pm 0.05$ / $2.40 \pm 0.23$ ($\alpha=0.5$) | $0.40 \pm 0.19$ / $3.49 \pm 2.41$ (L-NRE) | 高维下副本交换阶梯取得最低均值误差 |
| ADP 10 ns RMSE (kJ/mol) | **$2.02 \pm 0.24$** | $2.19 \pm 0.02$ ($\alpha=0.01$) | $2.04 \pm 0.51$ (S-CFF) / $2.61 \pm 0.22$ (MetaD) / $4.72 \pm 0.25$ (VES) | 达到最强基线 S-CFF 同等精度且方差更低；$\alpha=1$ 误差 $13.27 \pm 0.26$ |
| ADP 持续低于化学精度时间 ($<1$ kcal/mol) | 1.8–1.9 ns | ~2.0 ns ($\alpha=0.01$) | 1.3–1.4 ns (MetaD / S-CFF) | 约 2 ns 内稳定进入化学精度区间并保持至 10 ns |

在更复杂的高维与反应体系上：
- **丙氨酸四肽（ATP，3 CV vs 6 CV）**：四层交换阶梯在 3 维与 6 维模型投影到 $(\phi_1,\phi_2), (\phi_1,\phi_3), (\phi_2,\phi_3)$ 三个二维玻尔兹曼边缘面上的 $r^2$ 分别达到 **0.951、0.895、0.890**（对应 RMSE 为 5.5、8.1、7.5 kJ/mol），验证了升维后的自洽性。
- **Ni(511) 甲烷催化脱氢（3 CV，Allegro MLIP，700 K）**：单层 $\alpha=0.05$ 在 7.5 ns 内直接学出三维联合自由能面，二维边缘面还原了物理吸附盆地、解离盆地与过渡区；在可微神经表面上用弦方法结合约束梯度流寻路，测得反应物到鞍点自由能垒为 **$1.12 \pm 0.25$ eV**，与二维参考一致，且自动将鞍点定位于台阶边缘原子（$S_1 \approx 0.65$，台阶位于 $S_1 \approx 0.70$）。
- **Chignolin 显式水折叠（17 CV，12 层阶梯，26.2 ns/副本）**：四次独立运行的前 25 ns 内共观测到 **48 次解折叠与 9 次重折叠事件**，相邻层交换接受率 30%–93%，无偏置物理层保持 99.3% 折叠占据率，且无偏置辅助游走者在 $(\psi_3, \psi_4)$ 二面角边缘面上的极小值与无偏置 MD 仅偏差 0.07 rad。

### 消融实验
下表对比了回火强度、副本交换（L-RE vs L-NRE）以及游走者数量在代表性体系上的影响。

| 体系与配置 | 关键指标 | 说明 |
|---|---|---|
| ADP — VESPER L-RE (4 层+交换) | RMSE $2.02 \pm 0.24$ kJ/mol | 最低终点误差，1.8–1.9 ns 达化学精度 |
| ADP — VESPER L-NRE (4 层无交换) | RMSE $2.05 \pm 0.09$ kJ/mol | 低维简单体系上无交换已很强，且方差最小 |
| ADP — VESPER 单层 ($\alpha=0.01$) | RMSE $2.19 \pm 0.02$ kJ/mol | 单强回火层即可准确重建，但略逊于阶梯 |
| ADP — VESPER 单层 ($\alpha=1$, 无偏置) | RMSE $13.27 \pm 0.26$ kJ/mol | 游走者困在初始盆地，无法探索全局 |
| ATP 6-CV — L-RE / L-NRE / 单层 ($\alpha=0.01$) | 5 vs 10 ns 相关性 $r$: $0.913\pm 0.012$ / $0.941\pm 0.028$ / $0.804\pm 0.179$ | 高维下多层学习显著提升时间一致性与运行稳定性 |
| Müller–Brown 游走者数 ($1 \to 10^4$, $\alpha=0.25$) | 玻尔兹曼加权 RMSE: $1.948 \to 0.377 \to 0.169 \to 0.104 \to 0.070\,k_BT$ | 增大种群规模单调降低自由能误差（平坦基线 1.281） |
| 4-Well $d=100$ — L-RE vs L-NRE (主预算) | NRMSE $0.32 \pm 0.21$ vs $0.40 \pm 0.19$；$D_{\mathrm{KL}}$ $2.30$ vs $3.49$ | 最高维困难探索中，副本交换带来最显著增益 |

### 关键发现
- **回火是探索的前提，多层阶梯则解决“盆地精度 vs 高能区覆盖”的权衡**：在 Müller–Brown 上，$\alpha=1$ 因困在单盆地导致 $D_{\mathrm{KL}}$ 恶化至 0.82；极强回火（$\alpha=0.05$）全域 RMSE 最低但盆地 $D_{\mathrm{KL}}$ 升高至 0.102；而多温阶梯无需为不同维度重选 $\alpha$，即可在两项指标间取得平衡。
- **多温学习本身的正则稳定作用有时比副本交换本身更基础**：在 ATP 6-CV 和 4-Well 中等维度（$d=25, 50$）上，无交换阶梯 L-NRE 的时间相关性与误差甚至略好于或持平 L-RE，说明“多层共享同一极小值点联合贡献梯度”本身就能稳定高维神经自由能学习；而副本交换的决定性优势集中在 $d=100$ 四势阱和 17-CV Chignolin 这类最难越垒的体系中。
- **计算预算需按总 MD 账本公平看待**：$K$ 层阶梯在相同每副本模拟时长下消耗 $K$ 倍总 MD 步数（如 ADP 阶梯为 40 ns 累计 MD，Chignolin 12 层为 314.4 ns 累计 MD），因此低维简单体系单层已足够划算，多层阶梯的价值主要体现在免调 $\alpha$ 和高维复杂构象空间。

## 亮点与洞察
- **多温共同极小值点的简洁数学构造**：通过将两个对数配分函数分别配以 $1/\hat{\beta}$ 和 $1/(\beta-\hat{\beta})$ 系数，使任意回火指数在驻点处精确抵消、全部收敛到真实物理自由能。这种“改误差加权不改最优解”的变分设计，把多温度并行采样从纯粹的采样技巧升级为了无偏的多视角联合训练目标。
- **将神经 VES、负指数 PS-CD 与 Rényi 变分原理统一在同一框架下**：论文在附录 D 清晰证明了 VESPER 单层梯度在固定目标下等价于 well-tempered VES 的瞬时更新，同时又是伪球对比散度（PS-CD）向负指数 $\gamma = \alpha - 1 \in (-1, 0)$ 延拓及 Rényi 散度变分表达的动力学实现，为能量基模型（EBM）与统计物理增强采样架起了扎实的理论桥梁。
- **零微观势能开销的副本交换与端到端可微后分析**：由于所有副本共用同一物理势能 $U(x)$，副本交换只评估低维网络 $G_\theta$，在结合昂贵的机器学习原子间势（如 Allegro）时极具实用价值；同时直接学出光滑可微的联合高维自由能面，允许事后直接运行弦方法与梯度流精确寻找反应鞍点，而无需先离散化网格。
- **可迁移的设计思路**：这一“共享极小值多温目标 + 持久低维辅助种群”范式可直接迁移至其他只有未归一化势能/能量函数但缺乏平衡态样本的高维采样与边缘密度估计任务（如贝叶斯后验低维边缘推断、连续能量基生成模型训练）。

## 局限与展望
- **依赖预定义集体变量且受限于正交慢自由度**：VESPER 只直接压平所选 CV 方向上的势垒，若体系存在与所选 CV 正交的慢运动，物理游走者仍可能采样不足。
- **理论收敛假设与实际实现存在差距**：条件收敛证明建立在过阻尼连续动力学、一致对数 Sobolev 不等式和 Polyak–Łojasiewicz 条件之上，且未涵盖副本交换、重要性重加权批量复用以及 AdamW/SWA 等实用优化器。
- **高维分子体系缺少独立收敛的真值参考**：ATP 6-CV 与 Chignolin 17-CV 主要验证了维度自洽性、时间稳定性与反复解折叠/重折叠探索能力，尚未对照百微秒级无偏置参考自由能面做绝对误差评测。
- **稳定控制与算力开销**：批量复用的信赖域阈值与 ADP 的学习率控制器引入了依赖体系的超参数；多副本阶梯按 $K$ 倍线性放大总 MD 算力需求。未来值得探索的方向包括联合学习 CV 映射、自适应调节层级权重 $c_k$ 以及将在线采样与已有离线轨迹混合训练。

## 相关工作与启发
- **vs Well-tempered / Neural VES [Valsson & Parrinello 2015, Bonati et al. 2019]**：Neural VES 学习偏置势 $V_\theta$ 并通过递推公式更新目标分布 $t_n$，再用数值积分或蒙特卡洛估计目标期望；VESPER 直接以物理自由能 $G_\theta$ 为优化对象，赋予其显式凸目标，用低维持久辅助种群替代网格积分，并天然扩展到多层阶梯联合训练，在 ADP 上误差从 $4.72$ 降至 $2.02$ kJ/mol。
- **vs TAMD / d-AFED [Maragliano & Vanden-Eijnden 2006, Abrams & Tuckerman 2008]**：扩展变量方法通过硬弹簧把 CV 与高温辅助变量物理耦合，依赖绝热时间尺度分离；VESPER 的辅助种群只在 CV 空间独立演化并通过共享网络参数与物理 MD 耦合，免除了弹簧刚度调优与绝热近似误差。
- **vs PS-CD / 并行回火 EBM [Yu et al. 2021, Desjardins et al. 2010]**：PS-CD 面向固定离线数据集且仅靠重要性权重估计回火模型项，传统并行回火 RBM 也只用物理链算梯度；VESPER 将负指数 PS-CD 延拓到在线分子模拟，由偏置 MD 与持久辅助游走分别直接采样两个倾斜分布，且所有回火层共同贡献原生梯度。
- **vs S-CFF / Metadynamics / OPES**：S-CFF 在 ADP 上同样达到约 2.04 kJ/mol 且略早跨过化学精度门槛，但依赖力-频率联合估计；VESPER 仅通过变分梯度差即可无缝推广到 17 维 CV 空间并保持全程单一可微神经表示。

## 评分
- 新颖性: ⭐⭐⭐⭐⭐ 构造出全回火层级共享同一物理极小值点的凸变分目标，优雅打通多温采样、能量基对比散度与在线自由能学习。
- 实验充分度: ⭐⭐⭐⭐☆ 覆盖解析低/高维势（至 100D）、显式水多肽、机器学习势表面催化与 17 维蛋白折叠，但高维分子体系尚缺绝对参考自由能面。
- 写作质量: ⭐⭐⭐⭐⭐ 数学推导严谨清晰，理论附录、超参协议与跨方法算力/读出口径交代极其透明。
- 价值: ⭐⭐⭐⭐⭐ 兼具理论统一性与工程实用性（已集成至 PySAGES），为高维分子自由能重建与机器学习势增强采样提供了强有力的新范式。

<!-- RELATED:START -->

<div class="related-papers" markdown="1">

## 相关论文

- [\[ICML 2026\] MōLe-Λ: Learning the Coupled-Cluster Response State for Energies, Gradients, and Properties](../../ICML2026/physics/mōle-λ_learning_the_coupled-cluster_response_state_for_energies_gradients_and_pr.md)
- [\[ICLR 2026\] Learning Escorted Protocols For Multistate Free-Energy Estimation](../../ICLR2026/physics/learning_escorted_protocols_for_multistate_free-energy_estimation.md)
- [\[NeurIPS 2026\] Optimal Ansatz-free Hamiltonian Learning In Situ](../../NeurIPS2026/physics/optimal_ansatz-free_hamiltonian_learning_in_situ.md)
- [\[AAAI 2027\] TIDE: Trajectory-Informed Distillation with Hierarchical Multi-Scale Alignment for Electrolyte Property Prediction](../../AAAI2027/physics/tide_trajectory-informed_distillation_with_hierarchical_multi-scale_alignment_fo.md)
- [\[AAAI 2026\] PIMRL: Physics-Informed Multi-Scale Recurrent Learning for Burst-Sampled Spatiotemporal Dynamics](../../AAAI2026/physics/pimrl_physics-informed_multi-scale_recurrent_learning_for_burst-sampled_spatiote.md)

</div>

<!-- RELATED:END -->
