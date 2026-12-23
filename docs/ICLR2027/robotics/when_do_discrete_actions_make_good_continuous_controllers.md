---
title: >-
  [论文解读] When Do Discrete Actions Make Good Continuous Controllers?
description: >-
  [ICLR 2027][机器人][离散动作表示] 本文在架构严格对齐的单任务策略与多任务 VLA 模型上系统对比连续与离散动作头，证明最简单的均匀分箱离散动作预测在引入离散流迭代精化或无分类器引导消除因子分解误差后，能够在控制精度与闭环成功率上媲美甚至超越连续流匹配与连续回归策略。 现代机器人学习普遍追求高精度、多样化的复杂…
tags:
  - "ICLR 2027"
  - "机器人"
  - "离散动作表示"
  - "视觉-语言-动作模型"
  - "离散流匹配"
  - "因子分解误差"
  - "无分类器引导"
---

[![在线阅读](https://img.shields.io/badge/%E5%9C%A8%E7%BA%BF%E9%98%85%E8%AF%BB-papernotes.org-1f6feb?style=flat-square&logo=readthedocs&logoColor=white)](https://papernotes.org/ICLR2027/robotics/when_do_discrete_actions_make_good_continuous_controllers/)  
📖 在 [papernotes.org](https://papernotes.org/ICLR2027/robotics/when_do_discrete_actions_make_good_continuous_controllers/) 阅读本文：支持目录导航、公式/图表渲染与全站搜索。

# When Do Discrete Actions Make Good Continuous Controllers?

**会议**: ICLR 2027  
**arXiv**: [2610.20429](https://arxiv.org/abs/2610.20429)  
**OpenReview**: [https://openreview.net/forum?id=c62T490HwA](https://openreview.net/forum?id=c62T490HwA)  
**领域**: 机器人  
**关键词**: 离散动作表示, 视觉-语言-动作模型, 离散流匹配, 因子分解误差, 无分类器引导  
**网页版**: [https://papernotes.org/ICLR2027/robotics/when_do_discrete_actions_make_good_continuous_controllers/](https://papernotes.org/ICLR2027/robotics/when_do_discrete_actions_make_good_continuous_controllers/)  

## 一句话总结
本文在架构严格对齐的单任务策略与多任务 VLA 模型上系统对比连续与离散动作头，证明最简单的均匀分箱离散动作预测在引入离散流迭代精化或无分类器引导消除因子分解误差后，能够在控制精度与闭环成功率上媲美甚至超越连续流匹配与连续回归策略。

## 研究背景与动机
现代机器人学习普遍追求高精度、多样化的复杂操作任务，社区的主流共识是机器人策略与视觉-语言-动作模型（VLA，如 $\pi_0$、$\pi_{0.5}$、Diffusion Policy、GR00T N1）在部署时应输出连续值动作。人们通常认为连续空间生成模型（如流匹配与扩散模型）既无量化损失又能建模多模态演示分布，从而天然优于离散动作分类。然而，前沿通用人工智能模型（涵盖文本、图像与音频）几乎全部基于离散词元进行输入与输出，且机器人领域也正广泛引入测试时推理、自我纠错、长期记忆等语言模型范式。

这一趋势引出了一个根本矛盾：机器人动作究竟是否因物理世界的连续性而必然需要连续预测头，还是离散动作本身就能胜任高精度连续控制？过去围绕离散策略的质疑主要集中在两点——一是分箱量化带来的精度瓶颈，二是认为离散输出仅在依赖 VLM 词表接口时才有工程便利。但以往工作往往在不同骨干网络、不同训练配方或混合连续偏移头（如 Behavior Transformer）之间混杂比较，未能孤立出「动作表示（连续 vs. 离散）」与「推理计算方式（单步 vs. 多步迭代）」各自的真实作用。

本文通过在完全共享的骨干网络与数据配方下，沿「表示形式 × 推理步数」构成的四象限（CR、CF、DR、DF）展开端到端闭环评测与细粒度离线诊断，逐一拆解离散动作发挥优势的机理以及制约其上限的瓶颈。**核心 idea：离散动作并非高精度控制的短板——相反，分类式离散头因具备更强的块内时间变化表达能力与状态响应度而避免连续回归的过平滑，其真正瓶颈在于独立词元预测导致的「因子分解误差」，而离散流迭代精化与无分类器引导（CFG）正是解决该联合一致性问题的关键，且网络能自发学到局部箱序几何，无需复杂的结构化分词器或显式度量路径。**

## 方法详解

### 整体框架
本文构建了一套架构严格对齐的 2×2 动作头对比与诊断框架：所有策略共享观测编码器（单任务 RoboMimic 从零训练状态编码器；多任务 VLA 采用 $\pi_0$ 权重初始化并全量微调的 PaliGemma-3B 骨干与 2 层 64 查询重采样器），以及独立的 8 层动作 Transformer 头（宽度 1536、12 注意力头、MLP 宽度 6144），仅改变动作头的输出表示（连续实值 vs. 均匀离散箱）与推理范式（单步前向 vs. 多步迭代流）。在闭环评测之外，框架进一步围绕时间变化率与状态响应度、因子分解误差与多步自纠正、几何先验与嵌入表征三条主线展开机制分析。

```mermaid
%%{init: {'flowchart': {'rankSpacing': 24, 'nodeSpacing': 28, 'padding': 6, 'wrappingWidth': 400}}}%%
flowchart TD
    A["观测输入 o<br/>图像 + 指令 + 本体感知"] --> B["共享骨干与重采样器<br/>64 个条件词元"]
    B --> C["统一动作头对比与均匀分箱离散化<br/>CR / CF / DR / DF 四象限"]
    C --> D["时间变化率与状态响应度诊断<br/>Jerk Ratio 与 2-Wasserstein 扰动分析"]
    C --> E["离散流迭代精化与无分类器引导<br/>缓解独立词元因子分解误差"]
    C --> F["几何先验、结构化分词器与隐式局部几何分析<br/>度量路径 / nFSQ / RVQ / FAST / 嵌入探针"]
    D --> G["闭环控制性能与机制结论<br/>RoboMimic / RoboCasa / LIBERO / 真机"]
    E --> G
    F --> G
```

### 关键设计

**1. 统一动作头对比与均匀分箱离散化：隔离动作表示与迭代计算的独立贡献**

为避免不同骨干、动作空间或混合头掩盖表示本身的差异，本文在相同输入与相同动作 Transformer 架构下对比四类纯动作头：连续回归（CR）单步预测实值动作块 $\mathbf{a}_{1:H} \in \mathbb{R}^{H \times M}$ 并最小化均方误差；连续流（CF）从标准高斯噪声出发经 $N$ 步欧拉积分生成动作块；离散回归（DR）单步输出每个坐标的分类分布并逐位取 argmax；离散流（DF）从均匀离散源分布出发经 $N$ 步条件迭代更新生成干净词元序列。所有主实验默认采用以预测时刻末端执行器（EEF）位姿为基准的相对动作（VLA 任务为 $H=24$ 步、$M=7$ 维，含 3 维平移、3 维轴角旋转与二值夹爪；RoboMimic 为 6D 旋转），并在附录中扩展验证了增量动作、绝对动作与相对关节空间动作。

离散头默认采用最简单的逐坐标均匀标量量化：在分位数归一化并截断后，将每个坐标区间 $[\ell_i, u_i]$ 均分为 $B=512$ 个箱（箱宽 $\Delta_i = (u_i - \ell_i)/B$），展平为长度 $L=HM$ 的词元序列 $\mathbf{z} \in [B]^L$；解码时直接取箱中心值并反归一化。这种无额外压缩语法的设计保证任意词元序列都 100% 合法可解码，使实验能够干净地检验离散分类本身的控制精度。

**2. 时间变化率与状态响应度诊断：解释离散头为何比连续头更锐利**

仅看验证集 $L_2$ 重建误差无法解释为何 DR 在误差相近甚至略高时仍稳定击败 CR。本文因此引入两类面向控制动力学的诊断指标。第一类是块内时间变化率，通过末端平移轨迹的三阶时间差分（即加加速度 Jerk）定义预测与专家轨迹的 Jerk 比值：

$$\mathrm{Jerk}(\mathbf{a}_{1:H}) = \frac{1}{H-3}\sum_{h=1}^{H-3}\left\|\Delta^3 \mathbf{a}_h^{\mathrm{tr}}\right\|_2, \qquad R_{\mathrm{jerk}} = \frac{\mathrm{Jerk}(\hat{\mathbf{a}}_{1:H})}{\mathrm{Jerk}(\mathbf{a}_{1:H})}$$

当 $R_{\mathrm{jerk}} < 1$ 时说明策略对专家轨迹进行了时间过平滑。实测显示 CR 的 $R_{\mathrm{jerk}}$ 显著低于 1，而 DR 接近甚至略高于 1；在 0–5 mm 微小位移区间和动作块前几步，DF 也比 CF 保持更低误差。合成函数拟合对照进一步表明，面对光滑高频正弦时 CR 误差低约 250 倍，但面对存在陡峭跳变的方波目标时，DR 与 DF 反而大幅领先 CR/CF（DR 的 MSE 低 3.2 倍），说明分类损失配合 argmax 解码允许 logits 平滑变化而输出果断跳变，天然保留陡峭细节。

第二类是状态响应度与扰动稳定性。沿真实轨迹取相隔 $k$ 步的帧对，状态响应度定义为策略预测均值变化中位数与专家块变化中位数之比 $\rho_\pi(k) = \operatorname{median}\|\Delta\mu_\pi\| / \operatorname{median}\|\Delta\mathbf{a}^\star\|$；扰动稳定性则通过在仿真器中施加单步高斯动作扰动，计算扰动前后动作分布的经验 2-Wasserstein 距离超出同状态采样底噪的相对比例 $R_\pi(\epsilon) = (T_\pi(\epsilon)-F_\pi)/F_\pi$。分析揭示了关键权衡：CR/CF 对状态变化普遍欠响应（lag 4 时 $\rho_\pi$ 仅为 0.58 和 0.63），DR 响应度最高（0.94）但抗扰动最差（$R_\pi(0.1)=2.13$），而 DF 在保持流模型高抗扰动稳定性（$R_\pi(0.1)=0.19$）的同时，保留了比 CF 更贴近专家的状态响应度（0.70）。

**3. 离散流迭代精化与无分类器引导：缓解独立词元预测的因子分解误差**

DR 虽然响应灵敏，但它在单步内按 $p_\theta^{\mathrm{DR}}(\mathbf{z}\mid o) = \prod_{j=1}^L p_{\theta,j}^{\mathrm{DR}}(z_j\mid o)$ 独立预测所有时间步与坐标维度的词元。当同一观测存在多种合理行为（例如「持续移动」与「先移后停」，或 Push-T 中左右绕行）时，即便每个边缘分布都学得很准，逐位独立解码仍会在时间步或坐标轴间拼凑出互不兼容的动作，作者将其定义为「因子分解误差」。为定量刻画这一现象，本文设计了基于高斯平滑峰检测的分离多模态计数（双峰间距 $\ge 8$ 箱、峰间谷底 $\le$ 较小峰高的 50% 且各峰质量 $\ge 10\%$），并辅以重复采样中心 90% 区间宽度 $W_{90}$ 检验动作多样性。

论文识别出两条互补的缓解路径。其一是无分类器引导（CFG）：训练时以 0.1 概率将观测条件替换为可学习空条件 $\emptyset$，推理时按权重 $\lambda$ 锐化每个位置的条件分布：

$$p_{\theta,j}^{\mathrm{CFG}}(k \mid o) \propto p_{\theta,j}(k \mid o)^{1+\lambda}\, p_{\theta,j}(k \mid \emptyset)^{-\lambda}$$

CFG 通过压低模糊备选模态的质量显著减少跨步模态切换，直接把单步 DR 在 RoboCasa 上的成功率从 27.1% 拉升至 49.2%（$\lambda=3.5$ 时可达 50.8%），同时几乎不降低离线 EEF 重建误差，证明增益来自消除因子分解冲突而非提升单点精度。其二是离散流（DF）的多步迭代精化：在进度调度 $\alpha(t)=t^3$ 下，DF 从均匀源采样 $\mathbf{z}_{t_0}$ 出发，每步基于当前块预测干净词元提议 $\tilde{z}_{n,j} \sim p_{\theta,j}^{\mathrm{DF}}(\cdot \mid \mathbf{z}_{t_n}, t_n, o)$，并以概率 $\eta_n = (\alpha_{n+1}-\alpha_n)/(1-\alpha_n)$ 更新位置。尽管单步更新仍是位置独立的，但后续步骤以已更新块为条件实现全局协调，将每块平均歧义词元数相对 DR 降低 5.28 倍（NFE $\ge 10$ 时降至 1 以下），在无须牺牲跨样本多样性的前提下达到最高的 53.9% 成功率。

**4. 几何先验、结构化分词器与隐式局部几何分析：检验显式结构是否必要**

既然均匀分箱把动作当成无序离散类别，显式注入度量距离或使用压缩分词器能否进一步提分？本文在两个方向做了系统消融：一是几何先验，对 DR 采用基于距离核的软标签交叉熵（温度 $\tau=0.0025$），对 DF 将均匀混合破坏路径替换为基于 Gibbs 核的度量诱导路径 $q_t^{\mathrm{metric}}(z_{t,j} \mid z_j) \propto \exp[-\beta(\alpha(t))\,d(z_{t,j}, z_j)]$，并配合动力学最优离散流速率（KO-DFM）解码；二是结构化分词器，在 RoboCasa 上横向对比等频分位数箱、有限标量量化（nFSQ）、残差向量量化（RVQ）以及基于 DCT 压缩的 FAST。

实验表明，这些额外结构均未能超越最简单的均匀箱 + 混合路径 DF（53.9%）：最优度量路径 DF 为 52.8%，nFSQ 为 52.4%，FAST DF 为 46.2%，RVQ 仅 38.2%（且 FAST 在单步 DR 下因违背序列语法导致合法解码率为 0%）。通过对真机双臂模型最后一层分类输出权重（222 个高频箱）做中心化余弦相似度与 PCA 探针，作者给出了合理解释：DR 与 DF 的相邻箱输出嵌入平均余弦相似度分别高达 0.37 和 0.40（置换检验 $p=0.0005$），88%（DR）与 100%（DF）的箱最近邻就是其物理相邻箱，第一主成分与箱序号的 Spearman 相关系数达 0.81 和 0.84。这说明离散动作头能从数据中自发学会局部箱序几何，从而弱化了显式几何约束的边际收益。

### 损失函数 / 训练策略
- **数据配方**：VLA 策略在 8 个数据源的统一混合集上训练（6 个 RoboCasa365 子集含 MimicGen、LIBERO-plus 与 DROID），全部统一为 7 维相对 Franka EEF 动作与同一套分位数归一化统计量；各源采样权重按过滤后帧数的平方根分配（MimicGen 帧数截断至 DROID 规模以防主导），每源留出 2% 轨迹作离线诊断。
- **各头训练目标**：CR 最小化动作块均方误差；CF 最小化线性随机插值 $I_t = (1-\alpha(t))\epsilon + \alpha(t)\mathbf{a}_{1:H}$ 上的速度场匹配误差；VLA 场景下的 DR 采用距离平滑交叉熵（Push-T 为硬标签交叉熵）；DF 最小化混合路径破坏块上的干净词元交叉熵，进度调度取 $\alpha(t)=t^3$。
- **优化与评测超参**：四类 VLA 动作头参数量基本一致（367M–371M，不含 2.92B 骨干），均训练 150k 步、全局 batch size 512（8×B200 GPU）、AdamW（学习率 $7.5\times 10^{-5}$、$\beta=(0.9,0.95)$、权重衰减 $10^{-4}$、线性预热后余弦衰减至 0.1×、梯度裁剪 1、bf16 精度），条件以 0.1 概率丢弃以支持 CFG；评测取最后 5 个检查点（110k–150k）中最佳者，在 5 个随机种子上每 24 步重规划闭环评估。

## 实验关键数据

### 主实验
下表汇总了四类动作头在多任务 VLA 基准 RoboCasa 上不同动作参数化与动作空间下的闭环任务成功率（5 种子均值 ± 标准差，%），以及骨干切换（$\pi_{0.5}$ 全量微调与 $\pi_0$ 冻结）和离线 EEF 误差对比：

| 实验维度 / 基准设置 | CR | CF | DR | DF |
|---|---|---|---|---|
| RoboCasa（$\pi_0$ 微调，Relative EEF，主配置） | 38.8 ± 3.3 | 52.7 ± 3.4 | 49.2 ± 1.4 | **53.9 ± 1.2** |
| RoboCasa（Delta EEF） | 37.3 ± 1.8 | 50.2 ± 3.5 | 50.2 ± 2.9 | **51.6 ± 2.6** |
| RoboCasa（Absolute EEF） | 17.4 ± 3.1 | 39.0 ± 2.1 | 46.8 ± 1.9 | **47.0 ± 1.3** |
| RoboCasa（Relative Joint Space） | 38.1 ± 2.6 | 51.9 ± 2.8 | 49.8 ± 1.9 | **54.3 ± 1.5** |
| RoboCasa（$\pi_{0.5}$ 权重微调） | 42.4 ± 1.2 | 58.2 ± 2.4 | 55.8 ± 3.1 | **60.2 ± 1.9** |
| RoboCasa（$\pi_0$ 骨干冻结） | 10.2 ± 0.6 | **13.4 ± 0.6** | 10.2 ± 1.0 | 11.2 ± 0.8 |
| DROID 离线 EEF 误差 (mm, ↓) | 21.60 | 26.60 | 25.09 | **19.67** |
| LIBERO-plus 离线 EEF 误差 (mm, ↓) | 9.88 | 7.23 | **2.53** | 2.90 |

在单任务从零训练（RoboMimic 的 Can、Square、Tool Hang、Transport）以及真机 VLA 任务（投瓶入桶、拔笔帽、扶正马克杯）上，论文 Fig. 1 同样报告了与上述一致的排序：DF 媲美并常略高于 CF，而 DR 在单任务与 VLA 上均稳定超越 CR。

### 消融实验
下表汇总了 RoboCasa 上关于推理范式（AR vs. DR vs. DF）、CFG 引导权重、结构化分词器与几何度量路径的关键消融结果：

| 配置 | 关键指标（RoboCasa SR %） | 说明 |
|---|---|---|
| DF（均匀箱 + 混合路径，CFG 2） | **53.9 ± 1.2** | 完整最优配置，EEF 误差 18.2 mm（CFG 0 时 52.3% / 14.1 mm） |
| DF + 度量路径（bin-progress, $p=1$） | 52.8 | 显式距离破坏路径，未超过混合路径 DF |
| DF + 度量路径（entropy-progress, $p=2$） | 4.6 | 路径时钟与距离指数构造不当导致严重退化 |
| DF + nFSQ 分词器（CFG 2, NFE 5） | 52.4 ± 1.4 | 最接近均匀箱 DF 的结构化分词器 |
| DF + 等频箱 + 度量路径（CFG 2, NFE 20） | 51.8 ± 1.6 | 仅等频箱混合路径 DF 为 46.0 ± 1.6% |
| DF + FAST 分词器（CFG 2, NFE 20） | 46.2 ± 2.6 | 训练期合法解码率仅 25–40% |
| DF + RVQ 分词器（CFG 2, NFE 50） | 38.2 ± 1.6 | 需要更高 NFE 且控制成功率明显偏低 |
| DR（均匀箱，CFG 0 → CFG 2） | 27.1 → 49.2 | CFG 显著消除因子分解误差，提分 22.1 个百分点（$\lambda=3.5$ 达 50.8%） |
| DR（等频箱，CFG 0） | 49.8 ± 2.9 | 无 CFG 时显著优于均匀箱 DR，但仍低于最优 DF |
| 时间自回归 AR（均匀箱，CFG 0 → CFG 2） | 42.8 → 48.3 | 24 步串行解码，无 CFG 时优于 DR，有 CFG 时略逊于 DR 与 DF |

### 关键发现
- **消除因子分解误差是离散策略提分的核心**：对单步 DR 而言，从 CFG 0 到 CFG 2 让 RoboCasa 成功率从 27.1% 飙升至 49.2%（组合任务从 ~10–12% 升至 34.8% 和 39.4%）；而 DF 凭借多步迭代将每块平均歧义词元从 DR 的 3.01 降至 NFE 10 时的 0.57、NFE 20 时的 0.22，即使不加 CFG 也能拿到 52.3%。
- **低推理步数下 DF 比 CF 更稳健**：在 CFG 2 条件下，CF 在极少步数（NFE 2）会彻底崩溃至 0.3 ± 0.3%，NFE 5 也仅为 41.9 ± 1.7%；而 DF 在 NFE 2 到 100 的整个区间内始终稳定在 52.3%–53.6%，对部署时的低延迟预算更友好。
- **动作多样性并非流模型高成功率的主因**：加入 CFG 2 会明显压缩 DF、CF、DR 的采样宽度 $W_{90}$ 与真值覆盖度，却同步提升了三者的闭环成功率；同时 DF 在 NFE 5→20 区间跨样本多样性几乎不变但性能上升，说明「单次采样内部的一致性」比「保留全部多模态覆盖」更关键。
- **绝对动作空间下离散头抗退化更强**：从相对动作切换到绝对动作时，连续头性能大幅滑坡（CF 降 13.7 点、CR 降 21.4 点），而离散头降幅明显更小（DR 仅降 2.4 点、DF 降 6.9 点）。

## 亮点与洞察
- **用控制动力学指标打破「重建误差即控制精度」的直觉**：作者没有停留在离线 $L_2$ 误差，而是结合 Jerk Ratio、0–5 mm 微动误差、状态响应度 $\rho_\pi(k)$ 与 2-Wasserstein 扰动稳定性 $R_\pi(\epsilon)$，配合光滑正弦 vs. 陡峭方波的合成对照，清晰揭示了分类头保留锐利变化、流头保障抗扰动稳定的双重机制。
- **把机器人动作预测与离散扩散语言模型统一到「因子分解误差」视角**：指出离散动作头的核心难点不在单点量化精度，而在跨时间步与跨坐标的联合一致性，并量化证明 CFG（锐化边缘分布）与 DF（多步条件自纠正）是互补的解法。
- **「简单均匀箱即可自发学出局部几何」的实用结论**：通过输出层权重余弦与 PCA 探针证明离散头并非死记硬背孤立类别，而是自然形成局部有序流形；这意味着在构建统一多模态 VLA 时，可以直接采用零语法失败风险的简单标量箱 + 离散流，不必迷信复杂的压缩分词器或脆弱的度量路径。

## 局限与展望
- **冻结骨干场景下各头整体偏弱**：当 $\pi_0$ 骨干冻结、仅训练动作头与重采样器时，四类头成功率均跌至 10%–13%，此时 CF（13.4%）略高于 DF（11.2%），说明离散头的表征优势在端到端微调时才能充分释放。
- **等频分位数箱对无引导 DR 的增益机理尚未完全解释**：作者坦承，等频箱让无 CFG 的 DR 从 27.1% 跃升至 49.8%，尽管每个词元熵更高、按理更难预测，其背后精确原因仍有待进一步理论分析。
- **面向联合一致性的分词器设计仍是开放问题**：本文测试的现有分词器（nFSQ、RVQ、FAST）都以重建压缩为目标，未来若能专门围绕「降低跨步因子分解误差」与「适配极少精化步数」来设计动作分词器，有望在低延迟下进一步拉大离散策略的优势。

## 相关工作与启发
- **vs $\pi_0$ / $\pi_{0.5}$ / Diffusion Policy（连续流与扩散策略）**：这类方法通过连续去噪/流匹配避免均方误差的模态平均问题，但仍存在一定程度的微小动作过平滑与状态欠响应，且加 CFG 后在低 NFE 下极易失稳；本文表明在同等骨干与参数量下，均匀箱离散流能以更稳定的低步数表现匹配并小幅超越连续流。
- **vs Behavior Transformer / OpenVLA / FAST（混合与自回归离散策略）**：Behavior Transformer 依赖额外连续残差头弥补量化误差，OpenVLA/FAST 依赖串行自回归解码或复杂压缩语法（单步并联解码合法率为 0%）；本文证明纯离散均匀箱无需连续残差即可达到高精度，且通过离散流并行迭代比 24 步时间自回归更高效且上限更高。
- **vs Pan et al. (2026)（回归与流策略对比）**：前人工作在连续域中分析了流模型相对回归的迭代自纠正作用及对训练数据的粘附性；本文将其拓展至离散域，发现迭代计算在连续与离散两种模态下扮演了镜像互补的角色——在连续域对抗过平滑，在离散域消除因子分解误差。

## 评分
- 新颖性: ⭐⭐⭐⭐☆ 系统颠覆了「高精度机器人控制必须用连续动作」的领域共识，并将离散动作问题清晰归因到响应度与因子分解误差。
- 实验充分度: ⭐⭐⭐⭐⭐ 覆盖单任务从零训练、多任务 VLA 仿真、真机操作、多动作空间、多骨干、多分词器以及合成函数与嵌入探针，对照极其严谨。
- 写作质量: ⭐⭐⭐⭐⭐ 论点递进清晰，定量指标设计紧扣假设，主文克制精炼、附录细节完备。
- 价值: ⭐⭐⭐⭐⭐ 为下一代统一词元空间的 VLA 与机器人基础模型提供了极具指导意义的动作头选型与诊断范式。

<!-- RELATED:START -->

<div class="related-papers" markdown="1">

## 相关论文

- [\[ICLR 2027\] Do Robotic World Models Really Follow Actions? Diagnosing and Aligning Action-Conditioned Generation for Policy Learning](do_robotic_world_models_really_follow_actions_diagnosing_and_aligning_action-con.md)
- [\[ICML 2026\] Neural Implicit Action Fields: From Discrete Waypoints to Continuous Functions for Vision-Language-Action Models](../../ICML2026/robotics/neural_implicit_action_fields_from_discrete_waypoints_to_continuous_functions_fo.md)
- [\[ICLR 2027\] MOON: Learning When to Forget and How to Move On in Vision-and-Language Navigation](moon_learning_when_to_forget_and_how_to_move_on_in_vision-and-language_navigatio.md)
- [\[ICML 2026\] Discrete Diffusion VLA: Bringing Discrete Diffusion to Action Decoding in Vision-Language-Action Policies](../../ICML2026/robotics/discrete_diffusion_vla_bringing_discrete_diffusion_to_action_decoding_in_vision-.md)
- [\[ICML 2026\] Position: Good Embodied Reward Models Need Bad Behavior Data](../../ICML2026/robotics/position_good_embodied_reward_models_need_bad_behavior_data.md)

</div>

<!-- RELATED:END -->
