---
title: >-
  [论文解读] Scaling Laws for Looped Mixture of Experts
description: >-
  [ICLR 2027][预训练][缩放定律] 本文提出首个联合建模模型规模、数据量、循环深度与 MoE 稀疏度的 Loop Scaling Laws，通过有界稀疏条件化有效参数映射精准预测循环 MoE 的预训练损失并指导算力/显存受限下的架构设计，在万亿 token 规模上验证了循环 MoE 可以一半参数匹配 2 倍大非循环 MoE 的推理能力并支持按需测试时扩展。
tags:
  - "ICLR 2027"
  - "预训练"
  - "缩放定律"
  - "Transformer"
  - "混合专家模型"
  - "参数高效扩展"
  - "测试时计算"
---

[![在线阅读](https://img.shields.io/badge/%E5%9C%A8%E7%BA%BF%E9%98%85%E8%AF%BB-papernotes.org-1f6feb?style=flat-square&logo=readthedocs&logoColor=white)](https://papernotes.org/ICLR2027/llm_pretraining/scaling_laws_for_looped_mixture_of_experts/)  
📖 在 [papernotes.org](https://papernotes.org/ICLR2027/llm_pretraining/scaling_laws_for_looped_mixture_of_experts/) 阅读本文：支持目录导航、公式/图表渲染与全站搜索。

# Scaling Laws for Looped Mixture of Experts

**会议**: ICLR 2027  
**arXiv**: [2609.40316](https://arxiv.org/abs/2609.40316)  
**OpenReview**: [https://openreview.net/forum?id=wvQiB7TLyy](https://openreview.net/forum?id=wvQiB7TLyy)  
**领域**: 预训练  
**关键词**: 缩放定律, 循环 Transformer, 混合专家模型, 参数高效扩展, 测试时计算  
**网页版**: [https://papernotes.org/ICLR2027/llm_pretraining/scaling_laws_for_looped_mixture_of_experts/](https://papernotes.org/ICLR2027/llm_pretraining/scaling_laws_for_looped_mixture_of_experts/)  

## 一句话总结
本文提出首个联合建模模型规模、数据量、循环深度与 MoE 稀疏度的 Loop Scaling Laws，通过有界稀疏条件化有效参数映射精准预测循环 MoE 的预训练损失并指导算力/显存受限下的架构设计，在万亿 token 规模上验证了循环 MoE 可以一半参数匹配 2 倍大非循环 MoE 的推理能力并支持按需测试时扩展。

## 研究背景与动机
大语言模型的传统扩展范式主要依赖增加参数规模与训练数据（如 Kaplan 与 Chinchilla 缩放定律），但近来两条互补的高效扩展轴线逐渐成为主流：混合专家模型（MoE）通过稀疏路由在固定激活计算量下扩充总参数容量，已广泛用于云端与端侧前沿模型；循环 Transformer（Looped Transformer）则在固定存储参数下重复执行共享层块以增加计算深度，在潜空间推理任务上展现出显著的参数效率。将二者结合形成的循环 MoE（Looped MoE）天然兼具稀疏容量扩展与深度复用优势。

然而，现有缩放定律始终将稀疏度与循环深度割裂建模，导致循环 MoE 缺乏统一的理论预测与设计指南。针对稠密循环模型的定律（如 Parcae 的线性映射与 Iso-Depth 的幂律映射）假设增加循环次数可以无界地等效替代更多参数，一旦外推到更大循环次数就会系统性低估损失；针对 MoE 的缩放定律（如 Unified Routed 与 Joint MoE）刻画了专家数扩展却忽略了循环深度；而同期研究循环 MoE 的工作（如 Sparse Layers 与 SMELT）在主缩放分析中将循环次数固定为 $R=2$，未能揭示稀疏度与循环深度之间的交互机制。实证观察表明，循环带来的损失下降存在明显的边际递减与平台期，且稠密模型（$E=1$）比 MoE 模型（$E>1$）更早饱和。

本文从路由行为切入：稠密循环模型每一轮都复用完全相同的 FFN 权重，而循环 MoE 的路由器可以在不同循环轮次将同一 token 分发到不同专家，使每轮循环触达新的参数路径。基于这一洞察，**核心 idea：构建一种有界且以 MoE 稀疏度为条件的循环有效参数映射，将循环深度 $R$ 与稀疏度 $E/m$ 统一纳入缩放定律，从而同时实现高精度外推预测与算力、显存双约束下的最优架构搜索。**

## 方法详解

### 整体框架
Loop Scaling Laws 的核心目标是把循环 MoE 的预训练验证损失 $\mathcal{L}$ 表示为激活参数量 $N_{\text{act}}$、训练 token 数 $D$、循环次数 $R$ 和稀疏度（由有效专家扩展倍数 $E$ 与激活参数比 $m = N_{\text{act}}/N_{\text{total}}$ 刻画）的统一解析函数，并基于拟合定律在给定的训练算力与部署显存预算下反推最优架构。整体流程先对稠密循环建立指数饱和的有界有效参数映射，再用稀疏度对饱和上限与衰减速率进行条件化调制并嵌入 MoE 缩放定律，随后在大规模四轴扫描实验上执行分阶段参数拟合与自助法校准，最终通过带误差容差的约束优化输出最优配置 $(N_{\text{act}}^\star, E^\star, R^\star)$。

```mermaid
%%{init: {'flowchart': {'rankSpacing': 24, 'nodeSpacing': 28, 'padding': 6, 'wrappingWidth': 400}}}%%
flowchart TD
    A["四轴预训练扫描数据<br/>N_act, D, E, R（>1,000 次实验）"] --> B["有界循环映射<br/>指数饱和建模有效参数增益"]
    B --> C["稀疏条件化 MoE 缩放律<br/>以 m^-θ 调制上限与饱和速率"]
    C --> D["分阶段参数拟合与校准<br/>R=1 基线→四轴联合 log-Huber 拟合"]
    D --> E["算力与显存联合最优搜索<br/>IsoFLOP 与权重显存约束 + 容差 ε"]
    E --> F["最优 Looped MoE 配置<br/>(N_act*, E*, R*) 与按需测试时扩展"]
```

### 关键设计

**1. 有界循环映射：刻画权重共享下的有限有效参数增益**

标准 Chinchilla 定律仅依赖存储参数 $N$ 与数据量 $D$，无法描述循环深度 $R$ 的收益；而此前的循环缩放定律将等效参数量 $N_{\text{eff}}(R)$ 设为线性或幂律形式，意味着 $R \to \infty$ 时等效参数量趋于无穷大，这与权重共享下循环收益逐渐进入平台期的实验现象相矛盾。本文严格区分决定计算量的展开参数量 $N_{\text{unroll}}(R) = N_{\text{act}} + (R-1)N_{\text{loop}}$ 与决定表征容量的有效参数量 $N_{\text{eff}}(R)$，并提出单调有界的指数饱和映射：

$$N_{\text{eff}}^{\text{bounded}}(R) = N + \kappa_1 N_{\text{loop}}\left(1 - e^{-(R-1)/\kappa_2}\right), \qquad \kappa_1 > 0,\ \kappa_2 > 0$$

其中 $N_{\text{loop}}$ 是中间循环块的激活参数量，$\kappa_1$ 决定循环所能贡献的最大渐近有效参数增益 $\kappa_1 N_{\text{loop}}$，$\kappa_2$ 控制随循环次数增加逼近该上限的速率。该形式在 $R=1$ 时精确退化为 $N_{\text{eff}}(1) = N$，无缝还原标准非循环缩放定律；当 $R$ 增大时，前几轮快速释放容量红利而后平缓收敛至有限渐近线，从而避免外推至大循环次数时的过度乐观估计。

**2. 稀疏条件化 MoE 缩放律：量化专家路径多样性对循环收益的放大**

在循环 MoE 中，路由器可在不同轮次为同一 token 选择不同专家。作者定义专家路径多样性指标 $\Psi(R) = \frac{1}{k}\mathbb{E}_{t,\ell}\left[\left|\bigcup_{r=1}^{R}\mathcal{E}_{t,\ell,r}\right|\right]$（即前 $R$ 轮去重后的激活专家数与单轮激活专家数 $k$ 之比），实测表明在 $R=8$ 时 $\Psi(R)$ 从稠密模型的 $1.00$ 升至 $E=8$ 时的 $1.7035$。为在解析形式中刻画这种稀疏度与循环的耦合，本文引入激活参数比 $m = N_{\text{act}}/N_{\text{total}} \in (0, 1]$（$m$ 越小越稀疏，$m=1$ 为稠密），用共享稀疏指数 $\theta \ge 0$ 同时纵向抬升饱和上限并横向拉长饱和尺度：

$$N_{\text{eff}}(R, m) = N_{\text{act}} + \kappa_1(m) N_{\text{loop}}\left(1 - e^{-(R-1)/\kappa_2(m)}\right), \qquad \kappa_j(m) = \kappa_j m^{-\theta}\ (j=1, 2)$$

将该稀疏条件化有效参数量代入标准 MoE 缩放定律，得到统一的四轴 MoE Loop Scaling Law：

$$\mathcal{L}(N_{\text{act}}, D, R, E, m) = A \hat{E}^{\,\delta} N_{\text{eff}}(R, m)^{\,\alpha + \gamma \ln \hat{E}} + B \hat{E}^{\,\omega} D^{\,\beta + \zeta \ln \hat{E}} + c$$

其中有效专家扩展倍数为 $E = E_{\text{route}}/k$，$\hat{E}^{-1} = \left(E - 1 + (E_{\text{start}}^{-1} - E_{\text{max}}^{-1})^{-1}\right)^{-1} + E_{\text{max}}^{-1}$ 沿用 Clark 等人的单调变换。这一统一公式具备严格的退化一致性（附录 Proposition A.2 证明）：令 $E=1$（即 $m=1$）经系数重参数化后还原稠密循环定律，令 $R=1$ 还原非循环 MoE 定律，令 $R=1, E=1$ 还原标准 Chinchilla 稠密定律；同时在极端稀疏极限 $m \to 0$ 下，循环增益趋近于随 $R$ 线性增长，与「无限专家池下每轮可访问全新权重」的直觉完全吻合。

**3. 分阶段参数拟合与校准：保证四轴联合估计的稳定性与泛化力**

联合缩放定律包含基础项、MoE 项与循环项共 14 个拟合系数，直接全量随机初始化容易陷入局部极值。本文利用 $R=1$ 精确退化为标准 MoE 定律的解析性质，采用两阶段拟合流程：第一阶段仅在 $R=1$ 的非循环子集上拟合基础与 MoE 系数；第二阶段以此为初值，在覆盖 $N_{\text{act}} \in \{0.3, 0.6, 1.0\}\text{B}$、$D \in [100, 500]\text{B}$、$E \in \{1, 2, 4, 8, 16\}$、$R \in \{1, 2, 3, 4, 6, 8\}$ 的 1,000 余条损失观测上联合优化全部参数。数值求解先用非线性最小二乘（MSE）初始化，再用 L-BFGS-B 配合 log-Huber 损失精调，最终全数据拟合 RMSE 低至 `0.0037`。作者进一步通过 100 次 90% 无放回自助采样（bootstrap）检验不确定性，关键循环系数 $\kappa_1 = 0.3682$、$\kappa_2 = 1.4037$、$\theta = 0.3286$ 的 90% 置信区间极窄，且拆分 $\theta_1, \theta_2$ 的消融并未改善 RMSE，证实共享指数 $\theta$ 简洁且稳健。

**4. 算力与显存联合最优搜索：面向实际部署预算的架构决策**

在固定部署显存下，增大循环次数 $R$ 用额外计算换取更低损失；在固定训练算力下，增大稀疏度 $E$ 用额外权重显存换取更低损失。本文把拟合定律转化为三个递进的约束优化问题：固定稀疏度下的算力最优循环次数 $R^\star$、固定循环次数下的显存最优专家数 $E^\star$，以及给定训练算力预算 $\bar{F}_{\text{train}}$ 与权重显存预算 $M_{\text{budget}}$（$\mathcal{M}_{\text{weight}} = b_w N_{\text{total}}/8$）时的联合最优配置：

$$(N_{\text{act}}^\star, E^\star, R^\star) = \arg\min_{N_{\text{act}}, E, R} \mathcal{L}(N_{\text{act}}, D, R, E, m)$$

约束条件为训练算力满足 $6 N_{\text{unroll}}(R) D = \bar{F}_{\text{train}}$、权重显存满足 $\mathcal{M}_{\text{weight}} \le M_{\text{budget}}$，且新增一轮循环或一次专家扩展带来的预测损失降幅必须超过容差阈值 $\Delta\mathcal{L} \ge \epsilon$。作者巧妙地将 $\epsilon$ 设为拟合定律的 RMSE（`0.0037`），把低于拟合误差分辨率的微小收益视为不可靠而不予采纳，避免在平坦损失谷底盲目堆叠高循环次数或多余专家。在包含 5 档模型规模（$0.3\text{B}$ 至 $2.4\text{B}$）、6 档专家数（$1$ 至 $32$）与 10 档循环次数（$1$ 至 $10$）共 300 个候选配置的模型阶梯上，100 次自助采样给出的联合最优解置信区间完全收敛到同一点。

### 一个完整示例
以固定训练算力 $\bar{F}_{\text{train}} = 5 \times 10^{21}$ FLOPs 下的 INT4 权重显存受限选型为例：对 300 个候选配置逐一按 $D = \bar{F}_{\text{train}} / [6 N_{\text{unroll}}(R)]$ 计算可训练 token 数并过滤超显存或边际收益低于 $\epsilon$ 的方案。当权重显存仅 1 GB 时，最优配置为 $(N_{\text{act}}^\star=1.0\text{B}, E^\star=2, R^\star=2)$；显存放宽至 3 GB 时，最优配置转向更高稀疏度 $(1.0\text{B}, E^\star=8, R^\star=2)$；当显存增至 10 GB 时，模型优先扩大规模与专家数而无需循环，最优解变为 $(1.6\text{B}, E^\star=16, R^\star=1)$。在万亿 token 实战案例中，面对 $\approx 1.5 \times 10^{22}$ FLOPs 的训练预算，针对 `A0.3B-1.3B`（$E=8$）按 Eq. 11 执行 IsoFLOP 搜索得出算力最优循环次数 $R^\star=5$，对应训练约 3T token，与训练约 6T token 的 2 倍大非循环 `A0.6B-2.9B` MoE 实现严格等算力对比。

### 损失函数 / 训练策略
所有缩放扫描与实战模型均从零预训练，采用含网页、数学、代码、知识与科学的开源许可混合语料，上下文长度 2,048（启用序列打包）、共享输入输出词嵌入、基频 $500{,}000$ 的 RoPE 与 202k 词表 Llama 分词器。优化器为 AdamW（$\beta_1=0.9, \beta_2=0.95, \epsilon=10^{-15}$，权重衰减 0.1，梯度裁剪 1.0），权重使用 BF16 而优化器状态、梯度与路由计算保持 FP32；扫描实验运行于 8 节点 64 张 H100 96GB GPU，全局批大小 3,072（约 6.29M tokens/step）。

架构上采用标准中段循环（middle-block looping），保留前 2 层与后 2 层不共享权重（$n_{\ell,\text{loop}} = n_\ell - 4$）；MoE 层使用 sigmoid 门控与 per-token top-$k$ 归一化、无辅助损失负载均衡（偏置更新率 $\lambda_{\text{lb}}=10^{-3}$）、路由 z-loss（$\lambda_z=10^{-4}$）以及容量因子 1.5 的 drop-and-pad 分发。缩放扫描实验仅在最终循环输出施加 next-token prediction 损失，而万亿 token 实战的 `A0.3B-1.3B LoopMoE` 额外采用逐轮监督（per-loop supervision），使单个权重检查点在推理时可灵活切换 $R \in \{1, 2, 3, 4, 5\}$。

## 实验关键数据

### 主实验
在约 $1.5 \times 10^{22}$ FLOPs 的等训练算力下，作者对比了非循环 `A0.6B-2.9B MoE`（约 6T token）与定律推导出 $R^\star=5$ 的循环 `A0.3B-1.3B LoopMoE`（约 3T token），在 14 个下游基准上评测了不同测试时循环次数 $R$ 的表现（表 2 精选核心指标与全量均值）：

| 模型 | 测试时 $R$ | 相对推理算力 | BBH (3-shot) | GSM8K (8-shot) | ARC-C (25-shot) | DROP (3-shot) | MMLU (5-shot) | 14 项均值 ($\Delta$) |
|---|---|---|---|---|---|---|---|---|
| A0.6B-2.9B MoE | 1 | $1.0\times$ | 29.8 | **42.9** | **50.0** | **39.7** | **46.9** | **50.2** |
| A0.3B-1.3B LoopMoE | 1 | $0.4\times$ | 18.6 | 10.5 | 36.1 | 23.0 | 29.2 | 36.6 |
| A0.3B-1.3B LoopMoE | 2 | $0.8\times$ | 26.7 | 30.0 | 42.2 | 33.7 | 37.6 | 43.0 (+6.4) |
| A0.3B-1.3B LoopMoE | 3 | $1.1\times$ | 30.1 | 41.0 | 44.9 | 38.4 | 41.6 | 46.0 (+9.4) |
| A0.3B-1.3B LoopMoE | 4 | $1.5\times$ | 31.5 | 41.5 | 46.5 | 39.3 | 42.2 | 46.7 (+10.1) |
| A0.3B-1.3B LoopMoE | 5 | $1.8\times$ | **31.8** | 41.2 | 47.5 | 39.0 | 42.2 | 46.9 (+10.3) |

### 消融实验
针对 MoE Loop Scaling Law 中不同循环映射形式的外推预测精度对比（在剩余切片上拟合后评估留出切片 RMSE $\downarrow$，表源自 Fig. 3c；留出切片为 $R=16$、$E=16$、$N_{\text{act}}=1.0\text{B}$、$D \in (400, 500]\text{B}$）：

| 循环映射配置 | 留出 $R=16$ RMSE | 留出 $E=16$ RMSE | 留出 $N=1.0\text{B}$ RMSE | 留出 $D$ RMSE | 说明 |
|---|---|---|---|---|---|
| Linear（线性展开） | 0.2847 | 0.0896 | 0.0656 | 0.0824 | 严重高估循环收益，外推误差最大 |
| Power law（幂律无界） | 0.0480 | 0.0113 | 0.0077 | 0.0074 | 捕获边际递减但仍无界且无稀疏耦合 |
| Bounded $N_{\text{eff}}(R)$ | 0.0190 | 0.0075 | 0.0065 | 0.0058 | 有界饱和大幅压低 $R=16$ 外推误差 |
| **Sparsity-conditional $N_{\text{eff}}(R, m)$** | **0.0100** | **0.0047** | **0.0050** | **0.0043** | 四轴全面最优，刻画稀疏度抬升上限 |

同时，专家路径多样性 $\Psi(R)$ 的实证统计（表 B.1）表明，在固定 $R=8$ 时，$E=1, 2, 4, 8$ 对应的 $\Psi(8)$ 分别为 `1.0000`、`1.5088`、`1.5300`、`1.7035`，为稀疏条件化映射提供了直接的机制支撑。

### 关键发现
- **稀疏度与循环深度在下游任务上形成清晰互补**：在 $5\times 10^{20}$ FLOPs 下，仅扩大稀疏度（$E \ge 8, R=1$）即可让 0.3B MoE 在 Overall 与 Reasoning 上同时超过 1.0B 稠密模型，带来约 $3\times$ 激活参数效率；在 $10^{21}$ FLOPs 下，固定 $E=8$ 并提高循环深度（如 0.3B 模型取 $R \ge 4$、0.6B 模型取 $R \ge 3$）可在推理任务上追平总参数量约 $2\times$ 的非循环 MoE，而联合扩展两轴进一步外推性能前沿。
- **万亿 token 下推理持平、知识类任务仍有总参数瓶颈**：在 $1.5\times 10^{22}$ FLOPs 实战中，`A0.3B-1.3B LoopMoE`（$R=4/5$）在 BBH（31.5/31.8 vs 29.8）与 GSM8K（41.5/41.2 vs 42.9）上已匹敌甚至反超 2 倍参数的 `A0.6B-2.9B MoE`，但在知识密集型任务（如 MMLU 42.2 vs 46.9、TriviaQA 27.0 vs 39.8）上仍受限于较小的总存储参数量，导致 14 项均值落后 3.3 分（46.9 vs 50.2）。
- **按需测试时扩展收益显著且集中在早期轮次**：单个 LoopMoE 检查点将推理循环从 $R=1$ 调至 $R=5$（相对推理算力 $0.4\times \to 1.8\times$），14 项均值净增 +10.3 分（36.6 $\to$ 46.9），其中 $R=1 \to 3$ 贡献了绝大部分增幅（+9.4 分），$R=4 \to 5$ 趋于饱和（+0.2 分），与有界缩放律的预测高度一致。

## 亮点与洞察
- **有界且稀疏条件化的简洁解析形式**：仅引入三个额外参数 $\{\kappa_1, \kappa_2, \theta\}$，既刻画了权重共享的指数饱和与稀疏路由对上限/饱和尺度的双重放大，又在 $E=1$、$R=1$ 和 $(E=1, R=1)$ 处严格还原既有经典缩放定律，理论自洽性极强。
- **专家路径多样性 $\Psi(R)$ 打通直觉与公式**：作者没有停留在纯曲线拟合，而是直接统计路由决策并定义去重专家路径多样性 $\Psi(R)$，实证揭示「更多专家让后续循环轮次走不同参数子网」是 MoE 延缓循环饱和的根本原因。
- **以拟合 RMSE 作为架构搜索的统计容差 $\epsilon$**：在计算 $R^\star$ 与 $E^\star$ 时将边际损失降幅门槛设为拟合误差本身，巧妙规避了平滑幂律/指数曲线尾部「微小数值下降却换来高昂算力/显存开销」的过拟合选型陷阱，这一做法可直接迁移到任意缩放定律驱动的超参搜索中。
- **端云分层部署的清晰工程指南**：联合优化曲线清楚指明「极紧显存选高循环 + 中低稀疏，宽裕显存选高稀疏 + 低循环」，并辅以逐轮监督实现单模型弹性测试时算力调度，对端侧与边缘设备 LLM 设计具有直接参考价值。

## 局限与展望
- **仅考虑权重显存，未计入 KV Cache 与运行时激活开销**：显存约束 $\mathcal{M}_{\text{weight}} = b_w N_{\text{total}}/8$ 忽略了长上下文下的 KV Cache 与循环中间状态显存；实际上循环次数增加会成倍拉高单 token 推理延迟与部分运行时状态管理成本。
- **训练规模与循环策略覆盖有限**：四轴扫描的最大激活规模为 $1.0\text{B}$、上下文长度仅 2,048，且仅测试了固定中段循环（middle-block looping）与全反向传播，对于更大规模云端 MoE、超长上下文、早退门控（early-exit）或截断反向传播等机制的适用性仍待验证。
- **逐轮监督与最终轮监督之间的定律偏差**：缩放扫描使用最终轮监督，而万亿 token 实战为支持可变测试时深度改用逐轮监督；不同循环训练目标对拟合系数 $(\kappa_1, \kappa_2, \theta)$ 的影响尚未系统量化。
- **知识容量与推理深度的权衡**：实验显示循环主要提升潜空间推理能力，难以弥补总参数量减半带来的事实知识缺口；未来可结合外挂检索（RAG）、非对称专家分配或自适应 token 级循环次数（困难 token 多循环、简单 token 早退）来进一步改善延迟与知识短板。

## 相关工作与启发
- **vs Parcae (2026) / Iso-Depth (2026)**：两者均为稠密循环 Transformer 建立了缩放定律，但分别采用线性与幂律的无界有效参数映射且不含 MoE 稀疏轴；本文的有界映射将留出 $R=16$ 的 RMSE 从 0.2566 / 0.0313 大幅降至 0.0092（稠密）和 0.0100（MoE），并首次纳入稀疏度交互。
- **vs Joint MoE Scaling Laws (Ludziejewski et al., 2025) / MobileMoE (Chen et al., 2026)**：这些工作系统建模了 MoE 稀疏度与显存最优配置，但均局限于非循环模型（$R=1$）；本文将其作为 $R=1$ 特例完整 subsumed，进一步揭示更高循环深度在同显存下反而偏好更大稀疏度 $E^\star$。
- **vs SMELT (Wang et al., 2026) / Sparse Layers (Lee et al., 2026)**：同期工作也验证了 MoE 与循环的协同增益，但在主缩放分析中将循环次数固定为 $R=2$；本文把 $R$ 提升为连续可扩展的显式轴线，完整刻画了 $R$ 与 $E$ 的二维交互前沿与联合最优配置。

## 评分
- 新颖性: ⭐⭐⭐⭐⭐ 首次建立联合模型规模、数据、循环深度与 MoE 稀疏度的四轴缩放定律，有界稀疏条件化映射简洁优雅且具备严格退化一致性。
- 实验充分度: ⭐⭐⭐⭐⭐ 涵盖 1,000+ 次四轴扫描、严格留出轴外推对比、100 次 bootstrap 稳定性检验、专家路径多样性分析以及万亿 token 级 14 项下游基准验证。
- 写作质量: ⭐⭐⭐⭐⭐ 问题定义清晰、公式推导与直觉解释紧扣，图表信息密度高，附录完整公开了拟合系数、模型阶梯与评测细节。
- 价值: ⭐⭐⭐⭐⭐ 为端侧与算力/显存受限场景下的循环 MoE 架构选型提供了可直接落地的解析工具与清晰设计法则。

<!-- RELATED:START -->

<div class="related-papers" markdown="1">

## 相关论文

- [\[ICLR 2027\] SMELT: Scaling Laws for Compute-Matched MoE Looped Transformers](smelt_scaling_laws_for_compute-matched_moe_looped_transformers.md)
- [\[ICML 2026\] InfoLaw: Information Scaling Laws for Large Language Models with Quality-Weighted Mixture Data and Repetition](../../ICML2026/llm_pretraining/infolaw_information_scaling_laws_for_large_language_models_with_quality-weighted.md)
- [\[ICML 2026\] Explaining Data Mixing Scaling Laws](../../ICML2026/llm_pretraining/explaining_data_mixing_scaling_laws.md)
- [\[NeurIPS 2026\] How Much Is One Recurrence Worth? Iso-Depth Scaling Laws for Looped Language Models](../../NeurIPS2026/llm_pretraining/how_much_is_one_recurrence_worth_iso_depth_scaling_laws_for_looped_language_mode.md)
- [\[ICLR 2026\] Pretraining Scaling Laws for Generative Evaluations of Language Models](../../ICLR2026/llm_pretraining/pretraining_scaling_laws_for_generative_evaluations_of_language_models.md)

</div>

<!-- RELATED:END -->
