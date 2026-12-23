---
title: >-
  [论文解读] Anchoring What Matters: A Dual-Level Learning Framework for Visually-Grounded Multimodal Reasoning
description: >-
  [EMNLP 2026][VLM Reasoning][强化学习] 针对多模态可验证强化学习（RLVR）中轨迹被单次抛弃及标量优势均匀分配导致视觉信号稀释的问题，本文提出双层学习框架 PIVOT，在轨迹级利用自校准经验回放作为参考锚点，在 token 级结合局部反事实支持度与熵门控未来影响力调制优势分配，显著提升了大视觉语言模型的视觉扎根推理能力。
tags:
  - "EMNLP 2026"
  - "VLM Reasoning"
  - "强化学习"
  - "多模态推理"
  - "RLVR"
  - "经验回放"
  - "优势分配"
---

[![在线阅读](https://img.shields.io/badge/%E5%9C%A8%E7%BA%BF%E9%98%85%E8%AF%BB-papernotes.org-1f6feb?style=flat-square&logo=readthedocs&logoColor=white)](https://papernotes.org/EMNLP2026/vlm_reasoning/anchoring_what_matters_a_dual_level_learning_framework_for_visually_grounded_mul/)  
📖 在 [papernotes.org](https://papernotes.org/EMNLP2026/vlm_reasoning/anchoring_what_matters_a_dual_level_learning_framework_for_visually_grounded_mul/) 阅读本文：支持目录导航、公式/图表渲染与全站搜索。

# Anchoring What Matters: A Dual-Level Learning Framework for Visually-Grounded Multimodal Reasoning

**会议**: EMNLP 2026  
**论文**: [https://aclanthology.org/2026.emnlp-main.1051/](https://aclanthology.org/2026.emnlp-main.1051/)  
**代码**: [https://github.com/simon-sxx/PIVOT](https://github.com/simon-sxx/PIVOT)  
**领域**: VLM Reasoning  
**关键词**: 强化学习; 多模态推理; RLVR; 经验回放; 优势分配  
**网页版**: [https://papernotes.org/EMNLP2026/vlm_reasoning/anchoring_what_matters_a_dual_level_learning_framework_for_visually_grounded_mul/](https://papernotes.org/EMNLP2026/vlm_reasoning/anchoring_what_matters_a_dual_level_learning_framework_for_visually_grounded_mul/)  

## 一句话总结
针对多模态可验证强化学习（RLVR）中轨迹被单次抛弃及标量优势均匀分配导致视觉信号稀释的问题，本文提出双层学习框架 PIVOT，在轨迹级利用自校准经验回放作为参考锚点，在 token 级结合局部反事实支持度与熵门控未来影响力调制优势分配，显著提升了大视觉语言模型的视觉扎根推理能力。

## 研究背景与动机
基于可验证奖励的强化学习（RLVR）已成为后训练阶段增强大模型推理能力的主流范式。随着在纯文本长链思考上的巨大成功，近期研究纷纷将 RLVR 拓展至大视觉语言模型（LVLM），以激发几何推理、图表分析与科学问答等复杂多模态推理能力。然而，直接将标准 RLVR 算法迁移到多模态领域会遭遇严重的优化瓶颈：由于多模态搜索空间呈指数级膨胀，能够将关键视觉证据严密转化为逻辑推导的高质量轨迹极其稀缺，但标准在策略（on-policy）算法在每次参数更新后便将这些宝贵轨迹直接丢弃，造成极为严重的优化信号浪费。

更深层的优化矛盾发生在细粒度 token 层面。现存的基于结果检验的 RLVR 算法（如 GRPO、DAPO）通常将全轨迹最终的标量优势值均匀广播给生成过程中的每一个 token。但视觉推理链天然高度异构：极少数 token 承载着关键视觉事实感知（如几何图中的关键角度、线段关系、图表读数）或逻辑分支转向，而绝大部分 token 仅是通用的连接词、模板句式或纯文本先验推导。这种均匀信用分配（uniform credit assignment）将稀疏但关键的视觉感知与推理信号稀释在整个长序列中，甚至对依赖语言先验胡猜或视觉幻觉的步骤给予不当强化。

面对轨迹级信号浪费与 token 级信用稀释的双重制约，单纯增加采样样本或依赖外部专家数据并不能从根本上解决策略自身对视觉证据的内化效率。**本文的核心 idea 是：将有价值的历史成功轨迹转变为策略自我校准的相对参考锚点（避免直接硬监督扼杀探索），并联合局部反事实视觉残差与熵门控未来影响力构建细粒度视觉效用，实现轨迹级锚定与 token 级优势差异化调制的双层强化学习。**

## 方法详解

### 整体框架
PIVOT（Preserves and reinforces sparse but Informative learning signals for Visually-grOunded reasoning at both the trajectory and Token levels）通过在标准多模态 RLVR 框架上引入两大协同模块来消除优化稀释：在轨迹级，维护动态经验池并通过方差驱动采样挑选处于模型能力边界的 Prompt，结合低熵筛选与视觉依赖度挑选出高质量历史轨迹作为参考锚点，通过软间隔校准损失约束当前探索；在 token 级，通过对输入图像施加反事实补丁掩码得到局部零均值视觉支持度，并前向聚合经熵门控与线性去趋势调节的未来视觉影响，最终调制每个 token 的强化优势值。

```mermaid
%%{init: {'flowchart': {'rankSpacing': 24, 'nodeSpacing': 28, 'padding': 6, 'wrappingWidth': 400}}}%%
flowchart TD
    A["多模态输入 (Query q, Image I)"] --> B["在策略采样生成 G 条轨迹"]
    B --> C["方差驱动经验采样与双重质量筛选"]
    C --> D["自校准经验回放损失 L_exp"]
    B --> E["图像反事实扰动与局部视觉支持度"]
    E --> F["熵门控未来视觉影响力与去趋势"]
    F --> G["符号保护的 token 优势调制"]
    D --> H["双层联合策略梯度优化 L_final"]
    G --> H
    H --> I["更新后 LVLM 策略"]
```

### 关键设计

**1. 方差驱动经验采样与双重质量筛选：锁定处于学习边界且视觉扎根的历史锚点**

在经验回放池的构建与提取中，如果采用朴素的均匀随机采样，容易抽取到模型已经完全掌握的简易题目或彻底无法解析的死胡同。PIVOT 为每个经验样本维护其实时经验成功率 $\hat{p}(x^*) = k/G$，并以伯努利方差 $\hat{p}(x^*)(1 - \hat{p}(x^*))$ 作为采样概率权重。这使得采样机制自动形成一种难度适中的课程学习机制，集中回放处于模型能力前沿的“部分解决（partially solved）”问题。

当某个选中的问题存在多个历史成功解答时，模型并不随机选取，而是进行两阶段严格筛选：第一阶段将所有候选成功解答按轨迹平均熵 $H(y) = \frac{1}{T}\sum_{t=1}^T \mathcal{H}(\pi_\theta(\cdot \mid q, I, y_{<t}))$ 升序排列，只保留熵最低的前 $\alpha\%$（默认 $\alpha = 50\%$）子集 $Y^*$，以确保推理逻辑链具有高度确定性与稳定性；第二阶段在 $Y^*$ 中挑选对视觉输入依赖度最高的轨迹作为历史锚点 $y_{\text{exp}}$：
$$y_{\text{exp}} = \arg\max_{y \in Y^*} \frac{1}{T}\sum_{t=1}^T D_{\text{KL}}\left(\pi_\theta(\cdot \mid q, I, y_{<t}) \,\|\, \pi_\theta(\cdot \mid q, \widetilde{I}, y_{<t})\right)$$
其中 $\widetilde{I}$ 为施加反事实扰动（随机 Patch 遮挡）后的图像。通过这一机制挑选出的锚点兼具低不确定性与强视觉扎根性。

**2. 自校准经验回放损失：基于对数置信度间隙的动态软约束**

以往将历史成功经验纳入训练时，多采用离策略策略梯度（Off-policy PG）或监督微调（SFT）目标，这容易引发过度利用（over-exploitation）或抹杀模型的探索能力。PIVOT 反其道而行之，将选出的历史优质经验 $y_{\text{exp}}$ 视为不可微的“移动参照物（reference anchor）”，通过梯度截断算子 $\text{sg}[\cdot]$ 冻结其作为基准标尺。

对于回放样本当前新生成的轨迹 $y_i^{\text{cur}}$，定义其相对于历史锚点的对数置信度间隙：
$$\Delta \ell_i = \log \pi_\theta(y_i^{\text{cur}} \mid q, I) - \text{sg}\left[\log \pi_\theta(y_{\text{exp}} \mid q, I)\right]$$
进而构建基于优势强度的对比软间隔自校准损失：
$$\mathcal{L}_{\text{exp}} = |A_i| \cdot \text{softplus}\left(-s \cdot \Delta \ell_i\right)$$
其中 $s \in \{+1, -1\}$ 为当前新轨迹正确与否的指示符号。若当前探索成功（$s = +1$），损失推动新轨迹置信度超越历史经验，且 $\text{softplus}$ 算子确保一旦新轨迹置信度超越锚点（$\Delta \ell_i > 0$）梯度即平滑饱和衰减，防止单条路径过拟合；若当前探索失败（$s = -1$），历史锚点则化身为一道置信度安全线，对错误生成施加严格惩罚，迫使其置信度安全回落到成熟 baseline 之下。

**3. 反事实视觉支持度与零均值概率残差：精准定位感知关键 token**

为了在 token 级衡量生成步骤对实际视觉证据的依赖程度，PIVOT 比较模型在原图 $I$ 与损坏图 $\widetilde{I}$ 下条件概率的相对变化。与直觉上容易想到的对数似然差 $\log p_t(y_t) - \log q_t(y_t)$ 不同，作者从理论上证明了对数似然差在生成分布下的期望恒非负（等于 KL 散度 $\ge 0$），若直接加到优势上会导致系统性给长序列送分。因此，PIVOT 提出了具备零均值特性的概率残差形式：
$$c_t = 1 - \frac{\pi_\theta(y_t \mid q, \widetilde{I}, y_{<t})}{\pi_\theta(y_t \mid q, I, y_{<t})}$$
在数学上，$c_t$ 在原图策略分布 $p_t$ 下的数学期望严格为零 $\mathbb{E}_{y \sim p_t}[c_t(y)] = 0$。当模型对某个 token 的预测更依赖原图（$p_t > q_t$）时，$c_t > 0$ 带来正向奖励；当缺乏图像支持依赖语言先验时 $c_t \approx 0$；而当损坏图像反而赋予其更高概率（即视觉幻觉或无关臆测）时，$c_t < 0$ 带来负向抑制。这一设计在梯度期望上等价于 $(p_t(a) - q_t(a))$ 的纯概率质量转移，只激励由真实视觉证据贡献的概率质量。

**4. 熵门控未来视觉影响力与去趋势优势调制：打通从局部感知到下游推理的信用链路**

仅看单步局部视觉支持 $c_t$ 无法度量该 token 对下游复杂推理的引导作用。PIVOT 引入跨步未来折扣视觉支持度 $F_t = \frac{\sum_{k>t} \gamma^{k-t-1} c_k}{\sum_{k>t} \gamma^{k-t-1}}$（滑动窗口截断为 $W=32$）。为了避免将未来视觉信用盲目均匀平摊给前面所有的普通连词，算法引入基于 token 预测熵的门控因子 $u_t = 1 - \exp(-H_t / \bar{H})$，只对处于高熵决策分支点（reasoning-pivot tokens）放行未来视觉信用。

此外，为消除序列不同位置在窗口累积下产生的长度偏置，算法引入轻量级普通最小二乘法（OLS）线性去趋势算子 $\text{Detrending}(u_t F_t)$，滤除纯位置趋势后得到最终 token 视觉效用：
$$U_t = c_t + \lambda \cdot \text{Detrending}(u_t F_t)$$
随后将其注入标量优势 $\hat{A}_{i,t}' = \hat{A}_{i,t} + \beta |\hat{A}_{i,t}| U_t$，并通过符号保护算子（当正确奖励 $R_i=1$ 时截断 $\ge 0$，错误 $R_i=0$ 时截断 $\le 0$）防止微调破坏样本原本的正负优化方向。

### 损失函数 / 训练策略
PIVOT 的总优化目标联合了注入视觉调制优势的强化学习策略梯度与自校准经验回放损失：
$$\mathcal{L}_{\text{final}}(\theta) = \mathcal{L}_{\text{RLVR}}(\theta; \hat{A}_{i,t}^{\text{final}}) + \lambda_{\text{exp}} \mathcal{L}_{\text{exp}}(\theta)$$
在训练策略与超参数设置上，基础学习率设为 $1\times 10^{-6}$，总 Rollout Batch 设为 384，最大生成长度为 2048。经验回放机制设置了防冷启动的热身门控，仅在任务解出率超过 0.45 或达到最大热身步数后才激活；激活后经验样本在每个 Batch 中占比稳定在 50%（$N_{\text{off}} / N = 0.5$）。扰动策略采用 ViT 原生 $14\times 14$ Patch 随机遮蔽（概率 0.6），未来视窗 $W=32$，折扣因子 $\gamma=0.8$，未来权重 $\lambda=0.5$，优势调制缩放系数 $\beta=0.01$，经验校准损失权重 $\lambda_{\text{exp}}=0.1$。所有效用计算均与计算图脱钩，无额外梯度反传开销。

## 实验关键数据

### 主实验
论文在不同模型参数量（Qwen2.5-VL-3B 与 7B）及不同训练数据规模（Geometry3K 与大规模 ViRL39K）下，与当前主流多模态强化学习算法（GRPO、DAPO、PAPO、VPPO）展开了全方位评测。下表展示了在 Geometry3K 训练集上训练后的测试集评估对比（采用 Exact-Match 严格匹配协议，报告 Avg@8，测试温度 1.0）：

| 模型与算法 | Geo3K (In-Domain) | MathVerse | MathVista | We-Math | MMK12 | LogicVista | Counting | MathVerse-V | 平均分 (Avg.) |
|---|---|---|---|---|---|---|---|---|---|
| **Qwen2.5-VL-3B** | 18.95 | 33.33 | 46.49 | 30.10 | 36.47 | 29.42 | 37.25 | 30.55 | 32.82 |
| + GRPO | 35.88 | 42.92 | 52.43 | 47.25 | 40.57 | 36.66 | 47.25 | 39.28 | 42.78 |
| + DAPO | 41.60 | 46.88 | 55.19 | 53.00 | 40.53 | 37.11 | 50.75 | 43.38 | 46.06 |
| + PAPO | 43.68 | 50.46 | 55.54 | 54.87 | 40.92 | 38.17 | 56.31 | 47.59 | 48.44 |
| + VPPO | 43.16 | 51.89 | 54.28 | 58.05 | 42.14 | 37.78 | 55.31 | 46.78 | 48.67 |
| **+ PIVOT (Ours)** | 43.07 | **53.90** | **56.25** | **60.07** | **43.05** | **38.20** | **65.63** | **49.83** | **51.25** |
| **Qwen2.5-VL-7B** | 35.73 | 39.02 | 63.50 | 45.80 | 43.11 | 42.84 | 66.75 | 34.58 | 46.42 |
| + GRPO | 47.40 | 47.84 | 66.46 | 56.61 | 45.52 | 43.82 | 72.69 | 43.56 | 52.99 |
| + DAPO | 51.73 | 43.77 | 65.56 | 49.73 | 43.74 | 46.09 | 80.50 | 37.41 | 52.32 |
| + PAPO | 51.66 | 48.70 | 65.96 | 54.27 | 44.73 | 45.69 | 84.56 | 43.14 | 54.84 |
| + VPPO | 52.06 | 51.03 | **68.94** | 55.78 | 47.11 | 44.97 | 80.13 | 44.24 | 55.53 |
| **+ PIVOT (Ours)** | **53.14** | **54.44** | 68.38 | **60.88** | **49.64** | **46.28** | 82.50 | **47.52** | **57.85** |

在大规模 ViRL39K（38.8k 题）扩展实验中，PIVOT 搭载 Qwen2.5-VL-3B 平均得分达到 55.68，相比基座（31.39）提升 24.29 点，稳步超越 DAPO（53.99）、PAPO（55.23）与 VPPO（53.83）。

### 消融实验
在 Qwen2.5-VL-3B 模型上基于 Geometry3K 进行核心组件消融、回放目标形态对比及未来视觉效用剥离：

| 变体配置 | Geo3K | MathVerse | MathVista | We-Math | MMK12 | LogicVista | Counting | MathVerse-V | 平均分 (Avg.) | 相对增益 $\Delta$ |
|---|---|---|---|---|---|---|---|---|---|---|
| DAPO 基线 | 41.60 | 46.88 | 55.19 | 53.00 | 40.53 | 37.11 | 50.75 | 43.38 | 46.06 | — |
| + SER 仅轨迹回放 | 42.37 | 51.19 | 55.23 | 57.67 | 42.51 | 38.62 | 55.38 | 48.05 | 48.88 | +6.12% |
| + VAA 仅 token 优势调制 | 44.09 | 48.56 | 57.08 | 57.51 | 41.74 | 38.93 | 65.94 | 45.39 | 49.91 | +8.36% |
| Off-PG + VAA (离策略 PG) | 44.20 | 51.06 | 56.89 | 54.31 | 42.18 | 39.23 | 67.75 | 46.99 | 50.33 | +9.17% |
| Off-SFT + VAA (SFT 目标) | 44.03 | 51.26 | 55.88 | 55.94 | 41.91 | 38.95 | 61.50 | 46.78 | 49.53 | +7.10% |
| SER + $\text{VAA}_{\text{local}}$ (无未来门控) | 44.57 | 49.76 | 55.68 | 57.52 | 42.43 | 38.42 | 59.38 | 45.60 | 49.17 | +6.75% |
| CalibRL (依赖外部专家) | 41.43 | 44.75 | 52.85 | 50.79 | 38.70 | 36.52 | 56.81 | 40.75 | 45.33 | -1.58% |
| CalibRL + VAA | 44.05 | 49.59 | 54.86 | 54.56 | 41.06 | 37.98 | 60.00 | 45.75 | 48.48 | +5.25% |
| **PIVOT (完整架构)** | 43.07 | **53.90** | 56.25 | **60.07** | **43.05** | 38.20 | 65.63 | **49.83** | **51.25** | **+11.27%** |

### 关键发现
- **双层协同缺一不可**：单独引入自校准经验回放（SER）可获得 +6.12% 的性能提升，单独引入视觉导向优势分配（VAA）可获得 +8.36% 提升；两者结合产生强大的协同效应，带来 +11.27% 的总体相对增益（46.06 → 51.25）。
- **校准锚点优于硬监督更新**：相比传统的离策略更新（Off-PG 的 50.33 与 Off-SFT 的 49.53），PIVOT 采用对数置信度间隙与 softplus 间隔惩罚（51.25）表现显著更优。这证明让历史经验退居为“相对评判基准”，既能防止对旧样本过拟合，又能给予新探索充足的置信度缓冲空间。
- **未来视觉影响力显著增强感知穿透力**：消去熵门控与未来积分的 $\text{SER} + \text{VAA}_{\text{local}}$ 相比完整版在综合得分上下跌了 2.08 点（49.17 vs. 51.25），特别是在需要连续多步推导的 Counting（59.38 vs. 65.63）和 MathVerse（49.76 vs. 53.90）上滑坡明显，说明高熵决策节点聚合未来视觉信用对于长推理链至关重要。
- **开箱即用的领域外泛化与算法正交性**：仅在 Geometry3K 训练后，PIVOT 在 ScienceQA、HallusionBench（幻觉评测）、ChartQAPro、InfographicVQA 和 RealWorldQA 上无缝取得跨域提升，平均分由 DAPO 的 53.55 提至 54.95；直接适配到标准 GRPO 算法后，平均分由 42.78 跃升至 45.16（+37.60% 相对基座增益），验证了机制的普适通用性。

## 亮点与洞察
- **反事实概率残差的零均值性质巧妙消除了长度作弊**：传统做法使用 log-ratio 会因 KL 散度非负性引入系统性正偏置，诱导模型虚增回复长度；PIVOT 构思的 $1 - q_t/p_t$ 在采样分布下严格期望为 0，精准实现了纯概率质量从先验幻觉向视觉扎根 token 的无偏再分配。
- **锚点化经验回放解耦了“经验利用”与“探索空间”的对立**：避免了强化学习中常见的回放样本导致策略熵骤降崩塌的弊端，把回放轨迹当成对比分母而非模仿目标，配合方差课程采样，实现了高鲁棒性的自我纠偏。
- **跨层注意力与效用热力图证实了机理真实生效**：层级注意力分析表明，模型在中高层（15-25层）对图像 token 的注意力分配权重显著高于基线；热力图可视化中，“interior”、“quadrilateral”、“70”、“56”等感知词与“Given”、“Since”、“divide”等推导词获得极高视觉效用加权，标点与功能助词被压低，实现了真正的关键感知扎根。

## 局限与展望
- **反事实扰动与回放前向引入计算开销**：每次更新需要构造 Patch 遮蔽图并计算反事实前向分布，使得每步平均耗时较 DAPO 增加约 23.2%（860.8s vs. 698.8s），未来可探索轻量级的隐空间特征扰动替代像素级遮蔽。
- **验证规模受限于 7B 级别**：受计算资源限制，实验主要集中在 3B 与 7B 参数规模，在更大尺寸（如 32B/72B 等具有强推理先验的模型）上的规模扩展性（Scaling Law）仍待进一步实证。
- **轨迹筛选依赖代理统计指标**：目前采用轨迹熵和经验 KL 散度作为优质解筛选依据，尽管简明有效，但尚无法直接理解推理逻辑本身的严密语义。未来引入结构化评估规则（Rubric-based criteria）进行更具因果性的推理路径验证将是有潜力的方向。

## 相关工作与启发
- **vs VPPO / PAPO**: VPPO与PAPO主要利用扰动图像计算 KL 散度惩罚或引入辅助感知 Loss 约束整个模型；PIVOT 则进一步解构到了 token 级别，通过零均值概率残差和未来熵门控直接动态调整每个 token 的强化学习 Advantage，优化粒度更细、信号更聚焦。
- **vs ExGRPO / RLEP / CalibRL**: 现有经验回放方法要么针对纯文本数学（ExGRPO），要么直接做离策略监督拟合；CalibRL 则依赖昂贵的外部教师数据。PIVOT 实现了多模态自产自销的动态经验池管理，并首次提出以方差+视觉依赖度锚定历史样本进行自我校准。

## 评分
- 新颖性: ⭐⭐⭐⭐ [构思精巧，将反事实零均值残差、未来熵门控与锚定式经验回放无缝嵌入 RLVR 框架]
- 实验充分度: ⭐⭐⭐⭐⭐ [覆盖 3B/7B 尺度、两个训练集、9个领域内基准、5个域外迁移评测及完备的理论推导、注意力和时空开销分析]
- 写作质量: ⭐⭐⭐⭐⭐ [逻辑严密，理论推导严谨，痛点与方案对应清晰，实验图表表达极具说服力]
- 价值: ⭐⭐⭐⭐⭐ [对多模态大模型后训练、减少多模态幻觉与提升几何图表多步严密推理有重要的工程复用价值]

<!-- RELATED:START -->

<div class="related-papers" markdown="1">

## 相关论文

- [\[CVPR 2026\] Seeing What Matters: A Training-Free Self-Guided Framework for Multimodal Detail Perception and Reasoning](../../CVPR2026/vlm_reasoning/seeing_what_matters_a_training-free_self-guided_framework_for_multimodal_detail_.md)
- [\[ICML 2026\] iVGR: Internalizing Visually Grounded Reasoning for MLLMs with Reinforcement Learning](../../ICML2026/vlm_reasoning/ivgr_internalizing_visually_grounded_reasoning_for_mllms_with_reinforcement_lear.md)
- [\[CVPR 2026\] DeepScan: A Training-Free Framework for Visually Grounded Reasoning in Large Vision-Language Models](../../CVPR2026/vlm_reasoning/deepscan_a_training-free_framework_for_visually_grounded_reasoning_in_large_visi.md)

</div>

<!-- RELATED:END -->
