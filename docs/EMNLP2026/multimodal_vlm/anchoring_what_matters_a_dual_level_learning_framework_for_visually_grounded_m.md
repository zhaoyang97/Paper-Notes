---
title: >-
  [论文解读] Anchoring What Matters: A Dual-Level Learning Framework for Visually-Grounded Multimodal Reasoning
description: >-
  [EMNLP 2026][多模态VLM][多模态推理] 针对多模态可验证奖励强化学习（RLVR）中高质量视觉定位轨迹随抛弃而流失、标量优势均匀分配稀释关键视觉与逻辑步骤优化的双层瓶颈，本文提出 PIVOT 框架，通过自校准经验回放构建历史回顾锚点，并结合局部反事实视觉支撑与未来熵门控影响动态重构 token 级优势，在 Qwen2.5-VL 上显著提升多模态几何与数学推理性能。
tags:
  - "EMNLP 2026"
  - "多模态VLM"
  - "多模态推理"
  - "强化学习"
  - "RLVR"
  - "经验回放"
  - "视觉优势分配"
---

[![在线阅读](https://img.shields.io/badge/%E5%9C%A8%E7%BA%BF%E9%98%85%E8%AF%BB-papernotes.org-1f6feb?style=flat-square&logo=readthedocs&logoColor=white)](https://papernotes.org/EMNLP2026/multimodal_vlm/anchoring_what_matters_a_dual_level_learning_framework_for_visually_grounded_m/)  
📖 在 [papernotes.org](https://papernotes.org/EMNLP2026/multimodal_vlm/anchoring_what_matters_a_dual_level_learning_framework_for_visually_grounded_m/) 阅读本文：支持目录导航、公式/图表渲染与全站搜索。

# Anchoring What Matters: A Dual-Level Learning Framework for Visually-Grounded Multimodal Reasoning

**会议**: EMNLP 2026  
**论文**: [ACL Anthology](https://aclanthology.org/2026.emnlp-main.1051/)  
**代码**: [https://github.com/simon-sxx/PIVOT](https://github.com/simon-sxx/PIVOT)  
**领域**: 多模态VLM  
**关键词**: 多模态推理, 强化学习, RLVR, 经验回放, 视觉优势分配  
**网页版**: [https://papernotes.org/EMNLP2026/multimodal_vlm/anchoring_what_matters_a_dual_level_learning_framework_for_visually_grounded_m/](https://papernotes.org/EMNLP2026/multimodal_vlm/anchoring_what_matters_a_dual_level_learning_framework_for_visually_grounded_m/)  

## 一句话总结
针对多模态可验证奖励强化学习（RLVR）中高质量视觉定位轨迹随抛弃而流失、标量优势均匀分配稀释关键视觉与逻辑步骤优化的双层瓶颈，本文提出 PIVOT 框架，通过自校准经验回放构建历史回顾锚点，并结合局部反事实视觉支撑与未来熵门控影响动态重构 token 级优势，在 Qwen2.5-VL 上显著提升多模态几何与数学推理性能。

## 研究背景与动机
基于可验证奖励的强化学习（RLVR，如 GRPO 和 DAPO）已成为提升大语言模型与多模态大语言模型（LVLM）复杂推理能力的关键后训练范式。然而，直接将文本领域的 RLVR 算法迁移到多模态场景时，会遭遇严重的优化效率瓶颈：由于视觉-语言联合搜索空间的指数级扩张，模型生成一条真正实现严格视觉定位且逻辑自洽的高质量推理轨迹成本极高，但这种稀缺而信息密集的学习信号在现行架构中既未被有效保留，也未能充分利用。

具体而言，这种低效性在两个相互交织的层面上集中暴露。在轨迹层面，标准 on-policy RL 算法在完成单次策略梯度更新后便直接丢弃所采样的全部轨迹，导致包含完整视觉线索落地与严密逻辑推理的高价值样本被无差别遗弃，极大浪费了宝贵的探索经验；在 token 层面，现行基于结果的奖励机制粗暴地将一个整句标量优势均匀广播给轨迹中的每一个 token，然而多模态思维链内部具有极强的异质性——部分 token 承担着关键图像证据提取或逻辑分流的枢纽作用，另一些 token 则仅仅是承上启下的语法连接词，均匀赋权导致核心视觉感知与决策节点被海量语言先验淹没稀释。

为了破除这种双层信号稀释困境，策略优化亟需围绕真正具备信息量的视觉推理信号建立锚定与放大机制。**核心 idea：提出 PIVOT 双层学习框架，在轨迹层构建基于方差驱动与熵-视觉双重筛选的自校准经验回放池作为回顾参考锚点，在 token 层结合局部反事实视觉残差与熵门控未来影响力动态分配视觉优势，实现多模态推理信号端到端的精准保全与梯度强化。**

## 方法详解

### 整体框架
PIVOT 的整体架构在标准多模态 RLVR 循环之上无缝挂载了两个协同模块：轨迹级的自校准经验回放（Self-Calibrated Experience Replay, SER）与 token 级的视觉引导优势分配（Vision-Guided Advantage Allocation, VAA）。对于给定的多模态输入（文本问题与图像），模型在探索阶段生成候选回答，经验池通过任务解决率方差自适应采样边界 prompt，并依据低熵稳定性和强视觉依赖度筛选出最优历史轨迹作为回顾锚点；随后通过对比间隔损失校准当前探索策略；在策略更新时，VAA 模块通过图像随机 patch 掩码计算局部零均值反事实支持度，并沿时间步累加经过熵门控调控与去趋势处理的未来支撑分数，重构 token 级优势并施加符号保护，驱动策略梯度精准作用于关键感知与推理节点。

```mermaid
%%{init: {'flowchart': {'rankSpacing': 24, 'nodeSpacing': 28, 'padding': 6, 'wrappingWidth': 400}}}%%
flowchart TD
    A["多模态输入<br/>图像 I + 查询 q"] --> B["自校准经验回放<br/>方差驱动采样 + 熵/视觉双重过滤锚点"]
    B --> C["经验自校准损失<br/>停止梯度回顾锚点 + 动态间隔对比"]
    A --> D["局部反事实视觉支持<br/>图像扰动残差 ct = 1 - p(yt|corrupt)/p(yt|orig)"]
    D --> E["熵门控未来视觉影响<br/>折扣累积 Ft + 熵门控 ut + 线性去趋势"]
    E --> F["符号保护优势调制<br/>统一优势调制为 A_final 且保持正负方向"]
    C --> G["联合策略梯度优化<br/>L_final = L_RLVR(A_final) + lambda * L_exp"]
    F --> G
```

### 关键设计

**1. 自校准经验回放：方差驱动课程采样与熵-视觉双阶锚点构建**
针对标准 on-policy RL 抛弃稀缺成功轨迹造成的经验流失，该设计构建动态经验池 $\mathcal{B}: x^* \mapsto \{\hat{p}(x^*), Y^+\}$，记录样本的历史成功率及正向轨迹。为了避免均匀回放简单样本或不可行样本，模块以经验方差 $\hat{p}(x^*)(1-\hat{p}(x^*))$ 为概率分布进行非均匀采样，自然形成聚焦于模型能力边界题目的学习课程；在确定 prompt 后，针对候选成功集 $Y^+$，先按轨迹平均熵 $H(y)$ 升序排列并截取前 $\alpha=50\%$ 的最低熵候选以保证推理链稳定性，再从中选取视觉依赖度 $V(y) = \frac{1}{T}\sum_{t=1}^T D_{KL}(\pi_\theta(\cdot|q, I, y_{<t}) \parallel \pi_\theta(\cdot|q, \tilde{I}, y_{<t}))$ 最大的轨迹作为无梯度的回顾锚点 $y_{\text{exp}}$，提供可靠且深植于视觉证据的行为基准。

**2. 经验自校准损失：以历史高质轨迹为软约束的对比策略校正**
针对传统离线回放中直接进行策略梯度或 SFT 容易破坏策略探索自由度与策略偏移的难题，模块引入自校准对比间隔损失。对于重放的 prompt，定义当前生成轨迹 $y_i^{\text{cur}}$ 与历史锚点 $y_{\text{exp}}$ 之间的对数置信度差 $\Delta \ell_i = \log \pi_\theta(y_i^{\text{cur}} | q, I) - \text{sg}[\log \pi_\theta(y_{\text{exp}} | q, I)]$，通过停止梯度算子 $\text{sg}[\cdot]$ 确保历史经验仅作为参照基准。当当前轨迹探索成功时（指示变量 $s=+1$），损失通过软阶跃衰减提升模型对新解法的信心；当当前探索失败时（$s=-1$），历史锚点化身为动态置信度警戒阈值：

$$L_{\text{exp}} = |A_i| \cdot \text{softplus}(-s \cdot \Delta \ell_i)$$

该损失乘以组内优势绝对值 $|A_i|$，在 token 级别归一化计算，在避免策略过拟合历史行为的同时提供柔性正则化约束。

**3. 局部反事实视觉支持：零均值有符号概率残差量化瞬时视觉依赖**
针对对数似然差在期望下总是非负、直接相加会导致盲目奖励长文本或高散度前缀的问题，本文将当前图像条件分布 $p_t(y)$ 与随机 patch 掩码（patch 大小 14，掩码概率 0.6）生成的扰动图像分布 $q_t(y)$ 做有符号比值变换，构建局部反事实支撑度 $c_t = 1 - \frac{q_t(y_t)}{p_t(y_t)}$。该统计量在理论上满足期望为零 $\mathbb{E}_{y \sim p_t}[c_t(y)] = 0$，因而在策略梯度上构成了无偏的概率质量增量估计：

$$\mathbb{E}_{y \sim p_t}[c_t(y)\nabla_{z_t} \log p_t(y)] = p_t - q_t$$

当 $c_t > 0$ 时，表明该 token 高度受原始图像驱动，应当增强；$c_t \approx 0$ 对应语言先验或通用格式连词；$c_t < 0$ 则精确标识出可能诱发视觉幻觉的偏差 token，实现了无需额外奖励模型的细粒度感知定位。

**4. 熵门控未来视觉影响：结合长程累积与响应去趋势的下游价值度量**
局部视觉强度的单一评估容易遗漏处于逻辑决策分流点、虽非视觉实体词却主导后续感知链展开的关键推理词。为此，模块在窗口 $W=32$、折扣因子 $\gamma=0.8$ 内累积未来反事实支撑 $F_t = \frac{\sum_{k>t} \gamma^{k-t-1}c_k}{\sum_{k>t} \gamma^{k-t-1}}$，并引入基于 token 预测熵 $H_t$ 的非线性门控因子 $u_t = 1 - \exp(-H_t / \bar{H})$，为具备高度逻辑分流可能性的高熵节点赋予更高权重；进一步利用普通最小二乘法对序列相对位置进行线性去趋势处理 $\text{Detrending}(u_t F_t) = u_t F_t - (\alpha_i + \beta_i r_{i,t})$，消除因生成位置靠近序列首尾带来的系统性长度偏置，最终将综合视觉效用定义为 $U_t = c_t + \lambda \cdot \text{Detrending}(u_t F_t)$。

**5. 符号保护优势调制：保持正负反馈方向的自适应优势重赋**
为了防止连续的效用叠加反转 RL 样本的根本学习信号，模块在原始组相对优势 $\hat{A}_{i,t}$ 基础上进行可控调制 $\hat{A}'_{i,t} = \hat{A}_{i,t} + \beta |\hat{A}_{i,t}| U_t$，并施加确定性符号保护：

$$\hat{A}^{\text{final}}_{i,t} = \begin{cases} \max(\hat{A}'_{i,t}, 0), & \text{若 } R_i = 1 \\ \min(\hat{A}'_{i,t}, 0), & \text{若 } R_i = 0 \end{cases}$$

这保证了成功样本的 token 优势绝对不被压为惩罚，失败样本的 token 优势也绝不被误认为奖励，所有优势分配计算与反向传播图完全分离，纯粹以调制后的标量作为最终策略损失 $L_{\text{RLVR}}(\theta; \hat{A}^{\text{final}}_{i,t}) + \lambda_{\text{exp}} L_{\text{exp}}(\theta)$ 的优势权重。

### 损失函数 / 训练策略
总体训练目标为组合了调制优势的 RLVR 策略梯度损失与经验自校准损失：$L_{\text{final}}(\theta) = L_{\text{RLVR}}(\theta; \hat{A}^{\text{final}}_{i,t}) + \lambda_{\text{exp}} L_{\text{exp}}(\theta)$，其中平衡系数 $\lambda_{\text{exp}}=0.1$。策略优化基于 DAPO 框架，学习率设为 $1\times 10^{-6}$，总批次大小 384，最大响应长度 2048。采用 warmup 机制：当任务解决率超过 0.45 或达到设定预热步数后激活经验回放模块，此后每个训练 batch 中有 $50\%$ 的 prompt 从经验池按方差采样。为防止策略熵坍塌，引入系数为 0.06 的轻量熵惩罚，在 4 张 NVIDIA A100-80GB GPU 上高效收敛。

## 实验关键数据

### 主实验
在 Qwen2.5-VL-3B 与 7B 基座上，PIVOT 在 Geometry3K 及大规模跨模态推理数据集 VIRL39K 上进行了完整训练评测，涵盖数学几何推理与视觉依赖推理八大核心评测基准，采用 exact-match accuracy@8（采样温度 1.0）：

| 模型配置 | Geo3K | MathVerse | MathVista | WeMath | MMK12 | LogicVista | Counting | MathVerse-V | 平均准确率 |
|---|---|---|---|---|---|---|---|---|---|
| Qwen2.5-VL-3B (Base) | 18.95 | 33.33 | 46.49 | 30.10 | 36.47 | 29.42 | 37.25 | 30.55 | 32.82 |
| + GRPO | 35.88 | 42.92 | 52.43 | 47.25 | 40.57 | 36.66 | 47.25 | 39.28 | 42.78 |
| + DAPO | 41.60 | 46.88 | 55.19 | 53.00 | 40.53 | 37.11 | 50.75 | 43.38 | 46.06 |
| + PAPO | 43.68 | 50.46 | 55.54 | 54.87 | 40.92 | 38.17 | 56.31 | 47.59 | 48.44 |
| + VPPO | 43.16 | 51.89 | 54.28 | 58.05 | 42.14 | 37.78 | 55.31 | 46.78 | 48.67 |
| **+ PIVOT (本文)** | **43.07** | **53.90** | **56.25** | **60.07** | **43.05** | **38.20** | **65.63** | **49.83** | **51.25** |
| Qwen2.5-VL-7B (Base) | 35.73 | 39.02 | 63.50 | 45.80 | 43.11 | 42.84 | 66.75 | 34.58 | 46.42 |
| + GRPO | 47.40 | 47.84 | 66.46 | 56.61 | 45.52 | 43.82 | 72.69 | 43.56 | 52.99 |
| + DAPO | 51.73 | 43.77 | 65.56 | 49.73 | 43.74 | 46.09 | 80.50 | 37.41 | 52.32 |
| + PAPO | 51.66 | 48.70 | 65.96 | 54.27 | 44.73 | 45.69 | 84.56 | 43.14 | 54.84 |
| + VPPO | 52.06 | 51.03 | 68.94 | 55.78 | 47.11 | 44.97 | 80.13 | 44.24 | 55.53 |
| **+ PIVOT (本文)** | **53.14** | **54.44** | **68.38** | **60.88** | **49.64** | **46.28** | **82.50** | **47.52** | **57.85** |

在 VIRL39K 大规模数据上训练 Qwen2.5-VL-3B，PIVOT 达到 55.68% 的全榜最高均分（基线 DAPO 为 53.99%），且在 MMMU-Pro（28.98%）及 MathVerse-V（59.67%）上均取得最强表现。

### 消融实验
在 Qwen2.5-VL-3B + Geometry3K 设置下，针对经验回放（SER）与优势调制（VAA）各设计变体进行了系统性剥离测试：

| 模型变体配置 | Geo3K | MathVerse | MathVista | WeMath | MMK12 | LogicVista | Counting | MathVerse-V | 平均分 | 相对增益 |
|---|---|---|---|---|---|---|---|---|---|---|
| DAPO (基线) | 41.60 | 46.88 | 55.19 | 53.00 | 40.53 | 37.11 | 50.75 | 43.38 | 46.06 | - |
| + SER only | 42.37 | 51.19 | 55.23 | 57.67 | 42.51 | 38.62 | 55.38 | 48.05 | 48.88 | +6.12% |
| + VAA only | 44.09 | 48.56 | 57.08 | 57.51 | 41.74 | 38.93 | 65.94 | 45.39 | 49.91 | +8.36% |
| Off-PG + VAA | 44.20 | 51.06 | 56.89 | 54.31 | 42.18 | 39.23 | 67.75 | 46.99 | 50.33 | +9.17% |
| Off-SFT + VAA | 44.03 | 51.26 | 55.88 | 55.94 | 41.91 | 38.95 | 61.50 | 46.78 | 49.53 | +7.10% |
| SER + VAA_local | 44.57 | 49.76 | 55.68 | 57.52 | 42.43 | 38.42 | 59.38 | 45.60 | 49.17 | +6.75% |
| CalibRL (外部专家) | 41.43 | 44.75 | 52.85 | 50.79 | 38.70 | 36.52 | 56.81 | 40.75 | 45.33 | -1.58% |
| CalibRL + VAA | 44.05 | 49.59 | 54.86 | 54.56 | 41.06 | 37.98 | 60.00 | 45.75 | 48.48 | +5.25% |
| **PIVOT (完整架构)** | **43.07** | **53.90** | **56.25** | **60.07** | **43.05** | **38.20** | **65.63** | **49.83** | **51.25** | **+11.27%** |

### 关键发现
- **双层协同效益显著**：单独加入 SER 或 VAA 分别带来 +6.12% 和 +8.36% 的提升，而两者结合时跃升至 +11.27%（46.06% → 51.25%），证明轨迹级高质经验保留与 token 级优势精细重赋存在强互补效应。
- **自生成经验优于外部专家**：对比 CalibRL（45.33%）与 PIVOT（51.25%），自身策略在探索中生成的低熵高视觉依赖轨迹与当前网络表征处于同构分布，不会引发分布漂移和过度偏置，比静态外部专家样本能更稳定地发挥校准作用。
- **熵门控与未来折现不可或缺**：去除未来支撑与熵门控的 `SER + VAA_local` 降至 49.17%，掉点达 2.08 个百分点，表明在非视觉实体词（如逻辑连接词、几何分流点）上赋权对完整多模态思维链的成功至关重要。
- **算法无关的正交泛化能力**：将 PIVOT 的双层设计迁移至标准 GRPO 框架上（从 42.78% 提升至 45.16%），验证了其作为通用即插即用强化学习增强框架的普适性。

## 亮点与洞察
- **有符号零均值反事实支持设计的数学严密性**：传统做法使用对数似然差 $D_{KL}$ 会带来天然非负偏置从而变相诱发长文本奖励，PIVOT 采用比值残差 $1 - q_t/p_t$，在原始分布下数学期望严格为零，巧妙地将优化重心的再分配与奖励长度偏置彻底解耦。
- **将历史成功轨迹解耦为回顾锚点而非强监督目标**：摆脱了传统经验回放强行做策略梯度或 SFT 带来的早熟收敛风险，通过停止梯度的间隔对比损失将其作为软性下界与置信度校准基线，兼顾了强化学习的探索广度与解空间稳定性。
- **即插即用性与极低的内存开销**：在带来 10%+ 相对性能提升的同时，经验池在 Geometry3K 上仅增加 21.1 MB 内存，训练耗时较 baseline 仅增加 23.2%（与同类基于视觉扰动的 VPPO 830.4s 相比，PIVOT 860.8s 开销增幅极为温和）。

## 局限与展望
- **计算开销与扰动推断成本**：计算 token 级反事实支撑需要对扰动后图像额外进行一次前向传播，虽然无需计算梯度，但仍增加了 20% 左右的单步训练时延，未来可探索轻量化的隐空间表征扰动或注意力特征近似。
- **高质轨迹评测指标的代理局限**：当前经验池依赖平均预测熵与图像扰动散度作为成功轨迹质量的代理指标，难以完全捕捉深层次的多步语义符号正确性，未来可结合基于规则的结构化评分准则（Rubric-based evaluation）提升筛选鲁棒性。
- **模型体量验证范围**：当前实验主要在 3B 和 7B 参数规模上进行验证，尚未在 32B 以上或混合专家（MoE）超大规模多模态大模型上评估其可扩展性边界。

## 相关工作与启发
- **vs VPPO / PAPO**: VPPO 与 PAPO 均尝试通过视觉扰动或 KL 散度强化多模态对齐，但它们未涉及轨迹级经验回放，且仅关注局部视觉注意力，缺少对多模态思维链下游逻辑展开与关键高熵分流节点的建模；PIVOT 兼具轨迹与 token 双层机制，并在 token 级融入了熵门控未来折现与位置去趋势。
- **vs ExGRPO / RLEP / CalibRL**: ExGRPO 与 RLEP 将经验回放引入纯文本 LLM，CalibRL 依赖外部专家示范；PIVOT 首次在多模态 RLVR 中实现内生的高质量多模态经验池自演进，并将历史经验作为非侵入式的校准锚点。

## 评分
- 新颖性: ⭐⭐⭐⭐⭐ 首次针对多模态 RLVR 提出轨迹-token 统一的双层优化锚定机制，数学推导严密且动机清晰。
- 实验充分度: ⭐⭐⭐⭐⭐ 涵盖 3B/7B 尺度、两大训练数据集、八大评测基准、全套消融及计算开销/注意力层级分析，证据扎实。
- 写作质量: ⭐⭐⭐⭐⭐ 逻辑严谨连贯，从痛点剖析、公式推导到可视化解读层层递进。
- 价值: ⭐⭐⭐⭐⭐ 解决了当前视觉多模态强化学习中信号稀释的核心共性瓶颈，对端到端视觉具身与复杂空间推理训练极具指导意义。

<!-- RELATED:START -->

<div class="related-papers" markdown="1">

## 相关论文

- [\[EMNLP 2026\] IterCAD: An Iterative Multimodal Agent for Visually-Grounded CAD Generation and Editing](itercad_an_iterative_multimodal_agent_for_visually_grounded_1466.md)
- [\[CVPR 2026\] ADSeeker: A Knowledge-Grounded Reasoning Framework for Industry Anomaly Detection and Reasoning](../../CVPR2026/multimodal_vlm/adseeker_a_knowledge-grounded_reasoning_framework_for_industry_anomaly_detection.md)
- [\[CVPR 2026\] Label What Matters: Modality-Balanced and Difficulty-Aware Multimodal Active Learning](../../CVPR2026/multimodal_vlm/label_what_matters_modality-balanced_and_difficulty-aware_multimodal_active_lear.md)

</div>

<!-- RELATED:END -->
