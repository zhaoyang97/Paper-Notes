---
title: >-
  [论文解读] The Geometry of Logic: Stratification Induces Semantic Structure and Robust Reasoning
description: >-
  [ICLR 2027][可解释性][几何分层] 本文提出将残差流显式划分为互不正交干扰的数据子空间与类型子空间的 STRAT 架构，从结构上根除标准 Transformer 的数据-控制干扰，仅凭 10 个基础训练样本即可在带符号算术中实现 35 倍中位 OOD 误差下降，并在涵盖 10 类逻辑任务的 11 个数据集上取得比标准 Transformer 高 26.00 个百分点的平均准确率优势。
tags:
  - "ICLR 2027"
  - "可解释性"
  - "几何分层"
  - "数据-控制解耦"
  - "机制可解释性"
  - "拓扑锁定"
  - "符号推理"
---

[![在线阅读](https://img.shields.io/badge/%E5%9C%A8%E7%BA%BF%E9%98%85%E8%AF%BB-papernotes.org-1f6feb?style=flat-square&logo=readthedocs&logoColor=white)](https://papernotes.org/ICLR2027/interpretability/the_geometry_of_logic_stratification_induces_semantic_structure_and_robust_reaso/)  
📖 在 [papernotes.org](https://papernotes.org/ICLR2027/interpretability/the_geometry_of_logic_stratification_induces_semantic_structure_and_robust_reaso/) 阅读本文：支持目录导航、公式/图表渲染与全站搜索。

# The Geometry of Logic: Stratification Induces Semantic Structure and Robust Reasoning

**会议**: ICLR 2027  
**arXiv**: [2609.32927](https://arxiv.org/abs/2609.32927)  
**OpenReview**: [https://openreview.net/forum?id=kNE7WNxuZK](https://openreview.net/forum?id=kNE7WNxuZK)  
**领域**: 可解释性  
**关键词**: 几何分层, 数据-控制解耦, 机制可解释性, 拓扑锁定, 符号推理  
**网页版**: [https://papernotes.org/ICLR2027/interpretability/the_geometry_of_logic_stratification_induces_semantic_structure_and_robust_reaso/](https://papernotes.org/ICLR2027/interpretability/the_geometry_of_logic_stratification_induces_semantic_structure_and_robust_reaso/)  

## 一句话总结
本文提出将残差流显式划分为互不正交干扰的数据子空间与类型子空间的 STRAT 架构，从结构上根除标准 Transformer 的数据-控制干扰，仅凭 10 个基础训练样本即可在带符号算术中实现 35 倍中位 OOD 误差下降，并在涵盖 10 类逻辑任务的 11 个数据集上取得比标准 Transformer 高 26.00 个百分点的平均准确率优势。

## 研究背景与动机
Transformer 在代码生成与算术等符号任务上表现出色，但其内部究竟在执行真正的算法推理，还是仅靠大规模数据做统计相关拟合，仍是悬而未决的核心问题。机制可解释性研究表明，模型在训练过程中有时会通过“顿悟”（grokking）从死记硬背跃迁到离散电路（如 Induction Heads 或内部世界模型），而线性表示假说将此归因于不同概念占据了激活空间中的正交方向。然而，在标准 Transformer 中，这种几何分离必须顶着高方差数值数据的梯度噪声从零学出，往往需要海量数据与漫长训练才会偶然涌现。

作者首先通过手工构造权重证明，单个 6 维 Transformer 模块理论上完全可以实例化一个零误差的“几何算术逻辑单元”（Geometric ALU）：将数值载荷与离散类型标志分置在不同维度，先由带 ALiBi 距离衰减的注意力完成操作数与运算符的绑定，再由 Sigmoid 门控 FFN 把需要减去的值“剪切并粘贴”到累加寄存器。但令人意外的是，当作者在带符号求和任务上对 12 种常见改进策略（包括缩放、LayerNorm、课程学习、冻结完美注意力、冻结完美逻辑、正交正则化、信号增益和偏置初始化）共 600 次随机种子运行进行系统消融时，无一模型能从零学会这一算法。原因并非规模不够或优化噪音，而是单一类型（unityped）向量空间固有的结构性病灶——**数据-控制干扰**：高方差的数值载荷（如 $x \in [1, 100]$ 乃至 $[2000, 5000]$）在梯度和线性投影中全面压倒了低方差的布尔控制信号，使所有基线必然坠入线性陷阱（拟合 $y \approx x$ 捷径）、梯度墙（饱和门阻断上游路由梯度）或开闸陷阱（门控退化为线性直通）这三类失败模式之一。

既然数据与控制信号在同一向量空间内混叠是导致简洁性偏差（Simplicity Bias）的结构性根源，与其寄望于靠暴力扩展数据与参数去“顿悟”正交性，不如把几何分层直接做成架构原语。**核心 idea：提出 STRAT（STratified Registers And Types）架构，在残差流中将数值载荷（Data/Value）与路由控制信号（Type）严格隔离在互不线性混合的正交子空间中，让注意力只在 Type 子空间运行、GLU 门控仅读取 Type 来开关 Data 通道，从而把线性插值捷径从假设空间中彻底抹除，迫使梯度下降沿无噪声的“梯度高速公路”直接锁入可泛化的逻辑拓扑。**

## 方法详解

### 整体框架
STRAT 将模型残差流 $\mathbb{R}^{d_{model}}$ 显式切分为两个物理隔离的子空间：存放变量内容的数据子空间（Value / Data Stratum，记为 $V$）和存放结构角色与控制信号的类型子空间（Type Stratum，记为 $T$）。输入阶段通过混合嵌入把原始数值载荷直接注入 $V$、把离散符号或角色编码放入 $T$；随后每个 STRAT 模块分两阶段交替更新——先由解耦控制注意力仅在 $T$ 内传播邻域类型信息（$V$ 保持不动），再由拓扑感知 GLU 路由器仅依据更新后的 $T$ 开关门控、仅对 $V$ 执行条件变换与残差写回；最后由任务对应的读出头（算术任务采用全局求和池化，分类/棋盘任务采用分类 token 或逐格 Data 读出）输出预测结果。

```mermaid
%%{init: {'flowchart': {'rankSpacing': 24, 'nodeSpacing': 28, 'padding': 6, 'wrappingWidth': 400}}}%%
flowchart TD
    A["输入序列<br/>数值与离散符号"] --> B["混合分层嵌入<br/>Data存数值 / Type存类型"]
    B --> C["解耦控制注意力<br/>仅在Type子空间路由与更新"]
    C --> D["拓扑感知GLU路由器<br/>Type控门控 / Data做载荷变换"]
    D --> E["任务读出<br/>全局求和或Data解码"]
```

### 关键设计

**1. 混合分层嵌入：输入端切断数值载荷与类型信号的线性混叠**

标准 Transformer 把所有 token 映射进同一个稠密向量空间，导致数值幅值与控制标志在第一层线性投影就发生不可逆耦合。STRAT 在输入端即按维度索引把残差流划分为互不相交的 Data 子空间与 Type 子空间。以核心的带符号算术任务（STRAT-Lite）为例，数值 token 的原始标量幅值直接以固定恒等映射注入保留维度（如 $D_0$），不经可学习词嵌入失真，保证模型感知精确数值（后续作用在 $V$ 上的变换矩阵仍完全可学习）；运算符等离散 token 则仅在 Type 维度（$D_1 \dots D_4$）编码。在更通用的多任务评估（如数独、SAT、井字棋、生命游戏）中，不可变的结构角色或给定约束放入 Type，可变工作寄存器与候选状态放入 Data。

Type 子空间支持两种范式：固定先验类型（Oracle，用手工正交向量验证路由机制）以及潜类型发现（Latent Types，用 $\mathcal{N}(0, 0.02)$ 随机噪声初始化）。值得注意的是，在后一种设置下，即便不告诉模型加号与减号的含义，梯度下降也会把互逆运算符自发推向对跖位置（$v_+ \approx -v_-$），或把“购物清单”选择性求和任务中的两类无关干扰项塌缩到距离小于 0.01 的共享零空间流形上，表明仅靠隔离信息流即可诱导出清晰的语义类型系统。

**2. 解耦控制注意力：构建不受数值幅值污染的梯度高速公路**

在统一向量空间里，即便给标准 Transformer 配备完美路由（消融中的 Config Bfa），高幅值数值仍会淹没注意力传递过来的弱布尔控制信号，或让下游饱和 Sigmoid 门把路由梯度完全堵死。STRAT 将自注意力机制严格限定在 Type 子空间内：Query、Key、Value 全部只从 $x_T$ 计算，并配合线性距离衰减偏置 ALiBi（$B_{i,j} = -\lambda |i-j|$）强制操作数优先绑定最近的邻域运算符。注意力输出仅以残差形式加回到 $x_T$，而整个阶段对 $x_V$ 严禁任何读写操作：

$$A = \text{Softmax}\left(\frac{Q(x_T)K(x_T)^\top}{\sqrt{d_{type}}} + \text{ALiBi}\right), \quad x_T^{(l)} \leftarrow x_T^{(l)} + A \cdot V(x_T)$$

这种物理隔离直接消除了数据-控制干扰，形成了一条无高方差噪声的“梯度高速公路”：注意力层的梯度完全取决于低方差的 Type 嵌入，路由决策与数值大小在数学上严格正交（Value-Invariance），哪怕测试时数值放大 50 倍（从 $[0,100]$ 跳到 $[2000,5000]$），路由权重也不会发生一丝漂移。

**3. 拓扑感知 GLU 路由器：用条件门控实现参数多态与相消干涉**

完成绑定后，模型需要根据“邻域运算符是什么”来决定“对当前数值做什么”。STRAT 用拓扑感知的门控线性单元（GLU）替代标准 FFN，将控制流与数据流彻底分叉：门控分支仅观测更新后的 Type 子空间并经 Sigmoid 输出 $(0,1)$ 区间内的软布尔开关，数值分支则仅观测 Data 子空间并做线性变换，二者逐元素相乘后以残差加法写回 Data 子空间：

$$g = \sigma(W_{gate}x_T + b_{gate}), \quad v' = W_{val}x_V, \quad x_V^{(l+1)} \leftarrow x_V^{(l)} + g \odot v'$$

与标准 Transformer 不同，STRAT-Lite 刻意移除了跨全局维度的 LayerNorm（在 16 层深层数独模型中则改为对 Type 与 Data 分别使用独立的 LayerNorm），防止高方差的 Data 通道通过方差归一化把 Type 信号压扁。同时，由于 $W_{gate}$ 无法访问 $x_V$，模型被彻底剥夺了靠线性插值 $y \approx Wx+b$ 走捷径的自由度，只能利用残差加法在 Data 通道上执行“剪切-粘贴”式的相消干涉（例如减法时把 $-x$ 写回原通道抵消 $+x$，并把副本写入暂存维度）。对 50 个成功种子的权重解剖还发现了两个对称的拓扑吸引子：若读出权重初始化为正，模型收束到“默认加法、遇减号开闸剪切”的标准吸引子；若读出初始化为负，模型则通过注意力 $W_V$ 翻转加号符号，收束到“默认减法、遇加号双重否定”的镜像吸引子，证明模型学到的是离散结构算法而非曲线拟合。

### 一个完整示例
以算术序列 `12 + 3 - 5` 经过 STRAT-Lite（标准吸引子）为例：
1. **分层输入**：数字 token `12`、`3`、`5` 在数据维度 $D_0$ 注入标量 `12`、`3`、`5`，在类型维度标记 `Is_Num=1`；运算符 `+`、`-` 的 $D_0$ 为 0，类型维度分别标记 `Is_Add`、`Is_Sub` 与 `Is_Op`。
2. **类型路由**：在解耦控制注意力中，ALiBi 距离惩罚使每个数字优先关注紧邻其前的运算符。`3` 的 Type 向量吸收到 `+` 标志，`5` 的 Type 向量吸收到 `-` 标志，而三者的 $D_0$ 数值在此阶段丝毫未受干扰。
3. **条件门控与读出**：进入 GLU 路由器后，门控仅查看 Type：`12` 与 `3` 未触发减法条件，门控关闭（$g \approx 0$），其 $D_0$ 保持 `12` 与 `3`；`5` 满足减法条件，门控开启（$g \approx 1$），数值分支将 $-1.01 \times 5$ 加回 $D_0$（将其清零“剪切”），同时将 $-0.85 \times 5$ 写入暂存通道 $D_5$（“粘贴”）。最后全局求和读出 $y \approx 1.00 \sum D_0 + 1.18 \sum D_5 \approx 12 + 3 - 5 = 10$。

### 损失函数 / 训练策略
算术任务采用均方误差（MSE）损失；在极少样本“拓扑锁定”实验中，每个模型仅用 $N=10$ 条 $x \in [0, 100]$ 的序列，在全批次超拟合机制下训练 2,000 个 epoch 直到训练 MSE $\approx 0$，随后直接在 $x \in [2000, 5000]$ 的 OOD 区间测试。在 11 个多样化逻辑数据集评估中，STRAT 与标准 Transformer 共享完全相同的 10 条基础样本及对应保标签数据增强、网络层数、注意力头数、FFN 隐藏宽度、优化器（Adam / AdamW，学习率 $10^{-3}$ 或 $10^{-2}$）、梯度裁剪（范数 1.0）与最终 checkpoint 评测规则（10 个配对随机种子 41–50），且在全部 11 个数据集上 STRAT 的可训练参数量均显著少于基线 Transformer（如数独为 396k vs. 805k，SATBench 为 1,648 vs. 5,310）。

## 实验关键数据

### 主实验
在 10 类逻辑推理任务共 11 个数据集上（均仅从 10 个基础样本出发，报告 10 个随机种子的均值 ± SEM），STRAT 在全部 11 个任务的分布内（ID）与分布外（OOD）评测中均大幅超越等宽等深的标准 Transformer，且面对结构分布偏移时宏平均准确率仅下降 2.39 个百分点（基线骤降 11.75 个百分点）：

| 数据集 | 指标 | STRAT (ID / OOD) | Transformer (ID / OOD) | 提升 ($\Delta$ ID / $\Delta$ OOD) |
|--------|------|------------------|------------------------|------------------------------------|
| SATNet Sudoku | Exact-Board Acc (%) | **86.58 ± 1.08** / **83.80 ± 1.30** | 27.92 ± 4.97 / 10.18 ± 2.36 | +58.66 / +73.62 |
| SATBench | Acc (%) | **92.33 ± 1.36** / **90.50 ± 2.15** | 65.64 ± 5.38 / 64.48 ± 5.40 | +26.69 / +26.02 |
| SATLIB | Acc (%) | **99.98 ± 0.02** / **99.96 ± 0.04** | 62.67 ± 5.58 / 56.18 ± 4.91 | +37.31 / +43.78 |
| Tic-Tac-Toe Endgame | Acc (%) | **98.19 ± 0.00** / **94.64 ± 0.00** | 80.91 ± 2.53 / 60.49 ± 5.47 | +17.28 / +34.15 |
| Game of Life | Exact-Board Acc (%) | **88.71 ± 2.72** / **79.26 ± 12.99** | 80.54 ± 2.64 / 69.08 ± 12.89 | +8.16 / +10.18 |
| PMLB Parity5 | Acc (%) | **96.94 ± 0.06** / **97.12 ± 0.25** | 84.56 ± 2.48 / 44.81 ± 10.13 | +12.38 / +52.31 |
| PMLB M-of-N | Acc (%) | **100.00 ± 0.00** / **100.00 ± 0.00** | 86.65 ± 4.14 / 78.23 ± 5.24 | +13.35 / +21.77 |
| PMLB MONK-2 | Acc (%) | **90.86 ± 3.04** / **90.92 ± 3.07** | 62.01 ± 5.13 / 61.99 ± 5.22 | +28.84 / +28.93 |
| PMLB LED24 | Acc (%) | **100.00 ± 0.00** / **100.00 ± 0.00** | 56.01 ± 2.14 / 45.76 ± 6.06 | +43.99 / +54.24 |
| PMLB ThreeOf9 | Acc (%) | **80.18 ± 0.57** / **73.12 ± 0.88** | 59.30 ± 2.17 / 51.18 ± 5.03 | +20.88 / +21.94 |
| SPECT Heart | Acc (%) | **94.91 ± 1.05** / **93.05 ± 0.15** | 76.50 ± 2.63 / 71.04 ± 1.35 | +18.40 / +22.01 |
| **11 数据集宏平均** | **Mean Acc (%)** | **93.51** / **91.13** (-2.39) | 67.52 / 55.77 (-11.75) | **+26.00** / **+35.36** |

### 消融实验
在 $N=10$ 极少样本算术拓扑锁定实验中（400 个随机种子，STRAT 仅给随机初始化潜类型，而基线 Config A 反获完美 one-hot 类型监督），作者还对比了专用算术网络 NAC 与 NALU：

| 配置 | OOD MAE (P10 / P25 / 中位数) | 严格准确率 (MAE < 20) | 逻辑准确率 (MAE < 100) | 说明 |
|------|------------------------------|-----------------------|------------------------|------|
| Baseline (Config A) | 5,072 / 6,268 / 9,046 | 0% | 0% | 全部坠入线性陷阱，无一学会减法逻辑 |
| LSTM-controlled NAC | 4,120 / 5,083 / 5,819 | 0% | 0.25% | 专用算术模块在 $N=10$ 下仍难泛化 |
| LSTM-controlled NALU | 4,973 / 5,327 / 5,770 | 0% | 0% | OOD 中位误差为 STRAT 的 22 倍以上 |
| STRAT Flat (2D/1H) | 33 / 80 / 293 | 5% | 31% | 压缩至 2 维 Type 子空间仍保持稳定锁定 |
| STRAT Flat MH (2D/2H) | 38 / 97 / 314 | 2% | 27% | 2D 瓶颈下增设双头未带来额外收益 |
| STRAT Compact (3D/1H) | 34 / 77 / 266 | 3% | 31% | 3 维正交单纯形配置，与 4D 接近 |
| STRAT Std (4D/1H) | **33** / **77** / **258** | 4% | **31%** | 中位 OOD MAE 较基线降低 35 倍 |

### 关键发现
- **“诚实失败”与“虚伪成功”的分野**：在 12 组标准 Transformer 消融中，最危险的是 Config Bfa（冻结完美注意力，ID MAE 6.2 但 OOD 11,817）与 Config Cb（人工平衡信噪比，ID MAE 1.8 但 OOD 11,916）。即便路由完全正确，只要残差流未分层，稠密层依然会把数值幅值当作决策边界代理，造成“幅值泄漏”。
- **软惩罚无法替代硬隔离**：在 Config Bortho 中通过 $\lambda \sum (W_{gate}[:, D_0])^2$ 对数值依赖施加软正则惩罚，以及在 Config Cc 中叠加高增益与软惩罚，OOD 中位误差仍高达 9,750 与 5,611；只有架构上物理切断连接，才能真正消除线性捷径。
- **极低维正交即足够**：在 $N=10$ 实验中，Type 子空间从 4D 压缩到 2D，逻辑锁定率仍稳定在 31%（前 10% 运行 OOD MAE 为 33）。中位 MAE 停留在 258 主要是因为随机抽取的 10 条样本偶尔缺乏足够运算符多样性，并非架构瓶颈。
- **极少样本逼近全量 SOTA**：在保留原始预测目标的 5 个基准上，STRAT 仅凭 10 个基础样本（配以保标签对称变换）就取得了接近甚至持平全量 SOTA 的表现，例如在 PMLB M-of-N 上以不到 9% 的数据量实现 100.00% ID/OOD 零方差准确率，在 SATNet Sudoku 上仅用 0.1% 基础棋盘达到 86.58% 精确棋盘准确率。

## 亮点与洞察
- **用编程语言理论视角诊断深度学习顽疾**：作者把标准 Transformer 的失败类比为无类型（unityped）空间中的“数据-控制干扰”，并用关系参数性（Relational Parametricity）解释 STRAT 的价值——逻辑门在架构上被禁止窥探数值内容，只能按类型路由。这种跨学科抽象直击问题本质，解释了为何单纯加 LayerNorm 或课程学习统统失效。
- **从“顿悟”到“拓扑锁定”的范式反转**：传统观点认为模型需要海量数据才能“顿悟”抽象规则，本文展示样本效率很大程度上是假设空间拓扑约束的副产品。把线性插值捷径从解空间中删掉后，梯度下降在 10 个样本的超拟合状态下反而被迫滑入唯一剩下的正确逻辑极小值。
- **无监督诱导语义几何结构**：无需任何人工语义标签，隔离后的 Type 子空间像一个“高压釜”，逼迫梯度下降自发形成对跖运算符几何与干扰项零空间塌缩。这一思路对设计模块化神经符号系统及构建抗幅值攻击的“System 2”推理子层（如把感知层输出的符号类型送入 STRAT 推理模块）具有直接迁移价值。

## 局限与展望
- **模拟门控的“Sigmoid 税”**：尽管 STRAT 消除了语义干扰，连续 Sigmoid 函数在逼近离散布尔开关时仍存在未完全饱和的残余误差（成功算术模型的 MAE $\approx 25$–$33$）。作者建议未来在训练后期引入温度退火，逐步把 Sigmoid 结晶为硬阶跃函数（Heaviside）以逼近零误差离散电路。
- **多任务评估高度依赖任务特定的 Type/Data 划分**：虽然在简单算术和选择性求和上验证了随机初始化的潜类型发现，但在第 7 节的 11 个复杂基准（数独、SAT、表格逻辑等）中，STRAT 均使用了人工预定义的任务特定 Type/Data 输入编码，且在数独、井字棋、生命游戏等任务上借助了保标签对称数据增强（如旋转、置换）。如何在自然语言等非结构化模态中自动发现并动态切分 Data 与 Type，仍是通向通用大模型的关键缺口。
- **架构规模与适用范围尚停留在微型模型**：本文实验全部聚焦于几千到几十万参数的微型模型与规则明确的符号/表格任务。如何在十亿级参数、多义性（polysemantic）显著的通用语言模型中引入或检测隐式分层子空间，需要后续研究验证。

## 相关工作与启发
- **vs Grokking 与相对位置编码（Power et al., 2022; Shaw et al., 2018; Ruoss et al., 2023）**：前人多将 Transformer 算术外推失败归咎于位置编码缺失，或视其为需漫长正则化等待的顿悟过程；本文证明即便给出完美 ALiBi 位置偏置与路由，统一向量空间仍因数据-控制干扰而失败，并给出了架构层面的即时解法。
- **vs NALU / NAC（Trask et al., 2018; Madsen & Johansen, 2020）**：NALU/NAC 同样追求数值无关的算术泛化，但依赖高度特化的算术单元；STRAT 仅通过重组标准 Transformer 的注意力与 GLU 即可实现更通用的逻辑路由，且在 $N=10$ 序列算术中将中位 OOD 误差比 LSTM-NALU 降低了 22 倍以上。
- **vs 机制可解释性与 Copy-Suppression Heads（Elhage et al., 2022; McDougall et al., 2023）**：前人在 GPT-2 中观察到通过路由负副本抵消朴素复制的“复制抑制头”；本文在 STRAT 中解剖出的“剪切-粘贴”吸引子表明，这种相消干涉并非偶然统计修正，而是残差流上实现算法操作的基本几何原语。

## 评分
- 新颖性: ⭐⭐⭐⭐⭐ 将编程语言理论中的类型分层与关系参数性引入 Transformer 残差流，视角敏锐且机制剖析极具说服力。
- 实验充分度: ⭐⭐⭐⭐☆ 12 组失败分类消融、400 种子拓扑锁定与 11 个多样化基准非常扎实，但在复杂任务上仍依赖手工 Type 编码，尚未延伸至自然语言大模型。
- 写作质量: ⭐⭐⭐⭐⭐ 从存在性构造、失败解剖到架构提出与权重取证层层递进，逻辑严密、图表与附录细节透明。
- 价值: ⭐⭐⭐⭐☆ 为理解 Transformer 符号推理瓶颈和提升少样本 OOD 鲁棒性提供了极具启发性的架构先验与理论抓手。

<!-- RELATED:START -->

<div class="related-papers" markdown="1">

## 相关论文

- [\[ICLR 2026\] The Geometry of Reasoning: Flowing Logics in Representation Space](../../ICLR2026/interpretability/the_geometry_of_reasoning_flowing_logics_in_representation_space.md)
- [\[ICLR 2026\] Interpretable 3D Neural Object Volumes for Robust Conceptual Reasoning](../../ICLR2026/interpretability/interpretable_3d_neural_object_volumes_for_robust_conceptual_reasoning.md)
- [\[ACL 2025\] Towards Explainable Temporal Reasoning in Large Language Models: A Structure-Aware Generative Framework](../../ACL2025/interpretability/towards_explainable_temporal_reasoning_in_large_language_models_a_structure-awar.md)
- [\[CVPR 2026\] VIRO: Robust and Efficient Neuro-Symbolic Reasoning with Verification for Referring Expression Comprehension](../../CVPR2026/interpretability/viro_robust_and_efficient_neuro-symbolic_reasoning_with_verification_for_referri.md)
- [\[CVPR 2026\] PRISM: Prototype-based Reasoning with Inter-modal Semantic Mining for Interpretable Image Recognition](../../CVPR2026/interpretability/prism_prototype-based_reasoning_with_inter-modal_semantic_mining_for_interpretab.md)

</div>

<!-- RELATED:END -->
