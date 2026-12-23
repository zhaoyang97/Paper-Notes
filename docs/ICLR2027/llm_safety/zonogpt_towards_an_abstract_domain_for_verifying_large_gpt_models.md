---
title: >-
  [论文解读] ZonoGPT: Towards An Abstract Domain for Verifying Large GPT Models
description: >-
  [ICLR 2027][安全][神经网络形式化验证] 本文提出面向大型 GPT 模型的结构化 Zonotope 抽象域 ZonoGPT，通过共享/局部生成元分解、块后生成元约简以及融合注意力与 LayerNorm 抽象变换，在显存开销与网络深度无关的前提下首次将标准 HuggingFace GPT-2 Medium（24 层、3 亿+参数）纳入形式化验证范围，在 2,880 个文本与视觉鲁棒性实例上成功认证 1,339 个（46.5%），而全部基线均为 0。
tags:
  - "ICLR 2027"
  - "安全"
  - "神经网络形式化验证"
  - "抽象域"
  - "结构化 Zonotope"
  - "GPT-2"
  - "鲁棒性认证"
---

[![在线阅读](https://img.shields.io/badge/%E5%9C%A8%E7%BA%BF%E9%98%85%E8%AF%BB-papernotes.org-1f6feb?style=flat-square&logo=readthedocs&logoColor=white)](https://papernotes.org/ICLR2027/llm_safety/zonogpt_towards_an_abstract_domain_for_verifying_large_gpt_models/)  
📖 在 [papernotes.org](https://papernotes.org/ICLR2027/llm_safety/zonogpt_towards_an_abstract_domain_for_verifying_large_gpt_models/) 阅读本文：支持目录导航、公式/图表渲染与全站搜索。

# ZonoGPT: Towards An Abstract Domain for Verifying Large GPT Models

**会议**: ICLR 2027  
**arXiv**: [2609.34457](https://arxiv.org/abs/2609.34457)  
**OpenReview**: [https://openreview.net/forum?id=AV3WQu1TNa](https://openreview.net/forum?id=AV3WQu1TNa)  
**领域**: LLM 安全  
**关键词**: 神经网络形式化验证, 抽象域, 结构化 Zonotope, GPT-2, 鲁棒性认证  
**网页版**: [https://papernotes.org/ICLR2027/llm_safety/zonogpt_towards_an_abstract_domain_for_verifying_large_gpt_models/](https://papernotes.org/ICLR2027/llm_safety/zonogpt_towards_an_abstract_domain_for_verifying_large_gpt_models/)  

## 一句话总结
本文提出面向大型 GPT 模型的结构化 Zonotope 抽象域 ZonoGPT，通过共享/局部生成元分解、块后生成元约简以及融合注意力与 LayerNorm 抽象变换，在显存开销与网络深度无关的前提下首次将标准 HuggingFace GPT-2 Medium（24 层、3 亿+参数）纳入形式化验证范围，在 2,880 个文本与视觉鲁棒性实例上成功认证 1,339 个（46.5%），而全部基线均为 0。

## 研究背景与动机
基于 Transformer 的大语言模型（尤其是 GPT 系列）已广泛用于推理、代码生成与多模态智能体任务，但对抗提示仍能篡改预测或绕过安全护栏，而本地化部署又使云端审核机制失效。经验性红队评测只能暴露被测样本上的失败，无法给出可审计的部署前保证。神经网络验证（NNV）通过抽象解释或分支定界证明输入邻域内全部输出满足安全与鲁棒性属性，但现有 Transformer 验证工具距离真实大模型仍有巨大鸿沟：DeepZ、$\alpha\beta$-CROWN 等经典抽象域或求解器会随序列长度与深度产生爆炸式内存开销；Shi 等人与 PBVerifier 至多处理 3 个简化模块；DeepT 虽可扩展到 12 层但使用大幅缩水配置与受限扰动；均无法覆盖标准 HuggingFace GPT-2 架构。

在可扩展性之外，深层 Transformer 的精度保持同样棘手。每经过一个非线性算子，抽象域的过近似误差都会逐层累积。CoVeNN 虽然通过分块假设-保证分解降低了内存压力，但在块边界退化为区间界，导致跨层相关性迅速丢失、验证精度雪崩；另一些工作仅收紧 softmax 或 $QK^\top$ 等孤立算子的松弛，却忽略了残差分支与主分支共享输入噪声符号的关键相关性，在 4 层以上的网络中界会迅速发散。

本文针对标准 pre-LayerNorm GPT 架构提出全新抽象域设计：**核心 idea：用「共享生成元 + 局部生成元 + 独立区间」的结构化 Zonotope 配合每块后的生成元约简，把空间复杂度解耦于网络深度；同时对强耦合的 Attention 残差块与 LayerNorm 采用基于一阶泰勒展开的融合抽象变换，对逐坐标作用的 MLP-GELU 采用符号保持的顺序仿射变换，从而在 24 层 GPT-2 Medium 上兼顾可扩展性与紧密界。**

## 方法详解

### 整体框架
给定由 $T$ 个残差组件串联而成的标准 GPT-2 模型 $F = \Phi_T \circ \cdots \circ \Phi_1$ 以及输入 $\ell_\infty$ 扰动球 $(x_0, r)$，ZonoGPT 先把输入区间编码为仅含局部生成元的结构化 Zonotope，再逐块向前传播抽象状态并最终具体化为输出上下界 $(\underline{y}, \overline{y})$。每进入一个残差块前，先把上一块残余的区间半径无损转化为新的局部生成元，使残差捷径与非线性分支共享同一批噪声符号；随后根据块类型分别走融合 Attention 变换或顺序 MLP 变换（其中 LayerNorm 单独融合、GELU 用仿射包络）；每块结束后立即执行生成元约简，将超额生成元折叠回区间半径，确保跨层传播的显存占用恒定，不随层数 $L$ 增长。

```mermaid
%%{init: {'flowchart': {'rankSpacing': 24, 'nodeSpacing': 28, 'padding': 6, 'wrappingWidth': 400}}}%%
flowchart TD
    A["输入扰动球 (x0, r)"] --> B["结构化 Zonotope 表示<br/>共享生成元 G + 局部生成元 L + 区间 b"]
    B --> C["区间转局部生成元<br/>为残差分支共享噪声符号"]
    C -->|Attention 残差块| D["融合 Attention 残差变换<br/>中心值 + JVP + Softmax 零和局部生成元"]
    C -->|MLP 残差块| E["融合 LayerNorm 与顺序仿射 GELU<br/>逐 token 泰勒融合 + 分段/ReLU 双界交集"]
    D --> F["生成元约简<br/>保留 Top-m 共享与 Top-q 局部生成元"]
    E --> F
    F -->|进入下一残差块| C
    F -->|最后一块结束| G["具体化输出上下界 (y_lb, y_ub)"]
```

### 关键设计

**1. 结构化 Zonotope 表示：解耦跨 token 与 token 内相关性**

标准 DeepZ 把输入序列 $S \times d$ 展平为 $Sd$ 个稠密生成元，每个生成元都带 $Sd$ 个系数，仅在 GPT-2 Small（$S=512, d=768$）输入层就需要 $S^2 d^2 \cdot 8\text{ B} = 1152\text{ GiB}$ 显存，尽管每个输入坐标最初只影响自身所在 token。ZonoGPT 显式区分三种误差来源，将抽象状态定义为：

$$\mathcal{Z}(c, G, L, b) = \left\{ c + \sum_{j=1}^{m} G_j \epsilon_j + \sum_{s=1}^{S} \operatorname{emb}_s(L_s \epsilon_s^{\mathrm{loc}}) + e : \|\epsilon\|_\infty \le 1,\ \|\epsilon_s^{\mathrm{loc}}\|_\infty \le 1,\ |e| \le b \right\}$$

其中 $c$ 为中心点；$G$ 包含至多 $m$ 个跨 token 共享生成元，用于保留 Attention 混合后的全局序列相关性；$L_s$ 为仅作用于第 $s$ 个 token 的 $q_s$ 个局部生成元（通过行嵌入 $\operatorname{emb}_s$ 放置，不存储跨 token 的零元素，GPT-2 Small 输入层因此降至 $2.25\text{ GiB}$）；$b \ge 0$ 则以独立区间吸收剩余高阶误差。这种结构既避免了稠密生成元的平方级序列开销，又在需要紧界的维度上保留了符号相关性。

**2. 融合 Attention 残差变换：联合包络捷径与自注意力，并用零和性质收紧 Softmax 误差**

在自注意力残差块 $A(x) = x + W_o \operatorname{concat}(P_h V_h) + b_o$（前置 LayerNorm）中，$QK^\top$、Softmax 与 $PV$ 高度耦合，且主分支与残差捷径 $x$ 共享同一输入。逐算子过近似会在相加前引入大量独立生成元并破坏分支抵消（论文 2-token 示例中 DeepZ 膨胀到 34 个生成元，给出 $[-1.24, 1.98]$ 无法验证 $>0$）。ZonoGPT 将整个 Attention 残差块视为单一映射，围绕中心 $c$ 做一阶泰勒展开：中心输出 $A(c)$ 直接前向求值；每个输入生成元 $H_j$ 通过雅可比-向量积（JVP）$J_A(c)H_j = H_j + J_B(c)H_j$ 同时穿过捷径与注意力分支，完整保留两路相关性；剩余非线性误差 $e_A = A(x) - A(c) - J_A(c)(x-c)$ 由定理 1 拆为 Softmax 误差 $e_P V$、Value 误差 $P e_V$ 与双变动乘积 $\delta P \delta V$ 三项：

$$|e_A| \le |W_o| \operatorname{concat}\!\left( R_P |V| + P R_V + (f_P + R_P)(f_V + R_V) \right)$$

更进一步，由于 Softmax 每行和恒为 $1$，其误差行和满足 $\sum_j (e_P)_{ihj} = 0$。利用这一零和恒等式，给每个投影中心值 $\bar{v}_{hj} = W_o^{(h)} V_{hj}(c)$ 同减任意与 $j$ 无关的偏移 $a_{ih}$ 不改变加权和：$\sum_j (e_P)_{ihj}\bar{v}_{hj} = \sum_j (e_P)_{ihj}(\bar{v}_{hj} - a_{ih})$。ZonoGPT 取加权中位数作为最优 $a_{ih}$ 以最小化半径，并将该 Softmax 误差编码为局部生成元而非粗糙区间，从而把 2-token 示例的输出界从 $[-1.24, 1.98]$ 收紧至 $[0.11, 0.69]$。局部输入生成元经 $J_A(c)$ 映射后，仅源 token 行保留为局部生成元，跨 token 泄露部分汇总进区间 $b_A$。

**3. 融合 LayerNorm 与顺序仿射 GELU：按算子耦合特性分治 MLP 残差块**

MLP 残差块 $M(x) = x + W_2 g(W_1 \operatorname{LN}(x) + b_1) + b_2$ 包含两类性质截然不同的非线性：LayerNorm 通过同一 token 内的均值与方差把全部特征强耦合，若拆开求界会丢失特征间抵消；而随后的两层仿射映射在 Zonotope 下完全精确，tanh-GELU 则逐坐标独立作用，不存在 $QK^\top$ 式双线性乘积。因此 ZonoGPT 对 LayerNorm 单独采用中心泰勒融合，保留每个共享/局部生成元的雅可比像 $J_{\mathrm{LN}}(c_s)H_j$，仅将二阶余项 $R_N$ 放入区间；随后对仿射层与 GELU 做顺序传播。

针对 tanh-GELU 在预激活区间 $[\ell_k, u_k]$ 上的包络，ZonoGPT 取割线斜率 $a_k = \frac{g(u_k) - g(\ell_k)}{u_k - \ell_k}$，并用两种可靠界求交来收紧残差 $q(t) = g(t) - a_k t$ 的上下界 $[r_k^{\mathrm{lb}}, r_k^{\mathrm{ub}}]$：一是将区间等分为 $K=32$ 段，结合 $|g''(t)|$ 上界计算分段线性插值误差；二是利用全局关系 $g(t) = \operatorname{ReLU}(t) - e_{\mathrm{relu}}(t)$（其中 $0 \le e_{\mathrm{relu}}(t) \le e_{\max} \approx 0.1703$）在端点与零点求极值。取交集后令 $m = (r^{\mathrm{lb}} + r^{\mathrm{ub}})/2$、$d = (r^{\mathrm{ub}} - r^{\mathrm{lb}})/2$，得到保持全部输入噪声符号的仿射输出（仅新增对角局部生成元 $\operatorname{diag}(d_s)$）。作者还在 Lean 4 中无 `sorry` 地机械化验证了 LayerNorm、仿射 GELU、融合 Attention 与 MLP 变换的可靠性定理。

**4. 区间转局部生成元与生成元约简：实现与网络深度无关的空间复杂度**

每块变换前，ZonoGPT 先依据引理 1 将区间项 $|e_s| \le b_s$ 等价转换为对角局部生成元 $[L_s \mid \operatorname{diag}(b_s)]$ 并将 $b_s$ 置零，保证残差块内捷径与非线性支路能共享这些符号（融合 Attention 的可靠性证明也要求输入 $b=0$）。每块结束后，再按生成元绝对系数和排序，仅保留 Top-$m$ 个共享生成元与每 token Top-$q$ 个局部生成元，将丢弃生成元的绝对值和累加回区间半径 $b$（引理 2 保证包含关系）。实验中将共享与局部生成元总显存池固定上限为 $512\text{ MiB}$（即 $m+q \le C = \max\{64, \lfloor 2^{29}/(4Sd) \rfloor\}$，动态分配 $m=\min(\hat{m}, C)$、$q=\min(\hat{q}, C-m)$）。整套机制把空间复杂度锁定在 $O(Sd(m+q+1) + Sd^2 + HS^2 d)$，完全独立于网络深度 $L$，而 DeepZ 为 $O(L S^2 d^2)$。

### 一个完整示例
论文第 3 节给出一个 $S=2$ tokens、隐藏维度 $d=2$、单头的 Attention 残差块示例：输入中心 $c = [[0, 0], [0.7, -0.8]]$，扰动半径 $r=0.02$，待证属性为第一个输出坐标 $[A(x)]_{1,1} > 0$。在存储端，DeepZ 需要 16 个输入系数，ZonoGPT 仅需 8 个局部系数；在传播端，逐算子 DeepZ 经过 LayerNorm、$QK^\top$ 与 Softmax 后生成元膨胀到 34 个，具体化得到 $[A(X)]_{1,1} \in [-1.24, 1.98]$，验证失败。ZonoGPT 用融合 Attention 变换直接计算中心输出 $A(c)$、同时穿过捷径与注意力的雅可比像 $J_A(c)G$ 以及带零和偏移的 Softmax 局部生成元，最终得到紧凑界 $[A(X)]_{1,1} \in [0.11, 0.69]$，成功证明 $[A(x)]_{1,1} > 0$。

## 实验关键数据

### 主实验
实验在官方 HuggingFace GPT-2 Small（宽 768、12 头、2/4/8/12 层）与 GPT-2 Medium（宽 1024、16 头、2/4/8/24 层，最高 353.8M 参数）上构造 2,880 个验证实例（MNIST 图像按 28 行投射为 token，对全部 784 像素施加 $\ell_\infty$ 扰动；SST 情感分类从头用 IBP 训练，对 1 或 3 个 token embedding 施加 $\ell_\infty$ 扰动，半径覆盖 $10^{-5}$ 至 $10^{-3}$），运行于单卡 RTX 4090（24 GB VRAM）。全部外部基线（IBP、DeepZ、$\alpha\beta$-CROWN、CoVeNN）验证成功数均为 0：DeepZ 与 $\alpha\beta$-CROWN 全线 OOM，IBP 与 CoVeNN 界过松无法证出任何实例；ZonoGPT-A（仅融合 Attention、顺序处理 MLP）共证出 1,339 / 2,880（46.5%）。

| 数据集 | 模型 | 层数 | IBP (证出/秒) | DeepZ / $\alpha\beta$-CROWN | CoVeNN (证出/秒) | ZonoGPT-M (证出/秒) | ZonoGPT-D (证出/秒) | ZonoGPT-F (证出/秒) | ZonoGPT-A (证出/秒) |
|---|---|---|---|---|---|---|---|---|---|
| MNIST | GPT-2 Small | 2 | 0 / 3.6 | OOM | 0 / 5769.8 | 36 / 215.3 | 36 / 826.2 | 108 / 544.5 | **144** / 1507.2 |
| MNIST | GPT-2 Small | 12 | 0 / 18.3 | OOM | 0 / 33440.1 | 0 / 1232.9 | 0 / 4435.2 | 54 / 6688.8 | **72** / 15862.0 |
| MNIST | GPT-2 Medium | 2 | 0 / 3.6 | OOM | 0 / 10472.1 | 36 / 291.9 | 36 / 729.3 | 108 / 788.3 | **126** / 1463.0 |
| MNIST | GPT-2 Medium | 24 | 0 / 39.2 | OOM | 0 / 71257.8 | 0 / 2612.2 | 0 / 9595.7 | **9** / 5105.6 | **9** / 28909.9 |
| SST | GPT-2 Small | 2 | 0 / 50.2 | OOM | 0 / 8122.4 | 24 / 112.5 | 50 / 581.9 | 87 / 790.2 | **94** / 1962.7 |
| SST | GPT-2 Small | 12 | 0 / 68.5 | OOM | 0 / 41694.3 | 0 / 1022.4 | 0 / 3992.4 | 72 / 12677.0 | **84** / 17096.6 |
| SST | GPT-2 Medium | 2 | 0 / 66.5 | OOM | 0 / 15233.8 | 42 / 143.5 | 66 / 729.9 | 91 / 1027.2 | **108** / 2105.2 |
| SST | GPT-2 Medium | 24 | 0 / 112.2 | OOM | 0 / 149360.1 | 0 / 1507.0 | 0 / 8472.1 | 24 / 18784.8 | **25** / 29873.8 |
| **总计 (全 16 组)** | **全部模型** | **2–24** | **0 / 688.8** | **OOM** | **0 / 569409.8** | **139 / 11657.6** | **201 / 46720.8** | **1120 / 83479.4** | **1339 / 157325.4** |

### 消融实验
通过四种内部变体（D：均不融合；M：仅融合 MLP；F：两者均融合；A：仅融合 Attention、MLP 顺序传播）对比融合策略在深层网络与大扰动半径下的影响：

| 配置 | 总证出数 (/2880) | 深层 4–24 块证出 (/2160) | $\epsilon=10^{-4}$ 证出 | $\epsilon=5\times 10^{-4}$ 证出 | 单实例中位耗时 | 说明 |
|---|---|---|---|---|---|---|
| ZonoGPT-D (全分解) | 201 (7.0%) | 13 (0.6%) | ~0 | 0 | 11s | 无融合 Attention，深层几乎失效 |
| ZonoGPT-M (仅融合 MLP) | 139 (4.8%) | 1 (0.05%) | ~0 | 0 | 3s | 融合 MLP 虽最快，但精度最差 |
| ZonoGPT-F (全融合) | 1120 (38.9%) | 726 (33.6%) | 228 | 9 | 21s | 融合 Attention 带来质变，大半径受 MLP 泰勒余项拖累 |
| **ZonoGPT-A (仅融合 Attention)** | **1339 (46.5%)** | **867 (40.1%)** | **305** | **68** | **38s** | 最佳精度，较全融合 F 再提升 19.6% |

### 关键发现
- **融合 Attention 是深层验证的决定性因素**：在超过 2 层的模型（2,160 个实例）上，ZonoGPT-A 证出 867 个（40.1%），而未融合 Attention 的 ZonoGPT-D 与 ZonoGPT-M 分别只证出 13 个和 1 个（不足 1%），且在 $\epsilon=10^{-4}$ 时几乎归零。
- **顺序 MLP 显著优于融合 MLP**：ZonoGPT-A 比双融合 ZonoGPT-F 多证出 19.6%（1,339 vs. 1,120），且优势随扰动半径增大急剧拉大（$\epsilon=5\times 10^{-4}$ 时为 68 vs. 9）。原因在于 MLP 内部仿射层在 Zonotope 下完全精确、GELU 逐坐标独立，顺序处理避免了整块泰勒展开引入的二次曲率余项爆炸。
- **精度与速度呈现清晰权衡**：融合 MLP 能将单实例中位耗时从 38s（ZonoGPT-A）压低至 21s（ZonoGPT-F），在 24 层 GPT-2 Medium 上差距更明显（约 29k s vs. 5k–19k s），而 CoVeNN 尽管耗时最高（中位 >150s，总计 569k s）却因块间区间化仍无一证出。

## 亮点与洞察
- **按耦合结构而非统一模板设计抽象变换**：同样是残差块，作者没有一刀切地全部融合或全部分解，而是针对 Attention 强双线性耦合用整块 JVP 融合、针对 MLP 仿射精确+逐元素非线性采用「LayerNorm 融合 + GELU 顺序仿射」，并经消融证实这比全融合高出 19.6%。
- **用 Softmax 误差零和性质构造加权中位数偏移**：直接利用 $\sum_j (e_P)_{ihj} = 0$ 将每个投影值平移减去加权中位数 $a_{ih}$ 再建局部生成元，以极低代价把 Softmax 非线性余项转化为紧凑的局部符号表示，是可迁移至其他归一化/注意力算子验证的精妙技巧。
- **Lean 4 机械化证明消除手工推导隐患**：所有核心可靠性定理（LayerNorm、GELU、融合 Attention、顺序与融合 MLP）均在 Lean 4 中无 `sorry` 形式化证明，并借此发现了 Softmax 泰勒余项中 $M$ 必须按行而非逐元素取值的微妙正确性条件。

## 局限与展望
- **模型规模与任务形态仍偏早期**：虽然首次覆盖标准 GPT-2 Medium（353.8M 参数），但距离当代数十亿至千亿参数 LLM 仍有数量级差距；且实验均针对分类头（MNIST 图像行与 SST 文本嵌入扰动），尚未覆盖自回归多步解码与 KV Cache。
- **对扰动半径与训练方式敏感**：在 24 层 GPT-2 Medium 上仅证出 9/180（MNIST）与 25/180（SST），且 SST 模型是从头经 IBP 鲁棒训练得到的，对未经验证感知训练的标准预训练大权重模型的认证能力仍待考察。
- **时间开销与未来扩展方向**：单实例在深层模型上需数十至数百秒，且浮点实现中部分辅助界（如 $e_{\max}$）未采用严格定向舍入；作者指出未来可将抽象域扩展至联合包络自回归 KV Cache，以及适配 Diffusion Transformer（DiT）等架构。

## 相关工作与启发
- **vs DeepZ / $\alpha\beta$-CROWN**：经典 Zonotope 与多面体分支定界方法在标准 GPT-2 宽度与序列长度下因稠密生成元或反代开销直接 OOM；ZonoGPT 用共享/局部生成元分层与块后约简将显存与层数解耦，在 24 GB 消费级显卡上跑通 24 层 GPT-2 Medium。
- **vs CoVeNN**：CoVeNN 通过分块假设-保证分解避免 OOM，但块边界退化为区间导致深层精度崩塌（0/2880）；ZonoGPT 在块边界保留受控预算的共享与局部生成元，兼顾了内存可控与跨块相关性。
- **vs DeepT / PBVerifier / Shi et al.**：先前 Transformer 验证工作依赖简化 LayerNorm、不支持 GELU，或面向 BERT 风格 post-LayerNorm 仅优化孤立算子松弛；ZonoGPT 面向标准 HuggingFace pre-LayerNorm GPT-2 完整支持标准 LayerNorm 与 tanh-GELU，并以残差块融合避免误差跨分支发散。

## 评分
- 新颖性: ⭐⭐⭐⭐☆ 结构化 Zonotope、块级耦合感知融合与 Softmax 零和局部生成元组合扎实，且有 Lean 4 机械化背书。
- 实验充分度: ⭐⭐⭐⭐☆ 覆盖 2–24 层标准 GPT-2 Small/Medium 的 2,880 个跨模态实例与完整消融，但 SST 依赖从头 IBP 训练且尚未验证自回归生成。
- 写作质量: ⭐⭐⭐⭐⭐ 动机清晰、2-token 数值示例直观、附录推导与 Lean 证明细节完备。
- 价值: ⭐⭐⭐⭐⭐ 首次在消费级 GPU 上把形式化验证推进到 3 亿+参数标准 GPT-2 架构，为大模型可审计安全验证迈出关键一步。

<!-- RELATED:START -->

<div class="related-papers" markdown="1">

## 相关论文

- [\[NeurIPS 2025\] Approximate Domain Unlearning for Vision-Language Models](../../NeurIPS2025/llm_safety/approximate_domain_unlearning_for_visionlanguage_models.md)
- [\[ICLR 2027\] Defenses at Odds: Measuring and Explaining Defense Conflicts in Large Language Models](defenses_at_odds_measuring_and_explaining_defense_conflicts_in_large_language_mo.md)
- [\[ICLR 2027\] OLMo-Detect: A Multi-Stage, Confounder-Controlled Benchmark for Membership Inference on Large Language Models](olmo-detect_a_multi-stage_confounder-controlled_benchmark_for_membership_inferen.md)
- [\[ACL 2026\] SWAN: Semantic Watermarking with Abstract Meaning Representation](../../ACL2026/llm_safety/swan_semantic_watermarking_with_abstract_meaning_representation.md)
- [\[ICLR 2027\] Is Forgetting Unified? Exploring Concept Unlearning in Unified Multimodal Models](is_forgetting_unified_exploring_concept_unlearning_in_unified_multimodal_models.md)

</div>

<!-- RELATED:END -->
