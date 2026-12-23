---
title: >-
  [论文解读] There and Back Again: Bidirectional Diffusion Bridges for Multimodality Translation
description: >-
  [ICLR 2027][图像生成][扩散桥] 本文提出双向图文扩散桥模型 BIT，通过正反向随机微分方程在连续文本词元嵌入与图像潜变量之间直接构造可逆的扩散桥，在一个统一框架内实现文生图、图生文、跨模态随机变体生成与结构保持的图像编辑，并在图文翻译和细胞命运建模任务上与噪声到数据扩散基线持平或更优。
tags:
  - "ICLR 2027"
  - "图像生成"
  - "扩散桥"
  - "双向跨模态翻译"
  - "文生图"
  - "图像描述生成"
  - "随机微分方程"
---

[![在线阅读](https://img.shields.io/badge/%E5%9C%A8%E7%BA%BF%E9%98%85%E8%AF%BB-papernotes.org-1f6feb?style=flat-square&logo=readthedocs&logoColor=white)](https://papernotes.org/ICLR2027/image_generation/there_and_back_again_bidirectional_diffusion_bridges_for_multimodality_translati/)  
📖 在 [papernotes.org](https://papernotes.org/ICLR2027/image_generation/there_and_back_again_bidirectional_diffusion_bridges_for_multimodality_translati/) 阅读本文：支持目录导航、公式/图表渲染与全站搜索。

# There and Back Again: Bidirectional Diffusion Bridges for Multimodality Translation

**会议**: ICLR 2027  
**arXiv**: [2608.27885](https://arxiv.org/abs/2608.27885)  
**代码**: [https://github.com/gabeguo/bit_diffusion](https://github.com/gabeguo/bit_diffusion)  
**领域**: 图像生成  
**关键词**: 扩散桥, 双向跨模态翻译, 文生图, 图像描述生成, 随机微分方程  
**网页版**: [https://papernotes.org/ICLR2027/image_generation/there_and_back_again_bidirectional_diffusion_bridges_for_multimodality_translati/](https://papernotes.org/ICLR2027/image_generation/there_and_back_again_bidirectional_diffusion_bridges_for_multimodality_translati/)  

## 一句话总结
本文提出双向图文扩散桥模型 BIT，通过正反向随机微分方程在连续文本词元嵌入与图像潜变量之间直接构造可逆的扩散桥，在一个统一框架内实现文生图、图生文、跨模态随机变体生成与结构保持的图像编辑，并在图文翻译和细胞命运建模任务上与噪声到数据扩散基线持平或更优。

## 研究背景与动机
连续空间扩散模型与流匹配已成为跨模态生成（尤其是文本到图像生成）的主流范式，例如 Stable Diffusion 和 FLUX。然而，这些方法在形式上并非直接从文本演化到图像，而是构造一条从各向同性高斯噪声出发、终结于图像潜空间的随机轨迹，再通过交叉注意力将文本作为侧边条件注入漂移网络。由此带来了两个根本局限：其一，生成路径在噪声端与目标图像互信息为零，中间状态本身不包含语义信息，当没有外部文本条件而需要对给定参考图像做往返编辑（如 SDEdit）时，噪声注入会迅速抹除源图像语义；其二，由于文本仅作为单向侧边条件，文生图模型无法沿轨迹反向积分来从图像反推文本，图生文往往只能依赖完全独立的离散自回归视觉语言模型（如 Qwen-VL、LLaVA），割裂了两个互逆任务。

直接构造数据到数据的跨模态传输看似自然，但面临一对核心矛盾：一方面，跨模态翻译本质上是多峰条件分布建模（同一段文本可对应无数张合理图像，反之亦然），这使得 CycleGAN 或裸数据到数据流匹配这类确定性 ODE 映射在没有额外噪声注入技巧时难以覆盖多峰分布；另一方面，文本是离散符号而图像位于连续潜空间，两者在表示形式和张量几何上天然不兼容，且现有扩散桥工作（如 DDBM、BDBM）大多局限于同模态图像到图像翻译，或缺少无条件边缘漂移导致无法使用无分类器引导（CFG）与无条件恢复采样。

本文的切入角度是借助固定、近可逆的连续词元嵌入将文本映射到与图像潜变量完全同构的张量空间，再用随机微积分推导一对共享同一条底层桥测度的正反向 SDE。**核心 idea：提出双向图文扩散桥 BIT，以连续文本嵌入和图像潜变量为两端构造带随机性的高斯扩散桥，通过 Girsanov 定理与 Doob $h$-变换同时学习前向文生图、反向图生文及无条件边缘漂移，从而在单一连续扩散框架中统一双向跨模态生成与源感知往返编辑。**

## 方法详解

### 整体框架
BIT 将跨模态翻译建模为时间 $t \in [0, 1]$ 上的连续随机过程，其中左端点 $X_0$ 表示文本，右端点 $X_1$ 表示图像（或在科学领域表示早期与晚期细胞状态）。前向过程从文本嵌入出发沿正向 SDE 演化至图像潜变量完成文生图，反向过程则从图像潜变量出发沿同一路径测度的解析时间反转 SDE 演化回文本嵌入，再经轻量词元解码器还原为离散文本。在训练阶段，DiT 骨干网络同时学习端点条件漂移与去条件（state-only）边缘漂移，从而在推理阶段既支持双向 CFG 引导，又支持源感知的跨模态往返变体生成与噪声反解编辑。

```mermaid
%%{init: {'flowchart': {'rankSpacing': 24, 'nodeSpacing': 28, 'padding': 6, 'wrappingWidth': 400}}}%%
flowchart TD
    A["离散文本 + 图像"] --> B["统一连续端点构造<br/>Qwen3 词元查表 + SD-VAE 编码 → 4×32×32"]
    B --> C["双向端点条件扩散桥 SDE<br/>前向 T2I 与反向 I2T 共享高斯桥测度"]
    C --> D["无条件边缘投影与双向 CFG<br/>条件/无条件漂移联合训练与引导外推"]
    D -->|条件生成| E["正向采样→VAE 解码图像<br/>反向采样→MLP 解码文本"]
    D -->|往返编辑与变体| F["源感知往返采样与噪声反解编辑<br/>跨模态部分加噪恢复 / SLERP 文本编辑重放"]
```

### 关键设计

**1. 统一连续端点构造：让离散文本与连续图像共享完全一致的张量几何**

扩散桥 SDE 要求两端点位于同一维度的连续欧氏空间，但文本是离散词元序列，若直接取语言模型的上下文相关隐状态，同一个词元会因上下文不同而对应无数向量，导致反向解码极其困难。为此，BIT 为 Qwen3-Embedding-8B 词表中的每个词元独立前向计算一次嵌入，构建一张上下文无关的静态查表字典；再借助 Qwen3 支持的 Matryoshka 表示学习特性，截断保留前 64 维，并将每条描述截断或零填充至固定 64 个词元，恰好得到 $64 \times 64 = 4096$ 维，与 $256 \times 256$ 图像经 SD-VAE 编码得到的 $4 \times 32 \times 32 = 4096$ 潜变量完全等维。

为了让 DiT 无需任何模态专属投影层就能统一处理两端点，每个非填充词元先做 $\ell_2$ 归一化再乘以 $\sqrt{64} = 8$（使每维二阶矩接近图像潜变量量级，同时与精确为零的填充位拉开显著范数差距），随后按行优先顺序将每个 64 维词元拆成 4 个连续的 16 维块，分别填入 $16 \times 16$ 补丁网格中相邻的 4 个 $2 \times 2 \times 4$ 补丁。这样既无损可逆，又通过图像的位置编码自然保留了文本词序。反向生成文本时，只需用共享位置的轻量 MLP（$64 \to 128 \to 128 \to |\mathcal{V}|$）逐位分类并在首个未缩放范数低于 0.1 的位置截断即可，即便输入带噪也能达到 $>99\%$ 的解码准确率。

**2. 双向端点条件扩散桥 SDE：在单一路径测度下导出可模拟的前反向翻译**

噪声到数据扩散只能单向生成，而确定性数据到数据流匹配又无法表达一对多的多峰条件分布。BIT 从无漂移的缩放布朗运动基础过程 $dX_t = \sigma(t)dB_t$ 出发，将目标路径测度 $\mathbb{Q}$ 定义为两端点钉死的高斯桥核在真实联合分布 $p_{\text{data}}(X_0, X_1)$ 上的混合测度。通过有限时间窗上的 Girsanov 定理与 Doob $h$-变换（终点由路径几乎必然连续延拓给出），论文推导出前向文生图 SDE（定理 1）与解析时间反转后的反向图生文 SDE（定理 2）：

$$
d\overrightarrow{X}_t = \sigma(t)^2 \mathbf{f}^\star(\overrightarrow{X}_t, t; \overrightarrow{X}_0)\,dt + \sigma(t)\,dB_t, \qquad
d\overleftarrow{X}_u = \sigma(1-u)^2 \mathbf{r}^\star(\overleftarrow{X}_u, 1-u; \overleftarrow{X}_0)\,du + \sigma(1-u)\,dB_u
$$

其中前向与反向漂移均可由加权 $L^2$ 分数匹配目标以闭式回归目标学习，设 $a(t) = \int_0^t \sigma(s)^2 ds$，中间桥状态 $x_t \sim p_{\text{base}}(x_t \mid x_0, x_1)$ 可解析采样，前向目标为 $\frac{x_1 - x_t}{a(1) - a(t)}$，反向目标为 $\frac{x_0 - x_t}{a(t)}$。在总体最优下，两条 SDE 描述的是同一过程的正反时间遍历，天然具备随机性以建模多峰条件分布，且两端边缘分布严格匹配真实图文联合分布。

**3. 无条件边缘投影与双向 CFG：打通高质量引导与无条件往返恢复**

仅学习端点条件漂移虽然足以完成条件翻译，但既无法套用 CFG 提升生成质量，也无法在缺少源端点提示时从中间状态恢复目标模态。论文在推论 1 与推论 2 中证明，将端点条件置空（$\varnothing$）后得到的仅依赖当前状态的投影漂移 $\bar{\mathbf{f}}(x_t, t)$ 与 $\bar{\mathbf{r}}(x_t, t)$ 存在弱解，且其任意时刻的一维时间边缘分布与原桥测度 $\mathbb{Q}$ 完全一致。

基于此，BIT 在训练中按一定比例随机丢弃端点条件，使同一网络同时估计条件漂移与无条件边缘漂移。在推理阶段，论文提出启发式的双向 CFG 外推公式 $\mathbf{f}_\theta(x_t, t, x_0, \omega) = (1+\omega)\mathbf{f}_\theta(x_t, t; x_0) - \omega \mathbf{f}_\theta(x_t, t; \varnothing)$（反向图生文同理），显著改善了文生图 FID 和图生文困惑度；同时，无条件漂移也为跨模态往返采样提供了无需源端条件的恢复动力学。

**4. 源感知往返采样与噪声反解编辑：把语义信息留在演化轨迹本身**

定理 3 从信息论角度指出：由于文本与图像端点存在正互信息 $I(T; Y) > 0$，在右连续假设下，数据到数据桥在靠近源端点的区间 $[0, \tau)$ 内，其中间状态与目标的互信息严格高于噪声到数据桥（在正相关标量联合高斯情形下，附录 E 进一步证明该优势覆盖整个 $[0, 1)$ 区间即 $\tau = 1$）。这意味着即使撤掉侧边文本条件，BIT 的演化状态本身也能更久地保留源样本语义。

这一性质直接催生了两种原生采样算法：一是**跨模态往返随机变体生成**（算法 1），给定源图像（或源文本），先沿条件反向 SDE 积分至中间时刻 $t_\rho = 1 - \rho$ 引入可控跨模态扰动，再用无条件正向 SDE 积分回 $t = 1$，在高扰动比例下依然能生成语义相关且多样的变体；二是**基于噪声反解的图像编辑**（算法 2），先将无标注源图像反向积分到文本端并解码出伪描述，用 LLM 局部改写词元后对原/新词元嵌入做球面线性插值（SLERP），同时沿原文本到源图像的参考桥路径反解每一步的离散驱动残差 $\widehat{\Delta B}_i$，在编辑后的文本端点上重放同一组残差，从而在不破坏原图空间构图的前提下实现连续语义编辑。

### 损失函数 / 训练策略
受控对比实验采用 DiTXA-L/2（约 7.16 亿参数，24 层、隐藏维 1024、16 头，含交叉注意力与 adaLN-Zero 时间调制），在约 9,900 万对 GPIC 图文数据上训练 200,000 步（全局 batch size 512，AdamW 学习率 $1.5 \times 10^{-4}$，EMA 0.9995，周期性波动率调度 $\alpha=0.95, k=1.0, \epsilon_{\text{SDE}}=0.05$，30% 无条件丢弃率），并联合使用权重 0.5 的第 8 层 DINOv2 图像 REPA 对齐损失（覆盖 15% 带特征样本）。受控实验为正反两向分别训练独立网络以控制算力公平；大规模实验则采用单一共享双向网络 DiTXA-XL/2（10.55 亿参数，28 层、隐藏维 1152），联合累加两向损失训练 122,500 步（batch size 1792，学习率 $2.5 \times 10^{-4}$，10% 无条件丢弃，logit-normal 时间采样，REPA 权重 0.75，64 张 A100 80GB）。词元解码器与桥模型同步用加噪交叉熵训练。

## 实验关键数据

### 主实验
在 GPIC 保留测试集上（T2I 评测 5 万样本，I2T 评测 1 万样本，500 步 Euler-Maruyama 采样），表 1 展示了同骨干、同超参下的受控对比，表 2 展示了 10.55 亿参数共享双向模型开启 CFG 后的效果及外部基础模型参考点：

| 模型（受控对比，DiTXA-L/2，$\omega=0$） | FID ($\downarrow$) | CLIP T2I ($\uparrow$) | Gen PPL ($\downarrow$) | CLIP I2T ($\uparrow$) |
|---|---|---|---|---|
| **BIT（本文）** | 6.23 | 27.10 | **123.4** | 26.99 |
| 噪声到数据扩散（消融数据端点） | **5.73** | **27.13** | 178.2 | 26.42 |
| 数据到数据流匹配（消融随机性） | 279.13 | 20.13 | 169.2 | **27.25** |

| 模型（大规模共享双向模型 DiTXA-XL/2 与外部参考） | FID ($\downarrow$) | CLIP T2I ($\uparrow$) | Gen PPL ($\downarrow$) | CLIP I2T ($\uparrow$) |
|---|---|---|---|---|
| BIT ($\omega=0.0$) | 4.39 | 27.75 | 78.1 | 29.4 |
| **BIT ($\omega=0.5$)** | **2.54** | 28.80 | 61.1 | 29.5 |
| Stable Diffusion 1.5（外部参考，50 步 CFG 7.5） | 9.92 | **33.15** | n/a | n/a |
| Qwen-3-VL-4B-Instruct（外部参考，GPIC 标注源） | n/a | n/a | **37.7** | **31.9** |

在科学领域 LARRY 细胞谱系追踪基准（Day-2 祖细胞 $\leftrightarrow$ Day-6 分化细胞，31,840 训练对 / 3,968 测试对，64 维 TruncatedSVD 潜空间，12 层向量 DiT）上的对比如下：

| 方法 | Fwd MSE ($\downarrow$) | Rev MSE ($\downarrow$) | Fwd MMD ($\downarrow$) | Fate kNN ($\uparrow$) | Clone kNN ($\uparrow$) | Cycle MSE ($\downarrow$) | 平均排名 ($\downarrow$) |
|---|---|---|---|---|---|---|---|
| **BIT（余弦波动率，共享网络）** | 1.388 | 1.262 | 0.0431 | **0.445** | 0.160 | 1.042 / 1.136 | **2.67** |
| BIT（均匀波动率，共享网络） | 1.388 | 1.365 | 0.0446 | 0.404 | 0.182 | 1.307 / 1.418 | 3.33 |
| BIT（均匀波动率，独立网络） | 1.415 | 1.394 | **0.0352** | 0.377 | **0.209** | 1.230 / 1.217 | 3.42 |
| 端点回归（Endpoint Regression） | **1.195** | **1.176** | 0.0847 | 0.336 | 0.047 | 1.076 / 1.102 | 3.75 |
| Rectified Flow | 2.444 | 1.694 | 0.0406 | 0.398 | 0.141 | **0.621 / 1.020** | 3.83 |
| 噪声到数据扩散 | 1.329 | 1.381 | 0.0517 | 0.377 | 0.176 | 1.270 / 1.474 | 4.00 |

### 消融实验
在 DiTXA-L/2 上对图像特征对齐辅助损失（REPA）在图生文方向的作用进行消融（附录 S 表 4）：

| 配置（Image-to-Text） | Gen PPL ($\downarrow$) | CLIP I2T ($\uparrow$) | 说明 |
|---|---|---|---|
| BIT（w/o REPA） | **112.7** | 22.7 | 文本流畅度略好，但图像语义对齐明显偏弱 |
| BIT（REPA $\lambda=0.5$） | 123.4 | **27.0** | 仅牺牲少量困惑度即换来 +4.3 CLIP 语义对齐提升 |

### 关键发现
- **随机性对跨模态翻译至关重要**：将 SDE 换为确定性数据到数据流匹配 ODE 后，文生图 FID 从 6.23 崩溃至 279.13，验证了没有额外噪声注入机制的确定性传输无法建模文本到图像的一对多条件分布。
- **高斯噪声起点并非必需**：受控实验中文生图 FID 仅略逊于噪声到数据扩散（6.23 vs 5.73），而图生文生成困惑度大幅领先（123.4 vs 178.2），且扩展至 1B 共享模型并启用 $\omega=0.5$ CFG 后 FID 降至 2.54、Gen PPL 降至 61.1。
- **高扰动下的语义保持优势**：在跨模态往返随机变体实验（500 样本，$dt=0.004$）中，随扰动比例升高，BIT 在图像与文本两个方向上的语义保真度（DINOv2-L / Qwen3-Embedding 余弦相似度）衰减均显著慢于噪声到数据扩散，同时保持了多样化生成，与定理 3 的互信息直觉一致。
- **图像 REPA 意外惠及图生文**：尽管 REPA 仅对齐图像 DINOv2 特征，在 BIT 共享桥空间中也能将图生文 CLIP 得分从 22.7 提升至 27.0，说明跨模态桥在中间表示层实现了视觉语义与文本生成的有效耦合。
- **科学领域迁移表现突出**：在 LARRY 细胞命运建模中，余弦波动率共享 BIT 取得最佳平均排名（2.67）和最高命运分类准确率（Fate kNN 0.445），而端点回归虽点对点 MSE 最低却严重破坏群体分布（MMD 0.0847）与克隆结构（Clone kNN 0.047）。

## 亮点与洞察
- **用“静态词元查表 + Matryoshka 截断 + 行优先补丁重排”无损打通离散文本与图像潜空间**：绕开了训练专用文本变分自编码器或对比对齐模块的繁琐工程，直接复用了现成 DiT 架构与位置编码，使任何能映射到等维连续空间的模态都能即插即用。
- **严格区分“理论总体最优”与“离散有限样本近似”的数学诚实度**：作者在证明中显式限定 Girsanov / $h$-变换仅在有限时间窗 $[0, T]$ 成立、端点由连续延拓给出，也明确指出状态投影弱解不保证唯一性、CFG 属于启发式外推、有限步 Euler-Maruyama 不是精确端点采样，这种严谨表述在扩散生成论文中非常难得。
- **可迁移的双向编辑范式**：噪声反解重放（Algorithm 2）不限于图文，可迁移至任何连续双向扩散桥任务（如语音-文本、细胞状态-基因扰动、分子构象演化），只要能在源模态侧反解路径驱动残差并在编辑后的端点重放，就能实现结构保持的反事实生成。

## 局限与展望
- **采样步数高且依赖离散数值近似**：图文实验需要 400–500 步 Euler-Maruyama 模拟才能获得高质量输出，且边界 $t=0, 1$ 处的漂移属于网络外推；未来可结合一致性蒸馏、流图（Flow Maps）或高阶桥求解器加速采样。
- **文本端固定长度与绝对能力仍有差距**：当前设计将描述硬性截断/填充至 64 词元以匹配 $4\times 32\times 32$ 潜变量，难以处理长文本；且 1B 模型在图生文上仍落后于 4B 自回归 VLM（Qwen-3-VL-4B-Instruct，Gen PPL 61.1 vs 37.7），在文生图 CLIP 上也低于 SD 1.5（28.80 vs 33.15）。
- **端点几何与多模态扩展尚待系统探索**：当前仅覆盖两模态之间的双向桥，作者也指出尚未系统研究端点几何（如文本嵌入空间分布形状、不同波动率调度）对桥性能的影响，未来可扩展至文本-图像-音频三模态及以上的多端点联合桥接。

## 相关工作与启发
- **vs DDBM (Zhou et al., 2023) & BDBM (Kieu et al., 2025)**：DDBM 等价于本文的反向 SDE 但仅支持单向同模态传输；BDBM 通过 Chapman-Kolmogorov 方程构造双向桥但未推导无条件边缘漂移，因而无法支持 CFG 与无条件往返恢复，且两者均未涉足文本-图像跨模态翻译。
- **vs FlowTok (He et al., 2025) & CrossFlow (Liu et al., 2025)**：两者也尝试数据到数据图文流匹配，但因 ODE 本身确定性而必须额外训练带对比损失的变分编码器来注入随机性，技巧高度绑定图文域；BIT 由桥 SDE 原生提供随机性，无需域特定 VAE 改造，可直接迁移到细胞命运等科学任务。
- **vs ELF (Hu et al., 2026)**：同样利用近可逆连续词元嵌入在连续空间生成文本，但 ELF 仅做单模态噪声到文本的流匹配，未涉及跨模态双向桥接与图文互译。

## 评分
- 新颖性: ⭐⭐⭐⭐⭐ 首次在亿级图文规模上用单一连续双向扩散桥 SDE 统一文生图、图生文与源感知跨模态编辑，打破了文生图必须从高斯噪声出发的惯性假设。
- 实验充分度: ⭐⭐⭐⭐☆ 受控变量消融严谨（涵盖端点、随机性、CFG、REPA 与 1B 缩放）并拓展至 LARRY 细胞命运科学基准，但采样步数消融与更高分辨率/长文本评测仍有提升空间。
- 写作质量: ⭐⭐⭐⭐⭐ 数学推导扎实且边界条件诚实透明，从随机微积分定理到工程实现细节衔接流畅。
- 价值: ⭐⭐⭐⭐☆ 为统一多模态生成模型提供了非自回归、可逆的新范式，其静态连续词元嵌入与噪声反解编辑思路具有很强的跨领域启发意义。

<!-- RELATED:START -->

<div class="related-papers" markdown="1">

## 相关论文

- [\[ICLR 2026\] There and Back Again: On the Relation between Noise and Image Inversions in Diffusion Models](../../ICLR2026/image_generation/there_and_back_again_on_the_relation_between_noise_and_image_inversions_in_diffu.md)
- [\[CVPR 2026\] Bidirectional Normalizing Flow: From Data to Noise and Back](../../CVPR2026/image_generation/bidirectional_normalizing_flow_from_data_to_noise_and_back.md)
- [\[NeurIPS 2025\] Grasp2Grasp: Vision-Based Dexterous Grasp Translation via Schrödinger Bridges](../../NeurIPS2025/image_generation/grasp2grasp_vision-based_dexterous_grasp_translation_via_schrödinger_bridges.md)
- [\[CVPR 2026\] Resolving Endpoint Underfitting in Diffusion Bridges via Noise Alignment](../../CVPR2026/image_generation/resolving_endpoint_underfitting_in_diffusion_bridges_via_noise_alignment.md)
- [\[ICLR 2027\] Registers Matter for Pixel-Space Diffusion Transformers](registers_matter_for_pixel-space_diffusion_transformers.md)

</div>

<!-- RELATED:END -->
