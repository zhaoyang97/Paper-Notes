---
title: >-
  [论文解读] ReGraph: A Computational Account of Emergent Generalization in the "What" and "Where" Dual Visual Streams
description: >-
  [ICLR 2027][可解释性][双视觉通路] 本文提出受生物视觉双通路启发的循环图架构 ReGraph 与关系基元分析管线 RPA，在 Something-Something V2 动作识别任务上证明了网格状空间基与上下文不变性会沿扩展背侧通路协同涌现，且高层网格基可作为可复用的侧向连接路由模板直接支撑分布外泛化。
tags:
  - "ICLR 2027"
  - "可解释性"
  - "双视觉通路"
  - "网格状表征"
  - "涌现泛化"
  - "循环图网络"
  - "关系基元分析"
---

[![在线阅读](https://img.shields.io/badge/%E5%9C%A8%E7%BA%BF%E9%98%85%E8%AF%BB-papernotes.org-1f6feb?style=flat-square&logo=readthedocs&logoColor=white)](https://papernotes.org/ICLR2027/interpretability/regraph_a_computational_account_of_emergent_generalization_in_the_what_and_where/)  
📖 在 [papernotes.org](https://papernotes.org/ICLR2027/interpretability/regraph_a_computational_account_of_emergent_generalization_in_the_what_and_where/) 阅读本文：支持目录导航、公式/图表渲染与全站搜索。

# ReGraph: A Computational Account of Emergent Generalization in the "What" and "Where" Dual Visual Streams

**会议**: ICLR 2027  
**arXiv**: [2610.07962](https://arxiv.org/abs/2610.07962)  
**OpenReview**: [https://openreview.net/forum?id=wYnpdJ6D4c](https://openreview.net/forum?id=wYnpdJ6D4c)  
**代码**: [https://anonymous.4open.science/r/regraph-351D/README.md](https://anonymous.4open.science/r/regraph-351D/README.md)  
**领域**: 可解释性  
**关键词**: 双视觉通路, 网格状表征, 涌现泛化, 循环图网络, 关系基元分析  
**网页版**: [https://papernotes.org/ICLR2027/interpretability/regraph_a_computational_account_of_emergent_generalization_in_the_what_and_where/](https://papernotes.org/ICLR2027/interpretability/regraph_a_computational_account_of_emergent_generalization_in_the_what_and_where/)  

## 一句话总结
本文提出受生物视觉双通路启发的循环图架构 ReGraph 与关系基元分析管线 RPA，在 Something-Something V2 动作识别任务上证明了网格状空间基与上下文不变性会沿扩展背侧通路协同涌现，且高层网格基可作为可复用的侧向连接路由模板直接支撑分布外泛化。

## 研究背景与动机
提取并复用跨环境迁移的抽象关系结构，是人类泛化能力的核心标志。在神经科学中，这种能力长期被归因于海马结构及其上游的内嗅皮层：外侧内嗅皮层（LEC）负责编码具体感官内容，内侧内嗅皮层（MEC）则通过呈六边形周期放电的网格细胞（grid cells）表征上下文无关的关系结构。然而，正如 Eichenbaum 等人所指出，这种“结构-内容”解耦并非在内嗅皮层凭空产生，而是继承了更早期的皮层分化——分别投射至 MEC 与 LEC 的背侧（“where”）与腹侧（“what”）双视觉通路，其源头甚至可追溯至视网膜大细胞（Magnocellular, M）与小细胞（Parvocellular, P）神经节细胞在时空分辨率上的分工。

尽管解剖学连续性明确，现有计算模型（如非负 PCA、后继表征 SR 与路径积分模型）大多将网格细胞视为海马-内嗅局部回路的从头产物，忽视了上游视觉皮层的层级塑造作用。与此同时，压后皮层（retrosplenial cortex）与后扣带皮层等 MEC 上游背侧区域同样被观测到存在网格状放电模式；但在双视觉通路建模领域，腹侧通路的层级物体识别已被广泛研究，背侧通路经顶叶-内侧分支通往 MEC 的整合计算机制却仍缺乏系统刻画，现有双流网络也多停留在静态空间任务或表征对齐层面。

本文旨在以计算模拟检验一个核心假说：支撑泛化的关系结构并非在海马区突然涌现，而是随着视觉信息被分解为功能互补的双通路而沿扩展背侧层级逐步结晶。**核心 idea：构建融合视网膜 M/P 非对称编码、动态图侧向连接、多通道时序循环与背-腹自顶向下调制的双流模型 ReGraph，并提出关系基元分析管线 RPA 逐层量化网格状空间基与 OOD 上下文不变性的涌现及其因果功能。**

## 方法详解

### 整体框架
ReGraph 将视觉处理划分为串联的两个阶段：初阶视觉阶段模拟视网膜 M/P 通路的时空非对称采样，并利用任务专精的预训练网络分别提取背侧时空动力学特征与腹侧物体细节特征；扩展视觉阶段则用结构同质的 4 层 ReGraph 网络模拟通往 MEC/LEC 的高阶皮层，通过多头自注意力实现输入驱动的动态侧向连接、逐头 GRU 实现时序循环更新，并引入背侧高层向腹侧低层的跨通路门控调制。训练完成后，模型经自适应门控融合输出动作分类结果，同时利用 RPA 管线对各层注意力矩阵与隐藏状态进行机制解析。

```mermaid
%%{init: {'flowchart': {'rankSpacing': 24, 'nodeSpacing': 28, 'padding': 6, 'wrappingWidth': 400}}}%%
flowchart TD
    A["输入视频帧"] --> B["M/P 非对称双流初阶编码<br/>背侧: 12帧×14×14灰度(深度/光流/显著性)<br/>腹侧: 3帧×28×28 RGB(DINO ViT)"]
    B --> C["动态图侧向连接与多通道循环演化<br/>4层 ReGraph: 8头 MHSA + 逐头 GRU"]
    C -->|"背侧 l+1 层 → 腹侧 l 层"| D["腹侧门控的自顶向下背-腹调制<br/>时空对齐跨注意力 + 可学习门控"]
    D --> C
    C --> E["自适应门控融合与动作分类"]
    C -.->|"注意力矩阵与隐藏表征"| F["关系基元分析管线（RPA）<br/>HOSVD 网格基 + OOD 探针 + 消融/重建"]
```

### 关键设计

**1. M/P 非对称双流初阶编码：在视网膜与低阶皮层确立时空与功能分化**

如果两条通路接收完全相同的输入与表征偏置，模型便难以重现生物视觉中“时空动力学”与“物体细节”的自然分工。为此，ReGraph 按缩放因子 $\alpha=4$ 将原始视频切分为互补的 M/P 视图，使总 token 预算保持均衡（$T_{\text{Dorsal}}=\alpha T_{\text{Ventral}}$，$N_{\text{Dorsal}}=N_{\text{Ventral}}/\alpha$）：背侧通路采样 12 帧灰度图像，每帧切分为 $14\times 14$ 空间网格（$N_D=196$），突出高时间分辨率与运动对比；腹侧通路仅采样 3 帧 RGB 图像，每帧切分为 $28\times 28$ 密集网格（$N_V=784$），保留色彩与精细纹理。

在特征编码层面，两条通路采用保留二维拓扑布局的专精预训练网络。背侧通路分别从 Depth Anything V2（`refinenet2`）、GMFlow（上采样首层卷积）与 UniSal（`upsample_2`）抽取深度、光流和显著性中间特征图，统一降采样并投影到 $d=512$ 维后，通过 8 头交叉注意力融合——以显著性特征作为查询与键决定“看哪里”，以拼接后的深度与光流特征作为值决定“如何时空语境化”，再加残差连接输出初阶背侧表征。腹侧通路则逐帧通过 ImageNet DINO 预训练的 ViT-S/8，取第 9 层去掉 `[CLS]` 后的 784 个空间 patch token 线性投影至 $d=512$ 维，直接构成初阶腹侧表征。

**2. 动态图侧向连接与多通道循环演化：用统一皮层算子建模高阶扩展通路**

通往 MEC/LEC 的高阶皮层并不依赖截然不同的局部电路模板，而是共享密集的同层侧向连接与时间循环机制；然而标准图卷积网络（GCN）的邻接矩阵是预定义、稀疏且静态的，无法反映感觉输入驱动的动态有效连接。ReGraph 将多头自注意力（MHSA）重新诠释为广义动态图算子：每个空间 token 对应一个局部神经集群，每个注意力头在每次前向传播时依据当前状态动态计算全连接权重 $\mathrm{softmax}(\mathbf{Q}\mathbf{K}^\top/\sqrt{d_k})$ 作为归一化动态邻接矩阵，并沿这些边聚合值向量 $\mathbf{V}$ 中的侧向信号，同时将连接判定（$\mathbf{Q},\mathbf{K}$）与广播内容（$\mathbf{V}$）解耦。

为了模拟皮层的多通道并行处理与时序保持能力，每层 ReGraph 配置 $H=8$ 个并行注意力头，并在每个头内部紧接一个独立的门控循环单元（GRU）。逐头 GRU 借助更新门与重置门在时间步间选择性保留或覆盖局部历史状态，使 8 个功能通道在空间路由与时间演化上都保持独立；随后各头输出拼接，经归一化、残差连接与可学习层间投影向上传递，共堆叠 $L=4$ 层形成扩展背侧与扩展腹侧层级。

**3. 腹侧门控的自顶向下背-腹调制：实现“大细胞优势”跨通路引导**

根据神经科学中的大细胞优势（Magnocellular Advantage）假说，传导更快的背侧信号会先到达高阶皮层，再自顶向下调制处理较慢的腹侧通路。由于两条通路的时空网格维度不同（背侧为 $12\times 196$，腹侧为 $3\times 784$），直接做跨流交互存在维度失配；ReGraph 利用 $\alpha=4$ 的互补设计，将背侧高层（$\ell+1$ 层）的 12 帧切分为 3 个不重叠的 4 帧窗口，为窗口内 4 帧加上可学习且零初始化的槽位位置编码后沿空间轴拼接，恰好重塑为 $3\times 784$ 与腹侧对齐。

对齐后的背侧高层特征作为键和值，当前腹侧层（$\ell$ 层）的 MHSA 输出作为查询执行交叉注意力，得到高层背侧语境 $\tilde{\mathbf{C}}_h^\ell$，再经逐头可学习门控注入腹侧表征：

$$\tilde{\mathbf{E}}^{\prime\,\ell}_{h}=\tilde{\mathbf{E}}^{\ell}_{h}+\sigma(\gamma_{\ell,h})\tilde{\mathbf{C}}^{\ell}_{h}$$

其中门控 $\sigma(\gamma_{\ell,h})$ 初始化在较小值（约 0.25），以在训练早期保护腹侧的精细物体细节，待背侧抽象出稳定时空关系后再由梯度自主开启跨流信息导入。

**4. 关系基元分析管线（RPA）：逐层量化网格基、OOD 不变性与因果路由机制**

为了检验关系结构是否真正沿扩展通路逐步形成，作者设计了三步式 RPA 管线，将“关系基元”操作化定义为同时满足空间网格性与上下文不变性的表征。第一步检验侧向连接的网格拓扑：借鉴将后继表征（SR）特征分解与网格细胞关联的分析框架，作者将每层每个注意力头去对角线后的 pre-softmax 注意力矩阵视作空间邻接矩阵，对正确分类的 13 个高准确率动作类别各取 30 个训练样本堆叠为三阶张量，并仅沿 Target 与 Source 两个空间模态执行高阶奇异值分解（HOSVD）。按奇异值保留前 $3\%/5\%/7\%$ 的空间基并重塑为二维权重图（背侧 $14\times 14$，腹侧 $28\times 28$），计算其六重旋转对称网格度得分（gridness score），再与 100 次空间打乱生成的逐基 95% 分位零分布阈值比较，统计显著网格状空间基的比例。

第二步通过分布外（OOD）线性探针衡量上下文不变性：将各层各头更新后的隐藏状态做时空全局平均池化，在训练集与测试集不含重叠物体实例的 OOD 划分上训练逻辑回归分类器，以训练-测试准确率落差作为上下文不变性的逆代理指标（落差越小，说明表征越依赖跨物体通用的时空关系而非具体物体外观）。第三步验证高网格基（$G_{\mathrm{high}}$）与低网格基（$G_{\mathrm{low}}$）的因果功能：一方面在推理时通过双侧正交补投影 $(\mathbf{I}-\mathbf{P}_{\mathrm{target}})\,\mathrm{off}(\mathbf{S})\,(\mathbf{I}-\mathbf{P}_{\mathrm{source}})$ 从注意力矩阵中切除对应子空间，在不同高斯噪声 $\sigma$ 下测量 OOD 准确率差 $\Delta_{\mathrm{Acc.}}=\mathrm{Acc.}_{G_{\mathrm{low}}}-\mathrm{Acc.}_{G_{\mathrm{high}}}$；另一方面用训练集提取的 $G_{\mathrm{high}}$ 或 $G_{\mathrm{low}}$ 基通过双侧投影重建未见 OOD 样本的注意力矩阵，以重建得分差 $\Delta_{R^2}=R^2_{G_{\mathrm{high}}}-R^2_{G_{\mathrm{low}}}$ 检验网格基是否充当可复用的侧向连接模板。

### 损失函数 / 训练策略
4 层 ReGraph 输出经时空全局平均池化后，并非简单拼接，而是借鉴混合专家（MoE）与动态多模态融合思路，由背侧与腹侧各自输出类别 logits，再通过两层 ReLU MLP 根据拼接特征预测逐样本逐类别的融合权重 $\bm{\alpha}$（训练时软截断至 $[0.05, 0.95]$ 防止模态坍缩）得到最终预测 $\hat{\mathbf{y}}_{\mathrm{Fused}}$。由于 SSV2 以强运动类别为主，单一融合损失容易让门控迅速倒向背侧而导致腹侧梯度微弱，因此作者为两条通路附加独立交叉熵辅助损失：

$$\mathcal{L}=\mathcal{L}_{\mathrm{CE}}(\hat{\mathbf{y}}_{\mathrm{Fused}},\,y)+\lambda_{\text{Dorsal}}\cdot\mathcal{L}_{\mathrm{CE}}(\hat{\mathbf{y}}_{\mathrm{Dorsal}},\,y)+\lambda_{\text{Ventral}}\cdot\mathcal{L}_{\mathrm{CE}}(\hat{\mathbf{y}}_{\mathrm{Ventral}},\,y)$$

网格搜索确定 $(\lambda_{\text{Dorsal}}, \lambda_{\text{Ventral}})=(0.5, 0.1)$；推理时丢弃辅助头，仅使用 $\hat{\mathbf{y}}_{\mathrm{Fused}}$。训练在 SSV2 的 33 类平衡子集（每类 1,000 训练 / 200 测试样本）上进行，使用 AdamW 与余弦学习率调度，扩展阶段 ReGraph 层（33.6M 参数）从头训练，学习率 $3\times 10^{-4}$，初阶预训练骨干以 $10\times$ 更小的学习率（$3\times 10^{-5}$）温和微调；双流模型启用 0.05 权重衰减、0.15 标签平滑及 Mixup/CutMix（$\alpha=0.3$，概率 0.5），有效批大小 30，早停耐心 8 轮，在两张 RTX 5090 上训练约 50 小时。

## 实验关键数据

### 主实验
在 33 类 SSV2 子集的统一 6-view 集成评测下，ReGraph 与主流动作识别基线及逐层网格状空间基比例（Top-5% 奇异值保留率）的对比如下：

| 模型 | 预训练初始化 | SSV2-33 Top-1 (%) | L1 网格基 (%) | L2 网格基 (%) | L3 网格基 (%) | L4 网格基 (%) |
|------|-------------|------------------|--------------|--------------|--------------|--------------|
| VideoMAE | K400（自监督） | 80.4 | 2.4 | 1.6 | 1.0 | 0.9 |
| SlowFast（Fast / Slow） | K400（监督） | 66.1 | 1.6 / 1.6 | 1.6 / 0.0 | 0.0 / 0.0 | 0.0 / 0.0 |
| TimeSformer | ImageNet-21K→K400 | 62.3 | 1.1 | 0.9 | 1.0 | 1.4 |
| **ReGraph（背侧 / 腹侧）** | 深度/光流/显著性/物体 | **74.6 (74.57)** | **0.0** / 0.1 | **5.1** / 6.5 | **8.8** / 6.0 | **15.3** / 7.2 |

### 消融实验
在近似恒定的总 token 预算（$\approx 4,800$）下，不同生物偏置变体的 ID 分类准确率、RPA 网格基均值及 OOD 线性探针表现如下（注：OOD 探针与网格基细粒度分析在表现最强的三组变体上开展）：

| 配置 | $T_D/T_V$ & $N_D/N_V$ | D→V 调制 | Top-1 (%; ID) | 背侧网格基 L1→L4 (%) | OOD 探针均值 Acc / 落差 (D / V) | 说明 |
|------|----------------------|---------|--------------|---------------------|----------------------------------|------|
| ReGraph（完整模型） | 12/3, 196/784 | 有 | **74.57** | **0.0→5.1→8.8→15.3** | 84.9 [-14.8] / 76.4 [-23.1] | 唯一呈现背侧网格基单调递增，L4 背侧 OOD 达 97.4% |
| Unmodulated | 12/3, 196/784 | 无 | 72.25 | 0.1→8.6→4.0→6.3 | 87.0 [-12.9] / 58.4 [-40.0] | 去 D→V 后 ID 降 2.32 pp，腹侧 L3-L4 丧失 OOD 跃升 |
| Dorsal-Only | 12/–, 196/– | 无 | 71.69 | 0.0→5.6→4.0→2.6 | 78.0 [-21.5] / – | 单背侧流网格基先升后降，缺少腹侧协作 |
| Ventral-Only | –/3, –/784 | 无 | 60.38 | – | – | 仅凭低帧率物体外观难以区分强时序动作 |
| Dorsal-trait Only | 8/2, 484/484 | 有 | 72.42 | – | – | 仅保留高时间采样与 D→V，去掉腹侧高空间/RGB |
| Ventral-trait Only | 5/5, 196/784 | 无 | 70.43 | – | – | 仅保留腹侧高空间与 RGB，去掉背侧时间优势 |
| Trait-Symmetric | 5/5, 484/484 | 无 | 69.78 | – | – | 取消双流非对称性后相对完整模型下降 4.79 pp |

为验证网格状空间基的因果作用，作者在 ReGraph 扩展背侧通路上对 $k=9$ 个高/低网格基进行了子空间消融（不同高斯噪声 $\sigma$ 下的 OOD 准确率差 $\Delta_{\mathrm{Acc.}}$）及未见注意力矩阵重建（40% 候选池、$k=9$ 下的 $\Delta_{R^2}$）：

| 任务 / 噪声强度 | L1 ($G_{\mathrm{high}}/G_{\mathrm{low}}$ [$\Delta\uparrow$]) | L2 ($G_{\mathrm{high}}/G_{\mathrm{low}}$ [$\Delta\uparrow$]) | L3 ($G_{\mathrm{high}}/G_{\mathrm{low}}$ [$\Delta\uparrow$]) | L4 ($G_{\mathrm{high}}/G_{\mathrm{low}}$ [$\Delta\uparrow$]) |
|----------------|---------------------------------------------------------------|---------------------------------------------------------------|---------------------------------------------------------------|---------------------------------------------------------------|
| 基消融 $\sigma=0$ | 82.0 / 81.7 [-0.3] | 82.6 / 82.9 [+0.3] | **70.3 / 77.3 [+7.0]** | **89.1 / 95.1 [+6.0]** |
| 基消融 $\sigma=0.5$ | 70.3 / 70.1 [-0.2] | 75.3 / 75.4 [+0.2] | **61.7 / 70.2 [+8.5]** | **85.8 / 93.6 [+7.7]** |
| 基消融 $\sigma=1.0$ | 54.3 / 54.4 [+0.1] | 60.9 / 60.2 [-0.7] | **47.1 / 55.8 [+8.7]** | **75.4 / 86.9 [+11.5]** |
| 基消融 $\sigma=1.5$ | 42.0 / 42.0 [0.0] | 47.5 / 46.1 [-1.4] | **35.9 / 43.4 [+7.5]** | **61.2 / 75.2 [+14.0]** |
| 连接重建 ($R^2$) | .000 / .014 [-.014] | .008 / .001 [+.007] | **.082 / .000 [+.082]** | **.131 / .037 [+.094]** |

### 关键发现
- **网格状空间基的逐层单调涌现仅发生在完整 ReGraph 的扩展背侧通路**：在 3%、5%、7% 三种奇异值保留率下，ReGraph 背侧通路的网格基比例均呈严格递增（5% 时从 L1 的 0.0% 升至 L4 的 15.3%；3% 时更是达到 20.2%），而 Dorsal-Only、Unmodulated 以及 VideoMAE、SlowFast、TimeSformer 等强动作基线均未出现类似趋势，说明 M/P 非对称编码与 D→V 调制是关系结构结晶的共同前提。
- **上下文不变性原生于背侧，并通过门控调制在高层导入腹侧**：Unmodulated 模型中腹侧各层 OOD 落差始终高达 -33.4 至 -44.2 pp；而 ReGraph 腹侧虽在 V1–V2 同样有约 -40 pp 的大落差，却在 V3–V4 骤降至 -4.0 与 -4.9 pp（OOD 准确率跃升至 95.9% 与 95.0%）。这一转折与可学习 D→V 门控 $\sigma(\gamma)$ 在 V3 全头同步打开（从 V1/V2 的约 0.28 升至 $0.471\pm 0.017$）高度吻合。
- **高网格基在深层充当抗噪、可复用的侧向路由模板**：在 L1–L2 切除 $G_{\mathrm{high}}$ 与 $G_{\mathrm{low}}$ 几乎无差异，但在 L3–L4 切除 $G_{\mathrm{high}}$ 造成远超 $G_{\mathrm{low}}$ 的 OOD 崩溃，且强噪声（$\sigma=1.5$）下 L4 差距放大至 +14.0 pp；同期连接重建差 $\Delta_{R^2}$ 在 L3（+.082）与 L4（+.094）同步跃升，直接证明网格基编码了跨未见样本通用的注意力连接结构。

## 亮点与洞察
- **将自注意力重新诠释为输入驱动的动态图算子并衔接后继表征理论**：作者把 pre-softmax 注意力矩阵视作空间邻接矩阵（SR 类比），借助 HOSVD 分解把神经科学中海马体网格细胞的分析范式无缝迁移到现代 Transformer/GNN 视觉模型上，为“为什么注意力层会学出周期性空间路由”提供了清晰的可解释视角。
- **不止步于相关性观察，用双侧正交投影做子空间级因果验证**：相比仅展示可视化或网格度统计的工作，本文在推理时从注意力矩阵双侧切除高/低网格基子空间并叠加噪声扰动，同时做未见样本的注意力矩阵重建，形成了“存在性 → 因果必要性 → 路由复用机制”的闭环证据链。
- **利用 $\alpha$ 互补时空预算零插值对齐双流特征**：通过令 $T_D=\alpha T_V$ 与 $N_D=N_V/\alpha$，只需将背侧相邻 $\alpha$ 帧拼到空间维即可精确匹配腹侧的 token 数，这种无损时空折叠技巧可直接迁移到多帧率多分辨率视频理解与具身双流架构中。

## 局限与展望
- **仅实现单向背-腹调制（D→V）**：作者指出真实皮层在背侧与腹侧之间存在双向往返连接，未来需引入 $D\leftrightarrow V$ 双向通信以研究腹侧物体语义如何反向塑造背侧关系表征。
- **实验规模与统计方差受限**：评测仅覆盖 SSV2 的 33 类平衡子集（且所有模型配置因算力限制仅跑了单个随机种子，未报告跨种子 Top-1 方差）；此外，MHSA 的 $O(N^2)$ 空间复杂度和 GRU 的 $O(T)$ 串行更新限制了其向高分辨率、长时程视频的扩展。
- **仅验证了视觉时空关系领域**：人类网格编码同样出现在抽象概念空间（如 Constantinescu et al., 2016），未来可将这种“结构-内容双流解耦 + RPA 诊断”范式推广至非视觉符号或语言推理任务，检验关系基元是否具有跨模态普适性。

## 相关工作与启发
- **vs 海马-内嗅局部网格细胞模型（Dordek et al., 2016; Stachenfeld et al., 2017; Sorscher et al., 2023）**：这类经典工作在局部导航或后继表征框架内解释网格细胞如何从位置细胞/转移矩阵中产生，默认其为 MEC 局部产物；本文将其谱分解视角前推至上游视觉皮层，证明网格状空间基可在受 M/P 偏置约束的扩展背侧通路中逐层预形成。
- **vs 既有双流视觉皮层计算模型（Bakhtiari et al., 2021; Choi et al., 2023; Han & Sereno, 2022）**：前人工作或用同构 CNN 展示功能分化的自发涌现，或侧重与人类 fMRI 的表征对齐及静态空间关系估计；本文引入动态图侧向连接、逐头循环与 D→V 门控调制，并在动态动作泛化任务上深入剖析了高层关系基元的因果计算机制。
- **vs 主流视频动作识别模型（SlowFast, TimeSformer, VideoMAE）**：这些工程强基线在 Kinetics-400 大规模预训练加持下可取得很高分类精度（如 VideoMAE 达 80.4%），但缺乏 M/P 生物偏置与跨流调制，因此其注意力/相似性矩阵中并未出现逐层增长的网格状空间基；这提示高任务准确率并不自动等价于类脑关系结构的涌现。

## 评分
- 新颖性: ⭐⭐⭐⭐⭐ 将视网膜 M/P 双流偏置、动态图自注意力与后继表征式 HOSVD 网格分析有机结合，提出并验证了关系结构沿背侧通路提前涌现的新假说。
- 实验充分度: ⭐⭐⭐⭐ 控制 token 预算的七组架构消融、跨基线 RPA 对比以及因果消融/重建实验闭环严密，但受限于单随机种子与 33 类子集规模。
- 写作质量: ⭐⭐⭐⭐⭐ 神经科学动机与计算实现衔接自然，主文逻辑清晰，附录对算子推导、协议与超参交代详尽。
- 价值: ⭐⭐⭐⭐⭐ 同时为计算神经科学（海马泛化起源）与机器学习可解释性（注意力路由的几何基元分析）提供了可复用的架构与诊断工具。

<!-- RELATED:START -->

<div class="related-papers" markdown="1">

## 相关论文

- [\[ICLR 2027\] Emergent World Models in Grid Walkers: An Exactly Solvable Case Study](emergent_world_models_in_grid_walkers_an_exactly_solvable_case_study.md)
- [\[NeurIPS 2025\] Additive Models Explained: A Computational Complexity Approach](../../NeurIPS2025/interpretability/additive_models_explained_a_computational_complexity_approach.md)
- [\[ICLR 2026\] Persona Features Control Emergent Misalignment](../../ICLR2026/interpretability/persona_features_control_emergent_misalignment.md)
- [\[ICML 2025\] What Makes an Ensemble (Un)interpretable?](../../ICML2025/interpretability/what_makes_an_ensemble_un_interpretable.md)
- [\[ICML 2026\] BLOCK-EM: Preventing Emergent Misalignment via Latent Blocking](../../ICML2026/interpretability/block-em_preventing_emergent_misalignment_via_latent_blocking.md)

</div>

<!-- RELATED:END -->
