---
title: >-
  [论文解读] RainAtlas: A Multi-Continental Dataset for Precipitation Downscaling
description: >-
  [ICLR 2027][物理/科学计算][降水降尺度] RainAtlas 发布了首个统一到 2 km 等面积网格、覆盖北美、欧洲与东亚三大洲且超 120 万样本的 ML 就绪小时级降水降尺度数据集与基准，并系统评测了主流确定性与生成式降尺度模型在域内和跨区域地理泛化下的表现。 随着气候变化加剧，极端强降水的强度与频次持续上升…
tags:
  - "ICLR 2027"
  - "物理/科学计算"
  - "降水降尺度"
  - "地球科学基准"
  - "地理泛化"
  - "扩散模型"
  - "气候科学"
---

[![在线阅读](https://img.shields.io/badge/%E5%9C%A8%E7%BA%BF%E9%98%85%E8%AF%BB-papernotes.org-1f6feb?style=flat-square&logo=readthedocs&logoColor=white)](https://papernotes.org/ICLR2027/physics/rainatlas_a_multi-continental_dataset_for_precipitation_downscaling/)  
📖 在 [papernotes.org](https://papernotes.org/ICLR2027/physics/rainatlas_a_multi-continental_dataset_for_precipitation_downscaling/) 阅读本文：支持目录导航、公式/图表渲染与全站搜索。

# RainAtlas: A Multi-Continental Dataset for Precipitation Downscaling

**会议**: ICLR 2027  
**arXiv**: [2609.39833](https://arxiv.org/abs/2609.39833)  
**OpenReview**: [https://openreview.net/forum?id=zpBLtZDJlR](https://openreview.net/forum?id=zpBLtZDJlR)  
**领域**: 物理/科学计算  
**关键词**: 降水降尺度, 地球科学基准, 地理泛化, 扩散模型, 气候科学  
**网页版**: [https://papernotes.org/ICLR2027/physics/rainatlas_a_multi-continental_dataset_for_precipitation_downscaling/](https://papernotes.org/ICLR2027/physics/rainatlas_a_multi-continental_dataset_for_precipitation_downscaling/)  

## 一句话总结
RainAtlas 发布了首个统一到 2 km 等面积网格、覆盖北美、欧洲与东亚三大洲且超 120 万样本的 ML 就绪小时级降水降尺度数据集与基准，并系统评测了主流确定性与生成式降尺度模型在域内和跨区域地理泛化下的表现。

## 研究背景与动机
随着气候变化加剧，极端强降水的强度与频次持续上升，而刻画对流过程和局地地形作用需要公里级（km-scale）分辨率的降水观测或预报。然而现实中，全球不到 15% 的区域拥有可靠的雨量计数据，地基天气雷达在非洲、南美和中亚等人口密集区存在大洲级空白；常用的 ERA5 再分析资料虽然全球覆盖，却严重低估极端降雨，卫星降水产品也存在显著偏差，而物理驱动的公里级气候模式计算代价过高，难以普及。

近年来，条件扩散模型、一致性模型和流匹配等机器学习方法为低成本的降水降尺度提供了新路径，但真正落地到观测匮乏地区仍卡在两道关口上。一是工程与领域壁垒极高：不同地区的高分辨率雷达/雨量计融合产品在投影方式、空间分辨率、质控标准和存储格式上互不兼容，将多 TB 级原始归档转化为 ML 就绪数据需要大量水文气象专业知识与算力。二是地理泛化能力缺乏系统检验：现有工作（如 RainNet 仅限美国东海岸，RainShift 仅到约 10 km 且以卫星产品为真值）要么局限于单一区域，要么分辨率不足，模型隐含假设高低分辨率之间的统计映射跨区不变，但不同气候区和地形下的降水机制差异巨大，单区域训练的模型一旦迁移到未见地区往往性能骤降。

针对这一空白，作者构建了一套模块化的数据标准化与采样管线，将北美 MRMS、欧洲 EURADCLIM 和东亚 EA 三大异构公里级观测产品统一重投影到 2 km 等面积网格并与全球可得的 ERA5 及地形静态协变量对齐，同时借助大气约 14 天可预报性上限设计跨时段无泄露的跨区域评测协议。**核心 idea：通过多洲异构雷达-雨量计观测的等面积网格标准化、面向极端降水的饱和重要性采样以及单区/多区留一地理泛化基准，打造首个公里级跨大洲 ML 降水降尺度评测平台。**

## 方法详解

### 整体框架
RainAtlas 是一套端到端的「多源异构观测标准化 → 重要事件随机采样 → 跨大洲降尺度评测」框架。它以北美（MRMS）、欧洲（EURADCLIM）和东亚（EA）三套公里级小时降水观测为真值，以全球覆盖的 9 个 ERA5 大气再分析变量（约 24 km）和 3 个静态地理协变量（海陆掩膜、平均海拔、海拔标准差）为输入，实现 12 倍空间降尺度（24 km → 2 km），最终产出超过 120 万样本（每区约 21 万对对齐样本）的云优化 Zarr 数据集，并在统一架构与多维气象指标下评测 5 类 ML 模型与双线性插值基线的域内及跨区域泛化能力。

```mermaid
%%{init: {'flowchart': {'rankSpacing': 24, 'nodeSpacing': 28, 'padding': 6, 'wrappingWidth': 400}}}%%
flowchart TD
    A["三洲原始公里级降水观测<br/>MRMS / EURADCLIM / EA"] --> B["多源异构观测清洗与等面积对齐<br/>掩膜质控→去伪影→等面积投影→2 km Zarr"]
    C["全球粗网格输入<br/>ERA5 9变量 + 海陆/海拔静态协变量"] --> B
    B --> D["雨强饱和重要性时空采样<br/>256×256滑窗→随机偏移→饱和权重重采样"]
    D --> E["跨时段与留一区域地理泛化协议<br/>单区/双区训练→未见大洲测试"]
    E --> F["统一UNet骨干与多维气象评测<br/>CRPS / BIAS / LHD / FSS / Variogram / SSR"]
```

### 关键设计

**1. 多源异构观测清洗与等面积对齐：消除投影面积畸变与观测伪影，实现 12 倍跨洲统一网格**

传统经纬度网格在不同纬度下像元面积畸变严重（例如 $0.01^\circ \times 0.01^\circ$ 在奥斯陆仅 $0.56\ \text{km}^2$，在圣地亚哥达 $0.94\ \text{km}^2$），会破坏卷积网络的平移不变性并引入地理偏差。为此，RainAtlas 将 MRMS（2021–2025）和 EA（2017–2022）及其对应的 ERA5 和静态协变量重投影到各自区域中心的 Albers 等面积圆锥投影，EURADCLIM（2017–2022）保留其原生的 Lambert 方位等面积投影并同步对齐输入；高分辨率目标统一重采样为 $2 \times 2\ \text{km}$，ERA5 统一重采样为 $24 \times 24\ \text{km}$，形成严格的 12 倍降尺度比例。

在数据质控上，团队针对三套产品的具体缺陷做了精细清洗：MRMS 边缘缺乏雷达覆盖的区域实际由粗分辨率卫星/模式上采样填充，因此依据 `PrecipFlag` 变量将其掩膜剔除；EURADCLIM 中存在高达 $300\ \text{mm/h}$ 的非物理雷达伪影，按欧洲历史极值设定 $125\ \text{mm/h}$ 保守阈值，剔除约 5% 含超阈像元的时次，并删去 2019 年 4 月 29 日前 7 小时的西班牙空间伪影；EA 则剔除了 2019 年 5 月 5–7 日出现线性网格伪影的 26 个时次。清洗对齐后的数据通过惰性计算按时间维分块压缩为无损 Zarr 存储，将 7.32 TB 预处理数据压缩至每区仅约 150 GB。

**2. 雨强饱和重要性时空采样：缓解降水极端稀疏性，显著提升强降雨样本占比**

原始公里级降水数据高度零膨胀：随机裁剪的 $256 \times 256$（约 $512 \times 512\ \text{km}^2$）样本中，82.8% 至 96.7% 的像元为无雨（$\le 0\ \text{mm}$），MRMS 和 EA 中仅有不到 1% 的样本包含超过 50% 的湿像元。直接均匀采样会导致模型几乎看不到极端强降雨，难以学好尾部特征。RainAtlas 先以步长 32、边距 32 滑窗划定候选块（丢弃缺失值超 75% 的块），并在采样时施加 $[-32, 32]$ 像元随机偏移以覆盖全域，随后采用基于雨强饱和函数的重要性采样为每个候选块 $x_n$ 计算接受分数：

$$S_n(x_n) = \min\left\{1, \frac{m}{C}\sum_{c=1}^{C}\left(1 - \exp(-x_{n,c}/s)\right)\right\}$$

其中 $C$ 为块内像元总数，$m$ 为缩放因子，$s$ 为饱和常数（训练与验证集取 $m=0.1, s=1.0$，测试集取 $m=0.2, s=30.0$），归一化所有候选块的 $S_n$ 得到采样概率。指数饱和项保证采样权重反映显著降水的空间覆盖范围，而不被单个孤立极值像元主导。在 150k 训练样本中，该策略使平均雨强最高提升 7 倍（如 MRMS 从 $0.07$ 升至 $0.55\ \text{mm}$），超过 50% 湿像元的样本占比提升一个数量级以上（MRMS 从 0.88% 升至 14.47%，EA 从 0.75% 升至 9.55%）。

**3. 跨时段与留一区域地理泛化协议：隔离气候记忆泄露，系统测试单区与多区迁移**

三套观测产品的时间覆盖并不完全重合（MRMS 为 2021–2025，EURADCLIM 和 EA 为 2017–2022）。由于大气混沌系统的有效可预报上限约为 14 天，利用较晚年份训练、较早年份测试不会引入天气尺度的数据泄露。RainAtlas 据此统一划定 2021 年为验证集、2022 年为测试集，EURADCLIM 与 EA 用 2017–2020 年训练，MRMS 用 2023–2025 年训练，既避免了不同测试集跨年份对比偏差，也防止模型记忆同期全球气候背景。在地理泛化上，基准设计了「单区训练 → 测其余两区」和「两区联合训练 → 测留一区」两类迁移划分，首次在公里级尺度上量化多区域联合训练对跨洲泛化的实际收益。

**4. 统一 UNet 骨干与多维气象评测：公平对比 5 类范式并规避双重惩罚偏差**

为排除网络容量差异的干扰，基准让所有 5 个 ML 模型共享相同的 EDM UNet 骨干（64 基础通道、四级分辨率 $256 \to 128 \to 64 \to 32$、解码器深层自注意力），输入为经四次方根变换（$y = x^{0.25}$）并按数据集独立 z-score 标准化的双线性上采样 ERA5 变量与静态协变量（海陆掩膜不做变换）。评测覆盖五种范式：预测残差的确定性 UNet、EDM 条件扩散模型（100 步二阶 Heun 采样，8 成员集合）、两阶段矫正扩散模型（Corrective Diffusion，先 UNet 预测条件均值再扩散建模残差）、非配对流匹配模型 SerpentFlow（通过傅里叶低通滤波与判别器自动寻找不可区分截止频率 $\omega_c^*$，构造伪配对并用流匹配恢复高频），以及单步采样的一致性模型（Consistency，采用 Pseudo-Huber 距离和 EMA 衰减率为 0）。

评测指标从四个维度全面刻画降尺度质量，避免单一逐点误差的「双重惩罚（double-penalty）」问题：逐点与概率误差（MAE / 8 成员无偏 CRPS / BIAS，并在 4/8/12 倍空间池化下复算）、空间与尺度依赖技巧（多阈值多邻域半径 FSS、$p=0.5$ 且最大半径 10 km 的 Variogram 分数）、频谱与强度分布保真度（径向平均功率谱密度 RAPSD 与 300 格对数直方图距离 LHD），以及集合校准度（有限样本修正的离散度-技巧比 SSR 与 0.1 mm 阈值随机破平局的 Talagrand 秩直方图）。

### 损失函数 / 训练策略
所有模型均使用 AdamW 优化器训练 187,000 步（batch size 32，混合精度，梯度 $L_2$ 范数裁剪至 1.0），前 2% 步数线性预热后余弦退火至 $10^{-6}$，并在 3 个随机种子（4242、8484、126126）上重复实验。UNet 和 SerpentFlow 使用 $L_2$ 损失（UNet 学习率 $2\times 10^{-4}$、权重衰减 $10^{-4}$；其余模型学习率 $10^{-4}$、权重衰减 $10^{-2}$），Diffusion 和 Corrective Diffusion 的生成阶段采用 EDM 去噪损失（$P_{\text{mean}}=-1.2, P_{\text{std}}=1.2, \sigma_{\text{data}}=0.5$），Consistency 采用 Pseudo-Huber 一致性损失（$c=0.00054\sqrt{d}$，离散化区间 10–50，采样仅 1 步）。

## 实验关键数据

### 主实验
表 1 为重要性采样测试集上各模型在三大洲的域内平均性能（原生 2 km 分辨率，8 成员集合，完整数据见原文 Table 4）：

| 模型 | 平均 MAE / CRPS (↓) | 平均 BIAS (→0) | 平均 LHD (↓) | 平均 SSR (→1) | 平均 Variogram (↓) |
|------|---------------------|----------------|--------------|---------------|---------------------|
| Bilinear (ERA5) | 0.7895 | -0.1408 | 18.2486 | - | - |
| UNet | 0.6499 ± 0.0037 | -0.4928 ± 0.0248 | 17.8444 ± 0.3891 | - | - |
| **Diffusion (EDM)** | **0.5289 ± 0.0048** | **-0.0093 ± 0.1699** | 5.9118 ± 0.9349 | **0.9351 ± 0.0885** | 0.1488 ± 0.0024 |
| Corrective Diffusion | 0.5446 ± 0.0354 | 0.0260 ± 0.1685 | **5.6255 ± 1.2814** | 0.8242 ± 0.0790 | **0.1480 ± 0.0039** |
| SerpentFlow (非配对) | 0.5748 ± 0.0016 | -0.0122 ± 0.0232 | 9.6271 ± 0.6492 | 0.8875 ± 0.0403 | 0.1611 ± 0.0012 |
| Consistency (单步) | 0.5375 ± 0.0067 | 0.1663 ± 0.0755 | 10.1096 ± 0.7404 | 1.1337 ± 0.0356 | 0.1598 ± 0.0049 |

在随机采样测试集（气候态无加权，见原文 Table 5）上，排序趋势保持一致：Diffusion（平均 CRPS 0.0701）和 Corrective Diffusion（0.0707，LHD 5.1637、SSR 1.0598、Variogram 0.0295 最优）依然大幅领先确定性 UNet（0.0794，LHD 18.6130）和双线性插值（0.1272）。

### 消融实验
下表汇总了本文两项核心分析实验的关键数值：跨区域地理泛化相对于域内性能的退化幅度（§5.2），以及雨强饱和重要性采样对训练集强降水占比的影响（Table 2）：

| 分析维度 | 实验配置 | 关键指标变化 | 说明 |
|----------|----------|--------------|------|
| 跨区泛化 → EUR | 仅 MRMS 训练 vs 仅 EA 训练 | 平均 CRPS 退化 4.97% vs 12.57%；Variogram 退化 3.36% vs 13.64% | MRMS 雷达网统一且气候类型最丰富，外推能力显著强于单用 EA |
| 跨区泛化 → EA | 仅 MRMS 训练 vs 仅 EUR 训练 | 平均 CRPS 退化 1.36% vs 6.89%；Variogram 退化 13.28% vs 17.09% | 同样由 MRMS 训练的模型迁移退化最小 |
| 跨区泛化 → MRMS | EUR+EA 联合 vs 单区 EUR / EA | Diffusion Variogram 退化降至 1.21%（单区 6.25% / 5.10%） | 当单区气候多样性不足或观测偏差大时，多区联合训练大幅改善泛化 |
| 跨区泛化（架构差异） | Corrective Diffusion vs Diffusion | Corrective Diffusion 在 EUR 上 CRPS 退化高达 11.24%；MRMS 上 Variogram 退化 3.80%（双区） | 两阶段串行结构叠加了 UNet 与扩散阶段的跨域误差 |
| 采样策略消融（150k） | 重要性采样 vs 随机采样（MRMS） | 平均雨强 $0.55$ vs $0.07\ \text{mm}$；湿像元 >50% 样本 14.47% vs 0.88% | 极端降水代表性提升超一个数量级，EUR 与 EA 呈现一致增益 |

### 关键发现
- **生成式模型全面优于确定性基线**：UNet 倾向于预测条件均值，画面过度平滑、严重低估强降水（LHD 高达 17.84，5 mm 以上阈值 FSS 骤降）；EDM Diffusion 综合域内表现最佳，在绝大多数指标上排名第一或第二。
- **单步 Consistency 与非配对 SerpentFlow 展现出意外的跨域稳健性**：Consistency 在域内单步采样下 CRPS 接近扩散模型（0.5375），但方差偏大、右尾高估（LHD 10.11、SSR 1.13）；然而在跨域迁移中，其几乎所有配置的 CRPS 相对退化均低于 5%，表现最稳。SerpentFlow 虽域内 CRPS 较弱（0.5748），但平均偏差极低（-0.0122）且跨域退化很小，验证了非配对流匹配的迁移潜力。
- **两阶段 Corrective Diffusion 存在跨域误差累积**：域内时其 LHD 和 Variogram 略优，但因第一阶段 UNet 频谱保真度差且跨域退化最严重（在 EUR/EA 上 CRPS 退化 9.35%/3.53%），导致第二阶段扩散的输入分布已发生偏移，整体跨域退化近似等于 UNet 与 Diffusion 退化之和。
- **训练集气候多样性与观测一致性决定地理泛化上限**：仅用 MRMS 训练的模型在 EUR 和 EA 上均表现出最低的迁移退化；将另一区域与 MRMS 混合并未进一步超越单用 MRMS，但几乎总能显著优于单用 EUR 或 EA。反过来，当目标是 MRMS 时，EUR+EA 联合训练显著优于单用 EUR 或 EA，说明多区域混合在单源气候单一或存在观测偏差时收益最大。

## 亮点与洞察
- **从「物理与工程痛点」出发的数据标准化**：作者没有简单把经纬度栅格拼在一起，而是针对高纬面积畸变采用区域等面积投影、依据 `PrecipFlag` 剔除 MRMS 伪高分辨率边缘、结合历史气象极值过滤 EURADCLIM 非物理伪影，并用 Zarr 将 7.32 TB 压缩至 150 GB/区，直接打通了气象数据到 ML 训练的最后一公里。
- **揭示了多区域训练并非「越多越好」的反直觉规律**：直觉上多洲联合训练应一致优于单洲训练，但实验表明高同质性、高气候多样性的单源数据（MRMS）外推到欧亚已非常强，再混入观测噪声更大的区域反而对生成模型增益有限；而当单源覆盖窄、偏差大时（EUR/EA → MRMS），多区联合则带来显著提升。这提示未来可以按 Köppen-Geiger 气候带做条件采样，而非简单拼接区域。
- **两阶段残差生成在分布偏移下的脆弱性值得跨任务警惕**：CorrDiff 类「确定性回归 + 扩散残差」框架在域内常被视为提效提质利器，但 RainAtlas 清晰展示了其在 OOD 场景下会因前级回归器失真而产生误差叠加——这一洞察同样适用于遥感超分、流体降尺度等所有条件残差生成任务。

## 局限与展望
- **地理覆盖仍偏重北半球温带与亚热带**：三大洲分区均位于北半球中低纬地区，仍缺乏热带对流主导区、南半球及极地等观测极度匮乏地区的直接验证；正如作者在伦理声明中强调，模型在未覆盖区域用于业务预警前必须经过本地校验。
- **模型未引入时间上下文且超参未充分调优**：所有基准均为单时刻静态降尺度，忽略了降水系统的时空演变特征；同时各模型超参直接沿用前人工作（例如 Consistency 的 Pseudo-Huber 参数 $c$ 源自自然图像），且部分随机种子实验在投稿时尚未全部跑完。
- **未充分探索气候条件采样与物理约束**：作者指出未来可基于气候分区（如 Köppen-Geiger 气候带）针对目标区域定向采样训练数据，并探索引入物理守恒约束或大尺度环流条件以进一步缩小跨洲泛化差距。

## 相关工作与启发
- **vs RainNet (NeurIPS 2022)**: RainNet 提供 4 km 空间降水降尺度数据集，但仅覆盖美国东海岸单一区域；RainAtlas 将分辨率推进至 2 km 等面积网格，并扩展到北美、欧洲、东亚三大洲，支持跨大洲泛化研究。
- **vs RainShift (Scientific Reports 2026)**: RainShift 同样关注降水降尺度的地理迁移性，但目标分辨率仅约 10 km 且以卫星观测为真值（存在较大偏差）；RainAtlas 采用地基雷达与雨量计融合的公里级观测作为真值，能更真实地检验极端对流降水的降尺度能力。
- **vs CorrDiff (Communications Earth & Environment 2025) & SerpentFlow (2026)**: 二者分别代表两阶段矫正扩散和非配对流匹配两类前沿方法，此前主要在单一区域评测；RainAtlas 将它们置于同一 UNet 骨干与跨洲协议下，暴露出 CorrDiff 的跨域误差累积问题，也凸显了非配对方法与一致性模型在跨域稳定性上的潜力。

## 评分
- 新颖性: ⭐⭐⭐⭐ 首个公里级多洲标准化降水降尺度数据集与跨区域地理泛化基准，填补了地球科学 ML 评测的重要空白
- 实验充分度: ⭐⭐⭐⭐⭐ 覆盖 6 类方法、三大洲单/多区迁移、重要性与随机双测试集及 8 项专业气象指标，分析深入且有洞见
- 写作质量: ⭐⭐⭐⭐ 结构清晰、气象与机器学习视角衔接自然，预处理细节与指标公式交代详尽
- 价值: ⭐⭐⭐⭐⭐ 开源云优化 Zarr 数据集与模块化处理框架极大降低了气候降尺度研究门槛，对 AI for Science 社区具有长期基础设施价值

<!-- RELATED:START -->

<div class="related-papers" markdown="1">

## 相关论文

- [\[ICLR 2027\] SPBench: A Multi-Task Evaluation Benchmark for Exploration Seismic Processing](spbench_a_multi-task_evaluation_benchmark_for_exploration_seismic_processing.md)
- [\[NeurIPS 2025\] A Probabilistic U-Net Approach to Downscaling Climate Simulations](../../NeurIPS2025/physics/a_probabilistic_unet_approach_to_downscaling_climate_simulat.md)
- [\[NeurIPS 2025\] Reasoning With a Star: A Heliophysics Dataset and Benchmark for Agentic Scientific Reasoning](../../NeurIPS2025/remote_sensing/reasoning_with_a_star_a_heliophysics_dataset_and_benchmark_for_agentic_scientifi.md)
- [\[AAAI 2026\] MdaIF: Robust One-Stop Multi-Degradation-Aware Image Fusion with Language-Driven Semantics](../../AAAI2026/physics/mdaif_robust_one-stop_multi-degradation-aware_image_fusion_with_language-driven_.md)
- [\[ICLR 2027\] Symmetric Composition of Anisotropic Operators for Global Subseasonal-to-Seasonal Climate Forecasting](symmetric_composition_of_anisotropic_operators_for_global_subseasonal-to-seasona.md)

</div>

<!-- RELATED:END -->
