---
title: >-
  [论文解读] FreeDiff: Progressive Frequency Truncation for Image Editing with Diffusion Models
description: >-
  [ECCV 2024][图像生成][扩散模型] 从频率视角重新审视扩散模型的图像编辑过程，发现去噪网络优先恢复低频分量导致编辑引导与目标区域的misalignment，提出渐进式频率截断（FreeDiff）方法在频率空间精炼引导信号，实现免调优的通用图像编辑。 文本驱动图像编辑是计算机视觉的基础，大规模 T2I 模型虽生成能…
tags:
  - "ECCV 2024"
  - "图像生成"
  - "扩散模型"
  - "图像编辑"
  - "频率截断"
  - "引导精炼"
  - "免调优"
---

[![在线阅读](https://img.shields.io/badge/%E5%9C%A8%E7%BA%BF%E9%98%85%E8%AF%BB-papernotes.org-1f6feb?style=flat-square&logo=readthedocs&logoColor=white)](https://papernotes.org/ECCV2024/image_generation/freediff_progressive_frequency_truncation_for_image_editing_with_diffusion_model/)  
📖 在 [papernotes.org](https://papernotes.org/ECCV2024/image_generation/freediff_progressive_frequency_truncation_for_image_editing_with_diffusion_model/) 阅读本文：支持目录导航、公式/图表渲染与全站搜索。

# FreeDiff: Progressive Frequency Truncation for Image Editing with Diffusion Models

**会议**: ECCV 2024  
**arXiv**: [2404.11895](https://arxiv.org/abs/2404.11895)  
**代码**: [GitHub](https://github.com/Thermal-Dynamics/FreeDiff)  
**领域**: 图像生成  
**关键词**: 扩散模型, 图像编辑, 频率截断, 引导精炼, 免调优  
**网页版**: [https://papernotes.org/ECCV2024/image_generation/freediff_progressive_frequency_truncation_for_image_editing_with_diffusion_model/](https://papernotes.org/ECCV2024/image_generation/freediff_progressive_frequency_truncation_for_image_editing_with_diffusion_model/)  

## 一句话总结

从频率视角重新审视扩散模型的图像编辑过程，发现去噪网络优先恢复低频分量导致编辑引导与目标区域的misalignment，提出渐进式频率截断（FreeDiff）方法在频率空间精炼引导信号，实现免调优的通用图像编辑。

## 研究背景与动机

文本驱动图像编辑是计算机视觉的基础，大规模 T2I 模型虽生成能力强，但在精确编辑时面临**引导信号与目标编辑区域不对齐**的关键挑战——编辑"一顶帽子"时常会导致非目标区域产生不期望的改变。

现有解决方案分两类：

**微调范式**（如 SVDiff、InstructPix2Pix）：需额外训练数据，基模升级需重训

**免调优范式**（P2P、PNP、MasaCtrl）：通过注意力图操控精炼引导，但存在严重局限——**高度针对特定编辑类型**，不同任务需要不同的注意力操作策略，且超参数对图像敏感

核心观察：
- 由于自然图像的**功率律**（能量集中在低频）和**衰减噪声调度**（早期时间步噪声大），去噪网络在早期主要恢复低频成分
- 不同编辑类型对应不同频率范围：姿态/形状对应低频、身份替换/纹理对应高频、颜色对应最低频
- 直接应用引导会引入**过多的低频成分**，干扰非目标区域

## 方法详解

### 整体框架

FreeDiff 的管线包含两个核心步骤：
1. **定点 DDIM 反转**：从原始图像获取准确的反转 latent $\hat{x}_T$
2. **渐进式频率截断**：在生成过程中，对引导信号 $g_t$ 进行频率域的渐进式截断和精炼

关键创新在于**不深入网络内部结构**（不操控注意力图），仅对去噪网络的输出（引导信号）在频率空间进行过滤，因此能统一处理刚性和非刚性编辑任务。

### 关键设计

#### 1. 从频率视角分析扩散先验

作者通过详细的频率分析揭示了关键机制：

**自然图像的功率律**：自然图像的振幅谱在低频处达到峰值，随频率升高按 $1/f^\beta$ 衰减（$\beta \approx 1.1$）。

**信噪比（SNR）分析**：在时间步 $t$ 添加的是加性白高斯噪声（AWGN），其功率谱在所有频率上均匀分布为 $\sigma_t^2 = 1-\alpha$。由于图像能量集中在低频，低频处的 SNR 远高于高频。因此去噪网络在早期（噪声大）只能有效恢复低频成分，后期才能恢复高频成分。

**引导信号权重衰减**：引导 $g_t$ 在最终输出 $x_0$ 中的权重系数为：
$$w_{g_t} = -\gamma\sqrt{\alpha_1}(\sqrt{\frac{1}{\alpha_t}-1} - \sqrt{\frac{1}{\alpha_{t-1}}-1})$$

典型50步 DDIM 下：$w_{g_{981}}=1.25$，$w_{g_{681}}=0.23$，$w_{g_{181}}=0.046$，呈递减趋势——早期引导权重最大，但此时引导主要包含低频成分。

**频率差异验证**：通过比较源图像与直接编辑结果 vs 注意力方法编辑结果的频域差异 $\mathcal{F}_{diff}$，证实成功的编辑确实在低频成分中引入的功率更少。

#### 2. 渐进式频率截断

核心截断操作通过频域滤波实现：

$$\hat{g}_t = \text{IFFT}(\text{FFT}(g_t) \circ \mathcal{M}_t^H(r) \circ \mathcal{M}_t^L(r))$$

其中：
- $\mathcal{M}_t^H(r) = \mathcal{I}(r > r_t^H)$ 为高通滤波器，移除过多低频
- $\mathcal{M}_t^L(r) = \mathcal{I}(r < r_t^L)$ 为低通滤波器，移除不需要的高频
- 滤波半径 $r_t^H, r_t^L$ 随时间步渐进变化

还包含两步空间域精炼：
1. **变化率截断**：移除频率截断后变化过大的像素（这些像素的能量主要来自低频）：
$$\mathcal{M}_t^S = \mathcal{I}(\frac{|{\hat{g}_t - g_t}|}{|{g_t}|} < \kappa), \quad \kappa = 0.6$$

2. **η截断**：去除80%最小值，保留最显著的编辑信号：
$$\mathcal{M}_t^V = \mathcal{I}(\tilde{g}_t > \eta_{0.8}(\tilde{g}_t))$$

#### 3. 响应期（Response Period）设计

基于两个假设：
- 生成过程中引导通过一个**单一连续的响应期**发挥作用（对应一个原子编辑命令）
- 响应期外的引导是不相关的，应设为零

通过 $T_{st}$（开始时间步）和 $T_{ed}$（结束时间步）定义响应期，期外引导置零。

#### 4. 编辑类型适配

不同编辑类型从频率视角的分类：
- **身份替换**（狗→狮子）：类似对象移除，高空间频率信息
- **形状/姿态变化**：低空间频率信息
- **颜色变化/环境调整**：最低空间频率成分

颜色编辑的特殊处理（两步法）：
1. 先通过频率截断在特定时间步生成目标对象的粗糙掩码
2. 仅利用该掩码进行引导截断来实现颜色编辑

#### 5. 定点 DDIM 反转

使用定点迭代 $N=3\sim5$ 次求解隐式方程：
$$x_{t+1}^{i+1} = f(x_{t+1}^i), \quad x_{t+1}^0 = f(x_t)$$

相比标准 DDIM 反转，定点迭代在较大的 guidance scale 下也能实现近乎完美的重建。

### 损失函数 / 训练策略

FreeDiff 是**完全免调优**（tuning-free）的方法，不涉及训练损失。核心操作完全在推理阶段完成，仅需一个预训练的 T2I 模型。

推理配置：
- 基础模型：SD v1.4 / v1.5
- DDIM 采样：50步
- Guidance Scale：7.5
- 反转方法：定点迭代，N=5
- 为不同编辑类型提供默认超参数集 $(T_{st}, T_{ed}, r_t^H, \tau_i)$

## 实验关键数据

### 主实验

在 PIE 基准数据集约200张筛选图像上的定量评估：

| 方法 | CLIP Score (全图) ↑ | Background LPIPS ↓ |
|------|-------------------|-------------------|
| P2P | 24.75 | 11.83 |
| PNP | 25.47 | 15.01 |
| MasaCtrl | 24.66 | 13.97 |
| **FreeDiff** | **25.51** | **11.14** |

FreeDiff 在语义一致性（CLIP Score）和背景保持（LPIPS）上均超越所有注意力方法。

各子类别详细结果（CLIP Score↑ / LPIPS↓）：

| 方法 | Cat:1 (n:77) | Cat:2 (n:50) | Cat:3 (n:27) | Cat:5 (n:11) | Cat:7 (n:38) |
|------|------------|------------|------------|------------|------------|
| MasaCtrl | 24.57/.166 | 24.83/.100 | 25.58/.181 | 26.92/.104 | 25.01/.119 |
| PNP | 25.30/.173 | 26.03/.105 | 25.77/.200 | 26.92/.129 | 26.45/.133 |
| P2P | 24.78/.134 | 25.11/.089 | 24.02/.177 | 27.14/.084 | 25.76/.094 |
| **FreeDiff** | 24.97/.125 | **26.49/.080** | 24.17/.143 | **27.47/.134** | 25.74/.097 |

### 消融实验

1. **频率截断范围的影响**（固定 $r_t^H \in \{0,4,8,12,16,20\}$）：
    - 渐进扩大截断范围→编辑图像越来越接近源图像
    - 预期的编辑效果（如眼镜）越来越不明显
    - 验证了响应期和有效频率带的存在

2. **编辑提示敏感性**：
    - 简单目标提示"a pizza"比详细描述"white plate with pizza on it"产生更少的背景改变
    - 结论：**编辑提示应避免描述与编辑目标无关的对象和区域**

3. **η截断效果**：
    - η截断不是主要驱动力，但有助于保持非编辑区域的细节
    - 保持了头发上的光影反射和面部形状等精细特征

### 关键发现

1. **频率视角的通用性**：从频率角度统一解释了为什么不同编辑方法在不同任务类型上表现不一
2. **低频信号是编辑失败的罪魁祸首**：去噪网络的先验偏好和权重调度都偏向低频，导致编辑引导在空间上"溢出"到非目标区域
3. **频率截断可替代注意力操控**：无需复杂的网络内部操作即可实现精确编辑
4. **首个频率域引导精炼方法**：为图像编辑研究开辟了新方向

## 亮点与洞察

1. **理论贡献突出**：从频率角度系统分析扩散模型的编辑机制，提供了对引导信号-编辑效果关系的直观理解，解释了之前的经验性发现
2. **方法简洁优雅**：仅对网络输出做频率滤波，不需修改网络架构，保持了极高的通用性
3. **统一框架**：同一框架处理刚性（添加/替换对象）和非刚性（姿态变化）编辑，而此前需要不同方法
4. **兼容性**：与不同 SD 版本兼容，理论上可应用于任何基于引导的扩散模型

## 局限与展望

1. **受限于基模先验**：如果去噪网络无法生成期望的布局（如改变姿态），编辑会失败
2. **提示词敏感**：包含非编辑目标描述的完整提示会损害结构保持
3. **颜色编辑需要两步处理**：频率截断对颜色信息的直接编辑效果有限
4. **超参数需手动调整**：虽提供默认值，但获得最优结果仍需根据用户审美微调
5. **反转失败的级联影响**：定点 DDIM 反转不保证绝对正确，失败会直接影响编辑质量

## 相关工作与启发

- **P2P / PNP / MasaCtrl**：注意力操控方法各擅胜场但难以统一，FreeDiff 提供了更通用的替代
- **Edit Friendly DDPM / AIDI**：反转技术的进步为精确编辑奠定了基础
- **自然图像功率律 (Field, 1997)**：经典视觉科学发现在现代生成模型中找到了新应用
- **启发**：频率域分析可能对其他扩散任务（如3D生成、视频编辑）同样有价值

## 评分

- **创新性**：★★★★☆ — 频率视角的分析深入且新颖，为编辑研究开辟新方向
- **实用性**：★★★★☆ — 免调优、单模型处理多种编辑类型，实用价值高
- **实验充分度**：★★★☆☆ — PIE 数据集有缺陷需筛选子集，缺少更大规模的评测
- **写作质量**：★★★★★ — 理论分析严谨、可视化出色、逻辑清晰

<!-- RELATED:START -->

<div class="related-papers" markdown="1">

## 相关论文

- [\[ECCV 2024\] RegionDrag: Fast Region-Based Image Editing with Diffusion Models](regiondrag_fast_region-based_image_editing_with_diffusion_models.md)
- [\[ECCV 2024\] Unveiling Advanced Frequency Disentanglement Paradigm for Low-Light Image Enhancement](unveiling_advanced_frequency_disentanglement_paradigm_for_low-light_image_enhanc.md)
- [\[ECCV 2024\] FouriScale: A Frequency Perspective on Training-Free High-Resolution Image Synthesis](fouriscale_a_frequency_perspective_on_training-free_high-resolution_image_synthe.md)
- [\[ECCV 2024\] Lazy Diffusion Transformer for Interactive Image Editing](lazy_diffusion_transformer_for_interactive_image_editing.md)
- [\[ECCV 2024\] Robust-Wide: Robust Watermarking against Instruction-driven Image Editing](robust-wide_robust_watermarking_against_instruction-driven_image_editing.md)

</div>

<!-- RELATED:END -->
