---
title: >-
  [论文解读] AdaDiffSR: Adaptive Region-Aware Dynamic Acceleration Diffusion Model for Real-World Image Super-Resolution
description: >-
  [ECCV 2024][图像生成][扩散模型] 观察到扩散模型超分中不同图像区域所需去噪步数差异巨大（背景区域早已收敛而前景纹理仍需迭代），提出基于多指标潜在熵（MMLE）感知信息增益来动态跳步的策略，将子区域分为稳定/增长/饱和三类给予不同步长，并通过渐进特征注入（PFJ）平衡保真度与真实感，在DRealSR等数据集上取得与StableSR可比的质量但推理时间和FLOPs分别减少1.5×和2.7×。
tags:
  - "ECCV 2024"
  - "图像生成"
  - "扩散模型"
  - "图像超分辨率"
  - "自适应推理"
  - "动态时间步采样"
  - "区域感知加速"
---

[![在线阅读](https://img.shields.io/badge/%E5%9C%A8%E7%BA%BF%E9%98%85%E8%AF%BB-papernotes.org-1f6feb?style=flat-square&logo=readthedocs&logoColor=white)](https://papernotes.org/ECCV2024/image_generation/adadiffsr_adaptive_region-aware_dynamic_acceleration_diffusion_model_for_real-wo/)  
📖 在 [papernotes.org](https://papernotes.org/ECCV2024/image_generation/adadiffsr_adaptive_region-aware_dynamic_acceleration_diffusion_model_for_real-wo/) 阅读本文：支持目录导航、公式/图表渲染与全站搜索。

# AdaDiffSR: Adaptive Region-Aware Dynamic Acceleration Diffusion Model for Real-World Image Super-Resolution

**会议**: ECCV 2024  
**arXiv**: [2410.17752](https://arxiv.org/abs/2410.17752)  
**代码**: 无  
**领域**: 图像生成  
**关键词**: 扩散模型, 图像超分辨率, 自适应推理, 动态时间步采样, 区域感知加速  
**网页版**: [https://papernotes.org/ECCV2024/image_generation/adadiffsr_adaptive_region-aware_dynamic_acceleration_diffusion_model_for_real-wo/](https://papernotes.org/ECCV2024/image_generation/adadiffsr_adaptive_region-aware_dynamic_acceleration_diffusion_model_for_real-wo/)  

## 一句话总结
观察到扩散模型超分中不同图像区域所需去噪步数差异巨大（背景区域早已收敛而前景纹理仍需迭代），提出基于多指标潜在熵（MMLE）感知信息增益来动态跳步的策略，将子区域分为稳定/增长/饱和三类给予不同步长，并通过渐进特征注入（PFJ）平衡保真度与真实感，在DRealSR等数据集上取得与StableSR可比的质量但推理时间和FLOPs分别减少1.5×和2.7×。

## 背景与动机
基于扩散模型的超分辨率（如StableSR、ResShift）在真实世界场景下效果出色，但计算代价高昂——需要大量的去噪迭代才能完成重建。现有方法对整张图像使用统一的时间步数量，未考虑不同区域的恢复难度差异。作者观察到一个关键现象：随着去噪步数从50增加到200，天空、海面等背景区域的视觉效果几乎没有变化，而建筑表面、纹理结构等前景区域则持续改善。这意味着大量计算资源被"浪费"在重建不可见细节上。此前的自适应推理工作（ClassSR、APE）关注的是网络层维度的自适应退出，缺乏对扩散模型时间步维度的信息变化探索。

## 核心问题
如何在扩散模型超分辨率中实现区域级别的动态计算资源分配——让简单区域用更少的时间步快速完成，复杂区域保持充分迭代——从而在不牺牲重建质量的前提下大幅降低推理开销？

## 方法详解

### 整体框架
输入LR图像先被切分为与预训练扩散模型分辨率（512×512）一致的重叠子区域，每个子区域独立进入去噪流程。去噪过程中，MMLE回归器实时估计每个子区域的多维信息增益，DTSS策略据此动态调整跳步间隔（简单区域大步跳、复杂区域小步走、饱和区域提前退出）。同时PFJ模块根据信息增益动态注入原始图像特征以保证保真度。最终通过高斯权重图在潜空间拼接各子区域，消除边界不连续。

### 关键设计
1. **多指标潜在熵模块（MMLE）**: 选取4个全参考指标（PSNR、LPIPS、AHIQ、NLPD）和2个无参考指标（BRISQUE、MUSIQ）从多维度度量去噪过程中的信息增益。通过$R_i = \sum_{c \in C} \omega_c \times M_c(f_i, o)$计算当前时间步的表征质量，再用$I_i = \tanh(R_i - R_{i-1})$限制增益范围至$[-1, 1]$以捕捉可能的退化。为避免实时计算IQA指标的巨大开销，训练了一个轻量卷积回归器来近似估计多维信息增益。关键发现：FR指标在整个去噪过程中都能稳健反映信息演化，NR指标则受噪声干扰只在后半程有效，因此NR指标仅在后半程参与计算。

2. **动态时间步采样策略（DTSS）**: 设定信息增益阈值$\tau=5\times10^{-3}$和最大时间步$T_{max}=1000$，构建跳步码本。将子区域根据FR/NR指标增益趋势动态分为三类：**稳定区域**（FR增长NR不变→大间隔跳步）、**增长区域**（FR和NR同时增长→小间隔保证质量）、**饱和区域**（NR显著下降→保存最佳结果提前退出）。采用4档跳步间隔(5, 10, 15, 20)，区域类别可在去噪过程中动态切换。

3. **渐进特征注入模块（PFJ）**: 通过$\hat{o} = \alpha \times o + \beta$动态调制原始图像特征$o$，其中$\alpha, \beta = \phi(o, I_i)$由小型CNN根据当前信息增益和原始特征预测。当NR视角信息增益突出（真实感在提升）时增大调制系数加强保真度约束，反之则放松以释放扩散模型的生成能力。相比简单拼接（concat）和交叉注意力（cross-attention），这种基于信息增益的动态调制效果最优。

### 损失函数 / 训练策略
- 基于Stable Diffusion 2.1-base微调，学习率$5\times10^{-5}$，Adam优化器
- MMLE回归器单独训练：冻结微调后的扩散模型参数，用Real-ESRGAN退化流程生成512×512合成LR-HR对，以L2损失训练
- 区域拼接采用高斯核权重图在潜空间融合，仅在最后一个时间步执行以避免邻域噪声干扰

## 实验关键数据

| 数据集 | 指标 | AdaDiffSR | StableSR | ResShift | Real-ESRGAN+ |
|--------|------|-----------|----------|----------|--------------|
| DIV2K Valid | LPIPS↓ | **0.2153** | 0.2328 | 0.4406 | 0.2284 |
| DIV2K Valid | MUSIQ↑ | **68.81** | 66.73 | 67.84 | 64.65 |
| RealSR | LPIPS↓ | 0.2595 | **0.2543** | 0.2524 | 0.2869 |
| DRealSR | LPIPS↓ | **0.2627** | 0.2853 | 0.5408 | 0.2818 |
| DRealSR | SSIM↑ | **0.8415** | 0.8326 | 0.8056 | 0.7987 |
| DPED-iPhone | NIQE↓ | **3.09** | 3.80 | 5.58 | 3.17 |

效率对比（512×512，50步DDIM）：AdaDiffSR比StableSR推理时间减少约1.5×，FLOPs减少约2.7×。

### 消融实验要点
- **跳步间隔**: (5,10,15,20)为最优平衡点；间隔全设5效果最好但最慢(13.4s)，间隔越大速度越快但质量下降，最终方案(9.1s)在DRealSR上LPIPS=0.2627
- **IQA指标组合**: 仅FR指标→PSNR高但MUSIQ低(保真有余真实感不足)；仅NR指标→MUSIQ高但PSNR低(过度生成)；两者结合取得最佳平衡
- **PFJ vs 替代方案**: Concat机制MUSIQ仅32.19、Cross-attention为42.37、PFJ达到51.84——信息增益引导的动态调制远优于固定融合
- **MMLE回归器 vs 真实IQA计算**: 两者性能差距极小但回归器推理时间大幅减少
- **切片策略**: 固定网格切片 vs 超像素分割(SAM/FastSAM/MobileSAM)质量相近，但分割方法引入额外参数和零填充开销

## 亮点
- **区域-时间步耦合的核心洞察**非常直观有力：不同区域需要不同的去噪步数，这个观察虽然直觉上显然但此前没人在扩散SR中系统利用
- **多维IQA指标融合**思路新颖：将FR和NR指标互补使用，并发现它们在去噪过程中的时序差异特性（FR全程有效、NR后半程有效），据此设计分阶段策略
- **轻量回归器替代实时IQA计算**是很实用的工程trick，使整个方案在推理时几乎零额外开销
- 区域分类（稳定/增长/饱和）可动态切换的设计增强了鲁棒性

## 局限与展望
- 作者承认：DM-based SR仍远慢于CNN/GAN方法，动态跳步只是减少了扩散模型内部的冗余计算
- 静态网格切片与原始"前景/背景"设计意图不一致——未来可探索更细粒度的语义区域划分
- 信息增益阈值$\tau$和跳步间隔是固定的超参数，不同数据集可能需要不同设置
- 仅在512×512的SD 2.1-base上验证，未扩展到更大模型(SDXL等)或更高分辨率

## 与相关工作的对比
- **vs StableSR**: 同为SD-based SR，StableSR对所有区域均匀去噪，AdaDiffSR引入区域自适应跳步实现加速。质量相近但AdaDiffSR计算量约为StableSR的1/2.7
- **vs ResShift**: ResShift通过残差shifting减少总时间步，但仍对全图统一处理。AdaDiffSR的区域级动态策略与ResShift正交，可叠加使用
- **vs ClassSR/APE**: ClassSR在网络层维度做自适应（不同patch用不同容量的模型），APE做逐层退出。AdaDiffSR在时间步维度做自适应，维度不同但思路类似

## 启发与关联
- **对自适应推理研究的启发**: "不同输入区域需要不同计算量"的核心思想可迁移到扩散模型的text-to-image生成、视频生成等任务，某些背景token可能只需少量去噪步

## 评分
- 新颖性: ⭐⭐⭐⭐ 区域-时间步耦合的自适应策略在DM-SR中首次系统性提出，但自适应推理本身不是新概念
- 实验充分度: ⭐⭐⭐⭐ 合成+真实数据集全面测试，消融实验覆盖所有模块，效率对比详实
- 写作质量: ⭐⭐⭐⭐ 动机图(Fig.1)直观有力，整体逻辑清晰
- 价值: ⭐⭐⭐⭐ 为扩散SR的效率优化提供了一个有效且通用的思路，跳步码本+回归器的方案可插件式使用

<!-- RELATED:START -->

<div class="related-papers" markdown="1">

## 相关论文

- [\[ECCV 2024\] XPSR: Cross-modal Priors for Diffusion-based Image Super-Resolution](xpsr_crossmodal_priors_for_diffusionbased_image_superresolut.md)
- [\[ECCV 2024\] Pixel-Aware Stable Diffusion for Realistic Image Super-Resolution and Personalized Stylization](pixel-aware_stable_diffusion_for_realistic_image_super-resolution_and_personaliz.md)
- [\[ECCV 2024\] DCDM: Diffusion-Conditioned-Diffusion Model for Scene Text Image Super-Resolution](dcdm_diffusion-conditioned-diffusion_model_for_scene_text_image_super-resolution.md)
- [\[ECCV 2024\] OmniSSR: Zero-shot Omnidirectional Image Super-Resolution using Stable Diffusion Model](omnissr_zero-shot_omnidirectional_image_super-resolution_using_stable_diffusion_.md)
- [\[AAAI 2026\] Mixture of Ranks with Degradation-Aware Routing for One-Step Real-World Image Super-Resolution](../../AAAI2026/image_generation/mixture_of_ranks_with_degradation-aware_routing_for_one-step_real-world_image_su.md)

</div>

<!-- RELATED:END -->
