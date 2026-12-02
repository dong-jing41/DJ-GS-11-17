# 实验计划 (Experiment Roadmap)

**目标**: ECCV 2025 投稿
**DDL**: 约一个月后
**硬件**: 2× GPU (AutoDL)
**数据集**: SeathruNeRF (Curasao, IUI3-RedSea, JapaneseGardens-RedSea, Panama)

---

## 当前进度

### 已完成
- [x] R1 消融: 基础 loss 开关 (dcp, gw, sat, wb, lp, cr)
- [x] R2 消融: loss lambda 精调 (sat λ, gw λ, dcp λ)
- [x] R3 消融: wb_loss 旧版恢复 + lambda 测试
- [x] R4 消融: 最佳组合验证 + depth_smooth + dssim
- [x] R4 复跑: 验证结果方差，确认单场景 3 张测试图不够可靠

### 当前最佳配置 (R5 双场景平均)
| 参数 | 值 | 来源 |
|------|------|------|
| sat_loss_lambda | 3.0 | R2 |
| dcp_loss_lambda | 0.5 | R2 |
| wb_loss_lambda | 0.05 | R3 (旧版单像素 MSE) |
| gw_loss_lambda | 0.05 | R5 (从0.1降低, 双场景一致提升) |
| depth_smooth_lambda | 1.0 | R4 |
| lambda_dssim | 0.2 | 默认 (R6 将验证) |
| seathru_from_iter | 5000 | R5 (从10000降低, 双场景平均SSIM最优) |
| interp_loss_lambda | 0.5 | R5 (从1.0降低, LPIPS最优+SSIM一致提升) |
| bs_at_lr | 1e-2 | 默认 (R5测5e-3无效) |
| interp_k | 5 | 默认 (R5测3略好但不显著) |

### 已知问题
- 单场景 3 张测试图方差太大 (±0.005 SSIM)，消融结论不可靠
- 需要多场景平均才能得到可信结论

---

## Phase 1: 双场景消融 — Round 5 ✅ 已完成

**结论** (Curasao + IUI3 双场景平均):
- seathru_from=5000: 平均SSIM最优 (0.9307), 跨场景一致
- interp_loss=0.5: LPIPS最优 (0.1725), 跨场景一致
- gw=0.05: 两场景都优于baseline
- interp_k=3: 略好但不显著
- bs_at_lr=5e-3: 无效
- seathru_from=15k: 场景间不一致 (Curasao最好, IUI3最差)
- interp_loss=2.0: 不稳定

---

## Phase 2: 数据处理 (与 Phase 1 同步)

- [ ] JapaneseGardens-RedSea: 16bit→8bit 转换 + convert.py (COLMAP)
- [ ] Panama: 16bit→8bit 转换 + convert.py (COLMAP)
- [ ] 验证两个新场景的 train/test split

---

## Phase 3: Round 6 消融 — 高优先级参数 (进行中)

**目标**: 测试高优先级未验证参数 (双场景 Curasao + IUI3)
**脚本**: `bash run_full_ablation.sh round6_dual`
**耗时**: ~16 轮 × ~1.5h = ~24h

**R6 基线**: R5 best (seathru_from=5000, interp_loss=0.5, gw=0.05)

| 实验 | 测试参数 | 默认值 | 类别 |
|------|----------|--------|------|
| exp01_baseline_r6 | R5最佳 (对照) | — | 基线 |
| exp02_dssim_015 | lambda_dssim=0.15 | 0.2 | D-SSIM |
| exp03_dssim_025 | lambda_dssim=0.25 | 0.2 | D-SSIM |
| exp04_dssim_030 | lambda_dssim=0.3 | 0.2 | D-SSIM |
| exp05_depth_smooth_05 | depth_smooth=0.5 | 1.0 | Depth |
| exp06_depth_smooth_15 | depth_smooth=1.5 | 1.0 | Depth |
| exp07_sh1 | sh_degree=1 | 0 | 架构 |
| exp08_sh2 | sh_degree=2 | 0 | 架构 |
| exp09_iter_40k | iterations=40000 | 30000 | 训练 |
| exp10_embed_16 | embed_dim=16 | 32 | 架构 |
| exp11_embed_64 | embed_dim=64 | 32 | 架构 |
| exp12_zenith_10 | zenith_scale=10 | 20 | 物理 |
| exp13_zenith_40 | zenith_scale=40 | 20 | 物理 |
| exp14_azimuth_45 | azimuth_scale=45 | 90 | 物理 |
| exp15_azimuth_180 | azimuth_scale=180 | 90 | 物理 |
| exp16_bs_scale_3 | bs_scale=3.0 | 5.0 | 物理 |

- [ ] 跑完 R6 dual-scene
- [ ] 分析 CROSS_SCENE_REPORT.md

### 3b. 后续: VGG Perceptual Loss (新功能)
- [ ] 实现 VGG perceptual loss (losses.py)
- [ ] 添加 --use_perceptual_loss, --perceptual_lambda 参数
- [ ] 消融: perceptual_lambda = 0.01, 0.05, 0.1

---

## Phase 4: 四场景验证

**目标**: 在全部 4 个场景上验证最终配置

- [ ] 最终 best config 在 4 场景上各跑一次
- [ ] 计算 4 场景平均值 ± 标准差
- [ ] 确认没有某个场景上明显掉点

---

## Phase 5: 对比实验 (论文核心数据)

**目标**: 和 baseline 方法对比，生成论文表格

### 5a. 方法对比 (4 场景)
| 方法 | 说明 |
|------|------|
| 原始 3DGS | 无水下模型，纯 3DGS |
| SeaThru-NeRF | 同数据集已有结果，或自己复现 |
| WaterSplatting | 如果能复现 |
| Ours (no physical) | 我们的框架但不启用物理模型 |
| Ours (full) | 完整模型 |

- [ ] 跑 baseline 3DGS (4 场景)
- [ ] 跑 Ours no-physical (4 场景)
- [ ] 跑 Ours full (4 场景)
- [ ] 收集 SeaThru-NeRF 数据 (论文里直接引用或复现)
- [ ] 生成论文 Table 1

### 5b. 消融表 (论文 Ablation Table)
| 消融项 | 说明 |
|--------|------|
| w/o physical model | 去掉整个物理模型 |
| w/o appearance embedding | 去掉 per-image embedding |
| w/o camera rotation | 去掉 camera R 变换 |
| w/o learned interpolation | 用简单逆距离插值代替 |
| w/o DCP loss | 去掉暗通道先验 |
| w/o WB loss | 去掉白平衡损失 |
| w/o Sat loss | 去掉饱和度损失 |
| Full model | 完整模型 |

- [ ] 设计消融实验脚本
- [ ] 4 场景跑完
- [ ] 生成论文 Table 2

---

## Phase 6: 深入消融 — Loss 和超参完整清单

### 6a. Loss 函数消融 (高优先级)
| Loss | 参数 | 当前值 | 待测值 | 优先级 |
|------|------|--------|--------|--------|
| D-SSIM | lambda_dssim | 0.2 | 0.15, 0.25, 0.3 | 高 (R4 结果不一致) |
| VGG Perceptual | perceptual_lambda | 未实现 | 0.01, 0.05, 0.1 | 高 (新增) |
| DCP | dcp_loss_lambda | 0.5 | 0.3, 0.7, 1.0 | 中 (R2 已初步测) |
| Saturation | sat_loss_lambda | 3.0 | 2.0, 4.0, 5.0 | 中 (R2 已初步测) |
| GrayWorld | gw_loss_lambda | 0.1 | 0.05, 0.2 | 中 (R5 测 0.05) |
| WhiteBalance | wb_loss_lambda | 0.05 | 0.02, 0.1 | 中 (R3 已初步测) |
| Depth Smooth | depth_smooth_lambda | 1.0 | 0.5, 1.5, 2.0 | 中 (R4 已初步测) |
| Interp Loss | interp_loss_lambda | 1.0 | 0.5, 2.0 | 中 (R5 测) |
| LP Loss | lp_loss_lambda | 未启用 | 0.05, 0.1 | 低 (R2 测过) |
| Channel Ratio | channel_ratio_lambda | 未启用 | 0.05, 0.1 | 低 (R1 测过) |
| Background | bg_lambda | 0.01 | 0.005, 0.05 | 低 |
| Depth L1 | dwr_lambda | 1.0 | 0.5, 2.0 | 低 |

### 6b. 训练策略消融 (高优先级)
| 参数 | 当前值 | 待测值 | 说明 |
|------|--------|--------|------|
| seathru_from_iter | 10000 | 5000, 7000, 15000 | 物理模型启动时间 |
| bs_at_lr | 1e-2 | 5e-3, 2e-2 | 物理网络学习率 |
| iterations | 30000 | 20000, 50000 | 总训练轮数 |
| densify_until_iter | 15000 | 10000, 20000 | 高斯致密化截止 |
| opacity_reset_interval | 3000 | 2000, 5000 | 透明度重置间隔 |
| update_bs_at_count | 50 | 30, 100 | 物理模型每次更新步数 |
| update_bs_at_interval | 100 | 50, 200 | 物理模型更新间隔 |
| gw_from_iter | 10000 | 5000, 15000 | GW loss 启动时间 |
| skip_seathru_warmup | False | True | 是否跳过 warmup |

### 6c. 物理模型超参消融 (中优先级)
| 参数 | 当前值 | 待测值 | 说明 |
|------|--------|--------|------|
| bs_scale | 5.0 | 3.0, 8.0, 10.0 | backscatter 网络输出缩放 |
| at_scale | 5.0 | 3.0, 8.0, 10.0 | attenuation 网络输出缩放 |
| zenith_scale | 20.0 | 10.0, 30.0, 45.0 | θZ 最大调整范围 (度) |
| azimuth_scale | 90.0 | 45.0, 120.0, 180.0 | θA 最大调整范围 (度) |
| normalize_depth | 1.0 | 0.5, 2.0 | 深度归一化因子 |
| depth_alpha_threshold | 0.5 | 0.3, 0.7 | 深度过滤阈值 |

### 6d. 网络架构消融 (中优先级)
| 参数 | 当前值 | 待测值 | 说明 |
|------|--------|--------|------|
| embed_dim | 32 | 16, 64, 128 | embedding 维度 |
| interp_hidden_dim | 64 | 32, 128 | 插值网络隐藏层 |
| interp_num_heads | 4 | 2, 8 | 注意力头数 |
| interp_k | 5 | 3, 7, 10 | 邻居数量 |

### 6e. 组件消融 (论文必须, 高优先级)
- [ ] w/o physical model (纯 3DGS)
- [ ] w/o appearance embedding (无 per-image embedding)
- [ ] w/o camera rotation (不用 R 变换光照方向)
- [ ] w/o learned interpolation (用简单逆距离加权)
- [ ] 只有 attenuation (no backscatter)
- [ ] 只有 backscatter (no attenuation)
- [ ] 固定 θZ, θA vs 可学习
- [ ] 全局参数 vs per-image 参数

### 6f. 鲁棒性测试
- [ ] 不同 seed (42, 43, 44) 取平均和标准差
- [ ] 不同 train/test split
- [ ] 减少训练图数量 (模拟 few-shot: 12张, 9张, 6张)

---

## 时间线 (大约)

| 周次 | 任务 |
|------|------|
| 第 1 周 | Phase 1 (R5 双场景) + Phase 2 (数据处理) |
| 第 2 周 | Phase 3 (R6 精调 + VGG loss) + Phase 4 (四场景验证) |
| 第 3 周 | Phase 5 (对比实验 + 论文表格) |
| 第 4 周 | Phase 6 (补充消融) + 论文写作收尾 |

---

## 脚本说明

| 脚本 | 用途 |
|------|------|
| `run_ablation.sh` | 单场景消融 (Curasao) |
| `run_full_ablation.sh` | 双场景消融 (Curasao + IUI3) |
| `compare_results.py` | 生成报告 (单场景 / 跨场景对比) |
| `test_ablation.sh` | 快速测试脚本是否能跑 |
| `train_learned_interp.sh` | 单次训练 (含 learned interpolation) |
