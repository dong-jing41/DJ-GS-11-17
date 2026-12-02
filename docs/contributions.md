● 把所有能写的点全列出来：

  ---
  框架层面

  1. 物理模型嵌入 3DGS 渲染管线 — 在 rasterization 之后接物理退化模型，端到端可微
  2. 自监督训练 — 只需 raw 水下图 + COLMAP 位姿，无需 GT clean image、GT depth、水体参数标注
  3. 联合优化 — 场景几何（高斯点）、外观（SH/颜色）、物理参数（水体）在一个 loss 里同时优化
  4. Warmup 策略 — 先训练纯 3DGS（前 10k iter），再启动物理模型，避免早期不稳定

  物理建模

  5. 完整水下成像方程 — I = J·exp(-β_D·z) + B_∞·(1-exp(-β_B·z))，衰减和散射分别建模，β_D ≠ β_B
  6. 波长依赖的衰减/散射 — β_D 和 β_B 都是 [3,1,1,1]，RGB 三通道独立学习
  7. Fournier-Forand 相位函数 — 用真实的散射相位函数 P(ψ) 而非简化版
  8. 光学路径计算 — othz = z · η，考虑了折射率和入射角的影响
  9. 散射角 ψ 计算 — 从 viewing direction 和 sun direction 的几何关系精确计算

  几何感知

  10. R 矩阵变换太阳方向 — L_cam = R · L_world，全局太阳方向 → 每个视角的局部太阳方向
  11. 天顶角/方位角参数化 — 用 (θ_Z, θ_A) 参数化太阳方向而非 3D 向量，物理意义明确
  12. per-view 散射变化建模 — 同一场景不同视角看到的散射效果不同（因为 ψ 不同）

  Appearance Embedding

  13. NeRF-W 风格 per-image embedding — 每张图一个可学习向量 e_i ∈ R^32
  14. 物理量残差输出 — MLP 输出的是 (δθ_Z, δθ_A, δBs, δβ_D)，不是任意 latent code
  15. Sigmoid soft-clamping — 输出经 sigmoid 映射到物理合理范围（如 ±20° zenith, ±90° azimuth）
  16. 深度均值作为输入 — embedding MLP 接收 depth_mean 作为额外输入，提供场景几何信息
  17. 可选相机角度输入 — 可以把相机的 base angles 也作为 MLP 输入

  测试时推理

  18. Learned Interpolation Network — attention-based 网络从 K 个最近邻插值 embedding
  19. Leave-one-out 训练 — 训练时随机"假装"某个训练视角是测试视角，用其他视角预测
  20. 相对位置 + 距离编码 — 邻居特征 = [embedding, relative_position, distance]
  21. Multi-head attention 聚合 — 学习哪些邻居更重要（vs 简单逆距离加权）
  22. 兼容简单插值 — 不启用 learned interp 时退回逆距离加权，作为 ablation baseline

  Loss 设计

  23. Dark Channel Prior Loss — 清晰自然图像的暗通道接近 0
  24. Gray World Prior Loss — 清晰图像三通道均值应接近
  25. RGB Saturation Loss — 恢复结果不超出 [0,1] 范围
  26. White Balance Loss (单像素 MSE) — 最亮像素的 RGB 应平衡
  27. Low Percentile Consistency Loss — 暗区域颜色一致性
  28. Depth Smoothness Loss — 深度图 xy 梯度平滑
  29. Interpolation Loss — leave-one-out 预测 embedding 的 MSE
  30. Channel Ratio Loss — 通道比值空间一致性
  31. Variance Consistency Loss — patch 内方差和深度衰减的一致性
  32. Background Alpha Loss — 背景区域透明度约束

  输出/副产品

  33. Clean scene (J) — 去散射后的清晰场景
  34. Per-pixel depth map (z) — 几何一致的深度
  35. 太阳方向 (θ_Z, θ_A) — 全局光照方向估计
  36. 水体衰减系数 (β_D) — RGB 三通道
  37. 水体散射系数 (β_B) — RGB 三通道
  38. Backscatter 源强度 (Bs) — RGB 三通道
  39. Per-image 物理残差 — 每张图的 δθ_Z, δθ_A, δBs, δβ_D
  40. Novel view 下的水下图 — 可以渲染新视角的"带水"效果
  41. Novel view 下的清晰图 — 可以渲染新视角的"去水"效果

  工程 / 训练策略

  42. Two-stage 训练 — Stage 1 纯 3DGS，Stage 2 加物理模型
  43. 独立学习率 — 物理网络用 bs_at_lr (1e-2)，3DGS 用自己的 lr schedule
  44. 物理网络分步更新 — 每隔 update_bs_at_interval 步，更新 update_bs_at_count 次
  45. Background 过渡 — 启动 seathru 后，learned background 自动切换为 B_∞
  46. Depth filtering — 用 alpha threshold 过滤不可靠深度
  47. GW loss 延迟启动 — gw_from_iter=10000，等场景稳定后再加颜色约束

  ---
  写论文时不需要全部强调，建议按这个策略：

  - Introduction contributions: 用 #1, #10, #13-14, #18, #23-29（4 条精简版）
  - Method 详细展开: #5-12 (物理模型), #13-17 (embedding), #18-22 (interpolation), #23-31 (losses)
  - Ablation 重点消融: #10 vs 不用 R, #14 vs 任意 latent code, #18 vs 逆距离加权, 各 loss 开关
  - Supplementary: #42-47 训练细节, #33-41 可视化所有输出