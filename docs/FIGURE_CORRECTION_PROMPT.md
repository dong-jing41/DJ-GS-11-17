# 主图修改说明 (Gemini Prompt)

## 概述

请修改这张论文主图，修正公式错误并优化架构流程的清晰度。保持整体风格不变。

---

## 一、必须修正的公式错误

### 1. 物理渲染公式
**原图 (错误):**
```
I = J · exp(-β_D · z) + B_∞ · (1 - exp(-β_D · z))
```

**修正为:**
```
I = J · exp(-β_D · z) + B_∞ · (1 - exp(-β_B · z))
```

**说明:** 衰减项用 β_D，散射项用 β_B，这是两个不同的系数。

### 2. 旋转变换公式
**原图 (错误):**
```
I_cam = R · I_world + t
```

**修正为:**
```
L_cam = R · L_world
```

**说明:**
- 光照方向是方向向量，不需要 +t（平移）
- 用 L 表示 Light direction，不是 I

### 3. 残差符号
**原图 (错误):**
```
δσ_z, δσ_A
```

**修正为:**
```
δθ_Z, δθ_A
```

**说明:** 这是角度的残差，应该用 θ (theta) 而不是 σ (sigma)

---

## 二、架构流程优化

### 1. 明确 B_∞ 的来源

在 Stream 3 (Physical Image Formation) 中，需要显示 B_∞ 是怎么计算的：

```
[θZ, θA, ψ, Bs, z] → Backscatter Model → B_∞
```

或者简化为：
```
Backscatter: B_∞ = f(Bs, ψ, z)
```

### 2. 显示 ψ 的作用

Scattering Angle (ψ) 计算出来后，应该有箭头连接到 Backscatter 计算：

```
ψ → P(ψ) → Backscatter strength
```

可以简化标注为：
```
ψ → Phase Function → B_∞
```

### 3. 明确 Embedding 影响的参数

Appearance Embedding 不只影响 θ，还影响其他参数。建议修改为：

```
Per-Image Embedding (e_i)
         ↓
    Residual MLP
         ↓
   [δθ_Z, δθ_A, δBs, δβ_D]  ← 显示所有受影响的参数
```

### 4. 删除或解释 Σ 符号

如果 Σ 没有特定含义，建议删除。如果有含义（比如对通道求和），请标注清楚。

### 5. "Focal Parameters" 改为更清晰的名称

建议改为：
- "Physical Parameters" 或
- "θ_Z, θ_A, Bs, β_D"

---

## 三、建议的整体流程

```
┌─────────────────────────────────────────────────────────────────────┐
│                         整体架构流程                                 │
├─────────────────────────────────────────────────────────────────────┤
│                                                                     │
│  Stream 1: 3DGS Geometry        Stream 2: Physical Parameters       │
│  ┌──────────────────┐          ┌─────────────────────────────┐     │
│  │ 3D Gaussians     │          │ Global Light (θZ, θA)       │     │
│  │      ↓           │          │ Water Params (Bs, β_D, β_B) │     │
│  │ Rasterizer       │          │          ↓                  │     │
│  │      ↓           │          │ Camera Rotation (R)         │     │
│  │ Clear Image (J)  │          │          ↓                  │     │
│  │ Depth Map (z)    │          │ L_cam = R · L_world         │     │
│  └────────┬─────────┘          │          ↓                  │     │
│           │                    │ Scattering Angle (ψ)        │     │
│           │                    │          ↓                  │     │
│           │                    │ + Appearance Embedding      │     │
│           │                    │   → δθ_Z, δθ_A, δBs, δβ     │     │
│           │                    └─────────────┬───────────────┘     │
│           │                                  │                     │
│           └─────────────┬────────────────────┘                     │
│                         ↓                                          │
│           ┌─────────────────────────────────┐                      │
│           │  Stream 3: Physical Rendering   │                      │
│           │                                 │                      │
│           │  Attenuation = exp(-β_D · z)    │                      │
│           │  Backscatter B_∞ = f(Bs, ψ, z)  │                      │
│           │                                 │                      │
│           │  I = J · Atten + B_∞ · (1-exp(-β_B·z))                 │
│           └─────────────┬───────────────────┘                      │
│                         ↓                                          │
│              Rendered Underwater Image (I)                         │
│                         ↓                                          │
│                  Loss with I_gt                                    │
│                                                                     │
├─────────────────────────────────────────────────────────────────────┤
│  Test-Time Inference (保持不变，这部分是对的)                        │
│  Camera → Nearest Neighbors → Attention Interpolation → e_test     │
└─────────────────────────────────────────────────────────────────────┘
```

---

## 四、修改清单总结

| 项目 | 原图 | 修正 |
|------|------|------|
| 物理公式 | `...+ B_∞·(1-exp(-β_D·z))` | `...+ B_∞·(1-exp(-β_B·z))` |
| 旋转公式 | `I_cam = R·I_world + t` | `L_cam = R · L_world` |
| 残差符号 | `δσ_z, δσ_A` | `δθ_Z, δθ_A` |
| Σ 符号 | 不清楚含义 | 删除或解释 |
| Focal Parameters | 含义不清 | 改为 Physical Parameters |
| B_∞ 来源 | 未显示 | 添加 `B_∞ = f(Bs, ψ, z)` |
| ψ 的作用 | 断开 | 连接到 Backscatter |
| Embedding 输出 | 只有 δθ | 添加 δBs, δβ |

---

## 五、保持不变的部分

以下部分是正确的，请保持：
1. Stream 1 (3DGS) 的整体结构
2. Test-Time Inference 的 Attention-based Interpolation
3. 最终 Loss 的计算
4. 整体的三栏布局和手绘风格

---

## 六、可选优化

如果空间允许，可以添加：
1. 在公式旁标注 "Attenuation" 和 "Backscatter"
2. 用不同颜色区分三个 Stream
3. 添加小图标表示太阳位置 ☀️

