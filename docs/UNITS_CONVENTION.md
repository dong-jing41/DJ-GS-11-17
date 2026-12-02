# 单位约定 (Units Convention)

## 概述

本项目中的物理水下图像模型（BackscatterNetPhysical, AttenuateNetPhysical）使用**统一的单位系统**。

---

## 长度单位：毫米 (mm)

所有长度相关的参数和变量都使用**毫米 (mm)**作为基础单位：

### 相机参数
- `focal_length`: 焦距 (mm)
  - 典型值：100.0 mm
  - 范围：[10, 200] mm

- `ccd_pixel_size`: CCD像素尺寸 (mm/pixel)
  - 典型值：0.0045 mm/pixel

### 空间坐标
- `xn, yn`: 像素物理坐标 (mm)
  - 计算：`xn = pixel_x * ccd_pixel_size`
  - 计算：`yn = pixel_y * ccd_pixel_size`

### 深度参数
- `Zs`: 场景最大深度 (mm)
  - 典型值：10000.0 mm (= 10 meters)
  - 范围：[1000, 50000] mm (= [1, 50] meters)
  - 用途：将归一化深度 [0,1] 转换为物理深度

- `depth_physical`: 物理深度 (mm)
  - 计算：`depth_physical = depth_normalized * Zs`
  - 单位：mm

- `Yu`: 相机到水面距离 (mm)
  - 典型值：4000.0 mm (= 4 meters)
  - 范围：[1000, 12000] mm

---

## 衰减系数单位：1/米 (1/meter)

水下光学中的衰减系数**参数存储**使用标准单位 **1/meter**，但**计算时转换为1/mm**以保持单位一致性：

### Backscatter模型
- `beta`: 散射衰减系数
  - **存储单位**: 1/m（与水下光学文献一致）
  - **计算单位**: 1/mm（`beta_per_mm = beta / 1000.0`）
  - 初始值：[0.04, 0.03, 0.02] (R, G, B) **1/m**
  - 范围：**[0.001, 0.5] 1/m**
  - 物理意义：R > G > B (红光衰减最快)
  - 水质参考（单位 1/m）：
    - 极清澈海水：~0.01
    - 一般海水：~0.05-0.1
    - 中等浑浊：~0.1-0.3
    - 浑浊水域：~0.3-0.5

### Attenuation模型
- `beta_D`: 直射光衰减系数
  - **存储单位**: 1/m
  - **计算单位**: 1/mm（`beta_D_per_mm = beta_D / 1000.0`）
  - 初始值：[0.05, 0.03, 0.01] (R, G, B) **1/m**
  - 范围：**[0.001, 0.5] 1/m**
  - 物理意义：R > G > B (红光衰减最快)
  - 水质参考：同上

---

## 单位转换

### Beta系数转换（统一所有长度为mm）

为了保持单位一致性，**所有长度都使用mm**，因此需要将beta从1/m转换为1/mm：

#### BackscatterNetPhysical.forward()
```python
# 转换beta从1/m到1/mm
beta_per_mm = beta[c] / 1000.0  # 1/m ÷ 1000 = 1/mm

# 现在所有单位都是mm：
# beta_per_mm: 1/mm
# depth_physical: mm
# feta: mm
# focal_length: mm
exponent = beta_per_mm * depth_physical * feta / focal_length  # 无量纲
```

#### AttenuateNetPhysical.forward()
```python
# 转换beta_D从1/m到1/mm
beta_D_per_mm = beta_D[c] / 1000.0  # 1/m ÷ 1000 = 1/mm

# 现在所有单位都是mm：
# beta_D_per_mm: 1/mm
# othz: mm
exponent = beta_D_per_mm * othz  # (1/mm) * mm = 无量纲
```

### 为什么这样转换？

1. **存储用1/m**: 与水下光学文献保持一致，便于参考标准值
2. **计算用1/mm**: 与所有长度参数统一，避免单位混乱
3. **转换简单**: `beta / 1000.0` 即可

---

## 角度单位：度 (degrees)

- `theta_Z`: 光源天顶角 (degrees)
  - 范围：[0, 80] degrees
  - 转换为弧度：`theta_Z_rad = theta_Z * π / 180`

- `theta_A`: 光源方位角 (degrees)
  - 范围：[0, 360] degrees
  - 转换为弧度：`theta_A_rad = theta_A * π / 180`

---

## 无量纲参数

- `miu`: Junge斜率参数
  - 范围：[3.5, 4.0]
  - 用于Fournier-Forand相位函数

- `n`: 折射率
  - 范围：[1.33, 1.36]
  - 水的折射率：~1.34

- `Bs`: 后向散射系数
  - 初始值：[5.0, 10.0, 20.0] (R, G, B)
  - 范围：[0.01, 100.0]
  - 物理意义：B > G > R (蓝光散射最强)

---

## 重要提示

⚠️ **所有长度必须使用 mm**
⚠️ **Beta系数存储用 1/m，计算时转为 1/mm**
⚠️ **计算时保持单位统一**

✅ 正确示例：
```python
Zs = 10000.0  # mm (10 meters)
depth_physical = depth_normalized * Zs  # mm
beta_per_mm = beta / 1000.0  # 1/m → 1/mm
exponent = beta_per_mm * depth_physical * feta / focal_length  # 无量纲
```

❌ 错误示例（旧代码）：
```python
Zs = 10.0  # ❌ 会被当作10mm = 0.01m！
depth_physical = depth_normalized * Zs  # 只有10mm
depth_meters = depth_physical / 1000.0  # 0.01m
exponent = beta * depth_meters * feta / focal_length  # ❌ 单位混乱！(1/m)*m*mm/mm
```

---

## 修改历史

- 2026-01-17: **重要修复** - 统一单位系统，计算时将beta从1/m转为1/mm，避免单位混乱
- 2026-01-17: 拓宽 beta 和 beta_D 范围从 [0.005, 0.1] → **[0.001, 0.5] 1/m**（覆盖清澈到浑浊水域）
- 2026-01-17: 统一所有长度单位为 mm，Beta系数存储为 1/m
- 2026-01-17: 修复 Zs 默认值从 1000.0 → 10000.0 mm
- 2026-01-17: 添加详细的单位转换注释

---

## 参考

- 水下光学标准单位：衰减系数通常以 1/m 表示
- 相机参数标准单位：焦距通常以 mm 表示
- 本项目采用混合单位系统，需要在计算时进行转换
