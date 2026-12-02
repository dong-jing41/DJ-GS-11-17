# SeaThru 预热循环控制说明

## 问题背景

训练时在启动 SeaThru 物理模型后（`seathru_from_iter + 1`），程序会执行预热循环：
- **1000次** backscatter/attenuation 模型更新
- **2000次** gaussian 颜色调整
- 总共 **3000次内部循环**，iteration 不递增

这会导致训练看起来"卡住"在某个 iteration。

## 解决方案

添加了 `--skip_seathru_warmup` 参数来控制是否跳过预热循环。

### 默认模式（推荐用于正式训练）

```bash
python train.py \
    --do_seathru \
    --use_physical_model \
    --seathru_from_iter 3000
    # 不添加 --skip_seathru_warmup
```

**行为**：
- ✅ 保留原始的 3000 次预热循环
- ✅ 模型在启动时充分初始化
- ⚠️ 第 `seathru_from_iter + 1` 次迭代会运行较长时间（看起来像卡住）

### 快速调试模式

```bash
python train.py \
    --do_seathru \
    --use_physical_model \
    --seathru_from_iter 10 \
    --skip_seathru_warmup  # 添加此参数
```

**行为**：
- ✅ 跳过 3000 次预热循环
- ✅ 训练快速启动，iteration 正常递增
- ⚠️ 模型初期可能不够稳定

## 使用场景

| 场景 | 推荐参数 | 说明 |
|------|---------|------|
| **正式训练** | 不加参数（默认） | 充分预热，效果最佳 |
| **快速测试** | `--skip_seathru_warmup` | 快速验证代码，调试功能 |
| **短迭代训练** | `--skip_seathru_warmup` | 总迭代数 < 5000 时推荐 |
| **长迭代训练** | 不加参数（默认） | 总迭代数 >= 30000 时推荐 |

## 示例脚本

### 调试脚本（50 次迭代）
```bash
# 使用 debug_seathru_start.bat（已包含 --skip_seathru_warmup）
./debug_seathru_start.bat
```

### 正式训练脚本（30000 次迭代）
```bash
# 使用 train_physical_model.bat（不包含 --skip_seathru_warmup）
./train_physical_model.bat
```

## 技术细节

### 原始预热逻辑（默认）
```python
# 第一阶段：1000 次 bs/at 更新
for i in range(1000):
    bs_optimizer.step()
    at_optimizer.step()
    continue  # 不递增 iteration

# 第二阶段：2000 次 gaussian 颜色调整
for i in range(2000):
    gaussians.optimizer.step()
    continue  # 不递增 iteration
```

### 快速模式（--skip_seathru_warmup）
```python
# 跳过预热，直接开始正常训练
bs_optimizer.step()
at_optimizer.step()
gaussians.optimizer.step()
# iteration 正常递增
```

## 注意事项

1. **baseline 对比**：`E:\3D\NonSeaSplat\seasplat-fresh` 保留原始代码作为 baseline，不要修改
2. **参数位置**：`--skip_seathru_warmup` 定义在 `arguments/__init__.py` 中的 `OptimizationParams` 类
3. **日志输出**：启用时会打印 `"(warmup skipped)"`，未启用时打印正常的初始化消息

## 对比测试建议

建议进行 A/B 测试对比两种模式的效果：
```bash
# 测试 A：默认预热模式
python train.py --do_seathru --use_physical_model --iterations 30000

# 测试 B：跳过预热模式
python train.py --do_seathru --use_physical_model --iterations 30000 --skip_seathru_warmup
```

对比指标：PSNR, SSIM, LPIPS, 收敛速度等
