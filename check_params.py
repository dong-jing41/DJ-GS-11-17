import torch

# 加载训练好的物理模型
bs_model_path = r"G:\DATASET\SeathruNeRF_dataset\Curasao\experiments\01152026\test\backscatter_500.pth"
at_model_path = r"G:\DATASET\SeathruNeRF_dataset\Curasao\experiments\01152026\test\attenuate_500.pth"

print("="*60)
print("BackscatterNetPhysical 学习到的参数:")
print("="*60)
bs_state = torch.load(bs_model_path, map_location='cpu')
for key, value in bs_state.items():
    if len(value.shape) == 0:  # scalar
        print(f"{key:20s}: {value.item():.6f}")
    elif value.numel() == 3:  # RGB channels
        print(f"{key:20s}: R={value[0].item():.6f}, G={value[1].item():.6f}, B={value[2].item():.6f}")
    else:
        print(f"{key:20s}: shape={value.shape}, mean={value.mean().item():.6f}")

print("\n" + "="*60)
print("AttenuateNetPhysical 学习到的参数:")
print("="*60)
at_state = torch.load(at_model_path, map_location='cpu')
for key, value in at_state.items():
    if len(value.shape) == 0:  # scalar
        print(f"{key:20s}: {value.item():.6f}")
    elif value.numel() == 3:  # RGB channels
        print(f"{key:20s}: R={value[0].item():.6f}, G={value[1].item():.6f}, B={value[2].item():.6f}")
    else:
        print(f"{key:20s}: shape={value.shape}, mean={value.mean().item():.6f}")

print("\n" + "="*60)
print("物理参数解释:")
print("="*60)
print("Backscatter模型:")
print("  Bs (后向散射强度):     控制散射光的总体强度，范围[0.01, 10.0]")
print("  beta (衰减系数):       控制光在水中传播的衰减速度，范围[0.0001, 0.1]")
print("  theta_Z (天顶角):      光源的垂直方向，范围[0, 80]度")
print("  theta_A (方位角):      光源的水平方向，范围[0, 360]度")
print("  focal_length (焦距):   相机焦距，范围[10, 200]mm")
print("  miu (Junge斜率):       控制相位函数形状，范围[3.5, 4.0]")
print("  n (折射率):            水的折射率，范围[1.33, 1.36]")
print("\nAttenuation模型:")
print("  beta_D (直接衰减系数): 控制直接光的衰减，范围[0.0001, 0.1]")
print("  Yu (到水面距离):       相机到水面的距离，范围[1000, 12000]mm")
print("  theta_Z (天顶角):      光源天顶角（应该和BS模型一致）")
print("  focal_length (焦距):   相机焦距（应该和BS模型一致）")
