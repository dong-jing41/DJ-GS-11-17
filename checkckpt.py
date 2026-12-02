import torch

# 加载训练好的物理模型
bs_model_path = r"G:\DATASET\SeathruNeRF_dataset\Curasao\experiments\01132026\Curasao_test\backscatter_30000.pth"
at_model_path = r"G:\DATASET\SeathruNeRF_dataset\Curasao\experiments\01132026\Curasao_test\attenuate_30000.pth"

bs_state = torch.load(bs_model_path)
at_state = torch.load(at_model_path)

print("=== 后向散射模型参数 (BackscatterNetV2) ===")
for key, value in bs_state.items():
    print(f"{key}: shape={value.shape}")
    print(f"  values: {value.cpu().numpy().squeeze()}\n")

print("\n=== 衰减模型参数 (AttenuateNetV3) ===")
for key, value in at_state.items():
    print(f"{key}: shape={value.shape}")
    print(f"  values: {value.cpu().numpy().squeeze()}\n")
