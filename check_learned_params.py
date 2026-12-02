import torch
import numpy as np

# 加载刚刚训练的模型参数（带颜色先验）
bs_path = r"G:\DATASET\SeathruNeRF_dataset\Curasao\experiments\01152026\test\backscatter_1000.pth"
at_path = r"G:\DATASET\SeathruNeRF_dataset\Curasao\experiments\01152026\test\attenuate_1000.pth"

print("Note: This is the model trained WITH color prior constraints")

print("="*70)
print("BackscatterNetPhysical learned parameters")
print("="*70)

bs_state = torch.load(bs_path, map_location='cpu')
print("\n[Backscatter parameters]")
print(f"  Bs_R: {bs_state['Bs'][0].item():.6f}")
print(f"  Bs_G: {bs_state['Bs'][1].item():.6f}")
print(f"  Bs_B: {bs_state['Bs'][2].item():.6f}")
print(f"  Bs ratio (R:G:B): {bs_state['Bs'][0].item():.3f}:{bs_state['Bs'][1].item():.3f}:{bs_state['Bs'][2].item():.3f}")
print(f"\n  PROBLEM: Bs should be blue-green (B>G>R), but got:")
print(f"     Expected: R < G < B")
print(f"     Actual:   R={bs_state['Bs'][0].item():.3f} > G={bs_state['Bs'][1].item():.3f} > B={bs_state['Bs'][2].item():.3f}")

print(f"\n  beta_R: {bs_state['beta'][0].item():.6f}")
print(f"  beta_G: {bs_state['beta'][1].item():.6f}")
print(f"  beta_B: {bs_state['beta'][2].item():.6f}")
print(f"  beta ratio (R:G:B): {bs_state['beta'][0].item():.4f}:{bs_state['beta'][1].item():.4f}:{bs_state['beta'][2].item():.4f}")
print(f"  Expected for water: R > G > B (red attenuates faster)")

print(f"\n[Light and camera parameters]")
print(f"  theta_Z: {bs_state['theta_Z'].item():.2f} degrees")
print(f"  theta_A: {bs_state['theta_A'].item():.2f} degrees")
print(f"  focal_length: {bs_state['focal_length'].item():.2f}mm")
print(f"  miu: {bs_state['miu'].item():.4f}")
print(f"  n: {bs_state['n'].item():.4f}")

print("\n" + "="*70)
print("AttenuateNetPhysical learned parameters")
print("="*70)

at_state = torch.load(at_path, map_location='cpu')
print("\n[Direct attenuation parameters]")
print(f"  beta_D_R: {at_state['beta_D'][0].item():.6f}")
print(f"  beta_D_G: {at_state['beta_D'][1].item():.6f}")
print(f"  beta_D_B: {at_state['beta_D'][2].item():.6f}")
print(f"  beta_D ratio (R:G:B): {at_state['beta_D'][0].item():.4f}:{at_state['beta_D'][1].item():.4f}:{at_state['beta_D'][2].item():.4f}")
print(f"  Expected for water: R > G > B")

print(f"\n  focal_length: {at_state['focal_length'].item():.2f}mm")
print(f"  Yu: {at_state['Yu'].item():.1f}mm (exists but not used)")
print(f"  theta_Z: {at_state['theta_Z'].item():.1f} degrees (exists but not used)")

print("\n" + "="*70)
print("Problem Analysis")
print("="*70)
print("\nProblem 1: Backscatter color is wrong (gray instead of blue-green)")
print("  Root cause: Bs is randomly initialized with torch.rand(3,1,1)")
print("  Solution: Initialize Bs with blue-green bias + add color prior constraint")
print("  Physical expectation: Bs_B > Bs_G > Bs_R (blue scatters most)")
print("  Physical expectation: beta_R > beta_G > beta_B (red attenuates fastest)")

print("\nProblem 2: Poor depth recovery")
print("  Possible causes:")
print("  1. No direct depth supervision (no GT depth)")
print("  2. Insufficient depth smoothness loss weight")
print("  3. Physical model doesn't constrain depth enough")
print("  4. Need stronger depth regularization")

print("\n" + "="*70)
