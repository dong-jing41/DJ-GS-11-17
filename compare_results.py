#!/usr/bin/env python3
"""
Compare ablation study results and generate report.
Usage: python compare_results.py /path/to/ablation/output
"""

import os
import re
import sys
from pathlib import Path
from datetime import datetime

# Experiment configurations
CONFIGS = {
    # ============ Round 1 ============
    "exp01_baseline": {
        "name": "Baseline",
        "desc": "默认配置: dcp + gw + rgb_sat + wb",
        "changes": "无",
    },
    "exp02_no_wb": {
        "name": "No WB Loss",
        "desc": "去掉白平衡损失",
        "changes": "移除 --use_wb_loss",
    },
    "exp03_add_lp": {
        "name": "+ LP Loss",
        "desc": "添加低亮度一致性损失",
        "changes": "添加 --use_lp_loss",
    },
    "exp04_add_channel_ratio": {
        "name": "+ Channel Ratio",
        "desc": "添加通道比例损失",
        "changes": "添加 --use_channel_ratio_loss",
    },
    "exp05_add_lp_and_cr": {
        "name": "+ LP + CR",
        "desc": "同时添加 LP 和 Channel Ratio",
        "changes": "添加 --use_lp_loss --use_channel_ratio_loss",
    },
    "exp06_no_dcp": {
        "name": "No DCP Loss",
        "desc": "去掉暗通道先验损失",
        "changes": "移除 --use_dcp_loss",
    },
    "exp07_sat_lambda_3": {
        "name": "Sat λ=3.0",
        "desc": "提高饱和度损失权重",
        "changes": "--sat_loss_lambda 3.0 (默认 2.0)",
    },
    "exp08_wb_lambda_0.05": {
        "name": "WB λ=0.05",
        "desc": "降低白平衡损失权重",
        "changes": "--wb_loss_lambda 0.05 (默认 0.1)",
    },
    # ============ Round 2 ============
    "exp01_baseline_v2": {
        "name": "Baseline v2",
        "desc": "Round 1 最佳配置: sat=3.0, no wb",
        "changes": "--sat_loss_lambda 3.0 (无 wb_loss)",
    },
    "exp02_sat_lambda_4": {
        "name": "Sat λ=4.0",
        "desc": "提高饱和度损失权重到 4.0",
        "changes": "--sat_loss_lambda 4.0",
    },
    "exp03_sat_lambda_5": {
        "name": "Sat λ=5.0",
        "desc": "提高饱和度损失权重到 5.0",
        "changes": "--sat_loss_lambda 5.0",
    },
    "exp04_lp_lambda_0.05": {
        "name": "LP λ=0.05",
        "desc": "添加低亮度一致性损失 (低权重)",
        "changes": "--use_lp_loss --lp_loss_lambda 0.05",
    },
    "exp05_lp_lambda_0.2": {
        "name": "LP λ=0.2",
        "desc": "添加低亮度一致性损失 (高权重)",
        "changes": "--use_lp_loss --lp_loss_lambda 0.2",
    },
    "exp06_gw_lambda_0.05": {
        "name": "GW λ=0.05",
        "desc": "降低灰度世界损失权重",
        "changes": "--gw_loss_lambda 0.05 (默认 0.1)",
    },
    "exp07_gw_lambda_0.2": {
        "name": "GW λ=0.2",
        "desc": "提高灰度世界损失权重",
        "changes": "--gw_loss_lambda 0.2 (默认 0.1)",
    },
    "exp08_dcp_lambda_0.5": {
        "name": "DCP λ=0.5",
        "desc": "降低暗通道先验损失权重",
        "changes": "--dcp_loss_lambda 0.5 (默认 1.0)",
    },
    # ============ Round 3 ============
    "exp01_sat4_dcp05": {
        "name": "Sat=4 + DCP=0.5",
        "desc": "组合 Round 2 两个最佳配置",
        "changes": "--sat_loss_lambda 4.0 --dcp_loss_lambda 0.5",
    },
    "exp02_sat4_dcp05_lp005": {
        "name": "Sat=4 + DCP=0.5 + LP",
        "desc": "最佳组合 + 低亮度一致性损失",
        "changes": "--sat_loss_lambda 4.0 --dcp_loss_lambda 0.5 --use_lp_loss --lp_loss_lambda 0.05",
    },
    "exp03_sat4_dcp05_lp01": {
        "name": "Sat=4 + DCP=0.5 + LP(高)",
        "desc": "最佳组合 + LP (更高权重)",
        "changes": "--sat_loss_lambda 4.0 --dcp_loss_lambda 0.5 --use_lp_loss --lp_loss_lambda 0.1",
    },
    "exp04_sat45": {
        "name": "Sat λ=4.5",
        "desc": "饱和度损失权重 4.5 (介于4和5之间)",
        "changes": "--sat_loss_lambda 4.5",
    },
    "exp05_dcp03": {
        "name": "DCP λ=0.3",
        "desc": "更低的暗通道先验权重",
        "changes": "--dcp_loss_lambda 0.3",
    },
    "exp06_dcp07": {
        "name": "DCP λ=0.7",
        "desc": "中等暗通道先验权重",
        "changes": "--dcp_loss_lambda 0.7",
    },
    "exp07_wb_old": {
        "name": "WB 旧版 λ=0.1",
        "desc": "恢复旧版白平衡损失 (单像素 MSE)",
        "changes": "--use_wb_loss --wb_loss_lambda 0.1",
    },
    "exp08_wb_old_low": {
        "name": "WB 旧版 λ=0.05",
        "desc": "旧版白平衡损失 (更低权重)",
        "changes": "--use_wb_loss --wb_loss_lambda 0.05",
    },
    # ============ Round 4 ============
    "exp01_best_combo": {
        "name": "最佳组合",
        "desc": "sat=3 + dcp=0.5 + wb=0.05 完整最佳配置",
        "changes": "--sat_loss_lambda 3.0 --dcp_loss_lambda 0.5 --use_wb_loss --wb_loss_lambda 0.05",
    },
    "exp02_sat4_wb": {
        "name": "Sat=4 + WB",
        "desc": "sat=4 + dcp=0.5 + wb=0.05",
        "changes": "--sat_loss_lambda 4.0 --dcp_loss_lambda 0.5 --use_wb_loss --wb_loss_lambda 0.05",
    },
    "exp03_sat45_wb": {
        "name": "Sat=4.5 + WB",
        "desc": "sat=4.5 + dcp=0.5 + wb=0.05",
        "changes": "--sat_loss_lambda 4.5 --dcp_loss_lambda 0.5 --use_wb_loss --wb_loss_lambda 0.05",
    },
    "exp04_dcp07_wb": {
        "name": "DCP=0.7 + WB",
        "desc": "sat=3 + dcp=0.7 + wb=0.05",
        "changes": "--sat_loss_lambda 3.0 --dcp_loss_lambda 0.7 --use_wb_loss --wb_loss_lambda 0.05",
    },
    "exp05_depth_smooth_1": {
        "name": "Depth Smooth λ=1.0",
        "desc": "最佳组合 + 降低深度平滑权重",
        "changes": "--depth_smooth_lambda 1.0 (默认 2.0)",
    },
    "exp06_depth_smooth_3": {
        "name": "Depth Smooth λ=3.0",
        "desc": "最佳组合 + 提高深度平滑权重",
        "changes": "--depth_smooth_lambda 3.0 (默认 2.0)",
    },
    "exp07_dssim_03": {
        "name": "D-SSIM λ=0.3",
        "desc": "最佳组合 + 提高 D-SSIM 权重",
        "changes": "--lambda_dssim 0.3 (默认 0.2)",
    },
    "exp08_dssim_015": {
        "name": "D-SSIM λ=0.15",
        "desc": "最佳组合 + 降低 D-SSIM 权重",
        "changes": "--lambda_dssim 0.15 (默认 0.2)",
    },
    # ============ Round 5 (Curasao - New Parameters, based on R4 depth_smooth=1.0 best) ============
    "exp01_baseline_best": {
        "name": "最佳基线",
        "desc": "当前最佳配置 (含 depth_smooth=1.0)",
        "changes": "sat=3, dcp=0.5, wb=0.05, depth_smooth=1.0",
    },
    "exp02_depth_smooth_05": {
        "name": "Depth Smooth λ=0.5",
        "desc": "更低的深度平滑权重",
        "changes": "--depth_smooth_lambda 0.5",
    },
    "exp03_depth_smooth_15": {
        "name": "Depth Smooth λ=1.5",
        "desc": "介于 1.0 和 2.0 之间",
        "changes": "--depth_smooth_lambda 1.5",
    },
    "exp04_seathru_5k": {
        "name": "SeaThru @5k",
        "desc": "更早启动物理模型",
        "changes": "--seathru_from_iter 5000 (默认 10000)",
    },
    "exp05_seathru_15k": {
        "name": "SeaThru @15k",
        "desc": "更晚启动物理模型",
        "changes": "--seathru_from_iter 15000 (默认 10000)",
    },
    "exp06_interp_05": {
        "name": "Interp Loss λ=0.5",
        "desc": "降低插值网络损失权重",
        "changes": "--interp_loss_lambda 0.5 (默认 1.0)",
    },
    "exp07_interp_2": {
        "name": "Interp Loss λ=2.0",
        "desc": "提高插值网络损失权重",
        "changes": "--interp_loss_lambda 2.0 (默认 1.0)",
    },
    "exp08_bs_at_lr": {
        "name": "BS/AT LR=5e-3",
        "desc": "降低物理模型学习率",
        "changes": "--bs_at_lr 5e-3 (默认 1e-2)",
    },
    # ============ Round 5 (New - seathru_from, interp, bs_at_lr, gw, interp_k) ============
    "exp01_baseline_r5": {
        "name": "R5 基线",
        "desc": "R4最佳配置 (sat=3, dcp=0.5, wb=0.05, depth_smooth=1.0)",
        "changes": "对照组",
    },
    "exp02_seathru_5k": {
        "name": "SeaThru @5k",
        "desc": "更早启动物理模型",
        "changes": "--seathru_from_iter 5000 (默认 10000)",
    },
    "exp03_seathru_15k": {
        "name": "SeaThru @15k",
        "desc": "更晚启动物理模型",
        "changes": "--seathru_from_iter 15000 (默认 10000)",
    },
    "exp04_interp_05": {
        "name": "Interp Loss λ=0.5",
        "desc": "降低插值网络损失权重",
        "changes": "--interp_loss_lambda 0.5 (默认 1.0)",
    },
    "exp05_interp_2": {
        "name": "Interp Loss λ=2.0",
        "desc": "提高插值网络损失权重",
        "changes": "--interp_loss_lambda 2.0 (默认 1.0)",
    },
    "exp06_bs_at_lr_5e3": {
        "name": "BS/AT LR=5e-3",
        "desc": "降低物理模型学习率",
        "changes": "--bs_at_lr 5e-3 (默认 1e-2)",
    },
    "exp07_gw_005": {
        "name": "GW λ=0.05",
        "desc": "降低灰度世界损失权重",
        "changes": "--gw_loss_lambda 0.05 (默认 0.1)",
    },
    "exp08_interp_k3": {
        "name": "Interp K=3",
        "desc": "减少插值邻居数量",
        "changes": "--interp_k 3 (默认 5)",
    },
    # ============ Phase 2 (IUI3-RedSea - Transfer Validation) ============
    "exp01_best_transfer": {
        "name": "最佳配置迁移",
        "desc": "验证最佳配置在 IUI3 的效果",
        "changes": "sat=3, dcp=0.5, wb=0.05",
    },
    "exp02_sat4_transfer": {
        "name": "Sat=4 迁移",
        "desc": "sat=4 配置迁移验证",
        "changes": "--sat_loss_lambda 4.0",
    },
    "exp03_no_wb": {
        "name": "无 WB Loss",
        "desc": "验证 wb_loss 在 IUI3 的必要性",
        "changes": "--no-use_wb_loss",
    },
    "exp04_no_dcp": {
        "name": "无 DCP Loss",
        "desc": "验证 dcp_loss 在 IUI3 的必要性",
        "changes": "--no-use_dcp_loss",
    },
    "exp05_no_gw": {
        "name": "无 GW Loss",
        "desc": "验证 gw_loss 在 IUI3 的必要性",
        "changes": "--no-use_gw_loss",
    },
    "exp06_all_loss": {
        "name": "全部 Loss",
        "desc": "启用所有 loss (含 lp_loss)",
        "changes": "最佳配置 + --use_lp_loss --lp_loss_lambda 0.05",
    },
    # ============ Round 6a (4-scene: dssim, depth_smooth, sh_degree, iterations) ============
    "exp01_baseline_r6": {
        "name": "R6 基线",
        "desc": "R5最佳: seathru_from=5k, interp_loss=0.5, gw=0.05",
        "changes": "对照组",
    },
    "exp02_dssim_015": {
        "name": "D-SSIM λ=0.15",
        "desc": "降低 D-SSIM 权重",
        "changes": "--lambda_dssim 0.15 (默认 0.2)",
    },
    "exp03_dssim_030": {
        "name": "D-SSIM λ=0.3",
        "desc": "提高 D-SSIM 权重",
        "changes": "--lambda_dssim 0.3 (默认 0.2)",
    },
    "exp04_depth_smooth_05": {
        "name": "Depth Smooth λ=0.5",
        "desc": "降低深度平滑权重",
        "changes": "--depth_smooth_lambda 0.5 (默认 1.0)",
    },
    "exp05_depth_smooth_15": {
        "name": "Depth Smooth λ=1.5",
        "desc": "提高深度平滑权重",
        "changes": "--depth_smooth_lambda 1.5 (默认 1.0)",
    },
    "exp06_sh1": {
        "name": "SH Degree 1",
        "desc": "球谐函数阶数 1 (含方向光照)",
        "changes": "--sh_degree 1 (默认 0)",
    },
    "exp07_sh2": {
        "name": "SH Degree 2",
        "desc": "球谐函数阶数 2 (更复杂光照)",
        "changes": "--sh_degree 2 (默认 0)",
    },
    "exp08_iter_40k": {
        "name": "40k Iterations",
        "desc": "延长训练至 40000 轮",
        "changes": "--iterations 40000 (默认 30000)",
    },
}


def parse_log(log_path):
    """Parse training log to extract final metrics."""
    results = {
        'train_ssim': None,
        'train_psnr': None,
        'train_lpips': None,
        'test_ssim': None,
        'test_psnr': None,
        'test_lpips': None,
        'training_time': None,
    }

    if not os.path.exists(log_path):
        return results

    with open(log_path, 'r', encoding='utf-8', errors='ignore') as f:
        content = f.read()

    # Find the last occurrence of Train and Test results
    train_pattern = r'-+Train\s+SSIM \^:\s+([\d.]+)\s+PSNR \^:\s+([\d.]+)\s+LPIPS v:\s+([\d.]+)'
    test_pattern = r'-+Test\s+SSIM \^:\s+([\d.]+)\s+PSNR \^:\s+([\d.]+)\s+LPIPS v:\s+([\d.]+)'

    train_matches = re.findall(train_pattern, content)
    test_matches = re.findall(test_pattern, content)

    if train_matches:
        last_train = train_matches[-1]
        results['train_ssim'] = float(last_train[0])
        results['train_psnr'] = float(last_train[1])
        results['train_lpips'] = float(last_train[2])

    if test_matches:
        last_test = test_matches[-1]
        results['test_ssim'] = float(last_test[0])
        results['test_psnr'] = float(last_test[1])
        results['test_lpips'] = float(last_test[2])

    # Try to extract training time
    time_pattern = r'Training complete in ([\d.]+) minutes'
    time_match = re.search(time_pattern, content)
    if time_match:
        results['training_time'] = float(time_match.group(1))

    return results


def generate_report(all_results, base_dir):
    """Generate markdown report."""
    lines = []

    # Header
    lines.append("# 消融实验报告 (Ablation Study Report)")
    lines.append("")
    lines.append(f"**生成时间**: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
    lines.append(f"**实验目录**: `{base_dir}`")
    lines.append("")

    # Results table
    lines.append("## 1. 实验结果对比")
    lines.append("")
    lines.append("| 实验 | 配置 | Train SSIM | **Test SSIM** | Test PSNR | Test LPIPS |")
    lines.append("|------|------|------------|---------------|-----------|------------|")

    # Find best test SSIM
    test_ssims = [r['test_ssim'] for r in all_results.values() if r['test_ssim'] is not None]
    best_ssim = max(test_ssims) if test_ssims else None

    # Find baseline (first experiment or exp01_*)
    baseline_ssim = None
    for exp_name in sorted(all_results.keys()):
        if exp_name.startswith('exp01'):
            baseline_ssim = all_results[exp_name].get('test_ssim')
            break

    for exp_name, results in sorted(all_results.items()):
        config = CONFIGS.get(exp_name, {"name": exp_name, "desc": "Unknown"})

        train_ssim = f"{results['train_ssim']:.4f}" if results['train_ssim'] else "N/A"
        test_ssim_val = results['test_ssim']
        test_psnr = f"{results['test_psnr']:.2f}" if results['test_psnr'] else "N/A"
        test_lpips = f"{results['test_lpips']:.4f}" if results['test_lpips'] else "N/A"

        # Format test SSIM with comparison
        if test_ssim_val is not None:
            if test_ssim_val == best_ssim:
                test_ssim = f"**{test_ssim_val:.4f}** 🏆"
            elif baseline_ssim and test_ssim_val > baseline_ssim:
                diff = (test_ssim_val - baseline_ssim) * 100
                test_ssim = f"{test_ssim_val:.4f} (+{diff:.2f}%)"
            elif baseline_ssim and test_ssim_val < baseline_ssim:
                diff = (baseline_ssim - test_ssim_val) * 100
                test_ssim = f"{test_ssim_val:.4f} (-{diff:.2f}%)"
            else:
                test_ssim = f"{test_ssim_val:.4f}"
        else:
            test_ssim = "N/A"

        lines.append(f"| {exp_name} | {config['name']} | {train_ssim} | {test_ssim} | {test_psnr} | {test_lpips} |")

    lines.append("")

    # Experiment details
    lines.append("## 2. 实验配置详情")
    lines.append("")

    for exp_name in sorted(all_results.keys()):
        config = CONFIGS.get(exp_name, {"name": exp_name, "desc": "Unknown", "changes": "Unknown"})
        lines.append(f"### {exp_name}")
        lines.append(f"- **名称**: {config['name']}")
        lines.append(f"- **说明**: {config['desc']}")
        lines.append(f"- **改动**: `{config['changes']}`")
        lines.append("")

    # Conclusions
    lines.append("## 3. 结论与建议")
    lines.append("")

    if best_ssim and baseline_ssim:
        best_exp = [k for k, v in all_results.items() if v['test_ssim'] == best_ssim][0]
        lines.append(f"- **最佳配置**: `{best_exp}` (Test SSIM: {best_ssim:.4f})")

        if best_ssim > baseline_ssim:
            improvement = (best_ssim - baseline_ssim) / baseline_ssim * 100
            lines.append(f"- **相对 Baseline 提升**: +{improvement:.2f}%")

        lines.append("")
        lines.append("### 建议")
        lines.append("")

        # Generate recommendations based on results
        if all_results.get('exp02_no_wb', {}).get('test_ssim', 0) < baseline_ssim:
            lines.append("- ✅ **保留 wb_loss**: 去掉后性能下降")

        if all_results.get('exp03_add_lp', {}).get('test_ssim', 0) > baseline_ssim:
            lines.append("- ✅ **推荐启用 lp_loss**: 添加后性能提升")

        if all_results.get('exp06_no_dcp', {}).get('test_ssim', 0) < baseline_ssim:
            lines.append("- ✅ **保留 dcp_loss**: 去掉后性能下降")

    lines.append("")

    return "\n".join(lines)


def parse_scene_results(base_dir):
    """Parse all experiment logs in a directory."""
    base_dir = Path(base_dir)
    log_files = sorted(base_dir.glob("exp*.log"))
    results = {}
    for log_path in log_files:
        exp_name = log_path.stem
        results[exp_name] = parse_log(log_path)
    return results


def generate_cross_scene_report(scene_results, scene_names, output_dir):
    """Generate a cross-scene comparison report with averages."""
    lines = []
    lines.append("# 多场景消融对比 (Cross-Scene Ablation Report)")
    lines.append("")
    lines.append(f"**生成时间**: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
    lines.append(f"**场景**: {', '.join(scene_names)}")
    lines.append("")

    # Find common experiments
    all_exp_names = set()
    for results in scene_results:
        all_exp_names.update(results.keys())
    common_exps = sorted(all_exp_names)

    # Header
    lines.append("## 1. Test SSIM 对比")
    lines.append("")
    header = "| 实验 | 配置 |"
    separator = "|------|------|"
    for name in scene_names:
        header += f" {name} |"
        separator += "------|"
    header += " **平均** |"
    separator += "--------|"
    lines.append(header)
    lines.append(separator)

    # Compute averages
    avg_ssims = {}
    for exp_name in common_exps:
        ssims = []
        for results in scene_results:
            s = results.get(exp_name, {}).get('test_ssim')
            if s is not None:
                ssims.append(s)
        avg_ssims[exp_name] = sum(ssims) / len(ssims) if ssims else None

    best_avg = max((v for v in avg_ssims.values() if v is not None), default=None)
    baseline_avg = None
    for exp_name in common_exps:
        if exp_name.startswith('exp01'):
            baseline_avg = avg_ssims.get(exp_name)
            break

    for exp_name in common_exps:
        config = CONFIGS.get(exp_name, {"name": exp_name})
        row = f"| {exp_name} | {config['name']} |"

        for results in scene_results:
            val = results.get(exp_name, {}).get('test_ssim')
            row += f" {val:.4f} |" if val else " N/A |"

        avg = avg_ssims.get(exp_name)
        if avg is not None:
            if avg == best_avg:
                row += f" **{avg:.4f}** 🏆 |"
            elif baseline_avg and avg > baseline_avg:
                diff = (avg - baseline_avg) * 100
                row += f" {avg:.4f} (+{diff:.2f}%) |"
            elif baseline_avg and avg < baseline_avg:
                diff = (baseline_avg - avg) * 100
                row += f" {avg:.4f} (-{diff:.2f}%) |"
            else:
                row += f" {avg:.4f} |"
        else:
            row += " N/A |"

        lines.append(row)

    lines.append("")

    # PSNR table
    lines.append("## 2. Test PSNR 对比")
    lines.append("")
    header = "| 实验 |"
    separator = "|------|"
    for name in scene_names:
        header += f" {name} |"
        separator += "------|"
    header += " **平均** |"
    separator += "--------|"
    lines.append(header)
    lines.append(separator)

    for exp_name in common_exps:
        row = f"| {exp_name} |"
        psnrs = []
        for results in scene_results:
            val = results.get(exp_name, {}).get('test_psnr')
            row += f" {val:.2f} |" if val else " N/A |"
            if val: psnrs.append(val)
        avg_psnr = sum(psnrs) / len(psnrs) if psnrs else None
        row += f" {avg_psnr:.2f} |" if avg_psnr else " N/A |"
        lines.append(row)

    lines.append("")

    # LPIPS table
    lines.append("## 3. Test LPIPS 对比")
    lines.append("")
    header = "| 实验 |"
    separator = "|------|"
    for name in scene_names:
        header += f" {name} |"
        separator += "------|"
    header += " **平均** |"
    separator += "--------|"
    lines.append(header)
    lines.append(separator)

    for exp_name in common_exps:
        row = f"| {exp_name} |"
        lpipss = []
        for results in scene_results:
            val = results.get(exp_name, {}).get('test_lpips')
            row += f" {val:.4f} |" if val else " N/A |"
            if val: lpipss.append(val)
        avg_lpips = sum(lpipss) / len(lpipss) if lpipss else None
        row += f" {avg_lpips:.4f} |" if avg_lpips else " N/A |"
        lines.append(row)

    lines.append("")

    # Conclusion
    lines.append("## 4. 结论")
    lines.append("")
    if best_avg and baseline_avg:
        best_exp = [k for k, v in avg_ssims.items() if v == best_avg][0]
        lines.append(f"- **最佳配置 (平均 SSIM)**: `{best_exp}` = {best_avg:.4f}")
        if best_avg > baseline_avg:
            lines.append(f"- **相对基线提升**: +{(best_avg - baseline_avg) * 100:.2f}%")

    # Check consistency across scenes
    lines.append("")
    lines.append("### 跨场景一致性")
    lines.append("")
    for exp_name in common_exps:
        if exp_name.startswith('exp01'):
            continue
        rankings = []
        for i, results in enumerate(scene_results):
            val = results.get(exp_name, {}).get('test_ssim')
            bl = results.get(common_exps[0] if common_exps else '', {}).get('test_ssim')
            if val and bl:
                rankings.append("+" if val > bl else "-")
        if len(set(rankings)) == 1 and rankings:
            direction = "优于" if rankings[0] == "+" else "劣于"
            lines.append(f"- ✅ `{exp_name}`: 两个场景一致{direction}基线")
        elif rankings:
            lines.append(f"- ⚠️ `{exp_name}`: 场景间不一致 ({'/'.join(rankings)})")

    lines.append("")
    return "\n".join(lines)


def main():
    if len(sys.argv) < 2:
        print("Usage: python compare_results.py /path/to/output [/path/to/output2 ...]")
        sys.exit(1)

    dirs = [Path(d) for d in sys.argv[1:]]

    # Single directory mode
    if len(dirs) == 1:
        base_dir = dirs[0]
        if not base_dir.exists():
            print(f"Directory not found: {base_dir}")
            sys.exit(1)

        all_results = parse_scene_results(base_dir)
        if not all_results:
            print("No experiment logs found!")
            sys.exit(1)

        report = generate_report(all_results, base_dir)
        print(report)

        report_path = base_dir / "ABLATION_REPORT.md"
        with open(report_path, 'w', encoding='utf-8') as f:
            f.write(report)
        print(f"\n{'='*60}")
        print(f"报告已保存至: {report_path}")
        print(f"{'='*60}")

    # Multi-directory mode: cross-scene comparison
    else:
        scene_results = []
        scene_names = []
        for d in dirs:
            if not d.exists():
                print(f"Warning: {d} not found, skipping")
                continue
            results = parse_scene_results(d)
            if results:
                scene_results.append(results)
                # Extract scene name from path (e.g., Curasao, IUI3-RedSea)
                scene_names.append(d.parent.parent.name)

        if len(scene_results) < 2:
            print("Need at least 2 scenes with results for cross-scene comparison")
            sys.exit(1)

        report = generate_cross_scene_report(scene_results, scene_names, dirs[0].parent)
        print(report)

        # Save to first directory
        report_path = dirs[0] / "CROSS_SCENE_REPORT.md"
        with open(report_path, 'w', encoding='utf-8') as f:
            f.write(report)
        print(f"\n{'='*60}")
        print(f"跨场景报告已保存至: {report_path}")
        print(f"{'='*60}")


if __name__ == "__main__":
    main()
