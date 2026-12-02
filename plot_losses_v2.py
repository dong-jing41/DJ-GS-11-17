"""
Plot losses from TensorBoard event files - Fixed version
"""
import os
import matplotlib.pyplot as plt
import numpy as np

def read_events_with_accumulator(logdir):
    """Read events using tensorboard EventAccumulator"""
    from tensorboard.backend.event_processing.event_accumulator import EventAccumulator

    data = {}
    try:
        ea = EventAccumulator(logdir, size_guidance={'scalars': 0})
        ea.Reload()

        tags = ea.Tags().get('scalars', [])
        for tag in tags:
            events = ea.Scalars(tag)
            data[tag] = {
                'steps': [e.step for e in events],
                'values': [e.value for e in events]
            }
    except Exception as e:
        print(f"  Error loading {logdir}: {e}")

    return data

def smooth(values, weight=0.9):
    """Exponential moving average smoothing"""
    smoothed = []
    last = values[0] if values else 0
    for v in values:
        smoothed_val = last * weight + (1 - weight) * v
        smoothed.append(smoothed_val)
        last = smoothed_val
    return smoothed

def main():
    experiments = {
        '01132026 (original conv)': 'G:/DATASET/SeathruNeRF_dataset/Curasao/experiments/01132026/Curasao_test',
        '01182026 (physical, from 01172026)': 'G:/DATASET/SeathruNeRF_dataset/Curasao/experiments/01182026/test',
        '01192026 (physical, from scratch)': 'G:/DATASET/SeathruNeRF_dataset/Curasao/experiments/01192026/test',
    }

    print("Loading experiment data...")
    all_data = {}
    for name, path in experiments.items():
        print(f"\n  Loading {name}...")
        if os.path.exists(path):
            data = read_events_with_accumulator(path)
            if data:
                all_data[name] = data
                print(f"    Found {len(data)} tags, first 5: {list(data.keys())[:5]}")
            else:
                print(f"    No data found!")
        else:
            print(f"    Path not found: {path}")

    if not all_data:
        print("\nNo data loaded!")
        return

    # Define which tags to look for (in order of preference)
    tag_mappings = {
        'total_loss': ['train_losses/total_loss', 'train_loss_patches/total_loss', 'total_loss'],
        'l1_loss': ['train_losses/l1_loss', 'train_loss_patches/l1_loss', 'l1_loss'],
        'dcp_loss': ['train_losses/dcp_loss', 'train_loss_patches/dcp_loss', 'dcp_loss'],
        'gw_loss': ['train_losses/gw_loss', 'train_loss_patches/gw_loss', 'gw_loss'],
        'psnr': ['train_losses/psnr', 'train_loss_patches/psnr', 'psnr'],
        'ssim': ['train_losses/ssim', 'train_loss_patches/ssim', 'ssim'],
    }

    # Colors for experiments
    colors = {
        '01132026 (original conv)': 'blue',
        '01182026 (physical, from 01172026)': 'green',
        '01192026 (physical, from scratch)': 'red',
    }

    # Create figure with 6 subplots
    fig, axes = plt.subplots(2, 3, figsize=(16, 10))
    axes = axes.flatten()

    plot_configs = [
        ('total_loss', 'Total Loss', True),
        ('l1_loss', 'L1 Loss', False),
        ('dcp_loss', 'DCP Loss', False),
        ('gw_loss', 'Gray World Loss', False),
        ('psnr', 'PSNR', False),
        ('ssim', 'SSIM', False),
    ]

    for idx, (key, title, use_log) in enumerate(plot_configs):
        ax = axes[idx]
        has_data = False

        for exp_name, data in all_data.items():
            # Find matching tag
            found_tag = None
            for tag_option in tag_mappings[key]:
                if tag_option in data:
                    found_tag = tag_option
                    break

            if found_tag:
                steps = data[found_tag]['steps']
                values = data[found_tag]['values']

                if len(steps) > 0:
                    has_data = True
                    # Smooth values for better visualization
                    smoothed = smooth(values, 0.95)
                    ax.plot(steps, smoothed, label=exp_name, color=colors.get(exp_name, 'gray'), alpha=0.9, linewidth=1.5)
                    # Also plot raw with low alpha
                    ax.plot(steps, values, color=colors.get(exp_name, 'gray'), alpha=0.15, linewidth=0.5)

        ax.set_xlabel('Iteration')
        ax.set_ylabel(title)
        ax.set_title(title)
        if has_data:
            ax.legend(fontsize=8)
        ax.grid(True, alpha=0.3)
        if use_log and has_data:
            ax.set_yscale('log')

    plt.tight_layout()

    # Save figure
    output_path = 'G:/DATASET/SeathruNeRF_dataset/Curasao/experiments/loss_comparison_v2.png'
    plt.savefig(output_path, dpi=150, bbox_inches='tight')
    print(f"\nSaved plot to {output_path}")

    plt.show()

if __name__ == '__main__':
    main()
