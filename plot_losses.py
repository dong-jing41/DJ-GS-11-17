import os
import matplotlib.pyplot as plt
from tensorboard.backend.event_processing import event_accumulator
import numpy as np

def load_events(log_dir):
    """Load loss data from TensorBoard event files"""
    ea = event_accumulator.EventAccumulator(log_dir, size_guidance={
        event_accumulator.SCALARS: 0,  # Load all scalars
    })
    ea.Reload()

    data = {}
    tags = ea.Tags().get('scalars', [])
    print(f"  Found tags: {tags[:10]}...")  # Print first 10 tags

    for tag in tags:
        if 'loss' in tag.lower():
            events = ea.Scalars(tag)
            steps = [e.step for e in events]
            values = [e.value for e in events]
            data[tag] = (steps, values)

    return data

def main():
    experiments = {
        '01132026': 'G:/DATASET/SeathruNeRF_dataset/Curasao/experiments/01132026/Curasao_test',
        '01172026': 'G:/DATASET/SeathruNeRF_dataset/Curasao/experiments/01172026/test',
        '01182026': 'G:/DATASET/SeathruNeRF_dataset/Curasao/experiments/01182026/test',
        '01192026': 'G:/DATASET/SeathruNeRF_dataset/Curasao/experiments/01192026/test',
    }

    # Load data from all experiments
    all_data = {}
    for name, path in experiments.items():
        print(f"Loading {name} from {path}...")
        if os.path.exists(path):
            try:
                data = load_events(path)
                if data:
                    all_data[name] = data
                    print(f"  Loaded {len(data)} loss tags")
                else:
                    print(f"  No loss data found")
            except Exception as e:
                print(f"  Error: {e}")
        else:
            print(f"  Path not found")

    if not all_data:
        print("No data loaded!")
        return

    # Find common loss tags
    all_tags = set()
    for name, data in all_data.items():
        all_tags.update(data.keys())

    print(f"\nAll loss tags found: {all_tags}")

    # Plot total loss for comparison
    fig, axes = plt.subplots(2, 2, figsize=(14, 10))

    # Plot 1: Total loss comparison
    ax = axes[0, 0]
    for name, data in all_data.items():
        for tag in ['train_loss_patches/total_loss', 'total_loss', 'loss']:
            if tag in data:
                steps, values = data[tag]
                ax.plot(steps, values, label=f'{name}', alpha=0.7)
                break
    ax.set_xlabel('Iteration')
    ax.set_ylabel('Loss')
    ax.set_title('Total Loss Comparison')
    ax.legend()
    ax.set_yscale('log')
    ax.grid(True, alpha=0.3)

    # Plot 2: PSNR comparison
    ax = axes[0, 1]
    for name, data in all_data.items():
        for tag in data.keys():
            if 'psnr' in tag.lower():
                steps, values = data[tag]
                ax.plot(steps, values, label=f'{name} - {tag}', alpha=0.7)
    ax.set_xlabel('Iteration')
    ax.set_ylabel('PSNR')
    ax.set_title('PSNR Comparison')
    ax.legend()
    ax.grid(True, alpha=0.3)

    # Plot 3: 01182026 detailed losses
    ax = axes[1, 0]
    if '01182026' in all_data:
        for tag, (steps, values) in all_data['01182026'].items():
            if len(steps) > 100:  # Only plot if enough data
                ax.plot(steps, values, label=tag, alpha=0.7)
        ax.set_xlabel('Iteration')
        ax.set_ylabel('Loss')
        ax.set_title('01182026 Detailed Losses')
        ax.legend(fontsize=6)
        ax.set_yscale('log')
        ax.grid(True, alpha=0.3)

    # Plot 4: 01192026 detailed losses
    ax = axes[1, 1]
    if '01192026' in all_data:
        for tag, (steps, values) in all_data['01192026'].items():
            if len(steps) > 100:  # Only plot if enough data
                ax.plot(steps, values, label=tag, alpha=0.7)
        ax.set_xlabel('Iteration')
        ax.set_ylabel('Loss')
        ax.set_title('01192026 Detailed Losses')
        ax.legend(fontsize=6)
        ax.set_yscale('log')
        ax.grid(True, alpha=0.3)

    plt.tight_layout()
    plt.savefig('G:/DATASET/SeathruNeRF_dataset/Curasao/experiments/loss_comparison.png', dpi=150)
    print(f"\nSaved plot to G:/DATASET/SeathruNeRF_dataset/Curasao/experiments/loss_comparison.png")
    plt.show()

if __name__ == '__main__':
    main()
