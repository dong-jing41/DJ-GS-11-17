"""
Fast loss plotting - reads only the needed tags
"""
import os
import matplotlib.pyplot as plt

def read_single_tag(logdir, target_tag):
    """Read only one specific tag from TensorBoard events"""
    from tensorboard.backend.event_processing.event_accumulator import EventAccumulator

    try:
        ea = EventAccumulator(logdir, size_guidance={'scalars': 10000})
        ea.Reload()

        tags = ea.Tags().get('scalars', [])
        for tag in tags:
            if target_tag in tag:
                events = ea.Scalars(tag)
                return {
                    'steps': [e.step for e in events],
                    'values': [e.value for e in events]
                }
    except Exception as e:
        print(f"  Error: {e}")
    return None

def main():
    experiments = {
        '01132026 (conv)': 'G:/DATASET/SeathruNeRF_dataset/Curasao/experiments/01132026/Curasao_test',
        '01182026 (physical)': 'G:/DATASET/SeathruNeRF_dataset/Curasao/experiments/01182026/test',
        '01192026 (physical)': 'G:/DATASET/SeathruNeRF_dataset/Curasao/experiments/01192026/test',
    }

    colors = ['blue', 'green', 'red']

    # Only plot total_loss
    fig, ax = plt.subplots(figsize=(12, 6))

    for (name, path), color in zip(experiments.items(), colors):
        print(f"Loading {name}...")
        if os.path.exists(path):
            data = read_single_tag(path, 'total_loss')
            if data and len(data['steps']) > 0:
                ax.plot(data['steps'], data['values'], label=name, color=color, alpha=0.7)
                print(f"  Found {len(data['steps'])} points")
            else:
                print(f"  No total_loss data")
        else:
            print(f"  Path not found")

    ax.set_xlabel('Iteration')
    ax.set_ylabel('Total Loss')
    ax.set_title('Total Loss Comparison')
    ax.legend()
    ax.grid(True, alpha=0.3)
    ax.set_yscale('log')

    output = 'G:/DATASET/SeathruNeRF_dataset/Curasao/experiments/loss_comparison.png'
    plt.savefig(output, dpi=150)
    print(f"\nSaved to {output}")
    plt.show()

if __name__ == '__main__':
    main()
