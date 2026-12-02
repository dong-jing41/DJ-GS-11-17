"""
Simple script to plot losses from TensorBoard event files
"""
import os
import sys
import struct
from collections import defaultdict
import matplotlib.pyplot as plt
import numpy as np

def read_tensorboard_events(logdir):
    """Read scalar data from TensorBoard event files"""
    from tensorflow.python.summary.summary_iterator import summary_iterator

    data = defaultdict(lambda: {'steps': [], 'values': []})

    # Find all event files
    event_files = []
    for root, dirs, files in os.walk(logdir):
        for f in files:
            if f.startswith('events.out.tfevents'):
                event_files.append(os.path.join(root, f))

    print(f"  Found {len(event_files)} event files")

    for event_file in sorted(event_files):
        try:
            for event in summary_iterator(event_file):
                for v in event.summary.value:
                    if v.HasField('simple_value'):
                        tag = v.tag
                        data[tag]['steps'].append(event.step)
                        data[tag]['values'].append(v.simple_value)
        except Exception as e:
            print(f"  Warning: Error reading {event_file}: {e}")
            continue

    return dict(data)


def read_events_simple(logdir):
    """Fallback: read events using tensorboard's event_accumulator"""
    try:
        from tensorboard.backend.event_processing.event_accumulator import EventAccumulator

        ea = EventAccumulator(logdir, size_guidance={'scalars': 0})
        ea.Reload()

        data = {}
        tags = ea.Tags().get('scalars', [])

        for tag in tags:
            events = ea.Scalars(tag)
            data[tag] = {
                'steps': [e.step for e in events],
                'values': [e.value for e in events]
            }

        return data
    except Exception as e:
        print(f"  Error with EventAccumulator: {e}")
        return {}


def main():
    experiments = {
        '01132026 (original)': 'G:/DATASET/SeathruNeRF_dataset/Curasao/experiments/01132026/Curasao_test',
        '01182026 (physical)': 'G:/DATASET/SeathruNeRF_dataset/Curasao/experiments/01182026/test',
        '01192026 (physical)': 'G:/DATASET/SeathruNeRF_dataset/Curasao/experiments/01192026/test',
    }

    # Try to use tensorflow first, fall back to tensorboard
    try:
        import tensorflow as tf
        tf.compat.v1.logging.set_verbosity(tf.compat.v1.logging.ERROR)
        read_func = read_tensorboard_events
        print("Using tensorflow to read events")
    except ImportError:
        read_func = read_events_simple
        print("Using tensorboard EventAccumulator to read events")

    all_data = {}
    for name, path in experiments.items():
        print(f"\nLoading {name}...")
        if os.path.exists(path):
            data = read_func(path)
            if data:
                all_data[name] = data
                print(f"  Loaded {len(data)} tags")
                # Print first few tags
                for i, tag in enumerate(list(data.keys())[:5]):
                    print(f"    - {tag}: {len(data[tag]['steps'])} points")
            else:
                print(f"  No data found")
        else:
            print(f"  Path not found: {path}")

    if not all_data:
        print("\nNo data loaded! Exiting.")
        return

    # Create figure
    fig, axes = plt.subplots(2, 2, figsize=(14, 10))

    # Plot 1: Total loss comparison
    ax = axes[0, 0]
    for name, data in all_data.items():
        for tag_name in ['train_losses/total_loss', 'train_loss_patches/total_loss']:
            if tag_name in data:
                steps = data[tag_name]['steps']
                values = data[tag_name]['values']
                if len(steps) > 0:
                    ax.plot(steps, values, label=name, alpha=0.8)
                    break
    ax.set_xlabel('Iteration')
    ax.set_ylabel('Total Loss')
    ax.set_title('Total Loss Comparison')
    ax.legend()
    ax.grid(True, alpha=0.3)
    ax.set_yscale('log')

    # Plot 2: L1 loss comparison
    ax = axes[0, 1]
    for name, data in all_data.items():
        for tag_name in ['train_losses/l1_loss', 'train_loss_patches/l1_loss']:
            if tag_name in data:
                steps = data[tag_name]['steps']
                values = data[tag_name]['values']
                if len(steps) > 0:
                    ax.plot(steps, values, label=name, alpha=0.8)
                    break
    ax.set_xlabel('Iteration')
    ax.set_ylabel('L1 Loss')
    ax.set_title('L1 Loss Comparison')
    ax.legend()
    ax.grid(True, alpha=0.3)

    # Plot 3: DCP loss comparison
    ax = axes[1, 0]
    for name, data in all_data.items():
        for tag_name in ['train_losses/dcp_loss']:
            if tag_name in data:
                steps = data[tag_name]['steps']
                values = data[tag_name]['values']
                if len(steps) > 0:
                    ax.plot(steps, values, label=name, alpha=0.8)
                    break
    ax.set_xlabel('Iteration')
    ax.set_ylabel('DCP Loss')
    ax.set_title('Dark Channel Prior Loss Comparison')
    ax.legend()
    ax.grid(True, alpha=0.3)

    # Plot 4: Gray world loss comparison
    ax = axes[1, 1]
    for name, data in all_data.items():
        for tag_name in ['train_losses/gw_loss']:
            if tag_name in data:
                steps = data[tag_name]['steps']
                values = data[tag_name]['values']
                if len(steps) > 0:
                    ax.plot(steps, values, label=name, alpha=0.8)
                    break
    ax.set_xlabel('Iteration')
    ax.set_ylabel('GW Loss')
    ax.set_title('Gray World Loss Comparison')
    ax.legend()
    ax.grid(True, alpha=0.3)

    plt.tight_layout()

    # Save figure
    output_path = 'G:/DATASET/SeathruNeRF_dataset/Curasao/experiments/loss_comparison.png'
    plt.savefig(output_path, dpi=150, bbox_inches='tight')
    print(f"\nSaved plot to {output_path}")

    # Also show
    plt.show()


if __name__ == '__main__':
    main()
