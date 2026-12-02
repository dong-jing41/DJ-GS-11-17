import os
from tensorboard.backend.event_processing.event_accumulator import EventAccumulator
import matplotlib.pyplot as plt

experiments = {
    '01132026': 'G:/DATASET/SeathruNeRF_dataset/Curasao/experiments/01132026/Curasao_test',
    '01182026': 'G:/DATASET/SeathruNeRF_dataset/Curasao/experiments/01182026/test',
    '01192026': 'G:/DATASET/SeathruNeRF_dataset/Curasao/experiments/01192026/test',
}

for name, path in experiments.items():
    print(f"\n=== {name} ===")
    ea = EventAccumulator(path)
    ea.Reload()
    tags = ea.Tags()
    print(f"Scalars: {tags.get('scalars', [])[:15]}...")
    print(f"Total scalar tags: {len(tags.get('scalars', []))}")
