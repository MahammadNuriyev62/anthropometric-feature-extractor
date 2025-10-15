import json
from src.metrics import compute_metric
import numpy as np

# load estimate and ground_truth from results_e2e.jsonl
with open('last_ensemble_results_e2e.jsonl', 'r') as f:
    lines = f.readlines()
distances = []
for line in lines:
    data = json.loads(line)
    estimate = np.array(data['extracted'])
    ground_truth = np.array(data['ground_truth'])
        
    distance = compute_metric(estimate, ground_truth)
    distances.append(distance)

mean_distance = np.mean(np.array(distances))
print(mean_distance)