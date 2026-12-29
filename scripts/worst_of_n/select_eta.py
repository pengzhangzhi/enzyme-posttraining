"""Select the development eta using exact normalized Worst@10."""
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "scripts/cross_enzyme"))
from crosseval import load_distribution, load_landscape
from metrics import exact_expected_min

landscape = load_landscape("OXDA_RHOTO", ROOT / "results/cross_enzyme/rewards")
scores = {}
for eta in (3, 20, 60, 100):
    values = []
    for seed in (900, 901):
        run = ROOT / f"results/h_tune_eta{eta}_seed{seed}"
        values.append(exact_expected_min(load_distribution(run, landscape),
                                         landscape.activity(), 10))
    scores[str(eta)] = values
winner = max(scores, key=lambda key: sum(scores[key]) / len(scores[key]))
result = dict(selected_eta=int(winner), scores=scores)
path = ROOT / "results/worst_of_n/tuning.json"
path.write_text(json.dumps(result, indent=2) + "\n")
print(winner)
