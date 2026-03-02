import os, yaml
from collections import Counter
import matplotlib.pyplot as plt

with open("dataset/data.yaml") as f:
    names = yaml.safe_load(f)["names"]

counts = Counter()
labels_path = "runs/detect/predict/labels"
for file in os.listdir(labels_path):
    with open(os.path.join(labels_path, file)) as f:
        for line in f:
            counts[int(line.split()[0])] += 1

total = sum(counts.values())
share = {names[k]: round(100*v/total,2) for k,v in counts.items()}
share = dict(sorted(share.items(), key=lambda x: x[1], reverse=True))

plt.figure(figsize=(12,8))
plt.barh(list(reversed(share.keys())), list(reversed(share.values())))
plt.xlabel("Share of Shelf (%)")
plt.title("Percentage Share of Shelf by SKU")
plt.tight_layout()
os.makedirs("results", exist_ok=True)
plt.savefig("results/share_of_shelf.png", dpi=150)
plt.show()