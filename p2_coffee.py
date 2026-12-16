# CMT311 Problem 2: Coffee importer
from pathlib import Path
import math

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

OUT = Path(__file__).resolve().parent.parent / "results"
OUT.mkdir(exist_ok=True)

# Appendix 2: % of failing held-out lots caught in the top 20%
n = np.array([100, 200, 400, 800, 1600])
held = {
    "Logistic": np.array([53.6, 50.4, 53.8, 55.0, 55.6]),
    "k-NN": np.array([45.4, 49.3, 52.7, 54.5, 56.8]),
    "Forest": np.array([49.7, 54.0, 56.7, 57.4, 58.8]),
}
sd = {
    "Logistic": np.array([1.9, 3.6, 1.5, 2.1, 0.6]),
    "k-NN": np.array([2.8, 1.9, 2.1, 1.9, 0.7]),
    "Forest": np.array([3.3, 3.0, 1.3, 2.1, 1.1]),
}
train = {
    "Logistic": np.array([70.1, 64.4, 62.2, 58.5, 59.0]),
    "k-NN": np.array([51.6, 51.4, 57.8, 57.4, 57.4]),
    "Forest": np.array([91.8, 87.7, 85.7, 89.9, 92.9]),
}
FAILING_HELD_OUT = 143
REFUND = 1800
FAILING_PER_WEEK = 100 * 0.22

print("Problem 2: ranking by held-out score")
for i, size in enumerate(n):
    order = sorted(held, key=lambda m: -held[m][i])
    print(f"n = {size:>5}: " + " > ".join(f"{m} {held[m][i]}" for m in order))

print("\nGap between training and held-out score at n = 1,600")
for m in held:
    print(f"{m:<9} {train[m][-1] - held[m][-1]:.1f} points")

print("\nForest vs logistic at n = 1,600")
diff = held["Forest"][-1] - held["Logistic"][-1]
print(f"difference = {diff:.1f} points = {diff / 100 * FAILING_HELD_OUT:.1f} failing lots of 143")
print(f"refunds saved = £{diff / 100 * FAILING_PER_WEEK * REFUND:,.0f} per week")

print("\nExtrapolation to 5x more lots (gain per doubling from 800 to 1,600)")
doublings = math.log2(5)
for m in held:
    gain = held[m][-1] - held[m][-2]
    print(f"{m:<9} +{gain:.1f} per doubling -> about {held[m][-1] + gain * doublings:.0f}%")

print("\nTask B: numbers the controller must store (limit 5,000)")
print(f"ridge / lasso: {700 + 1}")
print(f"k-NN / kernel ridge: {120 * 700 + 120:,}")

plt.figure(figsize=(8, 5))
for m, color in zip(held, ["tab:blue", "tab:orange", "tab:green"]):
    plt.errorbar(n, held[m], yerr=sd[m], marker="o", capsize=3, color=color, label=f"{m} held-out")
    plt.plot(n, train[m], ls="--", marker="x", color=color, alpha=0.6, label=f"{m} training")
plt.axhline(20, color="grey", ls=":", label="random (20%)")
plt.xscale("log")
plt.xticks(n, n)
plt.xlabel("training lots (log scale)")
plt.ylabel("% of failing lots in top 20%")
plt.title("Problem 2: learning curves from Appendix 2")
plt.legend(fontsize=8, ncol=2)
plt.tight_layout()
plt.savefig(OUT / "p2_learning_curves.png", dpi=150)
