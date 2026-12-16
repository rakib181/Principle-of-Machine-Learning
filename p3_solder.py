# CMT311 Problem 3: Solder-joint classifier
from pathlib import Path
from statistics import NormalDist
import math

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

OUT = Path(__file__).resolve().parent.parent / "results"
OUT.mkdir(exist_ok=True)

CAPACITY = 700
COST_MISS, COST_FALSE = 150, 0.50
DEFECTS, GOOD = 400, 159_600

# (b) Colleague's rates applied to one real shift
TP, FN, FP, TN = 6995, 205, 553, 6647
recall_c = TP / (TP + FN)
precision_c = TP / (TP + FP)
fpr_c = FP / (FP + TN)

true_flags = recall_c * DEFECTS
false_flags = fpr_c * GOOD
flags = true_flags + false_flags
print("Problem 3(b)")
print(f"colleague: recall {recall_c:.3f}, precision {precision_c:.3f}, FPR {fpr_c:.3f}")
print(f"flags per shift = {true_flags:.0f} + {false_flags:,.0f} = {flags:,.0f} "
      f"({flags / CAPACITY:.0f} times capacity)")
print(f"real precision = {true_flags / flags:.3f} "
      f"({precision_c / (true_flags / flags):.0f} times lower than reported)")

# (c) Appendix 3: flag every joint at or above each threshold
thresholds = [0.99, 0.98, 0.95, 0.90, 0.80, 0.50, 0.20, 0.00]
defect = np.array([138, 47, 48, 38, 38, 32, 26, 33])
good = np.array([92, 134, 162, 330, 1300, 14950, 17900, 124732])

found = np.cumsum(defect)
false = np.cumsum(good)
total = found + false
recall = found / DEFECTS
precision = found / total
fpr = false / GOOD
cost = (DEFECTS - found) * COST_MISS + false * COST_FALSE

print("\nProblem 3(c)")
print("thresh  found  flags   recall  precision  FPR    cost")
for i, t in enumerate(thresholds):
    print(f"{t:>5.2f} {found[i]:>6} {total[i]:>7,} {recall[i]:>7.3f} {precision[i]:>9.3f} "
          f"{fpr[i]:>6.3f}  £{cost[i]:,.0f}")

i700 = np.where(total <= CAPACITY)[0][-1]
i1000 = np.where(total <= 1000)[0][-1]
i05 = thresholds.index(0.50)
print(f"(i)   capacity 700 -> threshold {thresholds[i700]}, recall {recall[i700]:.2f}, "
      f"precision {precision[i700]:.2f}")
print(f"(ii)  at 0.5: recall {recall[i05]:.2f} (colleague {recall_c:.2f}), "
      f"FPR {fpr[i05]:.2f} (colleague {fpr_c:.2f})")
print(f"      random error of recall with 400 defects = "
      f"{math.sqrt(recall[i05] * (1 - recall[i05]) / DEFECTS):.3f}")
print(f"(iii) cost at {thresholds[i700]} = £{cost[i700]:,.0f}; at {thresholds[i1000]} = "
      f"£{cost[i1000]:,.0f}; saving = £{cost[i700] - cost[i1000]:,.0f}")
print(f"      no classifier = £{DEFECTS * COST_MISS:,}")
band = defect[3] / (defect[3] + good[3])
print(f"      0.90-0.95 band: {band:.2f} defects per flag, worth £{band * COST_MISS:.0f}")

# (e) Standard error of recall and test-set size
r_test, n_test = recall[i700], 800
se = math.sqrt(r_test * (1 - r_test) / n_test)
z = NormalDist().inv_cdf(0.975)
n_needed = z ** 2 * 0.9 * 0.1 / 0.025 ** 2

# Clustering: 1,600 defects on 200 boards (8 each), the other 2,400 assumed one per board
sizes = np.array([8] * 200 + [1] * 2400)
design_effect = sizes.sum() / (sizes.sum() ** 2 / np.sum(sizes ** 2))

print("\nProblem 3(e)")
print(f"SE of recall ({r_test:.2f}, {n_test} defects) = {se:.3f}")
print(f"defects needed to tell 0.90 from 0.95 = {math.ceil(n_needed)}")
print(f"design effect = {design_effect:.1f} -> about {n_needed * design_effect:,.0f} defects, "
      f"SE about {se * math.sqrt(design_effect):.3f}")

fig, ax = plt.subplots(1, 2, figsize=(11, 4))
ax[0].plot(recall, precision, marker="o")
ax[0].scatter([recall_c], [precision_c], color="r", marker="x", s=80, label="colleague's report")
ax[0].set_xlabel("recall")
ax[0].set_ylabel("precision")
ax[0].set_title("Precision and recall on the real shift")
ax[0].legend()
ax[1].plot(total, cost, marker="o")
ax[1].axvline(CAPACITY, color="r", ls="--", label="capacity 700")
ax[1].axvline(1000, color="orange", ls=":", label="capacity 1,000")
ax[1].set_xscale("log")
ax[1].set_xlabel("flags per shift (log scale)")
ax[1].set_ylabel("cost per shift (£)")
ax[1].set_title("Cost against number of flags")
ax[1].legend()
plt.tight_layout()
plt.savefig(OUT / "p3_threshold_analysis.png", dpi=150)
