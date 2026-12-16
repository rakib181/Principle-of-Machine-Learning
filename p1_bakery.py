# CMT311 Problem 1: Bakery sourdough
from pathlib import Path
from statistics import NormalDist

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

OUT = Path(__file__).resolve().parent.parent / "results"
OUT.mkdir(exist_ok=True)

COST, PRICE = 1.10, 3.00
c_over, c_under = COST, PRICE - COST
mu, sigma = 85, 12
N = NormalDist()

sold = np.array([88, 78, 76, 69, 82, 77, 83, 68, 74, 73])
sold_out = np.array([1, 1, 0, 0, 0, 0, 1, 0, 0, 0], dtype=bool)


# (c) Expected cost of sending q loaves when demand ~ N(85, 12^2)
def expected_cost(q):
    z = (q - mu) / sigma
    short = sigma * (N.pdf(z) - z * (1 - N.cdf(z)))   # E[(D - q)+]
    spare = (q - mu) + short                          # E[(q - D)+]
    return c_over * spare + c_under * short


ratio = c_under / (c_under + c_over)
z_star = N.inv_cdf(ratio)
q_star = mu + z_star * sigma

print("Problem 1(c)")
print(f"critical ratio = {ratio:.3f}, z = {z_star:.3f}, q* = {q_star:.2f}")
print(f"expected cost: q* = £{expected_cost(q_star):.2f}, q = 85 = £{expected_cost(85):.2f}")
print(f"saving = £{expected_cost(85) - expected_cost(q_star):.2f} per shop per day")


# (d) Constant model fitted three ways
def pinball(y, theta, tau=ratio):
    r = y - theta
    return np.sum(np.maximum(tau * r, (tau - 1) * r))


def best_theta(loss, lo=60, hi=100):
    grid = np.arange(lo, hi, 0.01)
    return grid[np.argmin([loss(t) for t in grid])]


fit_i = best_theta(lambda t: np.sum((sold - t) ** 2))
fit_ii = best_theta(lambda t: pinball(sold, t))
fit_iii = best_theta(lambda t: pinball(sold[~sold_out], t))

print("\nProblem 1(d)")
print(f"(i)   squared error        : {fit_i:.1f}")
print(f"(ii)  pinball, all 10 days : {fit_ii:.1f}")
print(f"(iii) pinball, not sold out: {fit_iii:.1f}")

# If true demand were recorded: sold-out days could be anywhere above their sales
demand_low = sold.astype(float)
demand_high = sold.astype(float)
demand_high[sold_out] = 1000
print(f"fit (ii) with true demand lies between "
      f"{best_theta(lambda t: pinball(demand_low, t), hi=1000):.0f} and "
      f"{best_theta(lambda t: pinball(demand_high, t), hi=1000):.0f}")

# Figures
q = np.linspace(60, 115, 300)
plt.figure(figsize=(7, 4))
plt.plot(q, [expected_cost(x) for x in q])
plt.axvline(q_star, ls="--", c="g", label=f"best q = {q_star:.1f}")
plt.axvline(85, ls=":", c="r", label="q = 85 (mean)")
plt.xlabel("loaves sent, q")
plt.ylabel("expected cost (£ per day)")
plt.title("Problem 1(c): expected cost of sending q loaves")
plt.legend()
plt.tight_layout()
plt.savefig(OUT / "p1c_expected_cost.png", dpi=150)

th = np.linspace(60, 95, 400)
plt.figure(figsize=(7, 4))
plt.plot(th, [pinball(sold, t) / 10 for t in th], label="(ii) pinball, all 10 days")
plt.plot(th, [pinball(sold[~sold_out], t) / 7 for t in th], label="(iii) pinball, not sold out")
plt.axvline(fit_i, ls=":", c="grey", label=f"(i) mean = {fit_i:.1f}")
plt.xlabel("constant prediction (loaves)")
plt.ylabel("average loss")
plt.title("Problem 1(d): loss of each constant prediction")
plt.legend()
plt.tight_layout()
plt.savefig(OUT / "p1d_constant_fits.png", dpi=150)
