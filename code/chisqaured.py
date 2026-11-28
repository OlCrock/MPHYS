import numpy as np
import h5py
import matplotlib.pyplot as plt
from scipy.stats import gaussian_kde

file = "optimised/output/variances.h5"

f_skew = np.loadtxt("f_values_skew.txt")
f_varr = np.loadtxt("f_values_varr.txt")

R = 8
mean_count = (2048**3 / 100**3) * (4/3) * np.pi * R**3

overdensities = {}

with h5py.File(file, "r") as f:

    radii = f["radii"][:]
    radius_index = np.argmin(abs(radii - R))

    snapshots = [f"snap{int(s):03d}" for s in f["snapshots"][:]]

    for key in snapshots:
        counts = f["counts"][key][:, radius_index]
        delta = counts / mean_count - 1
        overdensities[key] = delta

all_delta = np.concatenate(list(overdensities.values()))
x = np.linspace(all_delta.min(), all_delta.max(), 500)

theoretical_distributions = {}

delta_0 = overdensities["snap000"]
sigma_0_sq = np.var(delta_0)

f_varr = np.asarray(f_varr).flatten()

for i, snapshot in enumerate(snapshots):

    if np.isnan(f_varr[i]):
        continue

    delta_theory = delta_0 + f_varr[i] * (delta_0**2 - sigma_0_sq)

    theory_kde = gaussian_kde(delta_theory, bw_method=0.01)

    theoretical_distributions[snapshot] = theory_kde(x)


# Calculate and print squared errors

print("\nSquared errors:")

for snapshot in sorted(
    theoretical_distributions,
    key=lambda s: int(s.replace("snap", ""))
):

    theory = theoretical_distributions[snapshot]

    observed = gaussian_kde(
        overdensities[snapshot],
        bw_method=0.01
    )(x)

    squared_error = np.sum((observed - theory)**2)

    print(f"{snapshot}: squared error = {squared_error:.8f}")


# Plot example distributions

snapshot = "snap101"

observed = gaussian_kde(overdensities[snapshot],bw_method=0.3)(x)

theory = theoretical_distributions[snapshot]

plt.figure(figsize=(9, 6))
plt.plot(x, observed, label="Simulation")
plt.plot(x, theory, label="Quadratic model")
plt.xlabel(r"$\delta$")
plt.ylabel("Probability density")
plt.title(f"Overdensity distribution: {snapshot}")
plt.legend()
plt.show()