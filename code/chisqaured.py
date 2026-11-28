import numpy as np
import h5py
import matplotlib.pyplot as plt
from scipy.stats import skew, kurtosis

file = "optimised/output/variances.h5"

f_varr = np.loadtxt("f_values_varr.txt").flatten()

R = 8
mean_count = (2048**3 / 100**3) * (4/3) * np.pi * R**3

overdensities = {}

with h5py.File(file, "r") as f:

    radii = f["radii"][:]
    radius_index = np.argmin(abs(radii - R))

    redshifts = f["redshift"][:]
    snapshots = [f"snap" + str(int(s)).zfill(3) for s in f["snapshots"][:]]

    for key in snapshots:
        counts = f["counts"][key][:, radius_index]
        delta = counts / mean_count - 1
        overdensities[key] = delta

if len(f_varr) != len(snapshots):
    raise ValueError("Number of f values does not match number of snapshots")


# Initial distribution

delta_0 = overdensities["snap000"]
sigma_0_sq = np.var(delta_0)


# Construct theoretical distributions

theoretical_distributions = {}

for i, snapshot in enumerate(snapshots):

    if np.isnan(f_varr[i]):
        continue

    delta_theory = delta_0 + f_varr[i] * (delta_0**2 - sigma_0_sq)

    theoretical_distributions[redshifts[i]] = delta_theory


# Common histogram bins

all_delta = np.concatenate(
    list(overdensities.values()) +
    list(theoretical_distributions.values())
)

bins = np.linspace(all_delta.min(), all_delta.max(), 60)
bin_width = bins[1] - bins[0]
bin_centres = (bins[:-1] + bins[1:]) / 2


# Calculate statistical moments

simulation_variance = []
theory_variance = []

simulation_skewness = []
theory_skewness = []

simulation_kurtosis = []
theory_kurtosis = []

valid_redshifts = []

print("\nStatistical moments:")

for i, snapshot in enumerate(snapshots):

    z = redshifts[i]

    if z not in theoretical_distributions:
        continue

    observed = overdensities[snapshot]
    theory = theoretical_distributions[z]

    valid_redshifts.append(z)

    sim_var = np.var(observed)
    theory_var = np.var(theory)

    sim_skew = skew(observed)
    theory_skew = skew(theory)

    sim_kurt = kurtosis(observed)
    theory_kurt = kurtosis(theory)

    simulation_variance.append(sim_var)
    theory_variance.append(theory_var)

    simulation_skewness.append(sim_skew)
    theory_skewness.append(theory_skew)

    simulation_kurtosis.append(sim_kurt)
    theory_kurtosis.append(theory_kurt)

    print(f"\nz = {z:.4f}")
    print("                 Simulation       Theory")
    print(f"Variance:        {sim_var:12.6f}   {theory_var:12.6f}")
    print(f"Skewness:        {sim_skew:12.6f}   {theory_skew:12.6f}")
    print(f"Excess kurtosis: {sim_kurt:12.6f}   {theory_kurt:12.6f}")


# Compare probability distributions

print("\nSquared errors:")

squared_errors = []

for i, z in enumerate(valid_redshifts):

    snapshot = snapshots[list(redshifts).index(z)]

    observed, _ = np.histogram(
        overdensities[snapshot],
        bins=bins,
        density=True
    )

    theory, _ = np.histogram(
        theoretical_distributions[z],
        bins=bins,
        density=True
    )

    squared_error = np.sum((observed - theory)**2) * bin_width

    squared_errors.append(squared_error)

    print(f"z = {z:.4f}: squared error = {squared_error:.8f}")


# Plot example distribution

z_plot = redshifts[snapshots.index("snap101")]

observed, _ = np.histogram(
    overdensities["snap101"],
    bins=bins,
    density=True
)

theory, _ = np.histogram(
    theoretical_distributions[z_plot],
    bins=bins,
    density=True
)

plt.figure(figsize=(9, 6))

plt.step(bin_centres, observed, where="mid", label="Simulation")
plt.step(bin_centres, theory, where="mid", label="Quadratic model")

plt.xlabel(r"$\delta$")
plt.ylabel("Probability density")
plt.title(f"Overdensity distribution: z = {z_plot:.3f}")
plt.legend()
plt.tight_layout()
plt.show()


# Filter redshifts to z < 3

valid_redshifts = np.array(valid_redshifts)

mask = valid_redshifts < 3

plot_redshifts = valid_redshifts[mask]

plot_simulation_variance = np.array(simulation_variance)[mask]
plot_theory_variance = np.array(theory_variance)[mask]

plot_simulation_skewness = np.array(simulation_skewness)[mask]
plot_theory_skewness = np.array(theory_skewness)[mask]

plot_simulation_kurtosis = np.array(simulation_kurtosis)[mask]
plot_theory_kurtosis = np.array(theory_kurtosis)[mask]

plot_squared_errors = np.array(squared_errors)[mask]


# Plot evolution of statistical moments

fig, axes = plt.subplots(3, 1, figsize=(9, 12), sharex=True)

axes[0].scatter(plot_redshifts, plot_simulation_variance, label="Simulation")
axes[0].scatter(plot_redshifts, plot_theory_variance, label="Quadratic model")
axes[0].set_ylabel("Variance")
axes[0].legend()

axes[1].scatter(plot_redshifts, plot_simulation_skewness, label="Simulation")
axes[1].scatter(plot_redshifts, plot_theory_skewness, label="Quadratic model")
axes[1].set_ylabel("Skewness")
axes[1].legend()

axes[2].scatter(plot_redshifts, plot_simulation_kurtosis, label="Simulation")
axes[2].scatter(plot_redshifts, plot_theory_kurtosis, label="Quadratic model")
axes[2].set_ylabel("Excess kurtosis")
axes[2].set_xlabel("Redshift")
axes[2].legend()

for ax in axes:
    ax.invert_xaxis()
    ax.grid(alpha=0.3)

plt.tight_layout()
plt.show()


# Plot squared error evolution

plt.figure(figsize=(9, 6))

plt.scatter(plot_redshifts, plot_squared_errors)

plt.xlabel("Redshift")
plt.ylabel("Integrated squared error")
plt.title("Quadratic model PDF comparison")
plt.gca().invert_xaxis()
plt.grid(alpha=0.3)

plt.tight_layout()
plt.show()

