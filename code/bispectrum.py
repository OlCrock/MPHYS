
import h5py
import numpy as np
import matplotlib.pyplot as plt

# ---- load simulation data ----
file = h5py.File("optimised/output/variances.h5", "r")

z = file["redshift"][:]
radii = file["radii"][:]
snaps = file["snapshots"][:]
variance = file["variance"][:]

# pick radius closest to 8
i = np.argmin(np.abs(radii - 8.0))

# ---- initial Gaussian variance from z = 99 ----
initial_index = np.argmin(np.abs(z - 99.0))
sigma_g2 = variance[initial_index, i]

# ---- calculate f at each snapshot ----
f_from_variance = []
f_from_skew = []

for k in range(len(snaps)):

    # overdensity from particle counts
    counts = file[f"counts/snap{int(snaps[k]):03d}"][:, i]
    delta = counts / counts.mean() - 1
    skew = np.mean(delta**3)

    # evolved variance
    var = variance[k, i]

    # f from variance
    f_sq = (var - sigma_g2) / (2 * sigma_g2**2)

    if f_sq >= 0:
        f_from_variance.append(np.sqrt(f_sq))
    else:
        f_from_variance.append(np.nan)

    # f from skewness
    roots = np.roots([
        8 * sigma_g2**3,
        0,
        6 * sigma_g2**2,
        -skew
    ])

    real_roots = roots[np.abs(roots.imag) < 1e-9].real
    f_from_skew.append(real_roots[0])

f_from_variance = np.array(f_from_variance)
f_from_skew = np.array(f_from_skew)

# ---- save results ----
np.savetxt("f_values_varr.txt", f_from_variance)
np.savetxt("f_values_skew.txt", f_from_skew)

# ---- plot ratio ----
keep = z < 3

plt.scatter(
    z[keep],
    np.abs(f_from_skew[keep]) / f_from_variance[keep],
    s=10,
    label="Ratio of fNL"
)

plt.xlabel("Redshift (z)")
plt.ylabel("|f_skew| / |f_variance|")
plt.legend()
plt.show()

file.close()

