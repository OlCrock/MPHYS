import h5py
import numpy as np
import matplotlib.pyplot as plt

# ---- load the simulation data ----
file = h5py.File("optimised/output/variances.h5", "r")
z = file["redshift"][:]
radii = file["radii"][:]
snaps = file["snapshots"][:]
variance = file["variance"][:]

# pick the radius closest to 8
i = np.argmin(np.abs(radii - 8.0))

# ---- initial gaussian variance from linear theory ----
lin = np.loadtxt("linear_sigma.csv", delimiter=",", skiprows=1)
lin_z = lin[lin[:, 1] == 8.0, 0]
lin_sigma = lin[lin[:, 1] == 8.0, 3]

# ---- solve for f at each snapshot ----
f_from_variance = []
f_from_skew = []

for k in range(len(snaps)):
    # initial gaussian variance at this redshift
    sigma_g2 = lin_sigma[np.argmin(np.abs(lin_z - z[k]))] ** 2

    # skewness from the particle counts
    counts = file[f"counts/snap{int(snaps[k]):03d}"][:, i]
    delta = counts / counts.mean() - 1
    skew = np.mean(delta**3)

    # evolved variance from the file
    var = variance[k, i]

    # variance:  var = sigma_g2 + 2 f^2 sigma_g2^2
    f_sq = (var - sigma_g2) / (2 * sigma_g2**2)
    if f_sq > 0:
        f_from_variance.append(np.sqrt(f_sq))
    else:
        f_from_variance.append(np.nan)

    # skewness:  skew = 6 f sigma_g2^2 + 8 f^3 sigma_g2^3  (cubic in f)
    roots = np.roots([8 * sigma_g2**3, 0, 6 * sigma_g2**2, -skew])
    real_root = roots[np.abs(roots.imag) < 1e-9].real[0]
    f_from_skew.append(abs(real_root))

f_from_variance = np.array(f_from_variance)
f_from_skew = np.array(f_from_skew)

# ---- plot (leave out the z ~ 99 point) ----
keep = z < 3

#plt.scatter(z[keep], f_from_variance[keep], s=10, label="One-point f")
plt.scatter(z[keep], f_from_skew[keep]/f_from_variance[keep], s=10, label="Ratio of fNL")
plt.xlabel("Redshift (z)")
plt.ylabel("|fskew|/|fvariance|")
plt.legend()
plt.show()


