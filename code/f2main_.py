import numpy as np
import matplotlib.pyplot as plt
from scipy.integrate import quad
from scipy.optimize import minimize
from scipy.special import ndtr, ndtri 
import pandas as pd

# 1. Load the LHCb data

def load_data(filename="kkp.bin"):
    raw = np.fromfile(filename, dtype=np.float32)
    events = raw.reshape(-1, 7)
    print("Total number of events:", len(events))
    return events[:, 0]


# 2. Select a mass interval

def select_mass_range(xmass, m_min, m_max):
    mass = xmass[(xmass >= m_min) & (xmass <= m_max)]
    return mass


# 3. Normalised Gaussian PDF over the FIT range

def gaussian_pdf(m, mu, sigma, m_min, m_max):
    norm = ndtr((m_max - mu) / sigma) - ndtr((m_min - mu) / sigma)
    return np.exp(-0.5 * ((m - mu) / sigma) ** 2) / (
        sigma * np.sqrt(2 * np.pi) * norm
    )


# 4. Normalised exponential background PDF
# If statement avoids division by zero

def exponential_pdf(m, lamb, m_min, m_max):
    width = m_max - m_min
    if abs(lamb) < 1e-12:
        return np.ones_like(np.asarray(m), dtype=float) / width 
    norm = -np.expm1(-lamb * width)
    return lamb * np.exp(-lamb * (np.asarray(m) - m_min)) / norm


# 5. Composite PDF: one or two Gaussian peaks + common background

def model_components(m, params, m_min, m_max, n_peaks):
    if n_peaks == 1:
        mu, sigma, slope_scaled, f_signal = params
        fractions = [f_signal, 1 - f_signal]
        signals = [gaussian_pdf(m, mu, sigma, m_min, m_max)]
    elif n_peaks == 2:
        mu_D, sigma_D, mu_Ds, sigma_Ds, slope_scaled, f_total, r = params
        fractions = [f_total * r, f_total * (1 - r), 1 - f_total]
        signals = [
            gaussian_pdf(m, mu_D, sigma_D, m_min, m_max),
            gaussian_pdf(m, mu_Ds, sigma_Ds, m_min, m_max),
        ]

    background = exponential_pdf(m, slope_scaled / 100, m_min, m_max)
    pdf_parts = [f * s for f, s in zip(fractions[:-1], signals)]
    pdf_parts.append(fractions[-1] * background)
    return pdf_parts


def composite_pdf(m, params, m_min, m_max, n_peaks):
    return sum(model_components(m, params, m_min, m_max, n_peaks))


# 6. Negative log-likelihood
# If statement allows different PDF functions to be used for the likelihood calculation to avoid duplication of code

def negative_log_likelihood(params, mass, m_min, m_max, n_peaks,
                            pdf_function=None):

    if pdf_function is None:
        values = composite_pdf(mass, params, m_min, m_max, n_peaks) 
    else:
        values = pdf_function(mass, params)

    if not np.all(np.isfinite(values)) or np.any(values <= 0):
        return np.inf

    return -np.sum(np.log(values))

# Test convergence by varying initial parameter estimates
def check_convergence(func, result, initial, bounds, args=(), n_tests=5):

    rng = np.random.default_rng(42)

    print("\nConvergence tests:")
    print("Original NLL:", result.fun)

    for i in range(n_tests):

        # Randomly vary each initial parameter within its bounds
        new_initial = [
            rng.uniform(lower, upper)
            for lower, upper in bounds
        ]

        test_result = minimize(
            func,
            new_initial,
            args=args,
            method="L-BFGS-B",
            bounds=bounds,
            options={"maxiter": 3000, "ftol": 1e-12}
        )

        print(f"\nTest {i+1}:")
        print("Converged:", test_result.success)
        print(f"NLL difference: {test_result.fun - result.fun:.6f}")
        print("Parameter differences:", test_result.x - result.x)

# 7. Perform maximum likelihood fit

def fit_model(mass, m_min, m_max, n_peaks):
    if n_peaks == 1:
        initial = [1870.0, 5.0, 0.1, 0.5]
        bounds = [(1860, 1880), (1, 20), (0, 5), (0.001, 0.999)]
    else:
        initial = [1869.4, 5.7, 1968.3, 6.0, 0.1, 0.7, 0.4]
        bounds = [
            (1860, 1880), (1, 20),
            (1950, 1990), (1, 20),
            (0, 5), (0.001, 0.999), (0.001, 0.999),
        ]

    result = minimize(
        negative_log_likelihood,
        initial,
        args=(mass, m_min, m_max, n_peaks),
        method="L-BFGS-B",
        bounds=bounds,
        options={"maxiter": 3000, "ftol": 1e-12},
    )
    # Test convergence using alternative initial parameter estimates
    check_convergence(
        negative_log_likelihood,
        result,
        initial,
        bounds,
        args=(mass, m_min, m_max, n_peaks)
    )
    '''
    print("\nMinimisation diagnostics:")
    print("Converged:", result.success)
    print("Message:", result.message)
    print("Iterations:", result.nit)
    print("Final NLL:", result.fun)
    print("Reported gradient:", result.jac)
    '''
    return result

# 8. Calculate numerical Hessian and covariance matrix

def calculate_hessian(func, params, steps):
    n = len(params)
    H = np.zeros((n, n))
    f0 = func(params)
    for i in range(n):
        p_plus, p_minus = params.copy(), params.copy()
        p_plus[i] += steps[i]
        p_minus[i] -= steps[i]
        H[i, i] = (func(p_plus) - 2 * f0 + func(p_minus)) / steps[i] ** 2
        for j in range(i + 1, n):
            pp, pm, mp, mm = (params.copy() for _ in range(4))
            pp[i] += steps[i]; pp[j] += steps[j]
            pm[i] += steps[i]; pm[j] -= steps[j]
            mp[i] -= steps[i]; mp[j] += steps[j]
            mm[i] -= steps[i]; mm[j] -= steps[j]
            H[i, j] = (func(pp) - func(pm) - func(mp) + func(mm)) / (
                4 * steps[i] * steps[j]
            )
            H[j, i] = H[i, j]
    return H

# Check that parameter uncertainties are insensitive to the choice of numerical differentiation step sizes.
def check_hessian_stability(func, params, steps):
    print("\nHessian step-size stability:")

    for label, scale in [("Half", 0.5), ("Original", 1), ("Double", 2)]:
        H_test = calculate_hessian(func, params, steps * scale)

        if np.all(np.linalg.eigvalsh(H_test) > 0):
            test_errors = np.sqrt(np.diag(np.linalg.inv(H_test)))
            print(f"{label}: {test_errors}")
        else:
            print(f"{label}: Hessian not positive definite")


def calculate_errors(result, mass, m_min, m_max, n_peaks):
    steps = np.array([0.02, 0.02, 0.005, 0.002]) if n_peaks == 1 else np.array(
        [0.02, 0.02, 0.02, 0.02, 0.005, 0.002, 0.002]
    )
    func = lambda p: negative_log_likelihood(p, mass, m_min, m_max, n_peaks)
    H = calculate_hessian(func, result.x, steps)
    covariance = np.linalg.inv(H)
    errors = np.sqrt(np.diag(covariance))

    check_hessian_stability(func, result.x, steps) 

    # Calculate the correlation matrix from the covariance matrix
    correlation = covariance / np.outer(errors, errors)

    labels = ["mu", "sigma", "lambda", "f"] if n_peaks == 1 else [
    "mu_D", "sigma_D", "mu_Ds", "sigma_Ds", "lambda", "f_total", "r"]

    print("\nCorrelation matrix:")
    print(" " * 12 + "".join(f"{label:>14}" for label in labels))

    for label, row in zip(labels, correlation):
        print(f"{label:>12}" + "".join(f"{value:14.4f}" for value in row))

    return errors, covariance


# 9. Print the parameters and properly propagated yield errors

def report_results(result, errors, covariance, N, n_peaks):
    p = result.x
    print("\nFit results with statistical uncertainties:")
    if n_peaks == 1:
        mu, sigma, slope_scaled, f = p
        mu_err, sigma_err, slope_err, f_err = errors
        print(f"D+ mass: {mu:.4f} +/- {mu_err:.4f} MeV/c^2")
        print(f"D+ width: {sigma:.4f} +/- {sigma_err:.4f} MeV/c^2")
        print(f"Background slope: {slope_scaled/100:.7f} +/- {slope_err/100:.7f} c^2/MeV")
        print(f"Signal fraction: {f:.5f} +/- {f_err:.5f}")
    else:
        mu_D, sigma_D, mu_Ds, sigma_Ds, slope_scaled, f_total, r = p
        print(f"D+ mass: {mu_D:.4f} +/- {errors[0]:.4f} MeV/c^2")
        print(f"D+ width: {sigma_D:.4f} +/- {errors[1]:.4f} MeV/c^2")
        print(f"Ds+ mass: {mu_Ds:.4f} +/- {errors[2]:.4f} MeV/c^2")
        print(f"Ds+ width: {sigma_Ds:.4f} +/- {errors[3]:.4f} MeV/c^2")
        print(f"Background slope: {slope_scaled/100:.7f} +/- {errors[4]/100:.7f} c^2/MeV")
        print(f"Combined signal fraction: {f_total:.5f} +/- {errors[5]:.5f}")
        print(f"D+ share of signals: {r:.5f} +/- {errors[6]:.5f}")


# 10. Check model normalisation

def check_normalisation(result, m_min, m_max, n_peaks):
    area, integration_error = quad(
        lambda m: composite_pdf(m, result.x, m_min, m_max, n_peaks),
        m_min, m_max,
    )
    print(f"\nPDF normalisation: {area:.10f}")
    return area


# 11. Plot histogram and fitted signal/background components

def plot_fit(mass, result, m_min, m_max, n_peaks, filename):
    m_plot = np.linspace(m_min, m_max, 1500)
    bin_width = 1.0
    scale = len(mass) * bin_width
    parts = model_components(m_plot, result.x, m_min, m_max, n_peaks)
    labels = ([r"$D^+$ Gaussian", "Exponential background"] if n_peaks == 1 else
              [r"$D^+$ Gaussian", r"$D_s^+$ Gaussian", "Exponential background"])
    colours = (["b--", "g--"] if n_peaks == 1 else ["b--", "m--", "g--"])

    plt.figure(figsize=(10, 6))
    plt.hist(mass, bins=np.arange(m_min, m_max + bin_width, bin_width),
             histtype="step", color="black", label="LHCb data")
    for part, label, colour in zip(parts, labels, colours):
        plt.plot(m_plot, scale * part, colour, linewidth=1.5, label=label)
    plt.plot(m_plot, scale * sum(parts), "r-", linewidth=2,
             label="Maximum likelihood fit")
    plt.xlabel(r"Invariant mass (MeV/$c^2$)")
    plt.ylabel(r"Candidates per 1 MeV/$c^2$")
    plt.title("Single-peak fit" if n_peaks == 1 else "Simultaneous two-peak fit")
    plt.legend()
    plt.grid(alpha=0.2)
    plt.tight_layout()
    plt.savefig(filename, dpi=300)
    plt.show()


# 12. Perform the complete fitting analysis for a single or double peak model

def run_analysis(xmass, m_min, m_max, n_peaks, filename):
    print(f"Fitting {n_peaks} peak(s) in {m_min:g}--{m_max:g} MeV/c^2")
    mass = select_mass_range(xmass, m_min, m_max)
    result = fit_model(mass, m_min, m_max, n_peaks)
    errors, covariance = calculate_errors(result, mass, m_min, m_max, n_peaks)
    report_results(result, errors, covariance, len(mass), n_peaks)
    check_normalisation(result, m_min, m_max, n_peaks)
    plot_fit(mass, result, m_min, m_max, n_peaks, filename)
    return result, errors, covariance

# Generate simulated data from the fitted double-Gaussian model

def generate_toy_data(params, N, m_min, m_max, rng):

    (mu_D, sigma_D, ratio_D, fraction_D,
     mu_Ds, sigma_Ds, ratio_Ds, fraction_Ds,
     slope_scaled, f_total, r) = params

    # Probabilities of belonging to each PDF component
    probabilities = [
        f_total * r * fraction_D,
        f_total * r * (1 - fraction_D),
        f_total * (1 - r) * fraction_Ds,
        f_total * (1 - r) * (1 - fraction_Ds),
        1 - f_total
    ]

    # Randomly determine the number of events in each component
    counts = rng.multinomial(N, probabilities)

    # Generate Gaussian events within the fitted mass range
    def sample_gaussian(mu, sigma, size):
        lower = ndtr((m_min - mu) / sigma)
        upper = ndtr((m_max - mu) / sigma)

        u = rng.uniform(lower, upper, size)

        return mu + sigma * ndtri(u)

    # Generate the four Gaussian components
    D_narrow = sample_gaussian(mu_D, sigma_D, counts[0])

    D_wide = sample_gaussian(
        mu_D, sigma_D * ratio_D, counts[1]
    )

    Ds_narrow = sample_gaussian(mu_Ds, sigma_Ds, counts[2])

    Ds_wide = sample_gaussian(
        mu_Ds, sigma_Ds * ratio_Ds, counts[3]
    )

    # Generate exponential background events
    slope = slope_scaled / 100

    u = rng.uniform(0, 1, counts[4])

    if abs(slope) < 1e-12:
        background = m_min + u * (m_max - m_min)
    else:
        background = m_min - np.log1p(
            u * np.expm1(-slope * (m_max - m_min))
        ) / slope

    # Combine all components into one simulated dataset
    toy_mass = np.concatenate([
        D_narrow, D_wide,
        Ds_narrow, Ds_wide,
        background
    ])

    rng.shuffle(toy_mass)

    return toy_mass

# Validate the double-Gaussian fit using toy Monte Carlo experiments
def run_toy_study(result, mass, m_min, m_max,
                  bounds, steps, pdf_function, n_toys=10):

    rng = np.random.default_rng(42)

    true_params = result.x.copy()
    N = len(mass)

    mass_bias_D = []
    mass_bias_Ds = []

    pulls_D = []
    pulls_Ds = []



    failed = 0

    lower, upper = np.array(bounds).T

    print("\nToy Monte Carlo study:")
    print("Number of toys:", n_toys)
    print("Events per toy:", N)

    for i in range(n_toys):

        # Generate a new independent simulated dataset
        toy_mass = generate_toy_data(
            true_params, N, m_min, m_max, rng
        )

        # Define the negative log-likelihood for this toy
        def toy_nll(params):
            return negative_log_likelihood(
                params, toy_mass, m_min, m_max, 2,
                pdf_function=pdf_function
            )

        # Fit the simulated dataset
        toy_result = minimize(
            toy_nll,
            true_params.copy(),
            method="L-BFGS-B",
            bounds=bounds,
            options={"maxiter": 3000, "ftol": 1e-12}
        )

        if not toy_result.success:
            failed += 1
            print(f"Toy {i + 1}: minimisation failed")
            continue

        fitted = toy_result.x

        # Check that Hessian differentiation stays within bounds
        if np.any(fitted - steps <= lower) or np.any(
            fitted + steps >= upper
        ):
            failed += 1
            print(f"Toy {i + 1}: parameter near boundary")
            continue

        # Calculate statistical uncertainties
        H = calculate_hessian(toy_nll, fitted, steps)

        if not np.all(np.isfinite(H)):
            failed += 1
            print(f"Toy {i + 1}: invalid Hessian")
            continue

        if not np.all(np.linalg.eigvalsh(H) > 0):
            failed += 1
            print(f"Toy {i + 1}: Hessian not positive definite")
            continue

        covariance = np.linalg.inv(H)
        errors = np.sqrt(np.diag(covariance))

        # Calculate the differences from generated masses
        bias_D = fitted[0] - true_params[0]
        bias_Ds = fitted[4] - true_params[4]

        mass_bias_D.append(bias_D)
        mass_bias_Ds.append(bias_Ds)

        # Calculate the pulls
        pulls_D.append(bias_D / errors[0])
        pulls_Ds.append(bias_Ds / errors[4])

        print(f"Toy {i + 1}/{n_toys}: completed")

    # Convert results into NumPy arrays
    mass_bias_D = np.array(mass_bias_D)
    mass_bias_Ds = np.array(mass_bias_Ds)

    pulls_D = np.array(pulls_D)
    pulls_Ds = np.array(pulls_Ds)

    toy_results = pd.DataFrame({
        "mass_bias_D": mass_bias_D,
        "mass_bias_Ds": mass_bias_Ds,
        "pull_D": pulls_D,
        "pull_Ds": pulls_Ds
    })

    toy_results.to_csv("toy_results.csv", index=False)

    print("\nToy Monte Carlo results:")
    print("Successful toys:", len(pulls_D))
    print("Failed toys:", failed)

    if len(pulls_D) < 2:
        print("Insufficient successful toys for analysis.")
        return

    # Report mass biases and their statistical uncertainties
    print("\nD+ results:")
    print(f"Mean mass bias: {np.mean(mass_bias_D):.6f}")
    print(f"Mass bias error: "
          f"{np.std(mass_bias_D, ddof=1)/np.sqrt(len(pulls_D)):.6f}")
    print(f"Mean pull: {np.mean(pulls_D):.4f}")
    print(f"Pull width: {np.std(pulls_D, ddof=1):.4f}")

    print("\nDs+ results:")
    print(f"Mean mass bias: {np.mean(mass_bias_Ds):.6f}")
    print(f"Mass bias error: "
          f"{np.std(mass_bias_Ds, ddof=1)/np.sqrt(len(pulls_Ds)):.6f}")
    print(f"Mean pull: {np.mean(pulls_Ds):.4f}")
    print(f"Pull width: {np.std(pulls_Ds, ddof=1):.4f}")

    # Plot the pull distributions
    x = np.linspace(-5, 5, 500)
    normal = np.exp(-0.5 * x**2) / np.sqrt(2 * np.pi)

    for name, pulls in [
        ("Dplus", pulls_D),
        ("Dsplus", pulls_Ds)
    ]:

        plt.figure(figsize=(7, 5))

        plt.hist(
            pulls, bins=15, density=True,
            histtype="step", color="black",
            label="Toy Monte Carlo"
        )

        plt.plot(
            x, normal, color="red",
            label="Standard normal distribution"
        )

        plt.axvline(0, color="grey", linestyle="--")

        plt.xlabel("Mass pull")
        plt.ylabel("Probability density")
        plt.title(f"{name} pull distribution")
        plt.legend()
        plt.tight_layout()
        plt.savefig(f"{name}_pull_distribution.png", dpi=300)
        plt.show()

# 13. Simultaneous double-Gaussian fit for D+ and Ds+ peaks

def fit_double_gaussian_both(xmass, m_min=1820.0, m_max=2020.0,
                             previous_result=None):

    mass = select_mass_range(xmass, m_min, m_max)

    # 1. Double-Gaussian signal PDF
    def double_gaussian_pdf(m, mu, sigma, ratio, fraction):
        narrow = gaussian_pdf(m, mu, sigma, m_min, m_max)
        wide = gaussian_pdf(m, mu, sigma * ratio, m_min, m_max)

        return fraction * narrow + (1 - fraction) * wide

    # 2. Combined model: D+, Ds+ and background
    def double_gaussian_components(m, params):
        (mu_D, sigma_D, ratio_D, fraction_D,
         mu_Ds, sigma_Ds, ratio_Ds, fraction_Ds,
         slope_scaled, f_total, r) = params

        signal_D = double_gaussian_pdf(
            m, mu_D, sigma_D, ratio_D, fraction_D
        )

        signal_Ds = double_gaussian_pdf(
            m, mu_Ds, sigma_Ds, ratio_Ds, fraction_Ds
        )

        background = exponential_pdf(
            m, slope_scaled / 100, m_min, m_max
        )

        return [
            f_total * r * signal_D,
            f_total * (1 - r) * signal_Ds,
            (1 - f_total) * background
        ]
    
    # Construct the total PDF by adding the components together
    def double_gaussian_model(m, params):
        return sum(double_gaussian_components(m, params))

    # Reuse the existing negative log-likelihood
    def nll(params):
        return negative_log_likelihood(
            params, mass, m_min, m_max, 2,
            pdf_function=double_gaussian_model
        )

    # 4. Initial parameters and bounds
    initial = [
        1869.4, 4.0, 2.0, 0.7,   # D+ peak
        1968.3, 4.0, 2.0, 0.7,   # Ds+ peak
        0.1, 0.7, 0.4            # background and signal fractions
    ]

    # Use previous single-Gaussian results as starting values
    if previous_result is not None:
        p = previous_result.x
        initial = [
            p[0], max(1.0, p[1] / 1.3), 2.0, 0.7,
            p[2], max(1.0, p[3] / 1.3), 2.0, 0.7,
            p[4], p[5], p[6]
        ]

    bounds = [
        (1860, 1880),    # D+ mean
        (1, 15),         # D+ narrow sigma
        (1.05, 3),       # D+ width ratio
        (0.05, 0.95),    # D+ narrow fraction

        (1950, 1990),    # Ds+ mean
        (1, 15),         # Ds+ narrow sigma
        (1.05, 3),       # Ds+ width ratio
        (0.05, 0.95),    # Ds+ narrow fraction

        (0, 5),          # background slope * 100
        (0.001, 0.999),  # total signal fraction
        (0.001, 0.999)   # D+ share of total signal
    ]

    # 5. Maximum-likelihood fit
    result = minimize(
        nll,
        initial,
        method="L-BFGS-B",
        bounds=bounds,
        options={"maxiter": 3000, "ftol": 1e-12}
    )
    # Test convergence using alternative initial parameter estimates
    check_convergence(nll, result, initial, bounds)
    p = result.x


    # Calculate statistical uncertainties using the Hessian
    steps = np.array([
        0.02, 0.02, 0.005, 0.002,
        0.02, 0.02, 0.005, 0.002,
        0.005, 0.002, 0.002
    ])

    H = calculate_hessian(nll, p, steps)

    covariance = np.linalg.inv(H)
    errors = np.sqrt(np.diag(covariance))

    # Propagate uncertainties for the wide Gaussian widths
    wide_D_error = np.sqrt(
        p[2]**2 * covariance[1, 1]
        + p[1]**2 * covariance[2, 2]
        + 2 * p[1] * p[2] * covariance[1, 2]
    )

    wide_Ds_error = np.sqrt(
        p[6]**2 * covariance[5, 5]
        + p[5]**2 * covariance[6, 6]
        + 2 * p[5] * p[6] * covariance[5, 6]
    )

    # Check numerical stability of the uncertainty estimates
    check_hessian_stability(nll, result.x, steps)

        # Calculate and print correlation matrix
    correlation = covariance / np.outer(errors, errors)

    labels = [
        "mu_D", "sigma_D", "ratio_D", "frac_D",
        "mu_Ds", "sigma_Ds", "ratio_Ds", "frac_Ds",
        "lambda", "f_total", "r"
    ]

    print("\nCorrelation matrix:")
    print(" " * 12 + "".join(f"{label:>14}" for label in labels))

    for label, row in zip(labels, correlation):
        print(f"{label:>12}" + "".join(f"{value:14.4f}" for value in row))

    # Report minimisation results
    print("\nSimultaneous double-Gaussian fit")
    print("Converged:", result.success)

    if not result.success:
        print("Message:", result.message)

    print("Final NLL:", result.fun)

    # Report D+ fitted parameters and uncertainties
    print("\nD+ parameters:")
    print(f"Mass: {p[0]:.4f} +/- {errors[0]:.4f} MeV/c^2")
    print(f"Narrow width: {p[1]:.4f} +/- {errors[1]:.4f} MeV/c^2")
    print(f"Wide width: {p[1]*p[2]:.4f} +/- {wide_D_error:.4f} MeV/c^2")
    print(f"Width ratio: {p[2]:.4f} +/- {errors[2]:.4f}")
    print(f"Narrow fraction: {p[3]:.4f} +/- {errors[3]:.4f}")

    # Report Ds+ fitted parameters and uncertainties
    print("\nDs+ parameters:")
    print(f"Mass: {p[4]:.4f} +/- {errors[4]:.4f} MeV/c^2")
    print(f"Narrow width: {p[5]:.4f} +/- {errors[5]:.4f} MeV/c^2")
    print(f"Wide width: {p[5]*p[6]:.4f} +/- {wide_Ds_error:.4f} MeV/c^2")
    print(f"Width ratio: {p[6]:.4f} +/- {errors[6]:.4f}")
    print(f"Narrow fraction: {p[7]:.4f} +/- {errors[7]:.4f}")

    # Report background and signal composition
    print("\nBackground and signal fractions:")
    print(f"Background slope: {p[8]/100:.7f} +/- {errors[8]/100:.7f} c^2/MeV")
    print(f"Combined signal fraction: {p[9]:.5f} +/- {errors[9]:.5f}")
    print(f"D+ signal share: {p[10]:.5f} +/- {errors[10]:.5f}")

    # Check PDF normalisation using existing SciPy import
    area, _ = quad(
        lambda m: sum(double_gaussian_components(m, p)),
        m_min, m_max
    )
    print(f"\nPDF normalisation: {area:.10f}")

    # 7. Plot in the same style as the original fit
    m_plot = np.linspace(m_min, m_max, 1500)
    bin_width = 1.0
    scale = len(mass) * bin_width

    parts = double_gaussian_components(m_plot, p)
    total = sum(parts)

    plt.figure(figsize=(10, 6))

    plt.hist(
        mass,
        bins=np.arange(m_min, m_max + bin_width, bin_width),
        histtype="step",
        color="black",
        label="LHCb data"
    )

    labels = [
        r"$D^+$ double Gaussian",
        r"$D_s^+$ double Gaussian",
        "Exponential background"
    ]

    colours = ["b--", "m--", "g--"]

    for part, label, colour in zip(parts, labels, colours):
        plt.plot(
            m_plot, scale * part, colour,
            linewidth=1.5, label=label
        )

    plt.plot(
        m_plot, scale * total,
        "r-", linewidth=2,
        label="Maximum likelihood fit"
    )

    plt.xlabel(r"Invariant mass (MeV/$c^2$)")
    plt.ylabel(r"Candidates per 1 MeV/$c^2$")
    plt.title("Simultaneous double-Gaussian fit")
    plt.legend()
    plt.grid(alpha=0.2)
    plt.tight_layout()

    plt.savefig(
        "Dplus_Ds_double_gaussian_fit.png",
        dpi=300
    )
    plt.show()

    # Perform toy Monte Carlo validation
    run_toy_study(
        result, mass, m_min, m_max,
        bounds, steps, double_gaussian_model,
        n_toys=1000
    )

    return result

# 14. Plot residuals between the data and fitted model

def plot_residuals(mass, result, m_min, m_max, n_peaks, filename,
                   double_gaussian=False):

    # Create the histogram using the same bins as the original fit plot
    bin_width = 1.0
    bin_edges = np.arange(m_min, m_max + bin_width, bin_width)
    counts, edges = np.histogram(mass, bins=bin_edges)

    # Calculate the centre of each bin
    bin_centres = (edges[:-1] + edges[1:]) / 2
    
    # Calculate expected counts from the fitted model
    if double_gaussian:
        p = result.x

        # D+ double Gaussian
        D_signal = (
            p[3] * gaussian_pdf(bin_centres, p[0], p[1], m_min, m_max)
            + (1 - p[3]) * gaussian_pdf(
                bin_centres, p[0], p[1]*p[2], m_min, m_max
            )
        )

        # Ds+ double Gaussian
        Ds_signal = (
            p[7] * gaussian_pdf(bin_centres, p[4], p[5], m_min, m_max)
            + (1 - p[7]) * gaussian_pdf(
                bin_centres, p[4], p[5]*p[6], m_min, m_max
            )
        )

        # Exponential background
        background = exponential_pdf(
            bin_centres, p[8]/100, m_min, m_max
        )

        # Total normalised PDF
        pdf_values = (
            p[9]*p[10]*D_signal
            + p[9]*(1-p[10])*Ds_signal
            + (1-p[9])*background
        )

    else:
        pdf_values = composite_pdf(
            bin_centres, result.x, m_min, m_max, n_peaks
        )

    expected = len(mass) * bin_width * pdf_values

    # Calculate residuals
    residuals = counts - expected

    # Poisson statistical uncertainties on observed counts
    errors = np.sqrt(counts)

    # Plot residuals
    plt.figure(figsize=(10, 5))
    plt.errorbar(
        bin_centres, residuals, yerr=errors,
        fmt="o", markersize=3, color="black",
        capsize=2, label="Residuals"
    )

    plt.axhline(0, color="red", linestyle="--",
                label="Zero residual")

    plt.xlabel(r"Invariant mass (MeV/$c^2$)")
    plt.ylabel("Residual (observed - fitted counts)")
    plt.title("Single-peak residuals" if n_peaks == 1
              else "Simultaneous two-peak residuals")
    plt.legend()
    plt.grid(alpha=0.2)
    plt.tight_layout()
    plt.savefig(filename, dpi=300)
    plt.ylim(-750, 1250)
    plt.show()


def main():
    xmass = load_data("kkp.bin")

    # Part 2: fit the D+ peak
    single_result, single_errors, single_cov = run_analysis(
        xmass, 1820.0, 1920.0, n_peaks=1,
        filename="Dplus_ML_fit.png"
    )

    # Part 3: simultaneous D+ and Ds+ fit
    # Check the file's full mass distribution to confirm the desired fit window.
    double_result, double_errors, double_cov = run_analysis(
        xmass, 1820.0, 2020.0, n_peaks=2,
        filename="Dplus_Ds_simultaneous_fit.png"
    )

    # Part 4: residuals for the simultaneous fit
    plot_residuals(
        select_mass_range(xmass, 1820.0, 2020.0),
        double_result, 1820.0, 2020.0, n_peaks=2,
        filename="Dplus_Ds_residuals.png"
    )

    # Part 5: double-Gaussian fit to both D+ and Ds+ peaks
    double_gaussian_result = fit_double_gaussian_both(
        xmass, 1820.0, 2020.0,
        previous_result=double_result
    ) 

    # Residuals for the double-Gaussian fit
    plot_residuals(
        select_mass_range(xmass, 1820.0, 2020.0),
        double_gaussian_result,
        1820.0, 2020.0,
        n_peaks=2,
        filename="Dplus_Ds_double_gaussian_residuals.png",
        double_gaussian=True
    )
    
if __name__ == "__main__":
    main()
