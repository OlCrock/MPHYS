import numpy as np
import pandas as pd
from concurrent.futures import ProcessPoolExecutor
from scipy.optimize import minimize
from scipy.special import ndtr, ndtri


def gaussian_pdf(m, mu, sigma, m_min, m_max):
    norm = ndtr((m_max - mu) / sigma) - ndtr((m_min - mu) / sigma)
    return np.exp(-0.5 * ((m - mu) / sigma) ** 2) / (
        sigma * np.sqrt(2 * np.pi) * norm
    )


def exponential_pdf(m, slope_scaled, m_min, m_max):
    slope = slope_scaled / 100
    width = m_max - m_min

    if abs(slope) < 1e-12:
        return np.ones_like(np.asarray(m), dtype=float) / width

    norm = -np.expm1(-slope * width)
    return slope * np.exp(-slope * (np.asarray(m) - m_min)) / norm


def toy_pdf(m, params, m_min, m_max):
    (mu_D, sigma_D, ratio_D, fraction_D,
     mu_Ds, sigma_Ds, ratio_Ds, fraction_Ds,
     slope_scaled, f_total, r) = params

    signal_D = (
        fraction_D * gaussian_pdf(m, mu_D, sigma_D, m_min, m_max)
        + (1 - fraction_D) * gaussian_pdf(
            m, mu_D, sigma_D * ratio_D, m_min, m_max
        )
    )

    signal_Ds = (
        fraction_Ds * gaussian_pdf(m, mu_Ds, sigma_Ds, m_min, m_max)
        + (1 - fraction_Ds) * gaussian_pdf(
            m, mu_Ds, sigma_Ds * ratio_Ds, m_min, m_max
        )
    )

    background = exponential_pdf(m, slope_scaled, m_min, m_max)

    return (
        f_total * r * signal_D
        + f_total * (1 - r) * signal_Ds
        + (1 - f_total) * background
    )


def generate_toy_data(params, N, m_min, m_max, rng):
    (mu_D, sigma_D, ratio_D, fraction_D,
     mu_Ds, sigma_Ds, ratio_Ds, fraction_Ds,
     slope_scaled, f_total, r) = params

    probabilities = [
        f_total * r * fraction_D,
        f_total * r * (1 - fraction_D),
        f_total * (1 - r) * fraction_Ds,
        f_total * (1 - r) * (1 - fraction_Ds),
        1 - f_total
    ]

    counts = rng.multinomial(N, probabilities)

    def sample_gaussian(mu, sigma, size):
        lower = ndtr((m_min - mu) / sigma)
        upper = ndtr((m_max - mu) / sigma)
        u = rng.uniform(lower, upper, size)
        return mu + sigma * ndtri(u)

    D_narrow = sample_gaussian(mu_D, sigma_D, counts[0])
    D_wide = sample_gaussian(mu_D, sigma_D * ratio_D, counts[1])
    Ds_narrow = sample_gaussian(mu_Ds, sigma_Ds, counts[2])
    Ds_wide = sample_gaussian(mu_Ds, sigma_Ds * ratio_Ds, counts[3])

    slope = slope_scaled / 100
    u = rng.uniform(0, 1, counts[4])

    if abs(slope) < 1e-12:
        background = m_min + u * (m_max - m_min)
    else:
        background = m_min - np.log1p(
            u * np.expm1(-slope * (m_max - m_min))
        ) / slope

    toy_mass = np.concatenate([
        D_narrow, D_wide, Ds_narrow, Ds_wide, background
    ])
    rng.shuffle(toy_mass)
    return toy_mass


def calculate_hessian(func, params, steps):
    n = len(params)
    H = np.zeros((n, n))
    f0 = func(params)

    for i in range(n):
        p_plus = params.copy()
        p_minus = params.copy()
        p_plus[i] += steps[i]
        p_minus[i] -= steps[i]
        H[i, i] = (
            func(p_plus) - 2 * f0 + func(p_minus)
        ) / steps[i] ** 2

        for j in range(i + 1, n):
            pp = params.copy()
            pm = params.copy()
            mp = params.copy()
            mm = params.copy()

            pp[i] += steps[i]
            pp[j] += steps[j]
            pm[i] += steps[i]
            pm[j] -= steps[j]
            mp[i] -= steps[i]
            mp[j] += steps[j]
            mm[i] -= steps[i]
            mm[j] -= steps[j]

            H[i, j] = (
                func(pp) - func(pm) - func(mp) + func(mm)
            ) / (4 * steps[i] * steps[j])
            H[j, i] = H[i, j]

    return H


def run_one_toy(i, true_params, N, m_min, m_max, bounds, steps):
    rng = np.random.default_rng(42 + i)
    lower, upper = np.array(bounds).T

    toy_mass = generate_toy_data(true_params, N, m_min, m_max, rng)

    def toy_nll(params):
        values = toy_pdf(toy_mass, params, m_min, m_max)
        if not np.all(np.isfinite(values)) or np.any(values <= 0):
            return np.inf
        return -np.sum(np.log(values))

    toy_result = minimize(
        toy_nll,
        true_params.copy(),
        method="L-BFGS-B",
        bounds=bounds,
        options={"maxiter": 3000, "ftol": 1e-12}
    )

    if not toy_result.success:
        return None

    fitted = toy_result.x

    if np.any(fitted - steps <= lower) or np.any(fitted + steps >= upper):
        return None

    H = calculate_hessian(toy_nll, fitted, steps)

    if not np.all(np.isfinite(H)):
        return None

    if not np.all(np.linalg.eigvalsh(H) > 0):
        return None

    covariance = np.linalg.inv(H)
    errors = np.sqrt(np.diag(covariance))

    bias_D = fitted[0] - true_params[0]
    bias_Ds = fitted[4] - true_params[4]

    return {
        "mass_bias_D": bias_D,
        "mass_bias_Ds": bias_Ds,
        "pull_D": bias_D / errors[0],
        "pull_Ds": bias_Ds / errors[4]
    }


def run_toy_study(result, mass, m_min, m_max, bounds, steps,
                  n_toys=1000, n_workers=8):
    true_params = result.x.copy()
    N = len(mass)

    print("Running", n_toys, "toys using", n_workers, "workers")
    print("Events per toy:", N)

    with ProcessPoolExecutor(max_workers=n_workers) as executor:
        results = list(executor.map(
            run_one_toy,
            range(n_toys),
            [true_params] * n_toys,
            [N] * n_toys,
            [m_min] * n_toys,
            [m_max] * n_toys,
            [bounds] * n_toys,
            [steps] * n_toys
        ))

    successful_results = [item for item in results if item is not None]
    toy_results = pd.DataFrame(successful_results, columns=[
        "mass_bias_D", "mass_bias_Ds", "pull_D", "pull_Ds"
    ])
    toy_results.to_csv("toy_results.csv", index=False)

    print("Successful toys:", len(toy_results))
    print("Failed toys:", n_toys - len(toy_results))
    print("Saved results to toy_results.csv")

    if len(toy_results) >= 2:
        for name, bias, pull in [
            ("D+", "mass_bias_D", "pull_D"),
            ("Ds+", "mass_bias_Ds", "pull_Ds")
        ]:
            print("\n" + name + " results:")
            print("Mean mass bias:", toy_results[bias].mean())
            print("Mass bias error:", toy_results[bias].std(ddof=1) / np.sqrt(len(toy_results)))
            print("Mean pull:", toy_results[pull].mean())
            print("Pull width:", toy_results[pull].std(ddof=1))

    return toy_results


# Call this from your existing fitting script after the double-Gaussian fit.
# run_toy_study(result, mass, 1820.0, 2020.0, bounds, steps,
#               n_toys=1000, n_workers=8)
