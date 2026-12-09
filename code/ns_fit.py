import numpy as np
from scipy.optimize import least_squares


def ns_loadings(tau, lam):
    """Nelson-Siegel factor loadings (Diebold-Li notation).
    tau: maturities (array), lam: decay parameter (same time unit)."""
    x = lam * np.asarray(tau, dtype=float)
    # (1 - exp(-x)) / x, using the limit 1 as x -> 0
    h2 = np.where(x > 1e-8, -np.expm1(-x) / np.where(x > 1e-8, x, 1.0), 1.0 - x / 2)
    h3 = h2 - np.exp(-x)
    return np.column_stack([np.ones_like(x), h2, h3])


def ns_yield(tau, beta, lam):
    return ns_loadings(tau, lam) @ beta


def fit_fixed_lambda(tau, y, lam):
    """OLS for beta with lambda fixed (Diebold-Li step 1)."""
    H = ns_loadings(tau, lam)
    beta, *_ = np.linalg.lstsq(H, y, rcond=None)
    ssr = np.sum((y - H @ beta) ** 2)
    return beta, ssr


def fit_grid(tau, y, lam_grid):
    """Profile least squares: grid search over lambda (Nelson-Siegel 1987)."""
    results = [(lam, *fit_fixed_lambda(tau, y, lam)) for lam in lam_grid]
    lam, beta, ssr = min(results, key=lambda r: r[2])
    return beta, lam, ssr


def fit_nonlinear(tau, y, beta0, lam0):
    """Nonlinear least squares for (beta, lambda), lambda > 0."""
    def resid(p):
        return ns_yield(tau, p[:3], p[3]) - y
    res = least_squares(resid, x0=np.r_[beta0, lam0],
                        bounds=([-np.inf] * 3 + [1e-4], [np.inf] * 4))
    return res.x[:3], res.x[3], np.sum(res.fun ** 2)


if __name__ == "__main__":
    rng = np.random.default_rng(0)
    tau = np.array([3, 6, 9, 12, 24, 36, 60, 84, 120], dtype=float)  # months
    true_beta, true_lam = np.array([4.0, -2.0, 3.0]), 0.0609
    y = ns_yield(tau, true_beta, true_lam) + rng.normal(0, 0.02, tau.size)

    b_fix, ssr_fix = fit_fixed_lambda(tau, y, 0.0609)
    b_grid, lam_grid, ssr_grid = fit_grid(tau, y, np.linspace(0.01, 0.3, 300))
    b_nl, lam_nl, ssr_nl = fit_nonlinear(tau, y, b_grid, lam_grid)

    print("fixed  :", np.round(b_fix, 3), "SSR =", round(ssr_fix, 5))
    print("grid   :", np.round(b_grid, 3), "lambda =", round(lam_grid, 4))
    print("nonlin :", np.round(b_nl, 3), "lambda =", round(lam_nl, 4))
