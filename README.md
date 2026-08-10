# Monte Carlo Integration in High Dimension

Numerical comparison of integration methods in $\mathbb{R}^d$, with a focus on variance reduction and high-dimensional asymptotics.

---

## Overview

Classical quadrature methods (Riemann sums, `nquad`) suffer from the **curse of dimensionality**: achieving precision $\varepsilon$ requires $O(\varepsilon^{-d})$ function evaluations, making them computationally infeasible for $d \geq 5$.

This project implements and compares several approaches to compute

$$I(f) = \int_{[0,1]^d} f(x)\, dx$$

and demonstrates that Monte Carlo methods break this curse, achieving $O(\varepsilon^{-2})$ cost independent of $d$.

---

## Methods

### Part 1 — Riemann Sums (curse of dimensionality)

A regular grid on $[0,1]^d$ with $n$ points per axis gives $n^d$ evaluations. For a $K$-Lipschitz function:

$$|S_n - I(f)| \leq \frac{K\sqrt{d}}{n} \xrightarrow{n \to \infty} 0$$

Reaching precision $\varepsilon$ requires $n^d = O(\varepsilon^{-d})$ evaluations — exponential in $d$.

**Benchmark on $f_1(x) = \left(1 + \frac{1}{d}\sum x_i^4 + \left(\frac{1}{d}\sum x_i\right)^4\right)^{-1}$, with $n = 100$:**

| $d$ | Result | Time |
|-----|--------|------|
| 1 | 0.7980 | 0.000s |
| 2 | 0.7976 | 0.001s |
| 3 | 0.7972 | 0.094s |
| 4 | 0.7970 | 10.2s |
| 5+ | — | intractable |

---

### Part 2 — Standard Monte Carlo

Draw $X_1, \ldots, X_n \overset{\text{i.i.d.}}{\sim} \mathcal{U}([0,1]^d)$ and estimate:

$$M_n(f) = \frac{1}{n} \sum_{k=1}^n f(X_k) \xrightarrow{\text{a.s.}} I(f)$$

By the CLT, $\sqrt{n}(M_n(f) - I(f)) \to \mathcal{N}(0, \sigma_f^2)$, giving a 95% confidence interval of width $O(n^{-1/2})$ — **independent of $d$**.

**Benchmark on $f_1$, with $n = 10\,000$:**

| $d$ | Estimate | 95% CI | Time |
|-----|----------|--------|------|
| 1 | 0.7967 | [0.7925, 0.8010] | 0.001s |
| 10 | 0.7909 | [0.7893, 0.7924] | 0.002s |
| 100 | 0.7918 | [0.7913, 0.7922] | 0.016s |
| 1000 | 0.7922 | [0.7920, 0.7923] | 0.172s |

---

### Part 3 — Variance Reduction via Control Variates

Using $f_2(x) = \frac{1}{d}\sum_i x_i$ as a control variate (with known mean $I(f_2) = \frac{1}{2}$ and variance $\frac{1}{12d}$), the corrected estimator is:

$$\tilde{M}_n = M_n(f_1) + \hat\lambda_n \left(M_n(f_2) - \tfrac{1}{2}\right)$$

where $\hat\lambda_n = 12d\left(M_n(f_1)M_n(f_2) - M_n(f_1 f_2)\right) \xrightarrow{\text{a.s.}} \lambda^* = -\frac{\text{Cov}(f_1, f_2)}{\text{Var}(f_2)}$.

The resulting variance $\text{Var}(f_1 + \lambda^* f_2)$ is strictly smaller than $\text{Var}(f_1)$, with a consistent estimator $\tilde{V}_n = M_n(f_1^2) - M_n(f_1)^2 - \hat\lambda_n^2 / (12d)$.

**CI width ratio (standard MC / control variates), $n = 10\,000$:**

| $d$ | Standard MC CI | Control Variate CI | Width ratio |
|-----|----------------|--------------------|-------------|
| 1 | [0.7902, 0.7988] | [0.7936, 0.7965] | ×2.97 |
| 10 | [0.7917, 0.7947] | [0.7917, 0.7927] | ×2.85 |
| 1000 | [0.7920, 0.7923] | [0.7920, 0.7921] | ×2.91 |

**The control variate consistently reduces the CI width by a factor of ~3, uniformly across all dimensions.**

A variant (`S5`) pre-estimates $\lambda^*$ on 100 pilot points, yielding comparable precision with potential speed gains when $I(f_1)$ is estimated repeatedly.

---

### Part 4 — Gaussian Approximation in High Dimension

By the multivariate CLT applied to $(U_i, U_i^4)$:

$$\sqrt{d}\left(\frac{1}{d}\sum U_i - \frac{1}{2},\; \frac{1}{d}\sum U_i^4 - \frac{1}{5}\right) \xrightarrow{d\to\infty} \mathcal{N}(0, \Sigma), \quad \Sigma = \begin{pmatrix} \frac{1}{12} & \frac{1}{15} \\ \frac{1}{15} & \frac{16}{225} \end{pmatrix}$$

This yields a closed-form approximation $\tilde{I}(f_1)$ that avoids all $d$-dimensional sampling. A Taylor expansion gives:

$$\tilde{I}(f_1) = \frac{80}{101} + \frac{c_1}{d} + o(1/d) \approx 0.79208 + \frac{0.000397}{d}$$

**Comparison for large $d$, $n = 10\,000$:**

| $d$ | Standard MC | Gaussian approx. (MC) | Numerical integration |
|-----|-------------|-----------------------|-----------------------|
| 100 | 0.79183 | 0.79161 | 0.79208 |
| 1000 | 0.79218 | 0.79201 | 0.79208 |

The Gaussian approximation matches the direct Monte Carlo estimate to 4 significant figures for $d \geq 100$ and is validated independently by 2D numerical quadrature.

---

## Key Takeaways

| Method | Cost to reach precision $\varepsilon$ | Scales with $d$? |
|--------|---------------------------------------|-----------------|
| Riemann sums | $O(\varepsilon^{-d})$ | ✗ exponential |
| Standard Monte Carlo | $O(\varepsilon^{-2})$ | ✓ none |
| Control variates | $O(\varepsilon^{-2} / \rho^2)$ | ✓ none |
| Gaussian approx. | $O(1)$ (large $d$ only) | ✓ improves with $d$ |

---

## Setup

```bash
pip install numpy scipy
jupyter notebook monte_carlo.ipynb
```

**Dependencies:** Python 3.8+, NumPy, SciPy

---

## Structure

```
.
├── monte_carlo.ipynb    # full notebook with proofs and code
└── README.md
```

---

*Project developed at École Polytechnique (X2025).*
