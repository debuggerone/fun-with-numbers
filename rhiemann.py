

# Let's demonstrate several "historically plausible" ways from Euler/Riemann's era
# to approximate the Riemann zeta function ζ(s), and compare their convergence.
#
# Methods:
# 1) Dirichlet series (Euler): ζ(s) = Σ n^{-s}, Re(s) > 1
# 2) Euler product (Euler): ζ(s) = ∏ (1 - p^{-s})^{-1}, Re(s) > 1
# 3) Alternating Dirichlet eta (Dirichlet): η(s) = Σ (-1)^{n-1} n^{-s}, Re(s) > 0, and ζ(s) = η(s)/(1 - 2^{1-s})
# 4) Euler-Maclaurin acceleration (Euler): accelerate the tail of Σ n^{-s}
#
# We'll compute at s = 2 (where ζ(2) = π^2/6 is known since Euler) and compare errors.
# Then, as a bonus, evaluate at s = 0.5 + 14i using the alternating series (converges for Re(s)>0).

import cmath
import math
import mpmath as mp
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from caas_jupyter_tools import display_dataframe_to_user

mp.mp.dps = 80  # high precision arithmetic

# True value at s=2
s_real = 2
zeta_true_s2 = (math.pi**2) / 6.0

# Utility: sieve for primes up to N
def primes_upto(n):
    sieve = bytearray(b"\x01") * (n+1)
    sieve[:2] = b"\x00\x00"
    for p in range(2, int(n**0.5)+1):
        if sieve[p]:
            step = p
            start = p*p
            sieve[start:n+1:step] = b"\x00" * (((n - start)//step) + 1)
    return [i for i in range(2, n+1) if sieve[i]]

# 1) Dirichlet series partial sum
def zeta_dirichlet(s, N):
    s = complex(s)
    return sum((n ** (-s)) for n in range(1, N+1))

# 2) Euler product over primes ≤ P
def zeta_euler_product(s, Pmax):
    s = complex(s)
    plist = primes_upto(Pmax)
    prod = 1+0j
    for p in plist:
        prod *= 1.0 / (1.0 - (p ** (-s)))
    return prod

# 3) Alternating Dirichlet eta
def eta_alternating(s, N):
    s = complex(s)
    return sum(((-1)**(n-1)) * (n ** (-s)) for n in range(1, N+1))

def zeta_via_eta(s, N):
    s = complex(s)
    eta = eta_alternating(s, N)
    denom = 1.0 - (2.0 ** (1.0 - s))
    return eta / denom

# 4) Euler-Maclaurin for f(x)=x^{-s}
#   Sum_{n=1}^{∞} n^{-s} = Sum_{n=1}^{N-1} n^{-s} + ∫_{N-1}^{∞} x^{-s} dx
#                          + 1/2 f(N-1) + Σ_{k>=1} B_{2k}/(2k)! * f^{(2k-1)}(N-1)
# We'll implement a simple, low-order version using B2, B4, B6.
B2 = 1/6
B4 = -1/30
B6 = 1/42

def euler_maclaurin_zeta(s, N, order=2):
    # order: number of Bernoulli correction *pairs*: 1 -> use B2 only, 2 -> B2 & B4, 3 -> B2 & B4 & B6
    s = complex(s)
    # main partial sum up to N-1
    partial = sum((n ** (-s)) for n in range(1, N))
    x = N-1
    # integral tail ∫_x^∞ t^{-s} dt = x^{1-s}/(s-1) for Re(s) > 1
    tail = (x ** (1 - s)) / (s - 1)
    # f(x) = x^{-s}
    def f(x): return x**(-s)
    # derivatives: f'(x) = -s x^{-s-1}, f''' etc.
    # We'll need odd derivatives at x: f'(x), f^{(3)}(x), f^{(5)}(x)
    # General pattern: f^{(n)}(x) = (-1)^n * s(s+1)...(s+n-1) * x^{-s-n}
    def f_deriv(n, x):
        coef = 1
        for k in range(n):
            coef *= (s + k)
        return ((-1)**n) * coef * (x ** (-s - n))
    correction = 0
    # 1/2 f(x)
    correction += 0.5 * f(x)
    if order >= 1:
        correction += (B2 / math.factorial(2)) * f_deriv(1, x)
    if order >= 2:
        correction += (B4 / math.factorial(4)) * f_deriv(3, x)
    if order >= 3:
        correction += (B6 / math.factorial(6)) * f_deriv(5, x)
    return partial + tail + correction

# Compare methods at s=2
Ns = [5, 10, 20, 50, 100, 200, 500]
Pmax_list = [5, 10, 20, 50, 100, 200, 500]
rows = []
for N, Pmax in zip(Ns, Pmax_list):
    z_dir = zeta_dirichlet(s_real, N)
    z_eta = zeta_via_eta(s_real, N)
    z_em1 = euler_maclaurin_zeta(s_real, N, order=1)  # B2
    z_em2 = euler_maclaurin_zeta(s_real, N, order=2)  # B2 + B4
    z_em3 = euler_maclaurin_zeta(s_real, N, order=3)  # B2 + B4 + B6
    z_euler_prod = zeta_euler_product(s_real, Pmax)
    rows.append({
        "N (terms/primes)": N,
        "Dirichlet sum": z_dir,
        "Dirichlet error": abs(z_dir - zeta_true_s2),
        "Euler product": z_euler_prod.real,  # real for s=2
        "Euler product error": abs(z_euler_prod - zeta_true_s2),
        "Eta-based": z_eta.real,
        "Eta error": abs(z_eta - zeta_true_s2),
        "Euler-Maclaurin (B2)": z_em1.real,
        "EM(B2) error": abs(z_em1 - zeta_true_s2),
        "Euler-Maclaurin (B2,B4)": z_em2.real,
        "EM(B2,B4) error": abs(z_em2 - zeta_true_s2),
        "Euler-Maclaurin (B2,B4,B6)": z_em3.real,
        "EM(B2,B4,B6) error": abs(z_em3 - zeta_true_s2),
    })

df = pd.DataFrame(rows)
display_dataframe_to_user("Zeta(s=2) — Historical Methods Comparison", df)

# Plot error vs N for a few methods
plt.figure()
plt.loglog(df["N (terms/primes)"], df["Dirichlet error"], marker='o', label="Dirichlet sum")
plt.loglog(df["N (terms/primes)"], df["Eta error"], marker='o', label="Alternating (eta)")
plt.loglog(df["N (terms/primes)"], df["EM(B2) error"], marker='o', label="Euler-Maclaurin B2")
plt.loglog(df["N (terms/primes)"], df["EM(B2,B4,B6) error"], marker='o', label="Euler-Maclaurin B2,B4,B6")
plt.xlabel("N (terms)")
plt.ylabel("Absolute error at s=2")
plt.legend()
plt.title("Convergence of historical ζ(2) approximations")
plt.show()

# Bonus: evaluate ζ(0.5 + 14i) via alternating series for a few N
s_complex = 0.5 + 14j
Ns_complex = [50, 100, 200, 500, 1000, 2000]
vals = []
for N in Ns_complex:
    z_alt = zeta_via_eta(s_complex, N)
    vals.append({"N (terms)": N, "Re ζ(0.5+14i)": z_alt.real, "Im ζ(0.5+14i)": z_alt.imag})

df_complex = pd.DataFrame(vals)
display_dataframe_to_user("ζ(0.5 + 14i) via alternating series (historically plausible)", df_complex)

# Plot magnitude convergence for the complex point
plt.figure()
mags = [abs(zeta_via_eta(s_complex, N)) for N in Ns_complex]
plt.loglog(Ns_complex, mags, marker='o')
plt.xlabel("N (terms)")
plt.ylabel("|ζ(0.5+14i)| via alternating series")
plt.title("Magnitude vs terms (alternating series)")
plt.show()
