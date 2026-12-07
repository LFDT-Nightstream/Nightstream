import math

T, B, FOLDS, N = 480, 1, 64, 32
LOG2_M_SMALL = 24.4
WITNESS_GIB_SMALL = 0.108

ROWS = [
    (2, 0.108, 1, 53.2), (2, 0.108, 2, 75.2), (2, 0.108, 3, 96.5),
    (5, 0.108, 1, 53.2), (5, 0.108, 2, 75.2), (5, 0.108, 3, 96.5),
    (2, 1.0, 1, 54.5), (2, 1.0, 2, 76.5), (2, 1.0, 3, 97.8),
    (5, 1.0, 1, 54.5), (5, 1.0, 2, 76.5), (5, 1.0, 3, 97.8),
]


def gamma_prime(k):
    return FOLDS * (2 * k * T + 1) * B


CANDIDATES = {
    "Theorem 2 statement 2(2T)^2k (2g'+B)": lambda k: 2 * (2 * T) ** (2 * k) * (2 * gamma_prime(k) + B),
    "D.4 proof 2 rho B_ext": lambda k: 2 * (2 * T) ** (2 * k) * (k * k + k + 1) * gamma_prime(k),
    "Table 4 (2T)^2k (k^2+k+1) g'": lambda k: (2 * T) ** (2 * k) * (k * k + k + 1) * gamma_prime(k),
}


def residuals():
    out = {}
    for name, bound in CANDIDATES.items():
        out[name] = [
            table - (math.log2(bound(k)) + (LOG2_M_SMALL + math.log2(gib / WITNESS_GIB_SMALL) + math.log2(N)) / 2)
            for _, gib, k, table in ROWS
        ]
    return out


if __name__ == "__main__":
    print(f"assumptions: T = {T}, B = {B}, gamma' = {FOLDS}(2kT+1)B, l_inf bound times sqrt(mN) for l_2, "
          f"m = 2^{LOG2_M_SMALL} at {WITNESS_GIB_SMALL} GiB, m proportional to witness size")
    for name, res in residuals().items():
        print(f"{name:40s} table - predicted, 0.108 GiB rows: {[round(r, 2) for r in res[:6]]}  "
              f"1.0 GiB rows: {[round(r, 2) for r in res[6:]]}")
