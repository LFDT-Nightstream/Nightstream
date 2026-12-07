import itertools
import math

YS = range(-10, 11)


def agrees(p, q):
    return all(p(y) == q(y) for y in YS)


def fold_defect(f, w0, w1):
    return lambda y: f(w0 + (y - 1) * w1) - f(w0)


square = lambda w: w * w
boolean = lambda w: w * w - w
z11 = lambda y: y * (y - 1)
z01 = lambda y: y - 1

point = (1, 0)
assert point[1] * (point[0] - 1) == 0 and all(y * (y - 1) == 0 for y in point)
coeffs = (point[0], point[1] - point[0], 1 - point[1])
ws = (0, 1, 0)
defect = square(sum(c * w for c, w in zip(coeffs, ws))) - sum(c * square(w) for c, w in zip(coeffs, ws))
assert coeffs == (1, -1, 1) and defect == 2
print(f"ERR-PGL-001 Definition 9 at k = 2: every generator vanishes at {point}, (L0, L1, L2) = {coeffs}, f = w^2, w = {ws}: Theorem 1 polynomial = {defect}")

honest = fold_defect(boolean, 2, 1)
assert boolean(1) == 0 and honest(0) == -2 and honest(1) == 0
print("ERR-PGL-002 printed Fig. 2 incomplete: f = w^2 - w, w0 = 2, w1 = 1, f(w1) = 0, defect = (y-1)(y+2) = -2 at y = 0, so Y1(Y1-1) does not divide it")

cheat = fold_defect(boolean, 0, -1)
assert boolean(-1) == 2 and agrees(cheat, z11)
print("ERR-PGL-002 printed Fig. 2 unsound: f = w^2 - w, w0 = 0, w1 = -1, f(w1) = 2, defect = Z_11, K_11 = 1")

assert agrees(honest, lambda y: z11(y) + 2 * z01(y))
print("ERR-PGL-002 reversed with Z_01 kept is complete: the honest defect (y-1)(y+2) = Z_11 + 2 Z_01")

cheat = fold_defect(boolean, 2, -1)
assert agrees(cheat, lambda y: z11(y) - 4 * z01(y))
print("ERR-PGL-003 reversed with Z_01 kept is unsound: f = w^2 - w, w0 = 2, w1 = -1, f(w1) = 2, defect = Z_11 - 4 Z_01")

grid = list(itertools.product(range(-4, 5), repeat=2))
assert all((a - 1) * (b - 1) == a * (b - 1) - (b - 1) for a, b in grid)
print("ERR-PGL-003 at y0 = 1: (y_i - 1)(y_j - 1) = Z_ij(1, y) - Z_0j(1, y) and y_j - 1 = Z_0j(1, y), so every degree <= d polynomial vanishing at (1, ..., 1) is a valid correction")

b, digits = 5, [2, 1]
w = sum(d * b ** j for j, d in enumerate(digits))
e = square(w)
weighted = sum(b ** j * square(d) for j, d in enumerate(digits))
p_at_d = e - weighted
assert weighted != e + p_at_d and weighted == e - p_at_d
print(f"ERR-PGL-004 Boot D check: f = w^2, b = 5, w = 7: e = {e}, sum b^j e_j = {weighted}, P(D) = {p_at_d}; printed '+' fails, '-' holds")

lam, n_ring = 128, 32
b_c = 2 ** (lam // n_ring) - 1
lo, hi = -math.ceil(b_c / 2) + 1, math.ceil(b_c / 2)
assert (b_c, lo, hi, n_ring * b_c) == (15, -7, 8, 480) and n_ring * math.log2(hi - lo + 1) == lam
assert n_ring * max(abs(lo), abs(hi)) == 256 and n_ring * (hi - lo) == 480
print(f"ERR-PGL-005 B_C = 2^(lambda/N) - 1 = {b_c}, C = {{{lo}..{hi}}}^{n_ring}, |C| = 2^{lam}, T = N*B_C = {n_ring * b_c}; l1 of a challenge <= 256, of a difference <= 480")

gp, kp = 10, 2
b_paper = math.ceil(math.sqrt(gp - 1))
reach = lambda b, k: [sum(d * b ** j for j, d in enumerate(ds)) for ds in itertools.product(range(-(b - 1), b), repeat=k)]
assert b_paper == 3 and gp not in reach(b_paper, kp) and max(reach(b_paper, kp)) == 8
b_fixed = math.ceil((gp + 1) ** (1 / kp))
assert all(w in reach(b_fixed, kp) for w in range(-gp, gp + 1))
print(f"ERR-PGL-011 Theorem 3 base: gamma' = {gp}, k' = {kp}: b = ceil((gamma'-1)^(1/k')) = {b_paper} reaches only +-{max(reach(b_paper, kp))}; b = ceil((gamma'+1)^(1/k')) = {b_fixed} reaches every |w| <= {gp}")

folds, t_bound = 64, 480
print(f"random y0 instead of Cyclo's trick: norm factor up to T per fold, T^{folds} = 2^{folds * math.log2(t_bound):.0f}; with Cyclo's trick 64 * (2T + 1) = 2^{math.log2(folds * (2 * t_bound + 1)):.1f}")
