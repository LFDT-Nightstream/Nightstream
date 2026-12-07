import random

import sympy as sp

random.seed(1317)


def make_f(m):
    def f(w):
        return [w[0] * w[1] - w[2], w[0] ** 2 + 3 * w[0], w[1] * w[2] + w[0]][:m]
    return f


f = make_f(3)


def gens(Y, orientation):
    k = len(Y)
    out = [Y[j] * (Y[j] - 1) for j in range(k)]
    if orientation == "paper_def9":
        out += [Y[j + 1] * (Y[j] - 1) for j in range(k - 1)]
    else:
        out += [Y[j] * (Y[j + 1] - 1) for j in range(k - 1)]
    return out


def rand_vec():
    return [random.randint(-50, 50) for _ in range(3)]


def lemma4_coeffs(Y):
    Yext = list(Y) + [sp.Integer(1)]
    return [Yext[0]] + [Yext[j] - Yext[j - 1] for j in range(1, len(Y) + 1)]


def combine(L, ws):
    return [sum(L[j] * ws[j][c] for j in range(len(ws))) for c in range(3)]


print("Theorem 1, Groebner reduction over QQ, f: QQ^3 -> QQ^3 of degree 2, random witnesses")
for k in (2, 3, 4):
    Y = sp.symbols(f"Y0:{k}")
    L = lemma4_coeffs(Y)
    for o in ("paper_def9", "reversed"):
        G = sp.groebner(gens(Y, o), *Y, order="grevlex")
        trials = []
        for _ in range(5):
            ws = [rand_vec() for _ in range(k + 1)]
            lhs = f(combine(L, ws))
            rhs = [sum(L[j] * f(ws[j])[c] for j in range(k + 1)) for c in range(3)]
            rems = [G.reduce(sp.expand(lhs[c] - rhs[c]))[1] for c in range(3)]
            trials.append(all(r == 0 for r in rems))
        print(f"  k={k} {o:10s} H in I for {sum(trials)}/5 random instances")

print()
print("Prop. 1: reduced Groebner basis of each ideal (grevlex, Y_{k-1} > ... > Y_0)")
for k in (2, 3, 4):
    Y = sp.symbols(f"Y0:{k}")
    order_vars = list(reversed(Y))
    paper_G = {sp.expand(Y[i] * Y[j] - Y[i]) for i in range(k) for j in range(i + 1)}
    rev_G = {sp.expand(Y[i] * Y[j] - Y[i]) for i in range(k) for j in range(i, k)}
    for o, claimed in (("paper_def9", paper_G), ("reversed", rev_G)):
        G = sp.groebner(gens(Y, o), *order_vars, order="grevlex")
        print(f"  k={k} {o:10s} reduced basis == {{Y_iY_j - Y_i : {'j<=i' if o == 'paper_def9' else 'i<=j'}}}: {set(map(sp.expand, G.exprs)) == claimed}")
