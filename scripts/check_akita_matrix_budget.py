"""Check Akita (199), (200) and (219) on the output of akita_matrix_prices.rs."""

import argparse
import csv
from collections import Counter, defaultdict
from decimal import Decimal
from fractions import Fraction
from math import ceil, floor
from pathlib import Path

BUDGET = 2**128
ALLOWANCE = 16
SCALE = 336


def read_prices(path):
    views = defaultdict(dict)
    row_headers = defaultdict(set)
    geometry = {}
    with path.open() as source:
        for r in csv.DictReader(source, delimiter="\t"):
            w, i, rank, start = (int(r[k]) for k in ("witness_vars", "index", "rank", "current_rank"))
            key = (w, i)
            row_headers[w].add((r["row_digest"], int(r["tree"]), int(r["view_count"])))
            signature = tuple(r[k] for k in ("role", "modulus", "norm", "bound", "dimension", "width")) + (start,)
            if geometry.setdefault(key, signature) != signature or rank in views[key]:
                raise ValueError(f"inconsistent or duplicate view {key} rank {rank}")
            bits = Decimal(r["bits"])
            if not bits.is_finite() or bits < 0 or r["cost_kind"] not in {"finite", "lower_bound"}:
                raise ValueError(f"unsupported model price for {key}")
            views[key][rank] = (r["cost_kind"], bits)
    if set(row_headers) != {26, 27}:
        raise ValueError("expected the two key30 witness dimensions")
    trees = {}
    for w, headers in row_headers.items():
        if len(headers) != 1:
            raise ValueError(f"inconsistent catalog row W{w}")
        _, trees[w], count = next(iter(headers))
        if trees[w] <= 0 or count <= 0 or {i for (j, i) in views if j == w} != set(range(count)):
            raise ValueError(f"incomplete matrix inventory for W{w}")
    for k, prices in views.items():
        if sorted(prices) != list(range(geometry[k][-1], max(prices) + 1)):
            raise ValueError(f"missing integer trial rank for {k}")
        if geometry[k][0] == "Compression" and set(prices) != {1}:
            raise ValueError(f"compression map {k} must have rank one")
    return views, geometry, trees


def solver_work(budget, overhead, tree):
    return (budget + 2) * tree * (budget + overhead) + overhead


def price_mass(prices):
    return sum(2 ** (SCALE - min(SCALE, floor(p))) for p in prices)


def select_ranks(views, geometry, work):
    groups = defaultdict(list)
    for key, signature in geometry.items():
        groups[signature].append(key)
    choices = {}
    for keys in groups.values():
        trials = views[keys[0]]
        if any(views[k] != trials for k in keys):
            raise ValueError(f"inconsistent estimates for the same matrix geometry: {keys}")
        for rank, (kind, bits) in sorted(trials.items()):
            required = ALLOWANCE * work * len(keys)
            if required <= 2**min(floor(bits), SCALE):
                choices.update((key, rank) for key in keys)
                break
            if kind != "finite" or required <= 2**ceil(bits):
                raise ValueError(f"cannot exclude smaller rank {rank} at precision of this check: {keys}")
        else:
            raise ValueError(f"price range does not reach allocation for {keys}")
    if ALLOWANCE * work * price_mass(views[k][r][1] for k, r in choices.items()) > 2**SCALE:
        raise ValueError("joint allocation needs more than the necessary per-geometry increases")
    return choices


def summarize(label, prices, tree):
    mass = price_mass(prices)
    bound = Fraction(solver_work(BUDGET, BUDGET, tree) * mass, 2**SCALE)
    def fits(bits):
        budget = 2**bits
        return ALLOWANCE * solver_work(budget, budget, tree) * mass <= 2**SCALE
    bits = next(bits for bits in range(SCALE + 1) if not fits(bits)) - 1
    print(f"{label}: {len(prices)} views, scaled mass {mass}, binding term {float(bound):.8g}, "
          f"largest passing power-of-two work budget 2^{bits}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("prices", type=Path)
    parser.add_argument("selection", type=Path)
    args = parser.parse_args()
    views, geometry, trees = read_prices(args.prices)
    tree = max(trees.values())
    choices = select_ranks(views, geometry, solver_work(BUDGET, BUDGET, tree))
    for w in [26, 27, None]:
        keys = sorted(k for k in views if w is None or k[0] == w)
        label = "adaptive" if w is None else f"W{w}"
        k = tree if w is None else trees[w]
        summarize(f"{label} current", [views[i][geometry[i][-1]][1] for i in keys], k)
        summarize(f"{label} selected", [views[i][choices[i]][1] for i in keys], k)
    increases = Counter(choices[k] - geometry[k][-1] for k in views)
    print(f"Rank increases by occurrence: {dict(sorted(increases.items()))}")
    with args.selection.open("w") as output:
        writer = csv.writer(output, delimiter="\t", lineterminator="\n")
        writer.writerow(("witness_vars", "index", "selected_rank"))
        writer.writerows((w, i, rank) for (w, i), rank in sorted(choices.items()))


if __name__ == "__main__":
    main()
