"""msis_estimates.py -- Module-SIS security from the lattice estimator, written to msis_estimates.json.

DR-012 and DR-022 size kappa from these numbers. They come from malb/lattice-estimator itself, not from a
model of it, so this script needs Sage and the estimator and does not run in CI.
`v1_security.py` (standard library) reads the JSON and asserts what DR-022 claims from it.

Run, with the estimator at commit 3e48ef421ec256afddb3e7d2249a77eab6e9ba12 (SuperNeo's pin):

    PYTHONPATH=<lattice-estimator checkout> <Sage's python> paper/checks/msis_estimates.py

Each instance is MSIS_inf with bound beta_inf on kappa N rows and m N columns over F_q, estimated
as SIS in the l2 norm with the bound beta_inf sqrt(mN) over the whole width. For a fixed matrix the Euclidean ball contains the coefficient box.
We pass only the expanded dimensions, so the estimator prices ordinary SIS with independent
columns. The resulting algorithm prices
do not establish a hardness lower bound for the structured key. SuperNeo,
Cyclo, SuperNeo and the paper's Table 5 count MSIS this way. The estimator's own l_inf attack
(norm oo) did not finish SuperNeo's 2^30-column instance in 4.5 hours, so it is not used.

Each estimate is under three reduction cost models: the estimator's default (MATZOV, classical), ADPS16
classical (0.292 b) and ADPS16 quantum (0.265 b, SuperNeo's choice). "bits" is log2 of the
cheapest attack's rop.

The calibration instances are SuperNeo's Appendix B.2 (it reports about 129 bits) and the six rows
of the paper's Table 5, with log2 B_MSIS as the l2 bound, N = 32 and the width of Table 3. The
instances "v1, …" are v1's (DR-030, DR-033 item 5), read from Lean's `vectors/params/v1.json`
through `msis_cost.v1_estimator_instances`, all at v1's key of 2^19 ring elements: the largest
bound, the chain's, by rank, and the fold's, the binding route's and a run's first node's bounds
at κ = 16 and v1's rank, κ = 17.
"""
import json
import sys
from math import log2
from pathlib import Path

from sage.all import sqrt
from sage.version import version

from estimator import SIS
from estimator.reduction import ADPS16
from msis_cost import LEAN, v1_estimator_instances

ESTIMATOR_COMMIT = "3e48ef421ec256afddb3e7d2249a77eab6e9ba12"
OUT = Path(__file__).with_name("msis_estimates.json")
GOLDILOCKS = 2**64 - 2**32 + 1
MODELS = {"default": None, "adps16_classical": ADPS16(), "adps16_quantum": ADPS16(mode="quantum")}


def cheapest(params, model):
    kw = {} if model is None else {"red_cost_model": model}
    costs = SIS.estimate(params, quiet=True, **kw)
    best = min(costs.values(), key=lambda c: float(c["rop"]))
    return {"bits": round(float(log2(float(best["rop"]))), 2), "beta": int(best["beta"]),
            "d": int(best["d"])}


def estimate(name, rows, q, columns, beta_inf=None, l2_bound=None):
    out = {"name": name, "rows": rows, "log2_q": round(log2(q), 4), "columns": columns}
    if beta_inf is not None:
        out["beta_inf"] = beta_inf
    bound = l2_bound if l2_bound is not None else beta_inf * sqrt(columns)
    params = SIS.Parameters(n=rows, q=q, m=columns, length_bound=bound, norm=2)
    out["l2"] = {m: cheapest(params, model) for m, model in MODELS.items()}
    print(name, {m: r["bits"] for m, r in out["l2"].items()}, flush=True)
    return out


def main():
    n, q = int(LEAN["msis"]["chain"]["N"]), int(LEAN["msis"]["chain"]["q"])
    instances = []
    instances.append(dict(estimate("SuperNeo Appendix B.2", 18 * 54, GOLDILOCKS, 2**30,
                                   beta_inf=8 * 216 * 2**14), group="calibration",
                          published_bits=129))
    # The paper's Table 5 (lines 790-803): witness GiB, k, log q, kappa, log2 B_MSIS, lambda.
    # Width: Table 3's m = 2^24.4 ring elements of N = 32 for 0.108 GiB, scaled with the size.
    for gib, k, lq, kappa, lb, lam in [
        (0.108, 1, 64, 54, 53.2, 128.4), (0.108, 2, 120, 58, 75.2, 130.1),
        (0.108, 3, 192, 59, 96.5, 128.8), (1.0, 1, 64, 57, 54.5, 129.6),
        (1.0, 2, 128, 56, 76.5, 129.5), (1.0, 3, 200, 58, 97.8, 128.5),
    ]:
        columns = int(2**24.4 * 32 * gib / 0.108)
        row = estimate(f"ProtogaLattice Table 5, {gib} GiB, k = {k}", kappa * 32, 2**lq, columns,
                       l2_bound=2**lb)
        instances.append(dict(row, group="calibration", published_bits=lam, kappa=kappa))
    # v1, from Lean's vectors/params/v1.json: msis_cost.py names and builds these, so its check
    # covers them.
    for name, kappa, beta, width in v1_estimator_instances():
        instances.append(dict(estimate(name, kappa * n, q, width * n, beta_inf=beta),
                              group="v1", kappa=kappa))
    OUT.write_text(json.dumps({"estimator_commit": ESTIMATOR_COMMIT, "sage": version,
                               "instances": instances}, indent=1) + "\n")
    print(f"wrote {OUT}")


if __name__ == "__main__":
    sys.exit(main())
