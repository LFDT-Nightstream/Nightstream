"""Price coefficient-bounded SIS on constant witness polynomials with the pinned lattice estimator.

Run with the same Sage environment and PYTHONPATH as msis_estimates.py. The optional support
sizes select how many independent columns to use. The estimator optimizes blocksize for each.
The JSON on stdout gives modeled operations at 99% success. The estimator omits peak memory.
"""
import argparse
import json

from sage.all import oo
from sage.version import version

from estimator import SIS
from msis_estimates import ESTIMATOR_COMMIT, LEAN, MODELS


def estimate(supports):
    chain = {key: int(value) for key, value in LEAN["msis"]["chain"].items()}
    rows = chain["kappa"] * chain["N"]
    width = chain["m"]
    params = SIS.Parameters(n=rows, q=chain["q"], m=width, length_bound=chain["beta"], norm=oo)
    results = []
    for support in supports:
        if not rows < support <= width:
            raise ValueError(f"support must be between {rows + 1} and {width}")
        for name, model in MODELS.items():
            options = {} if model is None else {"red_cost_model": model}
            cost = SIS.lattice(params, zeta=width-support, success_probability=0.99, **options)
            row = {"support": support, "model": name}
            if cost["rop"] == oo:
                row["log2_operations"] = None
            else:
                row.update(log2_operations=round(float(cost["rop"].log2()), 2),
                           blocksize=int(cost["beta"]), sieve_dimension=int(cost["eta"]))
            results.append(row)
    return {"estimator_commit": ESTIMATOR_COMMIT, "sage": version, "scalar_rows": rows,
            "independent_columns": width, "modulus": chain["q"], "inclusive_bound": chain["beta"],
            "target_success": 0.99, "results": results}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("supports", type=int, nargs="*", default=[3072, 3815, 4096, 4864, 5120, 5376, 6144, 8192])
    print(json.dumps(estimate(parser.parse_args().supports), indent=2))
