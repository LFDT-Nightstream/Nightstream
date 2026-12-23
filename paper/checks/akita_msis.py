"""Independent 60-digit Module-SIS cost checks for all Akita key30 commitment matrices.

Parses the direct-fresh key30 production and key20 test schedules as well as all four pinned `crates/protogalattice/artifacts/key30_v{27,28,29,30}.aks` schedules
(all six registered rows across all seven levels), extracts every inner, outer, open, and
terminal MSIS instance, computes the Pareto-minimal dominating frontier under SuperNeo's
`Akita.Instance.Below` order (`degree =`, `rows =`, `euclidean =`, `cols <=`, `bound <=`),
and evaluates each instance using `msis_cost.py`'s 60-digit BKZ / core-SVP / MATZOV formulas.

For direct `L2` instances (`collision_l2_sq`), `msis_cost.sis_l2` runs directly at
`B_2 = sqrt(collision_l2_sq)`.

For `Linf` instances (`coeff_linf_bound`) the cost that gates the parameters is `linf`:
`msis_cost.sis_linf` prices the instance in its own norm, with no Euclidean relaxation, as one
BKZ-`beta` run over the whole q-ary lattice whose terminating sieve must output a vector that
stays inside the coefficient box. Two Euclidean relaxations are reported alongside it as
diagnostics:

* `sublattice_l2`: `msis_cost.sis_l2` at `B_2(d) = coeff_linf_bound * sqrt(d)` optimized over the
  active sublattice dimension `d <= m`. This forces the solution's support into `d` coordinates
  and ignores `m` entirely, so it prices a *constrained* problem, is not a lower bound, and reads
  up to 2.4x high.
* `full_width_l2`: `msis_cost.sis_l2` at `B_2 = coeff_linf_bound * sqrt(m)` (the relaxation used
  for DR-011 in `msis_cost.py`). Because every `L_inf` solution of bound `B` is also an `L_2`
  solution of bound `B * sqrt(m)`, this is a valid but loose lower bound: it grants the attacker
  the `l2` budget of all `m` coordinates while `sis_l2` spends it inside a Z-shape slope of
  `d << m` indices, so the vector it prices has `l_inf` norm about `sqrt(m / d)` times the bound
  and is not a valid `L_inf` solution. It reads 1.14x to 1.70x low in block size and is kept only
  as a diagnostic.

Run: `python3 paper/checks/akita_msis.py` (checks against `akita_msis_estimates.json`)
or   `python3 paper/checks/akita_msis.py --write` (regenerates the snapshot).
"""
import argparse
from functools import cache
import json
from decimal import Decimal
from pathlib import Path

import msis_cost

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[1]
OUT = HERE / "akita_msis_estimates.json"
OUT_V2 = HERE / "akita_msis_v2_estimates.json"
Q = int(msis_cost.LEAN["msis"]["chain"]["q"])
LQ = msis_cost.log2(Q)
TERMINAL_REGISTERED_RADIUS_SQ = 61877599001600
TERMINAL_DIRECT_BINDING_SQ = 9668374844

# Akita's `Quantum169BitADPS16` policy target: ML-DSA-65's `SelfTargetMSIS` (FIPS 204, NIST
# category 3) needs BKZ block size 638, 169.07 ADPS16 quantum bits. Setting `LINF_FLOOR_BETA = 639`
# enforces a one-block safety margin (169.34 ADPS16 quantum bits) across all 254 unique instances
# in the v1 `akita_msis_estimates.json` snapshot (75 in `key30`, 138 in `key30_fresh`, and 41 in
# `key20_fresh`) as well as every row of the six `key28`/`key19` schedules in
# `akita_msis_v2_estimates.json`.
POLICY_TARGET_BETA = 638
LINF_FLOOR_BETA = POLICY_TARGET_BETA + 1
L2_FLOOR_QUANTUM = 173.0


def collect_instances_from_docs(docs, *, fresh=False):
    sites = {}
    row_ids = []
    for doc in docs:
        for r in doc["rows"]:
            entries = r["schedule"]["root"]["params"]["groups"]["entries"]
            if fresh:
                (entry,) = entries
                row_id = (entry["profile"]["group"]["num_vars"],)
                site = f"W{row_id[0]}"
            else:
                row_id = tuple(entries[i]["profile"]["group"]["num_vars"] for i in (1, 2))
                site = f"({row_id[0]},{row_id[1]})"
            row_ids.append(row_id)

            def add_mat(tag, m):
                rank = int(m["output_rank"])
                width = int(m["input_width"])
                if "security_route" in m:
                    sr = m["security_route"]
                    if "Linf" in sr:
                        k = sr["Linf"]
                        assert k["modulus_profile"] == "Q64Offset59", (row_id, tag, k)
                        assert k["policy"] == "Quantum169BitADPS16", (row_id, tag, k)
                        key = (int(k["ring_dimension"]), rank, width, False, int(k["coeff_linf_bound"]))
                    else:
                        tk = sr["L2"]["table_key"]
                        assert tk["modulus_profile"] == "Q64Offset59", (row_id, tag, tk)
                        assert tk["policy"] == "Quantum169BitADPS16", (row_id, tag, tk)
                        key = (int(tk["ring_dimension"]), rank, width, True, int(tk["collision_l2_sq"]))
                else:
                    k = m["sis_table_key"]
                    assert k["modulus_profile"] == "Q64Offset59", (row_id, tag, k)
                    assert k["policy"] == "Quantum169BitADPS16", (row_id, tag, k)
                    key = (int(k["ring_dimension"]), rank, width, False, int(k["coeff_linf_bound"]))
                sites.setdefault(key, []).append(f"{site}:{tag}")

            root_p = r["schedule"]["root"]["params"]
            add_mat("root.open", root_p["open_matrix"])
            for gi, e in enumerate(root_p["groups"]["entries"]):
                add_mat(f"root.g{gi}.inner", e["profile"]["inner"]["matrix"])
                add_mat(f"root.g{gi}.outer", e["profile"]["outer"]["matrix"])
            for fi, f in enumerate(r["schedule"]["recursive_folds"]):
                fp = f["params"]
                add_mat(f"L{fi+1}.open", fp["open_matrix"])
                for gi, e in enumerate(fp["groups"]["entries"]):
                    add_mat(f"L{fi+1}.g{gi}.inner", e["profile"]["inner"]["matrix"])
                    add_mat(f"L{fi+1}.g{gi}.outer", e["profile"]["outer"]["matrix"])
            add_mat("terminal.inner", r["schedule"]["terminal"]["inner"]["matrix"])

    for k in sites:
        sites[k] = sorted(sites[k])
    return sites, sorted(row_ids)


def collect_instances(paths, *, fresh=False):
    return collect_instances_from_docs([json.loads(Path(p).read_text()) for p in paths], fresh=fresh)


def below(a, b):
    """SuperNeo `Akita.Instance.Below`: `a` pads/weakens into `b`."""
    return (a[0] == b[0] and a[1] == b[1] and a[3] == b[3]
            and a[2] <= b[2] and a[4] <= b[4])


def pareto_frontier(keys):
    keys = sorted(keys)
    return [x for x in keys if not any(y != x and below(x, y) for y in keys)]


def _bits_from_beta_d(beta, d):
    bits = {model: round(float(c * beta), 2) for model, c in msis_cost.CORE_SVP.items()}
    C = 1 / (1 - 2 ** -msis_cost.MATZOV_A)
    f = max(Decimal(beta) * (Decimal(4) / 3).ln() / (Decimal(beta) / (2 * msis_cost.PI * msis_cost.E)).ln(),
            Decimal(0))
    rop = Decimal(d) ** 3 + C * max(d - beta, 1) * C * 2 ** (msis_cost.MATZOV_A * (beta - f) + msis_cost.MATZOV_B)
    bits["default"] = round(float(msis_cost.log2(rop)), 2)
    return bits


def sis_linf_sublattice(n, m, beta_inf):
    """Smallest BKZ block size over active sublattice dimension `d <= m` at `B_2(d) = beta_inf * sqrt(d)`."""
    log_bi = msis_cost.log2(beta_inf)
    max_d = min(m, 32768)

    def log_delta_at(d):
        lb = log_bi + msis_cost.log2(d) / 2
        if lb >= LQ:
            return None
        return (lb - (Decimal(n) / Decimal(d)) * LQ) / Decimal(d - 1)

    lo, hi = n + 1, max_d
    while hi - lo > 6:
        m1 = lo + (hi - lo) // 3
        m2 = hi - (hi - lo) // 3
        v1, v2 = log_delta_at(m1), log_delta_at(m2)
        if v1 is None:
            hi = m1
        elif v2 is None or v1 >= v2:
            hi = m2
        else:
            lo = m1

    best = None
    for d in range(max(n + 1, lo - 4), min(max_d, hi + 4) + 1):
        ld = log_delta_at(d)
        if ld is None or ld <= 0:
            continue
        target = Decimal(2) ** ld
        beta = msis_cost.block_size(target)
        if beta is None or beta > d:
            continue
        if best is None or beta < best[0] or (beta == best[0] and d < best[1]):
            best = (beta, d)
    assert best is not None, f"no valid sublattice attack found for (n={n}, m={m}, beta_inf={beta_inf})"
    beta, d = best
    return {"beta": beta, "d": d, "bits": _bits_from_beta_d(beta, d)}


@cache
def evaluate_key(key):
    deg, rows, cols, euclidean, bound = key
    n, m = deg * rows, deg * cols
    entry = {
        "degree": deg,
        "rows": rows,
        "cols": cols,
        "scalar_rows": n,
        "scalar_cols": m,
        "euclidean": euclidean,
        "bound": bound,
    }
    if euclidean:
        r = msis_cost.sis_l2(n, Q, m, Decimal(bound).sqrt())
        assert r["applies"], key
        entry["l2"] = {
            "beta": r["beta"],
            "d": r["d"],
            "bits": {k: round(float(v), 2) for k, v in r["bits"].items()},
        }
    else:
        native = msis_cost.sis_linf(n, Q, m, bound)
        assert native["applies"], key
        sub = sis_linf_sublattice(n, m, bound)
        full = msis_cost.sis_l2(n, Q, m, Decimal(bound) * Decimal(m).sqrt())
        assert full["applies"], key
        entry["linf"] = {
            "beta": native["beta"],
            "d": native["d"],
            "bits": {k: round(float(v), 2) for k, v in native["bits"].items()},
        }
        entry["sublattice_l2"] = sub
        entry["full_width_l2"] = {
            "beta": full["beta"],
            "d": full["d"],
            "bits": {k: round(float(v), 2) for k, v in full["bits"].items()},
        }
    return entry


def build_snapshot():
    directory = REPO / "crates/protogalattice/artifacts"
    sites, row_ids = collect_instances([directory / f"key30_v{v}.aks" for v in (27, 28, 29, 30)])
    assert len(row_ids) == len(set(row_ids)) == 6
    all_keys = sorted(sites.keys())
    pareto_keys = pareto_frontier(all_keys)
    for x in all_keys:
        assert any(below(x, p) for p in pareto_keys), x
    for i, a in enumerate(pareto_keys):
        for j, b in enumerate(pareto_keys):
            if i != j:
                assert not below(a, b), (a, b)

    evaluated = []
    for k in all_keys:
        item = dict(evaluate_key(k))
        item["pareto"] = k in pareto_keys
        item["site_count"] = len(sites[k])
        item["sample_sites"] = sites[k][:3]
        evaluated.append(item)

    lean_terminal = {}
    for label, rad_sq in [
        ("registered_comparison_radius_sq", TERMINAL_REGISTERED_RADIUS_SQ),
        ("direct_binding_radius_sq", TERMINAL_DIRECT_BINDING_SQ),
    ]:
        r = msis_cost.sis_l2(64 * 8, Q, 64 * 256, Decimal(rad_sq).sqrt())
        assert r["applies"], label
        lean_terminal[label] = {
            "bound_l2_sq": rad_sq,
            "beta": r["beta"],
            "d": r["d"],
            "bits": {k: round(float(v), 2) for k, v in r["bits"].items()},
        }

    fresh_schedules = {}
    for name, widths in (("key30_fresh", range(16, 31)), ("key20_fresh", range(12, 21))):
        matrices, rows = collect_instances([directory / f"{name}.aks"], fresh=True)
        assert rows == [(w,) for w in widths], (name, rows)
        frontier = pareto_frontier(matrices)
        fresh_schedules[name] = {
            "widths": list(widths),
            "unique_count": len(matrices),
            "pareto_count": len(frontier),
            "instances": [dict(evaluate_key(key), pareto=key in frontier,
                               sites=matrices[key]) for key in sorted(matrices)],
        }

    return {
        "modulus": Q,
        "policy": "Quantum169BitADPS16",
        "rows": [list(r) for r in row_ids],
        "unique_count": len(all_keys),
        "pareto_count": len(pareto_keys),
        "lean_terminal_radii": lean_terminal,
        "instances": evaluated,
        "fresh_schedules": fresh_schedules,
    }


def fresh_lean_catalog(family):
    def declaration(name, instances):
        rows = []
        for x in instances:
            norm = str(x["euclidean"]).lower()
            rows.append(f"  ⟨{x['degree']}, {x['rows']}, {x['cols']}, {norm}, {x['bound']}⟩")
        return f"def {name} : List Instance := [\n" + ",\n".join(rows) + "\n]\n"

    instances = family["instances"]
    frontier = [x for x in instances if x["pareto"]]
    return ("import ProtogaLattice.Implementation.Compression.Akita.Root.Key30Instances\n\n"
            "/-! # Module-SIS parameters of the registered key30 direct-fresh schedules\n\n"
            "Generated from key30_fresh.aks by paper/checks/akita_msis.py. -/\n\n"
            "namespace ProtogaLattice.Exec.IVC.Lane.AkitaFreshInstances\n\n"
            "open AkitaKey30Instances\n\n"
            + declaration("allInstances", instances) + "\n" + declaration("frontier", frontier)
            + "\nend ProtogaLattice.Exec.IVC.Lane.AkitaFreshInstances\n")


def row_minima(evaluated):
    """The gating minima of one set of evaluated instances, plus the two reported relaxations."""
    linf = [x for x in evaluated if not x["euclidean"]]
    euclidean = [x for x in evaluated if x["euclidean"]]
    return {
        "instances": len(evaluated),
        "l2_q": min(x["l2"]["bits"]["adps16_quantum"] for x in euclidean),
        "linf_beta": min(x["linf"]["beta"] for x in linf),
        "linf_q": min(x["linf"]["bits"]["adps16_quantum"] for x in linf),
        "linf_paranoid": min(x["linf"]["bits"]["adps16_paranoid"] for x in linf),
        "linf_default": min(x["linf"]["bits"]["default"] for x in linf),
        "linf_sub_q": min(x["sublattice_l2"]["bits"]["adps16_quantum"] for x in linf),
        "linf_full_q": min(x["full_width_l2"]["bits"]["adps16_quantum"] for x in linf),
        "linf_full_default": min(x["full_width_l2"]["bits"]["default"] for x in linf),
    }


def floors_met(m):
    """The two gating floors: the registered `L2` radii, and the coefficient-`L_inf` block size."""
    return m["l2_q"] >= L2_FLOOR_QUANTUM and m["linf_beta"] >= LINF_FLOOR_BETA


def check_floors(snap):
    m = row_minima(snap["instances"])
    assert floors_met(m), m
    assert m["l2_q"] >= 173.0, m["l2_q"]
    assert m["linf_sub_q"] >= 177.0, m["linf_sub_q"]
    assert m["linf_full_q"] >= 107.0, m["linf_full_q"]
    assert m["linf_full_default"] >= 144.0, m["linf_full_default"]
    for name, family in snap["fresh_schedules"].items():
        fresh = row_minima(family["instances"])
        assert floors_met(fresh), (name, fresh)
    return m


PROTO_V2_KEY28 = {
    "key28 recursive": ["key28_v27.aks", "key28_v28.aks"],
    "key28 direct": ["key28_direct_v27.aks", "key28_direct_v28.aks"],
    "key19 recursive": ["key19.aks"],
    "key19 direct": ["key19_direct.aks"],
}


def row_floors(path):
    """Evaluate `row_minima` for each row of one schedule file, keyed by `(key, W, V)`."""
    doc = json.loads(Path(path).read_text())
    out = {}
    for row in doc["rows"]:
        entries = row["schedule"]["root"]["params"]["groups"]["entries"]
        row_id = tuple(e["profile"]["group"]["num_vars"] for e in entries)
        single = dict(doc, rows=[row])
        sites, _ = collect_instances_from_docs([single])
        ev = [evaluate_key(k) for k in sorted(sites)]
        out[row_id] = row_minima(ev)
    return out


PROTO_V2_FLOORS = {
    "key28 recursive": dict(l2_q=173.0, linf_beta=647, linf_sub_q=177.0, linf_full_q=106.0, linf_full_default=142.5),
    "key28 direct": dict(l2_q=173.0, linf_beta=650, linf_sub_q=177.0, linf_full_q=106.0, linf_full_default=142.5),
    "key19 recursive": dict(l2_q=173.0, linf_beta=650, linf_sub_q=179.0, linf_full_q=112.0, linf_full_default=149.0),
    "key19 direct": dict(l2_q=173.0, linf_beta=639, linf_sub_q=179.0, linf_full_q=113.5, linf_full_default=150.5),
}


def build_v2_snapshot():
    directory = REPO / "crates/protogalattice/artifacts"
    families = {}
    for name, files in PROTO_V2_KEY28.items():
        rows = []
        for f in files:
            for row_id, m in sorted(row_floors(directory / f).items()):
                rows.append({"file": f, "row": list(row_id), "minima": m})
        families[name] = rows
    return {
        "modulus": Q,
        "policy": "Quantum169BitADPS16",
        "floors": PROTO_V2_FLOORS,
        "families": families,
    }


def check_v2_floors(snap):
    for name, rows in snap["families"].items():
        floors = PROTO_V2_FLOORS[name]
        assert rows, f"no rows for {name}"
        for entry in rows:
            m = entry["minima"]
            assert floors_met(m), (name, entry)
            assert m["l2_q"] >= floors["l2_q"], (name, entry)
            assert m["linf_beta"] >= floors["linf_beta"], (name, entry)
            assert m["linf_sub_q"] >= floors["linf_sub_q"], (name, entry)
            assert m["linf_full_q"] >= floors["linf_full_q"], (name, entry)
            assert m["linf_full_default"] >= floors["linf_full_default"], (name, entry)


def proto_v2(*, write=False):
    """Check gating floors and snapshot parity on every row of the stock key28 and key19 schedules."""
    snap = build_v2_snapshot()
    check_v2_floors(snap)
    payload = json.dumps(snap, indent=2) + "\n"
    if write:
        OUT_V2.write_text(payload)
        print(f"wrote {OUT_V2}")
    else:
        recorded = OUT_V2.read_text()
        assert recorded == payload, "akita_msis_v2_estimates.json differs from live v2 schedules; run with --proto-v2 --write"
    for name, rows in snap["families"].items():
        for entry in rows:
            m = entry["minima"]
            print(
                f"PASS {name} {entry['file']} row {tuple(entry['row'])}: {m['instances']} instances, "
                f"L2 q {m['l2_q']:.2f}, Linf beta {m['linf_beta']} "
                f"(q {m['linf_q']:.2f} / default {m['linf_default']:.2f}) | "
                f"diag sub_q {m['linf_sub_q']:.2f}, "
                f"full_q {m['linf_full_q']:.2f} / default {m['linf_full_default']:.2f}"
            )
    return 0


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--write", action="store_true", help="Write akita_msis_estimates.json (or akita_msis_v2_estimates.json with --proto-v2)")
    ap.add_argument("--proto-v2", action="store_true", help="Check gating floors and snapshot on key28 and key19 schedules")
    args = ap.parse_args()
    if args.proto_v2:
        return proto_v2(write=args.write)

    snap = build_snapshot()
    minima = check_floors(snap)
    payload = json.dumps(snap, indent=2) + "\n"
    catalog = REPO / "formal/ProtogaLattice/Implementation/Compression/Akita/Fresh/Instances.lean"
    lean = fresh_lean_catalog(snap["fresh_schedules"]["key30_fresh"])
    if args.write:
        assert catalog.read_text() == lean, "refusing to modify Akita/Fresh/Instances.lean"
        OUT.write_text(payload)
        print(f"wrote {OUT}")
    else:
        assert catalog.read_text() == lean, "fresh Lean instance catalog differs from the registered rows"
        recorded = OUT.read_text()
        assert recorded == payload, "akita_msis_estimates.json differs from live key30 schedules; run with --write"

    for name, family in snap["fresh_schedules"].items():
        linf = [x for x in family["instances"] if not x["euclidean"]]
        for route, model in (("linf", "adps16_quantum"), ("sublattice_l2", "adps16_quantum"),
                             ("full_width_l2", "adps16_quantum"), ("full_width_l2", "default")):
            weakest = min(linf, key=lambda x: x[route]["bits"][model])
            print(f"{name} {route} {model} minimum: {weakest[route]['bits'][model]} bits at {weakest['sites'][0]}")
    pareto = [x for x in snap["instances"] if x["pareto"]]
    print(f"akita_msis: {snap['unique_count']} unique MSIS instances ({snap['pareto_count']} Pareto-dominating) "
          f"across {len(snap['rows'])} key30 rows match {OUT.name}")
    print(f"  L2 min ADPS16 quantum:            {minima['l2_q']:.2f} bits "
          f"(Lean terminal radius: {snap['lean_terminal_radii']['registered_comparison_radius_sq']['bits']['adps16_quantum']:.2f} bits)")
    print(f"  Linf min block size:              {minima['linf_beta']} "
          f"(ML-DSA-65 SelfTargetMSIS: {POLICY_TARGET_BETA}); {minima['linf_q']:.2f} bits ADPS16 "
          f"quantum, {minima['linf_paranoid']:.2f} paranoid, {minima['linf_default']:.2f} MATZOV")
    print(f"  diagnostic L2 relaxations:        sublattice q {minima['linf_sub_q']:.2f} bits (non-bounding), "
          f"full-width q {minima['linf_full_q']:.2f} bits (loose lower, MATZOV {minima['linf_full_default']:.2f})")
    print(f"  Pareto frontier ({len(pareto)} instances):")
    for x in pareto:
        kind = "L2  " if x["euclidean"] else "Linf"
        if x["euclidean"]:
            b = x["l2"]["bits"]
            extra = f"q={b['adps16_quantum']:6.2f} c={b['adps16_classical']:6.2f} matzov={b['default']:6.2f}"
        else:
            bn = x["linf"]["bits"]
            bs = x["sublattice_l2"]["bits"]
            bf = x["full_width_l2"]["bits"]
            extra = (f"beta={x['linf']['beta']:5d} q={bn['adps16_quantum']:6.2f} "
                     f"matzov={bn['default']:6.2f} | sub_q={bs['adps16_quantum']:6.2f} "
                     f"full_q={bf['adps16_quantum']:6.2f}")
        print(f"    {kind} d={x['degree']:4d} r={x['rows']} cols={x['cols']:5d} bound={x['bound']:14d}  {extra}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
