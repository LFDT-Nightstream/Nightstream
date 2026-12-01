#!/usr/bin/env python3
"""The Module-SIS matrix views of the Akita schedule files (`SECURITY_MODEL.md`, trust item 7).

    python3 scripts/akita_sis_instances.py
    python3 scripts/akita_sis_instances.py --report
    python3 scripts/akita_sis_instances.py --check
"""

import csv
import json
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SCHEDULES = {name: ROOT / f"crates/ns-compress/artifacts/{name}.aks" for name in ("key20", "key30")}
TABLE = Path(__file__).resolve().parent / "akita_sis_estimates.csv"
LEAN = ROOT / "formal/nightstream-fprime/NightstreamFPrime"
CLAIMS = LEAN / "Claims/AkitaKey30.lean"
INSTANCES = LEAN / "Spec/Compression/Akita/Key30Instances.lean"
Q = 2**64 - 59
# `Claims.Foundations.chain_norm`, at the width of the κ estimate of trust item 2.
MAIN_KEY = (64, 18, 2**22, "inf", 8 * 128 * (2**14 + 64 * 128))
# The classical target of the owner, and the rows of `key30.aks` below it that the owner accepted
# (`SECURITY_MODEL.md`, `MSIS`; `decisions/akita-compression.md`, Open points).
TARGET = 128
ACCEPTED = {(128, 1, 4032, "inf", 15): "124.684", (128, 1, 4128, "inf", 15): "124.392"}
# The instances of `Claims.AkitaKey30.key30_instance_list`.
LEAN_KEY30 = [(32, 1, 128, "inf", 1), (64, 1, 1024, "inf", 1), (64, 2, 77, "inf", 63), (64, 3, 616, "inf", 63),
              (64, 8, 256, "l2", 2**46), (64, 8, 512, "l2", 2**45), (128, 1, 416, "inf", 31), (128, 1, 4128, "inf", 15),
              (128, 1, 11264, "inf", 7), (128, 4, 512, "inf", 126852), (128, 5, 512, "inf", 835380),
              (128, 6, 2048, "inf", 835380), (256, 1, 8192, "inf", 15), (256, 1, 22528, "inf", 7),
              (512, 2, 1024, "inf", 8126340), (512, 2, 2048, "inf", 507780), (512, 3, 2560, "inf", 2080374660),
              (2048, 1, 4096, "inf", 16642998148)]
# The declarations that the report names.
DECLARATIONS = {
    CLAIMS: ["theorem key30_instances", "theorem key30_instance_list", "theorem key30_instances_shared"],
    INSTANCES: ["def views", "def instances", "theorem views_covered", "theorem instances_exact", "def Reduced",
                "theorem reduced", "theorem reduced_key", "theorem shared_setup"],
    LEAN / "Claims/Foundations.lean": ["theorem chain_norm"],
    LEAN / "Spec/RingRelation/PiRLCAlgebra/ChainBinding.lean": ["def chainCollision_to_shortKernel"],
}


def inner(mx):
    route = mx["security_route"]
    if "Linf" in route:
        r = route["Linf"]
        return (r["ring_dimension"], mx["output_rank"], mx["input_width"], "inf", r["coeff_linf_bound"])
    k = route["L2"]["table_key"]
    return (k["ring_dimension"], mx["output_rank"], mx["input_width"], "l2", k["collision_l2_sq"])


def keyed(mx):
    k = mx["sis_table_key"]
    return (k["ring_dimension"], mx["output_rank"], mx["input_width"], "inf", k["coeff_linf_bound"])


def level_views(tag, params):
    out = []
    compressed = params["payload_mode"] == "Compressed"
    for g, e in enumerate(params["groups"]["entries"]):
        p = e["profile"]
        out.append((f"{tag} g{g} A", inner(p["inner"]["matrix"])))
        b = keyed(p["outer"]["matrix"])
        out.append((f"{tag} g{g} B", b))
        # The two compression maps of the pinned Akita code (`akita-params`, `compression.rs`).
        if compressed:
            out.append((f"{tag} g{g} F1", (64, 1, p["outer_slice_count"] * b[1] * b[0], "inf", 1)))
            out.append((f"{tag} g{g} F2", (32, 1, 128, "inf", 1)))
    d = keyed(params["open_matrix"])
    out.append((f"{tag} D", d))
    if compressed:
        out.append((f"{tag} H1", (64, 1, d[1] * d[0], "inf", 1)))
        out.append((f"{tag} H2", (32, 1, 128, "inf", 1)))
    return out


def views(path):
    out = []
    for r, row in enumerate(json.loads(path.read_text(encoding="utf-8"))["rows"]):
        s = row["schedule"]
        out += level_views(f"r{r} L0", s["root"]["params"])
        for i, f in enumerate(s["recursive_folds"], 1):
            out += level_views(f"r{r} L{i}", f["params"])
        out.append((f"r{r} T A_term", inner(s["terminal"]["inner"]["matrix"])))
    return out


def below(a, b):
    return b[:2] == a[:2] and b[3] == a[3] and b[2] >= a[2] and b[4] >= a[4]


def maximal(keys):
    keys = set(keys)
    return sorted(a for a in keys if not any(b != a and below(a, b) for b in keys))


def instances():
    uses, top = {}, set()
    for name, path in SCHEDULES.items():
        found = views(path)
        for use, key in found:
            uses.setdefault(key, []).append(f"{name} {use}")
        top.update(maximal(key for _, key in found))
    return [(key, uses[key], key in top) for key in sorted(uses)]


def table():
    with TABLE.open(newline="", encoding="utf-8") as file:
        return [(tuple(row["norm"] if c == "norm" else int(row[c]) for c in ("d", "n", "m", "norm", "bound")), row)
                for row in csv.DictReader(file)]


def lean_elements():
    body = INSTANCES.read_text(encoding="utf-8").split("\ndef instances : List Instance :=\n", 1)[1].split("\n\n", 1)[0]
    return [line.strip().removeprefix("[").removesuffix("]") for line in body.split(",\n")]


def lean_keys():
    body = CLAIMS.read_text(encoding="utf-8").split("\ntheorem key30_instance_list :", 1)[1].split(" :=\n", 1)[0]
    number = r"(\d+)(?: \^ (\d+))?"
    return [(int(d), int(n), int(m), "l2" if norm == "true" else "inf", int(b) ** int(e or 1)) for d, n, m, norm, b, e
            in re.findall(rf"\((\d+), (\d+), (\d+), (true|false), {number}\)", body)]


def lean_matrix(use):
    """The part of `Key30.Reduced` for a matrix view, and the theorem that gives it."""
    _, level, part, *_ = use.split()
    if level == "T":
        return "Reduces list matrix true", "reduced"
    index = "" if level == "L0" else "₀₁₂₃₄₅₆"[int(level[1:])]
    if not part.startswith("g"):
        return f"openKey{index}.Reduces", "reduced"
    key = f"(key{index} {part[1:]})" if level in ("L0", "L1") else f"key{index}"
    return f"{key}.Reduces", "reduced and reduced_key" if (level, part) == ("L0", "g0") else "reduced"


def label(key):
    d, n, m, norm, bound = key
    return f"d = {d}, n = {n}, m = {m}, {'‖z‖_∞' if norm == 'inf' else '‖z‖_2²'} ≤ {bound}"


def numbers(row):
    return f"classical {row['classical']}, quantum {row['quantum']}, default {row['default']} bits, β = {row['beta']}"


def report():
    rows = dict(table())
    print(f"q = 2^64 − 59 = {Q}. Each instance is a uniform n × m matrix over Z_q[X]/(X^d + 1).")
    print(f"The numbers are those of {TABLE.relative_to(ROOT)} (ADPS16 classical, ADPS16 quantum, default).")
    print(f"\nmain key: {label(MAIN_KEY)}\n  {numbers(rows[MAIN_KEY])}")
    print("  Lean: Claims.Foundations.chain_norm (the bound) and")
    print("    Spec.RingRelation.PiRLCAlgebra.Binding.chainCollision_to_shortKernel (the solution)")
    found = views(SCHEDULES["key30"])
    for i, (key, element) in enumerate(zip(lean_keys(), lean_elements(), strict=True)):
        accepted = " (accepted by the owner)" if key in ACCEPTED else ""
        print(f"\nkey30 instance {i}: {label(key)}\n  {numbers(rows[key])}{accepted}")
        print(f"  Lean: Key30.instances[{i}] = {element}")
        uses = {}
        for use, view in found:
            if below(view, key):
                uses.setdefault((view, *lean_matrix(use)), []).append(use)
        for (view, matrix, theorem), names in sorted(uses.items(), key=lambda item: item[1]):
            own = "" if view == key else f" at m = {view[2]}, bound {view[4]}: {numbers(rows[view])}"
            print(f"    {', '.join(names)}: {matrix} ({theorem}){own}")
    print("\nThe parts are those of Key30.Reduced, and the theorems are in Spec.Compression.Akita.Key30. A solution of")
    print("breakChance gives one of the parts (Claims.AkitaKey30.key30_instances). Each view is below an instance")
    print("(views_covered), and the list is exact (Claims.AkitaKey30.key30_instance_list). For views of one uniform")
    print("setup vector, the solution is for one of the 54 views (Claims.AkitaKey30.key30_instances_shared, shared_setup).")


def failures():
    rows = table()
    expected = [("main key", MAIN_KEY, "")] + [("; ".join(uses), key, "yes" if top else "no")
                                               for key, uses, top in instances()]
    if [(row["views"], key, row["maximal"]) for key, row in rows] != expected:
        yield f"{TABLE.name} does not have exactly the instances of the schedule files"
    deployed = {key for _, key in views(SCHEDULES["key30"])}
    for key, row in rows:
        if key in deployed and not float(row["classical"]) >= TARGET and ACCEPTED.get(key) != row["classical"]:
            yield f"{label(key)}: {row['classical']} classical bits, below {TARGET}"
    top = maximal(deployed)
    if top != sorted(LEAN_KEY30):
        yield "LEAN_KEY30 is not the maximal set of key30.aks"
    if lean_keys() != LEAN_KEY30 or len(lean_elements()) != len(LEAN_KEY30):
        yield "LEAN_KEY30 is not the list of the Lean sources"
    for path, names in DECLARATIONS.items():
        text = path.read_text(encoding="utf-8")
        for name in names:
            if not re.search(rf"^{re.escape(name)}\b", text, re.MULTILINE):
                yield f"{path.relative_to(ROOT)} has no `{name}`"


def counts():
    for name, path in SCHEDULES.items():
        found = views(path)
        top = maximal(key for _, key in found)
        print(f"{name}: {len(found)} views, {len({key for _, key in found})} distinct, {len(top)} maximal")
        if name == "key30":
            assert top == sorted(LEAN_KEY30)
    rows = instances()
    print(f"both: {len(rows)} distinct, {sum(key[3] == 'inf' for key, _, _ in rows)} in ℓ∞, "
          f"{sum(m for _, _, m in rows)} maximal")


def main():
    match sys.argv[1:]:
        case []:
            counts()
        case ["--report"]:
            report()
        case ["--check"]:
            found = list(failures())
            print("\n".join(found) or "the instances, the estimates and the Lean list agree")
            sys.exit(bool(found))
        case _:
            sys.exit(__doc__)


if __name__ == "__main__":
    main()
