"""Check Akita (197) against the registered kind-15 schedules.

The rate sums use the rounded attack estimates for sensitivity analysis only.
See Akita (ePrint 2026/1983) Theorem 10.17 and Remark 10.50.
"""
import json
import math
from pathlib import Path

from akita_msis import collect_instances

HERE = Path(__file__).resolve().parent
ARTIFACTS = HERE.parents[1] / "crates" / "protogalattice" / "artifacts"
SCHEDULES = [ARTIFACTS / f"key30_v{v}.aks" for v in range(27, 31)]

# ProtogaLattice.Exec.IVC.Lane.AkitaCheckpoint.table
EXPECTED = {
    (26, 27): 503858794070016,
    (27, 28): 362308310138880,
    (28, 29): 529556299776000,
    (29, 29): 563749373214720,
    (29, 30): 1879013896224768,
    (30, 30): 1129570674278400,
}


def live_blocks(layout):
    count = layout["live_ring_elements_per_claim"]
    positions = layout["positions_per_block"]
    assert count > 0 and positions > 0
    live = (count + positions - 1) // positions
    assert layout["live_blocks"] == live
    return live


def coordinates(schedule):
    widths = []
    for fold in [schedule["root"], *schedule["recursive_folds"]]:
        params = fold["params"]
        assert params["witness_chunk"] == {"num_chunks": 1, "num_activated_levels": 0}
        profiles = [g["profile"] for g in params["groups"]["entries"]]
        assert profiles and all(p["group"]["num_polynomials"] > 0 for p in profiles)
        widths.append(sum(p["group"]["num_polynomials"] * live_blocks(p["blocks"]) for p in profiles))
    return widths + [live_blocks(schedule["terminal"]["blocks"])]


def check_schedules():
    trees = {}
    for file in SCHEDULES:
        artifact = json.loads(file.read_bytes())
        assert bytes(artifact["magic"]) == b"AKSCHD01"
        assert artifact["version"] == 1 and artifact["protocol_epoch"] == 6
        for row in artifact["rows"]:
            schedule = row["schedule"]
            groups = [g["profile"]["group"] for g in schedule["root"]["params"]["groups"]["entries"]]
            key, w, v = (g["num_vars"] for g in groups)
            assert key == 30 and file.name == f"key30_v{v}.aks" and (w, v) not in trees
            widths = coordinates(schedule)
            root_checkpoint = int(sum(g["num_polynomials"] for g in groups) > 1)
            assert len(widths) == 8 and root_checkpoint == 1
            checkpoints = len(schedule["recursive_folds"]) + 1 + root_checkpoint
            trees[w, v] = 2**checkpoints * math.prod(1 + n for n in widths)
            print((w, v), widths, trees[w, v])
    assert trees == EXPECTED
    for b in (10, 40, 100):
        q = per_run = 2**b
        fold = 63 * (3 * q + 4) * per_run
        assert 2 ** (2 * b + 7) < fold < 2 ** (2 * b + 8)
        for tree in trees.values():
            executions = tree + (q + 1) * (tree - 1)
            bound = (q + 3) * tree * per_run
            assert 2 ** (2 * b + 48) < executions * per_run <= bound < 2 ** (2 * b + 51)


EXPECTED_BITS = {
    ("sublattice_l2", "adps16_quantum"): (172.50, 169.74),
    ("sublattice_l2", "adps16_classical"): (190.21, 187.44),
    ("sublattice_l2", "default"): (213.96, 211.19),
    ("full_width_l2", "adps16_quantum"): (107.17, 106.75),
    ("full_width_l2", "adps16_classical"): (118.25, 117.87),
    ("full_width_l2", "default"): (143.83, 143.43),
}


def check_rates():
    sites, rows = collect_instances(SCHEDULES)
    estimates = json.loads((HERE / "akita_msis_estimates.json").read_bytes())["instances"]
    assert rows == sorted(EXPECTED)
    labels = {tuple(i[k] for k in ("degree", "rows", "cols", "euclidean", "bound")): i["site_count"]
              for i in estimates}
    assert labels == {key: len(names) for key, names in sites.items()}
    assert len(labels) == len(estimates) == 75 and sum(labels.values()) == 168
    assert len({key[:3] for key in labels}) == 69
    for (model, cost), expected in EXPECTED_BITS.items():
        rates = [2 ** -i["l2" if i["euclidean"] else model]["bits"][cost] for i in estimates]
        per_tuple = -math.log2(math.fsum(rates))
        per_site = -math.log2(math.fsum(i["site_count"] * r for i, r in zip(estimates, rates)))
        assert (round(per_tuple, 2), round(per_site, 2)) == expected, (model, cost, per_tuple, per_site)
        print(f"{model} {cost}  per tuple {per_tuple:.2f}  per site {per_site:.2f}")


if __name__ == "__main__":
    check_schedules()
    check_rates()
