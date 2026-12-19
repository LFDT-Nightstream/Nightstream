"""Check both setup layouts with the key30 cost models. Run after lake build."""

import json
from pathlib import Path
import subprocess

import akita_msis


def main():
    formal = Path(__file__).resolve().parents[2] / "formal"
    result = subprocess.run(
        ["lake", "env", "lean", "--run", "scripts/repack_msis.lean"],
        cwd=formal, check=True, capture_output=True, text=True,
    )
    rows = json.loads(result.stdout)
    original, repacked = rows["original"], rows["repacked"]
    if len(original) != 54 or len(repacked) != 54:
        raise ValueError("unexpected matrix count")
    instances = akita_msis.build_snapshot()["instances"]
    for index, (before, after) in enumerate(zip(original, repacked)):
        if not any(akita_msis.below(after, registered) for registered in original):
            raise ValueError(f"uncovered matrix {index}")
        if before != after:
            cost = akita_msis.evaluate_key(tuple(after))
            instances.append(cost)
            active = cost["sublattice_l2"]["bits"]["adps16_quantum"]
            full = cost["full_width_l2"]["bits"]["adps16_quantum"]
            print(f"{index}: {after} active {active:.2f}, full {full:.2f}")
    print("Catalog plus changed matrices, minima (L2, active, full, full default)",
          akita_msis.check_floors({"instances": instances}))


if __name__ == "__main__":
    main()
