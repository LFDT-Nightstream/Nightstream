"""Check DR-034 Small dimensions against the versioned packages and fresh Akita catalog.

Only emit_w24_profile.py reconstructs the public-parameter digests, sparse row
masks and application counts from external templates. This repository-only check
treats these observations as inputs. The Lean fixture checks the profile arithmetic.
"""

import hashlib
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
FIXTURES = ROOT / "formal/akita296/fixtures"
VECTORS = ROOT / "vectors"


def check(label, actual, expected):
    if actual != expected:
        raise ValueError(f"{label} is {actual!r}, expected {expected!r}")


def block_info(name):
    blocks = json.loads((VECTORS / "memory_package/blocks.json").read_text())["blocks"]
    block = next(b for b in blocks if b["name"] == name)
    metadata = f"memory_{name}.json"
    data = (FIXTURES / metadata).read_bytes()
    check(metadata, hashlib.sha256(data).hexdigest(), block["files"][metadata]["sha256"])
    return json.loads(data)


def lane(row, block, package):
    n = block["layout"]["steps"]
    check("steps", row["steps"], n)
    fields, lanes = row["application_fields"], row["application_lanes"]
    check("private words", fields + lanes, row["application_words_read"] - row["application_view_words"])
    app_rows = sum(row["application_" + key] for key in ("linear_rows", "bit_rows", "products", "sboxes"))
    check("application rows", row["application_rows"], app_rows)
    own = block["block"]["own_columns"] + n * (fields + lanes)
    rows = block["block"]["used_rows"] + n * app_rows
    check("joined application", (row["own_columns"], row["block_rows"]), (own, rows))
    interface = package["interface"]
    first = interface["first_column"]
    check("first column", row["first_column"], first)
    check("first row", row["first_row"], interface["first_row"])
    cols = first + own
    check("assignment", row["assignment_len"], cols)
    check("direct columns", row["direct_cols"], cols)
    check("used rows", row["used_rows"], interface["first_row"] + rows)
    if not first <= row["first_uncovered"] < cols or not 0 < row["uncovered"] <= own:
        raise ValueError("Missing uncovered private column.")
    check("first uncovered lane", row["first_uncovered"], first + block["block"]["own_columns"])
    check("uncovered count", row["uncovered"], n * lanes)
    if len(row["pp"]) != 4 or any(not 0 <= x < 2**64 - 59 for x in row["pp"]):
        raise ValueError("Public-parameter digest is not four canonical field elements.")
    rounds = (max(cols, row["used_rows"]) - 1).bit_length()
    check("fresh batch", (row["rounds"], row["degree"], row["named"]), (rounds, 8, package["matrices"] + 1))
    return cols


def check_catalog(active):
    path = ROOT / "crates/protogalattice/artifacts/key30_fresh.aks"
    schedules = [row["schedule"] for row in json.loads(path.read_text())["rows"]]
    length = min(x["root"]["input_witness_len"] for x in schedules if x["root"]["input_witness_len"] >= active)
    check("padded W", length, 2**24)
    schedule, = [x for x in schedules if x["root"]["input_witness_len"] == length]
    groups = schedule["root"]["params"]["groups"]["entries"]
    check("W-only opening", [x["profile"]["group"] for x in groups], [{"num_vars": 24, "num_polynomials": 1}])
    folds = schedule["recursive_folds"]
    check("setup prefix", folds[0]["params"]["groups"]["entries"][0]["setup_natural_len"], 2**20)
    for step in [schedule["root"], *folds]:
        check("fold input", step["input_witness_len"], length)
        length = step["output_witness_len"]
    check("terminal", (len(folds), length), (5, 97216))


def main():
    rows = json.loads((FIXTURES / "w24_registration.json").read_text())
    check("registration count", len(rows), 4)
    blocks = {name: block_info(name) for name in ("small", "interleaving")}
    for name in blocks:
        compact, full = [row for row in rows if row["name"] == name]
        common = ["variables", "template_rows", "own_columns", "block_rows"]
        common.extend(key for key in compact if key.startswith("application_"))
        for key in common:
            check(f"{name} {key}", compact[key], full[key])
    packages = (("CompactV2", "lane_package_v2/fprime_v2.json"), ("V1", "lane_package/fprime_v1.json"))
    for protocol, path in packages:
        package = json.loads((VECTORS / path).read_text())
        selected = [x for x in rows if x["protocol"] == protocol]
        check("trusted templates", [x["name"] for x in selected], list(blocks))
        wasm, interleaving = [lane(x, blocks[x["name"]], package) for x in selected]
        check("rounds", [x["rounds"] for x in selected], [22, 21])
        chunks = [(x + 32767) // 32768 for x in (wasm, wasm, interleaving)]
        check("chunks", chunks, [108, 108, 53])
        check_catalog(sum(chunks) * 32768)
        print(f"{protocol} direct columns {wasm}, {wasm}, {interleaving}. Checked W24.")


if __name__ == "__main__":
    main()
