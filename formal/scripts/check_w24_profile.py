"""Check historical DR-034 Small and Medium dimensions against the 42-word memory packages and fresh Akita catalog.

Only emit_w24_profile.py reconstructs the public-parameter digests, sparse row
masks and application counts from external templates. This repository-only check
treats these observations as inputs. The checker derives the chunk layout for each encoding.
"""

import argparse
import hashlib
import json
import re
import struct
from itertools import accumulate
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
FIXTURES = ROOT / "formal/akita296/fixtures"
VECTORS = ROOT / "vectors"
CHUNK = 32768
PACKAGES = {"CompactV2": "lane_package_v2/fprime_v2.json", "V1": "lane_package/fprime_v1.json"}

TEMPLATES = {
    "small": (231863250, "2525d9683f63a962af596b43ae2ed9a4cc397c31074821de61ecf0ae375a469e"),
    "interleaving": (10188825, "f40175fee11f8db4f612fc83e0ede80bd787a9279b7133747adb3baed09af8bb"),
    "medium": (299936493, "3e1215514b1eb246accc4be7c069d7b54b7680966b994065be8b9ba21ac759fb"),
}


def check(label, actual, expected):
    if actual != expected:
        raise ValueError(f"{label} is {actual!r}, expected {expected!r}")


def create_columns():
    path = ROOT / "formal/akita296/W24CreateColumns.lean"
    source = path.read_text()
    column = r'"COL_[A-Z0-9_]+(?:\[[0-9]+\])?"'
    literal = rf'(\[\s*{column}(?:\s*,\s*{column})*\s*\])'
    match = re.match(
        r"import W24CreateTypes\s+set_option autoImplicit false\s+"
        r"namespace ProtogaLattice\.Akita\.Fresh24\.Transaction\s+open Exec\.Memory \(F\)\s+"
        rf"^def wasmColumns : List String :=\s*{literal}\s+"
        rf"^def interleavingColumns : List String :=\s*{literal}\s+"
        r"^theorem ", source, re.MULTILINE)
    if not match:
        raise ValueError(f"{path} must define wasmColumns and interleavingColumns as literal lists.")
    wasm, interleaving = map(json.loads, match.groups())
    return {"small": wasm, "medium": wasm, "interleaving": interleaving}


def check_columns(name, columns, width):
    check(f"{name} column count", len(columns), width)
    check(f"{name} distinct columns", len(set(columns)), width)
    digest = hashlib.sha256(struct.pack("<I", width))
    for column in columns:
        digest.update(struct.pack("<I", len(column)))
        digest.update(column.encode("ascii"))
    if name == "interleaving":
        expected = "145b53fedb5163842f87861f58f66d8b6fee604bbd93c47546407eee9e235c9c"
    else:
        expected = "48e74ce8298b74d4dc42e7cc999c5cef53c6165690cc96deeec34eb2aafeda5f"
    check(f"{name} ordered state columns SHA-256", digest.hexdigest(), expected)


def verify_template(path, name):
    size, expected = TEMPLATES[name]
    check(f"{path} size", path.stat().st_size, size)
    with path.open("rb") as source:
        digest = hashlib.file_digest(source, "sha256").hexdigest()
    check(f"{path} SHA-256", digest, expected)


def check_template(path, name, block, row, columns):
    verify_template(path, name)
    with path.open("rb") as source:
        def word():
            return struct.unpack("<I", source.read(4))[0]

        check("template version", source.read(9), b"PGL-W24-1")
        geometry = {key: word() for key in ("r", "mu", "w_ts", "b_ops", "b_scan", "n", "s_max")}
        check("template geometry", geometry, block["geometry"])
        op_words = word()
        source.seek(8 * 4, 1)
        spans = [(word(), word()) for _ in range(4)]
        width = word()
        check("state width", width, block["layout"]["app_width"])
        check("state ranges", [hi - lo for lo, hi in spans[:2]], [width, width])
        check("operation slots", spans[3][1] - spans[3][0], geometry["b_ops"] * op_words)
        names = [source.read(word()).decode("ascii") for _ in range(width)]
        check(f"{name} template state columns", names, columns)
        variables = word()
        check("template variables", variables, row["variables"])
        source.seek(variables, 1)
        check("template rows", word(), row["template_rows"])


def memory_blocks():
    manifest = FIXTURES / "w24_memory_blocks.json"
    data = manifest.read_bytes()
    check(manifest.name, hashlib.sha256(data).hexdigest(),
          "6c3827a0b3ccff45c961cd8423230e8403f3bf5f99ae63ca64b4894450c9b7f5")
    return {block["name"]: block for block in json.loads(data)["blocks"]}


def block_info(name, block):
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
    check("W24 capacity", divmod(length, CHUNK), (512, 0))
    schedule, = [x for x in schedules if x["root"]["input_witness_len"] == length]
    groups = schedule["root"]["params"]["groups"]["entries"]
    check("W-only opening", [x["profile"]["group"] for x in groups], [{"num_vars": 24, "num_polynomials": 1}])
    folds = schedule["recursive_folds"]
    check("setup prefix", folds[0]["params"]["groups"]["entries"][0]["setup_natural_len"], 2**20)
    for step in [schedule["root"], *folds]:
        check("fold input", step["input_witness_len"], length)
        length = step["output_witness_len"]
    check("terminal", (len(folds), length), (5, 97216))


def observations(filename, names):
    rows = json.loads((FIXTURES / filename).read_text())
    check(filename, [(row["name"], row["protocol"]) for row in rows],
          [(name, protocol) for name in names for protocol in PACKAGES])
    return rows


def packing(protocol, columns, order, offsets):
    widths = [columns[name] for name in order]
    chunks = [(width + CHUNK - 1) // CHUNK for width in widths]
    boundaries = list(accumulate(chunks, initial=0))
    check(f"{protocol} {order[0]} chunk boundaries", boundaries, offsets)
    check_catalog(boundaries[-1] * CHUNK)
    print(f"{protocol} {order[0]} direct columns {widths}, {boundaries[-1]}/512 W24 chunks.")


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--templates", type=Path, help="Also verify the pinned static circuit files")
    args = parser.parse_args(argv)
    rows = observations("w24_registration.json", ("small", "interleaving"))
    rows += observations("w24_medium_registration.json", ("medium",))
    manifest = memory_blocks()
    blocks = {name: block_info(name, manifest[name]) for name in TEMPLATES}
    state = create_columns()
    for name in blocks:
        check_columns(name, state[name], blocks[name]["layout"]["app_width"])
        compact, full = [row for row in rows if row["name"] == name]
        if args.templates:
            check_template(args.templates / f"{name}.w24", name, blocks[name], compact, state[name])
        common = ["variables", "template_rows", "own_columns", "block_rows"]
        common.extend(key for key in compact if key.startswith("application_"))
        for key in common:
            check(f"{name} {key}", compact[key], full[key])
    for protocol, path in PACKAGES.items():
        package = json.loads((VECTORS / path).read_text())
        selected = {x["name"]: x for x in rows if x["protocol"] == protocol}
        columns = {name: lane(row, blocks[name], package) for name, row in selected.items()}
        check(f"{protocol} rounds", {name: row["rounds"] for name, row in selected.items()},
              {"small": 22, "medium": 23, "interleaving": 21})
        packing(protocol, columns, ("small", "small", "interleaving"), [0, 108, 216, 269])
        packing(protocol, columns, ("medium",) * 4 + ("interleaving",), [0, 113, 226, 339, 452, 505])


if __name__ == "__main__":
    main()
