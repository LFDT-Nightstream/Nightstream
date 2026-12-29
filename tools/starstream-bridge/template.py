import json
import lzma
import sys
from pathlib import Path


FIXTURE = Path(__file__).resolve().parents[2] / "vectors/starstream/ordered_create"


def check_rows(case):
    with lzma.open(FIXTURE / "rows.json.xz") as saved:
        if saved.read(1) != b"[":
            raise ValueError("invalid saved row sets")
        with (case / "0/rows.json").open("rb") as coord, (case / "1/rows.json").open("rb") as utxo:
            while chunk := coord.read(1 << 20):
                if chunk != utxo.read(len(chunk)) or chunk != saved.read(len(chunk)):
                    raise ValueError("WASM rows differ from the ordered create")
            if utxo.read(1) or saved.read(1) != b",":
                raise ValueError("unexpected WASM row count")
        with (case / "2/rows.json").open("rb") as links:
            while chunk := links.read(1 << 20):
                if chunk != saved.read(len(chunk)):
                    raise ValueError("interleaving rows differ from the ordered create")
        if saved.read(2) != b"]":
            raise ValueError("unexpected interleaving row count")


def serialize(case):
    with lzma.open(FIXTURE / "input.json.xz") as saved:
        lanes = json.load(saved)["lanes"]
    if len(lanes) != 3:
        raise ValueError("expected three ordered lanes")
    for index, name in enumerate(("Coord(1)", "Utxo(0)", "interleaving")):
        lane = case / str(index)
        data = json.loads((lane / "input.json").read_text())
        operations = data["ops"]
        if not operations or any(len(op) != 8 for op in operations):
            raise ValueError("invalid native capture")
        clock = 0
        for op in operations:
            if op == [1, 0, 0, 0, 0, 0, 0, 0]:
                continue
            if op[0] != 0 or op[6] + op[7] != clock:
                raise ValueError(f"invalid padding or timestamp in {name}")
            clock += 1
        data.update(name=name, ops=[op[:7] for op in operations], final_ts=clock)
        if data != lanes[index]:
            raise ValueError(f"{name} differs from the ordered create")
        (lane / "capture.json").write_text(json.dumps(data, separators=(",", ":")))
        with (lane / "template.txt").open() as rows, (lane / "rows.json").open("w") as out:
            out.write("[")
            count = 0
            for line in rows:
                if count:
                    out.write(",")
                out.write(line.strip().replace("(", "[").replace(")", "]").replace(" ", ""))
                count += 1
            out.write("]")
        if count != data["circuit_rows"]:
            raise ValueError("invalid source row count")
    check_rows(case)
    (case / "template.txt").hardlink_to(case / "2/template.txt")
    (case / "input.json").hardlink_to(case / "2/capture.json")
    (case / "rows.json").hardlink_to(case / "2/rows.json")


if __name__ == "__main__":
    serialize(Path(sys.argv[1]))
