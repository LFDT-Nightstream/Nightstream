import hashlib
import json
import sys
from pathlib import Path


def digest(path):
    h = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def manifest(directory):
    pins = Path(__file__).resolve().parents[3] / "vectors" / "starstream"
    start = pins / "start.json"
    keys = ["wasm", "wasm", "interleaving"]
    result = {
        "format": "A B C S, each u32 count then count * (u32 column, u64 coefficient), little endian",
        "cursor": ["phase", "next_row", "next_column"],
        "keys": keys,
        "start_sha256": digest(start),
        "create_sha256": digest(pins / "create.bin"),
        "sha256": {},
    }
    for key, run in zip(keys, json.loads(start.read_bytes())["runs"], strict=True):
        if key not in result:
            result[key] = json.loads((directory / f"{key}.rows.json").read_bytes())
            for stream in ["app", "native"]:
                filename = f"{key}.{stream}.bin"
                result["sha256"][filename] = digest(directory / filename)
        data = result[key]
        block = run["block"]
        app = data["app"]
        if (
            data["native"][-1] != ["end", block["rows"], block["local_columns"]]
            or data["native"][0] != ["initial_ram", 0, 9 + run["private_inputs"]]
            or app["width"] != run["state_width"]
            or app["aux"] + app["width"] != run["input_width"]
            or app["slots"] != run["geometry"]["b_ops"]
            or app["slot_words"] != app["public_words"] + 2 * run["geometry"]["w_ts"]
            or data["native_slot_words"] != app["public_words"] + 2 * run["stamp_bits"]
        ):
            raise ValueError(f"{key} dimensions differ from the pinned registration")
    return result


if __name__ == "__main__":
    print(json.dumps(manifest(Path(sys.argv[1])), indent=2))
