import json
import sys
from pathlib import Path

from row_manifest import digest


def manifest(directory):
    fixture = Path(__file__).resolve().parents[3] / "vectors" / "starstream" / "change"
    keys = ["wasm", "wasm", "wasm", "interleaving"]
    files = ["coin.wasm", "layouts.cbor", "pp.json"]
    result = {
        "keys": keys,
        "fixture_sha256": {name: digest(fixture / name) for name in files},
        "sha256": {},
    }
    pp = json.loads((fixture / "pp.json").read_bytes())
    for key, expected in zip(keys, pp, strict=True):
        if key in result:
            if expected != result[key]["pp"]:
                raise ValueError("WASM keys differ")
            continue
        data = json.loads((directory / f"{key}.rows.json").read_bytes())
        width = data["app"]["width"]
        data["bit_aux"] = int((directory / f"{width}.lanes").read_bytes())
        data["pp"] = json.loads((directory / f"{expected[0]}.pp").read_bytes())
        data["setup"] = json.loads((directory / f"{expected[0]}.setup").read_bytes())
        if data["pp"] != expected:
            raise ValueError(f"{key} digest differs from the pinned registration")
        result[key] = data
        for name in (f"{key}.native.bin", f"{key}.app.bin", f"{expected[0]}.ccs", f"{expected[0]}.layout"):
            result["sha256"][name] = digest(directory / name)
    return result


if __name__ == "__main__":
    print(json.dumps(manifest(Path(sys.argv[1])), indent=2))
