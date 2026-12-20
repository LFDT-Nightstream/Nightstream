"""Regenerate the Small and linked Medium create fixtures from pinned live captures.

Read artifact/submitted-proof.cbor, prove.log and start-check.log (Medium uses check.log).
PGL_AUTH_START records [initial, start_words, [r, mu, w_ts, b_ops, b_scan, n, s_max]]
from the independent ledger verification in starstream-proving-runtime/src/prove/pgl.rs.
"""

import argparse
from dataclasses import dataclass
from hashlib import sha256
from io import BytesIO
import json
from pathlib import Path
import re
from struct import unpack_from

FIXTURES = Path(__file__).resolve().parents[1] / "akita296" / "fixtures"


@dataclass(frozen=True)
class Capture:
    name: str
    proof: str
    transaction: str
    identity: str
    starts: str
    metadata: str


SMALL = Capture(
    "w24_create",
    "d53c6b1bf203c937176e87cfb1d3e13e5b86ce94a02e3c4cdb62f3856a3e644b",
    "682346cbe6cb4cb2eec50629808256d129d85619846c01f2ba9aa882acb2c642",
    "451e62cf1d86b1f169cddbde80b1e50e3411b24f42c168e1bf7906716c593038",
    "6c99e62262e8efa5ba71005298b0c650829693ad3040e1b531f997170e23796b",
    "99fddda282fb88dc7ad6adbace986b80bfd9e6b4e6d41bf58448b8f3efa94d93",
)
MEDIUM = Capture(
    "w24_medium_create",
    "84430edad2fd4b0cdda31d099c2d3d784a3d619f94b5af579c92648f76532162",
    "5b27f0d1aa8aeca015707c960d8b6e829e0a55a540b92685c87aedbbffa232d2",
    "38551377155845e09ee77093dcc5aa0dea7d842f9b0cc1d78adb4fe66f5523da",
    "3686dda497af4d5c79b80538dcc04f19fcb30cbf92ed13aea5b3dbdfb2c0deb6",
    "468d7f76d69bca2be7380322e51ab23f7962b1c0473d930f25b23fb95d28ebcc",
)


def verify(data, digest, label):
    if sha256(data).hexdigest() != digest:
        raise SystemExit(f"{label}: unexpected SHA-256 {sha256(data).hexdigest()}")
    return data


def records(path, prefix, digest):
    lines = [s for s in path.read_text().splitlines() if s.startswith(prefix)]
    verify("\n".join(lines).encode(), digest, path)
    return [s[len(prefix):] for s in lines]


def item(stream):
    major, tag = divmod(stream.read(1)[0], 32)
    size = tag if tag < 24 else int.from_bytes(stream.read(1 << (tag - 24)), "big")
    if major == 0:
        return size
    if major in (2, 3):
        return stream.read(size)
    if major == 4:
        return [item(stream) for _ in range(size)]
    raise ValueError("unexpected CBOR item in pinned submission")


def expected(profile, capture, proof):
    log = capture / "prove.log"
    medium = profile == MEDIUM
    tx = capture / "artifact/create-transaction.cbor"
    full = verify(tx.read_bytes(), profile.transaction, tx)
    if full.count(proof) != 1:
        raise SystemExit("submitted proof missing or repeated in the ledger transaction")
    digest = f"LIVE_CREATE proof_digest backend=pgl pass=cold sha256={profile.proof}"
    if not medium and digest not in log.read_text().splitlines():
        raise SystemExit("cold proof digest missing from prove.log")
    backend = "pgl-piecewise" if medium else "pgl"
    identity, = records(log, f"LIVE_CREATE identity backend={backend} pass=cold ", profile.identity)
    io, utxo, coordinator, script, arguments, storage, first, second = map(
        json.loads, re.findall(r"\[[0-9, ]+\]", identity)
    )
    pp = {r["name"]: r["pp"] for name in ("w24_registration.json", "w24_medium_registration.json")
          for r in json.loads((FIXTURES / name).read_text()) if r["protocol"] == "CompactV2"}
    path = capture / ("check.log" if medium else "start-check.log")
    lines = records(path, "PGL_AUTH_START ", profile.starts)
    if len(lines) % 3 or lines != lines[:3] * (len(lines) // 3):
        raise SystemExit("the independent ledger recorded different initial states")
    starts = []
    wasm = "medium" if medium else "small"
    for line, key in zip(lines[:3], [wasm, wasm, "interleaving"], strict=True):
        initial, carry, geometry = json.loads(line)
        starts.append(dict(key=pp[key], initial=initial, carry=carry, geometry=geometry))
    envelope = item(BytesIO(proof))[4]
    extra = {}
    if medium:
        version, envelope, midpoints = envelope
        if version != 1 or len(midpoints) != 2:
            raise SystemExit("unexpected linked envelope")
        extra["midpoints"] = midpoints
    _, _, runs, joint, _ = envelope
    return dict(script=script, arguments=arguments, storage=storage, methods=[first, second],
                coordinator=coordinator, utxo=utxo, io=io, starts=starts,
                runs=[[n, s, *z0, *zn, *state, *words] for n, s, z0, zn, state, words in runs],
                inputs=unpack_from("<20Q" if medium else "<12Q", joint, 5), **extra)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("capture", nargs="?", type=Path)
    parser.add_argument("--medium", action="store_true", help="regenerate the linked Medium submission")
    parser.add_argument("--check", action="store_true")
    args = parser.parse_args()
    if args.capture is None:
        if not args.check:
            parser.error("provide a capture directory or --check")
        for profile in (SMALL, MEDIUM):
            for ext, digest in [("cbor", profile.proof), ("json", profile.metadata)]:
                path = FIXTURES / f"{profile.name}.{ext}"
                verify(path.read_bytes(), digest, path)
        return
    profile = MEDIUM if args.medium else SMALL
    cbor = FIXTURES / f"{profile.name}.cbor"
    metadata = FIXTURES / f"{profile.name}.json"
    source = args.capture / "artifact" / "submitted-proof.cbor"
    proof = verify(source.read_bytes(), profile.proof, source)
    data = (json.dumps(expected(profile, args.capture, proof), sort_keys=True) + "\n").encode()
    verify(data, profile.metadata, metadata)
    for path, content in [(cbor, proof), (metadata, data)]:
        if args.check:
            if path.read_bytes() != content:
                raise SystemExit(f"{path} differs from capture")
        else:
            path.write_bytes(content)


if __name__ == "__main__":
    main()
