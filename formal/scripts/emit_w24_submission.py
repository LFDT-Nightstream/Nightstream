"""Regenerate from the Small live create capture at ProtogaLattice 2dc1c65, or use --check offline.

The capture must contain artifact/submitted-proof.cbor, prove.log and start-check.log.
PGL_AUTH_START records [initial, start_words, [r, mu, w_ts, b_ops, b_scan, n, s_max]]
from the independent ledger verification in starstream-proving-runtime/src/prove/pgl.rs.
"""

import argparse
from hashlib import sha256
from io import BytesIO
import json
from pathlib import Path
import re
from struct import unpack_from

FIXTURES = Path(__file__).resolve().parents[1] / "akita296" / "fixtures"
PROOF = "d53c6b1bf203c937176e87cfb1d3e13e5b86ce94a02e3c4cdb62f3856a3e644b"
IDENTITY = "451e62cf1d86b1f169cddbde80b1e50e3411b24f42c168e1bf7906716c593038"
STARTS = "6c99e62262e8efa5ba71005298b0c650829693ad3040e1b531f997170e23796b"
EXPECTED = "ade536e688be7dff7fdd031f9859cfe537fb6f4d6f723cd6d4353f3b4e372b67"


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


def expected(capture, proof):
    log = capture / "prove.log"
    if f"LIVE_CREATE proof_digest backend=pgl pass=cold sha256={PROOF}" not in log.read_text().splitlines():
        raise SystemExit("cold proof digest missing from prove.log")
    identity, = records(log, "LIVE_CREATE identity backend=pgl pass=cold ", IDENTITY)
    io, utxo, coordinator, script, arguments, storage, first, second = map(
        json.loads, re.findall(r"\[[0-9, ]+\]", identity)
    )
    pp = {r["name"]: r["pp"] for r in json.loads((FIXTURES / "w24_registration.json").read_text())
          if r["protocol"] == "CompactV2"}
    starts = []
    for i, line in enumerate(records(capture / "start-check.log", "PGL_AUTH_START ", STARTS)):
        initial, carry, geometry = json.loads(line)
        starts.append(dict(key=pp["interleaving" if i == 2 else "small"], initial=initial,
                           carry=carry, steps=geometry[5], cap=geometry[6]))
    _, _, _, _, (_, _, runs, joint, _) = item(BytesIO(proof))
    return dict(script=script, arguments=arguments, storage=storage, methods=[first, second],
                coordinator=coordinator, utxo=utxo, io=io, starts=starts,
                runs=[[n, s, *z0, *zn, *state, *words] for n, s, z0, zn, state, words in runs],
                inputs=unpack_from("<12Q", joint, 5))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("capture", nargs="?", type=Path)
    parser.add_argument("--check", action="store_true")
    args = parser.parse_args()
    cbor = FIXTURES / "w24_create.cbor"
    metadata = FIXTURES / "w24_create.json"
    if args.capture is None:
        if not args.check:
            parser.error("provide a capture directory or --check")
        verify(cbor.read_bytes(), PROOF, cbor)
        verify(metadata.read_bytes(), EXPECTED, metadata)
        return
    source = args.capture / "artifact" / "submitted-proof.cbor"
    proof = verify(source.read_bytes(), PROOF, source)
    data = (json.dumps(expected(args.capture, proof), sort_keys=True) + "\n").encode()
    verify(data, EXPECTED, metadata)
    for path, content in [(cbor, proof), (metadata, data)]:
        if args.check:
            if path.read_bytes() != content:
                raise SystemExit(f"{path} differs from capture")
        else:
            path.write_bytes(content)


if __name__ == "__main__":
    main()
