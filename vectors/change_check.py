"""Recompute the Starstream change outpoints and the four DR-039 lane histories."""
import argparse
import base64
import hashlib
import json
from pathlib import Path
import struct
import subprocess
import tempfile

import manifest
from joint_memory_check import Q, digest
from starstream_check import decode

ROOT = Path(__file__).resolve().parents[1]
FIXTURE = ROOT / "vectors/starstream/change"
DOMAIN = 0x50474C52414D04
RUST_SESSION = [11054981289052767651, 8294647963214761843, 18073077472167885299, 4028625087596918349]


def outpoint(tx_hash):
    return b"b" + base64.b32encode(b"\x12\x20" + tx_hash).lower().rstrip(b"=")


def signed_leb128(value):
    if not 0 <= value < 128:
        raise ValueError("amount outside the coin fixture")
    return bytes([value]) if value < 64 else bytes([value | 128, 0])


def coin(script, origin, output, amount, initial):
    if output[:3] != script or output[1] != b"coin":
        raise ValueError("coin contract, type or methods changed")
    fields = [1, amount, 1, initial, 2]
    storage = b"".join(signed_leb128(x) for x in fields)
    globals_ = [[0, [1]], [0, [1]], [1, [amount]], [0, [1]], [1, [initial]], [0, [2]]]
    data = [[0, 8 * i, bytes([word])] for i, word in enumerate(fields, 1)]
    if output[3:] != [storage, [[[1], globals_, data]]]:
        raise ValueError(f"wrong storage or module snapshot at {origin}")


def transaction_ids():
    ids = []
    seen = set()
    for i in range(4):
        wire = (FIXTURE / f"tx{i}.bin").read_bytes()
        tx = hashlib.sha256(wire).digest()
        inputs, outputs, events, proof = decode(wire)
        if events or proof or tx in seen or len(outputs) != (2 if i else 1):
            raise ValueError(f"unexpected transaction {i}")
        seen.add(tx)
        if not i:
            if inputs:
                raise ValueError("issuance consumed an input")
            script = outputs[0][:3]
            source = (FIXTURE / "coin.wasm").read_bytes()
            if script[0] != outpoint(hashlib.sha256(source).digest()):
                raise ValueError("wrong registered Coin")
        else:
            if inputs != [[outpoint(previous), 0]]:
                raise ValueError(f"spend {i} did not consume the preceding change")
            coin(script, (i, 1), outputs[1], 10, 10)
        amount = 100 - 10 * i
        coin(script, (i, 0), outputs[0], amount, 100)
        if i:
            ids.append(list(struct.unpack("<8I", tx)))
        previous = tx
    return ids


def histories(lanes, ids):
    if len(lanes) != 4:
        raise ValueError("expected four lanes")
    result = []
    for lane in lanes:
        state = [0] * 4
        states = []
        for (initial, terminal, recorded), tx in zip(lane, ids, strict=True):
            for root in (initial, terminal, recorded):
                if len(root) != 4 or any(type(x) is not int or not 0 <= x < Q for x in root):
                    raise ValueError("invalid field coordinates")
            state = digest(DOMAIN, state + tx + initial + terminal)
            if state != recorded:
                raise ValueError("wrong transaction history")
            states.append(state)
        result.append(states)
    return result


def public_endpoints(lanes):
    wasm, interleaving = decode((FIXTURE / "layouts.cbor").read_bytes())
    spends = decode((FIXTURE / "openings.cbor").read_bytes())
    if len(spends) != 3 or any(len(row) != 4 for row in spends):
        raise ValueError("wrong public opening dimensions")
    checked = []
    for i, lane in enumerate(lanes):
        slots, aux, rom = wasm if i < 3 else interleaving
        if (slots, len(rom)) != ((1448, 2048) if i < 3 else (992, 256)):
            raise ValueError("wrong change geometry")
        if any(not 0 <= word < 2**32 for word in rom):
            raise ValueError("invalid ROM")
        program = digest(0x50474C52414D02, rom)
        ends = []
        for tx, (_, terminal, _) in zip(spends, lane, strict=True):
            count, app, ram = tx[i]
            if count != 1 or (len(app), len(ram)) != ((47, 128) if i < 3 else (32, 4096)):
                raise ValueError("invalid one-step opening")
            if any(not 0 <= word < Q for word in app) or any(not 0 <= word < 2**32 for word in ram):
                raise ValueError("noncanonical public word")
            prefix = [len(rom), len(ram), slots, len(app), aux]
            if digest(0x50474C52414D03, prefix + program + ram + app) != terminal:
                raise ValueError("public opening differs from folded terminal root")
            ends.append(dict(ram=ram, app=app))
        checked.append(dict(slots=slots, aux=aux, rom=rom, ends=ends))
    return checked


def check(emit=False):
    proof = (FIXTURE / "joint.bin").read_bytes()
    pinned = manifest.parse(manifest.MANIFEST.read_text())["starstream/change/joint.bin"]
    if hashlib.sha256(proof).hexdigest() != pinned:
        raise ValueError("joint proof differs from the manifest")
    lanes = json.loads((FIXTURE / "frames.json").read_text())
    pp = json.loads((FIXTURE / "pp.json").read_text())
    expected = dict(histories=histories(lanes, transaction_ids()), session=RUST_SESSION)
    public = public_endpoints(lanes)
    with tempfile.TemporaryDirectory() as tmp:
        data = Path(tmp) / "captures.json"
        result = Path(tmp) / "histories.json"
        data.write_text(json.dumps(dict(lanes=lanes, pp=pp, public=public)))
        subprocess.run(["lake", "env", "lean", "-DwarningAsError=true", "--run",
                        "scripts/change_histories.lean", data, FIXTURE, result], cwd=ROOT / "formal", check=True)
        replay = result.read_bytes()
    if json.loads(replay) != expected:
        raise ValueError("Lean replay disagrees with Python histories or Rust session")
    golden = FIXTURE / "histories.json"
    if emit:
        golden.write_bytes(replay)
    elif golden.read_bytes() != replay:
        raise ValueError("stale change histories")
    print(f"Three change spends, four lanes and twelve histories match ({len(proof)} proof bytes)")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--emit", action="store_true", help="regenerate the Lean histories")
    check(emit=parser.parse_args().emit)


if __name__ == "__main__":
    main()
