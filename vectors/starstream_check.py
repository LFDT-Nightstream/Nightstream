"""Check the archived DR-038 transaction and the pinned transcript digests."""
import hashlib
import io
import json
from pathlib import Path
import struct

import common_check as cc
import lane_fs_check as lf
import lane_package_check as package

ROOT = Path(__file__).resolve().parents[1]
FIXTURE = ROOT / "vectors/starstream"
TRANSACTION = (80797, "104aa8f1de6303c93540928abd39d7d831145ad6bac47311d3f9916ff8083c55")
SUBMITTED_PROOF = (80548, "03c6ed134c8537da6c6620186937f55b67193958a1c8250e9fba1edad2fbfc09")
RUST_TRANSCRIPT = "b7af5d7282d13769a80e2146d2b81bcd2a19ad0f1250783b22e732ea11765c22"


def decode(data, *, arrays=None):
    """The pinned transaction uses definite CBOR arrays, strings and unsigned integers."""
    source = io.BytesIO(data)

    def item(path=()):
        start = source.tell()
        major, tag = divmod(source.read(1)[0], 32)
        if tag > 27:
            raise ValueError("expected definite CBOR")
        size = tag if tag < 24 else int.from_bytes(source.read(1 << (tag - 24)), "big")
        if major == 0:
            return size
        if major in (2, 3):
            return source.read(size)
        if major == 4:
            values = [item((*path, i)) for i in range(size)]
            if arrays is not None:
                arrays[path] = data[start:source.tell()]
            return values
        raise ValueError(f"unexpected CBOR type {major}")

    result = item()
    if source.read():
        raise ValueError("trailing CBOR")
    return result


def joint_proof():
    tx = (FIXTURE / "create.bin").read_bytes()
    if (len(tx), hashlib.sha256(tx).hexdigest()) != TRANSACTION:
        raise ValueError("expected the pinned automatic benchmark transaction")
    *fields, proof = decode(tx)
    capture = (FIXTURE / "create_history/create.cbor").read_bytes()
    if decode(capture) != [*fields, b""]:
        raise ValueError("history capture differs from the proofless benchmark transaction")
    if (len(proof), hashlib.sha256(proof).hexdigest()) != SUBMITTED_PROOF:
        raise ValueError("submitted proof differs from the benchmark")
    _, script, _, _, lanes = decode(proof)
    _, _, runs, joint, _, _ = lanes
    if script != b"create" or [run[0] for run in runs] != [1, 1, 1]:
        raise ValueError("expected three one-step create lanes")
    return joint


def check_transcript(joint, transcript):
    encoded = json.dumps(transcript, sort_keys=True, separators=(",", ":")).encode()
    if hashlib.sha256(encoded).hexdigest() != RUST_TRANSCRIPT:
        raise ValueError("Archived replay differs from the Rust transcript")
    registration = json.loads((FIXTURE / "registration.json").read_text())
    lane = lf.Sizes(package.ELL1, package.ELLZ, package.S, 7, package.B, package.KAPPA, 4)
    digest = lf.acc_digest(cc.tag(cc.ACC_DOMAIN, lane.words, lf.acc_pattern(lane)), lf.zero_acc(lane))
    if not joint.startswith(b"PGL\x11\x01"):
        raise ValueError("expected kind 17, version 1")
    lanes = zip(registration["pp"], registration["endpoints"], transcript["runs"], strict=True)
    for i, (pp, (start, finish), words) in enumerate(lanes):
        initial = package.state_hash(lane, pp, 0, start, start, digest)
        final = package.state_hash(lane, pp, 1, start, finish, digest)
        proof_input = list(struct.unpack_from("<4Q", joint, 5 + 32 * i))
        if words != pp + [1, 2**19, 4] + initial + final or initial != proof_input:
            raise ValueError(f"lane {i} disagrees with the registered boundaries")


def main():
    joint = joint_proof()
    check_transcript(joint, json.loads((FIXTURE / "golden.json").read_text()))
    print(f"Checked the archived DR-038 transaction and transcript ({len(joint)} joint bytes)")


if __name__ == "__main__":
    main()
