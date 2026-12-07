import argparse
import hashlib
import struct
from pathlib import Path


def events(raw):
    offset = 0
    while offset < len(raw):
        kind, size = struct.unpack_from("<BQ", raw, offset)
        end = offset + 9 + size
        if kind not in (1, 2) or end > len(raw):
            raise ValueError(f"invalid event at byte {offset}")
        yield offset, kind, raw[offset + 9:end]
        offset = end


def select_prefix(raw, index):
    offset, kind, data = list(events(raw))[index]
    if kind != 2 or len(data) != 32:
        raise ValueError(f"expected a 32-byte squeeze at event {index}")
    return raw[:offset]


def check_transcript(actual, model):
    last = max(i for i, (_, kind, _) in enumerate(actual) if kind == 2)
    if actual[:last + 1] != model[:last + 1]:
        raise ValueError("sponge calls differ through the last squeeze")
    (_, tag, frame), (_, payload_tag, payload) = actual[last + 1:]
    (_, lean_tag, lean_payload), = model[last + 1:]
    if (tag, payload_tag, lean_tag) != (1, 1, 1) or len(frame) != 8 or frame + payload != lean_payload:
        raise ValueError("terminal framing differs")


def check(base, case, index):
    for name in ("commitment.bin", "point-value.bin", "session.bin", "descriptor.bin", "plan.tsv",
                 "setup-slot.bin", "setup-rows.bin", "seed.bin", "terminal.txt"):
        if (base / "fixture" / name).read_bytes() != (case / "fixture" / name).read_bytes():
            raise ValueError(f"changed public input {name}")
    original = list(events((base / "native.trace").read_bytes()))
    actual = list(events((case / "fork.trace").read_bytes()))
    model = list(events((case / "fork-lean.trace").read_bytes()))
    check_transcript(actual, model)
    check_transcript(original, list(events((case / "baseline-lean.trace").read_bytes())))
    if actual[:index] != original[:index] or len(actual) != len(original):
        raise ValueError("wrong prefix or event count")
    _, kind, left = original[index]
    _, fork_kind, right = actual[index]
    if (kind, fork_kind) != (2, 2) or len(left) != 32 or right != bytes([left[0] ^ 1]) + left[1:]:
        raise ValueError("wrong replacement answer")
    modulus = 2**64 - 59
    if max(int.from_bytes(b[:8], "little") for b in (left, right)) >= modulus:
        raise ValueError("replacement must change an accepted field coordinate")
    proof = (case / "fixture/proof.bin").read_bytes()
    if proof == (base / "fixture/proof.bin").read_bytes():
        raise ValueError("expected a regenerated proof")
    count = sum(kind == 2 for _, kind, _ in actual)
    print(f"{case.name} event {index}, {count} matching squeezes, proof SHA-256 {hashlib.sha256(proof).hexdigest()}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("action", choices=["prefix", "check"])
    parser.add_argument("base", type=Path)
    parser.add_argument("case", type=Path)
    parser.add_argument("index", type=int)
    args = parser.parse_args()
    if args.action == "prefix":
        raw = (args.base / "native.trace").read_bytes()
        (args.case / "prefix").write_bytes(select_prefix(raw, args.index))
    else:
        check(args.base, args.case, args.index)
