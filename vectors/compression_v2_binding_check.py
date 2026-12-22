#!/usr/bin/env python3
"""Replay the compression envelopes and fresh-only DR-008 starts independently of Lean."""

import json
import struct
from pathlib import Path

import common_check as cc

FILE = Path(__file__).resolve().parent / "compression_v2_binding" / "binding.json"
DOMAIN = b"ProtogaLattice/v1/compress/fresh/poseidon2"
LANE = "ProtogaLattice.Exec.IVC.Lane."
THEOREMS = [LANE + "CompressionKey." + name for name in (
    "decodeVK2_encodeVK2", "encodeVK2_injective", "encodeVK1_ne_encodeVK2",
    "checkKappa_eq_true_iff", "vk2_tag_eq", "vk2_transcript_diverged",
)] + [LANE + "DirectFile." + name for name in (
    "vk1_start_eq", "wire_kind_16_ne_17", "freshOnlyOps_sponge_injective",
    "freshOnlyStart_diverged", "opsV_diverged", "freshOnly_never_merges", "rom_swap_le",
)]
MAGIC = {1: b"PGL-COMPRESS-VK1", 2: b"PGL-COMPRESS-VK2"}


def require(ok, message):
    if not ok:
        raise ValueError(message)


def encode(v, blocks, kappa, mode, commitment, prefixes):
    header = MAGIC[v] + struct.pack("<Q", blocks)
    if v == 2:
        header += struct.pack("<QB", kappa, mode)
    return header + b"".join(struct.pack("<Q", len(p)) + p for p in (commitment, prefixes))


def decode(raw):
    pos = 0

    def take(n):
        nonlocal pos
        require(n <= len(raw) - pos, "truncated key")
        pos += n
        return raw[pos - n:pos]

    def count():
        return int.from_bytes(take(8), "little")

    magic = take(16)
    require(magic in MAGIC.values(), "unknown key version")
    version = 1 if magic == MAGIC[1] else 2
    blocks = count()
    kappa, mode = (17, 0) if version == 1 else (count(), take(1)[0])
    require(mode in (0, 1), "unknown setup mode")
    commitment, prefixes = take(count()), take(count())
    require(pos == len(raw), "trailing key bytes")
    return version, blocks, kappa, mode, commitment, prefixes


def byte_words(raw):
    return [len(raw)] + [int.from_bytes(raw[i:i + 7], "little") for i in range(0, len(raw), 7)]


def replay(data, version, raw, kind):
    runs = [list(map(int, run)) for run in data["runs"]]
    witness = bytes.fromhex(data["witness_commitment"])
    rounds, variables = data["rounds"], data["witness_vars"]
    counts = [len(runs), len(witness), len(rounds), variables]
    counts += [word for n in rounds for word in (n, 9)] + [10] * len(runs)
    start = [(b"compress/key", byte_words(raw))]
    start.extend((b"compress/run", run) for run in runs)
    if version == 2:
        start.append((b"compress/wire_kind", [kind]))
    start.append((b"compress/W", byte_words(witness)))
    pattern = [("absorb", label, len(words)) for label, words in start]
    for n in rounds:
        pattern += [("squeeze", b"compress/alpha", cc.KIND_E, n),
                    ("squeeze", b"compress/gamma", cc.KIND_E, 1),
                    ("squeeze", b"compress/fresh_beta", cc.KIND_E, 1)]
        pattern += [("absorb", b"compress/fresh_round", 18),
                    ("squeeze", b"compress/fresh_rho", cc.KIND_E, 1)] * n
    pattern += [("absorb", b"compress/claim", 10)] * len(runs)
    pattern += [("squeeze", b"compress/omega", cc.KIND_E, 1),
                ("squeeze", b"compress/mu", cc.KIND_E, 1)]
    pattern += [("absorb", b"compress/round", 6),
                ("squeeze", b"compress/rho", cc.KIND_E, 1)] * variables
    pattern += [("absorb", b"compress/value", 2), ("squeeze", b"compress/session", cc.KIND_F, 4)]
    tag = cc.tag(DOMAIN, counts, pattern)
    key = cc.duplex(tag)
    key.absorb(start[0][1])
    full = cc.duplex(tag)
    for _, words in start:
        full.absorb(words)
    return [list(map(str, xs)) for xs in (tag, key.squeeze(4), full.squeeze(4))]


def check_kappa(key, runs):
    return all(k == key for k in runs)


def check_rejects(data, cases, keys, draws):
    general, fresh, swapped, wire, rank = cases
    left, right = (keys[2, k, 1] for k in (16, 17))
    a, b = decode(left), decode(right)
    require(a[:2] + a[3:] == b[:2] + b[3:] and a[2] != b[2], "isolated VK2 rank")
    runs = [16] * len(data["runs"])
    before, after = (replay(data, 2, raw, 16)[2] for raw in (left, right))
    require(before != after and check_kappa(a[2], runs) and not check_kappa(b[2], runs), "VK2 swap")
    require(rank == dict(name="swapped_kappa_vk2", run_kappas=runs, expected_hex=left.hex(),
                         encoded_hex=right.hex(), original_squeeze=before, swapped_squeeze=after),
            "VK2 swap inputs")
    for case, name, k, runs in (
        (general, "wrong_kappa_general", 16, [16, 17]),
        (fresh, "wrong_kappa_fresh_only_one_step", 17, [15]),
    ):
        require(case == dict(name=name, key_kappa=k, run_kappas=runs), name)
        require(not check_kappa(case["key_kappa"], case["run_kappas"]), name)
        require(check_kappa(k, [k] * len(runs)), f"{name} control")
    require(swapped == dict(name="swapped_setup_mode", encoded_hex=keys[2, 16, 0].hex(),
                            expected_hex=keys[2, 16, 1].hex()), "mode inputs")
    actual, expected = (decode(bytes.fromhex(swapped[f])) for f in ("encoded_hex", "expected_hex"))
    require(actual[3] != expected[3] and actual[:3] + actual[4:] == expected[:3] + expected[4:],
            "mode must be the only mismatch")
    require(wire == dict(name="wire_kind_17_reencoded_as_16", version=2, original_kind=17,
                         reencoded_kind=16, original_squeeze=draws[2, 17], reencoded_squeeze=draws[2, 16]),
            "wire swap inputs")
    require(wire["original_squeeze"] != wire["reencoded_squeeze"], "wire swap accepted")


def check(data):
    require(data["schema"] == "pgl-vectors/compression_v2_binding/binding/v1", "schema")
    require(data["theorems"] == THEOREMS, "theorem list")
    require(data["rounds"] == [2] and data["witness_vars"] == 3 and
            data["witness_commitment"] == "0001020304050607ff", "profile")
    runs = [list(range(i, i + 4)) + [1, 2**19, 4] + list(range(i + 4, i + 12)) for i in (1, 13)]
    require(data["runs"] == [list(map(str, xs)) for xs in runs], "run words")
    keys, outputs = {}, set()
    profiles = [(1, 17, 0)] + [(2, k, mode) for k in (15, 16, 17) for mode in (0, 1)]
    for case, (v, k, mode) in zip(data["vk_cases"], profiles, strict=True):
        fields = v, 2**19, k, mode, bytes(range(32)), bytes([255, 0, 1, 128, 3, 5, 8, 13, 21])
        raw = encode(*fields)
        require(decode(bytes.fromhex(case["encoded_hex"])) == fields, f"decode {v, k, mode}")
        tag, squeeze, _ = replay(data, v, raw, 16)
        require(case == dict(version=v, blocks=fields[1], kappa=k, setup_mode=mode,
                             commitment=fields[4].hex(), setup_prefixes=fields[5].hex(),
                             encoded_hex=raw.hex(), tag=tag, squeeze=squeeze), f"key {v, k, mode}")
        keys[v, k, mode] = raw
        if v == 2:
            outputs.add(tuple(squeeze))
    require(len(set(keys.values())) == 7 and len(outputs) == 6, "key separation")
    draws = {}
    for case, (v, kind) in zip(data["wire_kind_cases"], [(1, 16), (1, 17), (2, 16), (2, 17)], strict=True):
        raw = keys[1, 17, 0] if v == 1 else keys[2, 17, 1]
        _, _, draws[v, kind] = replay(data, v, raw, kind)
        require(case == dict(version=v, encoded_hex=raw.hex(), wire_kind=kind, squeeze=draws[v, kind]),
                f"wire {v, kind}")
    require(draws[1, 16] == draws[1, 17], "VK1 must ignore the kind")
    check_rejects(data, data["reject_cases"], keys, draws)


if __name__ == "__main__":
    check(json.loads(FILE.read_text()))
    print("compression binding: 7 keys, 4 wire starts and 5 rejections match")
