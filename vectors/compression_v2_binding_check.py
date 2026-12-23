#!/usr/bin/env python3
"""Replay the compression envelopes and fresh-only DR-008 starts independently of Lean."""

import hashlib
import json
import struct
from pathlib import Path

import common_check as cc

FILE = Path(__file__).resolve().parent / "compression_v2_binding" / "binding.json"
REAL_KIND15 = Path(__file__).resolve().parent / "compression_v2_binding" / "kind15_key28_real.json"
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


def decode_kind15(raw, steps, cm_len, main_rounds, key_rounds, rank=16):
    pos = 0

    def take(n):
        nonlocal pos
        require(n <= len(raw) - pos, "truncated kind 15")
        pos += n
        return raw[pos - n:pos]

    def word():
        w = int.from_bytes(take(8), "little")
        require(w < cc.Q, "non-canonical field word")
        return w

    def blob():
        n = word()
        return take(n)

    require(take(5) == b"PGL\x0f\x01", "bad kind 15 header")
    cm_words = rank * 64
    prior_words = cm_words + 2 * (24 + 3 + 1 + 4 * 64) + (2 + 1 + 2) * 64
    for n in steps:
        require(1 <= n <= 64, "bad steps")
        if n >= 2:
            for _ in range(prior_words):
                word()
        for _ in range(cm_words + 4):
            word()
    for _ in range(len(steps) * 24 * 9 * 2):
        word()
    claims = len(steps) + sum(n >= 2 for n in steps)
    for _ in range(claims * 5 * 64 * 2):
        word()
    w_cm, v_cm = blob(), blob()
    require(len(w_cm) == cm_len and len(v_cm) == cm_len, "bad commitment length")
    got_main = word()
    require(got_main == main_rounds, "bad main rounds")
    for _ in range(got_main * 4 * 2 + 6 * 2):
        word()
    got_key = word()
    require(got_key == key_rounds, "bad key rounds")
    for _ in range(got_key * 3 * 2 + 2):
        word()
    blob()
    require(pos == len(raw), "trailing bytes")
    return w_cm, v_cm, got_main, got_key


def check_kind15(case):
    key = FILE.parents[2] / "crates/protogalattice/artifacts/key28.vk"
    version, blocks, rank, mode, commitment, _ = decode(key.read_bytes())
    require((version, blocks, rank, mode) == (2, 2**18, 16, 0) and commitment, "recursive Key28 VK2")

    def words(start, count):
        return struct.pack(f"<{count}Q", *range(start, start + count))

    def elements(start, count):
        return words(2 * start, 2 * count)

    def blob(raw):
        return struct.pack("<Q", len(raw)) + raw

    steps = [1, 2]
    main_rounds, key_rounds = 26, 24
    cm_words = rank * 64
    prior_tail = 2 * (24 + 3 + 1 + 4 * 64) + (2 + 1 + 2) * 64
    prior = words(2000, cm_words) + bytes(8 * prior_tail)
    parts = words(1000, cm_words) + words(1, 4) + prior + words(3000, cm_words) + words(5, 4)
    fresh = elements(5000, len(steps) * 24 * 9)
    claims = len(steps) + sum(n >= 2 for n in steps)
    named = elements(6000, claims * 5 * 64)
    main = struct.pack("<Q", main_rounds) + elements(7000, main_rounds * 4) + elements(7200, 6)
    prefix = b"PGL\x0f\x01" + parts + fresh + named + blob(commitment) * 2 + main
    tail = elements(7400, 1) + blob(bytes([1, 2, 3, 4]))
    raw = prefix + struct.pack("<Q", key_rounds) + elements(7300, key_rounds * 3) + tail
    bad_rounds = prefix + struct.pack("<Q", key_rounds + 1) + elements(7300, (key_rounds + 1) * 3) + tail
    require(case["steps"] == steps and case["main_rounds"] == main_rounds and
            case["key_rounds"] == key_rounds, "kind 15 run and round counts")
    require(case["commitment"] == commitment.hex(), "kind 15 commitment")
    require(case["encoded_hex"] == raw.hex(), "kind 15 encoded file")
    decoded = decode_kind15(bytes.fromhex(case["encoded_hex"]), steps, len(commitment), main_rounds, key_rounds, rank)
    require(decoded == (commitment, commitment, main_rounds, key_rounds), "kind 15 decode")
    rejects = {
        "wrong_kind_16": (b"PGL\x10" + raw[4:], "bad kind 15 header"),
        "wrong_version_2": (b"PGL\x0f\x02" + raw[5:], "bad kind 15 header"),
        "truncated": (raw[:-1], "truncated kind 15"),
        "trailing_byte": (raw + b"\0", "trailing bytes"),
        "bad_rounds": (bad_rounds, "bad key rounds"),
    }
    for bad, (name, (payload, expected_err)) in zip(case["reject_cases"], rejects.items(), strict=True):
        require(bad == dict(name=name, encoded_hex=payload.hex()), f"kind 15 {name}")
        try:
            decode_kind15(bytes.fromhex(bad["encoded_hex"]), steps, len(commitment), main_rounds, key_rounds, rank)
        except ValueError as err:
            require(str(err) == expected_err, f"kind 15 reject {name}: got {err!r}, want {expected_err!r}")
        else:
            raise ValueError(f"kind 15 reject {name} unexpectedly decoded")


def check(data):
    require(data["schema"] == "pgl-vectors/compression_v2_binding/binding/v1", "schema")
    require(data["theorems"] == THEOREMS, "theorem list")
    require(data["rounds"] == [2] and data["witness_vars"] == 3 and
            data["witness_commitment"] == "0001020304050607ff", "profile")
    runs = [list(range(i, i + 4)) + [1, 2**19, 4] + list(range(i + 4, i + 12)) for i in (1, 13)]
    require(data["runs"] == [list(map(str, xs)) for xs in runs], "run words")
    check_kind15(data["key28_kind15_file"])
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


def check_real_kind15():
    meta = json.loads(REAL_KIND15.read_text())
    require(meta["schema"] == "pgl-vectors/compression_v2_binding/kind15_key28_real/v1", "real schema")
    proof = (REAL_KIND15.parent / meta["file"]).read_bytes()
    require(len(proof) == meta["final_bytes"], "real proof length")
    require(hashlib.sha256(proof).hexdigest() == meta["final_sha256"], "real proof sha256")
    key = FILE.parents[2] / "crates/protogalattice/artifacts/key28.vk"
    key_bytes = key.read_bytes()
    require(hashlib.sha256(key_bytes).hexdigest() == meta["verification_key_sha256"], "real key28.vk sha256")
    version, blocks, rank, mode, commitment, _ = decode(key_bytes)
    require((version, blocks, rank, mode) == (2, 2**18, 16, 0), "real key28.vk header")
    row_w, row_v = meta["row"]
    require((row_w, row_v) == (26, 27), "real stock row")
    w_cm, v_cm, got_main, got_key = decode_kind15(proof, [meta["steps"]], len(commitment), row_w, 24, rank)
    require((len(w_cm), len(v_cm)) == tuple(meta["commitments_len"]), "real commitment lengths")
    require((got_main, got_key) == (row_w, 24), "real round counts")
    require([len(o["point"]) for o in meta["openings"]] == [28, row_w, row_v], "real opening point lengths")


def check_stock_rows():
    artifacts = FILE.parents[2] / "crates/protogalattice/artifacts"
    aks_rows = []
    for name in ("key28_v27.aks", "key28_v28.aks"):
        doc = json.loads((artifacts / name).read_text())
        for r in doc["rows"]:
            entries = r["schedule"]["root"]["params"]["groups"]["entries"]
            key_v, w_v, v_v = (int(e["profile"]["group"]["num_vars"]) for e in entries)
            require(key_v == 28, f"{name}: expected key_vars 28, got {key_v}")
            aks_rows.append((w_v, v_v))
    aks_rows.sort()
    schedule_lean = (FILE.parents[2] / "formal/ProtogaLattice/Implementation/Compression/Files/Key28Schedule.lean").read_text()
    expected_decl = "def registeredRows : List (ℕ × ℕ) := [" + ", ".join(f"({w}, {v})" for w, v in aks_rows) + "]"
    require(aks_rows == [(26, 27), (27, 28), (28, 28)], f"unexpected key28 .aks rows: {aks_rows}")
    require(expected_decl in schedule_lean, f"Key28Schedule.lean missing {expected_decl!r}")


if __name__ == "__main__":
    check(json.loads(FILE.read_text()))
    check_real_kind15()
    check_stock_rows()
    print("compression binding: 7 keys, 4 wire starts, 5 binding rejections, 1 kind-15 file, 5 file rejections, 3 stock .aks rows, and 1 real Rust key28 proof match")
