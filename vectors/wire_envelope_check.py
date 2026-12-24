#!/usr/bin/env python3
"""Check the wire envelope vectors with an independent encoder and decoder of kinds 3 and 13.

The decoders follow `crates/protogalattice/src/support/wire.rs`: the header, the version, then each
field as a length check followed by a canonical check, then the end of the input.
"""
import hashlib
import json
import re

from common_check import Q
from manifest import MANIFEST, ROOT, parse

PATH = "wire_envelope/envelopes.json"
SCHEMA = "pgl-vectors/wire_envelope/v1"
LEAN = "ProtogaLattice.Exec.WireEnvelope."
THEOREMS = [LEAN + name for name in (
    "decodeEnvelope_encodeEnvelope",
    "envelope_disjoint_kinds",
    "decodeEnvelope_rejects_retired",
    "parseCommitment_eq_ok_iff",
    "decodeCommitment_exact",
    "decodeCommitment_encodeCommitment",
    "parseLaneBundle_eq_ok_iff",
    "decodeLaneBundle_exact",
    "decodeLaneBundle_encodeLaneBundle",
)]
MAGIC = b"PGL"
COMMITMENT = 3
BUNDLE = 13
RETIRED = {1, 2, 4, 5, 6, 7, 8, 9, 10, 16}
D = 64
RING = 8 * D
SIZES = "profile version state_width kappa proof_len"
ERRORS = {"Header", "Version", "Length", "NonCanonical"}


def stack_proof_len(nc_b):
    """Lean's `stackProofLen 64 6 2 kh kh 6 1` at `kh = mergedKh nc_b 7`."""
    kh = max(2 * nc_b, 8)
    return 6 * kh * 16 + 2 * kh * 16 + 2 * 6 * 16 + 5 * RING


PROFILES = {
    "v1": {"version": 1, "state_width": 4, "kappa": 17, "proof_len": stack_proof_len(2)},
    "key28": {"version": 2, "state_width": 4, "kappa": 16, "proof_len": stack_proof_len(4) + 4 * 8},
}


class Reject(Exception):
    def __init__(self, error, found=None):
        super().__init__(error)
        self.error = error
        self.found = found


def check(ok, label):
    if not ok:
        raise ValueError(f"wire_envelope: {label}")


def keys(obj, names, optional=""):
    required = set(names.split())
    check(type(obj) is dict and required <= obj.keys() <= required | set(optional.split()),
          f"expected fields {names}")


def open_envelope(data, kind, version):
    if len(data) < 5 or data[:3] != MAGIC or data[3] != kind:
        raise Reject("Header")
    if data[4] != version:
        raise Reject("Version", data[4])
    return data[5:]


def take(body, n):
    if len(body) < n:
        raise Reject("Length")
    return body[:n], body[n:]


def read_words(body, n):
    chunk, rest = take(body, 8 * n)
    words = [int.from_bytes(chunk[8 * i:8 * i + 8], "little") for i in range(n)]
    if any(word >= Q for word in words):
        raise Reject("NonCanonical")
    return words, rest


def read_rings(body, n):
    words, rest = read_words(body, D * n)
    return [words[D * j:D * (j + 1)] for j in range(n)], rest


def finish(rest):
    if rest:
        raise Reject("Length")


def decode_commitment(sizes, data):
    body = open_envelope(data, COMMITMENT, 1)
    commitment, rest = read_rings(body, sizes["kappa"])
    finish(rest)
    return commitment


def decode_bundle(sizes, data):
    body = open_envelope(data, BUNDLE, sizes["version"])
    state, rest = read_words(body, sizes["state_width"])
    commitment, rest = read_rings(rest, sizes["kappa"])
    proof, rest = take(rest, sizes["proof_len"])
    finish(rest)
    return state, commitment, proof


def le8(words):
    return b"".join(word.to_bytes(8, "little") for word in words)


def encode_commitment(commitment):
    return MAGIC + bytes([COMMITMENT, 1]) + b"".join(map(le8, commitment))


def encode_bundle(version, state, commitment, proof):
    return MAGIC + bytes([BUNDLE, version]) + le8(state) + b"".join(map(le8, commitment)) + proof


def rejection(decode, sizes, data):
    try:
        decode(sizes, data)
    except Reject as reject:
        return reject.error, reject.found
    return None


def word(text):
    check(type(text) is str and text.isascii() and text.isdigit() and str(int(text)) == text, "a decimal word")
    value = int(text)
    check(value < Q, "noncanonical field word")
    return value


def word_list(texts, length):
    check(type(texts) is list and len(texts) == length, f"expected {length} words")
    return [word(text) for text in texts]


def rings(lists, kappa):
    check(type(lists) is list and len(lists) == kappa, f"expected {kappa} ring elements")
    return [word_list(texts, D) for texts in lists]


HEX = re.compile(r"(?:[0-9a-f]{2})*")


def no_dup_keys(pairs):
    obj = {}
    for k, v in pairs:
        check(k not in obj, f"duplicate JSON key {k!r}")
        obj[k] = v
    return obj


def hexadecimal(text):
    check(type(text) is str and HEX.fullmatch(text) is not None, "canonical lowercase hexadecimal")
    return bytes.fromhex(text)


def sizes_of(case):
    check(case["profile"] in PROFILES, "profile")
    sizes = PROFILES[case["profile"]]
    check(all(type(case[name]) is int and case[name] == sizes[name] for name in sizes if name in case),
          "the profile's sizes")
    return sizes


def put_word(data, offset, value):
    return data[:offset] + value.to_bytes(8, "little") + data[offset + 8:]


def accepts_exactly(decode, sizes, data, canonical_words):
    """Every proper prefix, an extra byte and each canonical word raised to `q` are rejections."""
    for cut in range(len(data)):
        check(rejection(decode, sizes, data[:cut]) == (("Header" if cut < 5 else "Length"), None), "a prefix decodes")
    check(rejection(decode, sizes, data + b"\0") == ("Length", None), "a trailing byte decodes")
    for index in range(canonical_words):
        check(rejection(decode, sizes, put_word(data, 5 + 8 * index, Q)) == ("NonCanonical", None), "a word q decodes")
    for kind in range(256):
        if kind != data[3]:
            check(rejection(decode, sizes, data[:3] + bytes([kind]) + data[4:]) == ("Header", None), "another kind decodes")
    for version in range(256):
        if version != data[4]:
            check(rejection(decode, sizes, data[:4] + bytes([version]) + data[5:]) == ("Version", version), "another version decodes")


def check_commitment(case):
    keys(case, "name profile kappa elements bytes")
    sizes = sizes_of(case)
    commitment = rings(case["elements"], sizes["kappa"])
    data = hexadecimal(case["bytes"])
    check(encode_commitment(commitment) == data, f"{case['name']}: encoding")
    check(decode_commitment(sizes, data) == commitment, f"{case['name']}: decoding")
    accepts_exactly(decode_commitment, sizes, data, D * sizes["kappa"])
    return data, {x for element in commitment for x in element}


def check_bundle(case):
    keys(case, "name output_state commitment proof bytes " + SIZES)
    sizes = sizes_of(case)
    state = word_list(case["output_state"], sizes["state_width"])
    commitment = rings(case["commitment"], sizes["kappa"])
    proof = hexadecimal(case["proof"])
    data = hexadecimal(case["bytes"])
    check(len(proof) == sizes["proof_len"], f"{case['name']}: proof length")
    check(any(state) and any(any(element) for element in commitment) and any(proof), f"{case['name']}: a zero field")
    check(int.from_bytes(proof[:8], "little") >= Q, f"{case['name']}: the proof opens with a canonical word")
    check(encode_bundle(sizes["version"], state, commitment, proof) == data, f"{case['name']}: encoding")
    check(decode_bundle(sizes, data) == (state, commitment, proof), f"{case['name']}: decoding")
    accepts_exactly(decode_bundle, sizes, data, sizes["state_width"] + D * sizes["kappa"])
    return data


def body_words(data, count):
    return [int.from_bytes(data[5 + 8 * i:13 + 8 * i], "little") for i in range(count) if len(data) >= 13 + 8 * i]


def classes(case, sizes, data, error, commitments, bundles):
    """The rejection classes `data` belongs to under the case's decoder."""
    decoder = case["decoder"]
    own, other = (commitments, bundles) if decoder == "commitment" else (bundles, commitments)
    found = {(decoder, error)}
    framed = len(data) >= 5 and data[:3] == MAGIC
    if len(data) >= 5 and data[:3] != MAGIC:
        found.add((decoder, "bad magic"))
    if framed and data[3] in RETIRED:
        found.add((decoder, "retired", data[3]))
    if data in other:
        found.add((decoder, "other kind"))
    if error == "Version":
        found.add((decoder, "version", case["found"]))
    if any(data == good[:-1] for good in own):
        found.add((decoder, "truncated by one"))
    if any(data[:-1] == good for good in own):
        found.add((decoder, "trailing byte"))
    if error == "NonCanonical":
        state = sizes["state_width"] if decoder == "bundle" else 0
        words = body_words(data, state + D * sizes["kappa"])
        if Q in words[:state]:
            found.add((decoder, "state word q"))
        if Q in words[state:]:
            found.add((decoder, "commitment word q"))
    return found


REQUIRED = (
    {("commitment", error) for error in ERRORS} | {("bundle", error) for error in ERRORS}
    | {("commitment", "retired", kind) for kind in (1, 2, 4, 10, 16)}
    | {("commitment", "version", 0), ("commitment", "version", 2), ("bundle", "version", 3)}
    | {("bundle", "retired", 16), ("bundle", "state word q")}
    | {(decoder, name) for decoder in ("commitment", "bundle")
       for name in ("bad magic", "other kind", "truncated by one", "trailing byte", "commitment word q")}
)


def check_reject(case, commitments, bundles):
    keys(case, "name decoder bytes error " + SIZES, "found")
    check(case["decoder"] in ("commitment", "bundle") and case["error"] in ERRORS, f"{case['name']}: fields")
    check(("found" in case) == (case["error"] == "Version"), f"{case['name']}: found")
    if "found" in case:
        check(type(case["found"]) is int and 0 <= case["found"] <= 255, f"{case['name']}: found byte")
    sizes = sizes_of(case)
    data = hexadecimal(case["bytes"])
    decode = decode_commitment if case["decoder"] == "commitment" else decode_bundle
    check(rejection(decode, sizes, data) == (case["error"], case.get("found")), f"{case['name']}: error")
    return classes(case, sizes, data, case["error"], commitments, bundles)


def main():
    raw = (ROOT / PATH).read_bytes()
    data = json.loads(raw, object_pairs_hook=no_dup_keys)
    keys(data, "schema theorems q commitment_cases bundle_cases reject_cases")
    check(data["schema"] == SCHEMA, "schema")
    check(data["theorems"] == THEOREMS, "Lean theorems")
    check(data["q"] == str(Q), "modulus")
    checked = [check_commitment(case) for case in data["commitment_cases"]]
    commitments = [encoded for encoded, _ in checked]
    check(len(commitments) == 4, f"expected 4 commitment cases, got {len(commitments)}")
    for profile in PROFILES:
        seen = set().union(*(words for case, (_, words) in zip(data["commitment_cases"], checked) if case["profile"] == profile))
        check({0, 1, Q - 1} <= seen, f"{profile}: commitment edge words")
    bundles = [check_bundle(case) for case in data["bundle_cases"]]
    check(len(bundles) == 2, f"expected 2 bundle cases, got {len(bundles)}")
    check({case["version"] for case in data["bundle_cases"]} == {1, 2}, "bundle versions")
    names = [case["name"] for group in ("commitment_cases", "bundle_cases", "reject_cases") for case in data[group]]
    check(len(set(names)) == len(names), "case names")
    reject_cases = data["reject_cases"]
    check(len(reject_cases) == 40, f"expected 40 reject cases, got {len(reject_cases)}")
    distinct = {(c["decoder"], c["profile"], c["bytes"]) for c in reject_cases}
    check(len(distinct) == len(reject_cases), "duplicate reject input")
    check({c["profile"] for c in reject_cases} == set(PROFILES), "reject profiles")
    found = set().union(*(check_reject(case, commitments, bundles) for case in reject_cases))
    check(REQUIRED <= found, f"missing rejection classes {sorted(map(str, REQUIRED - found))}")
    check(parse(MANIFEST.read_text()).get(PATH) == hashlib.sha256(raw).hexdigest(), "manifest pin")
    print(f"wire_envelope: {len(commitments)} commitments, {len(bundles)} bundles, "
          f"{len(reject_cases)} rejections and manifest match")


if __name__ == "__main__":
    main()
