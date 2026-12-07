#!/usr/bin/env python3
"""Check vectors/compressed/, v1's compressed final proof of one IVC run on the lane cube (DR-028,
unit C8; DR-030, unit H6d; without the last fold since DR-033, item 6), with an implementation
independent of Rust's.

Usage:  python3 vectors/compressed_check.py    check vectors/compressed/

`cargo run --release -p protogalattice --example compressed_vectors` writes the proof raw to
vectors/compressed/final_v1.bin and compressed_v1.json beside it. Before it checks anything this
script requires the file's length and SHA-256 to be the ones compressed_v1.json records, so the
manifest's pin on compressed_v1.json pins the proof too.

compressed_v1.json records the run of ivc/'s reference application on the lane cube from the
golden z0 for L = 64 steps (`states`), the package, pp, the seed and the SHA-256 of v1's pinned
verification key, the proof's file, length, SHA-256 and byte offsets, and cases. A case gives the
step count n, z0 and zn as indices into `states`, a list of edits of the proof applied in order
(ivc_check's, and `flip` for one byte's lowest bit, `insert` and `remove` for that many zero bytes
at an offset), whether its reason may come from Akita (`akita`), and the reason
verify_lane_ivc_compressed gives, with the argument's message as `detail`.

The proof is `PGL`, kind 15, version 1, then the run's part: U_n's words in its digest's order
(cm, r, λ⃗, μ_0, K, Ŷ, β, e and u) after two steps or more, the last fresh instance's κ commitment
ring elements and its input state; then the run's fresh sum-check, ℓ₀ + ℓ₁ rounds of kh + 1
elements of E; then the argument: each claim's named values, Eval_K and one Eval_A per matrix, 64
elements of E each, the running claim's after two steps or more, then the fresh claim's; W's
commitment and V's, each its length then its bytes; the sum-check's round count then its rounds of
4 elements; W's value, V's 4 values and the key's part; the key sum-check's round count then its
rounds of 3 elements; the key's value; the opening's length then its bytes. An element of E is two
words, a count or a length one word. The last fresh instance's output state is not in the bytes:
the verifier computes it from the statement.

This script decodes that framing strictly, in Rust's order of reads: too few bytes for a read is
`length`, a word of q or more `non_canonical`, a wrong header `header` or `version`, and bytes left
over `length`. It then runs every check that it can make without the transcript, in the
verifier's order: `run/0/steps` for n = 0 or n > L, then the decoding as `encoding/<reason>`, then
the two sum-checks' round counts against DR-028's layout on v1's pinned Akita rows for one run of
2^19 blocks, a running claim at the bound 128 (n - 1) after two steps or more and a fresh claim
without a table, then the fresh sum-check's first round, whose g(0) + g(1) must be its claimed sum
0. Each refusal is `argument/rejected` with Rust's message. Then ClaimCheck of the running claim's
named values against U_n (Implementation/Folding/Lane/Computation/Compress.lean): with u · μ_m(0) added to Eval_A of matrix m,
μ_m(0) = Σ_y eq(r, y) M_m(y, 0) over the lane cube's rows at U_n's whole point r, the named claims
satisfy Σ_a pow_a(β) row_a = e under the multipliers g = eq(λ⃗, bits(0)) + eq(λ⃗, bits(s + 1)) μ_0
on Eval_K and U_n's G_{m+1} on Eval_A. The verifier checks the fresh sum-check's later rounds,
which need the transcript, before ClaimCheck, so a failing ClaimCheck here requires the case's
reason to be `argument/rejected` with any message but the round counts'. It requires the honest
proof's round counts and lengths to be the layout's.

Akita's bytes are opaque here. This script reads the two commitments' and the opening's lengths and
takes their bytes, but never decodes them, and it does not re-implement the transcript, the fresh
sum-check's later rounds or the argument's sum-checks, whose last check is Akita's opening. So when
every check above passes, the case's reason must be `accept` or the argument's (`argument/...`), or
`encoding/non_canonical` for a case marked `akita` whose edits touch a commitment's length or
bytes, since Akita's decoder refuses that commitment. The argument's verdict on those cases is
Rust's, and this script does not check it.
"""
import hashlib
import json
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import common_check as cc  # noqa: E402
import ivc_check as ic  # noqa: E402
import lane_fs_check as lf  # noqa: E402

Q, N, L0 = cc.Q, cc.N, cc.L0
ROOT = HERE / "compressed"
KEY = HERE.parent / "crates" / "protogalattice" / "artifacts" / "key30.vk"
MAGIC, KIND, VERSION = b"PGL", 15, 1
E_WORDS, LOOKUPS, LANE_VARS = 2, 4, 6
REASONS = {"accept", "run/0/steps", "encoding/length", "encoding/header", "encoding/version",
           "encoding/non_canonical", "argument/rejected"}
ROUNDS = "a sum-check has another number of rounds"
ROUND = "a sum-check round differs from its claim"
CLAIM = "a run's named values fail its accumulator's check"
# v1's pinned Akita rows at the key's 30 variables, (W, V) (compress/akita.rs).
ROWS = [(26, 27), (27, 28), (28, 29), (29, 29), (29, 30), (30, 30)]
LOOKUP_VARS = 2


def fail(msg):
    print(f"compressed: {msg}", file=sys.stderr)
    sys.exit(1)


class Refused(Exception):
    def __init__(self, reason):
        super().__init__(reason)
        self.reason = reason


class Reader:
    """Rust's wire::Reader: reads front to back, each read whole or `length`."""

    def __init__(self, data, pos):
        self.data, self.pos = data, pos

    def take(self, n):
        if len(self.data) - self.pos < n:
            raise Refused("length")
        out = bytes(self.data[self.pos:self.pos + n])
        self.pos += n
        return out

    def words(self, n):
        ws = cc.words(self.take(8 * n))
        if any(w >= Q for w in ws):
            raise Refused("non_canonical")
        return ws

    def word(self):
        return self.words(1)[0]

    def es(self, n):
        """n elements of E, each read as two words, one at a time."""
        return [(self.word(), self.word()) for _ in range(n)]

    def count(self, words_each):
        """A count of items of `words_each` words that the bytes left can hold."""
        n = self.word()
        if n * words_each * 8 > len(self.data) - self.pos:
            raise Refused("length")
        return n

    def string(self):
        """A length, then that many bytes, undecoded."""
        start = self.pos
        return start, self.take(self.word())

    def end(self):
        if self.pos != len(self.data):
            raise Refused("length")


def decode(data, v, n):
    """The compressed final proof of one run of n >= 1 steps under the verifier v, or a reason:
    its parts and where each starts."""
    z = v.z
    if len(data) < 5 or bytes(data[:3]) != MAGIC or data[3] != KIND:
        raise Refused("header")
    if data[4] != VERSION:
        raise Refused("version")
    r, at = Reader(data, 5), {}
    at["acc"] = r.pos
    acc = []
    if n >= 2:
        for size in [z.kappa * N, 2 * z.ell, 2 * z.ell2, 2] + [2 * N] * z.s + [cc.NU * N, z.t * N, N, N]:
            acc += r.words(size)
    at["fresh"] = r.pos
    fresh = r.words(z.kappa * N)
    at["input_state"] = r.pos
    input_state = r.words(z.w)
    at["fresh_rounds"] = r.pos
    fresh_rounds = [r.es(z.k + 1) for _ in range(z.ell)]
    claims = 2 if n >= 2 else 1
    at["named"] = r.pos
    named = []
    for c in range(claims):
        if c == 1:
            at["fresh_named"] = r.pos
        named.append([r.es(N) for _ in range(1 + z.s)])
    at["witness_commitment"], witness_commitment = r.string()
    at["inverse_commitment"], inverse_commitment = r.string()
    at["rounds"] = r.pos
    rounds = [r.es(4) for _ in range(r.count(4 * E_WORDS))]
    at["witness_value"] = r.pos
    r.es(1)
    at["inverse_values"] = r.pos
    r.es(LOOKUPS)
    at["key_part"] = r.pos
    r.es(1)
    at["key_rounds"] = r.pos
    key_rounds = [r.es(3) for _ in range(r.count(3 * E_WORDS))]
    at["key_value"] = r.pos
    r.es(1)
    at["opening"], opening = r.string()
    r.end()
    return {"acc": v.accumulator(acc) if n >= 2 else None, "input_state": input_state, "fresh": cc.rings_of(fresh),
            "fresh_rounds": fresh_rounds, "named": named, "commitments": (witness_commitment, inverse_commitment),
            "rounds": rounds, "key_rounds": key_rounds, "opening": opening, "at": at}


def claim_check(v, acc, named):
    """ClaimCheck of one run's named values against its fold's output acc (Implementation/Folding/Lane/Computation/Compress.lean):
    claim l's lanes are Eval_K for l = 0 and Eval_A of matrix l - 1 plus u μ_{l-1}(0), read as ring
    elements by coordinate, and Σ_a pow_a(β) (coord_a(Σ_l G_l X̂_l) - Ŷ_a) = e under the
    multipliers g e_0 on claim 0, g = eq(λ⃗, bits(0)) + eq(λ⃗, bits(s + 1)) μ_0, and acc's G_l on
    claim l >= 1."""
    z, r = v.z, acc["r"]
    mu = []
    for rows, cols, vals in v.decider.mats:
        total = cc.ZERO
        for y, c, val in zip(rows, cols, vals):
            if c == 0:
                total = cc.e_add(total, cc.e_scale(val, cc.eq_e(cc.bits(y, len(r)), r)))
        mu.append(total)
    claims = []
    for l, family in enumerate(named):
        lanes = family if l == 0 else [cc.e_add(x, cc.e_scale(acc["u"][h], mu[l - 1])) for h, x in enumerate(family)]
        claims += [[x[0] for x in lanes], [x[1] for x in lanes]]
    weights = lf.lam_weights(acc["lam"], z.J)
    g = cc.e_add(weights[0], cc.e_mul(weights[z.s + 1], acc["mu0"]))
    G = lf.acc_multipliers(acc, z.s)
    G[0] = [g] + [cc.ZERO] * (N - 1)
    Y = lf.stack_claim(G, claims)
    e = cc.add(cc.sub(Y[0], acc["Y"][0]), lf.rmul(acc["beta"][0], cc.sub(Y[1], acc["Y"][1])))
    return e == acc["e"]


def vars_for(cells):
    """⌈log₂ cells⌉, 0 for at most one cell."""
    return max(cells - 1, 0).bit_length()


def round_counts(v, n):
    """The two sum-checks' round counts for one run of n steps: W on v1's first pinned row that
    holds its slices and V's span, and the key's 6 + ℓ₁ variables of lanes and blocks. The slices
    are the running claim's 2^ℓ₁ · 64 cells after two steps or more, with its table of
    [-128 (n - 1), 128 (n - 1)], then the fresh claim's, then the table's counts in a slice of
    2^⌈log₂(2 · 128 (n - 1) + 1)⌉ cells. V spans the witnesses with a table and L = 4 columns."""
    z = v.z
    cells = z.m * N
    if n >= 2:
        bound = (n - 1) * cc.T_EXP * (z.b - 1)
        witness, span = 2 * cells + 2 ** vars_for(2 * bound + 1), cells
    else:
        witness, span = cells, 0
    need = (vars_for(witness), vars_for(span) + LOOKUP_VARS)
    row = next((row for row in ROWS if row[0] >= need[0] and row[1] >= need[1]), None)
    return (row[0] if row else None), LANE_VARS + z.ell1


def fresh_first_round(p):
    """The fresh sum-check's first round: g(0) + g(1) = c_0 + Σ_j c_j is its claimed sum 0."""
    first = p["fresh_rounds"][0]
    total = cc.e_add(first[0], first[0])
    for c in first[1:]:
        total = cc.e_add(total, c)
    return total == cc.ZERO


class Checker:
    """The compressed final verifier's checks that need no transcript, for one run under v."""

    def __init__(self, v):
        self.v = v

    def verify(self, n, z0, zn, data):
        """The first reason with its detail; ("argument/rejected", None) when ClaimCheck fails
        after every check before it passes, which the transcript's checks may refuse first; or
        ("argument", None) when every check here passes."""
        if len(z0) != len(zn):
            return "run/0/state_width", None
        if n == 0 or n > cc.L_CAP:
            return "run/0/steps", None
        try:
            p = decode(data, self.v, n)
        except Refused as e:
            return f"encoding/{e.reason}", None
        if (len(p["rounds"]), len(p["key_rounds"])) != round_counts(self.v, n):
            return "argument/rejected", ROUNDS
        if not fresh_first_round(p):
            return "argument/rejected", ROUND
        if n >= 2 and not claim_check(self.v, p["acc"], p["named"][0]):
            return "argument/rejected", None
        return "argument", None


def edited(proof, edits):
    """The case's proof, as compressed_vectors.rs's edits make it."""
    out = bytearray(proof)
    for edit in edits:
        if edit == "cut":
            del out[-1]
        elif "flip" in edit:
            out[edit["flip"]] ^= 1
        elif "insert" in edit:
            at = edit["insert"]
            out[at["at"]:at["at"]] = bytes(at["bytes"])
        elif "remove" in edit:
            at = edit["remove"]
            del out[at["at"]:at["at"] + at["bytes"]]
        else:
            out = ic.edited(out, [edit])
    return out


def touched(edits):
    """The byte offsets the edits write."""
    out = set()
    for edit in edits:
        if edit == "cut":
            continue
        (kind, at), = edit.items()
        if kind in ("add_one", "set_q"):
            out |= set(range(at, at + 8))
        elif kind == "set":
            out |= set(range(at["at"], at["at"] + 8 * len(at["words"])))
        elif kind == "flip":
            out.add(at)
        elif kind in ("set_byte", "insert", "remove"):
            out.add(at["at"])
    return out


def check_layout(meta, p, v, errors):
    """The honest proof's offsets are compressed_v1.json's, and its counts and lengths are the
    layout's for one run of several steps: W of 27 variables, the second pinned row's (27, 28), the
    key's 6 + ℓ₁ variables of lanes and blocks, ℓ₀ + ℓ₁ fresh rounds of kh + 1 elements, two
    claims of s + 1 families of named values, and two commitments of one length."""
    if meta.get("offsets") != p["at"]:
        errors.append(f"compressed_v1.json: the offsets are {meta.get('offsets')}, the decoding gives {p['at']}")
    rounds, key_rounds = round_counts(v, meta["steps"])
    z = v.z
    want = {"rounds": rounds, "key rounds": key_rounds, "fresh rounds": [z.k + 1] * z.ell, "named families": [1 + z.s] * 2}
    have = {"rounds": len(p["rounds"]), "key rounds": len(p["key_rounds"]), "fresh rounds": [len(r) for r in p["fresh_rounds"]],
            "named families": [len(c) for c in p["named"]]}
    if have != want or rounds != 27:
        errors.append(f"the honest proof's counts are {have}, the layout gives {want}")
    w, inv = p["commitments"]
    if len(w) != len(inv):
        errors.append(f"the commitments have {len(w)} and {len(inv)} bytes")


def main(argv):
    if argv:
        print(__doc__, file=sys.stderr)
        return 2
    meta = json.loads((ROOT / "compressed_v1.json").read_text())
    final = ROOT / meta["files"]["final"]
    if not final.exists():
        fail(f"{final} is missing; write it with "
             f"`cargo run --release -p protogalattice --example compressed_vectors`")
    proof = final.read_bytes()
    digest = hashlib.sha256(proof).hexdigest()
    if (len(proof), digest) != (meta.get("final_bytes"), meta.get("final_sha256")):
        fail(f"{final} has {len(proof)} bytes and SHA-256 {digest}, compressed_v1.json records "
             f"{meta.get('final_bytes')} and {meta.get('final_sha256')}")

    errors = []
    try:
        pkg, v = ic.setup(errors)
    except ic.Mismatch as e:
        fail(str(e))
    gold = pkg["golden"]
    want = {"schema": "pgl-vectors/compressed/v3", "q": str(Q), "package": f"lane_package/{ic.META}",
            "seed": gold["seed"], "pp": gold["pp"], "files": {"final": "final_v1.bin"}, "steps": cc.L_CAP,
            "verification_key_sha256": hashlib.sha256(KEY.read_bytes()).hexdigest()}
    for key, value in want.items():
        if meta.get(key) != value:
            errors.append(f"compressed_v1.json: {key} is {meta.get(key)!r}, expected {value!r}")
    states = [cc.ints(s) for s in meta["states"]]
    if states[0] != cc.ints(gold["z0"]) or len(states) != meta["steps"] + 1:
        errors.append("compressed_v1.json: the states do not start at the golden z0")
    for k, (a, b) in enumerate(zip(states, states[1:])):
        if ic.chain(a) != b:
            errors.append(f"compressed_v1.json: state {k + 1} is not the reference rule on state {k}")

    steps = meta["steps"]
    try:
        honest = decode(proof, v, steps)
    except Refused as e:
        fail(f"the honest proof does not decode: {e.reason}")
    check_layout(meta, honest, v, errors)
    commitments = set(range(honest["at"]["witness_commitment"], honest["at"]["rounds"]))

    checker = Checker(v)
    run, _ = checker.verify(steps, states[0], states[steps], proof)
    print(f"  the run of {steps} steps: every check here passes" if run == "argument"
          else f"  the run of {steps} steps: {run}", flush=True)
    if run != "argument":
        errors.append(f"the run of {steps} steps fails {run} before the transcript's checks")
    missing = REASONS - {case["reason"] for case in meta["cases"]}
    if missing:
        errors.append(f"compressed_v1.json: no case gives {sorted(missing)}")
    unchecked = 0
    for case in meta["cases"]:
        data = edited(proof, case["proof"])
        got, detail = checker.verify(case["n"], states[case["z0"]], states[case["zn"]], data)
        said = case["reason"]
        if got == "argument/rejected" and detail is None:
            ok = said == got and case.get("detail") != ROUNDS
        elif got != "argument":
            ok = got == said and detail == case.get("detail", detail)
        elif said == "encoding/non_canonical":
            ok = case["akita"] and bool(touched(case["proof"]) & commitments)
        else:
            ok = said == "accept" or (said.startswith("argument/") and case.get("detail") not in (ROUNDS, CLAIM))
        if got == "argument":
            unchecked += 1
        print(f"  {case['name']}: {said}" + (" (after every check here passes)" if got == "argument" else ""), flush=True)
        if not ok:
            errors.append(f"compressed_v1.json {case['name']}: this script gives {got} ({detail}), the case says "
                          f"{said} ({json.dumps(case)})")
    for e in errors:
        print(e, file=sys.stderr)
    if errors:
        return 1
    print(f"compressed: {len(meta['cases'])} cases, {len(meta['cases']) - unchecked} with their reasons checked "
          f"and {unchecked} that pass every check here, before the transcript's checks and Akita; the framing, "
          f"the layout's counts, the fresh sum-check's first round and ClaimCheck on the lane cube hold, and "
          f"the states chain under the reference rule")
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
