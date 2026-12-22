#!/usr/bin/env python3
"""Replay the radix-7 step, its bounded nonce draws and isolated verifier failures."""

import json
from math import prod
from pathlib import Path

import common_check as cc
import lane_fs_check as lane
from common_check import Q
from sampler_v2_check import THRESHOLDS, draw, equal, evaluations, require


def encode(x):
    n = x if x <= Q // 2 else x - Q
    digits = []
    for _ in range(23):
        n, d = divmod(n + 3, 7)
        digits.append(d - 3)
    value = sum(d * 7**i for i, d in enumerate(digits)) % Q
    require(n == 0 and value == x, "radix-7 round trip")
    return {"value": x, "digits": digits, "decoded": value}


def nc(w):
    return {"w": w, "evaluation": prod(w - i for i in range(-3, 4)) % Q}


def profile(log_m=18, bound=3, rank=16, op=27):
    z = lane.Sizes(log_m, 17, 4, 7, bound + 1, rank, 4)
    z.words = [Q, 64, rank, 2**log_m, 8, 1, 1, 2, 64, bound, 2, op]
    return z


NONCE_LABELS = {b"fold/sigma": b"fold/sigma_nonce", b"fold/delta": b"fold/delta_nonce",
                b"fold/alpha": b"fold/alpha_nonce"}


def tags(z):
    pattern = []
    for op in lane.step_pattern(z):
        pattern.append(op)
        if z.kappa == 16 and op[1] in NONCE_LABELS:
            pattern.append(("absorb", NONCE_LABELS[op[1]], 1))
    step = cc.tag(cc.STEP_DOMAIN, z.words, pattern)
    acc = cc.tag(cc.ACC_DOMAIN, z.words, lane.acc_pattern(z))
    return {"words": z.words, "log_m": z.ell1, "step_tag": step, "acc_tag": acc}


def nonce_trace(z, stmt, digest, msgs, supplied=()):
    sponge = cc.duplex(tags(z)["step_tag"])
    prefix, seeds, nonces = [], [], []
    for op in lane.transcript(z, stmt, digest, msgs):
        if op[0] == "absorb":
            sponge.absorb(op[2])
            continue
        seed = sponge.squeeze(cc.PER_SAMPLE[op[2]] * op[3])
        if op[2] != cc.KIND_C:
            prefix.append(list(zip(seed[::2], seed[1::2], strict=True)))
            continue
        i = len(seeds)
        n = supplied[i] if i < len(supplied) else next(n for n in range(256) if spectral(seed, n))
        seeds.append(seed)
        nonces.append(n)
        if op[1] in NONCE_LABELS:
            sponge.absorb([n])
    require(len(seeds) == 4, "four fold requests")
    equal(len(prefix) + len(seeds), z.ell + 8, "squeeze count")
    ch = {"alpha": prefix[0], "beta_lo": prefix[1], "gamma": prefix[2][0],
          "r": [o[0] for o in prefix[3:-1]], "lam": prefix[-1]}
    return ch, seeds, nonces


def replay_step(words, nonces=None, *, acc_words=None, profile_tags=None):
    z = profile(2)
    if acc_words is not None and len(acc_words) != lane.acc_len(z):
        return None, ["bad_kappa_in_acc"], []
    if profile_tags is not None and profile_tags != tags(z):
        return None, ["wrong_radix_profile"], []
    acc = lane.zero_acc(z)
    stmt = {"pp": [1, 2, 3, 4], "index": 0, "state": [0] * 8, "fresh": acc["cm"]}
    require(stmt["index"] < z.L, "step index")
    digest = lane.acc_digest(tags(z)["acc_tag"], acc)
    msgs = lane.decode_proof(z, b"".join(x.to_bytes(8, "little") for x in words))
    require(msgs is not None, "noncanonical proof")
    ch, seeds, nonces = nonce_trace(z, stmt, digest, msgs, nonces or ())
    failed = []
    for key, seed, n in zip(("sigma", "delta", "alpha_fold", "c"), seeds, nonces, strict=True):
        ch[key] = draw(seed, n)[1]
        if n >= 256:
            failed.append("nonce_out_of_range")
        if not spectral(seed, n):
            failed.append("forged_q15_challenge")
    app = {"matrices": [[] for _ in range(4)], "terms": [
        {"coeff": 1, "mats": [0, 1]}, {"coeff": -1, "mats": [2]}, {"coeff": 1, "mats": [3] * 7}]}
    if not lane.final_check({"app": app, "statement": stmt}, z, ch, msgs, acc):
        failed.append("fresh_sum")
    for y, v in (("Y1", "v1"), ("Y0", "v0")):
        require(lane.claim_check(ch, msgs[y], msgs[v], z.J), y)
    nxt = lane.fold(z, acc, stmt["fresh"], msgs, ch)
    return {
        "statement": dict(stmt, fresh=cc.ring_elems(stmt["fresh"])),
        "proof_words": words, "nonces": nonces, "acc": lane.acc_elements(acc),
        "expected_next_acc": lane.acc_elements(nxt),
    }, failed, seeds


def spectral(seed, n):
    return max(evaluations(draw(seed, n)[1])[2]) <= THRESHOLDS["27"]


def step_cases():
    z = profile(2)
    words = [0] * (lane.proof_len(z) // 8)
    good, failed, seeds = replay_step(words)
    equal(failed, [], "honest checks")
    for i in range(4):
        changed = good["nonces"].copy()
        changed[i] ^= 1
        _, _, replayed = replay_step(words, changed)
        equal(replayed[:i + 1], seeds[:i + 1], f"nonce {i} leaves its seed and prefix unchanged")
        for k in range(i + 1, 4):
            require(replayed[k] != seeds[k], f"nonce {i} affects seed {k}")
    cases = []
    j = next(i for i, seed in enumerate(seeds) if spectral(seed, 256))
    bad = next(i for i in range(256) if not spectral(seeds[0], i))
    for name, pos, nonce in (("nonce_out_of_range", j, 256), ("forged_q15_challenge", 0, bad)):
        ns = replay_step(words, good["nonces"][:pos] + [nonce])[0]["nonces"]
        equal(replay_step(words, ns)[1], [name], name)
        cases.append({"name": name, "nonces": ns, "proof_words": words})
    wrong = lane.acc_elements(lane.zero_acc(profile(2, rank=17)))
    equal(len(good["acc"]), lane.acc_len(z), "rank-16 accumulator length")
    equal(wrong, [0] * 64 + good["acc"], "extra commitment row")
    equal(replay_step(words, good["nonces"], acc_words=wrong)[1], ["bad_kappa_in_acc"], "rank")
    cases.append({"name": "bad_kappa_in_acc", "actual": 17, "acc": wrong})
    ternary = tags(profile(2, bound=1))
    require(ternary["step_tag"] != tags(z)["step_tag"], "wrong radix tag")
    equal(replay_step(words, good["nonces"], profile_tags=ternary)[1], ["wrong_radix_profile"], "profile")
    cases.append({"name": "wrong_radix_profile", "profile": ternary})
    for name, d in (("digit_plus4_rejected", 4), ("digit_minus4_rejected", -4)):
        forged = words.copy()
        v = 2 * sum(z.rounds())
        forged[v] = d % Q
        msgs = lane.decode_proof(z, b"".join(x.to_bytes(8, "little") for x in forged))
        stmt = dict(good["statement"], fresh=cc.rings_of(good["statement"]["fresh"]))
        digest = lane.acc_digest(tags(z)["acc_tag"], lane.zero_acc(z))
        ch, _, _ = nonce_trace(z, stmt, digest, msgs, good["nonces"])
        ct = cc.e_scale(d % Q, lane.lam_weights(ch["lam"], z.J)[0])
        y = v + 4 * z.J
        forged[y], forged[y + 64] = ct
        result, failures, _ = replay_step(forged)
        equal(failures, ["fresh_sum"], name)
        cases.append({"name": name, **nc(d), "proof_words": forged, "nonces": result["nonces"]})
    return good, cases


def check():
    values = [0, 1, Q - 1, Q // 2, Q - Q // 2, 3, Q - 3, 1234567890123456789]
    cases = [nc(w) for w in range(-4, 5)]
    equal([c["evaluation"] for c in cases], [Q - 5040] + [0] * 7 + [5040], "NC roots")
    profiles = {"key28": tags(profile()), "v1": tags(profile(19, 1, 17, 128)), "toy": tags(profile(2))}
    ternary = tags(profile(bound=1))
    for key in ("step_tag", "acc_tag"):
        require(len({tuple(p[key]) for p in [*profiles.values(), ternary]}) == 4, key)
    good, rejected = step_cases()
    expected = {
        "schema": "pgl-vectors/lane_fs_key28/radix7_step/v2",
        "radix7_encode_cases": [encode(v) for v in values],
        "nc_poly_cases": cases, "step_tags": profiles,
        "honest_step": good, "reject_cases": rejected,
    }
    file = Path(__file__).with_name("lane_fs_key28") / "radix7_step.json"
    equal(json.loads(file.read_text()), expected, file.name)
    print("key28 codec, NC roots, transcript tags and one accepted step plus six isolated rejections verified")


if __name__ == "__main__":
    check()
