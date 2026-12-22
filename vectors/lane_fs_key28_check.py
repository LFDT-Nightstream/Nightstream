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


def tags(z):
    step, acc = lane.tags(z)
    return {"words": z.words, "log_m": z.ell1, "step_tag": step, "acc_tag": acc}


def replay_step(words, nonces=None, *, acc_words=None, profile_tags=None):
    z = profile(2)
    if acc_words is not None and len(acc_words) != lane.acc_len(z):
        return None, ["bad_kappa_in_acc"], []
    if profile_tags is not None and profile_tags != tags(z):
        return None, ["wrong_radix_profile"], []
    acc = lane.zero_acc(z)
    stmt = {"pp": [1, 2, 3, 4], "index": 0, "state": [0] * 8, "fresh": acc["cm"]}
    require(stmt["index"] < z.L, "step index")
    step_tag, acc_tag = lane.tags(z)
    digest = lane.acc_digest(acc_tag, acc)
    msgs = lane.decode_proof(z, b"".join(x.to_bytes(8, "little") for x in words))
    require(msgs is not None, "noncanonical proof")
    outs = lane.run_ops(step_tag, lane.transcript(z, stmt, digest, msgs))
    ch = lane.challenges(z, stmt, step_tag, digest, msgs)
    seeds = outs[-4:]
    if nonces is None:
        nonces = [next(i for i in range(256) if spectral(seed, i)) for seed in seeds]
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
    cases = []
    j = next(i for i, seed in enumerate(seeds) if spectral(seed, 256))
    bad = next(i for i in range(256) if not spectral(seeds[0], i))
    for name, pos, nonce in (("nonce_out_of_range", j, 256), ("forged_q15_challenge", 0, bad)):
        ns = good["nonces"].copy()
        ns[pos] = nonce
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
        step, acc = lane.tags(z)
        ch = lane.challenges(z, stmt, step, lane.acc_digest(acc, lane.zero_acc(z)), msgs)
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
