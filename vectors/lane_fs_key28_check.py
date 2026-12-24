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
        if z.words[-1] < 128 and op[1] in NONCE_LABELS:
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


THEOREMS = [
    "ProtogaLattice.Protocols.eval_ncPoly",
    *("ProtogaLattice.Exec." + name for name in (
        "sum_balDigit",
        "Septenary.septenary_balDigits", "LaneLayoutC.coeff_encodeLaneCBase_lane",
        "LaneLayoutC.decodeLaneCBase_encodeLaneCBase", "LaneLayoutC.infNorm_encodeLaneCBase_le",
        "RqC.toRq_commit", "toSpec_laneScCBase", "toSpec_laneHonestClaimsCBase",
        "toLaneAcc_laneOut_honestBase", "laneFsProof_msgs", "Circuit.q15Passes_iff",
        "Circuit.Key28.decode_encode", "Circuit.Key28.passes_iff", "Circuit.v2Key28FsVerify_bound",
        "LaneKey.decode_encode", "LaneKey.canonical", "LaneKey.disjoint",
    ))
]


def edge_cases():
    for width in (1, 22, 23):
        reach = (7**width - 1) // 2
        inputs = [0, 1, -1, 3, -3, reach, -reach, reach + 1, -reach - 1, Q // 2, -(Q // 2)]
        for x in dict.fromkeys(inputs):
            v = x % Q
            centred = cc.centred(v)
            clamped = max(-reach, min(reach, centred))
            digits = encode(clamped % Q)["digits"][:width]
            digits[0] += centred - clamped
            low = encode(v)["digits"][:width]
            yield {"input": str(x), "value": v, "width": width, "digits": digits,
                   "low_digits": low, "outside": int(abs(centred) > reach)}


def codec_cases(app, pp):
    def u32(x):
        return x.to_bytes(4, "little")

    def u64(x):
        return x.to_bytes(8, "little")

    terms = [dict(t, coeff=int(t["coeff"])) for t in app["terms"]]
    public = [[dict(c, val=int(c["val"])) for c in cells if cc.is_public(app, c["col"])]
              for cells in app["matrices"]]
    summary = u32(len(public)) + u32(len(terms))
    for term in terms:
        summary += u64(term["coeff"]) + u32(len(term["mats"])) + b"".join(map(u32, term["mats"]))
    summary += u32(app["w"])
    for cells in public:
        summary += u32(len(cells))
        for cell in cells:
            summary += u32(cell["row"]) + u32(cell["col"]) + u64(cell["val"])
    for version in range(1, 5):
        bound = 27 if version > 2 else 128
        bs = b"PGL" + bytes([11, version]) + u32(16) + u32(4) + u32(64)
        if version > 2:
            bs += u64(bound)
        bs += u32(2) + u32(4) + summary + b"".join(map(u64, pp))
        yield {"version": version, "protocol": "full" if version % 2 else "compact",
               "hex": bs.hex(), "decoded": {
                   "kappa": 16, "nc_b": 4, "max_folds": 64, "op_bound": bound,
                   "log_m": 2, "log_cols": 4, "s": len(public), "state_width": app["w"],
                   "terms": terms, "public_cells": public, "pp": pp}}


def decode_lane_key(protocol, raw):
    pos = 0

    def take(n):
        nonlocal pos
        if n > len(raw) - pos:
            raise ValueError("truncated lane key")
        pos += n
        return raw[pos - n:pos]

    def u32():
        return int.from_bytes(take(4), "little")

    def u64():
        return int.from_bytes(take(8), "little")

    def field():
        w = u64()
        if w >= Q:
            raise ValueError("non-canonical field word")
        return w

    header = take(5)
    if header[:4] != b"PGL\x0b":
        raise ValueError("bad magic or kind")
    v = header[4]
    if protocol == "full":
        if v not in (1, 3):
            raise ValueError("wrong full version")
    elif protocol == "compact":
        if v not in (2, 4):
            raise ValueError("wrong compact version")
    else:
        raise ValueError("unknown protocol")
    bounded = v in (3, 4)
    kappa, nc_b, max_folds = u32(), u32(), u32()
    op_bound = u64() if bounded else 128
    if (op_bound != 128) != bounded:
        raise ValueError("op_bound version mismatch")
    ell1, ellz = u32(), u32()
    s, n_terms = u32(), u32()
    terms = []
    for _ in range(n_terms):
        coeff = field()
        deg = u32()
        mats = [u32() for _ in range(deg)]
        terms.append({"coeff": coeff, "mats": mats})
    w = u32()
    public_cells = []
    for _ in range(s):
        n_cells = u32()
        cells = [{"row": u32(), "col": u32(), "val": field()} for _ in range(n_cells)]
        public_cells.append(cells)
    pp = [field() for _ in range(4)]
    if pos != len(raw):
        raise ValueError("trailing lane key bytes")
    if not (1 <= kappa <= 17 and nc_b in (1, 2, 4) and 1 <= max_folds <= 2**16 and op_bound in (27, 128)):
        raise ValueError("invalid profile")
    if not (1 <= ell1 and ell1 + 6 <= 30 and 1 <= ellz <= 30 and 2 * w < 2**ellz and s > 0 and n_terms > 0):
        raise ValueError("invalid CCS dimensions")
    for term in terms:
        if not term["mats"] or any(m >= s for m in term["mats"]):
            raise ValueError("invalid term")
    for cells in public_cells:
        for cell in cells:
            if not (cell["row"] < 2**(6 + ell1) and 1 <= cell["col"] <= 2 * w):
                raise ValueError("invalid public cell")
    return {
        "kappa": kappa, "nc_b": nc_b, "max_folds": max_folds, "op_bound": op_bound,
        "log_m": ell1, "log_cols": ellz, "s": s, "state_width": w,
        "terms": terms, "public_cells": public_cells, "pp": pp,
    }


def lane_key_reject_cases(keys):
    for k in keys:
        raw = bytes.fromhex(k["hex"])
        proto = k["protocol"]
        other = "compact" if proto == "full" else "full"
        if decode_lane_key(proto, raw) != k["decoded"]:
            raise ValueError(f"lane key decode mismatch v{k['version']}")
        other_err = "wrong compact version" if other == "compact" else "wrong full version"
        try:
            decode_lane_key(other, raw)
        except ValueError as err:
            if str(err) != other_err:
                raise ValueError(f"lane key v{k['version']} under {other}: got {err!r}, want {other_err!r}")
        else:
            raise ValueError(f"lane key v{k['version']} unexpectedly decoded under {other}")
    full, compact = (bytes.fromhex(k["hex"]) for k in keys[2:])
    cases = {
        "bad_magic": (b"\0" + full[1:], {"full": "bad magic or kind", "compact": "bad magic or kind"}),
        "wrong_kind": (full[:3] + bytes([12]) + full[4:], {"full": "bad magic or kind", "compact": "bad magic or kind"}),
        "version_0": (full[:4] + b"\0" + full[5:], {"full": "wrong full version", "compact": "wrong compact version"}),
        "version_5": (full[:4] + bytes([5]) + full[5:], {"full": "wrong full version", "compact": "wrong compact version"}),
        "bad_op_bound_v3": (full[:17] + (42).to_bytes(8, "little") + full[25:], {"full": "invalid profile", "compact": "wrong compact version"}),
        "bad_op_bound_v4": (compact[:17] + bytes(8) + compact[25:], {"full": "wrong full version", "compact": "invalid profile"}),
        "truncated": (full[:-1], {"full": "truncated lane key", "compact": "wrong compact version"}),
        "trailing_byte": (full + b"\0", {"full": "trailing lane key bytes", "compact": "wrong compact version"}),
        "non_canonical_word": (full[:-8] + Q.to_bytes(8, "little"), {"full": "non-canonical field word", "compact": "wrong compact version"}),
        "bad_kappa_0": (full[:5] + bytes(4) + full[9:], {"full": "invalid profile", "compact": "wrong compact version"}),
        "bad_kappa_18": (full[:5] + (18).to_bytes(4, "little") + full[9:], {"full": "invalid profile", "compact": "wrong compact version"}),
        "bad_nc_b_3": (full[:9] + (3).to_bytes(4, "little") + full[13:], {"full": "invalid profile", "compact": "wrong compact version"}),
    }
    for name, (raw, expected) in cases.items():
        for proto in ("full", "compact"):
            try:
                decode_lane_key(proto, raw)
            except ValueError as err:
                if str(err) != expected[proto]:
                    raise ValueError(f"lane key reject {name} ({proto}): got {err!r}, want {expected[proto]!r}")
            else:
                raise ValueError(f"lane key reject {name} unexpectedly decoded under {proto}")
    return [{"name": name, "hex": raw.hex()} for name, (raw, _) in cases.items()]


def round_tables(app, lanes, acc, carried, fresh, z, ch):
    """laneScCBase on the Boolean cube, combining matrix readings per coordinate."""
    omega, _ = lane.linear_equation(acc, 4)
    cols = lane.col_values(lanes, acc["u"], carried, radix=7)
    beta = ch["beta_lo"]
    twist = [lane.tw(v) for v in cc.eq_table(beta)]
    weights = [list(zip(*(lane.tw(lane.rmul(t, o)) for t in twist))) for o in omega]
    mz = [[0] * app["rows"] for _ in app["matrices"]]
    reads = [[cc.ZERO] * app["rows"] for _ in range(2)]
    for l, cells in enumerate(app["matrices"]):
        for cell in cells:
            i, j, v = cell["row"], cell["col"], int(cell["val"])
            mz[l][i] = (mz[l][i] + v * z[j]) % Q
            if not cc.is_public(app, j):
                for a in range(2):
                    w = weights[2 * (l + 1) + a]
                    for coeff, wt in zip(cols[j], w, strict=True):
                        reads[a][i] = cc.e_add(reads[a][i], cc.e_scale(v * coeff, wt))
    for i in range(app["rows"]):
        k, t = divmod(i, 64)
        bits = cc.bits(i, len(ch["alpha"]))
        hi = cc.eq_e(acc["r"][6:], bits[6:])
        eq = cc.eq_e(acc["r"], bits)
        yield (cc.eq_e(ch["alpha"], bits), (fresh[k][t], 0), *((m[i], 0) for m in mz),
               (carried[k][t], 0), weights[0][t], weights[1][t], (hi[0], 0), (hi[1], 0),
               (eq[0], 0), (eq[1], 0), reads[0][i], reads[1][i])


def check_rounds(tables, acc, ch, rounds):
    """Evaluate every degree-eight sum directly and compare the compressed messages."""
    gamma = ch["gamma"]
    square = cc.e_mul(gamma, gamma)
    claim = cc.e_mul(square, cc.derived_claim([lane.c0_of(acc), cc.zero()], ch["beta_lo"]))

    def merged(row):
        eq, w, a, b, c, s, old, k0, k1, h0, h1, r0, r1, v0, v1 = row
        gate = cc.e_sub(cc.e_mul(a, b), c)
        seventh = s
        for _ in range(6):
            seventh = cc.e_mul(seventh, s)
        front = cc.e_add(cc.nc(w, 4), cc.e_mul(gamma, cc.e_add(gate, seventh)))
        witness = cc.e_mul(old, cc.e_add(cc.e_mul(k0, h0), cc.e_mul(k1, h1)))
        matrices = cc.e_add(cc.e_mul(r0, v0), cc.e_mul(r1, v1))
        return cc.e_add(cc.e_mul(eq, front), cc.e_mul(square, cc.e_add(witness, matrices)))

    def bind(rows, point):
        return [[cc.e_add(a, cc.e_mul(point, cc.e_sub(b, a))) for a, b in zip(lo, hi, strict=True)]
                for lo, hi in zip(rows[::2], rows[1::2], strict=True)]

    for i, (msg, rho) in enumerate(zip(rounds, ch["r"], strict=True)):
        values = []
        for t in range(9):
            value = cc.ZERO
            for row in bind(tables, (t, 0)):
                value = cc.e_add(value, merged(row))
            equal(cc.replay([msg], [(t, 0)], claim), value, f"round {i} point {t}")
            values.append(value)
        if i == 0:
            first = values
        claim = cc.replay([msg], [rho], claim)
        tables = bind(tables, rho)
    return first


def check_prover(p):
    shape = profile(2)
    app = p["ccs"]
    equal([p["log_m"], app["rows"], app["cols"], p["state_width"], app["w"]], [2, 256, 16, 4, 4], "shape")
    equal(app["terms"], [{"coeff": "1", "mats": [0, 1]}, {"coeff": str(Q - 1), "mats": [2]},
                         {"coeff": "1", "mats": [3] * 7}], "CCS terms")
    require(len(app["matrices"]) == 4 and all(app["matrices"]), "nonempty gate matrices")
    head, spans = p["head"], p["spans"]
    equal([head, spans], [9, ["lane"] * 6 + ["field"]], "mixed spans")
    places = cc.span_places(1, 23, ["field"] * (head - 1) + spans)
    lanes = [[]] + [cc.span_lanes(start, width) for start, width in places]
    seed = bytes.fromhex(p["seed"])
    equal(len(seed), 32, "seed length")
    _, pp = cc.pp_digest(seed, shape.kappa, shape.m, app, shape.words, cc.span_words(head, spans))
    key = [[cc.key_element(seed, i, j) for j in range(shape.m)] for i in range(shape.kappa)]
    acc = lane.zero_acc(shape)
    carried = [cc.zero()] * shape.m
    equal(p["initial_z"][5:9], p["z"][1:5], "state continuity")
    for index, prefix in enumerate(("initial_", "")):
        z = p[prefix + "z"]
        require(len(z) == 16 and z[0] == 1 and all(0 <= v < Q for v in z), "assignment")
        require(not any(cc.ccs_rows(app, z)), "satisfied CCS")
        fresh = [cc.zero() for _ in range(shape.m)]
        for v, span in zip(z[1:], lanes[1:], strict=True):
            ds = encode(v)["digits"]
            require(not any(ds[len(span):]), "span fit")
            for (k, t), d in zip(span, ds):
                fresh[k][t] = d % Q
        stmt = {"pp": pp, "index": index, "fresh": lane.mat_vec(key, fresh), "state": z[1:9]}
        digest = lane.acc_digest(tags(shape)["acc_tag"], acc)
        proof = b"".join(x.to_bytes(8, "little") for x in p[prefix + "proof_words"])
        msgs = lane.decode_proof(shape, proof)
        require(msgs is not None, "canonical parity proof")
        ch, seeds, ns = nonce_trace(shape, stmt, digest, msgs)
        equal(p[prefix + "nonces"], ns, "first passing nonces")
        for name, seed_words, n in zip(("sigma", "delta", "alpha_fold", "c"), seeds, ns, strict=True):
            ch[name] = draw(seed_words, n)[1]
        require(lane.final_check({"app": app, "statement": stmt}, shape, ch, msgs, acc), "final check")
        parts = lane.honest_parts(shape, app, lanes, acc, carried, fresh, ch, radix=7)
        for name, part in parts.items():
            equal(msgs[name], part, name)
        tables = round_tables(app, lanes, acc, carried, fresh, z, ch)
        first = check_rounds(list(tables), acc, ch, msgs["rounds"])
        if index == 1:
            require(any(ns[:3]), "nonce retry before the last draw")
            equal(sorted(set(map(cc.centred, cc.ring_elems(fresh)))), list(range(-3, 4)), "digits")
            equal(p["statement"], dict(stmt, fresh=cc.ring_elems(stmt["fresh"])), "parity statement")
            equal(p["fresh_witness"], cc.ring_elems(fresh), "fresh witness")
            equal(p["acc_witness"], cc.ring_elems(carried), "running witness")
            equal(p["acc"], lane.acc_elements(acc), "input accumulator")
            equal(p["first_round"], first, "nine first-round evaluations")
        acc = lane.fold(shape, acc, stmt["fresh"], msgs, ch)
        c = cc.from_centred(ch["c"])
        carried = [cc.add(a, lane.rmul(c, b)) for a, b in zip(carried, fresh, strict=True)]
        equal(acc["cm"], lane.mat_vec(key, carried), "folded commitment")
    equal(p["expected_next_acc"], lane.acc_elements(acc), "next accumulator")
    return list(codec_cases(app, pp))


def check():
    values = [0, 1, Q - 1, Q // 2, Q - Q // 2, 3, Q - 3, 1234567890123456789]
    cases = [nc(w) for w in range(-4, 5)]
    equal([c["evaluation"] for c in cases], [Q - 5040] + [0] * 7 + [5040], "NC roots")
    profiles = {"key28": tags(profile()), "v1": tags(profile(19, 1, 17, 128)), "toy": tags(profile(2))}
    ternary = tags(profile(bound=1))
    for key in ("step_tag", "acc_tag"):
        require(len({tuple(p[key]) for p in [*profiles.values(), ternary]}) == 4, key)
    good, rejected = step_cases()
    file = Path(__file__).with_name("lane_fs_key28") / "radix7_step.json"
    data = json.loads(file.read_text())
    keys = check_prover(data.pop("prover_step"))
    expected = {
        "theorems": THEOREMS,
        "encode_lane_edge_cases": list(edge_cases()), "lane_key_codec_cases": keys,
        "lane_key_reject_cases": lane_key_reject_cases(keys),
        "schema": "pgl-vectors/lane_fs_key28/radix7_step/v2",
        "radix7_encode_cases": [encode(v) for v in values],
        "nc_poly_cases": cases, "step_tags": profiles,
        "honest_step": good, "reject_cases": rejected,
    }
    equal(data, expected, file.name)
    print("key28: two prover folds, 16 rounds at nine points, 31 span edges, four LaneKey versions, 12 rejected keys, "
          "NC roots, tags, one zero step and six isolated rejections verified")


if __name__ == "__main__":
    check()
