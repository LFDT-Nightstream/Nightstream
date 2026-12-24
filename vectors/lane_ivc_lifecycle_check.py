#!/usr/bin/env python3
"""Replay the one-slot lane IVC's lifecycle fixture: DR-018's state hash under v1's and the rank-16
parameter words, the reference chain of ivc/ivc_v1.json, and the zero-step and step-cap boundary.

Lean writes lane_ivc_lifecycle/lifecycle.json (formal/scripts/lane_ivc_lifecycle_vectors.lean).
This script recomputes every state hash with common_check's sponge, takes each hash's inputs from
the lane packages and ivc/ivc_v1.json, and decides each boundary case with its own rule.

The digest of U_64 is an input: it is bound by ivc_v1.json's more_steps_rehashed words, and when
Rust's final proof ivc/final_v1.bin is present it is recomputed from the proof's accumulator and
the proof's output state is compared with the hash after 64 steps."""

import hashlib
import json
from pathlib import Path

import common_check as cc
import lane_fs_check as lf
import lane_fs_key28_check as key28
import lane_package_check as lp
import package_common_check as pc
from common_check import Q

ROOT = Path(__file__).resolve().parent
REL = "lane_ivc_lifecycle/lifecycle.json"
IVC = "ivc/ivc_v1.json"
SCHEMA = "pgl-vectors/lane_ivc_lifecycle/v1"
CAP = cc.L_CAP
WIDTH = 4
THEOREMS = (["ProtogaLattice.Tests.ExecLaneIvcLifecycle.laneIvcLifecycleBoundary"]
            + ["ProtogaLattice.Exec.IVC." + name for name in (
                "LaneIVC.zero_step_accepts_iff", "LaneIVC.absent_rejects_steps",
                "LaneIVC.step_cap_rejects", "LaneIVC.presentReject_sound",
                "Kind14Verifier.zero_step_accepts_iff", "Kind14Verifier.step_cap_rejects",
                "stateHash_v1_eq", "stateHash_v1_ofDigest", "stateHash_key28_eq",
                "stateHash_key28_ofDigest")])
PROFILES = {"v1": (lf.Sizes(19, 17, 4, 7, 2, 17, WIDTH), "lane_package/fprime_v1.json"),
            "key28": (key28.profile(), "lane_package_key28/fprime_key28.json")}
STEP_COUNTS = [0, 1, 2, CAP - 1, CAP, CAP + 1]
INPUTS = ("pp", "z0", "zn", "acc_digest")
CHANGES = ["pp[0]", "pp[3]", "n", "z0[0]", "z0[3]", "zn[0]", "zn[3]",
           "acc_digest[0]", "acc_digest[3]"]
BOUNDARY = {"zero_steps": (0, "none", "accept", None),
            "zero_steps_moved": (0, "none", "reject", "steps"),
            "one_step_no_proof": (1, "none", "reject", "steps"),
            "zero_steps_with_proof": (0, "some", "reject", "steps"),
            "cap_reached": (CAP, "some", "checks", None),
            "step_cap": (CAP + 1, "some", "reject", "step/index_at_cap")}


def require(condition, message):
    if not condition:
        raise ValueError(message)


def field(value):
    require(isinstance(value, str), f"field element {value!r} is not a decimal string")
    n = int(value)
    require(0 <= n < Q and str(n) == value, f"noncanonical field element {value!r}")
    return n


def state(values, what):
    require(isinstance(values, list) and len(values) == WIDTH, f"{what}: not {WIDTH} elements")
    return [field(v) for v in values]


def count(value, what):
    require(type(value) is int and 0 <= value < 2 ** 32, f"{what}: not a step count")
    return value


def state_pattern():
    return [("absorb", b"ivc/state", 4 + 1 + 2 * WIDTH + 4),
            ("squeeze", b"ivc/digest", cc.KIND_F, WIDTH)]


def decide(n, z0, zn, proof):
    """DR-018's final verifier before any fold check: no proof is accepted exactly after 0 steps
    with z_n = z_0; a proof is rejected after 0 steps and, with its output state h_n, past the
    cap by the fold's index check."""
    if proof == "none":
        return ("accept", None) if n == 0 and zn == z0 else ("reject", "steps")
    if n == 0:
        return ("reject", "steps")
    if n > CAP:
        return ("reject", "step/index_at_cap")
    return ("checks", None)


def bumped(values, i):
    out = list(values)
    out[i] = (out[i] + 1) % Q
    return out


def changed(base, what):
    case = dict(base)
    if what == "n":
        case["n"] = base["n"] - 1
    else:
        name, index = what[:-3], int(what[-2])
        case[name] = bumped(base[name], index)
    return case


def read_case(case):
    name = case["name"]
    out = {key: state(case[key], f"{name}: {key}") for key in INPUTS + ("hash",)}
    out["n"] = count(case["n"], f"{name}: n")
    return out


def hash_of(z, case):
    return lp.state_hash(z, case["pp"], case["n"], case["z0"], case["zn"], case["acc_digest"])


def check_chain(data, ivc, ivc_raw, manifest):
    chain = data["ivc_v1_chain_check"]
    digest = hashlib.sha256(ivc_raw).hexdigest()
    require(chain["source"] == IVC and chain["source_sha256"] == digest,
            "chain: not the checked-in ivc_v1.json")
    require([line for line in manifest if line.endswith("  " + IVC)] == [f"{digest}  {IVC}"],
            f"{IVC}: manifest mismatch")
    states = [state(s, f"{IVC}: state {i}") for i, s in enumerate(ivc["states"])]
    require(ivc["steps"] == CAP and len(states) == CAP + 1, f"{IVC}: not a run of {CAP} steps")
    require((chain["steps"], chain["states"], chain["chain"]) == (CAP, CAP + 1, True),
            "chain: step and state counts")
    require(state(chain["first"], "chain: first") == states[0]
            and state(chain["last"], "chain: last") == states[CAP], "chain: first or last state")
    for i in range(CAP):
        step = pc.run_perm(states[i] + [0] * (16 - WIDTH))[1][:WIDTH]
        require(step == states[i + 1], f"{IVC}: state {i + 1} is not the chain's step of state {i}")
    require((chain["final_sha256"], chain["final_bytes"])
            == (ivc["final_sha256"], ivc["final_bytes"]), "chain: final proof pin")
    return states, state(chain["acc_digest"], "chain: acc_digest")


def rehashed(ivc):
    cases = [c for c in ivc["cases"] if c["name"] == "more_steps_rehashed"]
    require(len(cases) == 1 and cases[0]["n"] == CAP + 1
            and cases[0]["reason"] == "step/index_at_cap", f"{IVC}: more_steps_rehashed")
    edits = cases[0]["proof"]
    require(len(edits) == 1 and edits[0]["set"]["at"] == ivc["offsets"]["output_state"],
            f"{IVC}: more_steps_rehashed does not set the output state")
    return state(edits[0]["set"]["words"], f"{IVC}: more_steps_rehashed")


def final_proof(ivc, run_digest, output):
    """With Rust's final proof present: its accumulator's digest and its output state."""
    path = ROOT / "ivc" / ivc["files"]["final"]
    if not path.exists():
        return False
    proof = path.read_bytes()
    require((len(proof), hashlib.sha256(proof).hexdigest())
            == (ivc["final_bytes"], ivc["final_sha256"]), f"{path.name}: not the pinned proof")
    z = PROFILES["v1"][0]
    at = ivc["offsets"]
    acc = cc.words(proof[at["acc"]:at["input_state"]])
    require(len(acc) == lf.acc_len(z), f"{path.name}: accumulator length")
    sponge = cc.duplex(lf.tags(z)[1])
    sponge.absorb(acc)
    require(sponge.squeeze(4) == run_digest, f"{path.name}: digest of U_{CAP}")
    require(cc.words(proof[at["output_state"]:at["fresh"]]) == output,
            f"{path.name}: output state is not the hash after {CAP} steps")
    return True


def check_hashes(data, golden, states, run_digest, rehash):
    cases = {c["name"]: c for c in data["state_hash_cases"]}
    base_name = f"v1/n{CAP}"
    names = ([f"{p}/n{n}" for p in PROFILES for n in STEP_COUNTS]
             + [f"{base_name}/{c}" for c in CHANGES] + [f"key28/n{CAP}/params"])
    require([c["name"] for c in data["state_hash_cases"]] == names, "state hash case coverage")
    read = {}
    for name, case in cases.items():
        z = PROFILES[case["profile"]][0]
        read[name] = read_case(case)
        require(hash_of(z, read[name]) == read[name]["hash"], f"{name}: state hash")
    for profile, (z, package) in PROFILES.items():
        gold = golden[profile]
        for n in STEP_COUNTS:
            name = f"{profile}/n{n}"
            case = read[name]
            digest = run_digest if profile == "v1" and n > 2 else gold["digest"]
            require(cases[name]["profile"] == profile and case["n"] == n
                    and case["pp"] == gold["key"] and case["z0"] == states[0]
                    and case["zn"] == states[min(n, CAP)] and case["acc_digest"] == digest,
                    f"{name}: inputs")
            anchors = {0: (f"{package}#golden.h_in", gold["h_in"]),
                       1: (f"{package}#golden.x", gold["x"])}
            if profile == "v1":
                anchors[CAP] = ("ivc/final_v1.bin#output_state", None)
                anchors[CAP + 1] = (f"{IVC}#more_steps_rehashed", rehash)
            anchor, value = anchors.get(n, (None, None))
            require(cases[name].get("anchor") == anchor, f"{name}: anchor")
            require(value is None or case["hash"] == value, f"{name}: differs from {anchor}")
            for key in INPUTS:
                for i in range(WIDTH):
                    other = dict(case, **{key: bumped(case[key], i)})
                    require(hash_of(z, other) != case["hash"], f"{name}: {key}[{i}] is not bound")
            require(hash_of(z, dict(case, n=n + 1)) != case["hash"], f"{name}: n is not bound")
    base = read[base_name]
    inputs = {key: base[key] for key in INPUTS + ("n",)}
    for what in CHANGES:
        name = f"{base_name}/{what}"
        got = {key: read[name][key] for key in INPUTS + ("n",)}
        require((cases[name]["profile"], cases[name]["base"], cases[name]["changed"])
                == ("v1", base_name, what) and got == changed(inputs, what), f"{name}: inputs")
        require(read[name]["hash"] != base["hash"], f"{name}: hash unchanged")
    name = f"key28/n{CAP}/params"
    got = {key: read[name][key] for key in INPUTS + ("n",)}
    require((cases[name]["profile"], cases[name]["base"], cases[name]["changed"])
            == ("key28", base_name, "params") and got == inputs, f"{name}: inputs")
    require(read[name]["hash"] != base["hash"], f"{name}: hash unchanged")
    return base["hash"]


def check_boundary(data, states):
    require([c["name"] for c in data["boundary_cases"]] == list(BOUNDARY), "boundary coverage")
    ends = {"zero_steps": states[0], "zero_steps_moved": bumped(states[0], 0),
            "one_step_no_proof": states[1], "zero_steps_with_proof": states[0],
            "cap_reached": states[CAP], "step_cap": states[CAP]}
    for case in data["boundary_cases"]:
        name = case["name"]
        n, proof, result, reason = BOUNDARY[name]
        z0, zn = state(case["z0"], f"{name}: z0"), state(case["zn"], f"{name}: zn")
        require((count(case["n"], f"{name}: n"), case["proof"], z0, zn)
                == (n, proof, states[0], ends[name]), f"{name}: inputs")
        require(decide(n, z0, zn, proof) == (result, reason), f"{name}: the rule's own table")
        require((case["result"], case.get("reason")) == (result, reason), f"{name}: result")
        require(case.get("output_state") == ("rehashed" if n > CAP else None),
                f"{name}: output state")


def check(data, manifest):
    require(data["schema"] == SCHEMA and data["theorems"] == THEOREMS, "schema or theorem list")
    require((data["q"], data["cap"], data["domain"])
            == (str(Q), CAP, lp.IVC_DOMAIN.decode()), "field, cap or domain")
    require([p["name"] for p in data["profiles"]] == list(PROFILES), "profile coverage")
    golden = {}
    for entry in data["profiles"]:
        z, package = PROFILES[entry["name"]]
        tag = cc.tag(lp.IVC_DOMAIN, z.words, state_pattern())
        require((entry["params"], entry["package"]) == ([str(w) for w in z.words], package)
                and z.words[8] == CAP and z.w == WIDTH, f"{entry['name']}: parameter words")
        require(len(entry["tag"]) == 2 and [field(v) for v in entry["tag"]] == tag,
                f"{entry['name']}: tag")
        gold = json.loads((ROOT / package).read_bytes())["golden"]
        golden[entry["name"]] = {
            "key": state(gold["key"], "key"), "digest": state(gold["u0"]["digest"], "u0"),
            "z0": state(gold["z0"], "z0"), "z1": state(gold["z1"], "z1"),
            "h_in": state(gold["h_in"], "h_in"), "x": state(gold["x"], "x")}
    ivc_raw = (ROOT / IVC).read_bytes()
    ivc = json.loads(ivc_raw)
    states, run_digest = check_chain(data, ivc, ivc_raw, manifest)
    for gold in golden.values():
        require((gold["z0"], gold["z1"]) == (states[0], states[1]),
                "the run does not start at the packages' reference states")
    output = check_hashes(data, golden, states, run_digest, rehashed(ivc))
    check_boundary(data, states)
    return final_proof(ivc, run_digest, output)


def main():
    raw = (ROOT / REL).read_bytes()
    manifest = (ROOT / "MANIFEST.sha256").read_text().splitlines()
    with_proof = check(json.loads(raw), manifest)
    pins = [line for line in manifest if line.endswith("  " + REL)]
    require(pins == [f"{hashlib.sha256(raw).hexdigest()}  {REL}"], f"{REL}: manifest mismatch")
    proof = ("matches Rust's final proof" if with_proof
             else "is bound by more_steps_rehashed alone (ivc/final_v1.bin is absent)")
    print(f"{REL}: {2 * len(STEP_COUNTS) + len(CHANGES) + 1} state hashes, {CAP} chain steps and "
          f"{len(BOUNDARY)} boundary cases match; the digest of U_{CAP} {proof}")


if __name__ == "__main__":
    main()
