#!/usr/bin/env python3
"""Check vectors/lane_run/ with an implementation independent of Lean's.

Usage:  python3 vectors/lane_run_check.py               check the files
        python3 vectors/lane_run_check.py --mutate NAME check them under one planted mutation
        python3 vectors/lane_run_check.py --self-test   each mutation in turn, each must fail

From the records alone (DR-030 sections 2 and 3, on DR-027 section 5's final check and DR-014's
state), this script re-implements the final check of an accumulator (cm, r, λ⃗, μ_0, K, Ŷ, β, e, u)
on the lane cube with a witness w: the opening A w = cm, the equation Σ_a pow_a(β) row_a = e over
the two stacked rows coord_a(Σ_l G_l · X_l(u, w)) − Ŷ_a, with the claims X_l of the lane cube at
the whole carried point r and the multipliers G of the generators (r_lo, λ⃗, μ_0, K), and the norm
bound. The step's verifier, its honest claims, the layout and the stacked rows come from
lane_fs_check.py, with its mutations; the ring and the claims' primitives from common_check.py.

For every run it starts from the zero accumulator and, step by step, checks that the layout is the
README's, that the fresh witness is the layout's encoding of a solution of the application, the
fresh commitment, the accumulator digest, every challenge, the proof's length, the step's verdict,
that the recorded values, claims and F are the proof's and the honest prover's (the readings and
stacks of the lane claims at ρ, and F = 0), recomputes the output accumulator in generator form and
the witness w + c w′, compares them with the next state, and at the end recomputes the final check
at the bound T = 128 per step. On stateCCS each step's statement holds its input state, the
previous step's output state, then its own output state, x ↦ x^4 + x^3 + x of its input. On
decide_reject.json the final check must fail on exactly the clauses the change makes fail. It also
checks DR-030's sizes at its v1, from lane_fs_check.py. It does not run the honest prover's
sum-check. Every run here has degree 2, so its rounds have k = 2b = 4 elements, the coefficient
rounds' length before DR-030 too: on these files only the sizes at v1 tell the `deg4` mutation
apart. It exits 1 on any mismatch. lane_golden_check.py calls these for the golden run.
"""
import json
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import common_check as cc  # noqa: E402
import lane_fs_check as lf  # noqa: E402

ROOT = HERE / "lane_run"
N = cc.N
FILES = {"lane_run": {"run": ("v1", 3), "decide_reject": ("v1", 11)},
         "lane_golden/poseidon2": {"run": ("v1", 1), "decide_reject": ("v1", 11)}}
# The clauses each change to the honest final state makes fail (the README's table).
FAILING = {"w_coefficient": {"opening", "equation"}, "e_changed": {"equation"},
           "u_changed": {"equation"}, "r_changed": {"equation"}, "Y_changed": {"equation"},
           "Y_u_changed": {"equation"}, "lam_changed": {"equation"}, "mu0_changed": {"equation"},
           "K_changed": {"equation"}, "cm_changed": {"opening"}, "bound_below_norm": {"norm"}}


def load(path, name, errors):
    f = json.loads((path / f"{name}.json").read_text())
    family = path.relative_to(HERE).as_posix()
    version, count = FILES[family][name]
    cc.check_header(f, f"pgl-vectors/{family}/{name}/{version}", count, errors)
    return f


def clauses(app, lanes, z, key, acc, w, bound):
    """The opening A w = cm, the equation over the stacked rows at r, and every coefficient of w,
    centred, within the bound. A witness that is not m ring elements fails the opening and the
    equation."""
    norm = all(cc.inf_norm(wj) <= bound for wj in w)
    if len(w) != z.m:
        return {"opening": False, "equation": False, "norm": norm}
    return {"opening": lf.mat_vec(key, w) == acc["cm"],
            "equation": lf.equation_holds(app, lanes, acc, w, z.s), "norm": norm}


def check_run(case, key, errors, where, bits):
    z = lf.Sizes.of_case(case)
    z.check(case, errors, where)
    lanes = lf.lanes_of(case, z)
    lf.check_layout(lanes, case["app"]["cols"], bits, errors, where)
    step_tag, acc_tag = lf.tags(z)
    acc, w = lf.zero_acc(z), [cc.zero()] * z.m
    s_in = cc.ints(case["steps"][0]["inputs"]) if z.w else []
    for k, step in enumerate(case["steps"]):
        here = f"{where} step {k}"
        if lf.acc_of(step["acc"]) != acc or step["index"] != k:
            errors.append(f"{here}: the statement is not the previous state")
        lf.check_encoding(step["fresh_z"], step["fresh_w"], case["app"], lanes, z.m, errors, here)
        fresh_w, fresh_cm = lf.rings(step["fresh_w"]), lf.rings(step["fresh_cm"])
        if lf.mat_vec(key, fresh_w) != fresh_cm:
            errors.append(f"{here}: the fresh commitment is not A w")
        stmt = {"pp": case["pp"], "index": k, "fresh": fresh_cm}
        if z.w:
            s_out = cc.ints(step["outputs"])
            if cc.ints(step["inputs"]) != s_in or len(s_out) != z.w:
                errors.append(f"{here}: the input state is not the previous output state")
            if cc.ints(step["fresh_z"])[1:1 + 2 * z.w] != s_in + s_out:
                errors.append(f"{here}: the assignment does not hold the public state")
            stmt["state"] = s_in + s_out
            s_in = s_out
        v = lf.verify(dict(case, statement=stmt), z, acc, bytes.fromhex(step["proof"]), step_tag,
                      acc_tag)
        if v["digest"] != cc.ints(step["acc_digest"]):
            errors.append(f"{here}: accumulator digest differs")
        if v["msgs"] is None or lf.challenges_json(v["ch"]) != step["challenges"] or \
                step["proof_len"] != lf.proof_len(z):
            errors.append(f"{here}: challenges or proof length differ")
            return
        if v["reason"] is not None:
            errors.append(f"{here}: the step verifier gives {v['reason']}")
            return
        msgs = v["msgs"]
        recorded = {"v1": [cc.e_of(x) for x in step["fresh_values"]],
                    "v0": [cc.e_of(x) for x in step["acc_values"]],
                    "Y1": lf.rings(step["fresh_claim"]), "Y0": lf.rings(step["acc_claim"]),
                    "F": lf.rings(step["F"])}
        if any(recorded[p] != msgs[p] for p in recorded):
            errors.append(f"{here}: the values, the claims or F differ from the proof's words")
        if lf.honest_parts(z, case["app"], lanes, acc, w, fresh_w, v["ch"]) != \
                {p: msgs[p] for p in recorded}:
            errors.append(f"{here}: the values, the claims or F are not the honest prover's")
        c = cc.from_centred(v["ch"]["c"])
        acc = v["output"]
        w = [cc.add(wj, lf.rmul(c, fj)) for wj, fj in zip(w, fresh_w)]
        if acc != lf.acc_of(step["next_acc"]) or w != lf.rings(step["next_w"]) or \
                step["next_index"] != k + 1:
            errors.append(f"{here}: the verifier's output differs from the next state")
    if acc != lf.acc_of(case["final_acc"]) or w != lf.rings(case["final_w"]):
        errors.append(f"{where}: the final state differs")
    if case["bound"] != len(case["steps"]) * cc.T_EXP * (z.b - 1):
        errors.append(f"{where}: the bound is not T = 128 per step")
    got = clauses(case["app"], lanes, z, key, acc, w, case["bound"])
    if not all(got.values()) or not case["accept"]:
        errors.append(f"{where}: the final check fails on {[n for n, v in got.items() if not v]}")


def check_runs(errors):
    f = load(ROOT, "run", errors)
    keys = {}
    for case in f["cases"]:
        where = f"run.json {case['label']}"
        key = keys[case["label"]] = [lf.rings(row) for row in case["key"]]
        check_run(case, key, errors, where, case["app_name"] in lf.BIT_APPS)
        if cc.state_width(case["app"]):
            lf.check_state_app(case["app"], errors, where)
            cc.check_chain(errors, case, lambda s: [cc.state_step(x) for x in s], where)
    return len(f["cases"]), {c["label"]: c for c in f["cases"]}, keys


def check_decide_rejects(errors, path, runs, keys):
    """The final check rejects each case on exactly the clauses its change makes fail, the case is
    not the honest final state, and every clause fails alone in some case. A case's key,
    application and layout, when it records them, must be the named run's."""
    f = load(path, "decide_reject", errors)
    alone = set()
    for case in f["cases"]:
        where = f"{path.name}/decide_reject.json {case['label']}"
        run = runs[case["run"]]
        z = lf.Sizes.of_case(run)
        key = [lf.rings(row) for row in case["key"]] if "key" in case else keys[case["run"]]
        if key != keys[case["run"]] or case.get("app", run["app"]) != run["app"] or \
                case.get("layout", run["layout"]) != run["layout"]:
            errors.append(f"{where}: the key, the application or the layout is not the run's")
        lanes = lf.lanes_of(run, z)
        acc, w = lf.acc_of(case["acc"]), lf.rings(case["w"])
        if (acc, w, case["bound"]) == (lf.acc_of(run["final_acc"]), lf.rings(run["final_w"]),
                                       run["bound"]):
            errors.append(f"{where}: the case is the honest final state")
        got = clauses(run["app"], lanes, z, key, acc, w, case["bound"])
        failing = {name for name, v in got.items() if not v}
        want = FAILING.get(case["label"])
        if case["accept"] or failing != want:
            errors.append(f"{where}: the clauses {sorted(failing)} fail, expected {want}")
        if len(failing) == 1:
            alone |= failing
        for name, v in got.items():
            if case[name] != v:
                errors.append(f"{where}: the {name} clause is {v}, the case says {case[name]}")
    if alone != {"opening", "equation", "norm"}:
        errors.append(f"{path.name}/decide_reject.json: only {sorted(alone)} fail alone")
    return len(f["cases"])


def check():
    errors = []
    lf.check_record_sizes(errors)
    n_runs, runs, keys = check_runs(errors)
    n_rej = check_decide_rejects(errors, ROOT, runs, keys)
    steps = sum(len(c["steps"]) for c in runs.values())
    return errors, (f"lane_run: {n_runs} runs ({steps} steps) chain and pass the final check; "
                    f"{n_rej} final checks reject on the expected clauses")


if __name__ == "__main__":
    sys.exit(lf.run_cli(check, sys.argv[1:]))
