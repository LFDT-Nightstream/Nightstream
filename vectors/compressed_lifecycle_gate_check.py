#!/usr/bin/env python3
"""Check the compressed lifecycle gate vectors with an independent gate.

The gate follows `crates/protogalattice/src` in Rust's order: the statement loop of `verify_with`
(`lifecycle/compressed/verify.rs`), the head of `CompressedFinalProof::from_bytes`
(`lifecycle/compressed/codec.rs`), then the checks of `compress::verify` and
`compress::verify_key28` before the argument's verifier (`compress/mod.rs`).
"""
import hashlib
import json
import re

from manifest import MANIFEST, ROOT, parse

PATH = "compressed_lifecycle_gate/gates.json"
SCHEMA = "pgl-vectors/compressed_lifecycle_gate/v1"
LEAN = "ProtogaLattice.Exec.CompressedLifecycleGate."
THEOREMS = [LEAN + name for name in (
    "gate_decision_iff",
    "checkStatementsGate_eq_some_iff",
    "dispatch_eq_ok_iff",
    "dispatch_eq_error_iff",
    "checkProfileGate_eq_some_iff",
    "defaultV1_refuses_key28",
    "defaultV1_refuses_key28_record",
    "optInKey28_only_recursive_key28",
    "retired_kind16_always_rejected",
    "gate_admits_registered",
)]
MAGIC = b"PGL"
GENERAL = 15
RETIRED = 16
FRESH_ONLY = 17
VERSIONS = {3: {1}, 11: {1, 2, 3, 4}, 12: {1, 2}, 13: {1, 2}, 14: {1, 2}, 15: {1, 2}, 17: {1, 2}}
SHAPE = "kappa nc_b max_folds op_bound blocks"
PROFILES = {
    "v1": (17, 2, 64, 128, 2**19),
    "key28": (16, 4, 64, 27, 2**18),
    "key28_ternary": (16, 2, 64, 27, 2**18),
    "key28_op128": (16, 4, 64, 128, 2**18),
    "v1_small": (17, 2, 64, 128, 512),
    "v1_folds32": (17, 2, 32, 128, 2**19),
    "v1_kappa16": (16, 2, 64, 128, 2**19),
    "key28_kappa17": (17, 4, 64, 27, 2**18),
}
HEX = re.compile(r"(?:[0-9a-f]{2})*")
KEYS = {
    "v1": (2**19, 17, "recursive"),
    "key28": (2**18, 16, "recursive"),
    "key28_direct": (2**18, 16, "direct"),
    "test_small": (512, 17, "recursive"),
}
ENTRIES = {"default_v1": "v1", "opt_in_key28": "key28"}
FIXTURES = {
    "compressed/final_v1.bin": ("v1", 64),
    "compression_v2_binding/kind15_key28_real.bin": ("key28", 2),
}
GROUPS = ("envelope_dispatch_cases", "profile_gate_cases", "statement_gate_cases", "fixture_cases")
MATRIX_KEYS = ("v1", "key28", "test_small")
MATRIX_KINDS = (GENERAL, RETIRED, FRESH_ONLY)
MATRIX_KAPPAS = (16, 17)
MATRIX_ACCEPTS = {
    ("default_v1", "v1", GENERAL, 17),
    ("default_v1", "v1", FRESH_ONLY, 17),
    ("opt_in_key28", "key28", GENERAL, 16),
}
CLASSES = {
    "state_width", "steps", "encoding/header", "encoding/version", "encoding/invalid",
    "argument/key_mode", "argument/key_size", "argument/run_blocks", "argument/run_profile",
}


def check(ok, label):
    if not ok:
        raise ValueError(f"compressed_lifecycle_gate: {label}")


def unique_object(pairs):
    names = [name for name, _ in pairs]
    check(len(set(names)) == len(names), f"duplicate key among {names}")
    return dict(pairs)


def keys(obj, names, optional=""):
    required = set(names.split())
    check(type(obj) is dict and required <= obj.keys() <= required | set(optional.split()),
          f"expected fields {names}")


def number(value, label):
    check(type(value) is int and value >= 0, f"{label}: a natural number")
    return value


def shape(obj):
    return tuple(number(obj[name], name) for name in SHAPE.split())


def check_run(run, label):
    keys(run, f"profile {SHAPE} version state_width direct_layout steps z0 zn")
    check(PROFILES.get(run["profile"]) == shape(run), f"{label}: profile {run['profile']}")
    check(type(run["version"]) is int and run["version"] in (1, 2), f"{label}: version")
    number(run["state_width"], f"{label}: state width")
    steps = number(run["steps"], f"{label}: steps")
    check(steps <= 0xFFFFFFFF, f"{label}: steps fits u32")
    check(type(run["direct_layout"]) is bool, f"{label}: direct layout")
    check(run["direct_layout"] == (run["nc_b"] == 2), f"{label}: direct layout matches field-column radix")
    for name in ("z0", "zn"):
        check(type(run[name]) is list, f"{label}: {name}")
        for word in run[name]:
            number(word, f"{label}: {name}")


def check_key(key, label):
    keys(key, "name blocks kappa mode")
    check(KEYS.get(key["name"]) == (key["blocks"], key["kappa"], key["mode"]), f"{label}: key")
    number(key["blocks"], f"{label}: key blocks")
    number(key["kappa"], f"{label}: key kappa")


def envelope(wire):
    if len(wire) < 5 or wire[:3] != MAGIC or wire[4] not in VERSIONS.get(wire[3], ()):
        return None
    return {"kind": wire[3], "version": wire[4]}


def statements(runs):
    for index, run in enumerate(runs):
        if len(run["z0"]) != run["state_width"] or len(run["zn"]) != run["state_width"]:
            return f"run/{index}/state_width"
        if run["steps"] == 0 or run["steps"] > run["max_folds"]:
            return f"run/{index}/steps"
    return None


def dispatch(runs, wire):
    kind = FRESH_ONLY if len(wire) > 3 and wire[3] == FRESH_ONLY else GENERAL
    version = runs[0]["version"] if runs else 1
    if any(run["version"] != version for run in runs):
        return {"ok": False, "error": "invalid"}
    if len(wire) < 5 or wire[:3] != MAGIC or wire[3] != kind:
        return {"ok": False, "error": "header"}
    if wire[4] != version:
        return {"ok": False, "error": "version", "found": wire[4]}
    direct = bool(runs) and all(
        run["steps"] == 1 and run["nc_b"] == 2 and run["direct_layout"] for run in runs)
    if kind == FRESH_ONLY and not direct:
        return {"ok": False, "error": "invalid"}
    mode = "fresh_only" if kind == FRESH_ONLY else "general"
    return {"ok": True, "mode": mode, "version": version, "body": wire[5:].hex()}


def profile(entry, key, runs):
    wanted = PROFILES[ENTRIES[entry]]
    blocks, kappa = wanted[4], wanted[0]
    if key["mode"] != "recursive":
        return "key_mode"
    if key["blocks"] != blocks or key["kappa"] != kappa:
        return "key_size"
    if any(run["blocks"] != blocks for run in runs):
        return "run_blocks"
    if any(shape(run) != wanted for run in runs):
        return "run_profile"
    return None


def gate(entry, key, runs, wire):
    """The stages' results, then the fields the gate's verdict gives a case."""
    stated, dispatched, profiled = statements(runs), dispatch(runs, wire), profile(entry, key, runs)
    if stated is not None:
        verdict = {"accepted": False, "reject_class": stated}
    elif not dispatched["ok"]:
        verdict = {"accepted": False, "reject_class": "encoding/" + dispatched["error"]}
    elif profiled is not None:
        verdict = {"accepted": False, "reject_class": "argument/" + profiled}
    else:
        verdict = {"accepted": True, "reject_class": None, "mode": dispatched["mode"],
                   "version": dispatched["version"]}
    return stated, dispatched, profiled, verdict


def check_case(case, group):
    """The case's wire and verdict, after its fields are the independent gate's."""
    fields = "name entry_point key runs wire envelope statements dispatch profile accepted reject_class"
    optional = {"profile_gate_cases": "mode version matrix", "fixture_cases": "mode version fixture"}
    keys(case, fields, optional.get(group, "mode version"))
    name = case["name"]
    check(type(name) is str and name, "case name")
    check(case["entry_point"] in ENTRIES, f"{name}: entry point")
    check_key(case["key"], name)
    check(type(case["runs"]) is list, f"{name}: runs")
    for run in case["runs"]:
        check_run(run, name)
    check(type(case["wire"]) is str and HEX.fullmatch(case["wire"]) is not None, f"{name}: wire hex")
    wire = bytes.fromhex(case["wire"])
    if "version" in case:
        check(type(case["version"]) is int and case["version"] in (1, 2), f"{name}: verdict version")
    stated, dispatched, profiled, verdict = gate(
        case["entry_point"], case["key"], case["runs"], wire)
    check(case["envelope"] == envelope(wire), f"{name}: envelope")
    check(case["statements"] == stated, f"{name}: statements, expected {stated}")
    check(case["dispatch"] == dispatched, f"{name}: dispatch, expected {dispatched}")
    check(case["profile"] == profiled, f"{name}: profile gate, expected {profiled}")
    found = {field: case[field] for field in ("accepted", "reject_class", "mode", "version")
             if field in case}
    check(found == verdict, f"{name}: verdict, expected {verdict}")
    check(type(case["accepted"]) is bool, f"{name}: accepted")
    return wire, verdict


def reject_class(verdict):
    """A reject class without its run index."""
    name = verdict["reject_class"]
    if name is None:
        return None
    return name.split("/", 2)[2] if name.startswith("run/") else name


def check_dispatch_cases(cases):
    admitted, headers, versions = set(), [], set()
    for case in cases:
        wire, _ = check_case(case, "envelope_dispatch_cases")
        check(case["statements"] is None, f"{case['name']}: a dispatch case passes its statements")
        result = case["dispatch"]
        if result["ok"]:
            admitted.add((wire[3], result["version"]))
        elif result["error"] == "header":
            headers.append(wire)
        elif result["error"] == "version":
            versions.add(result["found"])
    wanted = {(kind, version) for kind in (GENERAL, FRESH_ONLY) for version in (1, 2)}
    check(wanted <= admitted, "kinds 15 and 17 at versions 1 and 2")
    kinds = {wire[3] for wire in headers if len(wire) >= 5 and wire[:3] == MAGIC}
    check({3, 11, 13, 14, RETIRED} <= kinds, "the retired kind and the wrong kinds")
    check(not kinds & {GENERAL, FRESH_ONLY}, "a header refusal of an active kind")
    check(any(len(wire) >= 5 and wire[:3] != MAGIC for wire in headers), "a bad magic")
    check(any(0 < len(wire) < 5 for wire in headers), "a truncated header")
    check(any(len(wire) == 0 for wire in headers), "an empty wire")
    check({0, 3} <= versions, "versions 0 and 3")
    errors = {case["dispatch"].get("error") for case in cases}
    check({"header", "version", "invalid"} <= errors, "each dispatch error")


def check_profile_cases(cases):
    cells = {}
    for case in cases:
        wire, verdict = check_case(case, "profile_gate_cases")
        name = case["name"]
        check(case["statements"] is None, f"{name}: a profile case passes its statements")
        if "matrix" not in case:
            continue
        cell = case["matrix"]
        keys(cell, "key_profile kind run_kappa")
        at = (case["entry_point"], cell["key_profile"], cell["kind"], cell["run_kappa"])
        check(at not in cells, f"{name}: a repeated matrix cell")
        check(case["key"]["name"] == cell["key_profile"], f"{name}: the cell's key")
        check(wire == MAGIC + bytes([cell["kind"], 1]), f"{name}: the cell's wire")
        check([run["kappa"] for run in case["runs"]] == [cell["run_kappa"]], f"{name}: the cell's run")
        check(case["runs"][0]["profile"] == {17: "v1", 16: "key28"}[cell["run_kappa"]],
              f"{name}: the cell's run profile")
        check(verdict["accepted"] == (at in MATRIX_ACCEPTS), f"{name}: the cell's admission")
        if cell["kind"] == RETIRED:
            check(verdict["reject_class"] == "encoding/header", f"{name}: the retired kind")
        cells[at] = verdict
    wanted = {(entry, key, kind, kappa) for entry in ENTRIES for key in MATRIX_KEYS
              for kind in MATRIX_KINDS for kappa in MATRIX_KAPPAS}
    check(set(cells) == wanted, "the profile matrix's cells")
    found = {case["profile"] for case in cases}
    check({None, "key_mode", "key_size", "run_blocks", "run_profile"} <= found,
          "each profile gate verdict")
    isolated_rank = {
        case["entry_point"] for case in cases
        if case["profile"] == "run_profile" and len(case["runs"]) == 1
        and case["runs"][0]["blocks"] == case["key"]["blocks"]
        and case["runs"][0]["kappa"] != case["key"]["kappa"]
    }
    check(isolated_rank == set(ENTRIES), "isolated same-block wrong-rank cases for both entry points")
    return len(cells)


def check_statement_cases(cases):
    seen = set()
    for case in cases:
        _, verdict = check_case(case, "statement_gate_cases")
        runs = case["runs"]
        if not runs:
            seen.add("no runs")
        if case["statements"] is not None:
            index = int(case["statements"].split("/")[1])
            seen.add("a later run" if index else "the first run")
            seen.add(reject_class(verdict))
        for run in runs[:1]:
            if run["steps"] == 0 and len(run["z0"]) == len(run["zn"]) == run["state_width"]:
                check(case["statements"] == "run/0/steps", f"{case['name']}: a run of no steps")
                seen.add("no steps, same endpoints" if run["z0"] == run["zn"]
                         else "no steps, other endpoints")
            if run["steps"] == run["max_folds"] + 1:
                seen.add("one step too many")
            if run["steps"] == run["max_folds"] and case["statements"] is None:
                seen.add("the last step")
    wanted = {"no runs", "the first run", "a later run", "state_width", "steps",
              "no steps, same endpoints", "no steps, other endpoints", "one step too many",
              "the last step"}
    check(wanted <= seen, f"missing statement cases {sorted(wanted - seen)}")


def check_fixture_cases(cases):
    accepted = set()
    for case in cases:
        wire, verdict = check_case(case, "fixture_cases")
        name = case["name"]
        check(case.get("fixture") in FIXTURES, f"{name}: fixture")
        profile_name, steps = FIXTURES[case["fixture"]]
        check([(run["profile"], run["steps"], run["version"]) for run in case["runs"]]
              == [(profile_name, steps, 1)], f"{name}: the fixture's run")
        check(len(wire) == 5, f"{name}: a fixture case replaces the header")
        head = (ROOT / case["fixture"]).read_bytes()[:5]
        if verdict["accepted"]:
            check(wire == head, f"{name}: the committed proof's header")
            accepted.add(case["fixture"])
    check(accepted == set(FIXTURES), "each committed proof is admitted once or more")
    check(len(cases) == 17, f"expected 17 fixture cases, got {len(cases)}")


def main():
    raw = (ROOT / PATH).read_bytes()
    data = json.loads(raw, object_pairs_hook=unique_object)
    keys(data, "schema theorems profiles keys " + " ".join(GROUPS))
    check(data["schema"] == SCHEMA, "schema")
    check(data["theorems"] == THEOREMS, "Lean theorems")
    keys(data["profiles"], " ".join(PROFILES))
    for name, numbers in PROFILES.items():
        keys(data["profiles"][name], SHAPE)
        check(shape(data["profiles"][name]) == numbers, f"profile {name}")
    check(type(data["keys"]) is list and [key.get("name") for key in data["keys"]] == list(KEYS),
          "keys")
    for key in data["keys"]:
        check_key(key, "keys")
    for group in GROUPS:
        check(type(data[group]) is list and data[group], group)
    names = [case["name"] for group in GROUPS for case in data[group]]
    check(len(set(names)) == len(names), "case names")
    check_dispatch_cases(data["envelope_dispatch_cases"])
    cells = check_profile_cases(data["profile_gate_cases"])
    check_statement_cases(data["statement_gate_cases"])
    check_fixture_cases(data["fixture_cases"])
    verdicts = [gate(case["entry_point"], case["key"], case["runs"], bytes.fromhex(case["wire"]))[3]
                for group in GROUPS for case in data[group]]
    found = {reject_class(verdict) for verdict in verdicts}
    check(CLASSES | {None} <= found, f"missing reject classes {sorted(CLASSES - found)}")
    modes = {(verdict["mode"], verdict["version"]) for verdict in verdicts if verdict["accepted"]}
    check(modes == {(mode, version) for mode in ("general", "fresh_only") for version in (1, 2)},
          "each admitted mode and version")
    check(len(names) == 133, f"expected 133 total cases, got {len(names)}")
    check(parse(MANIFEST.read_text()).get(PATH) == hashlib.sha256(raw).hexdigest(), "manifest pin")
    print(f"compressed_lifecycle_gate: {len(names)} cases, {cells} matrix cells and manifest match")


if __name__ == "__main__":
    main()
