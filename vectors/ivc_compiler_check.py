#!/usr/bin/env python3
"""Replay four-word source programs, their lane blocks and DR-018 cell placement."""

import hashlib
import json
from pathlib import Path

from common_check import Q, ccs_rows, ccs_words

ROOT = Path(__file__).resolve().parent
REL = "ivc_compiler/compiler.json"
MODEL = "ProtogaLattice.Exec.IVC.CompilerModel."
THEOREMS = [
    "ProtogaLattice.Tests.ExecCompiler.compilerCompatibilityBridge",
    MODEL + "Program.readSource_canonical",
    MODEL + "LaneBlockCompiler.write_complete",
    MODEL + "LaneBlockCompiler.extract_sound",
    "ProtogaLattice.Exec.Circuit.satC_compile_iff",
    "ProtogaLattice.Exec.decodeCCS_ccsWords",
    "ProtogaLattice.Exec.Memory.MemoryApp.blockCells_wellFormed",
    "ProtogaLattice.Exec.Circuit.v1_laneAssembleCells",
]
PROGRAMS = {"constant_add": (0, [0, 1]), "mul_advice": (1, [2]),
            "polynomial": (1, [2, 1, 0, 1]), "shift": (0, [])}
TERMS = [{"coeff": "1", "mats": [0, 1]}, {"coeff": str(Q - 1), "mats": [2]},
         {"coeff": "1", "mats": [3] * 7}]


def require(ok, message):
    if not ok:
        raise ValueError(message)


def strings(xs):
    return list(map(str, xs))


def numbers(xs):
    values = list(map(int, xs))
    require(strings(values) == xs and all(x >= 0 for x in values), "noncanonical words")
    return values


def source(ws):
    if len(ws) < 6:
        return None
    advice, count, *rest = ws
    gates = []
    for i in range(count):
        if len(rest) < 2:
            return None
        op = rest[0]
        if op == 0 and rest[1] < Q:
            gates.append(rest[:2])
            rest = rest[2:]
        elif op in (1, 2) and len(rest) >= 3 and max(rest[1:3]) < 4 + advice + i:
            gates.append(rest[:3])
            rest = rest[3:]
        else:
            return None
    if len(rest) != 4 or max(rest) >= 4 + advice + count:
        return None
    return advice, gates, rest


def decode_ccs(ws, rows, cols, matrices):
    """decodeCCS takes its dimensions from the type and skips the first three words."""
    it = iter(ws[3:])
    terms, mats = [], []
    try:
        for _ in range(next(it)):
            coeff = next(it)
            indices = [next(it) for _ in range(next(it))]
            if coeff >= Q or any(i >= matrices for i in indices):
                return None
            terms.append({"coeff": str(coeff), "mats": indices})
        for _ in range(matrices):
            cells = []
            for _ in range(next(it)):
                r, c, v = next(it), next(it), next(it)
                if r >= rows or c >= cols or v >= Q:
                    return None
                cells.append(cell(r, c, v))
            mats.append(cells)
    except StopIteration:
        return None
    tail = list(it)
    if len(tail) > 1 or tail == [0]:
        return None
    return dict(rows=rows, cols=cols, w=tail[0] if tail else 0, matrices=mats, terms=terms)


def cell(r, c, v):
    return {"row": r, "col": c, "val": str(v % Q)}


def column(i):
    return i + (1 if i < 4 else 5)


def compile_block(advice, gates, outputs):
    a, b, c = [], [], []
    for i, gate in enumerate(gates):
        result = 9 + advice + i
        if gate[0] == 2:
            a.append(cell(i, column(gate[1]), 1))
            b.append(cell(i, column(gate[2]), 1))
            c.append(cell(i, result, 1))
        else:
            coeffs = {}
            if gate[0] == 0:
                coeffs[0] = gate[1]
            else:
                for wire in gate[1:]:
                    col = column(wire)
                    coeffs[col] = coeffs.get(col, 0) + 1
            c.extend(cell(i, j, v) for j, v in sorted(coeffs.items()) if v)
            c.append(cell(i, result, -1))
    for j, wire in enumerate(outputs):
        r = len(gates) + j
        c.extend(sorted([cell(r, column(wire), 1), cell(r, 5 + j, -1)], key=lambda t: t["col"]))
    return dict(rows=8, cols=16, w=4, matrices=[a, b, c, []], terms=TERMS)


def assembly(app):
    package = dict(rows=8192, cols=128, w=4, matrices=[[cell(0, 1, 1)], [], [], []], terms=TERMS)
    mats = []
    for head, block in zip(package["matrices"], app["matrices"], strict=True):
        placed = head.copy()
        for t in block:
            c = t["col"]
            col = 0 if c == 0 else 26 + c - 1 if c <= 8 else 41 + c - 9
            placed.append(cell(1 + t["row"], col, int(t["val"])))
        mats.append(placed)
    return package, dict(package, matrices=mats)


def check_witness(app, step, z, sat, where):
    rows = [i for i, value in enumerate(ccs_rows(app, z)) if value]
    require(step["assignment"] == strings(z) and step["sat"] is sat and sat == (not rows)
            and step["failing_rows"] == rows, f"{where} assignment or failing rows")


def check_step(name, app, program, step):
    count, gates, outputs = program
    inputs, advice = numbers(step["inputs"]), numbers(step["advice"])
    require(len(inputs) == 4 and len(advice) == count and all(x < Q for x in inputs + advice)
            and all(advice), f"{name} inputs or advice")
    wires = inputs + advice
    for gate in gates:
        if gate[0] == 0:
            value = gate[1]
        else:
            x, y = wires[gate[1]], wires[gate[2]]
            value = x + y if gate[0] == 1 else x * y
        wires.append(value % Q)
    ys = [wires[i] for i in outputs]
    require(step["outputs"] == strings(ys), f"{name} evaluation")
    z = [1] + inputs + ys + wires[4:]
    mutations = [(0, "constant")] if any(g[0] == 0 and g[1] for g in gates) else []
    mutations += [(i, "output") for i in range(5, 9)]
    mutations += [(i, "advice" if i < 9 + count else "gate") for i in range(9, len(z))]
    z.extend([0] * (app["cols"] - len(z)))
    check_witness(app, step, z, True, name)
    for reject, (i, kind) in zip(step["rejects"], mutations, strict=True):
        require((reject["column"], reject["kind"]) == (i, kind), f"{name} mutation at {i}")
        changed = z.copy()
        changed[i] = (changed[i] + 1) % Q
        check_witness(app, reject, changed, False, f"{name} column {i}")


def check_case(case):
    name = case["name"]
    program = source(numbers(case["source_words"]))
    require(program is not None, f"{name} invalid program")
    advice, gates, outputs = program
    require((advice, [g[0] for g in gates]) == PROGRAMS[name], f"{name} gate coverage")
    own = advice + len(gates)
    require((case["advice_count"], case["gate_count"], case["rows_len"], case["cols"],
             case["own_cols"]) == (advice, len(gates), len(gates) + 4, 9 + own, own),
            f"{name} block shape")
    app = compile_block(advice, gates, outputs)
    ws = ccs_words(app)
    require(case["ccs"] == dict(app, state_width=4, ccs_words=strings(ws))
            and decode_ccs(ws, 8, 16, 4) == app, f"{name} CCS")
    package, attached = assembly(app)
    require(case["package_words"] == strings(ccs_words(package))
            and case["assembled_words"] == strings(ccs_words(attached)), f"{name} placement")
    steps = case["steps"]
    require(len(steps) == 2 and steps[0]["inputs"] != steps[1]["inputs"], f"{name} steps")
    for step in steps:
        check_step(name, app, program, step)


def check_rejects(cases, key, expected, decode):
    require([case["name"] for case in cases] == list(expected), f"{key} rejection coverage")
    for case in cases:
        name = case["name"]
        ws = numbers(case[key])
        require(ws == expected[name] and decode(ws) is None, f"{key} rejection {name}")


def check(data):
    require(data["schema"] == "pgl-vectors/ivc_compiler/v1" and data["q"] == str(Q)
            and data["theorems"] == THEOREMS, "compiler schema, field or theorem list")
    cases = data["program_cases"]
    require([c["name"] for c in cases] == list(PROGRAMS), "program coverage")
    for case in cases:
        check_case(case)
    s = [0, 1, 1, 0, 1, 4, 1, 2, 3]
    check_rejects(data["source_reject_cases"], "source_words", {
        "truncated": s[:-1], "trailing": s + [0], "forward_wire": s[:4] + [4] + s[5:],
        "unknown_opcode": s[:2] + [3] + s[3:], "output_wire": s[:5] + [5] + s[6:],
        "constant_range": [0, 1, 0, Q, 4, 1, 2, 3]}, source)
    w = numbers(cases[0]["ccs"]["ccs_words"])
    check_rejects(data["ccs_reject_cases"], "ccs_words", {
        "truncated": w[:-2], "trailing": w + [1], "term_count": w[:3] + [64] + w[4:],
        "matrix_index": w[:6] + [4] + w[7:], "zero_width": w[:-1] + [0]},
        lambda ws: decode_ccs(ws, 8, 16, 4))


def main():
    raw = (ROOT / REL).read_bytes()
    check(json.loads(raw))
    pins = [line for line in (ROOT / "MANIFEST.sha256").read_text().splitlines()
            if line.endswith("  " + REL)]
    require(pins == [f"{hashlib.sha256(raw).hexdigest()}  {REL}"], f"{REL} manifest mismatch")
    print(f"{REL} matches source evaluation, compiled rows, word encodings and assembly")


if __name__ == "__main__":
    main()
