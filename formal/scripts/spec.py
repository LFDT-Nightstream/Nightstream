#!/usr/bin/env python3
"""spec.py -- check SPEC.md's fingerprint pins and paths, and write or check its parameters table.

SPEC.md cites a test target as a pin, `` `Target` (`0123456789abcdef`) ``, with the fingerprint
STATUS.md gives it. A pin fails if its target is not in STATUS.md, is in more than one test
module there, or has another fingerprint now: the definitions its statement reaches changed, so the
section citing it must be reread. A backticked target name that is not a pin fails too.

A backticked token is a repository path when it has a slash, does not start with one, and ends in
a slash or a file extension, such as `vectors/stack_fs/` or `Exec/Stack/Run.lean`. It fails unless it
exists relative to the repository's root or to `formal/ProtogaLattice/`, as a directory if it ends
in a slash. A path with `*` is a glob and fails unless it matches something.

Between `<!-- params -->` and `<!-- /params -->` SPEC.md holds a table generated from
`vectors/params/v1.json`, one row per field, labelled by `LABELS`. A field without a label, or a
label without a field, is an error, so the table never drops a field.

Run from `formal/`, no build needed:

  python3 scripts/spec.py            check the pins, the paths and that the table is current
  python3 scripts/spec.py --write    rewrite the table (pins are never edited)
"""
import argparse
import json
import math
import re
import sys
from collections import defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
REPO = ROOT.parent
SPEC = REPO / "SPEC.md"
STATUS = ROOT / "STATUS.md"
PARAMS = REPO / "vectors" / "params" / "v1.json"
BEGIN, END = "<!-- params -->", "<!-- /params -->"

MODULE = re.compile(r"^## `(tests\.[A-Za-z0-9_.]+)`$")
ROW = re.compile(r"^\| `([^`]+)` \| (?:refuted by )?`[^`]+`"
                 r"(?:, (?:at an instance|for (?:every instance|its parameters)) \(type `[0-9a-f]{16}`\))? "
                 r"\| [^|]* \| [^|]* \| `([0-9a-f]{16})` \| .* \|$")
SUMMARY = re.compile(r"^- (\d+) targets in (\d+) test modules\.$", re.M)
PIN = re.compile(r"`([^`\n]+)` \(`([0-9a-f]{16})`\)")
TICKED = re.compile(r"`([^`\n]+)`")
HEADING = re.compile(r"^#+ .*$", re.M)
PATH = re.compile(r"[^/\s]\S*/(\S*\.[A-Za-z][A-Za-z0-9]*)?")
BASES = [REPO, ROOT / "ProtogaLattice"]

# The label of each field of v1.json (`ProtogaLattice/Implementation/Export/Parameters/Vectors.lean`): its JSON
# Pointer, its symbol, its kind (`int`, or `prob` for an exact fraction `p/q` below 1) and its
# meaning, in the words of the Lean definition that computes it.
LABELS = [
    ("/words/0", "q", "int", "The prime modulus, `2^64 − 59` (`Params.words`, DR-007's parameter words)."),
    ("/words/1", "N", "int", "The ring degree, `R_q = ℤ_q[X]/(X^N + 1)` (DR-022)."),
    ("/words/2", "κ", "int",
     "The height of the commitment key `A`, for fresh and accumulated witnesses."),
    ("/words/3", "m", "int", "The witness length over `R_q`."),
    ("/words/4", "n", "int",
     "The number of the matrices' claim rows: `s ν` for a CCS with `s` matrices (DR-010, DR-015)."),
    ("/words/5", "d", "int",
     "The degree of the rows the fold folds: `1` for DR-027's stacked rows at a point."),
    ("/words/6", "k", "int", "Fresh instances per fold."),
    ("/words/7", "ν", "int", "The degree of Π_NC's challenge field `F_{q^ν}` (DR-003)."),
    ("/words/8", "L", "int",
     "The most folds an accumulator takes, and so the most steps in a run: v1 has no refresh "
     "(DR-027). Lean's field is the folds between two boots, and v1 has no boot."),
    ("/words/9", "B", "int", "The norm bound of fresh witnesses."),
    ("/words/10", "B_C", "int",
     "The challenge box's half-width: coefficients in `[−B_C, B_C]`, so `|C| = (2B_C + 1)^N`."),
    ("/words/11", "T", "int", "The expansion factor: every challenge has `‖c‖_op ≤ T`."),
    ("/msis/fold/kappa", "κ", "int",
     "The fold's extraction (`Params.msis`), an MSIS instance: the rows of the key `A ∈ R_q^{κ × m}`."),
    ("/msis/fold/m", "m", "int", "The fold's extraction: the columns of `A`."),
    ("/msis/fold/N", "N", "int", "The fold's extraction: the ring degree."),
    ("/msis/fold/q", "q", "int", "The fold's extraction: the modulus."),
    ("/msis/fold/beta", "β", "int",
     "The fold's extraction: the bound `‖v‖_∞ ≤ β` of a nonzero `v` with `A v = 0`, "
     "`2(k + 1)(2T)^k γ` at the largest fold output bound."),
    ("/msis/chain/kappa", "κ", "int",
     "A run's chain, at every node of its extraction (`Params.chainMSIS`, within which the "
     "chain on the lane cube lies): the rows of `A`."),
    ("/msis/chain/m", "m", "int", "The chain: the columns of `A`."),
    ("/msis/chain/N", "N", "int", "The chain: the ring degree."),
    ("/msis/chain/q", "q", "int", "The chain: the modulus."),
    ("/msis/chain/beta", "β", "int",
     "The chain: the bound `‖v‖_∞ ≤ β`, `8TΓ = 16LT²B` without a boot, v1's largest bound."),
    ("/knowledge_errors/step", "Er(step)", "prob",
     "AFK22's `Er(k; N)` (`RoK.knowledgeError`) for DR-030's step on the lane cube "
     "(`Params.laneRoundList`): "
     "`α`, `β_lo`, `γ`, the sum-check's rounds and `λ⃗` out of `|E|`, then `σ`, `δ`, `α_f` and `c` "
     "out of `|C|`."),
    ("/knowledge_errors/step_tree_size", "K", "int",
     "The step's tree size `K = ∏_i k_i` (`RoK.treeSize`), the transcripts of a tree with its arities."),
    ("/binding/error", "ε_bind", "prob",
     "The binding route's knowledge error for one step at v1's CCS, `U/|E| + 23/|C|` for `U` "
     "units of the front end and `λ⃗` (`Params.bindStepError`, whose part over `C` bounds the "
     "step's count of `(ν + t)/|C|`)."),
    ("/binding/threshold", "τ", "prob",
     "The extractor's threshold `ε_bind + 2^{−121}` (`Params.v1BindThreshold`)."),
    ("/binding/cap", "M", "int", "The extractor's search cap, `121 · 2^{121}` samples (`Params.v1BindCap`)."),
    ("/sizes/proof_bytes", "bytes(π)", "int",
     "The step's proof in bytes on the lane cube (`Params.laneProofBits / 8`)."),
    ("/sizes/acc_elems", "elems(acc)", "int",
     "The accumulator on the lane cube in elements of `F_q` (`Params.laneAccElems`)."),
]


def targets():
    """Each target of STATUS.md, with the fingerprint of each test module it is in."""
    text = STATUS.read_text(encoding="utf-8")
    found, module, rows = defaultdict(dict), None, 0
    for n, line in enumerate(text.splitlines(), 1):
        if m := MODULE.match(line):
            module = m.group(1)
        elif line.startswith("| `"):
            m = ROW.match(line)
            if not m or module is None:
                sys.exit(f"spec: STATUS.md line {n} is a target row this script cannot read:\n{line}")
            name, fp = m.groups()
            if found[name].setdefault(module, fp) != fp:
                sys.exit(f"spec: STATUS.md gives `{name}` two fingerprints in {module}")
            rows += 1
    summary = SUMMARY.search(text)
    modules = {mod for mods in found.values() for mod in mods}
    # A row is a (target, theorem) pair: a target two theorems refute has two rows.
    if not summary or (rows, len(modules)) != (int(summary.group(1)), int(summary.group(2))):
        sys.exit(f"spec: read {rows} target rows in {len(modules)} modules from STATUS.md, but its "
                 f"Summary says {summary.group(0) if summary else 'nothing'}")
    return found


def section(text, pos):
    heads = [h for h in HEADING.finditer(text) if h.start() <= pos]
    line = text.count("\n", 0, pos) + 1
    return f"{heads[-1].group(0)!r} (line {line})" if heads else f"line {line}"


def pin_errors(text, found):
    pinned = set()
    for m in PIN.finditer(text):
        name, fp = m.groups()
        pinned.add(m.start())
        where = section(text, m.start())
        mods = found.get(name)
        if not mods:
            yield f"`{name}` at {where} is pinned but is not a target in STATUS.md"
        elif len(mods) > 1:
            yield f"`{name}` at {where} is ambiguous: STATUS.md has it in {', '.join(sorted(mods))}"
        elif fp != (now := next(iter(mods.values()))):
            yield (f"`{name}` is pinned at `{fp}` but STATUS.md now has `{now}`: its statement's "
                   f"definitions changed, so reread the section {where} and update the pin")
    for m in TICKED.finditer(text):
        name = m.group(1)
        if name in found and m.start() not in pinned:
            fps = sorted(set(found[name].values()))
            yield (f"`{name}` at {section(text, m.start())} is a target but not a pin; write "
                   + " or ".join(f"`{name}` (`{fp}`)" for fp in fps))


def path_errors(text):
    for m in TICKED.finditer(text):
        tok = m.group(1)
        if not PATH.fullmatch(tok):
            continue
        if "*" in tok:
            ok = any(next(base.glob(tok), None) for base in BASES)
        else:
            ok = any((base / tok).is_dir() if tok.endswith("/") else (base / tok).exists()
                     for base in BASES)
        if not ok:
            yield (f"`{tok}` at {section(text, m.start())} is not a path in the repository or under "
                   f"formal/ProtogaLattice/")


def leaves(x, path=""):
    if isinstance(x, dict):
        for k, v in x.items():
            yield from leaves(v, f"{path}/{k}")
    elif isinstance(x, list):
        for i, v in enumerate(x):
            yield from leaves(v, f"{path}/{i}")
    else:
        yield path, x


def neg_log2_floor(frac):
    """`−log₂(p/q)` rounded down to two decimals, exactly: the largest `x = j/100` with `2^x ≤ q/p`."""
    p, q = map(int, frac.split("/"))
    P, Q = p ** 100, q ** 100
    j = max(0, math.floor(100 * (math.log2(q) - math.log2(p))))
    while (P << j) > Q:
        j -= 1
    while (P << (j + 1)) <= Q:
        j += 1
    return f"{j // 100}.{j % 100:02d}"


def shown(kind, value, path):
    if kind == "int" and re.fullmatch(r"[0-9]+", value):
        return value
    frac = re.fullmatch(r"([0-9]+)/([0-9]+)", value)
    if kind == "prob" and frac and 0 < int(frac.group(1)) < int(frac.group(2)):
        return f"2^−{neg_log2_floor(value)}"
    sys.exit(f"spec: {PARAMS.relative_to(REPO)} {path} = {value[:40]!r} is not a {kind}")


def table():
    data = json.loads(PARAMS.read_text(encoding="utf-8"))
    fields = dict(leaves({k: v for k, v in data.items() if k != "schema"}))
    labelled = {path for path, *_ in LABELS}
    if fields.keys() != labelled:
        sys.exit(f"spec: {PARAMS.relative_to(REPO)} and LABELS disagree: unlabelled "
                 f"{sorted(fields.keys() - labelled)}, labelled but absent {sorted(labelled - fields.keys())}")
    rows = []
    for path, sym, kind, meaning in LABELS:
        meaning = meaning.replace("|", r"\|")
        rows.append(f"| `{path}` | `{sym}` | {shown(kind, fields[path], path)} | {meaning} |")
    return "\n".join([
        f"Generated by `formal/scripts/spec.py` from `{PARAMS.relative_to(REPO)}` (schema "
        f"`{data['schema']}`). Do not edit by hand: run `python3 scripts/spec.py --write` from `formal/`.",
        "",
        "| Field | Symbol | Value | Meaning |",
        "|---|---|---|---|",
        *rows,
        "",
        "Each probability is shown as `2^−x`, where `x` is `−log₂` of the file's exact fraction rounded "
        "down to two decimals, so the shown bound is never below the true value.",
    ])


def main():
    ap = argparse.ArgumentParser(description="Check SPEC.md's pins, paths and parameters table.")
    ap.add_argument("--write", action="store_true", help="rewrite the parameters table")
    ap.add_argument("--spec", type=Path, default=SPEC, help="the spec to read (default: SPEC.md)")
    args = ap.parse_args()
    if not args.spec.exists():
        sys.exit(f"spec: {args.spec} does not exist")
    text = args.spec.read_text(encoding="utf-8")
    if text.count(BEGIN) != 1 or text.count(END) != 1:
        sys.exit(f"spec: {args.spec.name} needs one {BEGIN} … {END} block")
    head, rest = text.split(BEGIN)
    _, tail = rest.split(END)
    new = f"{head}{BEGIN}\n{table()}\n{END}{tail}"
    if args.write:
        args.spec.write_text(new, encoding="utf-8")
        print(f"spec: wrote the parameters table of {args.spec.name}")
        return
    errors = [*pin_errors(text, targets()), *path_errors(text)]
    if new != text:
        errors.append("the parameters table is stale; run python3 scripts/spec.py --write")
    for e in errors:
        print(f"{args.spec.name}: {e}")
    if errors:
        sys.exit(f"spec: {len(errors)} errors")
    print(f"spec: every pin of {args.spec.name} matches STATUS.md, every path exists, and its "
          f"parameters table is current")


if __name__ == "__main__":
    main()
