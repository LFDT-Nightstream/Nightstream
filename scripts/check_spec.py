#!/usr/bin/env python3
"""Check SPEC.md's pin syntax and paths, and write or check its parameters table.

SPEC.md cites a Lean theorem as a pin, `` `Name` (`0123456789abcdef`) ``. Lean checks the
fingerprints (`#spec_census`); this script, which needs no Lean build, checks only that a
Lean name followed by a backticked word in parentheses has 16 lowercase hex digits there. A
word with a dot is a citation, not a pin. A backticked token with a slash that ends in a slash or a file
extension is a repository path, such as `crates/nightstream/` or `Lifecycle/XOut.lean`. It
must exist under one of BASES.

Between `<!-- params -->` and `<!-- /params -->` SPEC.md holds a table that this script
generates. Its values come from the integer equations of the Lean theorems in THEOREMS, from
the number definitions in DEFINITIONS, from the headers of the Lean-emitted bounded-depth packages
in PACKAGES and from the row counts of the Lean-emitted parity file PARITY. The header field
names come from the Lean format `Package.format` in `Export/BoundedDepth/StepPackage.lean`. Every
value needs a label in LABELS and every label a value, so the table never drops or invents a
row.

The repository has one protocol specification (`AGENTS.md`, Specs). So the script also fails when
a tracked file is in a `specs/` folder, when a Markdown file outside SPEC_FILES has "spec" in its
name, or when a Lean or Rust file cites `spec §`, the citation form of the deleted spec files.

The verifier table maps each public method to its Rust source, algorithm, pinned model claim,
open implementation obligation and Akita schedule status. The WASM application uses the memory
methods. Each claim of the Lean-emitted premise list PREMISES needs a pin in SPEC.md.

Between `<!-- papers -->` and `<!-- /papers -->` SPEC.md lists each cited paper number. A citation
in PAPER_DOCUMENTS names a protocol paper, a paper from the table or an ePrint number, then in the same sentence a kind
of ITEM and its number. Each citation needs a row, and each row a citation.

  python3 scripts/check_spec.py            check pins, paths, the table and the spec files
  python3 scripts/check_spec.py --write    rewrite the table (pins are never edited)
"""

import argparse
import json
import math
from pathlib import Path
import re
import subprocess
import sys

ROOT = Path(__file__).resolve().parents[1]
SPEC = ROOT / "SPEC.md"
FPRIME = ROOT / "formal/nightstream-fprime/NightstreamFPrime"
BASES = [ROOT, FPRIME]
ARTIFACTS = ROOT / "formal/nightstream-fprime/artifacts"
# `Export/BoundedDepth/EmitMain.lean`
PACKAGES = [(name, ARTIFACTS / f"nightstream-fprime-bounded-depth-{name}-v1.json")
            for name in ("light", "refresh")]
PARITY = ARTIFACTS / "nightstream-fprime-bounded-depth-parity-v1.json"
FORMATS = FPRIME / "Export/BoundedDepth/StepPackage.lean"
PARITY_SOURCE = FPRIME / "Export/BoundedDepth/Parity.lean"
BEGIN, END = "<!-- params -->", "<!-- /params -->"
ENTRY_BEGIN, ENTRY_END = "<!-- entry-points -->", "<!-- /entry-points -->"
PREMISES = ARTIFACTS / "nightstream-fprime-premises-v1.tsv"
ENTRY_FUNCTION = re.compile(
    r'(?:^[ \t]*|(?<=[{;}])[ \t]*)pub\s+(?:(?:const|async|unsafe|extern(?:\s+"[^"]*")?)\s+)*'
    r'fn\s+(verify\w*)\s*[<(]', re.M)
INHERENT_IMPL = re.compile(
    r"^impl(?:<[^{}\n]*>)?\s+(\w+)(?:<[^{}\n]*>)?\s*\{.*?(?=^\S|\Z)", re.M | re.S)
ENTRY_HEADER = "| Public API | Rust source | Algorithm | Model theorem | Open implementation obligation | Akita schedule admissibility |"
CIRCUIT = "crates/nightstream/src/circuit.rs"
MEMORY = "crates/nightstream/src/nebula/proving.rs"
WASM_APP = "neo_wasm::nebula::WasmApplication"
FINAL_SCHEDULE = "key20 open, key30 open (conditional 128-bit classical work)"
ENTRY_POINTS = {
    "nightstream::Verifier::verify":
        (CIRCUIT, "6", "Claims.Ivc.verifier_sound", "Rust verifier and exported relation", "Unused"),
    "nightstream::Verifier::verify_final":
        (CIRCUIT, "10", "Claims.Final.history_sound_with_akita", "Rust false-acceptance event", FINAL_SCHEDULE),
    "nightstream::nebula::Verifier::verify":
        (MEMORY, "8", "Claims.Nebula.memory_sound", "Memory program and round", "Unused"),
    "nightstream::nebula::Verifier::verify_final":
        (MEMORY, "8 and 10", "Claims.Final.memory_sound_with_akita",
         "Memory program, round and Rust false-acceptance event", FINAL_SCHEDULE),
    WASM_APP:
        ("crates/neo-wasm/src/nebula.rs", "8 and 10", None,
         "WASM program and memory round", "Four fixed sizes, final proofs only. key30 open (conditional 128-bit classical work)"),
}
SPEC_FILES = {"SPEC.md", "scripts/gpuscope/SPEC.md"}
OLD_CITATION = re.compile(r"[Ss]pec §")
PAPERS_BEGIN, PAPERS_END = "<!-- papers -->", "<!-- /papers -->"
PAPER_DOCUMENTS = [ROOT / "formal/nightstream-fprime/SECURITY_MODEL.md",
                   *sorted((ROOT / "decisions").glob("*.md")), *sorted((FPRIME / "Claims").glob("*.lean"))]
PROTOCOL_PAPERS = {"SuperNeo", "HyperNova", "Nebula", "Cyclo", "Akita"}
NUMBER = r"(?:[0-9]+|[A-Z])(?:\.[0-9]+)*"
ITEM = (r"\b(Theorem|Lemma|Definition|Construction|Section|Assumption|Corollary|Proposition|Remark|Figure"
        rf"|Appendix)s? ({NUMBER}(?:(?:,? and | to |, |/){NUMBER})*)\b")
DOCSTRING = re.compile(r"/-[-!](.*?)-/", re.S)

PIN = re.compile(r"`((?:Claims|Export|Layout|Lifecycle|Spec)\.[^`\s]*)` \(`([^`\s.]*)`\)")
FINGERPRINT = re.compile(r"[0-9a-f]{16}")
TICKED = re.compile(r"`([^`\n]+)`")
PATH = re.compile(r"[^/\s`]\S*/(\S*\.[A-Za-z][A-Za-z0-9]*)?")
HEADING = re.compile(r"^#+ .*$", re.M)

THEOREMS = [
    (FPRIME / "Spec/Profile.lean", "production_parameter_values"),
    (FPRIME / "Spec/Profile.lean", "production_norm_stages"),
    (FPRIME / "Spec/Profile.lean", "production_msis_norm_bound"),
    (FPRIME / "Lifecycle/Nifs/SelectedTestNumerator.lean", "numerator_eq"),
    (FPRIME / "Spec/Folding/Light/ErrorBudget.lean", "production_testNumerator"),
    (FPRIME / "Spec/Folding/Light/ErrorBudget.lean", "production_forkCoordinates"),
    (FPRIME / "Spec/Folding/Schedule.lean", "production_msisChainBound"),
]

DEFINITIONS = [
    (FPRIME / "Spec/Folding/Schedule.lean", "productionLightFoldCap"),
    (FPRIME / "Export/BoundedDepth/StepRelation.lean", "keyWidth"),
    (FPRIME / "Spec/Nebula/SegmentGate.lean", "secureTuples"),
    (FPRIME / "Spec/Nebula/SegmentGate.lean", "gateBits"),
]

LABELS = {
    "productionProfile.global.q": ("q", "The field modulus, `2^64 − 59`."),
    "productionProfile.global.b": ("b", "The decomposition base and the fresh norm bound."),
    "productionProfile.global.k": ("k_rho", "The decomposition digits, and the Π_DEC children."),
    "productionProfile.global.maxFresh": ("—", "The largest fresh count with `(maxFresh + k_rho)·T·(b − 1) < B` (SuperNeo v1.2 Definition 22)."),
    "productionProfile.global.expansionT": ("T", "The expansion factor of the challenge set."),
    "productionProfile.global.bigB": ("B", "The combined norm bound, `b^k_rho`."),
    "productionProfile.eta": ("η", "The cyclotomic index: `R_q = F_q[X]/Φ_η`, and `Φ_128 = X^64 + 1`."),
    "productionProfile.ringDegree": ("d", "The ring degree, `φ(η)`."),
    "productionProfile.commitmentWidth": ("κ", "The rows of the Ajtai key."),
    "productionProfile.extensionDegree": ("—", "The degree of `K` over `F_q`."),
    "productionProfile.challengeSetBitsFloor": ("—", "A floor of `log₂ |C|`."),
    "productionProfile.piRlcInputs": ("—", "The Π_RLC inputs of a refresh fold, the fresh claim and the `k_rho` Π_DEC children."),
    "productionProfile.piDecChildren": ("—", "The Π_DEC children of the accumulator that a refresh fold splits."),
    "productionProfile.ccsMatrices": ("t", "The CCS matrices."),
    "NormStage.bound productionGlobalParams .fresh": ("—", "The norm bound of a fresh witness, `b`."),
    "NormStage.bound productionGlobalParams .combined": ("—", "The norm bound of a Π_RLC parent, `B`."),
    "NormStage.bound productionGlobalParams .ambient": ("—", "The ambient bound, `q/2 + 1`."),
    "productionGlobalParams.msisNormBound": ("—", "The MSIS norm `8TB` of SuperNeo v1.2 Section 8, the chain norm at cap 0."),
    "numerator": ("—", "The numerator of the refresh fold's Π_CCS test error, `1 + k_rho` sources."),
    "ε_test": ("ε_test", "The refresh fold's Π_CCS test error, `numerator / q²`."),
    "testNumerator (shape 28) 8": ("—", "The numerator of the light fold's Π_CCS test error, 2 sources."),
    "ε_test light": ("—", "The light fold's Π_CCS test error, `testNumerator / q²`."),
    "forkCoordinates": ("—", "The `ρ` coordinates of a light fork. A refresh fork has `1 + k_rho`."),
    "msisChainBound productionGlobalParams productionLightFoldCap": ("—", "The chain MSIS norm `8T(B + cap·T·(b − 1))`."),
    "productionLightFoldCap": ("cap", "The depth at which the light circuit rejects a fold."),
    "keyWidth": ("—", "The logical width of both circuit keys, `2^26`."),
    "secureTuples": ("—", "The bound of section 7.1, rule 6 on `m_mem = R + M + N · B_ops`."),
    "gateBits": ("—", "The bits that the memory gate certifies for all segments of each fixed WASM size (section 7.1)."),
}
PROBABILITY_OVER_Q2 = {"ε_test", "ε_test light"}
HEADER_LABELS = {
    "circuit": "The circuit index: 0 light, 1 refresh.",
    "publicColumns": "The public input columns, five ring elements.",
    "width": "The source width. Every source column is below it.",
    "firstFresh": "The first fresh lowering column.",
    "sboxStart": "The first S-box output column.",
    "pieces": "The pieces, which are lowered rows, ring products and Poseidon2 blocks.",
    "witness": "Witness batches.",
    "slots": "Slot runs of the low-norm layout.",
    "application[0]": "The witness word count of the application region.",
    "application[1]": "The first local of the application region.",
    "application[2]": "The local count of the application region.",
    "application[3]": "The pieces of the application region, from the first piece.",
    "application[4]": "The fresh columns of the application region, from `firstFresh`.",
}
PARITY_LABELS = {
    "relationRows": "R1CS rows of the {} relation, from the pieces and the ring products.",
    "sboxRows": "S-box rows of the {} relation, 150 for each Poseidon2 block.",
}
for circuit in ("light", "refresh"):
    LABELS.update({f"{circuit}.{field}": ("—", meaning) for field, meaning in HEADER_LABELS.items()})
for circuit in ("light", "refresh"):
    LABELS.update({f"{circuit}.{field}": ("—", meaning.format(circuit))
                   for field, meaning in PARITY_LABELS.items()})


def rel(path):
    return path.relative_to(ROOT).as_posix()


def short(path):
    """`path` relative to the F′ Lean root when it is under it, else to the repository."""
    return path.relative_to(FPRIME).as_posix() if FPRIME in path.parents else rel(path)


def theorem_values(path, theorem):
    """The `left = number` conjuncts of `theorem`'s statement, in order."""
    text = path.read_text(encoding="utf-8")
    found = re.search(rf"^theorem {re.escape(theorem)}\s*:(.*?):=", text, re.S | re.M)
    if not found:
        sys.exit(f"spec: {rel(path)} has no theorem {theorem}")
    values = []
    for part in found.group(1).split("∧"):
        equation = re.fullmatch(r"\s*(.+?)\s*=\s*([0-9]+)\s*", part, re.S)
        if not equation:
            sys.exit(f"spec: {theorem} has a conjunct that is not `name = number`: {part.strip()!r}")
        values.append((" ".join(equation.group(1).split()), int(equation.group(2))))
    return values


def definition_value(path, name):
    """The value of `def name : Nat := number` or `def name : Nat := base ^ exponent`."""
    text = path.read_text(encoding="utf-8")
    found = re.search(rf"^def {re.escape(name)} : Nat := ([0-9]+)(?: \^ ([0-9]+))?\s*$", text, re.M)
    if not found:
        sys.exit(f"spec: {rel(path)} has no number definition {name}")
    base, exponent = found.groups()
    return int(base) ** int(exponent) if exponent else int(base)


def format_fields(structure):
    """The fields of `structure` in the order its Lean format encodes them."""
    text = FORMATS.read_text(encoding="utf-8")
    found = re.search(rf"^def {structure}\.format : Format {structure} where\s*encode := fun value =>"
                      r"\s*\.array \[(.*?)\]\s*decode", text, re.S | re.M)
    if not found:
        sys.exit(f"spec: {rel(FORMATS)} has no array encoding for {structure}")
    return re.findall(r"value\.(\w+)", found.group(1))


def nested_pair(value, count):
    """The `count` numbers of a value that `pair nat (pair nat ...)` encodes."""
    items = []
    while len(items) < count - 1:
        if not (isinstance(value, list) and len(value) == 2 and isinstance(value[0], int)):
            sys.exit("spec: an application region is not a nested pair of numbers")
        items.append(value[0])
        value = value[1]
    if not isinstance(value, int):
        sys.exit("spec: an application region does not end in a number")
    return items + [value]


def package_rows(name, path):
    """The header of a step package: its numbers, the lengths of its lists, and its application
    region (`StepPackage.Package.format`)."""
    package = json.loads(path.read_text(encoding="utf-8"))
    names = format_fields("Package")
    if not isinstance(package, list) or len(names) != len(package):
        sys.exit(f"spec: {rel(path)} has {len(package)} fields; Package encodes {len(names)}")
    found = []
    for field, value in zip(names, package):
        if field == "application":
            for index, item in enumerate(nested_pair(value, 5)):
                found.append((f"`{rel(path)}`", f"{name}.application[{index}]", item))
        elif isinstance(value, int):
            found.append((f"`{rel(path)}`", f"{name}.{field}", value))
        elif isinstance(value, list):
            found.append((f"`{rel(path)}`", f"{name}.{field}", len(value)))
        else:
            sys.exit(f"spec: {rel(path)} field {field} is not a number or a list")
    return found


def parity_rows():
    """The relation rows and the S-box rows of the light and the refresh circuit (`Parity.summary`:
    its first two entries)."""
    text = PARITY_SOURCE.read_text(encoding="utf-8")
    if not re.search(r"\.array \[\.atom rows\.length, \.atom \(150 \* blocks\.length\)", text):
        sys.exit(f"spec: {rel(PARITY_SOURCE)} no longer starts a summary with the relation rows and "
                 "the S-box rows")
    if not re.search(r"\.array \[\.atom 4, summary width light\.1 .*?,\s*summary width refresh\.1",
                     text, re.S):
        sys.exit(f"spec: {rel(PARITY_SOURCE)} no longer writes version 4, then the light and the "
                 "refresh summary")
    parity = json.loads(PARITY.read_text(encoding="utf-8"))
    if not (isinstance(parity, list) and parity[0] == 4):
        sys.exit(f"spec: {rel(PARITY)} is not a version 4 parity file")
    found = []
    for name, summary in (("light", parity[1]), ("refresh", parity[2])):
        found.append((f"`{rel(PARITY)}`", f"{name}.relationRows", summary[0]))
        found.append((f"`{rel(PARITY)}`", f"{name}.sboxRows", summary[1]))
    return found


def neg_log2_floor(numerator, denominator):
    """`−log₂(numerator/denominator)` rounded down to two decimals, exactly."""
    j = max(0, math.floor(100 * (math.log2(denominator) - math.log2(numerator))))
    power_n, power_d = numerator ** 100, denominator ** 100
    while (power_n << j) > power_d:
        j -= 1
    while (power_n << (j + 1)) <= power_d:
        j += 1
    return f"{j // 100}.{j % 100:02d}"


def rows():
    """(source, key, shown value) for every value of the table, in order."""
    found = []
    for path, theorem in THEOREMS:
        for key, value in theorem_values(path, theorem):
            found.append((f"`{short(path)}`, `{theorem}`", key, value))
    for path, name in DEFINITIONS:
        found.append((f"`{short(path)}`, `{name}`", name, definition_value(path, name)))
    lean = {key: value for _, key, value in found}
    modulus = lean["productionProfile.global.q"]
    found.append(("computed", "ε_test", (lean["numerator"], modulus ** 2)))
    found.append(("computed", "ε_test light", (lean["testNumerator (shape 28) 8"], modulus ** 2)))
    for name, path in PACKAGES:
        found.extend(package_rows(name, path))
    found.extend(parity_rows())
    return found


def table():
    found = rows()
    keys = [key for _, key, _ in found]
    if sorted(set(keys)) != sorted(keys):
        sys.exit("spec: a table key appears twice")
    if set(keys) != set(LABELS):
        sys.exit(f"spec: values and LABELS disagree: unlabelled {sorted(set(keys) - set(LABELS))}, "
                 f"labelled but absent {sorted(set(LABELS) - set(keys))}")
    lines = ["| Source | Lean | Symbol | Value | Meaning |", "|---|---|---|---|---|"]
    for source, key, value in found:
        symbol, meaning = LABELS[key]
        if key in PROBABILITY_OVER_Q2:
            numerator, denominator = value
            shown = f"{numerator}/q² ≈ 2^−{neg_log2_floor(numerator, denominator)}"
        else:
            shown = str(value)
        symbol = symbol if symbol == "—" else f"`{symbol}`"
        lines.append(f"| {source} | `{key}` | {symbol} | {shown} | {meaning} |")
    return "\n".join([
        "Generated by `scripts/check_spec.py`. Do not edit by hand: run "
        "`python3 scripts/check_spec.py --write`.",
        "",
        *lines,
        "",
        "A probability is shown as `2^−x`, where `x` is `−log₂` of the exact fraction rounded down "
        "to two decimals, so the shown bound is never below the true value.",
    ])


def section(text, position):
    heads = [heading for heading in HEADING.finditer(text) if heading.start() <= position]
    line = text.count("\n", 0, position) + 1
    return f"{heads[-1].group(0)!r} (line {line})" if heads else f"line {line}"


def pin_errors(text):
    for match in PIN.finditer(text):
        name, fingerprint = match.groups()
        if not FINGERPRINT.fullmatch(fingerprint):
            yield f"`{name}` at {section(text, match.start())} has `{fingerprint}`, not 16 hex digits"


def claims():
    return {line.split("\t")[0] for line in PREMISES.read_text(encoding="utf-8").splitlines()}


def claim_pin_errors(text):
    """Each claim has a pin, so the census sees each change of its statement."""
    pinned = {name for name, _ in PIN.findall(text)}
    for claim in sorted(claims() - pinned):
        yield (f"claim `{claim}` has no pin: cite it as `{claim}` (`0000000000000000`) where SPEC.md "
               "restates it, then run formal/nightstream-fprime/scripts/validate.sh repin")


def citations(text, citation_pattern):
    """(paper, item) for each paper number of `text`. A sentence cites the last paper that it names
    before the item."""
    text = TICKED.sub("`…`", text)
    for block in re.split(r"\n\s*\n|\n\s*(?=[-*] |\d+\. )|\|", text):
        for sentence in re.split(r"(?<=[.;!?])\s+(?=[A-Z(*`])", " ".join(block.split())):
            paper = None
            for match in citation_pattern.finditer(sentence):
                name, kind, numbers = match.groups()
                if name is not None:
                    paper = name
                elif paper:
                    yield from ((paper, f"{kind} {number}") for number in re.findall(NUMBER, numbers))


def paper_errors(text):
    """Each cited paper number is a row of the papers table, and each row is cited."""
    if text.count(PAPERS_BEGIN) != 1 or text.count(PAPERS_END) != 1:
        yield f"SPEC.md needs one {PAPERS_BEGIN} … {PAPERS_END} table"
        return
    head, rest = text.split(PAPERS_BEGIN)
    table, tail = rest.split(PAPERS_END)
    rows = {}
    for line in table.splitlines():
        cells = [cell.strip() for cell in line.strip().strip("|").split("|")]
        if len(cells) == 5 and re.fullmatch(r"\d{4}/\d+", cells[1]):
            rows[(cells[1], cells[3])] = cells[0]
    eprints = {paper: eprint for (eprint, _), paper in rows.items()}
    for paper, eprint in list(eprints.items()):
        shorthand = re.sub(r" v\d+(?:\.\d+)+$", "", paper)
        eprints.setdefault(shorthand, eprint)
    papers = [r"\bePrint \d{4}/\d+\b", *(rf"(?<!\w){re.escape(name)}(?!\w)"
              for name in sorted(PROTOCOL_PAPERS | eprints.keys(), key=len, reverse=True))]
    citation_pattern = re.compile(rf"({'|'.join(papers)})|{ITEM}")
    documents = [("SPEC.md", head + tail)]
    for path in PAPER_DOCUMENTS:
        document = path.read_text(encoding="utf-8")
        if path.suffix == ".lean":
            document = "\n\n".join(DOCSTRING.findall(document))
        documents.append((rel(path), document))
    cited = set()
    for name, document in documents:
        for paper, item in citations(document, citation_pattern):
            key = (eprints.get(paper, paper.removeprefix("ePrint ")), item)
            if key not in rows and key not in cited:
                yield f"{name} cites {paper} {item}, which is not a row of the papers table"
            cited.add(key)
    for eprint, item in sorted(rows.keys() - cited):
        yield f"the papers table lists {rows[(eprint, item)]} {item}, which no document cites"


def path_errors(text):
    for match in TICKED.finditer(text):
        token = match.group(1)
        if not PATH.fullmatch(token):
            continue
        if not any((base / token).is_dir() if token.endswith("/") else (base / token).exists()
                   for base in BASES):
            yield (f"`{token}` at {section(text, match.start())} is not a path under "
                   f"{', '.join(rel(base) or '.' for base in BASES)}")


def verifier_methods(source):
    methods = list(ENTRY_FUNCTION.finditer(source))
    if methods:
        blocks = list(INHERENT_IMPL.finditer(source))
        for method in methods:
            owner = next((block[1] for block in blocks if block.start() <= method.start() < block.end()), None)
            yield f"{owner}::{method[1]}" if owner else method[1]


def entry_point_errors(text):
    if text.count(ENTRY_BEGIN) != 1 or text.count(ENTRY_END) != 1:
        yield f"SPEC.md needs one {ENTRY_BEGIN} … {ENTRY_END} table"
        return
    table = text.split(ENTRY_BEGIN)[1].split(ENTRY_END)[0].strip().splitlines()
    if table[:2] != [ENTRY_HEADER, "|---|---|---|---|---|---|"]:
        yield "verifier entry-point table needs its six column headings"
        return
    seen = set()
    listed = claims()
    for line in table[2:]:
        cells = [cell.strip() for cell in line.strip().split("|")]
        if len(cells) != 8 or cells[0] or cells[-1]:
            yield f"malformed verifier entry-point row: {line}"
            continue
        _, api, source, algorithm, model, obligation, schedule, _ = cells
        name = api.removeprefix("`").removesuffix("`")
        if name not in ENTRY_POINTS or api != f"`{name}`":
            yield f"unknown verifier entry point {api}"
            continue
        if name in seen:
            yield f"duplicate entry point {api}"
        seen.add(name)
        path, number, claim, required, admissibility = ENTRY_POINTS[name]
        if source != f"`{path}`" or algorithm != number:
            yield f"{api} must cite `{path}` and algorithm {number}"
        if claim is None:
            if model != "No WASM instance":
                yield f"{api} has no WASM model instance"
        else:
            pin = PIN.fullmatch(model)
            if not pin or pin.group(1) != claim or claim not in listed:
                yield f"{api} must cite the pinned model theorem `{claim}` from {rel(PREMISES)}"
        if obligation != required:
            yield f"{api} must list the open implementation obligation: {required}"
        if schedule != admissibility:
            yield f"{api} must list Akita schedule admissibility: {admissibility}"
    for name in sorted(ENTRY_POINTS.keys() - seen):
        yield f"missing verifier entry point `{name}`"
    wasm_source = ROOT / ENTRY_POINTS[WASM_APP][0]
    if not re.search(r"^pub\s+struct\s+WasmApplication\b", wasm_source.read_text(encoding="utf-8"), re.M):
        yield f"`{rel(wasm_source)}` no longer defines the listed `{WASM_APP}`"
    expected = {(row[0], "::".join(api.rsplit("::", 2)[-2:])) for api, row in ENTRY_POINTS.items() if api != WASM_APP}
    actual = {(rel(source), method)
              for crate in ("nightstream", "neo-wasm")
              for source in (ROOT / "crates" / crate / "src").rglob("*.rs")
              for method in verifier_methods(source.read_text(encoding="utf-8"))}
    for path, method in sorted(actual - expected):
        yield f"`{path}` `{method}` is a public verifier without a reviewed model theorem"
    for path, method in sorted(expected - actual):
        yield f"`{path}` no longer defines the listed public verifier `{method}`"


def tracked_files():
    listing = subprocess.run(["git", "ls-files", "-z"], cwd=ROOT, capture_output=True, check=True)
    return [path for path in listing.stdout.decode("utf-8").split("\0") if path]


def layout_errors(paths):
    for path in paths:
        parts = Path(path).parts
        if "specs" in parts[:-1]:
            yield f"`{path}` is in a `specs/` folder; protocol text goes in SPEC.md (AGENTS.md, Specs)"
        elif parts[-1].lower().endswith(".md") and "spec" in parts[-1].lower() and path not in SPEC_FILES:
            yield f"`{path}` is a separate spec file; protocol text goes in SPEC.md (AGENTS.md, Specs)"


def citation_errors(files):
    for path, text in files:
        for match in OLD_CITATION.finditer(text):
            line = text.count("\n", 0, match.start()) + 1
            yield f"{path}:{line} cites `spec §`; cite a SPEC.md section or algorithm, or a Lean name"


def repository_errors():
    paths = tracked_files()
    sources = [(path, (ROOT / path).read_text(encoding="utf-8", errors="replace")) for path in paths
               if path.endswith((".lean", ".rs")) and (ROOT / path).is_file()]
    return [*layout_errors(paths), *citation_errors(sources)]


def main():
    parser = argparse.ArgumentParser(description="Check SPEC.md's pins, paths and parameters table.")
    parser.add_argument("--write", action="store_true", help="rewrite the parameters table")
    parser.add_argument("--spec", type=Path, default=SPEC, help="the spec to read (default: SPEC.md)")
    args = parser.parse_args()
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
    errors = [*pin_errors(text), *claim_pin_errors(text), *path_errors(text), *entry_point_errors(text),
              *paper_errors(text)]
    if new != text:
        errors.append("the parameters table is stale; run python3 scripts/check_spec.py --write")
    for error in errors:
        print(f"{args.spec.name}: {error}")
    repository = repository_errors()
    for error in repository:
        print(f"repository: {error}")
    if errors or repository:
        sys.exit(f"spec: {len(errors) + len(repository)} errors")
    print(f"spec: {args.spec.name} has well-formed pins, a pin for each of the {len(claims())} claims, "
          "reviewed verifier rows, existing paths, a current parameters table and cited paper rows, and no "
          "other spec file or `spec §` citation exists")


if __name__ == "__main__":
    main()
