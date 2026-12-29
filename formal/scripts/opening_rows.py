#!/usr/bin/env python3
"""Regenerate the pinned opening rows of Lean from vectors/opening_rows/.

Each vector holds one planner schedule file and what Akita d50f700 derives and logs on it
(`vectors/opening_rows_emit.py`). This script writes one Lean module for each vector, under
`ProtogaLattice/Proofs/Compression/Opening/Pinned/`: the row's steps, its grinding sites, the
profiles of its two commitments and Akita's three size numbers.

    python3 scripts/opening_rows.py          # write the modules
    python3 scripts/opening_rows.py --check  # fail when a module differs
"""
import argparse
import json
from pathlib import Path

FORMAL = Path(__file__).resolve().parents[1]
VECTORS = FORMAL.parent / "vectors/opening_rows"
OUTPUT = FORMAL / "ProtogaLattice/Proofs/Compression/Opening/Pinned"
ROWS = {
    "one_block": ("OneBlock", "one table of `2^26` with both accumulators", "f29_p26"),
    "two_tables": ("TwoTables", "two tables of `2^25`", "f29_p25x2"),
    "one_accumulator": ("OneAccumulator", "one table of `2^25` with one accumulator", "f29_p25"),
}
PUBLIC, LENGTH, ATOMS, CHALLENGE, WORK_NONCE, WORK_CHECK, RESPONSE_NONCE = range(1, 8)
FIELD_SITE = "ProofOfWork"
SPARSE_SITE = "FoldChallengeWork"


def tokens(vector):
    """The steps of each level, in the order of the verifier's records."""
    levels, publics, payload = {}, 0, False
    for kind, _, _, level, _, _, _, _, detail, atoms, size, squeezed in vector["records"]:
        steps = levels.setdefault(level, [])
        if kind == PUBLIC:
            publics += 1
        elif kind == LENGTH:
            steps.append(("payload", vector["payload_cap"]))
            payload = True
        elif kind == ATOMS and payload:
            payload = False
        elif kind == ATOMS and atoms and size == atoms:
            steps.append(("digest", atoms))
        elif kind == ATOMS and atoms:
            if size % 8:
                raise SystemExit("an item of field elements has no whole number of words")
            steps.append(("fields", size // 8))
        elif kind == WORK_NONCE:
            steps.append(("work", detail & 0xFF))
        elif kind == RESPONSE_NONCE:
            if detail != 12:
                raise SystemExit("a fold-response nonce is not of 12 bits")
            steps.append(("response",))
        elif kind == CHALLENGE:
            steps.append(("squeeze", squeezed))
        elif kind not in (ATOMS, WORK_CHECK):
            raise SystemExit(f"no record kind {kind}")
    if sorted(levels) != list(range(len(levels))):
        raise SystemExit("the levels are not consecutive")
    return [levels[level] for level in range(len(levels))], publics


def word(step):
    return " ".join(str(part) for part in step)


def listed(steps):
    """A Lean list of steps, with a sum-check's rounds folded."""
    parts, plain, at = [], [], 0

    def flush():
        if plain:
            parts.append("[" + ", ".join(word(step) for step in plain) + "]")
            plain.clear()

    while at < len(steps):
        count = 0
        if at + 2 < len(steps) and steps[at][0] == "fields" and steps[at + 1][0] == "work" and steps[at + 2] == ("squeeze", 32):
            triple = steps[at:at + 3]
            while steps[at + 3 * count:at + 3 * count + 3] == triple:
                count += 1
        if count >= 2:
            flush()
            parts.append(f"rounds {count} {steps[at][1]} {steps[at + 1][1]}")
            at += 3 * count
        else:
            plain.append(steps[at])
            at += 1
    flush()
    return " ++\n    ".join(parts) if parts else "[]"


ITEM = {"fields": ".fields {}", "digest": ".bytes {}", "work": "grindSlot {}", "response": "responseSlot", "payload": ".bounded {} (by decide)"}


def items(steps):
    """The Lean list of the steps' items, with a sum-check's rounds folded."""
    kept = [step for step in steps if step[0] != "squeeze"]
    parts, plain, at = [], [], 0

    def flush():
        if plain:
            parts.append("[" + ", ".join(plain) + "]")
            plain.clear()

    while at < len(kept):
        count = 0
        if at + 1 < len(kept) and kept[at][0] == "fields" and kept[at + 1][0] == "work":
            while kept[at + 2 * count:at + 2 * count + 2] == kept[at:at + 2]:
                count += 1
        if count >= 2:
            flush()
            parts.append(f"roundItems {count} {kept[at][1]} {kept[at + 1][1]}")
            at += 2 * count
        else:
            plain.append(ITEM[kept[at][0]].format(*kept[at][1:]))
            if sum(len(text) + 2 for text in plain) > 80:
                flush()
            at += 1
    flush()
    return " ++\n  ".join(parts)


def split(steps, predicate):
    count = 0
    while count < len(steps) and predicate(steps[count]):
        count += 1
    return steps[:count], steps[count:]


def slot(step):
    return {"fields": f".fields {step[1]}", "digest": f".bytes {step[1]}"}[step[0]]


def level(index, steps):
    """`claims ++ levelSteps bits folds witness stages`, cut at the fold-response nonce."""
    at = steps.index(("response",))
    claims, rest = steps[:at], steps[at + 1:]
    if rest[0][0] != "work":
        raise SystemExit("no proof of work follows a fold-response nonce")
    folds, rest2 = split(rest[1:], lambda step: step[0] == "squeeze")
    witness, stages = split(rest2, lambda step: step[0] in ("fields", "digest"))
    return f"""/-- Level {index}: the claims' steps, then `levelSteps`. -/
def level{index} : List Step :=
  ({listed(claims)}) ++
  levelSteps {rest[0][1]} ({listed(folds)})
    [{", ".join(slot(step) for step in witness)}]
    ({listed(stages)})
"""


def terminal(steps, cap):
    at = steps.index(("response",))
    claims, (elements, digest), rest = steps[:at - 2], steps[at - 2:at], steps[at + 1:]
    if elements[0] != "fields" or digest != ("digest", 32) or rest[0][0] != "work" or rest[-1] != ("payload", cap):
        raise SystemExit("the terminal is not of the order of `terminalSteps`")
    folds = rest[1:-1]
    if any(step[0] != "squeeze" for step in folds):
        raise SystemExit("the terminal's fold challenges hold an item")
    return f"""/-- The terminal: the claims' steps, then `terminalSteps`. -/
def terminal : List Step :=
  terminalSteps ({listed(claims)}) {elements[1]} {rest[0][1]} ({listed(folds)}) {cap} (by decide)
"""


def sites(vector, levels):
    """The plan's proofs of work, in the plan's order, checked against the records' bits."""
    plan = []
    for run in vector["runs"]:
        if run["kind"] == FIELD_SITE:
            plan += [f"fieldSite {run['loss']} {run['grind_bits']}"] * run["multiplicity"]
        elif run["kind"] == SPARSE_SITE:
            plan += [f"sparseSite {run['set_bits']} {run['loss']} {run['grind_bits']}"] * run["multiplicity"]
    recorded = [step[1] for steps in levels for step in steps if step[0] == "work"]
    if [int(site.split()[-1]) for site in plan] != recorded:
        raise SystemExit("the plan's bits are not those of the verifier's records")
    parts, at = [], 0
    while at < len(plan):
        count = 1
        while at + count < len(plan) and plan[at + count] == plan[at]:
            count += 1
        parts.append(f"List.replicate {count} ({plan[at]})")
        at += count
    lines, line = [], "  ["
    for part in parts:
        if len(line) + len(part) > 96:
            lines.append(line.rstrip())
            line = "    "
        line += part + ", "
    lines.append(line.rstrip(", ") + "].flatten")
    return "\n".join(lines)


def profile(entry):
    p = entry["profile"]
    inner, outer = p["inner"], p["outer"]
    route = inner["matrix"]["security_route"]["Linf"]
    key = outer["matrix"]["sis_table_key"]
    if (outer["digits"]["log_basis"], outer["digits"]["num_digits"]) != (3, 22) or p["version"] != 4:
        raise SystemExit("a root profile is not of the header that `CompressedProfile.header` writes")
    blocks = p["blocks"]
    return (f"⟨⟨{p['group']['num_vars']}, "
            f"⟨{blocks['live_ring_elements_per_claim']}, {blocks['positions_per_block']}, {blocks['live_blocks']}, {p['outer_slice_count']}⟩, "
            f"{inner['digits']['log_basis']}, {inner['digits']['num_digits']}, "
            f"⟨{route['ring_dimension']}, {inner['matrix']['output_rank']}, {inner['matrix']['input_width']}, {route['coeff_linf_bound']}⟩, "
            f"⟨{key['ring_dimension']}, {outer['matrix']['output_rank']}, {outer['matrix']['input_width']}, {key['coeff_linf_bound']}⟩⟩,\n    {p['group']['num_polynomials']}⟩")


def header(text):
    data = bytes.fromhex(text)
    lines = [", ".join(str(byte) for byte in data[start:start + 16]) for start in range(0, len(data), 16)]
    return "[" + ",\n    ".join(lines) + "]"


def module(name, vector):
    namespace, title, schedule = ROWS[name]
    levels, publics = tokens(vector)
    (row,) = vector["schedule"]["rows"]
    first, main = row["schedule"]["root"]["params"]["groups"]["entries"]
    body = "\n".join(level(index, steps) for index, steps in enumerate(levels[:-1]))
    count = sum(len(steps) for steps in levels)
    chain = " ++ ".join([f"level{index}" for index in range(len(levels) - 1)] + ["terminal"])
    return f"""import ProtogaLattice.Proofs.Compression.Opening.Pinned.Steps

/-!
# The pinned opening row of the map with {title}

Generated by `formal/scripts/opening_rows.py` from `vectors/opening_rows/{name}.json`: edit
the generator. Decision record: `paper/decisions/DR-053-opening-argument-objects.md`, section 10.

The planner's schedule `{schedule}` (final table `2^29`), as Akita `{vector["akita"]}` reads
it. Its row digest is
`{vector["row_digest"]}`.
The steps are the {count} items, proofs of work and challenges that its verifier logs while it
accepts one opening of the row, in its order; the sites are its grinding plan
(`akita-params`, `derive_transcript_grinding_plan_from_public_shape`); the profiles are the
two root groups of the schedule file; the three sizes are its own
(`akita-schedules/src/runtime.rs:690-701`, `expanded_schedule_proof_bound`); the two headers
are bytes of the commitments of the measured proof of seed 1.

Not in the steps: the verifier absorbs {publics} public strings between the items.
-/

namespace ProtogaLattice.Exec.IVC.Lane.OpeningPinned.{namespace}

open ProtogaLattice.Exec.IVC.Lane.OpeningStream ProtogaLattice.Exec.IVC.Lane.OpeningVerifier
  ProtogaLattice.Exec.IVC.Lane.OpeningFinalProof

{body}
{terminal(levels[-1], vector["payload_cap"])}
def steps : List Step :=
  {chain}

/-- The items of the steps, with no challenge: what the decoder of the proof stream reads.
`OpeningPinned.Checked.items` proves it equal to `slots steps`. -/
def items : List Slot :=
  {items([step for steps in levels for step in steps])}

def sites : List (ℕ × ℕ × ℕ) :=
{sites(vector, levels)}

/-- The first commitment's profile and its group's number of polynomials. -/
def first : GroupProfile :=
  {profile(first)}

/-- The main commitment's profile and its group's number of polynomials. -/
def main : GroupProfile :=
  {profile(main)}

/-- The 215 bytes before the coefficients of the first commitment of one measured proof. -/
def firstHeader : List UInt8 :=
  {header(vector["commitment_headers"][0])}

/-- The 215 bytes before the coefficients of the main commitment of one measured proof. -/
def mainHeader : List UInt8 :=
  {header(vector["commitment_headers"][1])}

def fixed : ℕ := {vector["fixed"]}

def payload : ℕ := {vector["payload_cap"]}

def nonce : ℕ := {vector["nonce_cap"]}

end ProtogaLattice.Exec.IVC.Lane.OpeningPinned.{namespace}
"""


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--check", action="store_true")
    args = parser.parse_args()
    for name, (namespace, _, _) in ROWS.items():
        source = module(name, json.loads((VECTORS / f"{name}.json").read_text()))
        output = OUTPUT / f"{namespace}.lean"
        if args.check:
            if not output.exists() or output.read_text() != source:
                raise SystemExit(f"{output.name} differs from its vector; regenerate with scripts/opening_rows.py")
        else:
            output.write_text(source)


if __name__ == "__main__":
    main()
