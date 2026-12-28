"""Compare the DR-037 replay inventory with the current formal tree."""
from argparse import ArgumentParser
from collections import defaultdict
from pathlib import Path
import re

RETIRED = {
    "ExecDirectFresh": "CompactRegisteredSmallCreateSound CompactRegisteredWholeRunSound "
                       "RegisteredWholeRunSound WholeRunCheckpointSound",
    "ExecMemory": "RunBlockNext RunBlockRefines RunBlockSmall RunCarryWords RunFirstPlan "
                  "RunRowMeaning RunStepInvoke V1LaneRunJoined WholeRunLink",
    "ExecMemoryClose": "CloseBlockComplete CloseBlockRefines CloseBlockSmall V1LaneRunClosed",
    "ExecMemoryModel": "V1WholeRunMemoryGame V1WholeRunMemoryRound WholeRunMemoryComplete "
                       "WholeRunMemoryFraming WholeRunMemoryGame WholeRunMemoryRound WholeRunMemorySound",
    "ExecMemoryRun": "V1LaneRunComplete V1LaneRunMemory V1LaneRunMemoryBlock V1LaneRunMemoryJoined",
    "ExecMemoryRunComplete": "RunBlockComplete RunBlocksComplete RunRelationComplete",
    "ExecMemorySpans": "CloseBlockSmallFits CloseBlockSpans RunBlockSmallFits RunBlockSpans V1LaneRunSpans",
    "ExecRunCreate": "LinkedRunCreateRealSound LinkedRunCreateWireSound WholeRunCreateRealSound",
}
OPEN = "- `ExecMemoryRun.V1LaneRunMemoryOn` (tests.Exec.ExecMemoryRun)"
HISTORICAL_AUDITS = (
    "Claims.Nebula.wholeRun_", "Exec.IVC.DirectFresh.WholeRun.", "Exec.IVC.WholeRunCreate.",
    "Exec.IVC.CompactLane.Direct.Registered.", "Exec.IVC.CompactLane.Direct.registered_",
    "Exec.IVC.CompactLane.Direct.smallCreate_checkpoint_bound", "Exec.IVC.CompactLane.Direct.transfer",
    "Exec.IVC.RunWire.VerifiedBytes.carryLinks", "Exec.Memory.FirstPlan.run", "Exec.Memory.StepWitness.Run",
    "Exec.Memory.WholeRun.", "Exec.Memory.field_wholeRun_bad_frequency", "Export.MemoryRun.",
    "Protocols.Memory.WholeRun.",
)


def rows(text):
    result = set()
    module = None
    for line in text.splitlines():
        if line.startswith("## `tests."):
            module = line.split("`")[1]
        elif line.startswith("| `"):
            target, theorem, axioms, assumptions, fingerprint, _ = line[2:].split(" | ", 5)
            row = (module, target.strip("`"), theorem, axioms, assumptions, fingerprint)
            if row in result:
                raise ValueError(f"duplicate target {row}")
            result.add(row)
    return result


def require(label, expected, actual):
    if expected != actual:
        raise ValueError(f"{label} missing or changed {sorted(expected - actual)[:3]}, "
                         f"unexpected {sorted(actual - expected)[:3]}")


def audits(root):
    return {name for folder in ("tests", "scripts") for file in (root / folder).rglob("*.lean")
            for name in re.findall(r"^#audit_axioms (.+)$", file.read_text(), re.M)}


def premises(root):
    result = defaultdict(list)
    for line in (root / "artifacts/claims-premises.tsv").read_text().splitlines():
        claim, fields = line.split("\t", 1)
        result[claim].append(fields)
    return result


def check_status(old, new):
    before, after = rows(old), rows(new)
    names = {(f"tests.Exec.{mod}", target) for mod, targets in RETIRED.items() for target in targets.split()}
    retired = {row for row in before if row[:2] in names}
    if len(before) != 480 or len(retired) != 39 or OPEN not in old or OPEN in new:
        raise ValueError("expected 480 original targets, 39 historical results and one retired open claim")
    require("retired targets", names, {row[:2] for row in retired})
    require("active targets", before - retired, before & after)
    require("retired results still live", set(), {row[:2] for row in after if row[:2] in names})

    current_lines = set(new.splitlines())
    for line in old.splitlines():
        if line.startswith(("- `", "Assumption keys:")) and line != OPEN and line not in current_lines:
            raise ValueError(f"changed open or conditional claim {line}")
    return retired


def negative_tests(old, new):
    row = next(line for line in new.splitlines() if line.startswith("| `MemoryWasmBits` |"))
    fields = row.split(" | ", 5)
    mutations = [""]
    for index, replacement in ((2, "added axiom"), (3, "new hypothesis"), (4, "`changed`")):
        changed = fields.copy()
        changed[index] = replacement
        mutations.append(" | ".join(changed))
    for mutation in mutations:
        try:
            check_status(old, new.replace(row, mutation, 1))
        except ValueError:
            continue
        raise AssertionError(f"accepted changed target {mutation!r}")


def compare(frozen, current):
    old = (frozen / "STATUS.md").read_text()
    new = (current / "STATUS.md").read_text()
    retired = check_status(old, new)
    negative_tests(old, new)
    baseline, active = audits(frozen), audits(current)
    allowed = {name for name in baseline if name.removeprefix("ProtogaLattice.").startswith(HISTORICAL_AUDITS)}
    allowed.update(f"ProtogaLattice.Tests.{mod.split('.')[-1]}.{thm.strip('`')}" for mod, _, thm, *_ in retired)
    if len(allowed) != 525 or len(baseline) != 15_853:
        raise ValueError(f"unexpected frozen audit inventory ({len(allowed)} of {len(baseline)})")
    require("retired audits", allowed, baseline - active)
    moved = {
        "CreateHistory.JointCircuit.Endpoint.ofFn_getD private_in scripts.Create.JointEndpointProof",
        "ProtogaLattice.Exec.Memory.Joint.padSlot_tail private_in "
        "ProtogaLattice.Implementation.Nebula.Circuit.JointSlots",
    }
    require("relocated helper audits", moved, active & moved)

    original, live = premises(frozen), premises(current)
    archived = {name for name in original if name.startswith("Claims.Nebula.wholeRun_")}
    if len(archived) != 6:
        raise ValueError("expected six historical Nebula claims")
    require("retired claims", archived, original.keys() - live.keys())
    for name in original.keys() & live.keys():
        if original[name] != live[name]:
            raise ValueError(f"premises changed for {name}")
    print("Matched 441 indexed rows, 39 historical results and one retired open claim.")


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("frozen", type=Path)
    parser.add_argument("current", type=Path)
    args = parser.parse_args()
    try:
        compare(args.frozen, args.current)
    except ValueError as error:
        parser.error(str(error))
