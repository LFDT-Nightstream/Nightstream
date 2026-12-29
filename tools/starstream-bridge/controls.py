import ast
from collections import Counter
import json
import os
import re
import shutil
import subprocess
import sys
from pathlib import Path

from initial_data import initial_data


def normalize(terms, base):
    q = 2**64 - 59
    sums = Counter()
    for column, coeff in terms:
        sums[column] += coeff
    return sums[0] % q, sorted((base + c, k % q) for c, k in sums.items() if c and k % q)


def compare_rows(out):
    export = out / "Starstream/starstream-interleaving-prover/lean/StarstreamCircuit"
    chunks = sorted(export.glob("rows*.lean"), key=lambda p: int(p.stem[4:]))
    source = []
    for chunk in chunks:
        for line in chunk.read_text().splitlines():
            if "Circuit.Row.product" not in line:
                continue
            forms = re.findall(r"⟨0, (\[.*?\])⟩", line)
            if len(forms) != 3:
                raise ValueError(f"unexpected row in {chunk.name}")
            source.append((line.split('"')[3], [ast.literal_eval(f) for f in forms]))
    if len(source) != 6805:
        raise ValueError("wrong single-step row count")

    native = (out / "case16/template.txt").read_text().splitlines()
    offset = 0
    for step in range(16):
        missing = {}
        for index, (label, forms) in enumerate(source):
            expected = tuple(normalize(f, 100426 + step * 6318) for f in forms)
            if str(expected) == native[offset]:
                offset += 1
            else:
                missing[index] = label
        if step == 0:
            omitted = missing
            groups = Counter(omitted.values())
            if (sorted(groups.values()) != [3, 9, 9] + [33] * 10
                    or any(not label.endswith("_AFTER") for label in groups)):
                raise ValueError("unexpected internal range groups")
        if missing != (omitted if step < 15 else {}):
            raise ValueError(f"row placement differs at step {step}")
    if offset != 103615:
        raise ValueError("wrong source boundary")
    print(f"Matched {offset} native source rows. Each internal step omits {len(omitted)} rows in {len(groups)} groups.")


def check_axioms(proofs):
    seen = set()
    for name in ("Batch", "Mapped", "Registered", "EventCompression", "Compression",
                 "Commitment", "Preload", "Bridge",
                 "Headers", "Payload", "Inversions", "Binding", "HonestBinding", "PortEncoding",
                 "BindingEquations", "RegisteredBinding", "CertifiedTrace"):
        log = (proofs / f"{name}.log").read_text()
        for theorem, names in re.findall(r"'([^']+)' depends on axioms: \[([^\]]*)\]", log):
            extra = {item.strip() for item in names.split(",")} - {"propext", "Classical.choice", "Quot.sound"}
            if extra:
                raise ValueError(f"{theorem} uses {extra}")
            seen.add(theorem.split(".")[-1])
    expected = {"missing", "sat", "chained", "publicInputs", "projected", "validRun",
                "batchOfStep", "certifiedBatch", "certifiedAccesses", "smallInitial", "regions_match",
                "permutation_sound", "compression_sound", "slot_checked", "exportedCompression",
                "restoredCompression", "createCommitment",
                "activationRows_iff", "headers_iff", "payload_iff", "inversions_iff", "binding_iff",
                "binding_complete", "honest_extension", "encode_honest", "honest_aligned",
                "honest_complete", "ports_encoded", "verifyEquations_iff", "template_iff", "bound_of_satisfaction",
                "createStart", "createIO", "validCreate", "createTraceAccepted", "certifiedCreateTrace"}
    if not expected <= seen:
        raise ValueError(f"missing axiom reports for {expected - seen}")
    print(f"Checked {len(seen)} axiom reports")


def reject(lean, folder, module, reason):
    env = dict(os.environ, LEAN_PATH=f"{folder}:{os.environ['LEAN_PATH']}", CAPTURE_OUTPUT=str(folder))
    result = subprocess.run([lean, f"{module}.lean"], cwd=folder, env=env,
                            stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
    (folder / "rejection.log").write_text(result.stdout)
    if not result.returncode or reason not in result.stdout:
        raise ValueError(f"expected {reason} in {folder}/rejection.log")
    print(f"Rejected {folder.name}")


def controls(out, lean):
    proofs = out / "proofs"
    compare_rows(out)
    check_axioms(proofs)
    wire = out / "changed-wire"
    wire.mkdir()
    shutil.copy(proofs / "Batch.lean", wire)
    native = (proofs / "Native.lean").read_text()
    initial = "(100352, 1)"
    if native.count(initial) != 1:
        raise ValueError("missing unique input pin")
    (wire / "Native.lean").write_text(native.replace(initial, "(100353, 1)"))
    subprocess.run([lean, "-o", "Native.olean", "Native.lean"], cwd=wire, check=True)
    reject(lean, wire, "Batch", "pins = oneRow")

    bit = out / "changed-bit"
    bit.mkdir()
    certificate = (proofs / "Certificate.lean").read_text()
    mapping = "c < 3064 then some (c - 32)"
    if certificate.count(mapping) != 1:
        raise ValueError("missing copied-bit mapping")
    (bit / "Certificate.lean").write_text(certificate.replace(mapping, "c < 3064 then some (c - 31)"))
    reject(lean, bit, "Certificate", "List.map (rename inputColumn) omitted = inputs")

    slot = out / "changed-compression"
    slot.mkdir()
    shape = (proofs / "Compression.lean").read_text()
    start = "336 + 712 * s.val"
    if shape.count(start) != 1:
        raise ValueError("missing compression slot mapping")
    (slot / "Compression.lean").write_text(shape.replace(start, "337 + 712 * s.val"))
    reject(lean, slot, "Compression", "slotSlice")

    for mutation in ("commitment", "roots"):
        changed = out / f"changed-{mutation}"
        changed.mkdir()
        shutil.copy(proofs / "Commitment.lean", changed)
        for source in (out / "case16").glob("*.json"):
            shutil.copy(source, changed)
        if mutation == "commitment":
            digest = json.loads((changed / "commitment.json").read_text())
            states = json.loads((changed / "states.json").read_text())
            digest[0] = (digest[0] + 1) % (2**64 - 59)
            states[-1][1:5] = digest
            (changed / "commitment.json").write_text(json.dumps(digest))
            (changed / "states.json").write_text(json.dumps(states))
        else:
            roots = json.loads((changed / "roots.json").read_text())
            (changed / "roots.json").write_text(json.dumps(roots[::-1]))
        export = out / "Starstream/starstream-interleaving-prover/lean"
        (changed / "Fixture.lean").write_text(initial_data(changed, export))
        subprocess.run([lean, "-o", "Fixture.olean", "Fixture.lean"], cwd=changed, check=True)
        reject(lean, changed, "Commitment", "createDigest j = transactionCommitment eventCompress")

    clock = out / "changed-timestamp"
    clock.mkdir()
    shutil.copy(proofs / "Replay.lean", clock)
    for name in ("assignments.json", "slots.json"):
        shutil.copy(out / "case16" / name, clock)
    ops = json.loads((out / "case16/operations.json").read_text())
    first = next(op for op in ops[0] if op[0] == 0)
    first[6] += 1
    (clock / "operations.json").write_text(json.dumps(ops))
    reject(lean, clock, "Replay", "wrong memory timestamp")


if __name__ == "__main__":
    controls(Path(sys.argv[1]), sys.argv[2])
