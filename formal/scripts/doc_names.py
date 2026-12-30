#!/usr/bin/env python3
"""doc_names.py -- fail if a document cites a Lean name that does not exist.

The decision records, the errata, TRUST.md, AUDIT.md, SPEC.md and the READMEs cite Lean
declarations and modules in backticks, and every vector file lists the theorems behind it. A
rename leaves such a citation dead without any build failing. This script checks each against the
declarations and modules of the built package. A backticked token matches if it is a suffix at a
dot of a declaration's name or of a name that an `export` gives one (so
`V1LaneBindKnowledge` matches `ProtogaLattice.Tests.LaneStep.V1LaneBindKnowledge`, and
`OpenSecurity.two_slot_direct_close_transfer` matches the export of
`ProtogaLattice.Exec.IVC.LaneTwoSlotIVC.two_slot_direct_close_transfer`), the last two
or more components of a module's name (`Security.Oracle.Collision`), the last name of a component or a test module
(`Claims`, `ExecHash`), or dot notation on a declaration that resolves in its namespace
(`Params.v1.laneRoundList` is `Params.laneRoundList` on `Params.v1`). A vector file's theorem
must be a declaration's full name.

A backticked token looks like a Lean name when it is an identifier, possibly dotted, of at least
four characters with an uppercase letter, an underscore or a dot. Subscripted math such as `x_RP`,
version numbers, the keys, labels and other identifier values of the vector files, and the names of
other code listed in `EXTERNAL` are skipped. Only decision records and the cost note can cite
retired names in `REMOVED`. The check rejects unused entries and names that exist again.
Each run checks known cases first. `--self-test` stops there.

Run after `lake build ProtogaLatticeTests`, from `formal/`:

  python3 scripts/doc_names.py
"""
import json
import re
import subprocess
import sys
import tempfile
import tomllib
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
REPO = ROOT.parent
DOCS = [*sorted((REPO / "paper" / "decisions").glob("*.md")), REPO / "paper" / "errata.md",
        REPO / "paper" / "recursion-costs.md", REPO / "TRUST.md", ROOT / "README.md", ROOT / "MODULES.md",
        ROOT / "DEVIATIONS.md", ROOT / "PGLToMathlib" / "README.md", REPO / "vectors" / "README.md", REPO / "SPEC.md",
        REPO / "AUDIT.md", REPO / "README.md", REPO / "VERIFY.md"]

# Names of code outside this Lean package that the documents cite: Lean options and attributes,
# Plonky3's Rust and Sage, this project's Rust, Python, vector labels, and SuperNeo's and
# Ironwood's Lean.
EXTERNAL = {
    "allowNonModules", "implemented_by", "native_decide", "ofReduceBool", "Prop", "NOTICE",
    "MATRIX_DIAG_16_GOLDILOCKS", "MDSMat4", "default_goldilocks_poseidon2_16",
    "test_default_goldilocks_poseidon2_width_16", "hashlib.shake_128", "check_table5",
    "commit_blinded", "key_element", "setup_json",
    "param_words", "F_changed", "MANIFEST.sha256", "Init", "Lean.Data.Json", "VerifierKey", "Setup",
    "FiatShamirModel", "escapesDuringC_measure_le", "ApplicationBuilder", "verify_run",
    "StepBuilder", "R1cs", "Pow7", "balanced_ternary_41",
    "golden_assembly", "reference_block_is_leans", "assembler_rejects_a_block_that_does_not_fit",
    "grain_constants", "open_step", "Cargo.lock", "version_check",
    "ShapeError", "FormalCircuit", "selectedRowsAndPublic_imply_step", "history_failure_le",
    "Assumption1", "CanonicalU64", "PER_PERM", "C_COEFF", "step_other",
    "signed_divrem_base2", "Lifecycle.BoundedDepth.SlotData", "slotDigest", "keyWidth",
    "Refresh.knowledge_of_sourceHolds", "reverse_extracts",
    "Backend", "SPI_VERSION", "open_refresh", "refresh_step_time",
    "derive_transcript_grinding_plan_from_public_shape", "expanded_schedule_proof_bound",
    "nonce_max_bytes", "opening_differential",
    "prove_refresh", "verify_refresh", "ivc_refresh_assembly_is_leans", "sis_l2",
    "PiRlcSampler.sample", "PiRlcSampler.distance_lt", "distance_lt", "decode_pi_rlc_coefficients", "generate_matrix_partial",
    "FinalVerifier.AkitaKnowledge", "FinalVerifier.real_soundness", "FinalHistory.real_soundness",
    "fieldOrder", "production_error_lt", "production_rust_error_lt", "error_le_production",
    "compress_lane_ivc", "verify_lane_ivc_compressed", "CompressedReject", "Argument", "Encoding",
    "OutputHash", "StateWidth", "Steps", "Eval_K", "Eval_A", "ivc_lane_memory_segment",
    "RunClaim.memory", "GatePolynomial.termData", "lowerExpression", "directConstraint",
}
REMOVED = {
    "CloseBlock.v1Lane_sound",
    "CompactLane.Direct.smallCreate_checkpoint_bound",
    "CompressStackError",
    "DirectCloseCoin.seeded_no_run_of_terms",
    "FPrimeV1",
    "MemoryGame",
    "MemoryRunLink",
    "MemoryStepInvoke",
    "RDirectCloseAccSeededFor",
    "RefreshStepTreeSS",
    "Restorer.exists_computes",
    "StackFPrimeSized",
    "StackFPrimeV1",
    "TwoAccumulator.direct_close_coin_seeded_prover_open",
    "V1BoundedChain",
    "V1RDirectCloseAccSeeded",
    "V1RDirectCloseAccSeededNonVacuous",
    "V1RDirectCloseAccSeededTen",
    "V1RefreshErrors",
    "V1RefreshNumbers",
    "V1StackBindArithmetic",
    "V1StackFoldChain",
    "V1StackSizes",
    "WholeRun.registered_checkpoint_bound",
    "WholeRun.registered_ideal_sound",
    "accepting_wire_nonempty",
    "poseidon_terms_seeded_false_of_family",
    "poseidon_terms_seeded_of_all_but",
    "poseidon_terms_seeded_two",
    "rDirectCloseAccSeeded_of",
    "refresh_of_zeros",
    "revealing_wire_nonempty",
    "seededTerms",
    "seededTerms_le_two",
    "tabled_wire_isEmpty",
    "two_slot_direct_close_poseidon_terms_seeded",
    "two_slot_direct_close_poseidon_terms_seeded.mono",
    "wholeRun_bad_frequency_v1",
    "wholeRun_complete",
    "wholeRun_round",
    "wholeRun_sound",
    "wire_isEmpty_of_tables",
}
HISTORY = [*sorted((REPO / "paper" / "decisions").glob("DR-*.md")), REPO / "paper" / "recursion-costs.md"]
IDENT = re.compile(r"[A-Za-z_][A-Za-z0-9_'.]*[A-Za-z0-9_']")
SUBSCRIPT = re.compile(r"[A-Za-z]'?_[A-Za-z0-9]{1,4}")
VERSION = re.compile(r"v?[0-9]+(\.[0-9]+)+")
FILE = re.compile(r".*\.(py|md|lean|rs|json|toml|sh|txt|yml|sage|bin|xz)")

LIST = """\
{imports}
open Lean in
#eval show Elab.Command.CommandElabM Unit from do
  let out ← IO.FS.Handle.mk {output} .write
  for (n, _) in (← getEnv).constants.toList do
    unless n.isInternal do out.putStrLn n.toString
  let aliases ← IO.FS.Handle.mk {aliases} .write
  for (n, _) in (getAliasState (← getEnv)).toList do aliases.putStrLn n.toString
"""


def roots():
    lake = tomllib.loads((ROOT / "lakefile.toml").read_text())
    return [root for lib in lake["lean_lib"] if lib["name"] in lake["defaultTargets"]
            for root in lib.get("roots", [lib["name"]])]


def known_names():
    imports = "\n".join(f"import {r}" for r in roots())
    with tempfile.TemporaryDirectory() as temp:
        names = Path(temp) / "names.txt"
        source = Path(temp) / "ListNames.lean"
        aliases = Path(temp) / "aliases.txt"
        source.write_text(LIST.format(imports=imports, output=json.dumps(str(names)),
                                      aliases=json.dumps(str(aliases))))
        r = subprocess.run(["lake", "env", "lean", str(source)], cwd=ROOT, text=True, capture_output=True)
        if r.returncode != 0:
            sys.exit(f"doc_names: listing the declarations failed (run `lake build ProtogaLatticeTests` "
                     f"first?):\n{r.stdout}{r.stderr}")
        full = set(names.read_text().split())
        exported = set(aliases.read_text().split())
    suffixes = set()
    for n in full | exported:
        parts = n.split(".")
        suffixes.update(".".join(parts[i:]) for i in range(len(parts)))
    modules = set()
    for p in [*(p for d in ("ProtogaLattice", "PGLToMathlib", "tests", "scripts")
                for p in (ROOT / d).rglob("*.lean")), *ROOT.glob("*.lean")]:
        parts = p.relative_to(ROOT).with_suffix("").parts
        modules.update(".".join(parts[i:]) for i in range(len(parts) - 1))
        if len(parts) == 1 or parts[0] == "tests" or (len(parts) == 2 and parts[0] == "ProtogaLattice"):
            modules.add(parts[-1])
    return full, suffixes, modules


def cited(doc, skip):
    for m in re.finditer(r"`([^`\n]+)`", doc.read_text()):
        tok = m.group(1)
        if (IDENT.fullmatch(tok) and len(tok) >= 4 and re.search(r"[A-Z_.]", tok)
                and not SUBSCRIPT.fullmatch(tok) and not VERSION.fullmatch(tok)
                and not FILE.fullmatch(tok) and tok not in EXTERNAL and tok not in skip):
            yield tok


def known(tok, suffixes, modules):
    if tok in suffixes or tok in modules:
        return True
    head, _, last = tok.rpartition(".")
    if not head or head not in suffixes:
        return False
    ns = head.rpartition(".")[0]
    return (f"{ns}.{last}" if ns else last) in suffixes


def vector_names():
    """The keys of the vector files and their string values that look like identifiers."""
    names = set()
    def walk(x):
        if isinstance(x, dict):
            for k, v in x.items():
                names.add(k)
                walk(v)
        elif isinstance(x, list):
            for v in x:
                walk(v)
        elif isinstance(x, str) and IDENT.fullmatch(x):
            names.add(x)
    for f in (REPO / "vectors").rglob("*.json"):
        walk(json.loads(f.read_text()))
    return names


def self_test(suffixes, modules):
    cases = {"V1LaneBindKnowledge": True, "Params.v1.laneRoundList": True,
             "OpenSecurity.two_slot_direct_close_transfer": True,
             "Security.Oracle.Collision": True,
             "Transcript.FiatShamir.Seeded": True, "Claims": True, "ExecHash": True,
             "Params.v1.noSuchField": False, "Setup": False,
             "Seeded": False, "Security.Oracle.NoSuchModule": False, "noSuchTheorem_eq": False}
    wrong = {t: want for t, want in cases.items() if known(t, suffixes, modules) != want}
    if wrong:
        sys.exit(f"doc_names: self-test fails on {wrong}")
    print(f"doc_names: self-test passes on {len(cases)} cases")


def vector_theorems():
    for f in sorted((REPO / "vectors").rglob("*.json")):
        def walk(x):
            if isinstance(x, dict):
                for k, v in x.items():
                    if k == "theorems" and isinstance(v, list):
                        yield from v
                    else:
                        yield from walk(v)
            elif isinstance(x, list):
                for v in x:
                    yield from walk(v)
        for t in walk(json.loads(f.read_text())):
            yield f, t


def main():
    # Listing the names takes minutes, so the check runs the self-test on the same list.
    full, suffixes, modules = known_names()
    self_test(suffixes, modules)
    if "--self-test" in sys.argv:
        return
    skip = vector_names()
    docs = DOCS
    dead = sorted({(str(doc.relative_to(REPO)), tok) for doc in docs
                   for tok in cited(doc, skip) if not known(tok, suffixes, modules)
                   and not (tok in REMOVED and doc in HISTORY)})
    history = {tok for doc in HISTORY for tok in cited(doc, skip)}
    dead += sorted(("REMOVED", tok) for tok in REMOVED if known(tok, suffixes, modules) or tok not in history)
    dead += sorted({(str(f.relative_to(REPO)), t) for f, t in vector_theorems() if t not in full})
    for doc, tok in dead:
        if doc == "REMOVED":
            print(f"REMOVED: `{tok}` exists again or no dated record cites it; drop it from the list")
        else:
            print(f"{doc}: `{tok}` is not a Lean declaration or module")
    if dead:
        sys.exit(f"doc_names: {len(dead)} dead citations")
    print(f"doc_names: every Lean name cited in {len(docs)} documents and the vector files exists")


if __name__ == "__main__":
    main()
