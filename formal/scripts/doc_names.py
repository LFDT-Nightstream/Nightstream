#!/usr/bin/env python3
"""doc_names.py -- fail if a document cites a Lean name that does not exist.

The decision records, the errata, TRUST.md, AUDIT.md, SPEC.md and the READMEs cite Lean
declarations and modules in backticks, and every vector file lists the theorems behind it. A
rename leaves such a citation dead without any build failing. This script checks each against the
declarations and modules of the built package. A backticked token matches if it is a suffix at a
dot of a declaration's name (so
`V1LaneBindKnowledge` matches `ProtogaLattice.Tests.LaneStep.V1LaneBindKnowledge`), the last two
or more components of a module's name (`Security.Oracle.Collision`), the last name of a component or a test module
(`Claims`, `ExecHash`), or dot notation on a declaration that resolves in its namespace
(`Params.v1.laneRoundList` is `Params.laneRoundList` on `Params.v1`). A vector file's theorem
must be a declaration's full name.

A backticked token looks like a Lean name when it is an identifier, possibly dotted, of at least
four characters with an uppercase letter, an underscore or a dot. Subscripted math such as `x_RP`,
version numbers, the keys, labels and other identifier values of the vector files, and the names of
other code listed in `EXTERNAL` are skipped. A retired name (`REMOVED`) is accepted only in dated
decision records, the costs note and the audit snapshot. Every
run first checks the matching on known cases; `--self-test` stops after that.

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
    "RunClaim.memory",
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
    "prove_refresh", "verify_refresh", "ivc_refresh_assembly_is_leans", "sis_l2",
    "PiRlcSampler.sample", "PiRlcSampler.distance_lt", "distance_lt", "decode_pi_rlc_coefficients", "generate_matrix_partial",
    "FinalVerifier.AkitaKnowledge", "FinalVerifier.real_soundness", "FinalHistory.real_soundness",
    "fieldOrder", "production_error_lt", "production_rust_error_lt", "error_le_production",
    "compress_lane_ivc", "verify_lane_ivc_compressed", "CompressedReject", "Argument", "Encoding",
    "OutputHash", "StateWidth", "Steps", "Eval_K", "Eval_A", "ivc_lane_memory_segment",
    "GatePolynomial.termData", "lowerExpression", "directConstraint",
}
# Lean names and vector fields deleted with DR-014's run package and run verifier (DR-018, Phase
# 8), with the application inside `F'` (DR-018, Phase 9b), with the R1CS Poseidon2 step
# (DR-019, unit 1), with the R1CS row (DR-019, unit 4), and the IVC vectors' case of a run past the
# cap, which DR-020's unit 8 removed with the cap, the Goldilocks and `Φ_43` names that DR-022
# deleted, the per-word challenge decoder and its residue circuit that DR-023 replaced, and the
# Grain draw of the internal diagonal that DR-025 replaced, Rust's row kind `Cubic`, named
# `Row` since 2026-11-15, and the stacked refresh, deleted on 2026-11-18 when v1 dropped the
# refresh (DR-027), with the two-slot IVC vectors' case of a refresh proof of zeros, which
# DR-027's unit F1 removed, and the executable side of DR-015's step, of DR-020's refresh and of
# the two-slot IVC, with their circuits, exporters and tests, which DR-027's unit F4 deleted, and
# DR-015's step, DR-020's refresh and the two-slot chain in `Protocols/`, with their `Params`
# definitions and their targets, which DR-027's unit F5 deleted on 2026-11-18. The decision records,
# costs note and audit snapshot preserve historical citations. Rust's stacked
# compression (`compress_stack_ivc`, `verify_stack_ivc_compressed`) went with DR-030's unit H6d, and
# DR-027's stacked step on the position cube, its `F'`, its IVC, its compression and their targets
# with DR-030's unit H6e. DR-032 replaced the row's two squares, `Row.timesSquare` and H8's gated
# rows (`gate_sq`), and the bit premise of the selection (`oneSub_bit`), on 2026-11-23. DR-037
# deleted DR-029's segmented memory check, its blocks and their targets, and the three-run create
# frame (`ThreeRunCreate`) that DR-037's six whole-run lanes replaced, on 2026-12-07. DR-056
# retired the whole-run model and those registrations.
REMOVED = {
    "Claims.Nebula.wholeRun_bad_frequency", "Claims.Nebula.wholeRun_bad_frequency_v1", "Claims.Nebula.wholeRun_complete",
    "Claims.Nebula.wholeRun_poseidon2_sound", "Claims.Nebula.wholeRun_round", "Claims.Nebula.wholeRun_sound",
    "CloseBlockRefines", "CompactLane.Direct.registered_checkpoint_bound", "CompactLane.Direct.smallCreate",
    "CompactLane.Direct.smallCreate_checkpoint_bound", "CompactRegisteredSmallCreateSound", "CompactRegisteredWholeRunSound",
    "Exec.Memory.WholeRun.CloseBlock.block_complete", "Exec.Memory.WholeRun.CloseBlock.block_refines", "Exec.Memory.WholeRun.CloseBlock.small_fits",
    "Exec.Memory.WholeRun.CloseBlock.small_sized", "Exec.Memory.WholeRun.CloseBlock.spans_fit", "Exec.Memory.WholeRun.CloseBlock.v1LaneFits_spans",
    "Exec.Memory.WholeRun.CloseBlock.v1Lane_sound", "Exec.Memory.WholeRun.RunApp.complete", "Exec.Memory.WholeRun.RunBlock.block_complete",
    "Exec.Memory.WholeRun.RunBlock.block_refines", "Exec.Memory.WholeRun.RunBlock.joinCells_padCells", "Exec.Memory.WholeRun.RunBlock.padCells_holds",
    "Exec.Memory.WholeRun.RunBlock.run_complete", "Exec.Memory.WholeRun.RunBlock.small_fits", "Exec.Memory.WholeRun.RunBlock.small_sized",
    "Exec.Memory.WholeRun.RunBlock.spans_fit", "Exec.Memory.WholeRun.RunBlock.v1LaneFits_joined", "LinkedRunCreateRealSound",
    "LinkedRunCreateWireSound", "OpsRows", "Protocols.Memory.WholeRun.final_or_collision",
    "RegisteredWholeRunSound", "RunBlock.joinCells", "RunBlockComplete",
    "RunBlockNext", "RunBlockRefines", "RunCarryWords",
    "RunFirstPlan", "RunRelationComplete", "RunRowMeaning",
    "RunStepInvoke", "V1LaneRunMemory", "V1LaneRunMemoryBlock",
    "V1LaneRunMemoryJoined", "V1WholeRunMemoryGame", "V1WholeRunMemoryRound",
    "WholeRun.Accepts", "WholeRun.BadChallenge", "WholeRun.Carry",
    "WholeRun.RunCollision", "WholeRun.Scan.Shaped", "WholeRun.close",
    "WholeRun.finalCarry", "WholeRun.openCarry", "WholeRun.registered_checkpoint_bound",
    "WholeRun.registered_ideal_sound", "WholeRun.step", "WholeRunCheckpointSound",
    "WholeRunCreateRealSound", "WholeRunLink", "WholeRunMemoryComplete",
    "WholeRunMemoryFraming", "WholeRunMemoryGame", "WholeRunMemoryRound",
    "WholeRunMemorySound", "etaInput", "wholeRun_round",
    "compress_stack_ivc", "verify_stack_ivc_compressed",
    "Circuit.StackFold", "Circuit.StackVerifier", "CompressStackComplete", "CompressStackDecide",
    "CompressStackError", "CompressStackGame", "CompressStackSound", "Exec.Circuit.StackFPrimeCCS",
    "Exec.Circuit.StackFPrimeV1", "Exec.Circuit.StackPackage", "Exec.IVC.StackComplete",
    "Exec.IVC.StackKnowledge", "Exec.IVC.StackTargets", "Exec.Stack.Decide", "Exec.Stack.Run",
    "Exec.Stack.RunSpec", "Exec.Stack.Verifier", "ExecStackFinal", "ExecStackVerifier",
    "ExecStackWeights", "Params.v1.stackRoundList", "StackChallengeOrder", "StackDecideIff",
    "StackFPrimeCircuit", "StackFPrimeEncodes", "StackFPrimeSized", "StackFPrimeV1",
    "StackFSChallengesAgree", "StackFSComplete", "StackFSHonest", "StackFSRejectReason",
    "StackFSRejectsLength", "StackFSVerifyAccepts", "StackFSVerifyStep", "StackFinalComplete",
    "StackFinalKnowledge", "StackFinalRealKnowledge", "StackFinalRealSound", "StackFinalSound",
    "StackHonestRunDecide", "StackIVC", "StackRunClaims", "StackTranscriptChallenges",
    "StackVerifierCircuit", "StackVerifierHonest", "StackVerifierV1", "V1StackAccDigest",
    "V1StackAssembly", "V1StackBindArithmetic", "V1StackBindKnowledge", "V1StackBindShapes",
    "V1StackCircuitSound", "V1StackComplete", "V1StackFinalCheckRelaxes", "V1StackFinalKnowledge",
    "V1StackFoldChain", "V1StackIVCComplete", "V1StackIVCNonVacuous", "V1StackKnowledge",
    "V1StackKnowledgeErrors", "V1StackMemory", "V1StackMemoryBlock", "V1StackProofLen",
    "V1StackRunDecide", "V1StackSizes", "V1StackSpongeCalls", "V1StackStateHashBinds",
    "V1StackStepNonVacuous", "V1StackStepTreeSS", "V1StackVerifyAccepts", "finalVC_eq",
    "m2_three_steps", "m4_state_three_steps", "m4_two_steps", "matrixSpec_stackVerifier",
    "mergedCfC_eq", "stackAccBytes", "stackDecide", "stackDecide_iff", "stackFPrimeFC_sound",
    "stackFPrime_v1_fits", "stackFPrime_v1_sized", "stackForm", "stackForm_zero",
    "stackFprime_encodes", "stackFprime_v1_encodes", "stackFsCheck", "stackFsVerify_eq_some_iff",
    "stackFsVerify_honest", "stackGuardFC", "stackHolds_iff", "stackInSlot_width_v1",
    "stackOmegaFC_sound", "stackRows", "stackStepCalls_v1", "stackVerifier",
    "stackVerifierFC_complete_honest", "stackVerifierFC_sound", "stackVerifier_v1_sized",
    "toSpec_stackHonestC", "toStackAcc_stackOut", "v1StackBase", "v1StackBindKnowledge",
    "v1StackFits_room", "v1StackIVC", "v1StackStepTreeSS", "v1Stack_complete",
    "v1Stack_knowledgeSound", "v1_error_129",

    "RunPackage", "encodeRunPackage", "decodeRunPackage", "runSteps", "honestPackage", "RunReject",
    "verifyRun", "Linked", "Poseidon2ChainRun", "RunPackageRoundTrip", "V1VerifyRunComplete",
    "VerifyRunAccepts", "VerifyRunComplete", "VerifyRunEmpty", "VerifyRunRejectReason",
    "encoding_check", "package_len",
    "posApp", "posF", "iterApp", "sizedKind", "posIter", "base_v1",
    "fprimeRowsOf_base",
    "Poseidon2R1CSStep", "Poseidon2Agrees", "Poseidon2R1CSv1", "stepCCS",
    "CircuitR1CSBridge",
    "capCircuit", "CapCheck",
    "above_cap",
    "GoldilocksPrime", "PhiQ", "PhiRing", "PhiExpansion",
    "PhiNormLaws", "PhiSignedDigits", "PhiNCFoldingRangeProof", "phiCtTwist", "Phi43Field",
    "Phi43StrongChallenges", "Phi43HFoldComplete",
    "challengeOfWords", "valMinAbs_challengeOfWords", "coeffCircuit", "columnCircuit",
    "CoeffSampler", "v1Modulus_mod_five", "residueExprs_eval",
    "grainDiagonal",
    "Cubic",
    "Protocols.Stack.RefreshFront", "Protocols.Stack.RefreshStep", "Protocols.Stack.RefreshChain",
    "Protocols.Stack.RefreshSchedule", "V1StackRefreshErrors", "V1StackBoundedChain",
    "V1StackRefreshProofLen", "StackRefreshVerifierV1", "stackRefreshAccepts", "readCf_recomb",
    "mergedRead_recomb", "refreshFinalV", "refreshFinalL_eq_refreshFinalV", "stackRefreshStepOut",
    "stackRefresh_complete", "stackRefresh_sound_tree", "stackRefresh_sound_tree_fresh",
    "stack_refresh_step_complete", "stack_refresh_step_tree_extract", "StackRefreshBindValid",
    "StackSlotChain.extract", "StackSlotChain.extract_refresh", "StackSlotChain.honestTree_accepts",
    "StackSlotChain.honestTree_accepts_zero",
    "refresh_of_zeros",
    "Row.twoSquares", "Row.timesSquare", "Row.square", "Row.holds_cubic", "gate_sq", "oneSub_bit",
    "productEq_pair", "gatedRows", "gatedRows_iff", "WasmSize.one_pair_short",
    "BundleEncoding", "Exec.Circuit.FPrimeV1", "Exec.Circuit.StepCCS", "Exec.IVC.Complete",
    "Exec.IVC.V1", "FPrimeCircuit", "FPrimeEncodes", "FPrimeIn", "FPrimeOut", "FPrimeSized",
    "FPrimeV1", "FSChallengesAgree", "FSComplete", "FSCompleteHonest", "FSHonestOutput",
    "FSRejectReason", "FSRejectsLength", "FSVerifyAccepts", "HonestRunDecide",
    "HonestStepComplete", "LinkedCCS", "MergedCheck", "ProofEncoding", "ProofPayloads",
    "RefreshCircuitV1", "RefreshEncodes", "RefreshExecComplete", "RefreshHonestCSpec",
    "RefreshVerifierV1", "RefreshVerifyAccepts", "ShapeCells", "StepDecideIff",
    "TranscriptChallenges", "V1AccDigest", "V1Assembly", "V1CircuitSound", "V1Complete",
    "V1FPrimeEncodes", "V1FinalCheckRelaxes", "V1Fits", "V1IVC", "V1IVC.transition_linkedCCS",
    "V1IVC.valid", "V1IVC.verify", "V1IVCComplete", "V1IVCNonVacuous", "V1Knowledge",
    "V1ProofLen", "V1RefreshSizes", "V1RunDecide", "V1SpongeCalls", "V1StateHashBinds",
    "V1VerifyAccepts", "VerifierCircuit", "accBytes", "accDigest", "accDigestFC", "accScaleFC",
    "accScale_one", "accScale_zero", "assembleCells_fprimeCCS", "callsFrom_stepOps",
    "chalFC_sized", "challengesS", "challenges_eq_ops", "decodeBundle", "decodeProof_encodeProof",
    "decodeProof_eq_some_iff", "encodeBundle", "encodeProof", "fpOps_app", "fprimeCCS",
    "fprimeCCS_eq", "fprimeCols", "fprimeEnd", "fprimeFC", "fprimeFC_complete", "fprimeFC_sized",
    "fprimeFC_sound", "fprimeFill_spec", "fprimeIVC", "fprimeLayout", "fprimeOn_v1_fits",
    "fprimeOn_v1_seed", "fprimeOn_v1_sized", "fprimeRows", "fprimeRowsOf_v1Base",
    "fprimeShape_eq", "fprimeV1", "fprime_complete", "fprime_encodes", "fprime_sound",
    "fprime_v1_base", "fprime_v1_encodes", "fsCheck", "fsCheck_eq_ok_snd", "fsProof_spec",
    "fsProve", "fsVerify", "fsVerifySeeded", "fsVerify_eq_none_of_length", "fsVerify_eq_some_iff",
    "fsVerify_eq_some_iff_holds", "fsVerify_fsProve", "fsVerify_linkedCCS", "honestRun_cons",
    "honestRun_decide", "honestStep_complete", "inSlot", "inSlot_width_v1", "initAcc",
    "initAcc_valid", "length_flatMap_encodeBundle", "length_honestRun", "lightShape",
    "lightShape_eq", "mergedCheckFC", "mergedCheckFC_complete", "mergedCheckFC_sound",
    "mergedStepCalls", "mergedValuesFC", "pp_fprimeIVC", "proofLen", "refreshOn_v1_sized",
    "refreshPattern", "refreshProofLen", "refreshStepCalls_v1", "stepDecide", "stepDecide_iff",
    "stepOut", "toRq_pointRowsC", "transcriptFC_sound", "v1Alone", "v1Assembly_target", "v1Base",
    "v1ChainMSIS", "v1FirstColumn", "v1FirstRow", "v1Fits_iff", "v1Fits_iff_20", "v1Gamma",
    "v1Hash", "v1IVC", "v1Knowledge", "v1Layout", "v1Relations", "v1_complete", "v1_firstColumn",
    "v1_firstRow", "v1_knowledgeSound", "vAccFC", "verifierFC", "verifierFC_complete",
    "verifierFC_sound", "xc_refreshAlone_v1", "ziColumn",
    "Merged.Bind", "MergedChainExtraction", "MergedChainNodes", "MergedChainNonVacuous",
    "MergedHonestChainAccepts", "MergedPathIndependence", "MergedScheduleComplete",
    "MergedStepAccepts", "MergedStepComplete", "Params.aff_bind_knowledge",
    "Params.refreshRoundList",
    "Protocols.Refresh.FrontEnd", "Protocols.Refresh.Step", "RefreshFrontEnd", "RefreshSplit",
    "RefreshStepComplete", "RefreshStepTreeSS", "SlotChainExtraction", "SlotChainNodes",
    "SlotChainNonVacuous", "V1BindError", "V1BindKnowledge", "V1BindShape", "V1BindShapes",
    "V1BoundedChain", "V1FoldChain", "V1KnowledgeErrors", "V1RefreshErrors", "V1RefreshNumbers",
    "V1Rounds", "V1ScheduleComplete", "V1Sizes", "V1StepNonVacuous", "V1StepTreeSS",
    "mergedCollision_spec",
    "merged_bind_compare", "merged_count_inexact", "merged_step_complete",
    "merged_step_tree_extract", "refreshRowPolyOf", "refreshValidL_of_rel", "refresh_completeL",
    "refresh_sound_treeL", "refresh_step_tree_extract", "rowRefreshFold_complete",
    "rowRefreshFold_out", "rowRefreshFold_star_tree", "starExtract_spec", "v1_treeSize",
    "MemoryBlockComplete", "MemoryBlockNext", "MemoryBlockRefines", "MemoryBlockSound",
    "MemoryCarryWords", "MemoryComplete", "MemoryFirstPlan", "MemoryFraming", "MemoryGame",
    "MemoryRelationComplete", "MemoryRoundSound", "MemoryRowMeaning", "MemoryRunLink",
    "MemorySound", "MemoryStepInvoke", "Refines", "V1MemoryRetry", "V1MemoryRound",
    "FirstPlan.block_sized", "V1LaneMemory", "V1LaneMemoryJoined", "Claims.Nebula.sound",
    "closeSegment", "openedCarry", "ThreeRunCreate.Frame",
    "V1LaneMemoryBlock", "LinkedCreateRealSound", "CompactRegisteredSmall512Sound",
    "RegisteredSmall512Sound", "Small512CheckpointSound",
}
HISTORY = [REPO / "AUDIT.md", *sorted((REPO / "paper" / "decisions").glob("DR-*.md")), REPO / "paper" / "recursion-costs.md"]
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
        source.write_text(LIST.format(imports=imports, output=json.dumps(str(names))))
        r = subprocess.run(["lake", "env", "lean", str(source)], cwd=ROOT, text=True, capture_output=True)
        if r.returncode != 0:
            sys.exit(f"doc_names: listing the declarations failed (run `lake build ProtogaLatticeTests` "
                     f"first?):\n{r.stdout}{r.stderr}")
        full = set(names.read_text().split())
    suffixes = set()
    for n in full:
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
