#!/usr/bin/env python3
"""Regenerate terminal_v1.json and kind15_native_v1.json from the pinned, unaltered 64-step native proof.

Run python3 vectors/akita_terminal_emit.py from the repository root. The temporary
rustc wrapper instruments the pinned verifier, its transcript, its sum-check and its Keccak dependency.
Use --trace to re-render a saved cargo test log.
"""

import argparse
import ast
import hashlib
import json
import os
import re
import shutil
import struct
import subprocess
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
VECTOR = ROOT / "vectors/compressed"
AKITA = "d50f700"


def insert_before(path, fragment, addition):
    original = path.read_text()
    if original.count(fragment) != 1:
        raise ValueError(f"{path} no longer has the expected native checkpoint")
    path.write_text(original.replace(fragment, addition + fragment))


def replace(path, fragment, replacement, count=1):
    original = path.read_text()
    if original.count(fragment) != count:
        raise ValueError(f"{path} no longer has the expected native checkpoint")
    path.write_text(original.replace(fragment, replacement))


def kind15_transcript_checkpoints(copy):
    stream = copy / "proof_stream.rs"
    replace(stream, """pub fn verifier_context(_state: &mut VerifierChannel<'_>, record: ProtocolContextRecord) {
""", """pub fn verifier_context(_state: &mut VerifierChannel<'_>, record: ProtocolContextRecord) {
    {
        let (duplex, rest) = _state.pgl_term_parts();
        let (state, ab, sq) = duplex.pgl_term_duplex();
        eprintln!("PGLK15 site={:?} kind={} atoms={} state={state:?} absorb={ab} squeeze={sq} remaining={}", record.site_id, record.kind, record.atom_count, rest.unwrap().len());
    }
""")
    replace(copy / "proof_stream/channel.rs",
            "        FieldTranscript::<E>::challenge_vector(self, len).map_err(invalid_proof)\n",
            """        let drawn = FieldTranscript::<E>::challenge_vector(self, len).map_err(invalid_proof);
        if let Ok(values) = &drawn {
            // SAFETY: `values` is an initialized slice, and bytes have no alignment or validity requirement.
            let raw = unsafe { core::slice::from_raw_parts(values.as_ptr().cast::<u8>(), core::mem::size_of_val(values.as_slice())) };
            eprintln!("PGLK15 challenges={raw:?}");
        }
        drawn
""")


def kind15_verifier_checkpoints(copy):
    insert_before(copy / "fold/challenges.rs", "        let coordinate_count = group_lp", """        {
            let print = |view: &str, challenges: &akita_challenges::Challenges| {
                for (block, challenge) in challenges.as_slice().iter().enumerate() {
                    eprintln!("PGLK15 fold level={level} group={group_index} view={view} block={block} positions={:?} coeffs={:?}", &challenge.positions[..], &challenge.coeffs[..]);
                }
            };
            match &drawn {
                akita_types::OpeningFamily::EvaluationTrace(challenges) => print("ambient", challenges),
                akita_types::OpeningFamily::SubringCoefficientPacking(challenges) => {
                    print("canonical", challenges.canonical());
                    print("ambient", challenges.ambient_a());
                }
            }
        }
""")
    fold = copy / "fold/mod.rs"
    insert_before(fold, "    let relation_geometry = validate_fold_payloads(&prepared)?;",
                  '    eprintln!("PGLK15 level={level}");\n')
    insert_before(fold, "    let stage1 = verify_stage1",
                  '    eprintln!("PGLK15 relation_claim={:?}", relation.claim);\n')
    insert_before(fold, "    let stage2_span = tracing::info_span!",
                  '    eprintln!("PGLK15 range_image={:?}", stage1.range_image_evaluation);\n')
    insert_before(fold, "    let stage2_rounds = replay_stage2",
                  '    eprintln!("PGLK15 opening_claim={:?}", opening_semantics.opening_claim());\n')
    insert_before(fold, "    let defer = matches!(setup_policy",
                  '    eprintln!("PGLK15 stage2_output={:?} stage2_witness={:?}", stage2_rounds.output_claim, stage2_rounds.witness_eval);\n')
    insert_before(fold, "    let stage2 = validate_stage2_replay(", """    if let Some(replay) = &stage3 {
        eprintln!("PGLK15 stage3_claim={:?} stage3_prefix={:?}", replay.claim, replay.setup_prefix_eval);
    }
""")
    insert_before(copy / "fold/verify.rs", "        let mut state = akita_transcript::new_verifier_channel(session, proof);",
                  '        eprintln!("PGLK15 session={session:?} proof_len={}", proof.len());\n')
    root = copy / "fold/root.rs"
    insert_before(root, "        akita_transcript::public_bytes(",
                  '        eprintln!("PGLK15 root_commitment group={group_index} digest={:?}", commitment.digest().as_bytes());\n')
    insert_before(root, "    let material = verify_coefficient_packing_root_prefix",
                  '    eprintln!("PGLK15 root_openings={openings:?}");\n')
    insert_before(root, "    let prefix = finalize_claims::<F, E>(opening_batch, material, grinding, 0)?;",
                  '    eprintln!("PGLK15 root_payload={:?}", opening_payload.coeffs());\n')
    insert_before(fold, "    let relation_geometry = validate_fold_payloads(&prepared)?;", """    for (group, payload) in prepared.commitment_payloads.iter().enumerate() {
        eprintln!("PGLK15 commitment_payload group={group} coeffs={:?}", payload.coeffs());
    }
    eprintln!("PGLK15 prefix_target={:?} prefix_openings={:?}", prepared.prefix.trace_eval_target, prepared.prefix.scalar_openings);
""")
    insert_before(fold, "    let next_witness = receive_next_witness",
                  '    eprintln!("PGLK15 relation_rhs={:?}", relation_instance.rhs().coeffs());\n')
    stage1 = copy / "stages/stage1.rs"
    insert_before(stage1, "            let expected_output = current_weights",
                  '            eprintln!("PGLK15 stage1_children={child_claims:?}");\n')
    replace(stage1, "\n        if replay.output_claim != expected_output {",
            '\n        eprintln!("PGLK15 stage1_leaf_input={:?} stage1_leaf_output={:?} stage1_leaf_expected={expected_output:?}", leaf.input_claim, replay.output_claim);\n        if replay.output_claim != expected_output {')
    stage3 = copy / "stages/stage3.rs"
    insert_before(stage3, "    if replay.output_claim != value * weight {",
                  '    eprintln!("PGLK15 stage3_weight={weight:?}");\n')
    insert_before(stage3, "    akita_types::stage3_public_slot(grinding, level, &encoded_slot)", """    eprintln!("PGLK15 stage3_slot={encoded_slot:?}");
    for (row, ring) in slot.commitment.rows.iter().enumerate() {
        eprintln!("PGLK15 stage3_slot_commitment row={row} coeffs={:?}", ring.coeffs());
    }
""")
    relation = copy / "relation/evaluation.rs"
    insert_before(relation, "        Ok(prepared.evaluate_relation_weight::<F>()? + prepared.evaluate_setup::<F>(setup)?)",
                  '        eprintln!("PGLK15 relation_structured={:?} relation_quotient={:?}", prepared.evaluate_structured::<F>()?, prepared.evaluate_quotient_tail::<F>()?);\n')
    replace(relation, "                Ok(relation.point.common_alpha_evaluation() * scan.evaluate_direct::<F>(setup)?)\n", """                let common = relation.point.common_alpha_evaluation();
                let scanned = scan.evaluate_direct::<F>(setup)?;
                eprintln!("PGLK15 relation_common={common:?} relation_scan={scanned:?}");
                Ok(common * scanned)
""")
    stage2 = copy / "stages/stage2.rs"
    insert_before(stage2, "    let mut channel = akita_types::GrindingSumcheckVerifier",
                  '    eprintln!("PGLK15 stage2_input={input_claim:?}");\n')
    insert_before(stage2, "            opening_claim += semantics.scalar_claim_weight() * authenticated_opening;",
                  '            eprintln!("PGLK15 scalar_claim_weight group={} weight={:?}", semantics.group_index(), semantics.scalar_claim_weight());\n')
    insert_before(stage2, "        if self.batching_coeff.is_zero()",
                  '        eprintln!("PGLK15 weights relation={relation_weight:?} packing={coefficient_packing_weight:?}");\n')
    replace(stage2, """            let relation_weight = weights.evaluate_at_point(point)?;
            let binary_weight =
                support.evaluate_restricted_equality_at_point(stage1_point, point)?;
""", """            let relation_weight = weights.evaluate_at_point(point)?;
            let binary_weight =
                support.evaluate_restricted_equality_at_point(stage1_point, point)?;
            eprintln!("PGLK15 compression={relation_weight:?} binary_product={:?}", *binary_batching * binary_weight);
""")
    replace(stage2, """            let relation_weight = weights.evaluate_at_point(setup, point)?;
            let binary_weight =
                support.evaluate_restricted_equality_at_point(stage1_point, point)?;
""", """            let relation_weight = weights.evaluate_at_point(setup, point)?;
            let binary_weight =
                support.evaluate_restricted_equality_at_point(stage1_point, point)?;
            eprintln!("PGLK15 compression={relation_weight:?} binary_product={:?}", *binary_batching * binary_weight);
""")


def rustc(argv, scratch):
    crate = argv[argv.index("--crate-name") + 1] if "--crate-name" in argv else ""
    for index, arg in enumerate(argv):
        source = Path(arg)
        if crate == "akita_verifier" and AKITA in source.parts and source.name == "lib.rs":
            copy = scratch / "verifier"
            shutil.copytree(source.parent, copy, dirs_exist_ok=True)
            terminal = copy / "fold/terminal.rs"
            insert_before(terminal, "    let opening_batch = OpeningClaimsLayout::new",
                          """    {
        let (duplex, rest) = grinding.state_mut().pgl_term_parts();
        let (state, ab, sq) = duplex.pgl_term_duplex();
        eprintln!("PGLTERM checkpoint_state={state:?} absorb={ab} squeeze={sq}");
        eprintln!("PGLTERM checkpoint_opening={:?} witness_len={}", current_state.opening, current_state.witness_len);
        eprintln!("PGLTERM predecessor={:?}", current_state.opening_point);
        eprintln!("PGLTERM remaining={}", rest.unwrap().len());
        eprintln!("PGLTERM t={:?}", t_sent.coeffs());
    }
""")
            insert_before(terminal, "    scheduled.validate_terminal_linf_cap",
                          '    eprintln!("PGLTERM rice_len={}", z_payload.len());\n')
            fold = copy / "fold/mod.rs"
            for label, fragment in (("signed", "    grinding.read_fold_response("),
                                    ("before", "    let next_witness = receive_next_witness"),
                                    ("after", "    let rs = ring_switch_verifier"),
                                    ("switch", "    let relation = prepare_relation_claim")):
                insert_before(fold, fragment, f"""    if matches!(prepared.next_witness, NextWitnessPlan::TerminalT {{ .. }}) {{
        let (duplex, rest) = grinding.state_mut().pgl_term_parts();
        let (state, ab, sq) = duplex.pgl_term_duplex();
        eprintln!("PGLTERM t_{label}={{state:?}} absorb={{ab}} squeeze={{sq}} remaining={{}}", rest.unwrap().len());
    }}
""")
            insert_before(fold, "    grinding.read_fold_response(", """    if level == 5 {
        let (duplex, rest) = grinding.state_mut().pgl_term_parts();
        let (state, ab, sq) = duplex.pgl_term_duplex();
        eprintln!("PGLTERM t_prior_signed={state:?} absorb={ab} squeeze={sq} remaining={}", rest.unwrap().len());
    }
""")
            insert_before(fold, "    grinding.read_fold_response(", """    if level == 4 {
        let (duplex, rest) = grinding.state_mut().pgl_term_parts();
        let (state, ab, sq) = duplex.pgl_term_duplex();
        eprintln!("PGLTERM t_four_signed={state:?} absorb={ab} squeeze={sq} remaining={}", rest.unwrap().len());
    }
""")
            suffix = copy / "fold/suffix.rs"
            insert_before(suffix, "        verify_extension_claim_suffix_prefix::<F, E>(", """        if level == 6 {
            let (duplex, rest) = grinding.state_mut().pgl_term_parts();
            let (state, ab, sq) = duplex.pgl_term_duplex();
            eprintln!("PGLTERM t_earlier={state:?} absorb={ab} squeeze={sq} remaining={}", rest.unwrap().len());
            eprintln!("PGLTERM earlier_point={:?} opening={:?}", current_state.opening_point, current_state.opening);
        }
""")
            relation = copy / "relation/evaluation.rs"
            insert_before(relation, "        Ok(prepared.evaluate_relation_weight::<F>()? + prepared.evaluate_setup::<F>(setup)?)", """        if point.len() == 17 {
            eprintln!("PGLTERM structured={:?} setup={:?}", prepared.evaluate_relation_weight::<F>()?, prepared.evaluate_setup::<F>(setup)?);
        }
""")
            stage2 = copy / "stages/stage2.rs"
            insert_before(stage2, "        if self.batching_coeff.is_zero()", """        eprintln!("PGLTERM matrix={relation_weight:?} trace={trace_oracle:?} physical={physical_l2_oracle:?} packing={coefficient_packing_weight:?} compression={compression_oracle:?}");
""")
            insert_before(stage2, "    let mut channel = akita_types::GrindingSumcheckVerifier", """    if level == 6 {
        use akita_types::GrindingReplay;
        let (duplex, rest) = grinding.state_mut().pgl_term_parts();
        let (state, ab, sq) = duplex.pgl_term_duplex();
        eprintln!("PGLTERM t_cubic={state:?} absorb={ab} squeeze={sq} remaining={}", rest.unwrap().len());
        eprintln!("PGLTERM cubic_input={input_claim:?} physical={:?} relation={relation_claim:?} opening={:?}", stage1.physical_l2_claim, opening_semantics.opening_claim());
    }
""")
            insert_before(stage2, "    let mut channel = akita_types::GrindingSumcheckVerifier", """    if level == 5 {
        use akita_types::GrindingReplay;
        let (duplex, rest) = grinding.state_mut().pgl_term_parts();
        let (state, ab, sq) = duplex.pgl_term_duplex();
        eprintln!("PGLTERM t_prior_cubic={state:?} absorb={ab} squeeze={sq} remaining={}", rest.unwrap().len());
        eprintln!("PGLTERM prior_cubic_input={input_claim:?}");
    }
""")
            insert_before(stage2, "    Ok(Stage2RoundReplay {", """    if level == 6 {
        eprintln!("PGLTERM cubic_output={:?}", replay.output_claim);
    }
""")
            insert_before(stage2, "    let mut channel = akita_types::GrindingSumcheckVerifier", """    if level == 4 {
        use akita_types::GrindingReplay;
        let (duplex, rest) = grinding.state_mut().pgl_term_parts();
        let (state, ab, sq) = duplex.pgl_term_duplex();
        eprintln!("PGLTERM t_four_cubic={state:?} absorb={ab} squeeze={sq} remaining={}", rest.unwrap().len());
        eprintln!("PGLTERM four_cubic_input={input_claim:?}");
    }
""")
            direct = copy / "terminal/direct.rs"
            insert_before(direct, "            if params.response_l2_sq_cap()",
                          '            eprintln!("PGLTERM norm={:?}", akita_params::sis::checked_centered_l2_sq(&z_values));\n')
            insert_before(direct, "    if actual != target {",
                          '    eprintln!("PGLTERM actual={:?} target={:?}", actual, target);\n')
            kind15_verifier_checkpoints(copy)
            argv[index] = str(copy / "lib.rs")
        elif crate == "akita_transcript" and AKITA in source.parts and source.name == "lib.rs":
            copy = scratch / "transcript"
            shutil.copytree(source.parent, copy, dirs_exist_ok=True)
            kind15_transcript_checkpoints(copy)
            argv[index] = str(copy / "lib.rs")
        elif crate == "akita_sumcheck" and AKITA in source.parts and source.name == "lib.rs":
            copy = scratch / "sumcheck"
            shutil.copytree(source.parent, copy, dirs_exist_ok=True)
            replace(copy / "proof_stream.rs", "        claim = compressed.eval_from_hint(&claim, &challenge);\n",
                    '        claim = compressed.eval_from_hint(&claim, &challenge);\n        eprintln!("PGLK15 sumcheck_claim={claim:?}");\n', count=2)
            argv[index] = str(copy / "lib.rs")
        elif crate == "spongefish" and source.as_posix().endswith("/spongefish-0.8.0/src/lib.rs"):
            copy = scratch / "spongefish"
            shutil.copytree(source.parent, copy, dirs_exist_ok=True)
            insert_before(copy / "narg_verifier.rs",
                          "    /// Read a prover message from the NARG string",
                          """    pub fn pgl_term_parts(&self) -> (&H, Option<&[u8]>) {
        (&self.duplex_sponge_state, self.reader.unread())
    }

""")
            insert_before(copy / "duplex_sponge.rs", "    fn with_permutation(permutation: P)",
                          """    pub fn pgl_term_duplex(&self) -> (&[P::U], usize, usize) {
        (&self.permutation_state, self.absorb_pos, self.squeeze_pos)
    }

""")
            argv[index] = str(copy / "lib.rs")
    os.execvp(argv[0], argv)


def capture():
    with tempfile.TemporaryDirectory(prefix="pgl-akita-terminal-") as directory:
        scratch = Path(directory)
        wrapper = scratch / "rustc-wrapper"
        wrapper.write_text(
            f'#!/bin/sh\nexec "{sys.executable}" "{Path(__file__).resolve()}" --rustc "$@"\n')
        wrapper.chmod(0o700)
        env = dict(os.environ, PGL_TERMINAL_SCRATCH=directory, RUSTC_WRAPPER=str(wrapper),
                   CARGO_TARGET_DIR=str(scratch / "target"))
        with (scratch / "cargo.log").open("w+") as log:
            command = ["cargo", "test", "--locked", "--release", "--lib", "-p", "protogalattice",
                       "tests::compress_final::the_honest_compressed_vector_verifies", "--", "--exact", "--nocapture"]
            result = subprocess.run(command, cwd=ROOT, env=env, stdout=log, stderr=subprocess.STDOUT)
            log.seek(0)
            trace = log.read()
        if result.returncode:
            print(trace, file=sys.stderr)
            result.check_returncode()
        return trace


def pinned_proof(trace):
    fixture = json.loads((VECTOR / "compressed_v1.json").read_text())
    proof = (VECTOR / fixture["files"]["final"]).read_bytes()
    if fixture["steps"] != 64 or fixture["cases"][0]["name"] != "honest":
        raise ValueError("the first native verification must be the 64-step honest fixture")
    if len(proof) != fixture["final_bytes"] or hashlib.sha256(proof).hexdigest() != fixture["final_sha256"]:
        raise ValueError("the native input differs from the pinned proof")
    if not re.search(r"test result: ok\. 1 passed;", trace):
        raise ValueError("the native proof test did not pass")
    return proof


def words(text):
    return [int(n) for n in re.findall(r"Fp64\((\d+)\)", text)]


def render(trace, proof):
    trace = "\n".join(line for line in trace.splitlines() if line.startswith("PGLTERM "))

    def logged(pattern):
        match = re.search(r"^PGLTERM " + pattern, trace, re.MULTILINE)
        if match is None:
            raise ValueError(f"missing native trace record {pattern}")
        return match.groups()

    state, ab, sq = logged(r"checkpoint_state=(\[[^\]]+\]) absorb=(\d+) squeeze=(\d+)")
    state = bytes(ast.literal_eval(state))
    opening, length = logged(r"checkpoint_opening=(.*) witness_len=(\d+)")
    opening = words(opening)
    point = words(logged(r"predecessor=(.*)")[0])
    source, target = logged(r"actual=(.*) target=(.*)")
    t = struct.pack("<2048Q", *words(logged(r"t=(.*)")[0]))
    suffix_offset = len(proof) - int(logged(r"remaining=(\d+)")[0])
    rice_offset = len(proof) - int(logged(r"rice_len=(\d+)")[0])
    norm = int(logged(r"norm=Some\((\d+)\)")[0])
    def t_checkpoint(label):
        raw, absorb, squeeze, remaining = logged(
            rf"t_{label}=(\[[^\]]+\]) absorb=(\d+) squeeze=(\d+) remaining=(\d+)")
        raw = bytes(ast.literal_eval(raw))
        absorb = int(absorb)
        if len(raw) != 200 or absorb % 8 or absorb > 136:
            raise ValueError(f"unexpected terminal T {label} cursor")
        return (len(proof) - int(remaining), list(struct.unpack("<25Q", raw)), absorb // 8, int(squeeze))

    earlier_offset, earlier_state, earlier_lane, _ = t_checkpoint("earlier")
    earlier_point, earlier_opening = map(words, logged(r"earlier_point=(.*) opening=(.*)"))
    four_signed, four_signed_state, four_lane, _ = t_checkpoint("four_signed")
    four_cubic, four_cubic_state, four_cubic_lane, _ = t_checkpoint("four_cubic")
    four_claim = words(logged(r"four_cubic_input=(.*)")[0])
    if four_cubic_lane != 0 or len(four_claim) != 2:
        raise ValueError("unexpected level-four cubic entrance")
    prior_offset, prior_state, prior_lane, _ = t_checkpoint("prior_signed")
    prior_cubic_offset, prior_cubic_state, prior_cubic_lane, _ = t_checkpoint("prior_cubic")
    prior_claim = words(logged(r"prior_cubic_input=(.*)")[0])
    if prior_cubic_lane != 0 or len(prior_claim) != 2:
        raise ValueError("unexpected level-five cubic entrance")
    if len(earlier_opening) != 2 or len(earlier_point) != 34 or earlier_lane != 2:
        raise ValueError("unexpected level-six incoming evaluation-trace geometry")
    signed_offset, signed_state, signed_lane, _ = t_checkpoint("signed")
    switch_offset, switch_state, _, _ = t_checkpoint("switch")
    cubic_offset, cubic_state, cubic_lane, _ = t_checkpoint("cubic")
    cubic_input, physical, relation, opening_claim = map(words, logged(
        r"cubic_input=(.*) physical=(.*) relation=(.*) opening=(.*)"))
    cubic_output = words(logged(r"cubic_output=(.*)")[0])
    structured, setup, matrix, trace_term, physical_term, packing, compression = map(words, logged(
        r"cubic_output=[^\n]*\s+PGLTERM structured=(.*) setup=(.*)\s+PGLTERM matrix=(.*) trace=(.*) physical=(.*) packing=(.*) compression=(.*)"))
    if packing != [0, 0] or compression != [0, 0]:
        raise ValueError("unexpected packing or compression contribution in raw row")
    if any(len(x) != 2 for x in (structured, setup, matrix, trace_term, physical_term, cubic_input, physical, relation, opening_claim, cubic_output)):
        raise ValueError("native cubic claim or validation differs")
    t_offset, before, before_lane, _ = t_checkpoint("before")
    t_end, after, after_lane, after_squeeze = t_checkpoint("after")
    if proof[t_offset:t_offset+len(t)] != t or t_end != t_offset+len(t)+32 or after_squeeze != 136:
        raise ValueError("terminal T message differs from the native reads")
    if len(state) != 200 or int(ab) % 8 or int(sq) != 136 or int(length) != 77120:
        raise ValueError("unexpected native predecessor geometry")
    source = words(source)
    if len(opening) != 2 or len(point) != 34 or len(source) != 2 or source != words(target):
        raise ValueError("unexpected native terminal opening")
    if not four_signed < four_cubic < prior_offset < prior_cubic_offset < earlier_offset < signed_offset < t_offset < t_end < switch_offset < cubic_offset < suffix_offset < rice_offset:
        raise ValueError("unexpected native proof offsets")
    return json.dumps(dict(four_signed_offset=four_signed, four_signed_state=four_signed_state, four_signed_lane=four_lane,
                           four_cubic_offset=four_cubic, four_cubic_state=four_cubic_state, four_cubic_input=four_claim,
                           prior_signed_offset=prior_offset, prior_signed_state=prior_state, prior_signed_lane=prior_lane,
                           prior_cubic_offset=prior_cubic_offset, prior_cubic_state=prior_cubic_state, prior_cubic_input=prior_claim,
                           level_six_offset=earlier_offset, level_six_state=earlier_state,
                           level_six_opening=earlier_opening, level_six_point=[earlier_point[i:i+2] for i in range(0,34,2)],
                           signed_offset=signed_offset, signed_state=signed_state, signed_lane=signed_lane,
                           switch_offset=switch_offset, switch_state=switch_state, cubic_offset=cubic_offset,
                           cubic_state=cubic_state, cubic_lane=cubic_lane, cubic_input=cubic_input,
                           cubic_matrix_structured=structured, cubic_matrix_setup=setup, cubic_matrix_weight=matrix, cubic_trace_term=trace_term, cubic_physical_term=physical_term,
                           cubic_output=cubic_output, physical_l2=physical, cubic_relation=relation, cubic_opening=opening_claim, t_offset=t_offset, t_before=before, t_before_lane=before_lane,
                           t_after=after, t_after_lane=after_lane, suffix_offset=suffix_offset, rice_offset=rice_offset,
                           lane=int(ab)//8, state=list(struct.unpack("<25Q", state)),
                           opening=opening, point=[point[i:i+2] for i in range(0, len(point), 2)],
                           source=source, norm=norm), indent=2) + "\n"


SESSION = b"ProtogaLattice/v1/compress/akita"
STAGE1, STAGE2, STAGE3 = 1, 3, 4
BODY = 3
PUBLIC, ATOMS, CHALLENGE, NONCE, CHECK, RESPONSE = 1, 3, 4, 5, 6, 7


class Kind15Trace:
    """The PGLK15 lines of one native verification, in transcript order."""

    def __init__(self, trace, proof):
        self.records, self.lines, level = [], [], None
        for line in trace.splitlines():
            if not line.startswith("PGLK15 "):
                continue
            text = line[len("PGLK15 "):]
            site = re.fullmatch(r"site=(\[[^\]]*\]) kind=(\d+) atoms=(\d+) state=(\[[^\]]*\]) absorb=\d+ squeeze=\d+ remaining=(\d+)", text)
            drawn = re.fullmatch(r"challenges=(\[[^\]]*\])", text)
            if site:
                self.records.append(dict(site=struct.unpack("<8I", bytes(ast.literal_eval(site[1]))), kind=int(site[2]),
                                         atoms=int(site[3]), state=bytes(ast.literal_eval(site[4])),
                                         remaining=int(site[5]), challenges=None, line=len(self.lines)))
            elif drawn:
                raw = bytes(ast.literal_eval(drawn[1]))
                if self.records[-1]["kind"] != CHALLENGE or self.records[-1]["challenges"] is not None or len(raw) % 16:
                    raise ValueError("a native challenge message has no challenge record")
                self.records[-1]["challenges"] = [list(pair) for pair in struct.iter_unpack("<2Q", raw)]
            elif re.fullmatch(r"level=\d+", text):
                level = int(text[len("level="):])
            else:
                self.lines.append((level, text))
        session, length = re.fullmatch(r"session=(\[[^\]]*\]) proof_len=(\d+)", self.lines[0][1]).groups()
        self.session = bytes(ast.literal_eval(session))
        self.opening = proof[len(proof) - int(length):]
        if self.records[0]["remaining"] != len(self.opening):
            raise ValueError("the native opening is not the tail of the pinned proof")

    def record(self, kind, *site, detail=None):
        site += (0,) * (7 - len(site))
        found = [i for i, r in enumerate(self.records)
                 if r["kind"] == kind and r["site"][:7] == site and detail in (None, r["site"][7])]
        if len(found) != 1:
            raise ValueError(f"expected one native record of kind {kind} at {site}")
        return found[0]

    def remaining(self, index):
        return self.records[index]["remaining"]

    def state(self, index):
        return hashlib.sha3_256(self.records[index]["state"]).hexdigest()

    def wire(self, start, end):
        return self.opening[len(self.opening) - self.remaining(start):len(self.opening) - self.remaining(end)]

    def nonce_wire(self, index):
        if self.records[index]["kind"] not in (NONCE, RESPONSE):
            raise ValueError("not a native nonce record")
        return list(self.wire(index, index + 1))

    def nonce(self, index):
        wire = self.nonce_wire(index)
        if not wire or any(byte < 128 for byte in wire[:-1]) or wire[-1] >= 128 or (len(wire) > 1 and wire[-1] == 0):
            raise ValueError("the native nonce bytes are not one canonical LEB128 value")
        return sum((byte & 127) << (7 * i) for i, byte in enumerate(wire))

    def body(self, index):
        record = self.records[index]
        body = self.wire(index, index + 1)
        if record["kind"] != ATOMS or len(body) != 8 * record["atoms"]:
            raise ValueError("a native proof message has another length")
        return body

    def draw(self, *site):
        """One grinded challenge message: its nonce record, its values, and the first record after it."""
        nonce, drawn = self.record(NONCE, *site), self.record(CHALLENGE, *site)
        if drawn != nonce + 2 or self.records[nonce + 1]["kind"] != CHECK or self.records[drawn]["challenges"] is None:
            raise ValueError(f"unexpected native grinding records at {site}")
        return nonce, self.records[drawn]["challenges"], drawn + 1

    def rounds(self, protocol, level, stage=0):
        """The round bodies, nonces, challenges and claims of one sum-check, and the record after its last draw."""
        first = self.record(ATOMS, 1, protocol, level, stage, 0, detail=BODY)
        bodies, nonces, challenges, index = b"", [], [], first
        while self.records[index]["site"][:4] == (1, protocol, level, stage):
            round_ = len(nonces)
            if index != self.record(ATOMS, 1, protocol, level, stage, round_, detail=BODY):
                raise ValueError("native sum-check rounds are out of order")
            nonce, drawn, index = self.draw(103, protocol, level, stage, round_)
            bodies += self.body(nonce - 1)
            nonces.append(self.nonce(nonce))
            challenges += drawn
        claims = [words(text)[:2] for _, text in self.lines[self.records[first]["line"]:self.records[index]["line"]]
                  if text.startswith("sumcheck_claim=")]
        if protocol != STAGE1 and len(claims) != len(nonces):
            raise ValueError("native sum-check claims and rounds differ")
        return dict(first=first, bodies=bodies, nonces=nonces, challenges=challenges, claims=claims, end=index)

    def logged(self, level, name, index=0):
        found = [text for at, text in self.lines if at == level and re.match(rf"(.* )?{name}=", text)]
        match = re.search(rf"(?:^| ){name}=(.*?)(?: \w+=|$)", found[index])
        return match[1]

    def element(self, level, name, index=0):
        value = words(self.logged(level, name, index))
        if len(value) != 2:
            raise ValueError(f"native {name} is not one extension element")
        return value

    def supports(self, level, group, view):
        blocks = [(int(m[1]), ast.literal_eval(m[2]), ast.literal_eval(m[3])) for _, text in self.lines
                  if (m := re.fullmatch(rf"fold level={level} group={group} view={view} block=(\d+) positions=(\[[^\]]*\]) coeffs=(\[[^\]]*\])", text))]
        if not blocks or [block for block, _, _ in blocks] != list(range(len(blocks))):
            raise ValueError("native fold challenge blocks are missing")
        return sha3(b"".join(bytes([len(positions)]) + b"".join(struct.pack("<Hb", *term) for term in zip(positions, coeffs))
                             for _, positions, coeffs in blocks))


def pairs(flat):
    return [flat[i:i + 2] for i in range(0, len(flat), 2)]


def sha3(data):
    return hashlib.sha3_256(data).hexdigest()


def elements(values):
    return b"".join(struct.pack("<2Q", *value) for value in values)


def field_words(values):
    return struct.pack(f"<{len(values)}Q", *values)


def render_kind15(trace, proof):
    t = Kind15Trace(trace, proof)
    root = lambda name: t.logged(None, name)
    commitment = lambda group: bytes(ast.literal_eval(t.logged(None, "digest", group))).hex()
    if t.session[:len(SESSION)] != SESSION or len(t.session) != len(SESSION) + 32:
        raise ValueError("the native session has another tag")
    payload = words(root("root_payload"))
    batch_nonce, root_weights, _ = t.draw(100, 0, 0)
    out = dict(
        session_words=list(struct.unpack("<4Q", t.session[len(SESSION):])),
        key_commitment_digest=commitment(0), witness_commitment_digest=commitment(1), inverse_commitment_digest=commitment(2),
        root_openings=pairs(words(root("root_openings"))),
        root_payload_first=payload[0], root_payload_last=payload[31],
        root_tail_remaining=t.remaining(batch_nonce),
        root_batch_nonce=t.nonce(batch_nonce), root_batch_bytes=len(t.nonce_wire(batch_nonce)), root_weights=root_weights)

    def fold(level):
        response, work = t.record(RESPONSE, 104, 0, level), t.record(NONCE, 115, 0, level)
        witness = t.record(ATOMS, 10, 0, level, 1)
        return dict(response=response, work=work, witness=witness, entry=t.state(response),
                    response_nonce=t.nonce(response), work_nonce=t.nonce(work),
                    wire=t.nonce_wire(response) + t.nonce_wire(work), remaining=t.remaining(work + 1),
                    work_state=t.state(work + 1), exit=t.state(witness), commitment=sha3(t.body(witness)))

    def switch(level):
        alpha, tau0, tau1 = (t.draw(family, 0, level) for family in (106, 107, 108))
        return dict(alpha=alpha, tau0=tau0, tau1=tau1, nonces=[t.nonce(draw[0]) for draw in (alpha, tau0, tau1)],
                    alpha_wire=t.nonce_wire(alpha[0]), end=tau1[2], state=t.state(tau1[2]), remaining=t.remaining(tau1[2]),
                    points=sha3(elements(alpha[1] + tau0[1] + tau1[1])))

    def mix(level):
        binary, batch = t.draw(113, 0, level), t.draw(114, 0, level)
        return dict(binary=binary, batch=batch, wire=t.nonce_wire(binary[0]) + t.nonce_wire(batch[0]),
                    binary_wire=t.nonce_wire(binary[0]), input=t.record(ATOMS, 1, STAGE2, level, 0, 0, detail=BODY))

    f0, s0, m0 = fold(0), switch(0), mix(0)
    one0, two0, three0 = t.rounds(STAGE1, 0), t.rounds(STAGE2, 0), t.rounds(STAGE3, 0)
    slot = t.record(PUBLIC, 6, 0, 0, detail=1)
    out.update(
        fold0_response_nonce=f0["response_nonce"], fold0_work_nonce=f0["work_nonce"], fold0_wire=f0["wire"],
        fold0_remaining=f0["remaining"], fold0_work_state=f0["work_state"], fold0_groups_state=f0["exit"],
        fold0_signed_supports=[t.supports(0, group, "canonical") for group in range(3)],
        fold0_ambient_supports=[t.supports(0, group, "ambient") for group in range(3)],
        ring0_alpha_nonce=s0["nonces"][0], ring0_alpha=s0["alpha"][1][0],
        ring0_alpha_bytes=t.remaining(f0["witness"]) - t.remaining(s0["alpha"][2]), ring0_alpha_remaining=t.remaining(s0["alpha"][2]),
        relation0_rhs=sha3(field_words(words(t.logged(0, "relation_rhs")))),
        successor0_commitment=f0["commitment"], ring0_alpha_state=t.state(s0["alpha"][2]),
        ring0_tau0_nonce=s0["nonces"][1], ring0_tau1_nonce=s0["nonces"][2],
        ring0_tau_bytes=t.remaining(s0["alpha"][2]) - t.remaining(s0["end"]),
        ring0_tau0=sha3(elements(s0["tau0"][1])), ring0_tau1=sha3(elements(s0["tau1"][1])), ring0_tau1_state=s0["state"],
        relation0_claim=t.element(0, "relation_claim"),
        stage1_0_nonces=one0["nonces"], stage1_0_bytes=t.remaining(s0["end"]) - t.remaining(m0["binary"][0]),
        stage1_0_remaining=t.remaining(m0["binary"][0]), stage1_0_bodies=sha3(one0["bodies"]),
        stage1_0_challenges=sha3(elements(one0["challenges"])), stage1_0_trace_state=t.state(one0["end"]),
        stage1_0_state=t.state(m0["binary"][0]), stage1_0_output=t.element(0, "stage1_leaf_output"), stage1_0_range_image=t.element(0, "range_image"),
        stage2_0_binary_nonce=t.nonce(m0["binary"][0]), stage2_0_batch_nonce=t.nonce(m0["batch"][0]),
        stage2_0_binary=m0["binary"][1][0], stage2_0_batch=m0["batch"][1][0], stage2_0_mix_bytes=len(m0["wire"]),
        stage2_0_binary_state=t.state(m0["binary"][2]), stage2_0_batch_state=t.state(m0["batch"][2]),
        stage2_0_row_weight=t.element(0, "weight"), stage2_0_opening=t.element(0, "opening_claim"),
        stage2_0_input=t.element(0, "stage2_input"), stage2_0_input_state=t.state(m0["input"]),
        stage2_0_nonces=two0["nonces"], stage2_0_remaining=t.remaining(slot),
        stage2_0_bytes=t.remaining(m0["batch"][2]) - t.remaining(slot), stage2_0_bodies=sha3(two0["bodies"]),
        stage2_0_challenges=sha3(elements(two0["challenges"])), stage2_0_claims=sha3(elements(two0["claims"])),
        stage2_0_output=t.element(0, "stage2_output"), stage2_0_witness=t.element(0, "stage2_witness"),
        stage2_0_trace_state=t.state(two0["end"]), stage2_0_state=t.state(slot))
    if two0["claims"][-1] != out["stage2_0_output"] or t.records[two0["end"]]["site"][:4] != (3, 0, 0, 1):
        raise ValueError("the native Stage 2 replay has another endpoint")

    point1, batch1 = t.record(PUBLIC, 9, 0, 1, 1, 0, 0), t.draw(100, 0, 1)
    payload1 = t.record(ATOMS, 8, 0, 1)
    slot_commitment = [n for _, text in t.lines if text.startswith("stage3_slot_commitment ") for n in words(text)]
    out.update(
        stage3_0_nonces=three0["nonces"], stage3_0_remaining=t.remaining(point1),
        stage3_0_bytes=t.remaining(slot) - t.remaining(point1), stage3_0_setup_claim=t.element(0, "stage3_claim"),
        stage3_0_output=three0["claims"][-1], stage3_0_prefix=t.element(0, "stage3_prefix"),
        stage3_0_slot=sha3(bytes(ast.literal_eval(t.logged(0, "stage3_slot")))), stage3_0_slot_commitment=sha3(field_words(slot_commitment)),
        stage3_0_slot_state=t.state(t.record(ATOMS, 6, 0, 0, detail=2)), stage3_0_bodies=sha3(three0["bodies"]),
        stage3_0_challenges=sha3(elements(three0["challenges"])), stage3_0_trace_state=t.state(three0["end"]),
        stage3_0_state=t.state(point1), stage3_0_query_weight=t.element(0, "stage3_weight"),
        stage2_0_relation=t.element(0, "relation"), stage2_0_packing=t.element(0, "packing"),
        stage2_0_compression=t.element(0, "compression"), stage2_0_binary_weight=t.element(0, "binary_product"))

    payloads = lambda level: [sha3(field_words(words(text))) for at, text in t.lines
                              if at == level and text.startswith("commitment_payload ")]
    f1, s1, m1 = fold(1), switch(1), mix(1)
    product1, leaf1, two1 = t.rounds(STAGE1, 1, 0), t.rounds(STAGE1, 1, 1), t.rounds(STAGE2, 1)
    gamma1 = t.draw(109, 0, 1, 0)
    point2, payload2 = t.record(PUBLIC, 9, 0, 2, 1, 0, 0), t.record(ATOMS, 8, 0, 2)
    out.update(
        child_relation_commitment_0=payloads(1)[0], child_relation_commitment_1=payloads(1)[1], child_public_state=t.state(payload1),
        child_payload=sha3(t.body(payload1)), child_payload_state=t.state(batch1[0]), child_state=t.state(batch1[2]),
        child_nonce=t.nonce(batch1[0]), child_remaining=t.remaining(batch1[2]),
        child_bytes=t.remaining(point1) - t.remaining(batch1[2]), child_weights=batch1[1],
        child_target=t.element(1, "prefix_target"),
        fold1_response_nonce=f1["response_nonce"], fold1_work_nonce=f1["work_nonce"], fold1_nonce_bytes=len(f1["wire"]),
        fold1_groups_state=f1["exit"],
        fold1_signed_supports=[t.supports(1, group, "canonical") for group in range(2)],
        fold1_ambient_supports=[t.supports(1, group, "ambient") for group in range(2)],
        ring1_commitment=f1["commitment"], ring1_points=s1["points"], ring1_state=s1["state"], ring1_nonces=s1["nonces"],
        ring1_remaining=s1["remaining"], ring1_bytes=t.remaining(f1["witness"]) - s1["remaining"],
        stage1_1_product_challenges=sha3(elements(product1["challenges"])),
        stage1_1_challenges=sha3(elements(leaf1["challenges"])), stage1_1_state=t.state(m1["binary"][0]),
        stage1_1_product_nonce=t.nonce(gamma1[0]), stage1_1_product_remaining=t.remaining(gamma1[2]),
        stage1_1_remaining=t.remaining(m1["binary"][0]), stage1_1_children=pairs(words(t.logged(1, "stage1_children"))),
        stage1_1_gamma=gamma1[1][0], stage1_1_claim=t.element(1, "stage1_leaf_input"),
        stage1_1_range_image=t.element(1, "range_image"), stage1_1_terminal=t.element(1, "stage1_leaf_expected"),
        stage1_1_bytes=s1["remaining"] - t.remaining(m1["binary"][0]),
        stage2_1_relation_claim=t.element(1, "relation_claim"), stage2_1_opening=t.element(1, "opening_claim"),
        stage2_1_binary_nonce=t.nonce(m1["binary"][0]), stage2_1_batch_nonce=t.nonce(m1["batch"][0]),
        stage2_1_remaining=t.remaining(m1["batch"][2]), stage2_1_mix_wire=m1["wire"], stage2_1_binary_wire=m1["binary_wire"],
        stage2_1_binary=m1["binary"][1][0], stage2_1_batch=m1["batch"][1][0], stage2_1_input=t.element(1, "stage2_input"),
        stage2_1_binary_state=t.state(m1["binary"][2]), stage2_1_batch_state=t.state(m1["batch"][2]),
        stage2_1_input_state=t.state(m1["input"]),
        stage2_1_structured=t.element(1, "relation_structured"), stage2_1_quotient=t.element(1, "relation_quotient"),
        stage2_1_common=t.element(1, "relation_common"), stage2_1_scan=t.element(1, "relation_scan"),
        stage2_1_relation=t.element(1, "relation"), stage2_1_packing=t.element(1, "packing"),
        stage2_1_compression=t.element(1, "compression"), stage2_1_binary_weight=t.element(1, "binary_product"),
        stage2_1_witness=t.element(1, "stage2_witness"), stage2_1_output=t.element(1, "stage2_output"),
        stage2_1_end_remaining=t.remaining(point2), stage2_1_bytes=t.remaining(m1["batch"][2]) - t.remaining(point2),
        stage2_1_challenges=sha3(elements(two1["challenges"])), stage2_1_trace_state=t.state(two1["end"]),
        stage2_1_state=t.state(point2))

    f2, s2, m2 = fold(2), switch(2), mix(2)
    gamma2, two2 = t.draw(109, 0, 2, 0), t.rounds(STAGE2, 2)
    point3, f3 = t.record(PUBLIC, 9, 0, 3, 1, 0, 0), fold(3)
    out.update(
        level2_point=sha3(elements(two1["challenges"])), level2_commitment=payloads(2)[0],
        level2_payload=sha3(t.body(payload2)), fold2_entry_state=f2["entry"], fold2_exit_state=f2["exit"],
        fold2_signed_supports=t.supports(2, 0, "canonical"), level2_claim=pairs(words(t.logged(2, "prefix_openings")))[0],
        fold2_entry_remaining=t.remaining(f2["response"]), fold2_wire=f2["wire"],
        fold2_response_nonce=f2["response_nonce"], fold2_work_nonce=f2["work_nonce"], fold2_remaining=f2["remaining"],
        ring2_points=s2["points"], ring2_state=s2["state"], ring2_nonces=s2["nonces"], ring2_remaining=s2["remaining"],
        ring2_bytes=t.remaining(f2["witness"]) - s2["remaining"], ring2_alpha_wire=s2["alpha_wire"],
        stage1_2_product_nonce=t.nonce(gamma2[0]), stage1_2_range_image=t.element(2, "range_image"),
        stage1_2_remaining=t.remaining(m2["binary"][0]), stage1_2_bytes=s2["remaining"] - t.remaining(m2["binary"][0]),
        stage2_2_binary_nonce=t.nonce(m2["binary"][0]), stage2_2_batch_nonce=t.nonce(m2["batch"][0]),
        stage2_2_binary=m2["binary"][1][0], stage2_2_batch=m2["batch"][1][0],
        stage2_2_remaining=t.remaining(m2["batch"][2]), stage2_2_mix_bytes=len(m2["wire"]),
        stage2_2_relation=t.element(2, "relation"), stage2_2_compression=t.element(2, "compression"),
        stage2_2_packing=t.element(2, "packing"), stage2_2_binary_weight=t.element(2, "binary_product"),
        stage2_2_bytes=t.remaining(m2["batch"][2]) - t.remaining(point3),
        fold3_entry_remaining=t.remaining(f3["response"]), fold3_nonce_bytes=len(f3["wire"]),
        fold3_entry_state=f3["entry"], fold3_exit_state=f3["exit"])
    if t.records[two1["end"]]["site"][:4] != (3, 0, 1, 1) or len(payloads(1)) != 2 or len(payloads(2)) != 1 or t.records[two2["end"]]["site"][:4] != (3, 0, 2, 1):
        raise ValueError("the native recursive Stage 2 replays have another endpoint")
    return json.dumps(out, indent=2) + "\n"


def main(argv):
    if argv and argv[0] == "--rustc":
        rustc(argv[1:], Path(os.environ["PGL_TERMINAL_SCRATCH"]))
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--trace", type=Path, help="read a saved native test log")
    parser.add_argument("--check", action="store_true", help="compare instead of writing")
    args = parser.parse_args(argv)
    trace = args.trace.read_text() if args.trace else capture()
    proof = pinned_proof(trace)
    for name, data in (("terminal_v1.json", render(trace, proof)), ("kind15_native_v1.json", render_kind15(trace, proof))):
        path = VECTOR / name
        if not args.check:
            path.write_text(data)
        elif path.read_text() != data:
            raise ValueError(f"{name} differs from native")


if __name__ == "__main__":
    main(sys.argv[1:])
