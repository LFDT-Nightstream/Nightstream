import PublicForward
import AkitaOpeningAdapter

open Aeneas Aeneas.Std Result ControlFlow Error nightstream
open CompressionTrace (returned pushValue)
open nightstream lifecycle.bounded_depth lifecycle.bounded_depth.compression

set_option maxHeartbeats 1000000
set_option maxRecDepth 2048
noncomputable section

namespace CompressionTrace

open ns_compress

def AcceptedOpenings (start finish : Sponge) (vk : key.VerificationKey) (st : Slice Statement) (p : Proof) : Prop :=
  ∃ blocks shape e sessionBytes parameters akita openings,
    key.VerificationKey.blocks vk = .ok blocks ∧
    ns_compress.layout st blocks = .ok (.Ok shape) ∧
    verifier.read_evaluations start vk st p shape = .ok (.Ok e, finish) ∧
    EvaluationTrace start finish vk st p shape e ∧
    (∃ startTime durations, e.check startTime shape st p = .ok (.Ok durations)) ∧
    transcript.session finish SESSION = .ok sessionBytes ∧
    layout.Layout.shape shape = .ok parameters ∧
    key.VerificationKey.impl.akita vk parameters = .ok (.Ok akita) ∧
    ns_compress.akita.verifier.opening_requests vk p e.key_point (Array.to_slice e.row_point) e.rho shape = .ok openings ∧
    IdealRow e ∧ CheckedRequests vk p e shape openings ∧
    ns_compress.akita.verifier.Verifier.verify akita openings (alloc.vec.Vec.deref p.opening)
      (alloc.vec.Vec.deref sessionBytes) = .ok (.Ok ())

theorem accepted_openings (start finish : Sponge) (vk : key.VerificationKey) (st : Slice Statement) (p : Proof)
    (times : verifier.VerifierTimes) (h : verifier.verify start vk st p = .ok (.Ok times, finish)) :
    AcceptedOpenings start finish vk st p := by
  unfold verifier.verify at h
  obtain ⟨startTime, _, h⟩ := returned h
  obtain ⟨blocks, hb, h⟩ := returned h
  obtain ⟨result, hl, h⟩ := returned h
  cases result with
  | Err e =>
    simp [core.result.Result.Insts.CoreOpsTry.branch, core.result.Result.Insts.CoreOpsTry_traitFromResidualResult.from_residual] at h
  | Ok shape =>
    simp only [core.result.Result.Insts.CoreOpsTry.branch, bind_ok] at h
    obtain ⟨⟨result, post⟩, he, h⟩ := returned h
    cases result with
    | Err e => simp [core.result.Result.Insts.CoreOpsTry_traitFromResidualResult.from_residual] at h
    | Ok e =>
      change (Std.bind (ok _) _) = _ at h
      rw [Std.bind_ok] at h
      obtain ⟨sessionBytes, hs, h⟩ := returned h
      obtain ⟨result, hc, h⟩ := returned h
      cases result with
      | Err err => simp [core.result.Result.Insts.CoreOpsTry_traitFromResidualResult.from_residual] at h
      | Ok pair =>
        rcases pair with ⟨rest, matrices⟩
        change (Std.bind (ok _) _) = _ at h
        rw [Std.bind_ok] at h
        obtain ⟨parameters, hp, h⟩ := returned h
        obtain ⟨result, hv, h⟩ := returned h
        cases result with
        | Err err => simp [core.result.Result.Insts.CoreOpsTry_traitFromResidualResult.from_residual] at h
        | Ok akita =>
          change (Std.bind (ok _) _) = _ at h
          rw [Std.bind_ok] at h
          obtain ⟨_, _, h⟩ := returned h
          simp only [lift, bind_ok] at h
          obtain ⟨openings, ho, h⟩ := returned h
          obtain ⟨result, ha, h⟩ := returned h
          cases result with
          | Err err => simp [core.result.Result.Insts.CoreOpsTry_traitFromResidualResult.from_residual] at h
          | Ok _ =>
            change (Std.bind (ok _) _) = _ at h
            rw [Std.bind_ok] at h
            obtain ⟨_, _, h⟩ := returned h
            cases Result.ok_injective h
            have trace := read_evaluations_trace _ _ _ _ _ _ _ he
            refine ⟨blocks, shape, e, sessionBytes, parameters, akita, openings, hb, hl,
              he, trace, ⟨startTime, (rest, matrices), hc⟩, hs, hp, hv, ho, ?_⟩
            obtain ⟨_, _, _, _, _, _, _, _, _, _, _, _, _,
  _, _, _, _, row, _⟩ := trace
            exact ⟨idealRow_of_success e row, checked_requests _ _ _ _ _ (actual_word_requests _ _ _ _ _ ho) row, ha⟩

end CompressionTrace

namespace RecursiveTrace

open lifecycle.bounded_depth.compression.BoundedDepth neo_reductions.engines.optimized_engine.verify

def StepsToOpenings (self : lifecycle.bounded_depth.BoundedDepth) (key : ns_compress.key.VerificationKey)
    (iteration : U64) (z0 current : Array F 4#usize) (steps : Steps) : Prop :=
  ∃ slots fresh output initial post np cs input empty out profile words statements finish,
    final_slots self iteration steps = .ok (.Ok slots) ∧
    final_fresh_claims self key iteration z0 current steps (alloc.vec.Vec.deref slots) = .ok (.Ok (fresh, output)) ∧
    neo_transcript.poseidon2.Poseidon2Transcript.new_v1_2 = .ok initial ∧
    UsesRelation self steps.pc np cs ∧
    (input : Slice Fresh).val = [fresh] ∧ (empty : Slice Output).val = [] ∧ (out : Slice Output).val = [output] ∧
    ns_compress.transcript.byte_words (alloc.vec.Vec.deref steps.argument.witness_commitment) = .ok words ∧
    compression_profile (alloc.vec.Vec.deref words) = .ok profile ∧
    optimized_verify_with_profile initial np cs input empty out steps.pi_ccs profile = .ok (.Ok true, post) ∧
    compression_statements self steps.pc (alloc.vec.Vec.deref slots) output = .ok statements ∧
    CompressionTrace.AcceptedOpenings post finish key (alloc.vec.Vec.deref statements) steps.argument

theorem public_verify_final_openings (v : circuit.Verifier) (caller : circuit.State)
    (key : circuit.CompressionKey) (proof : circuit.FinalProof)
    (h : circuit.Verifier.verify_final v caller key proof = .ok (.Ok ())) :
    proof.iteration = caller.iteration ∧ proof.z0 = caller.z0 ∧ proof.current = caller.current ∧
    caller.iteration < neo_params.nightstream_p64_k14.Q ∧
    match proof.steps with
    | none => caller.iteration = 0#u64 ∧ caller.current = caller.z0
    | some steps => StepsToOpenings v.lifecycle key caller.iteration caller.z0 caller.current steps := by
  obtain ⟨hi, hz, hc, hq, steps⟩ := public_verify_final_forwards _ _ _ _ h
  refine ⟨hi, hz, hc, hq, ?_⟩
  cases branch : proof.steps with
  | none => rw [branch] at steps; exact steps
  | some s =>
    rw [branch] at steps
    obtain ⟨times, slots, fresh, output, initial, post, np, cs, input, empty, out, profile, words,
      statements, finish, hs, hc, hi, relationUsed, hin, he, hout, hwords, hp, hver, hst, ha⟩ := steps
    exact ⟨slots, fresh, output, initial, post, np, cs, input, empty, out, profile, words, statements,
      finish, hs, hc, hi, relationUsed, hin, he, hout, hwords, hp, hver, hst, CompressionTrace.accepted_openings _ _ _ _ _ times.argument ha⟩

end RecursiveTrace

open Lean Elab Command in
run_cmd do
  let axioms ← liftCoreM <| collectAxioms ``RecursiveTrace.public_verify_final_openings
  let allowed := [
    ``Classical.choice, ``Quot.sound, ``alloc.rcs.arc.Arc, ``alloc.rcs.arc.Arc.Insts.CoreOpsDerefDeref.deref,
    ``circuit.Error.Insts.CoreConvertFromBoundedDepthError.from, ``core.io.error.Error,
    ``core.time.Duration, ``engine.Backend,
    ``engine.EngineError, ``lifecycle.bounded_depth.BoundedDepthError.Insts.CoreConvertFromError.from,
    ``folding.claims.has_canonical_lanes, ``folding.claims.RunningInstance.zero_public_columns,
    ``lifecycle.bounded_depth.compression.Relation.physical_rows,
    ``lifecycle.bounded_depth.relation.Relation.has_claim_layout,
    ``lifecycle.bounded_depth.compression.VerifyTimes.Insts.CoreDefaultDefault.default,
    ``lifecycle.bounded_depth.compression.fresh_failure,
    ``lifecycle.bounded_depth.relation.RelationError,
    ``neo_ccs.relations.CcsStructure,
    ``alloc.rcs.arc.Weak, ``application.builder.ApplicationError, ``lifecycle.encoding.ProofCodecError,
    ``lifecycle.bounded_depth.relation.CheckedFreshRows, ``nightstream_fprime.bounded_depth.StepPackage,
    ``neo_reductions.superneo_eval.matrix_window.RetainedMatrixWindow, ``std.sync.poison.mutex.Mutex,
    ``ns_compress.PhysicalRows, ``ns_compress.PhysicalRows.factored,
    ``neo_reductions.superneo_eval.opening_columns.OpeningColumns,
    ``neo_ccs.matrix.PackedSignedUnit.value, ``ns_compress.PhysicalRows.dynamic_shape, ``ns_compress.fits_relation,
    ``ns_compress.layout.count_slices, ``ns_compress.layout.place_witnesses, ``ns_compress.layout.vars_for,
    ``ns_compress.layout.Schedules.dimensions, ``ns_compress.akita.Schedules.of_blocks,
    ``lifecycle.bounded_depth.compression.BoundedDepth.compression_claims, ``ns_compress.error_terms,
    ``lifecycle.bounded_depth.compression.BoundedDepth.slot_depths, ``lifecycle.bounded_depth.compression.Fresh.cells, ``ns_compress.akita.Shape,
    ``neo_reductions.engines.pi_ccs_joint_protocol.check_commitment,
    ``neo_reductions.sumcheck.poly_eval_k, ``neo_reductions.engines.pi_ccs_joint.ALPHA_TAG,
    ``neo_reductions.engines.pi_ccs_joint.GAMMA_TAG, ``neo_reductions.engines.pi_ccs_joint.ROUND_CHALLENGE_TAG,
    ``neo_reductions.engines.pi_ccs_joint_protocol.RATE, ``neo_reductions.engines.pi_ccs_joint_protocol.check_round,
    ``neo_reductions.engines.pi_ccs_joint_protocol.statement_dims,
    ``neo_reductions.engines.pi_ccs_joint_protocol.validate_outputs, ``neo_reductions.engines.pi_ccs_joint_protocol.verifier_initial,
    ``neo_reductions.engines.pi_ccs_joint_protocol.verifier_terminal, ``neo_transcript.poseidon2.Poseidon2Transcript.state_prefix_v1_2,
    ``alloc.string.String.Insts.CoreConvertFromShared0Str.from, ``core.slice.iter.Iter.Insts.CoreIterTraitsIteratorIteratorSharedAT.any,
    ``neo_reductions.engines.pi_ccs_joint.ProtocolTrace.Insts.CoreDefaultDefault.default,
    ``p3_field.extension.binomial_extension.BinomialExtensionField.Insts.CoreCloneClone.clone,
    ``p3_field.extension.binomial_extension.BinomialExtensionField.Insts.CoreCmpPartialEqBinomialExtensionField.eq,
    ``ns_compress.akita.verifier.Verifier, ``ns_compress.akita.verifier.Verifier.verify,
    ``ns_compress.key.VerificationKey.impl.akita,
    ``ns_compress.layout.Layout.key_block_vars, ``ns_compress.layout.Layout.shape,
    ``ns_compress.transcript.session,
    ``ns_compress.weights.matrix.same_address,
    ``propext, ``serde_json.error.Error,
    ``std.sync.once_lock.OnceLock, ``std.time.Instant, ``std.time.Instant.elapsed, ``std.time.Instant.now]
  let extra := axioms.toList.filter (fun decl => !allowed.contains decl)
  unless extra.isEmpty do
    throwError m!"Unexpected assumptions in public_verify_final_openings: {extra}"

#print axioms RecursiveTrace.public_verify_final_openings
