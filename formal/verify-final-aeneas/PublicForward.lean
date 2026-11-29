import VerifyFinal
import SourceResult

open Aeneas Aeneas.Std Result ControlFlow Error nightstream
open CompressionTrace (returned pushValue)
set_option maxHeartbeats 1000000
set_option maxRecDepth 2048
noncomputable section

open Aeneas Aeneas.Std
open nightstream lifecycle.bounded_depth lifecycle.bounded_depth.compression

private theorem eq_words (x y : List neo_math.field.Fq) (lengths : x.length = y.length) :
    (List.zip x y).allM (m := Result) (fun pair => ok (decide (pair.1 = pair.2))) =
      .ok (decide (x = y)) := by
  induction x generalizing y with
  | nil =>
    have empty := List.length_eq_zero_iff.mp lengths.symm
    subst y
    simp [pure]
  | cons a x ih =>
    cases y with
    | nil => simp at lengths
    | cons b y =>
      have len : x.length = y.length := by simpa using lengths
      by_cases same : a = b <;> simp [same, ih y len, pure]

private theorem array_eq (a b : Array neo_math.field.Fq 4#usize) :
    core.array.equality.PartialEqArray.eq neo_math.field.Fq.Insts.CoreCmpPartialEqFq a b =
      .ok (decide (a = b)) := by
  unfold core.array.equality.PartialEqArray.eq
  have lengths : a.length = b.length := by simp
  rw [ite_eq_left lengths]
  have same : a.val = b.val ↔ a = b := ⟨Aeneas.Std.Array.ext a b, fun h => h ▸ rfl⟩
  simpa [same, neo_math.field.Fq.Insts.CoreCmpPartialEqFq, neo_math.field.Fq.Insts.CoreCmpPartialEqFq.eq, core.cmp.PartialEq.ne.default, Std.bind_ok] using eq_words a.val b.val (by simp)

private theorem matches_iff (proof : FinalProof) (iteration : U64)
    (z0 current : Array neo_math.field.Fq 4#usize) :
    proof.matches iteration z0 current = .ok true ↔
      proof.iteration = iteration ∧ proof.z0 = z0 ∧ proof.current = current := by
  by_cases iter : proof.iteration = iteration <;> by_cases first : proof.z0 = z0 <;> simp [FinalProof.matches, array_eq, iter, first]

namespace RecursiveTrace

open lifecycle.bounded_depth.compression.BoundedDepth
open neo_reductions.engines.optimized_engine.verify

abbrev F := neo_math.field.Fq
abbrev Challenge := p3_field.extension.binomial_extension.BinomialExtensionField F F 2#usize
abbrev Fresh := neo_ccs.relations.CcsClaim neo_ajtai.types.Commitment F
abbrev Output := neo_ccs.relations.CeClaim neo_ajtai.types.Commitment F Challenge
abbrev Transcript := neo_transcript.poseidon2.Poseidon2Transcript

def UsesRelation (self : lifecycle.bounded_depth.BoundedDepth) (pc : U64) (params : neo_params.NeoParams)
    (rows : neo_ccs.relations.CcsStructure F) : Prop :=
  ∃ selected p, self.relations.index_usize (UScalar.cast .Usize (pc.wrapping_sub 1#u64)) = .ok selected ∧
    relation.Relation.impl.params selected = .ok p ∧ folding.params.Params.impl.inner p = .ok params ∧
    relation.Relation.impl.structure selected = .ok rows

private theorem fresh_forwards (self : lifecycle.bounded_depth.BoundedDepth)
    (initial post : Transcript) (steps : Steps) (fresh : Fresh) (output : Output)
    (h : verify_final_fresh self initial steps fresh (Array.make 1#usize [output]) = .ok (.Ok (), post)) :
    ∃ np cs input empty out profile words,
      UsesRelation self steps.pc np cs ∧
      (input : Slice Fresh).val = [fresh] ∧ (empty : Slice Output).val = [] ∧ (out : Slice Output).val = [output] ∧
      ns_compress.transcript.byte_words (alloc.vec.Vec.deref steps.argument.witness_commitment) = .ok words ∧
      compression_profile (alloc.vec.Vec.deref words) = .ok profile ∧
      optimized_verify_with_profile initial np cs input empty out steps.pi_ccs profile = .ok (.Ok true, post) := by
  unfold verify_final_fresh at h
  simp only [lift, Std.bind_ok] at h
  obtain ⟨selected, selectOk, h⟩ := returned h
  obtain ⟨words, hwords, h⟩ := returned h
  obtain ⟨params, hparams, h⟩ := returned h
  obtain ⟨np, hn, h⟩ := returned h
  obtain ⟨cs, hc, h⟩ := returned h
  obtain ⟨profile, hp, h⟩ := returned h
  obtain ⟨⟨result, updated⟩, hv, h⟩ := returned h
  refine ⟨np, cs, (Array.make 1#usize [fresh]).to_slice, (Std.Array.empty Output).to_slice,
    (Array.make 1#usize [output]).to_slice, profile, words, ⟨selected, params, selectOk, hparams, hn, hc⟩, rfl, rfl, rfl, hwords, hp, ?_⟩
  cases result with
  | Ok valid =>
    cases valid <;> simp [core.result.Result.Insts.CoreOpsTry.branch, Std.bind_ok] at h
    exact h ▸ hv
  | Err e =>
    obtain ⟨mapped, hm, h⟩ := returned h
    obtain ⟨_, _, hm⟩ := returned (show _ from hm)
    cases Result.ok_injective hm
    simp [core.result.Result.Insts.CoreOpsTry.branch, core.result.Result.Insts.CoreOpsTry_traitFromResidualResult.from_residual,
      Bind.bind, Std.bind_ok] at h

def StepsForward (self : lifecycle.bounded_depth.BoundedDepth) (key : ns_compress.key.VerificationKey)
    (iteration : U64) (z0 current : Array F 4#usize) (steps : Steps) (times : VerifyTimes) : Prop :=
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
    ns_compress.verifier.verify post key (alloc.vec.Vec.deref statements) steps.argument = .ok (.Ok times.argument, finish)

theorem verify_final_forwards (self : lifecycle.bounded_depth.BoundedDepth) (key : ns_compress.key.VerificationKey)
    (iteration : U64) (z0 current : Array F 4#usize) (proof : FinalProof) (times : VerifyTimes)
    (h : verify_final self key iteration z0 current proof = .ok (.Ok times)) :
    proof.iteration = iteration ∧ proof.z0 = z0 ∧ proof.current = current ∧ iteration < neo_params.nightstream_p64_k14.Q ∧
    match proof.steps with
    | none => iteration = 0#u64 ∧ current = z0
    | some steps => StepsForward self key iteration z0 current steps times := by
  unfold verify_final at h
  obtain ⟨same, hs, h⟩ := returned h
  cases same with
  | false => cases Result.ok_injective h
  | true =>
    obtain ⟨hi, hz, hc⟩ := (matches_iff ..).mp hs
    refine ⟨hi, hz, hc, ?_⟩
    by_cases large : iteration >= neo_params.nightstream_p64_k14.Q
    · simp [large] at h
    simp only [ite_true, ite_eq_right large] at h
    have small := lt_of_not_ge large
    refine ⟨small, ?_⟩
    cases branch : proof.steps with
    | none =>
      by_cases zero : iteration = 0#u64
      · refine ⟨zero, ?_⟩
        by_contra unequal
        simp [branch, zero, array_eq, unequal] at h
      · simp [branch, zero] at h
    | some steps =>
      simp only [branch] at h
      obtain ⟨slotsResult, hs, h⟩ := returned h
      cases slotsResult with
      | Err e =>
        simp [core.result.Result.Insts.CoreOpsTry.branch, core.result.Result.Insts.CoreOpsTry_traitFromResidualResult.from_residual, Bind.bind, Std.bind_ok] at h
      | Ok slots =>
        simp only [core.result.Result.Insts.CoreOpsTry.branch, Std.bind_ok] at h
        obtain ⟨claimResult, hc, h⟩ := returned h
        cases claimResult with
        | Err e =>
          simp [core.result.Result.Insts.CoreOpsTry_traitFromResidualResult.from_residual, Bind.bind, Std.bind_ok] at h
        | Ok pair =>
          rcases pair with ⟨fresh, output⟩
          simp only [Std.bind_ok] at h
          obtain ⟨_, _, h⟩ := returned h
          obtain ⟨initial, hi, h⟩ := returned h
          obtain ⟨⟨freshResult, post⟩, hf, h⟩ := returned h
          cases freshResult with
          | Err e =>
            simp [core.result.Result.Insts.CoreOpsTry_traitFromResidualResult.from_residual, Bind.bind, Std.bind_ok] at h
          | Ok _ =>
            obtain ⟨np, cs, input, empty, out, profile, words, relationUsed, hin, he, hout, hwords, hp, hver⟩ := fresh_forwards self initial post steps fresh output hf
            change (Std.bind (ok _) _) = _ at h
            rw [Std.bind_ok] at h
            obtain ⟨_, _, h⟩ := returned h
            change (Std.bind (ok output) _) = _ at h
            rw [Std.bind_ok] at h
            obtain ⟨stmts, hst, h⟩ := returned h
            obtain ⟨⟨argResult, finish⟩, ha, h⟩ := returned h
            cases argResult with
            | Err e =>
              change (Std.bind (ok _) _) = _ at h
              rw [Std.bind_ok] at h
              obtain ⟨_, _, h⟩ := returned h
              cases Result.ok_injective h
            | Ok arg =>
              simp [Std.bind_ok] at h
              subst times
              exact ⟨slots, fresh, output, initial, post, np, cs, input, empty, out, profile, words, stmts, finish, hs, hc, hi, relationUsed, hin, he, hout, hwords, hp, hver, hst, ha⟩
theorem public_verify_final_forwards (v : circuit.Verifier) (caller : circuit.State)
    (key : circuit.CompressionKey) (proof : circuit.FinalProof)
    (h : circuit.Verifier.verify_final v caller key proof = .ok (.Ok ())) :
    proof.iteration = caller.iteration ∧ proof.z0 = caller.z0 ∧ proof.current = caller.current ∧
    caller.iteration < neo_params.nightstream_p64_k14.Q ∧
    match proof.steps with
    | none => caller.iteration = 0#u64 ∧ caller.current = caller.z0
    | some steps => ∃ times, StepsForward v.lifecycle key caller.iteration caller.z0 caller.current steps times := by
  simp only [circuit.Verifier.verify_final, circuit.State.impl.iteration, circuit.State.impl.z0,
    circuit.State.impl.current, Std.bind_ok] at h
  obtain ⟨status, hlower, h⟩ := returned h
  cases status with
  | Ok times =>
    obtain ⟨hi, hz, hc, hq, h⟩ := verify_final_forwards _ _ _ _ _ _ times hlower
    refine ⟨hi, hz, hc, hq, ?_⟩
    cases branch : proof.steps <;> rw [branch] at h
    · exact h
    · exact ⟨times, h⟩
  | Err e =>
    simp only [core.result.Result.Insts.CoreOpsTry.branch, Bind.bind, Std.bind_ok,
      core.result.Result.Insts.CoreOpsTry_traitFromResidualResult.from_residual] at h
    obtain ⟨_, _, h⟩ := returned h
    cases Result.ok_injective h

end RecursiveTrace
