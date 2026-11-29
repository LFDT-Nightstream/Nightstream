import VerifyFinal
import SourceResult

open Aeneas Aeneas.Std Result nightstream CompressionTrace
open lifecycle.bounded_depth.compression

namespace Nightstream.FreshClaimBinding

private abbrev F := neo_math.field.Fq
private abbrev K := p3_field.extension.binomial_extension.BinomialExtensionField F F 2#usize
private abbrev FreshInput := neo_ccs.relations.CcsClaim neo_ajtai.types.Commitment F
private abbrev Output := neo_ccs.relations.CeClaim neo_ajtai.types.Commitment F K

private theorem clone_commitment {c clone : neo_ajtai.types.Commitment}
    (h : neo_ajtai.types.Commitment.Insts.CoreCloneClone.clone c = .ok clone) :
    clone = c := by
  unfold neo_ajtai.types.Commitment.Insts.CoreCloneClone.clone at h
  simp only [core.clone.impls.CloneUsize.clone, lift, bind_ok] at h
  obtain ⟨v, hv, hc⟩ := returned h
  unfold alloc.vec.CloneVec.clone at hv
  obtain ⟨s, hs, hv⟩ := returned hv
  have identity := Slice.clone_spec (s := c.data.slice)
    (clone := neo_math.field.Fq.Insts.CoreCloneClone.clone) (fun _ _ => rfl)
  change Slice.clone neo_math.field.Fq.Insts.CoreCloneClone.clone c.data.slice = .ok s at hs
  rw [hs, WP.spec_ok] at identity
  subst s
  cases Result.ok.injEq.mp hv
  cases Result.ok.injEq.mp hc
  rfl

def Bound (self : lifecycle.bounded_depth.BoundedDepth) (key : ns_compress.key.VerificationKey)
    (iteration : U64) (z0 current : Aeneas.Std.Array F 4#usize) (steps : Steps)
    (slots : Slice (Output × U64)) (fresh : FreshInput) (output : Output) : Prop :=
  BoundedDepth.check_key_size self key = .ok (.Ok ()) ∧ fresh.c = steps.fresh.c ∧ fresh.adv = none ∧
  ∃ (blocks : Usize) (depths : alloc.vec.Vec U64) (layout : ns_compress.layout.Layout), ∃ stateSlots digest,
    BoundedDepth.slot_depths slots = .ok depths ∧ key.blocks = .ok blocks ∧
    BoundedDepth.compression_layout self blocks steps.pc depths.deref = .ok (.Ok layout) ∧
    BoundedDepth.state_slots self slots = .ok (.Ok stateSlots) ∧
    nightstream_fprime.bounded_depth.words.State.hash
      ⟨self.keys, iteration, z0, current, steps.pc, stateSlots⟩ = .ok digest ∧
    nightstream_fprime.bounded_depth.words.encode_digest digest = .ok fresh.x ∧
    fresh.m_in = 320#usize ∧
    steps.fresh.claim fresh.x.deref = .ok output

theorem final_fresh_claims (self : lifecycle.bounded_depth.BoundedDepth)
    (key : ns_compress.key.VerificationKey) (iteration : U64) (z0 current : Aeneas.Std.Array F 4#usize)
    (steps : Steps) (slots : Slice (Output × U64)) (fresh : FreshInput) (output : Output)
    (ok : BoundedDepth.final_fresh_claims self key iteration z0 current steps slots = .ok (.Ok (fresh, output))) :
    Bound self key iteration z0 current steps slots fresh output := by
  unfold BoundedDepth.final_fresh_claims at ok
  obtain ⟨checked, keyOk, ok⟩ := returned ok
  cases checked with
  | Err e => simp [core.result.Result.Insts.CoreOpsTry.branch, core.result.Result.Insts.CoreOpsTry_traitFromResidualResult.from_residual, Bind.bind, bind_ok] at ok
  | Ok u =>
    simp only [core.result.Result.Insts.CoreOpsTry.branch, bind_ok] at ok
    obtain ⟨depths, ds, ok⟩ := returned ok
    obtain ⟨blocks, b, ok⟩ := returned ok
    obtain ⟨layoutResult, l, ok⟩ := returned ok
    cases layoutResult with
    | Err e => simp [core.result.Result.Insts.CoreOpsTry_traitFromResidualResult.from_residual, Bind.bind, bind_ok] at ok
    | Ok layout =>
      simp only [bind_ok] at ok
      obtain ⟨slotResult, ss, ok⟩ := returned ok
      cases slotResult with
      | Err e => simp [core.result.Result.Insts.CoreOpsTry_traitFromResidualResult.from_residual, Bind.bind, bind_ok] at ok
      | Ok stateSlots =>
        simp only [bind_ok] at ok
        obtain ⟨c, hc, ok⟩ := returned ok
        have eq := clone_commitment hc
        subst c
        obtain ⟨digest, d, ok⟩ := returned ok
        obtain ⟨words, w, ok⟩ := returned ok
        obtain ⟨width, wi, ok⟩ := returned ok
        obtain ⟨claim, o, ok⟩ := returned ok
        have width_eq : width = 320#usize := by
          unfold nightstream_fprime.package.v1_2.PUBLIC_WORDS nightstream_fprime.package.v1_2.PUBLIC_RING_COLUMNS
            nightstream_fprime.package.v1_2.RING_DEGREE at wi
          have ar := UScalar.mul_spec (x := 5#usize) (y := 64#usize) (by scalar_tac)
          rw [wi, WP.spec_ok] at ar
          apply UScalar.eq_of_val_eq
          simpa using ar
        cases Result.ok.injEq.mp ok
        exact ⟨keyOk, rfl, rfl, blocks, depths, layout, stateSlots, digest, ds, b, l, ss, d, w, width_eq, o⟩

open Lean Elab Command in
run_cmd do
  let axioms ← liftCoreM <| collectAxioms ``final_fresh_claims
  let allowed := [``propext, ``Classical.choice, ``Quot.sound, ``engine.Backend, ``engine.EngineError,
    ``alloc.rcs.arc.Arc, ``alloc.rcs.arc.Weak, ``neo_ccs.relations.CcsStructure,
    ``serde_json.error.Error, ``core.io.error.Error,
    ``lifecycle.bounded_depth.relation.CheckedFreshRows, ``nightstream_fprime.bounded_depth.WitnessPackage,
    ``neo_reductions.superneo_eval.opening_columns.OpeningColumns,
    ``neo_reductions.superneo_eval.matrix_window.RetainedMatrixWindow, ``std.sync.poison.mutex.Mutex, ``lifecycle.bounded_depth.relation.RelationError,
    ``ns_compress.akita.verifier.Verifier,
    ``std.sync.once_lock.OnceLock, ``alloc.rcs.arc.Arc.Insts.CoreOpsDerefDeref.deref,
    ``lifecycle.bounded_depth.BoundedDepthError.Insts.CoreConvertFromError.from,
    ``ns_compress.table_poles_fit, ``ns_compress.akita.KEY20_SCHEDULE_BYTES, ``ns_compress.akita.KEY20_VERIFICATION_KEY_BYTES,
    ``ns_compress.akita.KEY30_SCHEDULE_BYTES, ``ns_compress.akita.KEY30_VERIFICATION_KEY_BYTES,
    ``ns_compress.layout.count_slices, ``ns_compress.layout.place_witnesses, ``ns_compress.layout.vars_for,
    ``BoundedDepth.slot_depths,
    ``folding.claims.RunningInstance.zero_public_columns, ``neo_ccs.matrix.PackedSignedUnit.value, ``Fresh.cells,
    ``p3_field.extension.binomial_extension.BinomialExtensionField.Insts.CoreCloneClone.clone]
  let extra := axioms.toList.filter fun a => !allowed.contains a
  unless extra.isEmpty do throwError m!"Unexpected assumptions in final_fresh_claims: {extra}"

end Nightstream.FreshClaimBinding
