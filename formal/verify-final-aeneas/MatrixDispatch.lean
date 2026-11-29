import MatrixGroups
import MatrixKernelCall

open Aeneas Aeneas.Std Result nightstream ns_compress CompressionTrace
open NightstreamFPrime.Spec NightstreamFPrime.Spec.Compression
open NightstreamFPrime.Export.BoundedDepth.OpeningRequestsRust
open scoped Production

namespace Nightstream.MatrixDispatch

private abbrev Native := ClaimRows.Coord

def computed (st : Slice Statement) (u : weights.Uses) (ch : weights.Challenges) (g : Batch) (v : K) : Prop :=
  ∃ (s : Statement) (c : weights.Use) (terms : Slice weights.matrix.Term) (out : Native), pairAt st u g.1 = some (s,c) ∧ terms.val.map readTerm = g.2 ∧
    MatrixKernel.Call s c ch u.form terms out ∧ v = decodeNative out

private theorem accumulated {st : Slice Statement} {u : weights.Uses} {ch : weights.Challenges}
    {groups : Slice Group} (g : Usize) (w : akita.requests.Word) {out : Native}
    (run : weights.matrix.sum st u ch groups g w = .ok (.Ok out)) :
    ∃ vs : List K, List.Forall₂ (computed st u ch) ((groups.val.drop g.val).map batch) vs ∧
      decodeNative out = decode w + vs.sum := by
  rw [weights.matrix.sum.eq_1] at run
  dsimp only at run
  split at run
  next stop =>
    obtain ⟨v, projected, run⟩ := returned run
    cases core.result.Result.Ok.inj (Result.ok.injEq.mp run)
    have endAt : g.val = groups.val.length := congrArg UScalar.val stop
    exact ⟨[], by simp [endAt], by simpa only [List.sum_nil, add_zero] using decode_coordinate projected⟩
  next more =>
    obtain ⟨group, here, run⟩ := returned run
    obtain ⟨s, sr, run⟩ := returned run
    obtain ⟨c, cr, run⟩ := returned run
    obtain ⟨res, hr, run⟩ := returned run
    cases res with
    | Err err =>
      simp [core.result.Result.Insts.CoreOpsTry.branch,
        core.result.Result.Insts.CoreOpsTry_traitFromResidualResult.from_residual, bind_ok] at run
    | Ok v =>
      simp only [core.result.Result.Insts.CoreOpsTry.branch, lift, bind_ok, coordinate_projection] at run
      obtain ⟨w', add, run⟩ := returned run
      obtain ⟨inside, ix⟩ := List.getElem?_eq_some_iff.mp (readSlice here)
      have next := sliceNextIndex groups g inside
      obtain ⟨vs, hh, sum⟩ := accumulated _ w' run
      rw [next] at hh
      rw [List.drop_eq_getElem_cons inside, ix, List.map_cons]
      refine ⟨decodeNative v :: vs, .cons ?_ hh, ?_⟩
      · exact ⟨s,c,group.terms.deref,v, by simp [pairAt, batch, readSlice sr, readVec cr],
          by simp [batch, alloc.vec.Vec.deref, Slice.from_val], MatrixKernel.source hr, rfl⟩
      · rw [sum, decode_word_add add, List.sum_cons, add_assoc]
        rfl
termination_by groups.val.length - g.val
decreasing_by rw [sliceNextIndex _ _ inside]; omega

theorem fromSource {st : Slice Statement} {uses : weights.Uses} {ch : weights.Challenges} {out : Native}
    (run : weights.matrix_part st ch uses = .ok (.Ok out)) :
    ∃ vs : List K, List.Forall₂ (computed st uses ch) (plan st uses) vs ∧ decodeNative out = vs.sum := by
  unfold weights.matrix_part at run
  obtain ⟨gs, built, run⟩ := returned run
  obtain ⟨vs, outputs, sum⟩ := accumulated _ _ run
  have gsEq := groups built
  simp only [alloc.vec.Vec.deref, Slice.from_val] at outputs
  rw [← gsEq]
  exact ⟨vs, outputs, by simpa only [show decode akita.requests.Word.ZERO = 0 by unfold akita.requests.Word.ZERO; rfl,
    zero_add] using sum⟩

end Nightstream.MatrixDispatch
