import SlotWindow

open Aeneas Aeneas.Std Result ControlFlow nightstream ns_compress CompressionTrace
open NightstreamFPrime.Spec NightstreamFPrime.Spec.Compression
open NightstreamFPrime.Export.BoundedDepth.OpeningRequestsRust
open scoped Production

noncomputable section
namespace Nightstream.SlotEvaluation

abbrev Tables := alloc.vec.Vec Window

def correctTables (form : Row) (ratio : F) (v : Tables) : Prop :=
  ∀ n w, v.val[n]? = some w → correctWindow form ratio n w

private theorem build (widest : U8) (ratio : U64) (form : Row) (v out : Tables) (p : U64) (k : Usize)
    (length : v.val.length = k.val + 1) (good : correctTables form (ClaimRows.lane ratio) v)
    (power : ClaimRows.lane p = (ClaimRows.lane ratio) ^ k.val)
    (run : weights.make_windows_loop widest ratio form v p k = .ok out) :
    correctTables form (ClaimRows.lane ratio) out := by
  unfold weights.make_windows_loop loop at run
  obtain ⟨_, step, rest⟩ := returned run
  unfold weights.make_windows_loop.body at step
  simp only [lift, bind_ok] at step
  split at step
  next more =>
    obtain ⟨last, lookup, step⟩ := returned step
    obtain ⟨next, make, step⟩ := returned step
    obtain ⟨added, append, step⟩ := returned step
    obtain ⟨nextPower, mul, step⟩ := returned step
    cases Result.ok.injEq.mp step
    have lt : k.val < widest.val := by
      change k.val < (UScalar.cast .Usize widest).val at more
      simpa only [U8.cast_Usize_val_eq] using more
    have bound := U8.le_max widest
    change widest.val ≤ 255 at bound
    rw [show last.deref = last.slice from Slice.ext _ _ (by simp [alloc.vec.Vec.deref, alloc.vec.Vec.val])] at make
    have nw := nextWindow (by omega) power (good _ _ (MatrixDispatch.readVec lookup)) make
    have app := pushValue append
    have inc := sliceNextIndex v.slice k (by change k.val < v.val.length; omega)
    apply build widest ratio form added out nextPower (k.wrapping_add 1#usize) _ _ _ rest
    · rw [app, inc]; simp [length]
    · intro n w found
      rw [app] at found
      by_cases room : n < v.val.length
      · exact good _ _ ((List.getElem?_append_left room).symm.trans found)
      · have eq : n = k.val+1 := by
          have b := (List.getElem?_eq_some_iff.mp found).1
          simp only [List.length_append, List.length_cons, List.length_nil] at b
          omega
        subst n
        rw [← length, List.getElem?_append_right (Nat.le_refl _), Nat.sub_self] at found
        cases Option.some.inj found
        exact nw
    · rw [inc, pow_succ, ← power]
      change (nextPower.val:F) = (p.val:F) * (ratio.val:F)
      rw [← Nat.cast_mul]
      apply Fin.ext
      change nextPower.val % fieldModulus = _ % fieldModulus
      rw [PoseidonReplay.mul_value _ _ _ mul, Nat.mod_mod]
  next done =>
    cases Result.ok.injEq.mp step
    cases Result.ok.injEq.mp rest
    exact good
termination_by widest.val - k.val
decreasing_by rw [inc]; omega

theorem generated {widths : Slice U8} {ratio : U64} {form : Row} {tables : Tables}
    (ok : weights.slot_windows widths ratio form = .ok tables) :
    correctTables form (ClaimRows.lane ratio) tables := by
  unfold weights.slot_windows at ok
  obtain ⟨widest, _, ok⟩ := returned ok
  unfold weights.make_windows at ok
  simp only [lift, bind_ok] at ok
  obtain ⟨v, pushed, ok⟩ := returned ok
  have one : neo_math.field.Fq.new 1#u64 = .ok 1#u64 := by
    unfold neo_math.field.Fq.new neo_math.field.Q neo_params.nightstream_p64_k14.Q
    rw [ite_eq_right (by decide)]
  rw [one, bind_ok] at ok
  have singleton := pushValue pushed
  apply build _ _ _ _ _ _ _ _ _ _ ok
  · rw [singleton]; rfl
  · intro n w read
    rw [singleton] at read
    change [alloc.vec.Vec.new Row][n]? = some w at read
    cases n with
    | zero =>
      cases Option.some.inj read
      exact ⟨rfl, by intro t r h; simp [alloc.vec.Vec.new] at h⟩
    | succ n => simp at read
  · change (1:F) = _ ^ 0
    rw [pow_zero]

#print axioms generated
end Nightstream.SlotEvaluation
