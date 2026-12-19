import W24CreateFreshValue
import W24CompactRows

set_option autoImplicit false

namespace ProtogaLattice.Akita.Fresh24.Transaction.Wire.Native

open Exec Math Compression.Lib
open Exec.Memory (fieldModulus)
open Exec.IVC.DirectFresh Exec.IVC.DirectFresh.ThreeRunCreate
attribute [local instance] Circuit.fact_nonSquare_v1
attribute [local irreducible] Circuit.CompactLane.rowsOf Circuit.CompactLane.slotOn
attribute [local irreducible] Circuit.CompactLane.slotFC
local notation "E" => Fq2 fieldModulus 2

private theorem private_lane (st : Compact.Statement) (c : Fin 3)
    (col : Fin (st.rows.frame.cols c) → Bool)
    (used : st.rows.profile.isLane c (binEquiv _ col).val = true) :
    col ≠ (fun _ => false) ∧ col ∉ (lanes st.rows.frame c).dk.cs.pubSet := by
  have lane := ((Profile.keep_iff st.claims c col).mp used).1
  constructor
  · intro h
    change spanWidth (st.claims.cols c) (2 ^ 19) 64 41 Circuit.CompactLane.firstColumn
      (st.claims.run c).spans col = 1 at lane
    have zero : (binEquiv (st.claims.cols c) col).val = 0 := (binEquiv_eq_zero_iff _ _).mpr h
    simp [spanWidth, spanPlace, zero] at lane
  · intro pub
    have widths := (Profile.compact_direct st.claims c).pubWidths col pub
    rw [lane] at widths
    contradiction

private theorem lane_known (r : Early.ApplicationRows)
    (hidden : ∀ c col, r.profile.isLane c (binEquiv (r.frame.cols c) col).val = true →
      col ≠ (fun _ => false) ∧ col ∉ (lanes r.frame c).dk.cs.pubSet)
    (g : Fin 2) (j : Fin (small512.m g)) (i : ℕ) :
    (r.batches g).known (j, some 0) i = 0 := by
  let c := small512.run g j
  change (∑ col : Fin (r.frame.cols c) → Bool,
    (if r.profile.isLane c i ∧ (binEquiv _ col).val = i then (1 : E) else 0) *
      algebraMap (ZMod fieldModulus) E
        (toZ (r.profile.directZ (fun _ => 0) c (r.header c).state (binEquiv _ col)))) = 0
  refine Finset.sum_eq_zero fun col _ => ?_
  split
  · rename_i h
    obtain ⟨live, rfl⟩ := h
    obtain ⟨ne, np⟩ := hidden c col live
    simp [DirectProfile.directZ, ne, np, Exec.toZ_zero]
  · exact zero_mul _

theorem freshKnown_lane_zero (st : Compact.Statement) (d : DirectBytes.Draws) (c : Fin 3) :
    freshKnown st.rows d c (some 0) = 0 := by
  simp only [freshKnown, mle_eq_cubeSum, cubeSum_eq_sum_range,
    lane_known st.rows (private_lane st), mul_zero, Finset.sum_const_zero]

end ProtogaLattice.Akita.Fresh24.Transaction.Wire.Native

#audit_axioms ProtogaLattice.Akita.Fresh24.Transaction.Wire.Native.freshKnown_lane_zero
