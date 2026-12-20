import W24MediumFreshValue
import W24MediumRegistration

set_option autoImplicit false

namespace ProtogaLattice.Akita.Fresh24.Transaction.Wire.Medium.Native

open Exec Math Compression.Lib
open Exec.Memory (fieldModulus)
open Exec.IVC.DirectFresh
open Exec.IVC.DirectFresh.ThreeRunCreate (linked512)
open Exec.IVC.HeterogeneousCreate.Create (columns)
open Pieces.V2 (Registered lanes)
open Pieces.V2.Medium (keep keep_iff compact_direct)
attribute [local instance] Circuit.fact_nonSquare_v1
attribute [local irreducible] Circuit.CompactLane.rowsOf Circuit.CompactLane.slotOn
attribute [local irreducible] Circuit.CompactLane.slotFC
local notation "E" => Fq2 fieldModulus 2

private theorem width_zero (C : IVC.HeterogeneousCreate.Create) (c : Fin 5)
    (col : Fin (columns c) → Bool) (zero : col = fun _ => false) :
    (lanes C c).lay.span.width col = 0 := by
  change spanWidth (columns c) (2 ^ 19) 64 41 Circuit.CompactLane.firstColumn
    (C.runFor c).spans col = 0
  have h : (binEquiv (columns c) col).val = 0 := (binEquiv_eq_zero_iff _ _).mpr zero
  simp [spanWidth, spanPlace, h]

private theorem private_lane (C : IVC.HeterogeneousCreate.Create) (c : Fin 5)
    (col : Fin (columns c) → Bool)
    (used : keep C c (binEquiv _ col).val = true) :
    col ≠ (fun _ => false) ∧ col ∉ (lanes C c).dk.cs.pubSet := by
  have lane := ((keep_iff C c col).mp used).1
  refine ⟨fun h => Nat.zero_ne_one ((width_zero C c col h).symm.trans lane), fun pub => ?_⟩
  rcases (compact_direct C c).pubWidths col pub with h | h
  · exact Nat.zero_ne_one (h.symm.trans lane)
  · exact (by decide : 41 ≠ 1) (h.symm.trans lane)

private theorem lane_known (r : Registered)
    (hidden : ∀ c col, r.profile.isLane c (binEquiv (r.geom.cols c) col).val = true →
      col ≠ (fun _ => false) ∧ col ∉ (r.lane c).dk.cs.pubSet)
    (g : Fin 2) (j : Fin (linked512.m g)) (i : ℕ) :
    (r.batches g).known (j, some 0) i = 0 := by
  let c := linked512.run g j
  change (∑ col : Fin (r.geom.cols c) → Bool,
    (if r.profile.isLane c i ∧ (binEquiv _ col).val = i then (1 : E) else 0) *
      algebraMap (ZMod fieldModulus) E
        (toZ (r.profile.directZ (fun _ => 0) c (r.hdr c).state (binEquiv _ col)))) = 0
  refine Finset.sum_eq_zero fun col _ => ?_
  split
  · rename_i h
    obtain ⟨live, rfl⟩ := h
    obtain ⟨ne, np⟩ := hidden c col live
    simp [DirectProfile.directZ, ne, np, Exec.toZ_zero]
  · exact zero_mul _

theorem freshKnown_lane_zero {l : Ledger} (r : Registration l) (e : Entry l)
    (d : Pieces.V2.Linked.Draws) (c : Fin 5) :
    freshKnown (r.protocol.registry e) d c (some 0) = 0 := by
  simp only [freshKnown, mle_eq_cubeSum, cubeSum_eq_sum_range,
    lane_known (r.protocol.registry e) (private_lane r.C), mul_zero, Finset.sum_const_zero]

end ProtogaLattice.Akita.Fresh24.Transaction.Wire.Medium.Native

#audit_axioms ProtogaLattice.Akita.Fresh24.Transaction.Wire.Medium.Native.freshKnown_lane_zero
