import ProtogaLattice.Implementation.Compression.Akita.Registered.KeyCheck

/-! # Registered span columns and the exact digit sums of the lane matrix -/

namespace ProtogaLattice.Exec.IVC.Lane.RegisteredReplay
open CompressedArgument Finset Compression.Verifier Protocols Circuit
attribute [local instance] Circuit.fact_nonSquare_v1

def columnSlot {e : ℕ} (spans : List Span) (β : List E) (form : ℕ → E) (c : Fin (2^e)) : E :=
  let p := spanPlace 41 v1LaneFirstColumn spans c.val
  if c.val = 0 ∨ 2^19 * 64 < p.1 + p.2 then 0
  else slotValue 64 (2^19) β (3:Base) form p.1 p.2

theorem runRows_columnSlot {e : ℕ} (spans : List Span) (cs : FieldCCS Base 25 e 4)
    (m : Fin 4) (y : Fin (2^25)) (β : List E) (form : ℕ → E) :
    let L := (spanLayoutC e (2^19) 64 41 v1LaneFirstColumn spans).span
    (((Compress.Lane.runRows (ℓ₀:=6) (ℓ₁:=19) L cs).entries m y).map fun entry =>
      algebraMap Base E entry.2 * slotValue 64 (2^19) β (1:Base) form entry.1 1).sum =
      ∑ b : Fin e → Bool, algebraMap Base E (cs.M m ((binEquiv 25).symm y) b) *
        columnSlot spans β form (binEquiv e b) := by
  have guard : m.val < 4 ∧ y.val < 2 ^ (6 + 19) := ⟨m.isLt, y.isLt⟩
  simp only [Compress.Lane.runRows, dite_eq_left guard, Fin.eta, List.map_map,
    Function.comp_apply, Finset.sum_map_toList, Fintype.sum_sigma]
  refine sum_congr rfl fun b _ => ?_
  have pos : 0 < 64 := by decide
  simp only [show (2:ℕ)^6 = 64 by decide, (spanLayoutC_lane _).1, (spanLayoutC_lane _).2,
    Nat.div_add_mod, slotValue_eq pos, sum_range_one, pow_zero, map_one, one_mul, add_zero,
    columnSlot, binEquiv_eq_zero_iff]
  let p := spanPlace 41 v1LaneFirstColumn spans (binEquiv e b)
  rw [Fin.sum_univ_eq_sum_range (fun i => algebraMap Base E
    ((if b = fun _ => false then 0 else cs.M m ((binEquiv 25).symm y) b) * 3 ^ i) *
      blockForm 64 (2^19) β form (p.1 + i)), spanLayoutC_width_apply, spanWidth]
  by_cases zero : b = fun _ => false
  · simp [zero]
  by_cases fits : p.1 + p.2 ≤ 2^19 * 64
  · rw [ite_eq_left fits, ite_eq_right (not_or.mpr ⟨zero, not_lt.mpr fits⟩)]
    simp only [ite_eq_right zero, map_mul, mul_sum, mul_assoc, p]
  · rw [ite_eq_right fits, ite_eq_left (Or.inr (lt_of_not_ge fits)), sum_range_zero, mul_zero]
end ProtogaLattice.Exec.IVC.Lane.RegisteredReplay
