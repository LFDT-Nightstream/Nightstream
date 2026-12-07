import ProtogaLattice.Proofs.History.Extraction.Adaptive.Fold.Game
import Mathlib.Data.Fintype.Pigeonhole

/-!
# Existence of a short vector for each fixed v1 commitment key

For Definition 3 of ProtogaLattice (ePrint 2026/1317, §2.5), the Boolean
constant-polynomial inputs outnumber the rank-17 commitments. This finite
cardinality argument gives an existential witness for each matrix.
-/

namespace ProtogaLattice.Exec.IVC.FixedSetupKernel

open ProtogaLattice.Math ProtogaLattice.Relations Matrix
open AdaptiveFoldGame

abbrev Q := Params.v1Modulus
abbrev R := NegaQ Q 64

theorem capacity_lt {q bits dimension rank width : ℕ}
    (fits : q ≤ 2^bits) (room : bits*dimension*rank < width) :
    (q^dimension)^rank < 2^width := by
  calc (q^dimension)^rank ≤ ((2^bits)^dimension)^rank :=
      Nat.pow_le_pow_left (Nat.pow_le_pow_left fits _) _
    _ = 2^(bits*dimension*rank) := by rw [pow_mul,pow_mul]
    _ < 2^width := Nat.pow_lt_pow_right (by decide) room

theorem cardinal_room {q bits dimension rank width : ℕ} [NeZero q]
    (fits : q ≤ 2^bits) (room : bits*dimension*rank < width) :
    Fintype.card (Fin rank → Fin dimension → ZMod q) < Fintype.card (Fin width → Bool) := by
  simp only [Fintype.card_fun,Fintype.card_fin,ZMod.card,Fintype.card_bool]
  exact capacity_lt fits room

theorem commitment_card_lt :
    Fintype.card (Fin 17 → Fin 64 → ZMod Q) < Fintype.card (Fin (2^19) → Bool) :=
  cardinal_room (q := Q) (rank := 17) (dimension := 64) (width := 2^19) (bits := 64) (by decide) (by decide)

theorem constant_norm_one : (negaNorm Q 64).norm 1 ≤ 1 := by
  apply negaInfNorm_le_iff.mpr
  intro i
  have h := negaCabs_cf_θ_pow_le (q := Q) (0 : Fin 64) i
  simp only [Fin.val_zero,pow_zero] at h
  exact h.trans (by split <;> decide)

theorem exists_unit_kernel (A : Matrix (Fin 17) (Fin (2^19)) R) :
    ∃ v, IsMSISSolution (negaNorm Q 64) A 1 v := by
  classical
  let _ : Nontrivial R := (Nega.cf (ZMod Q) 64).toEquiv.nontrivial
  let bits (x : Fin (2^19) → Bool) (j : Fin (2^19)) : R := if x j then 1 else 0
  let coordinates (x : Fin (2^19) → Bool) (i : Fin 17) := Nega.cf (ZMod Q) 64 ((A *ᵥ bits x) i)
  obtain ⟨x,y,different,same⟩ := Fintype.exists_ne_map_eq_of_card_lt coordinates commitment_card_lt
  have collision : A *ᵥ bits x = A *ᵥ bits y :=
    funext fun i => (Nega.cf (ZMod Q) 64).injective (congrFun same i)
  refine ⟨bits x - bits y,sub_ne_zero.mpr ?_,by rw [mulVec_sub,collision,sub_self],?_⟩
  · intro h
    apply different
    funext j
    have hj := congrFun h j
    cases hx : x j <;> cases hy : y j <;> simp [bits,hx,hy] at hj ⊢
  · apply (negaNorm Q 64).vecNorm_le_iff.mpr
    intro j
    change (negaNorm Q 64).norm (bits x j - bits y j) ≤ 1
    cases hx : x j <;> cases hy : y j <;>
      simp [bits,hx,hy,NormModel.norm_zero,NormModel.norm_neg,constant_norm_one]

theorem exists_break (a : Application) (seed : List UInt8) : ∃ b, (a.relation seed).breaks b := by
  obtain ⟨v,nz,kernel,short⟩ := exists_unit_kernel ((a.lane seed).key.map RqC.toRq)
  refine ⟨fun j => RqC.ofRq (v j),?_⟩
  change IsMSISSolution (negaNorm Q 64) _ Params.v1.chainMSIS (fun j => RqC.toRq (RqC.ofRq (v j)))
  simp only [RqC.toRq_ofRq]
  exact ⟨nz,kernel,short.trans (by decide)⟩

end ProtogaLattice.Exec.IVC.FixedSetupKernel
