import tests.Research.CycloRefresh.Suffix

/-! # Recovery of all eleven inputs with different light suffixes -/

namespace ProtogaLattice.Research.CycloRefresh
open ProtogaLattice ProtogaLattice.Math ProtogaLattice.Protocols ProtogaLattice.Relations
open ProtogaLattice.Params ProtogaLattice.Research.CycloRefresh.Interval
open Finset Function
set_option maxRecDepth 8000
noncomputable section
variable {m κ : ℕ} (A : Matrix (Fin κ) (Fin m) R)

theorem mix_bound (v : Fin 11 → Vec m) (x : Coins) (short : ∀ i, N.vecNorm (v i) ≤ 1)
    (coins : ∀ i, x i ∈ C) : N.vecNorm (mixInputs v x) ≤ 1408 := by
  have bound (s : Finset (Fin 11)) : N.vecNorm (∑ i ∈ s, x i • v i) ≤ #s * 128 := by
    induction s using Finset.induction_on with
    | empty =>
      rw [sum_empty]
      exact N.vecNorm_le_iff.mpr (fun _ => N.norm_zero.le.trans (Nat.zero_le _))
    | @insert i s outside ih =>
      rw [sum_insert outside, card_insert_of_notMem outside, add_mul, one_mul, add_comm (#s * 128)]
      exact (vecNorm_add_le ..).trans (Nat.add_le_add
        ((N.vecNorm_smul_le ..).trans (Nat.mul_le_mul
          (nega64ChallengeSet.opNorm_le _ (coins i)) (short i))) ih)
  exact (bound univ).trans (by simp)

def Suffix.finish (s : Suffix m κ) (v : Fin 11 → Vec m) (x : Coins) (h : Vec m) :=
  advance (third • seed (mixInputs v x) h s.coin) s.increments

theorem Batch.roundtrip (b : Batch m κ) (v : Fin 11 → Vec m) (x y : Coins)
    (h : Vec m) (g : Fin 11 → Vec m) (short : ∀ i, N.vecNorm (v i) ≤ 1)
    (pairs : ∀ i, x i ∈ C ∧ y i ∈ C ∧ y i ≠ x i)
    (base : b.base.Checks A) (siblings : ∀ i, (b.sibling i).Checks A)
    (hc : N.vecNorm h ≤ 1) (gc : ∀ i, N.vecNorm (g i) ≤ 1)
    (other : ∀ i, b.other i = (b.sibling i).finish v (update x i (y i)) (g i)) :
    let w := b.base.finish v x h
    ∀ i, (b.fork w).column x y w i = v i := by
  intro w i
  have inside (j) : update x i (y i) j ∈ C := by
    by_cases eq : j = i
    · simpa [eq] using (pairs i).2.1
    simpa [eq] using (pairs j).1
  have left : w - b.base.contribution w = mixInputs v x :=
    b.base.remove A base (mix_bound v x short fun j => (pairs j).1) hc
  have right : b.other i - (b.sibling i).contribution (b.other i) =
      mixInputs v (update x i (y i)) := by
    rw [other]
    exact (b.sibling i).remove A (siblings i) (mix_bound v _ short inside) (gc i)
  have cancel : b.other i - w - (b.fork w).correction i = (y i - x i) • v i := by
    rw [← mix_difference v x y i, ← right, ← left]
    simp only [fork]
    abel
  have unit := nega64ChallengeSet.isUnit_sub _ (pairs i).2.1 _ (pairs i).1 (pairs i).2.2
  change Ring.inverse (y i - x i) • (b.other i - w - (b.fork w).correction i) = _
  rw [cancel, smul_smul, Ring.inverse_mul_cancel _ unit, one_smul]

end
end ProtogaLattice.Research.CycloRefresh
