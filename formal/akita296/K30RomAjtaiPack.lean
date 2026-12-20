import K30RomAjtaiLayout
import ProtogaLattice.Proofs.Compression.Verifier.Complete

set_option autoImplicit false
set_option maxRecDepth 8192
set_option maxHeartbeats 420000
set_option synthInstance.maxSize 512

namespace ProtogaLattice.Akita.K30.Change.Rom.Ajtai

open Exec Exec.IVC Exec.Compress Math Relations Compression Compression.Verifier
open NightstreamFPrime.Spec.Compression.Akita
open scoped Matrix BigOperators
attribute [local instance] Circuit.fact_nonSquare_v1 fieldAlgebra K30.quadratic
attribute [local instance low] Classical.propDecidable

noncomputable section

open Compression.Algebra

variable (v : Fin 4 → Unmix.Vector)

private def cell (c : Fin 4) : ℕ → Fresh.F :=
  witnessCell (q := Params.v1Modulus) (lv := 6) (ℓ₁ := 19) (v c)

def pack (i : ℕ) : Fresh.F :=
  if h : i / 2 ^ 25 < 4 then cell v ⟨_, h⟩ (i % 2 ^ 25)
  else
    let j := i - 2 ^ 27
    if hj : j / 4 < 4 ∧ j % 4 < 3 then
      ((Finset.range (2 ^ 25)).filter fun y =>
        cell v ⟨_, hj.1⟩ y = tableValue 1 (j % 4)).card
    else 0

private theorem pack_cell (c : Fin 4) (y : ℕ) (hy : y < 2 ^ 25) :
    pack v ((witness c).offset + y) = cell v c y := by
  have q : ((witness c).offset + y) / 2 ^ 25 = c.val := by simp only [witness]; omega
  have r : ((witness c).offset + y) % 2 ^ 25 = y := by simp only [witness]; omega
  simp only [pack, dite_eq_left c.isLt, q, r, Fin.eta]

theorem read_pack (c : Fin 4) : read (pack v) c = v c := by
  unfold read
  funext j
  apply (Nega.cf (ZMod Params.v1Modulus) (2 ^ 6)).injective
  unfold sliceWitness
  rw [LinearEquiv.apply_symm_apply]
  funext h
  have small : 2 ^ 6 * j.val + h.val < 2 ^ 25 := by omega
  rw [pack_cell v c _ small, cell, witnessCell_block _ _ h.isLt, cells, dite_eq_left h.isLt]

theorem honest_counts (A : Fresh.Key) (v : Fin 4 → Unmix.Vector) :
    HonestCounts (layout A) (pack v) := by
  intro c _ t ht
  change t < 3 at ht
  change Fin 4 at c
  change pack v ((counts c).offset + t) = (((Finset.range (2 ^ 25)).filter fun y =>
    pack v ((witness c).offset + y) = tableValue 1 t).card : Fresh.F)
  let i := (counts c).offset + t
  have big : ¬ i / 2 ^ 25 < 4 := by simp only [i, counts]; omega
  have q : (i - 2 ^ 27) / 4 = c.val := by simp only [i, counts]; omega
  have r : (i - 2 ^ 27) % 4 = t := by simp only [i, counts]; omega
  conv_lhs =>
    change pack v i
    simp only [pack, dite_eq_right big, q, r, Fin.eta, dite_eq_left (And.intro c.isLt ht)]
  apply congrArg (Nat.cast : ℕ → Fresh.F)
  apply congrArg Finset.card
  refine Finset.filter_congr fun y hy => ?_
  rw [pack_cell v c y (Finset.mem_range.mp hy)]

theorem pack_zero : ∀ i ≥ 2 ^ 29, pack v i = 0 := by
  intro i hi
  have big : ¬ i / 2 ^ 25 < 4 := by omega
  have outside : ¬ ((i - 2 ^ 27) / 4 < 4 ∧ (i - 2 ^ 27) % 4 < 3) := by omega
  simp only [pack, dite_eq_right big, dite_eq_right outside]

end
end ProtogaLattice.Akita.K30.Change.Rom.Ajtai

#audit_axioms ProtogaLattice.Akita.K30.Change.Rom.Ajtai.pack
#audit_axioms ProtogaLattice.Akita.K30.Change.Rom.Ajtai.read_pack
#audit_axioms ProtogaLattice.Akita.K30.Change.Rom.Ajtai.honest_counts
#audit_axioms ProtogaLattice.Akita.K30.Change.Rom.Ajtai.pack_zero
