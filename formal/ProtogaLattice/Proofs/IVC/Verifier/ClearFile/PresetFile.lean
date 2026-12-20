import ProtogaLattice.Proofs.Cost.TabulatedLiteral
import ProtogaLattice.Proofs.History.Checkpoint.Selection.Tape
import ProtogaLattice.Proofs.IVC.Verifier.ClearFile.Price
import ProtogaLattice.Proofs.IVC.Verifier.ClearFile.PositiveFile

/-! # Cost and success of storing one submission before the setup seed is sampled -/

namespace ProtogaLattice.Exec.IVC.AdaptiveFoldGame.Kind14Work

open Protocols.IVC Kind14History Kind14Verifier CheckpointChosenTape Finset Fintype
open scoped Classical BigOperators
attribute [local instance] Circuit.fact_nonSquare_v1
set_option maxRecDepth 4096

def preset (bs : List Bool) : Run (fun _ => 0) := fun _ _ => bs

theorem preset_price (n : ℕ) : price (ConstantOutput.tabulated n) = 3*n+290 := by
  simp [price,ConstantOutput.tabulated,Polynomial.eval_add]

theorem preset_target (z : Seed) (bs : List Bool) (hit : falseFile (List.ofFn z) bs) :
    tableWorkFactor (1/2^256) ≤ ((3 * bs.length + 290 : ℕ) : ℕ∞) := by
  have success : (1:ℝ)/2^256 ≤ evidenceChance 32 (preset bs) falseFile := by
    rw [average,← CheckpointSeedBinding.seed_atom z]
    have same (t : Tape (fun _ => 0)) :
        mass (preset bs) t = 𝔼 w : Seed, if falseFile (List.ofFn w) bs then (1:ℝ) else 0 := rfl
    simp only [same,Fintype.expect_const]
    apply expect_le_expect
    intro w _
    by_cases eq : z = w
    · subst w
      simp only [hit,ite_true,le_refl]
    · simp only [eq,ite_false]
      split <;> norm_num
  unfold tableWorkFactor
  refine iInf_le_of_le ⟨_,_,_,preset bs,(preset_price bs.length).le,
    ConstantOutput.preset_admitted bs,?_⟩ le_rfl
  apply (Rat.cast_le (K := ℝ)).mp
  push_cast
  exact success

theorem positive_true (z w : Seed) : ¬ falseFile (List.ofFn w) (positiveBytes z) := by
  rintro ⟨q,v,_,read,_,absent⟩
  cases Option.some.inj (read.symm.trans (positive_accepted z).1)
  let zero : Fin 4 → Fin Params.v1Modulus := fun _ => 0
  exact absent ⟨[zero],zero,rfl,rfl,⟨by change Circuit.RowsHold _ []; simp [Circuit.RowsHold],trivial⟩,rfl⟩

theorem preset_honest (z : Seed) :
    TabulatedControl.Admits (ConstantOutput.tabulated 8205993688) (fun _ => 0) (preset (positiveBytes z)) ∧
    price (ConstantOutput.tabulated 8205993688) = 24617981354 ∧
    evidenceChance 32 (preset (positiveBytes z)) falseFile = 0 := by
  have adm := ConstantOutput.preset_admitted (positiveBytes z)
  rw [positive_size] at adm
  refine ⟨adm,preset_price _,?_⟩
  have off : (evidenceChance 32 (preset (positiveBytes z)) falseFile : ℝ) = 0 := by
    rw [average]
    simp only [mass,bytes,preset,positive_true,ite_false,Fintype.expect_const]
  exact_mod_cast off

end ProtogaLattice.Exec.IVC.AdaptiveFoldGame.Kind14Work
