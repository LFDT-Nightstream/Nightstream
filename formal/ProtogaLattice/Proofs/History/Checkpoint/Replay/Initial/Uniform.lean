import ProtogaLattice.Proofs.History.Checkpoint.Replay.Pair.Validity
import ProtogaLattice.Proofs.History.Checkpoint.Replay.Lambda.Uniform

/-! # Decoding the joint initial challenges from six uniform rate vectors -/

namespace ProtogaLattice.Exec.IVC.CheckpointInitialUniform
open CheckpointGamma CheckpointPairValidity CheckpointLambdaUniform Finset Fintype
open scoped BigOperators

abbrev Rates := Fin 6 → Fin 12 → Word
abbrev Packed := (Fin 25 → E) × (Fin 6 → E) × E × (Fin 4 → E)

def pairs (r : Rates) (i : Fin 36) : E :=
  let b : Fin 6 := ⟨i.val/6,by omega⟩
  let j := 2*(i.val%6)
  ⟨r b ⟨j,by dsimp [j]; omega⟩,r b ⟨j+1,by dsimp [j]; omega⟩⟩

def words (v : Fin 36 → E) (b : Fin 6) (k : Fin 12) : Word :=
  let z := v ⟨6*b.val+k.val/2,by omega⟩
  if k.val%2 = 0 then z.re else z.im

def pairEquiv : Rates ≃ (Fin 36 → E) where
  toFun := pairs
  invFun := words
  left_inv r := by funext i j; fin_cases i <;> fin_cases j <;> rfl
  right_inv v := by funext i; fin_cases i <;> rfl

def pack : Rates ≃ Packed :=
  pairEquiv.trans ((Fin.appendEquiv 25 11).symm.trans (Equiv.prodCongrRight fun _ =>
    (Fin.appendEquiv 6 5).symm.trans (Equiv.prodCongrRight fun _ =>
      (Fin.appendEquiv 1 4).symm.trans (Equiv.prodCongr (Equiv.funUnique (Fin 1) E) (Equiv.refl _)))))

theorem decoded_mean (f : (Fin 25 → E) → (Fin 6 → E) → E → ℝ) :
    (𝔼 r : Rates, f (pack r).1 (pack r).2.1 (pack r).2.2.1) = 𝔼 α, 𝔼 β, 𝔼 γ, f α β γ := by
  rw [Fintype.expect_equiv pack _ (fun z => f z.1 z.2.1 z.2.2.1) (fun _ => rfl)]
  simp only [Packed,←univ_product_univ,expect_product,Fintype.expect_const]

open AdaptiveFoldGame HistoryAdaptiveFork.ChosenFile CheckpointSupport in
open scoped Classical in
theorem invalid_root (a : Application) (seed : List UInt8) (f : File a seed) (uv : AdaptiveFoldGame.HistoryFoldCollision.WitnessPair)
    (invalid : ¬ Valid a seed f uv) :
    (𝔼 r : Rates, let α := (pack r).1
                  let β := (pack r).2.1
                  let γ := (pack r).2.2.1
                  if evaluated (freshRange a seed uv) α + γ * evaluated (freshCCS a seed f uv) α +
                    γ^2 * evaluated (running a seed f uv) β = 0 then (1:ℝ) else 0) ≤ 27/(Params.v1Modulus:ℝ)^2 := by
  let test := fun α β γ => if evaluated (freshRange a seed uv) α + γ * evaluated (freshCCS a seed f uv) α +
    γ^2 * evaluated (running a seed f uv) β = 0 then (1:ℝ) else 0
  change (𝔼 r : Rates, test (pack r).1 (pack r).2.1 (pack r).2.2.1) ≤ _
  rw [decoded_mean test]
  exact fixed a seed f uv invalid

end ProtogaLattice.Exec.IVC.CheckpointInitialUniform
