import ProtogaLattice.Proofs.History.Checkpoint.Replay.Lambda.Uniform
import ProtogaLattice.Proofs.History.Checkpoint.Replay.Round.Roots

/-! # Degree-eight roots at a physical sum-check output after its observed history -/

namespace ProtogaLattice.Exec.IVC.CheckpointRoundUniform
open CheckpointGamma CheckpointPermutation CheckpointFullOutput CheckpointLambdaUniform Finset Fintype
open scoped BigOperators
local notation "Q" => Params.v1Modulus
attribute [local instance] Circuit.fact_nonSquare_v1

def scalar (b : Block) := triples b 0

theorem scalar_mean (stat : E → ℝ) : (𝔼 b : Block, stat (scalar b)) = 𝔼 t, stat t := by
  change (𝔼 b : Block, (fun v : Fin 3 → E => stat (v 0)) (triples b)) = _
  rw [decoded_mean (fun v : Fin 3 → E => stat (v 0))]
  let e := (Fin.consEquiv (fun _ : Fin 3 => E)).symm
  rw [Fintype.expect_equiv e (fun v => stat (v 0)) (fun z => stat z.1) (fun _ => rfl),
    ← univ_product_univ,expect_product]
  simp only [Fintype.expect_const]

noncomputable def rootLoss (N : ℕ) : ℝ := (8/(Q:ℝ)^2)*((Q:ℝ)^16/(Q^16-N : ℕ))

theorem unused_root (p : Polynomial E) (ne : p ≠ 0) (degree : p.natDegree ≤ 8)
    (h : Hist Block) (N : ℕ) (size : h.length ≤ N) (room : N < Q^16) :
    (𝔼 b : Unused h, if p.eval (scalar b.val) = 0 then (1:ℝ) else 0) ≤ rootLoss N := by
  let test (b : Block) := decide (p.eval (scalar b) = 0)
  have whole : (𝔼 b : Block, if test b then (1:ℝ) else 0) ≤ 8/(Q:ℝ)^2 := by
    simp only [test,decide_eq_true_eq]
    rw [scalar_mean (fun y => if p.eval y = 0 then (1:ℝ) else 0)]
    simpa only [Nat.cast_ofNat] using CheckpointRoundRoots.roots p ne 8 degree
  simpa only [test,decide_eq_true_eq,rootLoss,block_card,Nat.cast_pow] using
    restrict_output test _ whole h N size (by simpa only [block_card] using room)

end ProtogaLattice.Exec.IVC.CheckpointRoundUniform
