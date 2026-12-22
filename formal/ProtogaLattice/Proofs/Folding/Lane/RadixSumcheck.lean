import ProtogaLattice.Proofs.Folding.Lane.Sumcheck
import ProtogaLattice.Proofs.IVC.Scheme.Key28Prover

/-! # Radix-7 sum-check substitution through nonce selection and folding -/

namespace ProtogaLattice.Exec.IVC.Key28

open Circuit Circuit.Key28

attribute [local instance high] neZero_64
attribute [local instance] fact_nonSquare_v1
set_option maxRecDepth 20000

section

variable {m n : ℕ} (X : Shape 16 m n) (x : Statement X) (W w : X.types.RunningWitness)

abbrev Rounds :=
  ∀ α β γ, SumcheckProverC.Replacement
    (RadixSeven.laneScC X.b X.lay X.idx X.dk.cs x.state (laneToLinC X.idx X.bits x.acc)
      W w α β γ).run

abbrev Line := ∀ γ : Fq2 Params.v1Modulus 2, TExpr.Line (laneTExpr X.b X.dk.cs γ)

theorem stored (α : Fin (6 + m) → Fq2 Params.v1Modulus 2)
    (β : Fin 6 → Fq2 Params.v1Modulus 2) (γ : Fq2 Params.v1Modulus 2) :
    (laneTExpr X.b X.dk.cs γ).Stored
      (RadixSeven.laneScC X.b X.lay X.idx X.dk.cs x.state (laneToLinC X.idx X.bits x.acc)
        W w α β γ) := by
  simp only [RadixSeven.laneScC, withTab₂]
  exact ⟨_, rfl⟩

def LaneRounds.ofLine (L : Line X) : Rounds X x W w :=
  fun α β γ => (stored X x W w α β γ).replace (L γ)

def proofWith (S : Rounds X x W w) : X.types.Proof :=
  let P := RadixSeven.laneHonestClaimsC X.b X.lay X.idx X.bits X.dk.cs x.state x.acc W w
  laneFsProof (stepHash X) X.b X.dk.cs.degree X.idx X.bits x (P.replace S)

theorem proofWith_eq (S : Rounds X x W w) : proofWith X x W w S = proof X x W w :=
  laneFsProof_replace (stepHash X) X.b X.dk.cs.degree X.idx X.bits x
    (RadixSeven.laneHonestClaimsC X.b X.lay X.idx X.bits X.dk.cs x.state x.acc W w) S

end

variable {n : ℕ} (X : Key28Shape n) (x : Statement X) (W w : X.types.RunningWitness)
  (S : Rounds X x W w)

theorem encode_length (hp : ValidProfile X) (π : X.types.Proof) (a : Advice) :
    (encode X π a).length = 5856 := by
  rw [encode, List.length_append, length_encodeStackProof, RqC.length_encode]
  change stackProofLen 64 6 18 (mergedKh X.b X.dk.cs.degree) (mergedKh X.b X.dk.cs.degree) 6 1 +
    4 * 8 = 5856
  rw [hp.2.2.1, hp.2.2.2.2]
  rfl

theorem proofWith_wire (hp : ValidProfile X) :
    let π := proofWith X x W w S
    let ref := proof X x W w
    let a := adviceOf (chooseNonces X x π)
    let original := adviceOf (chooseNonces X x ref)
    a = original ∧ encode X π a = encode X ref original ∧ (encode X π a).length = 5856 := by
  rw [proofWith_eq]
  exact ⟨rfl, rfl, encode_length X hp _ _⟩

theorem fold_complete_with (hp : ValidProfile X) (hx : x.index < X.L) (b : ℕ)
    (hr : Running X b x.acc W) (hf : fresh X (x.fresh, x.state) w)
    (found : let π := proofWith X x W w S
             let a := adviceOf (chooseNonces X x π)
             passes 28 (SamplerContract.requestsWith X a x π) a = true) :
    let π := proofWith X x W w S
    let a := adviceOf (chooseNonces X x π)
    let ch := challenges X x π a
    let U := laneOut X.idx X.bits x ch π
    v2SamplerT27B8.HonestRequests 28 (SamplerContract.requestsWith X a x π) a ∧
      v2Key28FsVerify X x (encode X π a) = some U ∧ Running X (b + 384) U (W + ch.c • w) := by
  rw [proofWith_eq] at found ⊢
  have hon := (passes_iff 28 _ _).mp found
  exact ⟨hon, fold_complete X hp x hx W w b hr hf _ hon⟩

end ProtogaLattice.Exec.IVC.Key28
