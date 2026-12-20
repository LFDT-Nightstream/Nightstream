import ProtogaLattice.Proofs.History.Checkpoint.Ideal.Full
import ProtogaLattice.Proofs.History.Checkpoint.Replay.Strategy

/-! # Recovering the encoded v1 proof from the messages before the opening -/

namespace ProtogaLattice.Exec.IVC.InteractiveGame.Checkpoint.Ideal
open Math Relations Protocols Protocols.IVC AdaptiveFoldGame HistoryAdaptiveFork.ChosenFile.Retry
  Finset Fintype RoK ChallengeWords AddressCharge FinalResponse
open scoped Classical BigOperators
attribute [local instance] Circuit.fact_nonSquare_v1
attribute [local irreducible] paths fieldChallenges Params.nega64ChallengeSet
local notation "Q" => Params.v1Modulus
local notation "E" => Fq2 Q 2
local notation "R" => NegaQ Q 64

open HistoryFoldCollision

noncomputable def message (p : Polynomial E) (j : Fin 8) : E :=
  p.coeff (if j.val = 0 then 0 else j.val + 1)

theorem message_round (v : Fin 8 → E) (c : E) :
    message (roundPoly (List.ofFn v) c).toPoly = v := by
  funext j
  rw [message,UPoly.coeff_toPoly]
  rw [List.ofFn_succ]
  cases j using Fin.cases with
  | zero => rfl
  | succ j =>
    fin_cases j <;> rfl

abbrev Proof := StackProof Q 2 64 6 19 8 8 6 1

noncomputable def proofOf (t : Transcript) : Proof :=
  ⟨fun j => message (t.rounds (Fin.castAdd 19 j)),
   fun j => message (t.rounds (Fin.natAdd 6 j)),t.freshValues,t.runningValues,
   RqC.ofRq ∘ t.freshClaims,RqC.ofRq ∘ t.runningClaims,RqC.ofRq ∘ t.foldCoefficients⟩

theorem proof_key (t u : Transcript) (eq : lastKey t = lastKey u) : proofOf t = proofOf u := by
  have h := same_messages t u eq
  have e := congrArg proofOf h
  exact e

theorem restore (π : Proof) (ρ : Fin 25 → E) (c : E)
    (w : Fin (2^19) → R) (y : Path) :
    proofOf (transcript (π.toSpec (ℓ₂ := 3) (fun i => (roundPolys π.msgs ρ c i).toPoly) w) y) = π := by
  have lo (j : Fin 6) : message (roundPolys π.msgs ρ c (Fin.castAdd 19 j)).toPoly = π.lo j := by
    rw [roundPolys,StackProof.msgs,Fin.append_left]
    exact message_round _ _
  have hi (j : Fin 19) : message (roundPolys π.msgs ρ c (Fin.natAdd 6 j)).toPoly = π.hi j := by
    rw [roundPolys,StackProof.msgs,Fin.append_right]
    exact message_round _ _
  have r (n : ℕ) (v : Fin n → RqC Q 64) : RqC.ofRq ∘ (fun j => RqC.toRq (v j)) = v :=
    funext fun _ => RqC.ofRq_toRq _
  exact congrArg₂ (fun L H => StackProof.mk L H π.v1 π.v0
    (RqC.ofRq ∘ fun j => RqC.toRq (π.Y1 j)) (RqC.ofRq ∘ fun j => RqC.toRq (π.Y0 j))
    (RqC.ofRq ∘ fun j => RqC.toRq (π.F j))) (funext lo) (funext hi) |>.trans (by rw [r,r,r])

variable (a : Application) (seed : List UInt8) (f : FoldClaim (a.lane seed).types)

theorem file_proof : proofOf (fileTranscript a seed f) = f.proof := by
  let X := a.lane seed
  let ch := laneChallenges X.xof (fileStatement a seed f) f.proof
  exact restore f.proof ch.ρ (ch.γ ^ 2 * vAccLC X.idx ch.βlo (laneToLinC X.idx X.bits f.running).c0)
    (fun j => RqC.toRq (f.witness j)) (filePath a seed f)

theorem file_zero : (fileTranscript a seed f).foldPolynomial = 0 := rfl

theorem file_binding (g : FoldClaim (a.lane seed).types)
    (eq : lastKey (fileTranscript a seed f) = lastKey (fileTranscript a seed g)) :
    f.proof = g.proof := by
  rw [← file_proof a seed f,← file_proof a seed g]
  exact proof_key _ _ eq

end ProtogaLattice.Exec.IVC.InteractiveGame.Checkpoint.Ideal
