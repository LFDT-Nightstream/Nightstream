import ProtogaLattice.Proofs.History.Checkpoint.Ideal.ReportMachine

/-! # Charging one machine over trials that can produce identical observed input bits -/

namespace ProtogaLattice.Exec.IVC.InteractiveGame.Checkpoint.Ideal.Byte.Lazy.Delivery
open Protocols.IVC AdaptiveFoldGame HistoryFoldCollision HistoryAdaptiveFork.ChosenFile
  CheckpointPhysicalReport CheckpointPhysicalOutcome CheckpointBlockWork
  Finset Fintype
open CheckpointBlockChosen (World Producer)
open scoped BigOperators Classical
attribute [local instance] Circuit.fact_nonSquare_v1
attribute [local irreducible] paths fieldChallenges Params.nega64ChallengeSet
open PhysicalBitProgram AdaptiveChildStage PhysicalTapeUpdate Turing

structure Charge where
  control : ℕ
  mean : ℕ

structure ObservedMachine {τ : Type} [Fintype τ] (p : Charge) (input output : τ → List Bool) where
  machine : TM2ComputableAux (Option Bool) Bool
  finiteAlphabet : ∀ k, Finite (machine.tm.Γ k)
  control : controlSize machine.tm ≤ p.control
  steps : τ → ℕ
  computes : ∀ t, Nonempty (TM2OutputsInTime machine.tm
    ((machineInput (input t) []).map machine.inputAlphabet.symm)
    (some ((output t).map machine.outputAlphabet.symm)) (steps t))
  expected : ∑ t, steps t ≤ p.mean * Fintype.card τ

def follow (p : Charge) (control slope fixed width : ℕ) : Charge :=
  ⟨p.control + control + 43,p.mean + (slope+2)*width + (fixed+4)⟩

variable {τ : Type} [Fintype τ] {p : Charge} {input middle : τ → List Bool}

theorem observe_then {q slope fixed width : ℕ} {g : List Bool → List Bool}
    (P : ObservedMachine p input middle) (Q : AffineMachine q slope fixed raw raw g)
    (fits : ∀ t, (middle t).length ≤ width) :
    Nonempty (ObservedMachine (follow p q slope fixed width) input (g ∘ middle)) := by
  let tm := PhysicalTapeSequence.machine P.machine Q.machine
  let steps (t : τ) := P.steps t + (slope+2)*(middle t).length + (fixed+4)
  refine ⟨⟨tm,?_,?_,steps,?_,?_⟩⟩
  · intro k
    rcases k with k | (k | k)
    · exact P.finiteAlphabet k
    · exact Q.finiteAlphabet k
    · change Finite (if (k : ℕ) < 2 then Option Bool else Bool)
      split <;> infer_instance
  · dsimp only [tm,follow]
    rw [PhysicalTapeSequence.control]
    exact Nat.add_le_add_right (Nat.add_le_add P.control Q.controlBound) _
  · intro t
    obtain ⟨left⟩ := P.computes t
    obtain ⟨right⟩ := Q.computes (middle t)
    have h := PhysicalTapeSequence.outputs P.machine Q.machine left right
    have time : P.steps t + (slope * (middle t).length + fixed) +
        2 * (middle t).length + 4 = steps t := by
      dsimp only [steps]
      rw [Nat.add_mul]
      omega
    simp only [raw,id_eq,time] at h
    exact h
  · calc
      _ ≤ ∑ t, (P.steps t + (slope+2)*width + (fixed+4)) :=
        sum_le_sum fun t _ => Nat.add_le_add_right (Nat.add_le_add_left (Nat.mul_le_mul_left _ (fits t)) _) _
      _ = (∑ t, P.steps t) + ((slope+2)*width + (fixed+4)) * Fintype.card τ := by
        simp only [sum_add_distrib,sum_const,card_univ,smul_eq_mul]
        ring
      _ ≤ _ := by
        simp only [follow,Nat.add_mul,Nat.add_assoc]
        exact Nat.add_le_add_right P.expected _

end ProtogaLattice.Exec.IVC.InteractiveGame.Checkpoint.Ideal.Byte.Lazy.Delivery
