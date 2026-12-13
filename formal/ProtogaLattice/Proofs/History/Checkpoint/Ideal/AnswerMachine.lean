import ProtogaLattice.Proofs.History.Checkpoint.Ideal.AnswerMean

/-! # Charge the answer projection and the handoff to a machine on its output -/

namespace ProtogaLattice.Exec.IVC.InteractiveGame.Checkpoint.Ideal.Byte.Lazy.Delivery.Confirmed
open Protocols.IVC AdaptiveFoldGame HistoryFoldCollision HistoryAdaptiveFork.ChosenFile Finset Fintype
open CheckpointBlockChosen (World Producer)
open CheckpointBlockExposure (verified)
open CheckpointBlockWork (MixedBound)
open CheckpointGamma (E)
open SeededRecursiveUpdate (Seed)
open Rows.Sampler (randomWidth confirmedRun confirmedLimit confirmPlan forwardLimit confirmedRate)
open scoped BigOperators Classical
attribute [local instance] Circuit.fact_nonSquare_v1
set_option maxRecDepth 4096

open PhysicalBitFilter
attribute [local irreducible] Finset.expect

section
variable {τ : Type} [Fintype τ] [Nonempty τ] {p q : Charge}
  {xs ys zs : τ → List Bool} {U V : ℕ}

theorem total_length (bound : (𝔼 x, ((xs x).length:ℝ)) ≤ U) :
    ∑ x, (xs x).length ≤ U * Fintype.card τ := by
  rw [Fintype.expect_eq_sum_div_card,div_le_iff₀ (by positivity)] at bound
  exact_mod_cast bound

theorem filter_observed {S : Type} [Fintype S] (start : S) (next : S → Bool → S × Option Bool)
    (correct : output next start ∘ xs = ys)
    (source : (𝔼 x, ((xs x).length:ℝ)) ≤ U) (target : (𝔼 x, ((ys x).length:ℝ)) ≤ V) :
    Nonempty (ObservedMachine ⟨controlSize (machine start next).tm,U+V+2⟩ xs ys) := by
  refine ⟨⟨machine start next,?_,le_rfl,fun x => (xs x).length + (ys x).length + 2,?_,?_⟩⟩
  · intro k
    cases k <;> dsimp [Γ] <;> infer_instance
  · intro x
    have run := computes_exact_bound start next (xs x)
    have eq : output next start (xs x) = ys x := congrFun correct x
    rw [eq] at run
    simpa only [machine,Equiv.refl_symm,Equiv.coe_refl,List.map_id] using run
  · simp only [sum_add_distrib,sum_const,card_univ,smul_eq_mul,Nat.add_mul]
    rw [Nat.mul_comm (Fintype.card τ) 2]
    exact Nat.add_le_add_right (Nat.add_le_add (total_length source) (total_length target)) _

def sequenceCharge (p q : Charge) (V : ℕ) :=
  Charge.mk (p.control + q.control + 43) (p.mean + q.mean + 2*V + 4)

theorem observe_sequence (P : ObservedMachine p xs ys) (Q : ObservedMachine q ys zs)
    (middle : (𝔼 x, ((ys x).length:ℝ)) ≤ V) :
    Nonempty (ObservedMachine (sequenceCharge p q V) xs zs) := by
  let tm := PhysicalTapeSequence.machine P.machine Q.machine
  let time := fun t => P.steps t + Q.steps t + 2 * (ys t).length + 4
  refine ⟨⟨tm,?_,?_,time,?_,?_⟩⟩
  · intro k
    rcases k with k | (k | k)
    · exact P.finiteAlphabet k
    · exact Q.finiteAlphabet k
    · change Finite (if (k : ℕ) < 2 then Option Bool else Bool)
      split <;> infer_instance
  · dsimp only [tm,sequenceCharge]
    rw [PhysicalTapeSequence.control]
    exact Nat.add_le_add_right (Nat.add_le_add P.control Q.control) _
  · intro t
    obtain ⟨l⟩ := P.computes t
    obtain ⟨r⟩ := Q.computes t
    exact PhysicalTapeSequence.outputs P.machine Q.machine l r
  · simp only [time,sequenceCharge,sum_add_distrib,sum_const,card_univ,smul_eq_mul,Nat.add_mul,
      ← Finset.mul_sum]
    rw [Nat.mul_comm (Fintype.card τ) 4,Nat.mul_assoc 2]
    exact Nat.add_le_add_right (Nat.add_le_add (Nat.add_le_add P.expected Q.expected)
      (Nat.mul_le_mul_left _ (total_length middle))) _

end

variable {b : ℕ} (F : Family b) (slack m n N d L B s h ticks : ℕ)
local notation "width" => randomWidth B s h
local notation "input" => prefixInput F slack m n N d L B s h
local notation "answers" => answerInput F slack m n N d L B s h
variable {U V : ℕ} (source : prefixMean F slack m n N d L B s h ≤ U)
  (target : answerMean F slack m n N d L B s h ≤ V)
include source target

theorem answer_machine :
    Nonempty (ObservedMachine ⟨3*b+6950,U+V+2⟩ input answers) := by
  rw [← Answers.reader_control b]
  rw [← prefix_average] at source
  exact filter_observed (Answers.header b true false) (Answers.step b)
    (project_answers F slack m n N d L B s h) source target

def withAnswers (b U V : ℕ) (p : Charge) := sequenceCharge ⟨3*b+6950,U+V+2⟩ p V

theorem from_answers {p : Charge} {out : Trial b width → List Bool}
    (run : ObservedMachine p answers out) :
    Nonempty (ObservedMachine (withAnswers b U V p) input out) := by
  obtain ⟨P⟩ := answer_machine F slack m n N d L B s h source target
  exact observe_sequence P run target

end ProtogaLattice.Exec.IVC.InteractiveGame.Checkpoint.Ideal.Byte.Lazy.Delivery.Confirmed
