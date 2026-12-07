import ProtogaLattice.Proofs.Compression.Akita.Terminal.Relation.Packing
import ProtogaLattice.Foundations.Sumcheck.Tree

/-!
# Quadratic sumcheck messages from a causal strategy

Akita Lemma 10.28 (ePrint 2026/1983). Each sumcheck body precedes its challenge. -/

namespace ProtogaLattice.Exec.IVC.Lane.AkitaScalarTree

open CompressedArgument AkitaStageThree RoK
attribute [local instance] Circuit.fact_nonSquare_v1
open Polynomial

noncomputable def message (claim : E) (b : Body) : Polynomial E :=
  C (b 0) + X * (C (claim - b 0 - b 0 - b 1) + X * C (b 1))

theorem message_eval (claim : E) (b : Body) (r : E) :
    (message claim b).eval r = advance claim b r := by
  simp only [message,advance,eval_add,eval_mul,eval_C,eval_X]

theorem message_degree (claim : E) (b : Body) : (message claim b).natDegree ≤ 2 := by
  unfold message
  apply natDegree_add_le_of_degree_le
  · simp
  · apply natDegree_mul_le.trans
    rw [natDegree_X]
    suffices h : (C (claim-b 0-b 0-b 1) + X*C (b 1)).natDegree ≤ 1 by omega
    apply natDegree_add_le_of_degree_le
    · simp
    · exact (natDegree_mul_C_le _ _).trans (by simp)

abbrev Strategy (n : ℕ) := (i : Fin n) → (Fin i → E) → Body

def root {n} (s : Strategy (n+1)) := s 0 Fin.elim0

def tail {n} (s : Strategy (n+1)) (a : E) : Strategy n :=
  fun i pre => s i.succ (Fin.cons a pre)

noncomputable def prover : {n : ℕ} → Strategy n → E → SumcheckProver E n
  | 0, _, _, i => i.elim0
  | _+1, s, c, i => Fin.cases (fun _ => message c (root s))
      (fun j pre => prover (tail s (pre ⟨0,Nat.zero_lt_succ _⟩)) (advance c (root s) (pre ⟨0,Nat.zero_lt_succ _⟩)) j (Fin.tail pre)) i

def steps : {n : ℕ} → Strategy n → (Fin n → E) → List Step
  | 0,_,_ => []
  | _+1,s,r => (root s,r 0) :: steps (tail s (r 0)) (Fin.tail r)

theorem child_messages {n} (s : Strategy (n+1)) (c : E) (r : Fin (n+1) → E) :
    Fin.tail ((prover s c).msgs r) =
      (prover (tail s (r 0)) (advance c (root s) (r 0))).msgs (Fin.tail r) := by
  funext i
  rfl

theorem verified_rounds {n} (s : Strategy n) (c : E) (r : Fin n → E) :
    RoundChecks 2 c ((prover s c).msgs r) r ∧
      reducedClaim c ((prover s c).msgs r) r = finish (steps s r) c := by
  induction n generalizing c with
  | zero => exact ⟨fun i => i.elim0,rfl⟩
  | succ n ih =>
    have first : (prover s c).msgs r 0 = message c (root s) := rfl
    rw [roundChecks_succ,reducedClaim_succ,first,child_messages,message_eval,message_eval,message_eval]
    obtain ⟨checks,last⟩ := ih (tail s (r 0)) (advance c (root s) (r 0)) (Fin.tail r)
    exact ⟨⟨message_degree ..,endpoints ..,checks⟩,last⟩

theorem backward {n : ℕ} (s : Strategy n) (c : E) (T : ChallengeTree E n)
    (children : ∀ i pre, 2 < (T i pre).card)
    (Q : MvPolynomial (Fin n) E) (degree : ∀ i, Q.degreeOf i ≤ 2)
    (leaves : ∀ r, T.IsPath r → finish (steps s r) c = MvPolynomial.eval r Q) :
    c = cubeSum Q := by
  apply sumcheck_sound_tree T _ degree (prover s c)
  · intro r path
    obtain ⟨checks,last⟩ := verified_rounds s c r
    exact ⟨checks,last.trans (leaves r path)⟩
  · intro i pre
    exact ⟨fun a _ b _ ne => mem_nonZeroDivisors_iff_ne_zero.mpr (sub_ne_zero.mpr ne),children i pre⟩

end ProtogaLattice.Exec.IVC.Lane.AkitaScalarTree
