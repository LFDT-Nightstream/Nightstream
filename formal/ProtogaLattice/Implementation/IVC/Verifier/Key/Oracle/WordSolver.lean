import ProtogaLattice.Implementation.Machines.Security.Oracle.Keys.KeyOracleSimulator
import ProtogaLattice.Implementation.IVC.Verifier.Key.Oracle.Solution

/-! # Public-seed Module-SIS solvers with access to raw DR-011 words

ProtogaLattice Definition 3 and DR-011. The matrix used to check the returned evidence
comes from the same word oracle observed by the solver.
-/

namespace ProtogaLattice.Exec.IVC.AdaptiveFoldGame.KeyOracleWordSolver

open IdealDR011 IdealDR011.KeyOracleGame IdealDR011.KeyOracleProgramming IdealDR011.KeyOracleSimulator
  KeyOracleSolution SeededKernelCoverage Protocols.IVC OracleComp
open scoped BigOperators

abbrev Solver := OracleComp Words (List Bool)
abbrev Family (bits : ℕ → ℕ) := (s : SetupSeed) → Tapes bits s → KeyOracleWordSolver.Solver
abbrev Reduction (bits : ℕ → ℕ) := (s : SetupSeed) → Tapes bits s → OracleComp Sources (List Bool)

def rawWin (wire : Wire) (s : SetupSeed) (solver : KeyOracleWordSolver.Solver) (t : Table) :=
  wins wire s (ringMatrix (sample (t ∘ oracleInput s))) (evalWithAnswerFn ⟨t⟩ solver)

def uniformWin (wire : Wire) (s : SetupSeed) (solver : OracleComp Sources (List Bool)) (p : Table × KeyCoefficients) :=
  wins wire s (ringMatrix p.2) (evalWithAnswerFn (answers p.1 p.2) solver)

def reduce {bits : ℕ → ℕ} (solver : KeyOracleWordSolver.Family bits) : Reduction bits :=
  fun s r => simulateQ (simulator s) (solver s r)

attribute [local irreducible] wins eventMass ringMatrix

theorem comparison (wire : Wire) (s : SetupSeed) (solver : KeyOracleWordSolver.Solver) :
    |eventMass (rawWin wire s solver) - eventMass (uniformWin wire s (simulateQ (simulator s) solver))| <
      1 / (2^1132 : ℚ) := by
  rw [abs_sub_comm]
  unfold uniformWin rawWin
  simp_rw [simulation]
  exact
    joint_law s (fun t key => wins wire s (ringMatrix key) (evalWithAnswerFn ⟨t⟩ solver))

def represents {bits : ℕ → ℕ} (solver : KeyOracleWordSolver.Family bits) (A : Run bits) :=
  ∀ s r, evalWithAnswerFn ⟨shakeWords⟩ (solver s r) = A (seedBits (List.ofFn s)) r

noncomputable def ideal {bits : ℕ → ℕ} (wire : Wire) (solver : KeyOracleWordSolver.Family bits) :=
  average (fun s r => eventMass (rawWin wire s (solver s r)))

noncomputable def uniform {bits : ℕ → ℕ} (wire : Wire) (solver : Reduction bits) :=
  average (fun s r => eventMass (uniformWin wire s (solver s r)))

open Classical in
def shakeGap {bits : ℕ → ℕ} (wire : Wire) (solver : KeyOracleWordSolver.Family bits) (δ : ℚ) :=
  average (fun s r => if rawWin wire s (solver s r) shakeWords then 1 else 0) ≤ ideal wire solver + δ

open Classical in
theorem deployed_average {bits : ℕ → ℕ} (wire : Wire) (A : Run bits) (solver : KeyOracleWordSolver.Family bits)
    (same : represents solver A) :
    evidenceChance 32 A (solutionWins wire) =
      average (fun s r => if rawWin wire s (solver s r) shakeWords then 1 else 0) := by
  classical
  have deployed (s : SetupSeed) (r : Tapes bits s) :
      rawWin wire s (solver s r) shakeWords ↔ solutionWins wire (List.ofFn s) (A (seedBits (List.ofFn s)) r) := by
    rw [rawWin,deployed_ringMatrix,same s r]
    unfold wins
    rfl
  simp only [average,deployed,Fintype.expect_eq_sum_div_card,Finset.sum_boole,Fintype.card_fun,
      Fintype.card_fin,Fintype.card_bool,Nat.cast_pow,Nat.cast_ofNat,evidenceChance]

theorem bounded {bits : ℕ → ℕ} (wire : Wire) (A : Run bits) (solver : KeyOracleWordSolver.Family bits)
    (same : represents solver A) (δ η : ℚ) (gap : shakeGap wire solver δ)
    (hard : uniform wire (reduce solver) ≤ η) :
    evidenceChance 32 A (solutionWins wire) ≤ η + 1/(2^1132 : ℚ) + δ := by
  classical
  have per (s : SetupSeed) : (𝔼 r, eventMass (rawWin wire s (solver s r))) ≤
      (𝔼 r, eventMass (uniformWin wire s (reduce solver s r))) + 1/(2^1132 : ℚ) := by
    have each (r : Tapes bits s) := sub_le_iff_le_add.mp
      ((le_abs_self _).trans (comparison wire s (solver s r)).le)
    simpa only [reduce,Finset.expect_add_distrib,Fintype.expect_const,add_comm (1 / (2^1132 : ℚ))] using
      (Finset.expect_le_expect (s := Finset.univ) fun r _ => each r)
  have bound : ideal wire solver ≤ uniform wire (reduce solver) + 1/(2^1132 : ℚ) := by
    simpa only [ideal,uniform,average,Finset.expect_add_distrib,Fintype.expect_const,add_comm (1 / (2^1132 : ℚ))] using
      (Finset.expect_le_expect (s := Finset.univ) fun s _ => per s)
  rw [deployed_average wire A solver same]
  exact gap.trans (add_le_add_left (bound.trans (add_le_add_left hard _)) _)

def rawCalls {bits : ℕ → ℕ} (solver : KeyOracleWordSolver.Family bits) (q : ℕ) : Prop :=
  ∀ s r (t : Table), (runLog ⟨t⟩ (solver s r)).length ≤ q

def sourceCalls {bits : ℕ → ℕ} (solver : Reduction bits) (q : ℕ) : Prop :=
  ∀ s r t key, (runLog (answers t key) (solver s r)).length ≤ q

theorem budget (wire : Wire) (attack : MachineProfile) (q : ℕ)
    (allowed : (b : ℕ → ℕ) → Reduction b → Prop) (δ η : ℚ)
    (realize : ∀ b (A : Run b), attack.Admits b A → ∃ solver : KeyOracleWordSolver.Family b,
      represents solver A ∧ rawCalls solver q ∧ allowed b (reduce solver) ∧ shakeGap wire solver δ)
    (hard : ∀ b (B : Reduction b), allowed b B → sourceCalls B (2*q) → uniform wire B ≤ η) :
    BoundedSuccess (solutionWins wire) attack (η + 1/(2^1132 : ℚ) + δ) := by
  intro b A admitted
  obtain ⟨solver,same,calls,resources,gap⟩ := realize b A admitted
  apply bounded wire A solver same δ η gap (hard b (reduce solver) resources ?_)
  intro s r t key
  exact (queries s t key (solver s r)).trans (Nat.mul_le_mul_left 2 (calls s r (embed t s key)))

end ProtogaLattice.Exec.IVC.AdaptiveFoldGame.KeyOracleWordSolver
