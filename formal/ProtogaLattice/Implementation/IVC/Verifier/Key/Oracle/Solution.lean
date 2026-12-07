import ProtogaLattice.Spec.Security.Oracle.Keys.KeyOracleGame
import ProtogaLattice.Proofs.Security.ModuleSIS.Seeded.WordComparison

/-!
# Module-SIS evidence after adaptive DR-011 matrix queries

ProtogaLattice Definition 3 and DR-011. Both the solver and the kernel check use the same
matrix. The public seed also selects the decoder for the submitted evidence bytes.
-/

namespace ProtogaLattice.Exec.IVC.AdaptiveFoldGame.KeyOracleSolution

open Protocols.IVC IdealDR011 IdealDR011.KeyOracleGame SeededKernelCoverage OracleComp Relations Math
open scoped UniformKernelBound BigOperators

abbrev Key := UniformKernelBound.Key (2^19)

def wins (wire : Wire) (seed : SetupSeed) (A : Key) (raw : List Bool) : Prop :=
  ∃ (a : Application) (v : SeededKernelCoverage.Vector),
    (wire.solution (List.ofFn seed)).decode raw = some ⟨a,v⟩ ∧
    IsMSISSolution (negaNorm Params.v1Modulus 64) A Params.v1.chainMSIS (fun j => RqC.toRq (v j))

theorem deployed (wire : Wire) (seed : SetupSeed) (solver : OracleComp Entries (List Bool)) :
    wins wire seed (ringMatrix (sample (shakeWords ∘ oracleInput seed)))
      (evalWithAnswerFn ⟨shakeWords⟩ (simulateQ (expand seed) solver)) ↔
    solutionWins wire (List.ofFn seed) (KeyOracleGame.run
      (fun e t => (deriveKey Params.v1Modulus 64 17 (2^19) (List.ofFn seed) e.1 e.2).coeff t) solver) := by
  rw [deployed_ringMatrix,KeyOracleGame.deployed]
  rfl

attribute [local irreducible] wins ringMatrix eventMass

abbrev Solver := OracleComp Entries (List Bool)

def wordWin (wire : Wire) (seed : SetupSeed) (solver : Solver) (table : OracleInput → Stream) : Prop :=
  wins wire seed (ringMatrix (sample (table ∘ oracleInput seed)))
    (evalWithAnswerFn ⟨table⟩ (simulateQ (expand seed) solver))

def matrixWin (wire : Wire) (seed : SetupSeed) (solver : Solver) (A : Key) : Prop :=
  wins wire seed A (KeyOracleGame.run (ringMatrix.symm A) solver)

theorem uniform_comparison (wire : Wire) (seed : SetupSeed) (solver : Solver) :
    |eventMass (wordWin wire seed solver) - eventMass (matrixWin wire seed solver)| < 1 / (2^1132 : ℚ) := by
  let event := matrixWin wire seed solver
  have bound := oracle_sampler_error seed (fun key => event (ringMatrix key))
  rw [eventMass_congr ringMatrix event] at bound
  unfold wordWin
  simpa only [event,matrixWin,Equiv.symm_apply_apply,shared] using bound

abbrev Tapes (bits : ℕ → ℕ) (seed : SetupSeed) := Fin (bits (seedBits (List.ofFn seed)).length) → Bool

noncomputable def average {bits : ℕ → ℕ} (rate : (s : SetupSeed) → Tapes bits s → ℚ) : ℚ :=
  𝔼 s, 𝔼 r, rate s r

abbrev Family (bits : ℕ → ℕ) := (s : SetupSeed) → Tapes bits s → Solver

def Agrees {bits : ℕ → ℕ} (solver : Family bits) (A : Run bits) : Prop :=
  ∀ s r, evalWithAnswerFn ⟨shakeWords⟩ (simulateQ (expand s) (solver s r)) = A (seedBits (List.ofFn s)) r

open Classical in
def WordGap {bits : ℕ → ℕ} (wire : Wire) (solver : Family bits) (δ : ℚ) : Prop :=
  average (fun s r => if wordWin wire s (solver s r) shakeWords then 1 else 0) ≤
    average (fun s r => eventMass (wordWin wire s (solver s r))) + δ

noncomputable def uniformSuccess {bits : ℕ → ℕ} (wire : Wire) (solver : Family bits) : ℚ :=
  average (fun s r => eventMass (matrixWin wire s (solver s r)))

open Classical in
theorem evidence_average (wire : Wire) {bits : ℕ → ℕ} (A : Run bits)
    (solver : Family bits) (agrees : Agrees solver A) :
    evidenceChance 32 A (solutionWins wire) =
      average (fun s r => if wordWin wire s (solver s r) shakeWords then 1 else 0) := by
  have same (s : SetupSeed) (r : Tapes bits s) :
      wordWin wire s (solver s r) shakeWords ↔
        solutionWins wire (List.ofFn s) (A (seedBits (List.ofFn s)) r) := by
    rw [← agrees s r,KeyOracleGame.deployed]
    exact deployed wire s (solver s r)
  simp only [average,same,Fintype.expect_eq_sum_div_card,Finset.sum_boole,Fintype.card_fun,
    Fintype.card_fin,Fintype.card_bool,Nat.cast_pow,Nat.cast_ofNat,evidenceChance]

open Classical in
theorem reduction (wire : Wire) {bits : ℕ → ℕ} (A : Run bits)
    (solver : Family bits) (agrees : Agrees solver A)
    (δ : ℚ) (gap : WordGap wire solver δ) :
    evidenceChance 32 A (solutionWins wire) ≤ uniformSuccess wire solver + 1 / (2^1132 : ℚ) + δ := by
  unfold WordGap at gap
  unfold uniformSuccess
  rw [evidence_average wire A solver agrees]
  apply gap.trans
  apply add_le_add_left
  unfold average
  have perSeed (s : SetupSeed) :
      (𝔼 r, eventMass (wordWin wire s (solver s r))) ≤
        (𝔼 r, eventMass (matrixWin wire s (solver s r))) + 1 / (2^1132 : ℚ) := by
    have each (r : Tapes bits s) := sub_le_iff_le_add.mp
      ((le_abs_self _).trans (uniform_comparison wire s (solver s r)).le)
    simpa only [Finset.expect_add_distrib,Fintype.expect_const,add_comm (1 / (2^1132 : ℚ))] using
      (Finset.expect_le_expect (s := Finset.univ) fun r _ => each r)
  simpa only [Finset.expect_add_distrib,Fintype.expect_const] using
    (Finset.expect_le_expect (s := Finset.univ) fun s _ => perSeed s)

theorem bounded (wire : Wire) (budget : MachineProfile) (allowed : (bits : ℕ → ℕ) → Family bits → Prop)
    (δ η : ℚ)
    (realize : ∀ bits (A : Run bits), budget.Admits bits A →
      ∃ solver : Family bits, allowed bits solver ∧ Agrees solver A ∧ WordGap wire solver δ)
    (hard : ∀ bits (solver : Family bits), allowed bits solver → uniformSuccess wire solver ≤ η) :
    BoundedSuccess (solutionWins wire) budget (η + 1 / (2^1132 : ℚ) + δ) := by
  intro bits A admitted
  obtain ⟨solver,cost,agree,gap⟩ := realize bits A admitted
  exact (reduction wire A solver agree δ gap).trans
    (add_le_add_left (add_le_add_left (hard bits solver cost) _) _)

end ProtogaLattice.Exec.IVC.AdaptiveFoldGame.KeyOracleSolution
