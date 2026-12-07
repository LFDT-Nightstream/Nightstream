import ProtogaLattice.Proofs.IVC.Verifier.Key.Oracle.Tape
import ProtogaLattice.Proofs.Security.ModuleSIS.Coefficients

/-!
# Uniform-matrix oracle success for Paper 2, Definition 10.1

Definition 10.1 of *Approximate search SVP reduces to SIS and SIVP and, quantumly,
to LWE and GapSVP* uses column-first coefficients and a Euclidean bound on integer answers.
The caller supplies the uniform matrix. Each response uses fresh auxiliary randomness.
-/

namespace ProtogaLattice.Exec.IVC.AdaptiveFoldGame.ModuleSISOracle
open Math Relations Protocols.IVC IdealDR011 IdealDR011.KeyOracleGame IdealDR011.KeyOracleSimulator
  KeyOracleProgramming SeededKernelCoverage ModuleSISCoefficients KeyOracleSolution KeyOracleWordSolver OracleComp
open scoped Matrix BigOperators

local notation "Q" => Params.v1Modulus
abbrev Witness := Fin (2^19) → Fin 64 → ℤ

noncomputable def witness (wire : Wire) (s : SetupSeed) (raw : List Bool) : Witness :=
  match (wire.solution (List.ofFn s)).decode raw with
  | some e => lift e.2
  | none => 0

def solves (A : UniformKernelBound.Key (2^19)) (z : Witness) : Prop :=
  z ≠ 0 ∧ (∀ k, ∑ i, polynomial (fun j => (z i j : ZMod Q)) *
    polynomial (Nega.cf (ZMod Q) 64 (A k i)) = 0) ∧ Real.sqrt (∑ i, ∑ j, z i j ^ 2 : ℤ) ≤ Real.sqrt (2^73)

attribute [local irreducible] lift

theorem conversion (wire : Wire) (s : SetupSeed) (A : UniformKernelBound.Key (2^19)) (raw : List Bool)
    (win : wins wire s A raw) : solves A (witness wire s raw) := by
  obtain ⟨a,v,decode,nz,ker,short⟩ := win
  simp only [witness,decode,solves]
  refine ⟨?_,?_,?_⟩
  · intro zero
    apply nz
    funext i
    rw [←roundtrip v i,zero]
    exact map_zero _
  · intro k
    simp only [roundtrip,reconstruct]
    simpa only [Matrix.mulVec, dotProduct, Pi.zero_apply, mul_comm] using congrFun ker k
  · apply Real.sqrt_le_sqrt
    exact_mod_cast squared_v1 v short

open KeyOracleTape OracleSpec MeasureTheory AnswerTape

noncomputable def respond (wire : Wire) (s : SetupSeed) (B : KeyOracleWordSolver.Solver)
    (q : ℕ) (key : KeyCoefficients) : ProbComp Witness :=
  letI := SampleableType.ofFintype IdealDR011.Stream
  (fun tape => witness wire s (tapeRun s key (limit q B) tape)) <$> answerTape IdealDR011.Stream q

theorem report_probability (wire : Wire) (s : SetupSeed) (B : KeyOracleWordSolver.Solver) (q : ℕ)
    (budget : ∀ t : Table, (runLog ⟨t⟩ B).length ≤ q) :
    (eventMass (uniformWin wire s (simulateQ (simulator s) B)) : ℝ) ≤ 𝔼 key : KeyCoefficients,
      (Pr{let z ← respond wire s B q key}[solves (ringMatrix key) z]).toReal := by
  rw [consistent_success wire s B q budget]
  apply Finset.expect_le_expect
  intro key _
  let _ := SampleableType.ofFintype IdealDR011.Stream
  unfold tapeProbability respond
  rw [prEvent_map]
  apply ENNReal.toReal_mono (measure_ne_top _ _)
  exact prEvent_mono _ _ _ fun t h => conversion wire s (ringMatrix key) _ h

noncomputable def oracleSuccess (wire : Wire) {bits : ℕ → ℕ} (B : KeyOracleWordSolver.Family bits)
    (q : ℕ) : ℝ :=
  𝔼 key : KeyCoefficients, 𝔼 s : SetupSeed, 𝔼 r : Tapes bits s,
    (Pr{let z ← respond wire s (B s r) q key}[solves (ringMatrix key) z]).toReal

theorem deployed_bound (wire : Wire) {bits : ℕ → ℕ} (A : Run bits) (B : KeyOracleWordSolver.Family bits)
    (q : ℕ) (gap : ℚ) (same : represents B A) (calls : rawCalls B q) (shake : shakeGap wire B gap) :
    (evidenceChance 32 A (solutionWins wire) : ℝ) - gap - (1 / 2^1132 : ℝ) ≤ oracleSuccess wire B q := by
  have h := KeyOracleWordSolver.bounded wire A B same gap _ shake le_rfl
  have lower : (evidenceChance 32 A (solutionWins wire) : ℝ) - gap - (1 / 2^1132 : ℝ) ≤
      (uniform wire (reduce B) : ℝ) := by
    have hc : (evidenceChance 32 A (solutionWins wire) : ℝ) ≤
        (uniform wire (reduce B) : ℝ) + (1 / 2^1132 : ℝ) + gap := by
      simpa only [Rat.cast_add,Rat.cast_div,Rat.cast_one,Rat.cast_pow,Rat.cast_ofNat] using
        (Rat.cast_le (K := ℝ)).mpr h
    exact sub_le_iff_le_add.mpr (sub_le_iff_le_add.mpr hc)
  apply lower.trans
  let p (s : SetupSeed) (r : Tapes bits s) (key : KeyCoefficients) :=
    (Pr{let z ← respond wire s (B s r) q key}[solves (ringMatrix key) z]).toReal
  calc
    _ ≤ 𝔼 s, 𝔼 r, 𝔼 key, p s r key := by
      unfold uniform KeyOracleSolution.average
      have castMean {D : Type} [Fintype D] (f : D → ℚ) :
          ((𝔼 x, f x : ℚ) : ℝ) = 𝔼 x, (f x : ℝ) := by
        simp only [Fintype.expect_eq_sum_div_card,Rat.cast_div,Rat.cast_sum,Rat.cast_natCast]
      simp_rw [castMean]
      apply Finset.expect_le_expect
      intro s _
      apply Finset.expect_le_expect
      intro r _
      exact report_probability wire s (B s r) q (calls s r)
    _ = 𝔼 s, 𝔼 key, 𝔼 r, p s r key := by
      apply Finset.expect_congr rfl
      intro s _
      exact Finset.expect_comm ..
    _ = _ := Finset.expect_comm ..
end ProtogaLattice.Exec.IVC.AdaptiveFoldGame.ModuleSISOracle
