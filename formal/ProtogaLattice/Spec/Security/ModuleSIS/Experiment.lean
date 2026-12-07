import Mathlib.Probability.ProbabilityMassFunction.Constructions
import ProtogaLattice.Spec.Security.ModuleSIS.Oracle

/-!
# The stateless Module-SIS oracle on column-first coefficient matrices

Paper 2, Definition 10.1 and the oracle type of Theorem 10.2
(`PaperDefs/P02.lean` and `PaperDefs/Common/Programs.lean`, formal-math 487d5598).
-/

namespace ProtogaLattice.Exec.IVC.AdaptiveFoldGame.ModuleSISExperiment
open ModuleSISOracle
open MeasureTheory Math Relations Protocols.IVC IdealDR011 SeededKernelCoverage KeyOracleSolution OracleComp OracleSpec
open scoped BigOperators ENNReal
abbrev MatrixInput := Fin (2^19) → Fin 17 → Fin 64 → ZMod Params.v1Modulus

def entries : MatrixInput ≃ KeyCoefficients where
  toFun a e j := ofZ (a e.2 e.1 j)
  invFun k i r j := toZ (k (r,i) j)
  left_inv a := by funext i r j; exact toZ_ofZ _
  right_inv k := by funext e j; exact ofZ_toZ _

abbrev solution := Params.ModuleSISGame.solution

attribute [local irreducible] Params.v1Modulus

theorem solution_iff (a : MatrixInput) (z : Witness) : solution a z ↔ solves (ringMatrix (entries a)) z := by
  have unpack (c : Coefficients) : Nega.cf (ZMod Params.v1Modulus) 64 (coefficientsToRing c) = fun j => toZ (c j) := by
    let e := (Nega.cf (ZMod Params.v1Modulus) 64).toEquiv
    change e (e.symm (fun j => toZ (c j))) = _
    exact e.apply_symm_apply _
  have coeff (k : Fin 17) (i : Fin (2^19)) :
      Nega.cf (ZMod Params.v1Modulus) 64 (ringMatrix (entries a) k i) = a i k := by
    change Nega.cf (ZMod Params.v1Modulus) 64 (coefficientsToRing (entries a (k,i))) = _
    rw [unpack]
    funext j
    exact toZ_ofZ _
  simp only [solution,Params.ModuleSISGame.solution,solves,coeff,Params.ModuleSISGame.polynomial,ModuleSISCoefficients.polynomial]

noncomputable def oracle (wire : Wire) {b : ℕ → ℕ} (B : KeyOracleWordSolver.Family b) (q : ℕ)
    (a : MatrixInput) : ProbComp Witness := do
  let s ← @uniformSample SetupSeed (SampleableType.ofFintype _)
  let r ← @uniformSample (Tapes b s) (SampleableType.ofFintype _)
  respond wire s (B s r) q (entries a)

theorem uniform_bind {D T : Type} [Fintype D] [SampleableType D] (f : D → ProbComp T) (P : T → Prop) :
    (Pr{let z ← uniformSample D >>= f}[P z]).toReal = 𝔼 d, (Pr{let z ← f d}[P z]).toReal := by
  have eqn := congrArg ENNReal.toReal (SampleableType.natCast_card_mul_prEvent_uniformSample_bind f P)
  have finite (d : D) : Pr{let z ← f d}[P z] ≠ ∞ := ne_top_of_le_ne_top (by simp) (prEvent_le_one ..)
  rw [ENNReal.toReal_mul,ENNReal.toReal_natCast,ENNReal.toReal_sum (fun d _ => finite d)] at eqn
  rw [Fintype.expect_eq_sum_div_card,eq_div_iff (by exact_mod_cast Fintype.card_ne_zero)]
  simpa only [mul_comm] using eqn

theorem probability (wire : Wire) {b : ℕ → ℕ} (B : KeyOracleWordSolver.Family b) (q : ℕ) :
    (𝔼 a : MatrixInput, (Pr{let z ← oracle wire B q a}[solution a z]).toReal) = oracleSuccess wire B q := by
  unfold oracleSuccess
  apply Fintype.expect_equiv entries
  intro a
  let _ := SampleableType.ofFintype SetupSeed
  let _ (s : SetupSeed) := SampleableType.ofFintype (Tapes b s)
  rw [show solution a = solves (ringMatrix (entries a)) from funext fun z => propext (solution_iff a z)]
  simp only [oracle,uniform_bind]

noncomputable def law {T : Type} [Countable T] (f : ProbComp T) : PMF T :=
  letI : MeasurableSpace T := ⊤
  (𝒟[f]).toPMF

theorem law_probability {T : Type} [Countable T] (f : ProbComp T) (P : T → Prop) :
    (law f).toOuterMeasure {z | P z} = Pr{let z ← f}[P z] := by
  let _ : MeasurableSpace T := ⊤
  rw [← PMF.toMeasure_apply_eq_toOuterMeasure_apply _ MeasurableSet.of_discrete]
  unfold law
  rw [Measure.toPMF_toMeasure,prEvent_eq_evalDist_of_discrete]
noncomputable def optionalOracle {D T : Type} [Countable T] (f : D → ProbComp T) (d : D) : PMF (Option T) :=
  (law (f d)).map some

noncomputable def joint {D T : Type} [Fintype D] [SampleableType D] [Countable T]
    (f : D → ProbComp T) : PMF (Σ _ : D, Option T) :=
  (law (uniformSample D)).bind fun d => (optionalOracle f d).map (⟨d, ·⟩)

theorem law_point {D : Type} [Countable D] (p : ProbComp D) (d : D) :
    law p d = Pr{let x ← p}[x = d] := by
  rw [← PMF.toOuterMeasure_apply_singleton]
  exact law_probability p (· = d)

theorem joint_mass {D T : Type} [Fintype D] [SampleableType D] [Countable T]
    (f : D → ProbComp T) (P : D → T → Prop) :
    (joint f).toOuterMeasure {pair | ∃ z ∈ pair.2, P pair.1 z} =
      ∑ d, Pr{let x ← uniformSample D}[x = d] * Pr{let z ← f d}[P d z] := by
  rw [joint,PMF.toOuterMeasure_bind_apply,tsum_fintype]
  apply Finset.sum_congr rfl
  intro d _
  rw [law_point,PMF.toOuterMeasure_map_apply,optionalOracle,PMF.toOuterMeasure_map_apply]
  congr 1
  convert law_probability (f d) (P d) using 2
  ext x
  simp

theorem joint_expect {D T : Type} [Fintype D] [SampleableType D] [Countable T]
    (f : D → ProbComp T) (P : D → T → Prop) :
    ((joint f).toOuterMeasure {pair | ∃ z ∈ pair.2, P pair.1 z}).toReal =
      𝔼 d, (Pr{let z ← f d}[P d z]).toReal := by
  rw [joint_mass]
  simp only [SampleableType.prEvent_uniformSample_eq_singleton,←Finset.mul_sum,ENNReal.toReal_mul,
    ENNReal.toReal_inv,ENNReal.toReal_natCast,Fintype.expect_eq_sum_div_card]
  have finite (d : D) : Pr{let z ← f d}[P d z] ≠ ∞ := ne_top_of_le_ne_top (by simp) (prEvent_le_one ..)
  rw [ENNReal.toReal_sum (fun d _ => finite d)]
  ring

noncomputable def uniformSuccess {D T : Type} [Fintype D] [Nonempty D] [Countable T]
    (f : D → ProbComp T) (P : D → T → Prop) : ℝ :=
  letI := SampleableType.ofFintype D
  Params.ModuleSISGame.event (law (uniformSample D)) (optionalOracle f) P

theorem uniformSuccess_eq {D T : Type} [Fintype D] [Nonempty D] [Countable T]
    (f : D → ProbComp T) (P : D → T → Prop) :
    uniformSuccess f P = 𝔼 d, (Pr{let z ← f d}[P d z]).toReal :=
  letI := SampleableType.ofFintype D
  joint_expect f P

noncomputable abbrev success (wire : Wire) {b : ℕ → ℕ} (B : KeyOracleWordSolver.Family b) (q : ℕ) : ℝ :=
  uniformSuccess (oracle wire B q) solution

theorem deployed (wire : Wire) {bits : ℕ → ℕ} (A : Run bits) (B : KeyOracleWordSolver.Family bits)
    (q : ℕ) (gap : ℚ) (same : KeyOracleWordSolver.represents B A) (calls : KeyOracleWordSolver.rawCalls B q)
    (shake : KeyOracleWordSolver.shakeGap wire B gap) :
    (evidenceChance 32 A (solutionWins wire) : ℝ) - gap - (1 / 2^1132 : ℝ) ≤ success wire B q := by
  rw [success,uniformSuccess_eq,probability]
  exact deployed_bound wire A B q gap same calls shake

theorem paper2 (wire : Wire) {bits : ℕ → ℕ} (A : Run bits) (B : KeyOracleWordSolver.Family bits)
    (q : ℕ) (gap : ℚ) (same : KeyOracleWordSolver.represents B A) (calls : KeyOracleWordSolver.rawCalls B q)
    (shake : KeyOracleWordSolver.shakeGap wire B gap) (ν : PMF MatrixInput) (uniform : Params.ModuleSISGame.Uniform ν) :
    (evidenceChance 32 A (solutionWins wire) : ℝ) - gap - (1 / 2^1132 : ℝ) ≤
      Params.ModuleSISGame.success ν (optionalOracle (oracle wire B q)) := by
  let _ := SampleableType.ofFintype MatrixInput
  have eqLaw : ν = law (uniformSample MatrixInput) := by
    ext a
    rw [uniform a, law_point, SampleableType.prEvent_uniformSample_eq_singleton]
  rw [eqLaw]
  exact deployed wire A B q gap same calls shake

end ProtogaLattice.Exec.IVC.AdaptiveFoldGame.ModuleSISExperiment
