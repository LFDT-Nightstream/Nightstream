import ProtogaLattice.Proofs.IVC.Verifier.Key.Oracle.BasisHardness

/-! # Preserving winning Module-SIS reports at derived transition bounds -/

namespace ProtogaLattice.Exec.IVC.LaneCost.KeyOracleBoundedSolver

open Turing Protocols.IVC AdaptiveFoldGame ModuleSISCoins ModuleSISExperiment
  Params.ModuleSISWire KeyOracleSeededReduction KeyOracleBasisHardness
open scoped BigOperators

variable {K L V : Type} [DecidableEq K] [Fintype K] [Fintype L] [Fintype V] (p : KeyOracleDriver.Program K L V)

noncomputable def solverProfile (budget : ℕ → ℕ) (fuel : ℕ) :=
  let width := 256+(budget 256+fuel*5376)
  let source := KeyOracleOutput.profile p (256+budget 256) (KeyOracleCanonical.reportBound fuel fuel) width
  KeyOracleAnswerClock.profile source (KeyOracleAnswerClock.meanBound source 36507222016 width)

theorem preserves (app : Encoding Application) (budget : ℕ → ℕ) (fuel : ℕ) :
    let width := 256+(budget 256+fuel*5376)
    ∃ encoded : List Bool → Bits width → List Bool,
      (solverProfile p budget fuel).Admits (fun _ => width) encoded ∧
      ∀ base key r, KeyOracleClock.reportWins p budget fuel fuel (FramedMSIS.wire base app) key r →
        KeyOracleAnswerClock.writesSolution key (encoded (seedBits (KeyOracleMatrixTape.bytes key)) r) := by
  intro width
  let n := 256+budget 256
  let limit := KeyOracleCanonical.reportBound fuel fuel
  let source := KeyOracleOutput.profile p n limit width
  obtain ⟨c,d,ctrl,run⟩ := KeyOracleCanonical.bounded_outcomes p
  obtain ⟨S,size,time⟩ := KeyOracleOutput.certificate p c d n limit width (ctrl n)
  obtain ⟨encoded,admitted,converts⟩ := KeyOracleAnswerClock.preserves app (source := source) S size time
    (fun _ => by simp [source,KeyOracleOutput.profile]) 36507222016
  refine ⟨encoded,admitted,?_⟩
  intro base key r ⟨bits,returned,winning⟩
  obtain ⟨t,fits,final,path,observed⟩ := run budget fuel r key fuel
  rw [returned] at observed
  obtain ⟨halt,out,reg⟩ := observed
  let wire := FramedMSIS.wire base app
  have accepts : KeyOracleClock.wins p c d budget fuel limit wire key r := by
    apply (TransitionClock.accepted_iff _ _ _ _).2
    exact ⟨t,fits,final,path,halt,reg,out.symm ▸ winning⟩
  obtain ⟨z,read,valid⟩ := (KeyOracleWitness.read_iff base app key (decode budget fuel r).1 _).2
    ((KeyOracleOutput.payload_iff p c d limit budget fuel wire key r).2 accepts)
  exact ⟨z,converts _ (by rw [seedBits_length,KeyOracleMatrixTape.size]) r z read,valid⟩

open Classical in
theorem deployed (app : Encoding Application) (budget : ℕ → ℕ) (fuel : ℕ) :
    let width := 256+(budget 256+fuel*5376)
    ∃ encoded : List Bool → Bits width → List Bool,
      (solverProfile p budget fuel).Admits (fun _ => width) encoded ∧
      ∀ base, let wire := FramedMSIS.wire base app
        ∀ gap : ℚ, KeyOracleWordSolver.shakeGap wire (family p budget fuel) gap →
          ∀ ν, Params.ModuleSISGame.Uniform ν →
            (evidenceChance 32 (seededRun p budget fuel) (solutionWins wire) : ℝ) - gap - IdealDR011.KeyOracleGame.paddingLoss ≤
              Params.ModuleSISGame.success ν (answerOracle (KeyOraclePaperAnswer.fairTape width)
                (fun key => encoded (seedBits (KeyOracleMatrixTape.bytes key)))) := by
  intro width
  obtain ⟨encoded,admitted,keeps⟩ := preserves p app budget fuel
  refine ⟨encoded,admitted,?_⟩
  intro base wire gap shake ν unif
  rw [← KeyOraclePaperAnswer.oracle_eq,KeyOraclePaperAnswer.success _ _ unif]
  rw [IdealDR011.KeyOracleGame.paddingLoss]
  push_cast
  apply (deployed_reports p base app budget fuel fuel _ gap (represents_seededRun p budget fuel) (calls_of_fuel p budget fuel) shake).trans
  apply Finset.expect_le_expect
  intro key _
  apply Finset.expect_le_expect
  intro r _
  by_cases h : KeyOracleClock.reportWins p budget fuel fuel (FramedMSIS.wire base app) key r
  · simp [h,keeps base key r h]
  · simp [h]; positivity

attribute [local irreducible] basisSuccess in
theorem worst_case (app : Encoding Application) (budget : ℕ → ℕ) (fuel : ℕ) (base : Wire)
    (gap : ℚ) (shake : KeyOracleWordSolver.shakeGap (FramedMSIS.wire base app) (family p budget fuel) gap)
    {I Q : Type} {k : ℕ} [Fintype Q] (task : BasisTask I) (δ : ℚ) (rule : TapeRule (k+3) Q)
    (start resume : Q) (e : ℕ) (bridge : BasisTransfer task δ rule start resume e)
    (target : ℝ) (margin : target < basisSuccess) :
    let width := 256+(budget 256+fuel*5376)
    let profile := solverProfile p budget fuel
    let u := 2^19 + ⌈1 / δ⌉₊
    WorstCaseHard task u (reductionControl k (Fintype.card Q) profile width e)
      (fun i => task.fuel i*width+task.fuel i)
      (fun i => reductionDeadline k (Fintype.card Q) (task.fuel i) profile width e u (task.payload i) target) target →
    (evidenceChance 32 (seededRun p budget fuel) (solutionWins (FramedMSIS.wire base app)) : ℝ) <
      δ + (gap:ℝ) + IdealDR011.KeyOracleGame.paddingLoss := by
  intro width profile u hard
  obtain ⟨encoded,admitted,go⟩ := KeyOracleBoundedSolver.deployed p app budget fuel
  have excludes := uniform_limit task δ rule start resume e bridge profile width encoded admitted target margin hard
  apply lt_of_not_ge
  intro reaches
  apply excludes
  intro ν uniform
  exact (by linarith only [reaches] : (δ:ℝ) ≤ _).trans (go base gap shake ν uniform)

end ProtogaLattice.Exec.IVC.LaneCost.KeyOracleBoundedSolver
