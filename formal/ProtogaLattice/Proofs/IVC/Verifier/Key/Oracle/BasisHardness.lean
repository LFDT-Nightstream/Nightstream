import ProtogaLattice.Proofs.IVC.Verifier.Key.Oracle.ReductionMachine
import ProtogaLattice.Proofs.IVC.Verifier.Key.Oracle.SeededReduction

/-! # Seeded Module-SIS under resource-bounded worst-case module-lattice hardness -/

namespace ProtogaLattice.Exec.IVC.LaneCost.KeyOracleBasisHardness

open Turing Protocols.IVC AdaptiveFoldGame ModuleSISCoins ModuleSISExperiment
  Params.ModuleSISWire KeyOracleReductionMachine KeyOracleSeededReduction
open scoped BigOperators

def WorstCaseHard {I : Type} (task : BasisTask I) (u control : ℕ) (coins deadline : I → ℕ) (target : ℝ) : Prop :=
  ∀ tm : TM2ComputableAux (Option Bool) Bool, (∀ j, Finite (tm.tm.Γ j)) → controlSize tm.tm ≤ control →
    ∃ i, tapeSuccess (fun raw : Fin (coins i) → Bool => ∃ t ≤ deadline i,
      machineReturns tm (machineInput (reductionInput u (task.payload i)) (List.ofFn raw)) (task.valid i) t) ≤ target

def reductionControl (k states : ℕ) (profile : MachineProfile) (width e : ℕ) :=
  4*controlBeforeCleanup (k+3) states profile width e + 5

noncomputable def reductionDeadline (k states fuel : ℕ) (profile : MachineProfile) (width e u : ℕ)
    (payload : List Bool) (target : ℝ) :=
  ⌊(meanBound (k+3) states fuel profile width e u payload : ℝ)/(basisSuccess-target)⌋₊

attribute [local irreducible] basisSuccess

theorem uniform_limit {I Q : Type} {k : ℕ} [Fintype Q] (task : BasisTask I) (δ : ℚ)
    (rule : TapeRule (k+3) Q) (start resume : Q) (e : ℕ) (bridge : BasisTransfer task δ rule start resume e)
    (profile : MachineProfile) (width : ℕ) (encoded : List Bool → Bits width → List Bool)
    (admitted : profile.Admits (fun _ => width) encoded) (target : ℝ) (margin : target < basisSuccess)
    (hard : let u := 2^19 + ⌈1 / δ⌉₊
      WorstCaseHard task u (reductionControl k (Fintype.card Q) profile width e)
        (fun i => task.fuel i*width+task.fuel i)
        (fun i => reductionDeadline k (Fintype.card Q) (task.fuel i) profile width e u (task.payload i) target) target) :
    ¬∀ ν, Params.ModuleSISGame.Uniform ν → δ ≤ Params.ModuleSISGame.success ν
      (answerOracle (KeyOraclePaperAnswer.fairTape width) (fun key => encoded (seedBits (KeyOracleMatrixTape.bytes key)))) := by
  intro success
  obtain ⟨tm,alphabet,size,run⟩ := physical_success rule start resume profile width e encoded admitted
  obtain ⟨i,late⟩ := hard tm alphabet size
  obtain ⟨paths,wins⟩ := bridge width _ _ (KeyOraclePaperAnswer.fairTape_mass width) success i
  obtain ⟨_,_,onTape⟩ := run (task.fuel i) _ (task.payload i) paths
  have exceeds := (onTape (task.valid i)).2 (basisSuccess) target wins margin
  exact (not_lt_of_ge late) exceeds

open Classical in
theorem deployed {K L V : Type} [DecidableEq K] [Fintype K] [Fintype L] [Fintype V]
    (p : KeyOracleDriver.Program K L V) :
    ∃ c d : BytePipeline.Routine, ∀ (app : Encoding Application) (budget : ℕ → ℕ) (fuel inner outer : ℕ) (base : Wire),
      let width := 256+(budget 256+fuel*5376)
      let source := KeyOracleOutput.profile p (256+budget 256) inner width
      let profile := KeyOracleAnswerClock.profile source outer
      let wire := FramedMSIS.wire base app
      let wins := KeyOracleClock.reportWins p budget fuel fuel wire
      ∃ work : MatrixInput → Bits width → ℕ,
        (∀ key r, KeyOracleClock.ReportCost p c d budget fuel fuel wire key r (work key r)) ∧
        ∀ (gap : ℚ), KeyOracleWordSolver.shakeGap wire (family p budget fuel) gap →
          ∀ {I Q : Type} {k : ℕ} [Fintype Q] (task : BasisTask I) (δ : ℚ) (rule : TapeRule (k+3) Q)
            (start resume : Q) (e : ℕ), BasisTransfer task δ rule start resume e →
            ∀ target : ℝ, target < basisSuccess →
              let u := 2^19 + ⌈1 / δ⌉₊
              WorstCaseHard task u (reductionControl k (Fintype.card Q) profile width e)
                (fun i => task.fuel i*width+task.fuel i)
                (fun i => reductionDeadline k (Fintype.card Q) (task.fuel i) profile width e u (task.payload i) target) target →
              (evidenceChance 32 (seededRun p budget fuel) (solutionWins wire) : ℝ) <
                δ + (gap:ℝ) + 1/2^1132 + (𝔼 key, 𝔼 r, if wins key r then (work key r:ℝ) else 0)/(inner+1) +
                  (KeyOracleAnswerClock.meanBound source 36507222016 width : ℝ)/(outer+1) := by
  obtain ⟨c,d,go⟩ := deployed_transfer p
  refine ⟨c,d,?_⟩
  intro app budget fuel inner outer base width source profile wire wins
  obtain ⟨encoded,admitted,go⟩ := go app budget fuel inner outer
  obtain ⟨work,cost,bound⟩ := go base
  refine ⟨work,cost,?_⟩
  intro gap shake I Q k inst task δ rule start resume e bridge target margin u hard
  have excludes := uniform_limit task δ rule start resume e bridge profile width encoded admitted target margin hard
  by_contra! reaches
  apply excludes
  intro ν unif
  apply le_trans _ (bound gap shake ν unif)
  generalize (1 / 2^1132 : ℝ) = padding at reaches ⊢
  linarith only [reaches]

end ProtogaLattice.Exec.IVC.LaneCost.KeyOracleBasisHardness
