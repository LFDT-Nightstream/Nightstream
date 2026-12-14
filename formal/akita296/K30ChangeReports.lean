import K30ChangeWalk
import K30RawSolver
import ProtogaLattice.Spec.Security.StateHash.Domains

set_option autoImplicit false
set_option maxRecDepth 8192
set_option maxHeartbeats 800000

namespace ProtogaLattice.Akita.K30.Change.Walk

open Protocols.IVC Exec Exec.IVC Exec.IVC.Lane AdaptiveFoldGame
open K30.Walk

attribute [local instance] Circuit.fact_nonSquare_v1

variable (a : Application) (seed : List UInt8) (prior : ℕ)
local notation "T" => LaneIVC.types (a.lane seed)
local notation "R" => AdaptiveFoldGame.Application.relation a seed
local notation "Terminal" => RunProof (ℓ₀ := 6) (a.lane seed)

abbrev Kernel := Fin (2 ^ 19) → RqC Params.v1Modulus 64

inductive Report
  | hash (pair : SpongePair)
  | kernel (v : Kernel)

def Report.Valid : Report → Prop
  | .hash pair => pair.AtDomainWidth ∧ pair.Wins
  | .kernel v => Raw.Kernel a seed (fun j => RqC.toRq (v j))

private instance checkHash (p : SpongePair) : Decidable (p.AtDomainWidth ∧ p.Wins) := by
  unfold SpongePair.AtDomainWidth SpongePair.Wins
  infer_instance

def Report.check : Report → Bool
  | .hash pair => decide (pair.AtDomainWidth ∧ pair.Wins)
  | .kernel v => CheckpointKernelCheck.kernel a seed v

theorem Report.check_iff (r : Report) :
    Report.check a seed r = true ↔ Report.Valid a seed r := by
  cases r with
  | hash pair => simp only [Report.check, Report.Valid, decide_eq_true_eq]
  | kernel v => exact CheckpointKernelCheck.kernel_iff a seed v

def candidate : Result T → Option Report
  | .inr (.collision x y) => some (.hash (spongePair (a.lane seed) x y))
  | .inr (.broken v) => some (.kernel v)
  | _ => none

def report (result : Result T) : Option Report :=
  (candidate a seed result).filter (Report.check a seed)

theorem report_iff (result : Result T) (r : Report) :
    report a seed result = some r ↔ candidate a seed result = some r ∧ Report.Valid a seed r := by
  rw [report, Option.filter_eq_some_iff, Report.check_iff]

theorem report_valid {result : Result T} {r : Report} (hit : report a seed result = some r) :
    Report.Valid a seed r :=
  ((report_iff a seed result r).mp hit).2

def hashReport (result : Result T) : Option SpongePair :=
  match report a seed result with
  | some (.hash p) => some p
  | _ => none

def kernelReport (result : Result T) : Option Kernel :=
  match report a seed result with
  | some (.kernel v) => some v
  | _ => none

theorem hashReport_iff (result : Result T) (p : SpongePair) :
    hashReport a seed result = some p ↔ report a seed result = some (.hash p) := by
  unfold hashReport
  rcases report a seed result with _ | (_ | _) <;> simp

theorem kernelReport_iff (result : Result T) (v : Kernel) :
    kernelReport a seed result = some v ↔ report a seed result = some (.kernel v) := by
  unfold kernelReport
  rcases report a seed result with _ | (_ | _) <;> simp

theorem hash_source (result : Result T) (p : SpongePair) :
    hashReport a seed result = some p ↔
      (∃ x y, result = .inr (.collision x y) ∧ spongePair (a.lane seed) x y = p) ∧
      p.AtDomainWidth ∧ p.Wins := by
  rw [hashReport_iff, report_iff, Report.Valid]
  rcases result with f | (_ | _ | _) <;> simp [candidate]

theorem kernel_source (result : Result T) (v : Kernel) :
    kernelReport a seed result = some v ↔
      result = .inr (.broken v) ∧ Raw.Kernel a seed (fun j => RqC.toRq (v j)) := by
  rw [kernelReport_iff, report_iff, Report.Valid]
  rcases result with f | (_ | _ | _) <;> simp [candidate]

theorem classify (terminal : Terminal) (W : (T).RunningWitness) (w : (T).FreshWitness)
    (solver : Solver T) (steps : terminal.steps = prior + 1)
    (pre : terminal.Pre) (running : (R).running prior terminal.running W)
    (fresh : (R).fresh terminal.fresh w) :
    let result := run a seed prior terminal W w solver
    Recovered a seed prior terminal result ∨
      (∃ r, report a seed result = some r ∧ Report.Valid a seed r) ∨
      ∃ f, result = .inl f ∧ f.folds < prior ∧ prior ≤ 63 ∧
        f.Accepted (a.scheme seed) R ∧ ∀ ans, solver f = some ans → ¬ f.Extracted R ans := by
  dsimp only
  rcases run_correct a seed prior terminal W w solver steps pre running fresh with
    ⟨result, eq, valid, safe⟩ | ⟨f, eq, lt, acc, miss, _⟩
  · rw [eq]
    cases result with
    | history ws => exact .inl ⟨valid.1.trans steps, valid.2⟩
    | collision x y =>
      let r := Report.hash (spongePair (a.lane seed) x y)
      have hit : Report.Valid a seed r := ⟨spongePair_width seed a x y,
        spongePair_wins (a.lane seed) rfl rfl rfl rfl x y safe.1 safe.2 valid.1 valid.2⟩
      exact .inr (.inl ⟨r, (report_iff a seed _ _).mpr ⟨rfl, hit⟩, hit⟩)
    | broken v =>
      exact .inr (.inl ⟨.kernel v, (report_iff a seed _ _).mpr ⟨rfl, valid⟩, valid⟩)
  · have cap : terminal.steps ≤ 64 := pre.2.1
    exact .inr (.inr ⟨f, eq, lt, by omega, acc, miss⟩)

end ProtogaLattice.Akita.K30.Change.Walk

#audit_axioms ProtogaLattice.Akita.K30.Change.Walk.Kernel
#audit_axioms ProtogaLattice.Akita.K30.Change.Walk.Report
#audit_axioms ProtogaLattice.Akita.K30.Change.Walk.Report.Valid
#audit_axioms ProtogaLattice.Akita.K30.Change.Walk.Report.check
#audit_axioms ProtogaLattice.Akita.K30.Change.Walk.Report.check_iff
#audit_axioms ProtogaLattice.Akita.K30.Change.Walk.candidate
#audit_axioms ProtogaLattice.Akita.K30.Change.Walk.report
#audit_axioms ProtogaLattice.Akita.K30.Change.Walk.report_iff
#audit_axioms ProtogaLattice.Akita.K30.Change.Walk.report_valid
#audit_axioms ProtogaLattice.Akita.K30.Change.Walk.hashReport
#audit_axioms ProtogaLattice.Akita.K30.Change.Walk.kernelReport
#audit_axioms ProtogaLattice.Akita.K30.Change.Walk.hashReport_iff
#audit_axioms ProtogaLattice.Akita.K30.Change.Walk.kernelReport_iff
#audit_axioms ProtogaLattice.Akita.K30.Change.Walk.hash_source
#audit_axioms ProtogaLattice.Akita.K30.Change.Walk.kernel_source
#audit_axioms ProtogaLattice.Akita.K30.Change.Walk.classify
