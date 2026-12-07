import ProtogaLattice.Proofs.IVC.Verifier.Key.Oracle.Canonical
import ProtogaLattice.Implementation.Machines.Bytecode.TransitionClock

/-! # Transition-limited runs of the programmed Module-SIS solver -/

namespace ProtogaLattice.Exec.IVC.LaneCost.KeyOracleClock

open Turing Protocols.IVC BytePipeline AdaptiveFoldGame IdealDR011 ModuleSISCoins ModuleSISExperiment KeyOracleLinkedReply
attribute [local instance] Routine.kDec Routine.kFin Routine.lFin Routine.vFin

variable {K L V : Type} [DecidableEq K] [Fintype K] [Fintype L] [Fintype V]
  (p : KeyOracleDriver.Program K L V) (c d : Routine)

def valid (n : ℕ) (wire : Wire) (key : MatrixInput) (seed : SetupSeed)
    (v : (KeyOracleCanonical.machine p c d n).σ) (bits : List Bool) : Prop :=
  (∃ returned : V, v = .inr (.inl returned)) ∧ solution key (ModuleSISOracle.witness wire seed bits)

def wins (budget : ℕ → ℕ) (q limit : ℕ) (wire : Wire) (key : MatrixInput)
    (tape : Bits (256+(budget 256+q*5376))) : Prop :=
  let n := 256+budget 256
  let m := KeyOracleCanonical.machine p c d n
  let input := machineInput (seedBits (KeyOracleMatrixTape.bytes key)) (List.ofFn tape)
  TransitionClock.Accepted m limit (valid p c d n wire key (decode budget q tape).1)
    (TransitionClock.finalState m limit (TransitionClock.runFor m limit (initList m input)).2)

def ReportCost (budget : ℕ → ℕ) (q fuel : ℕ) (wire : Wire) (key : MatrixInput)
    (tape : Bits (256+(budget 256+q*5376))) (t : ℕ) : Prop :=
  let coins := decode budget q tape
  let game := KeyOracleDriver.run p fuel (KeyOracleDriver.start p (KeyOracleSetupTape.solverInput coins)) 0
  let report := KeyOracleTape.tapeRun coins.1 (entries key) game coins.2.2
  ∃ last unused log serviceTime, Calls c d coins.1 key [] (List.ofFn coins.2.2) game report last unused log serviceTime ∧
    t = 41070624780+6050*q+report.steps+serviceTime+5*log.length+KeyOracleCanonical.finalCharge report.stop ∧
    ∀ bits, report.stop = .returned bits → solution key (ModuleSISOracle.witness wire coins.1 bits) →
      ∀ limit ≥ t, wins p c d budget q limit wire key tape

theorem decoded_resources :
    ∃ c d : Routine, (∀ n, controlSize (KeyOracleCanonical.machine p c d n) ≤ KeyOracleCanonical.controlBound p n) ∧ (∀ n limit, controlSize (TransitionClock.machine (KeyOracleCanonical.machine p c d n) limit) ≤
      (limit+3)*(KeyOracleCanonical.controlBound p n+1)) ∧
      ∀ budget q fuel wire key tape, ∃ t, ReportCost p c d budget q fuel wire key tape t := by
  obtain ⟨c,d,bound,run⟩ := KeyOracleCanonical.decoded_outcomes p
  refine ⟨c,d,bound,fun n limit => (TransitionClock.control_bound _ _).trans
    (Nat.mul_le_mul_left _ (Nat.succ_le_succ (bound n))),fun budget q fuel wire key tape => ?_⟩
  obtain ⟨last,unused,log,serviceTime,final,trace,path,observed,_,_⟩ := run budget q tape key fuel
  refine ⟨_,last,unused,log,serviceTime,trace,rfl,fun bits returned witness limit fits => ?_⟩
  rw [returned] at observed
  obtain ⟨halt,out,reg⟩ := observed
  apply (TransitionClock.accepted_iff _ _ _ _).2
  exact ⟨_,fits,final,path,halt,reg,out.symm ▸ witness⟩

theorem decoded :
    ∃ c d : Routine, (∀ n limit, controlSize (TransitionClock.machine (KeyOracleCanonical.machine p c d n) limit) ≤
      (limit+3)*(KeyOracleCanonical.controlBound p n+1)) ∧
      ∀ budget q fuel wire key tape, ∃ t, ReportCost p c d budget q fuel wire key tape t := by
  obtain ⟨c,d,_,clocked,go⟩ := decoded_resources p
  exact ⟨c,d,clocked,go⟩

def reportWins (budget : ℕ → ℕ) (q fuel : ℕ) (wire : Wire) (key : MatrixInput)
    (tape : Bits (256+(budget 256+q*5376))) : Prop :=
  let coins := decode budget q tape
  let game := KeyOracleDriver.run p fuel (KeyOracleDriver.start p (KeyOracleSetupTape.solverInput coins)) 0
  let report := KeyOracleTape.tapeRun coins.1 (entries key) game coins.2.2
  ∃ bits, report.stop = .returned bits ∧ solution key (ModuleSISOracle.witness wire coins.1 bits)

open Classical in
theorem loss_resources :
    ∃ c d : Routine, (∀ n, controlSize (KeyOracleCanonical.machine p c d n) ≤ KeyOracleCanonical.controlBound p n) ∧ (∀ n limit, controlSize (TransitionClock.machine (KeyOracleCanonical.machine p c d n) limit) ≤
      (limit+3)*(KeyOracleCanonical.controlBound p n+1)) ∧
      ∀ (budget : ℕ → ℕ) (q fuel : ℕ) (wire : Wire) (key : MatrixInput), ∃ work : Bits (256+(budget 256+q*5376)) → ℕ, (∀ tape, ReportCost p c d budget q fuel wire key tape (work tape)) ∧
        ∀ limit, let lost := fun tape => reportWins p budget q fuel wire key tape ∧ ¬wins p c d budget q limit wire key tape
          (limit+1) * (∑ tape, if lost tape then 1 else 0) ≤
            ∑ tape, if reportWins p budget q fuel wire key tape then work tape else 0 := by
  classical
  obtain ⟨c,d,raw,clocked,go⟩ := decoded_resources p
  refine ⟨c,d,raw,clocked,fun budget q fuel wire key => ?_⟩
  choose work verified using go budget q fuel wire key
  refine ⟨work,verified,fun limit => ?_⟩
  dsimp only
  rw [Finset.mul_sum]
  apply Finset.sum_le_sum
  intro tape _
  by_cases success : reportWins p budget q fuel wire key tape
  · by_cases kept : wins p c d budget q limit wire key tape
    · simp [success,kept]
    · obtain ⟨bits,returned,witness⟩ := success
      obtain ⟨_,_,_,_,_,_,ontime⟩ := verified tape
      have late : limit < work tape := Nat.lt_of_not_ge (fun h => kept (ontime bits returned witness limit h))
      simp_all [reportWins]
  · simp [success]

open Classical in
theorem loss :
    ∃ c d : Routine, (∀ n limit, controlSize (TransitionClock.machine (KeyOracleCanonical.machine p c d n) limit) ≤
      (limit+3)*(KeyOracleCanonical.controlBound p n+1)) ∧
      ∀ (budget : ℕ → ℕ) (q fuel : ℕ) (wire : Wire) (key : MatrixInput), ∃ work : Bits (256+(budget 256+q*5376)) → ℕ, (∀ tape, ReportCost p c d budget q fuel wire key tape (work tape)) ∧
        ∀ limit, let lost := fun tape => reportWins p budget q fuel wire key tape ∧ ¬wins p c d budget q limit wire key tape
          (limit+1) * (∑ tape, if lost tape then 1 else 0) ≤
            ∑ tape, if reportWins p budget q fuel wire key tape then work tape else 0 := by
  obtain ⟨c,d,_,clocked,go⟩ := loss_resources p
  exact ⟨c,d,clocked,go⟩

end ProtogaLattice.Exec.IVC.LaneCost.KeyOracleClock
