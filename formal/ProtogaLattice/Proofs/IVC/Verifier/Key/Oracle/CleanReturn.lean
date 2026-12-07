import ProtogaLattice.Proofs.IVC.Verifier.Key.Oracle.Canonical
import ProtogaLattice.Implementation.Machines.Bytecode.OutputCleanup

/-! # Canonical output and cleanup costs of the returning programmed solver -/

namespace ProtogaLattice.Exec.IVC.LaneCost.KeyOracleCleanReturn

open Turing Protocols.IVC BytePipeline AdaptiveFoldGame KeyOracleLinkedReply ModuleSISCoins

variable {K L V : Type} [DecidableEq K] [Fintype K] [Fintype L] [Fintype V]
  (p : KeyOracleDriver.Program K L V)

noncomputable def machine (c d : Routine) (n : ℕ) : FinTM2 :=
  let raw := KeyOracleCanonical.machine p c d n
  OutputCleanup.machine raw (OutputCleanup.auxiliaries raw)

theorem decoded :
    ∃ c d : Routine, (∀ n, controlSize (machine p c d n) ≤ 4*KeyOracleCanonical.controlBound p n + 5) ∧
      ∀ (budget : ℕ → ℕ) (q : ℕ) (tape : Bits (256+(budget 256+q*5376))) key fuel,
        let n := 256+budget 256
        let coins := decode budget q tape
        let input := machineInput (seedBits (KeyOracleMatrixTape.bytes key)) (List.ofFn tape)
        let game := KeyOracleDriver.run p fuel (KeyOracleDriver.start p (KeyOracleSetupTape.solverInput coins)) 0
        let report := KeyOracleTape.tapeRun coins.1 (ModuleSISExperiment.entries key) game coins.2.2
        ∀ bits, report.stop = .returned bits → ∃ last unused log serviceTime t,
          Calls c d coins.1 key [] (List.ofFn coins.2.2) game report last unused log serviceTime ∧
          Nonempty (TM2OutputsInTime (machine p c d n) input (some bits) t) ∧
          report.steps + log.length ≤ fuel ∧
          t ≤ input.length + (41070624782 + 6050*q + report.steps +
            (log.map (transitions coins.1)).sum + 5*log.length) * (KeyOracleCanonical.controlBound p n+1) + 1 := by
  obtain ⟨c,d,ctrl,go⟩ := KeyOracleCanonical.decoded_costed p
  refine ⟨c,d,fun n => (OutputCleanup.control_bound _).trans (by have h := ctrl n; omega),?_⟩
  intro budget q tape key fuel n coins input game report bits returned
  obtain ⟨last,unused,log,serviceTime,t,trace,⟨final,path,stopped,output⟩,queries,cost⟩ :=
    go budget q tape key fuel bits returned
  let m := KeyOracleCanonical.machine p c d n
  obtain ⟨_,clean⟩ := OutputCleanup.clean_return m path stopped
  rw [output] at clean
  have growth := (OutputCleanup.maxPushes_le m).trans (ctrl n)
  refine ⟨last,unused,log,serviceTime,_,trace,clean,queries,?_⟩
  exact Nat.add_le_add_right (Nat.add_le_add_left (Nat.mul_le_mul cost (Nat.add_le_add_right growth 1)) _) 1

end ProtogaLattice.Exec.IVC.LaneCost.KeyOracleCleanReturn
