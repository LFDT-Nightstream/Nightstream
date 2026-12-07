import ProtogaLattice.Proofs.IVC.Verifier.Key.Oracle.LinkedReply
import ProtogaLattice.Proofs.IVC.Verifier.Key.Oracle.JointSetup

/-! # Charging solver instructions and replies in a finite oracle-machine run -/

namespace ProtogaLattice.Exec.IVC.LaneCost.KeyOracleDriver
open Turing Protocols.IVC BytePipeline AdaptiveFoldGame BitByteCall IdealDR011 KeyOracleGame OracleComp

structure Program (K L V : Type) [Fintype K] [Fintype L] [Fintype V] where
  io : K
  main : L
  initial : V
  op : L → Option (TM2.Stmt (BitByteCall.Alphabet (K := K)) L V)
  resume : L → L

variable {K L V : Type} [DecidableEq K] [Fintype K] [Fintype L] [Fintype V] (p : Program K L V)
abbrev Config (K L V : Type) := TM2.Cfg (BitByteCall.Alphabet (K := K)) L V

def readAddress (bytes : List UInt8) : Option OracleInput :=
  if h : bytes.length = setupId.toUTF8.toList.length + 32 + 4 + 8 then
    some (fun i => bytes[i.val]'(by rw [h]; exact i.isLt))
  else none

theorem address_roundtrip (x : OracleInput) : readAddress (List.ofFn x) = some x := by
  rw [readAddress,dite_eq_left List.length_ofFn]
  apply congrArg some
  funext i
  exact List.getElem_ofFn ..

def after (cfg : Config K L V) (l : L) (w : Stream) : Config K L V :=
  ⟨some (p.resume l),cfg.var,Function.update cfg.stk (.inl p.io) (KeyOracleRawMachine.serialize w)⟩

inductive Stop
  | returned (bits : List Bool)
  | exhausted
  | malformed
  deriving DecidableEq

structure Report where
  stop : Stop
  steps : ℕ

def run : ℕ → Config K L V → ℕ → OracleComp Words Report
  | fuel,cfg,used => match cfg.l with
    | none => pure ⟨.returned (cfg.stk (.inr .result)),used⟩
    | some l => match fuel with
      | 0 => pure ⟨.exhausted,used⟩
      | fuel+1 => match p.op l with
        | some stmt => run fuel (TM2.stepAux stmt cfg.var cfg.stk) (used+1)
        | none => match readAddress (cfg.stk (.inl p.io)) with
          | none => pure ⟨.malformed,used⟩
          | some x => .queryBind x fun w => run fuel (after p cfg l w) used

open KeyOracleLinkedReply AdaptiveFoldGame.KeyOracleByteCache

theorem charged {c d : Routine} {s key rs fresh last unused log t} {result : Report}
    (fuel : ℕ) (cfg : Config K L V) (used : ℕ)
    (trace : Calls c d s key rs fresh (run p fuel cfg used) result last unused log t) :
    result.steps + log.length ≤ used + fuel := by
  induction fuel generalizing cfg used rs fresh last unused log t result with
  | zero =>
    rw [run] at trace
    cases h : cfg.l <;> simp only [h] at trace <;> cases trace <;> simp
  | succ fuel ih =>
    rw [run] at trace
    cases h : cfg.l with
    | none => simp only [h] at trace; cases trace; simp
    | some l =>
      simp only [h] at trace
      cases op : p.op l with
      | some stmt =>
        simp only [op] at trace
        have bound := ih _ _ trace
        omega
      | none =>
        simp only [op] at trace
        cases read : readAddress (cfg.stk (.inl p.io)) with
        | none => simp only [read] at trace; cases trace; simp
        | some x =>
          simp only [read] at trace
          cases trace with
          | read step more =>
            have bound := ih _ _ more
            simp only [List.length_cons]
            omega

theorem completed (table : KeyOracleProgramming.Table) (fuel extra : ℕ) (cfg : Config K L V) (used : ℕ)
    (finished : (evalWithAnswerFn ⟨table⟩ (run p fuel cfg used)).stop ≠ .exhausted) :
    evalWithAnswerFn ⟨table⟩ (run p (fuel+extra) cfg used) = evalWithAnswerFn ⟨table⟩ (run p fuel cfg used) ∧
    runLog ⟨table⟩ (run p (fuel+extra) cfg used) = runLog ⟨table⟩ (run p fuel cfg used) := by
  induction fuel generalizing cfg used with
  | zero =>
    cases h : cfg.l with
    | none => simp only [run,h,and_self]
    | some l => exact (finished (by simp [run,h])).elim
  | succ fuel ih =>
    rw [Nat.succ_add fuel extra]
    cases h : cfg.l with
    | none => simp only [run,h,and_self]
    | some l =>
      cases op : p.op l with
      | some stmt =>
        simp only [run.eq_1 p (fuel+1) cfg used,run.eq_1 p ((fuel+extra)+1) cfg used,h,op] at finished ⊢
        exact ih _ _ finished
      | none =>
        cases read : readAddress (cfg.stk (.inl p.io)) with
        | none => simp only [run,h,op,read,and_self]
        | some x =>
          simp only [run.eq_1 p (fuel+1) cfg used,run.eq_1 p ((fuel+extra)+1) cfg used,h,op,read] at finished ⊢
          have tail := ih (after p cfg l (table x)) used finished
          exact ⟨tail.1,congrArg ((⟨x,table x⟩ : (y : _) × Words.Range y)::·) tail.2⟩

def start (saved : List Bool) : Config K L V :=
  ⟨some p.main,p.initial,extend (fun _ => []) [] [] saved⟩

theorem finite_tape :
    ∃ c d : Routine, controlSize (linked c d).machine ≤ 2317240879 ∧
      ∀ s key (saved : List Bool) (fuel : ℕ) {q : ℕ} (tape : Fin q → Stream),
        let game := run p fuel (start p saved) 0
        let result := KeyOracleTape.tapeRun s (ModuleSISExperiment.entries key) game tape
        ∃ last unused log t, Calls c d s key [] (List.ofFn tape) game result last unused log t ∧
          result.steps + log.length ≤ fuel ∧ t ≤ (log.map (transitions s)).sum := by
  obtain ⟨c,d,bound,simulate⟩ := KeyOracleLinkedReply.finite_tape
  refine ⟨c,d,bound,?_⟩
  intro s key saved fuel q tape
  obtain ⟨last,unused,log,t,path,cost⟩ := simulate s key (run p fuel (start p saved) 0) tape
  exact ⟨last,unused,log,t,path,by simpa only [Nat.zero_add] using charged p fuel _ 0 path,cost⟩

theorem decoded :
    ∃ c d : Routine, controlSize (linked c d).machine ≤ 2317240879 ∧
      ∀ (budget : ℕ → ℕ) (q : ℕ) (bits : ModuleSISCoins.Bits (256+(budget 256+q*5376))) key fuel,
        let coins := ModuleSISCoins.decode budget q bits
        let game := run p fuel (start p (KeyOracleSetupTape.solverInput coins)) 0
        let result := KeyOracleTape.tapeRun coins.1 (ModuleSISExperiment.entries key) game coins.2.2
        ∃ last unused log t, Calls c d coins.1 key [] (List.ofFn coins.2.2) game result last unused log t ∧
          result.steps + log.length ≤ fuel ∧ t ≤ (log.map (transitions coins.1)).sum := by
  obtain ⟨c,d,bound,go⟩ := finite_tape p
  exact ⟨c,d,bound,fun budget q bits key fuel =>
    let coins := ModuleSISCoins.decode budget q bits
    go coins.1 key (KeyOracleSetupTape.solverInput coins) fuel coins.2.2⟩

end ProtogaLattice.Exec.IVC.LaneCost.KeyOracleDriver
