import ProtogaLattice.Proofs.IVC.Verifier.Key.Oracle.Resume

/-! # Physical execution of the programmed solver across successive oracle calls -/

namespace ProtogaLattice.Exec.IVC.LaneCost.KeyOracleExecution

open Turing Protocols.IVC BytePipeline AdaptiveFoldGame BitByteCall IdealDR011
open KeyOracleByteCache KeyOracleLinkedReply KeyOracleRequest KeyOracleResume ModuleSISExperiment
open BlockMap (Runs runs_step runs_join)
attribute [local instance] Routine.kDec Routine.kFin Routine.lFin Routine.vFin

variable {K L V : Type} [DecidableEq K] [Fintype K] [Fintype L] [Fintype V]
  (p : KeyOracleDriver.Program K L V)

def saved (c d : Routine) (s : SetupSeed) (key : MatrixInput) (rs : Records) (fresh : List Stream) :=
  (exitState (linked c d).program (serviceStacks c d key rs fresh []) (List.ofFn s).reverse).stk

def config (c d : Routine) (s : SetupSeed) (key : MatrixInput) (rs : Records) (fresh : List Stream)
    (cfg : KeyOracleDriver.Config K L V) :=
  solverConfig p (requestProgram c d) servedFlag (saved c d s key rs fresh) cfg

private theorem start_port (c d : Routine) (s : SetupSeed) (key : MatrixInput) (rs : Records)
    (fresh : List Stream) (xs : List UInt8) :
    let b := requestProgram c d
    let src := entry (linked c d).program 85 32 (serviceStacks c d key rs fresh []) xs (List.ofFn s).reverse
    src.stk b.io = xs ∧ Function.update src.stk b.io [] = saved c d s key rs fresh := by
  constructor
  · rfl
  · funext j
    rcases j with (k|(k|f))|t
    · rfl
    · rfl
    · fin_cases f <;> rfl
    · cases t <;> rfl

private theorem end_port (c d : Routine) (s : SetupSeed) (key : MatrixInput) (rs : Records)
    (fresh : List Stream) (xs : List UInt8) :
    let b := requestProgram c d
    let dst := exitState (linked c d).program (serviceStacks c d key rs fresh xs) (List.ofFn s).reverse
    dst.stk b.io = xs ∧ Function.update dst.stk b.io [] = saved c d s key rs fresh := by
  constructor
  · rfl
  · funext j
    rcases j with (k|(k|f))|t
    · rfl
    · rfl
    · fin_cases f <;> rfl
    · cases t <;> rfl

theorem query {c d : Routine} {s key req w rs fresh n} (l : L) (v : V)
    (st : ∀ k : Stack K, List (Alphabet k)) (yields : p.op l = none)
    (address : KeyOracleDriver.readAddress (st (.inl p.io)) = some req.address)
    (step : Step c d s key req w rs fresh n) :
    Runs (machine p (requestProgram c d) servedFlag)
      (config p c d s key req.records req.fresh ⟨some l,v,st⟩)
      (config p c d s key rs fresh (KeyOracleDriver.after p ⟨some l,v,st⟩ l w)) (n+5) := by
  have h := seeded_resume p l v st yields step
  unfold Resumed at h
  dsimp only at h
  erw [shared_port p (requestProgram c d) st,shared_port p (requestProgram c d) st] at h
  have src := start_port c d s key req.records req.fresh (List.ofFn req.address)
  have dst := end_port c d s key rs fresh (KeyOracleRawMachine.serialize w)
  erw [src.1,src.2,dst.1,dst.2,← (address_iff ..).mp address,Function.update_eq_self] at h
  unfold config KeyOracleDriver.after
  erw [solver_config p,solver_config p]
  exact h

def Finishes (c d : Routine) (s : SetupSeed) (key : MatrixInput) (rs : Records) (fresh : List Stream)
    (cfg : KeyOracleDriver.Config K L V) (last : Records) (unused : List Stream) (bits : List Bool) (t : ℕ) : Prop :=
  ∃ v : V, ∃ st : ∀ k : Stack K, List (Alphabet k), st (.inr .result) = bits ∧
    Runs (machine p (requestProgram c d) servedFlag) (config p c d s key rs fresh cfg)
      ⟨none,.inl v,activeStacks st (saved c d s key last unused)⟩ t

private theorem invalid_request (c d : Routine) (s : SetupSeed) (key : MatrixInput) (rs : Records) (fresh : List Stream)
    (l : L) (v : V) (st : ∀ k : Stack K, List (Alphabet k)) (yields : p.op l = none)
    (invalid : KeyOracleDriver.readAddress (st (.inl p.io)) = none) :
    ∃ out, Runs (machine p (requestProgram c d) servedFlag)
      (config p c d s key rs fresh ⟨some l,v,st⟩) ⟨none,.inr (.inr none),out⟩ 4 := by
  let inner := (linked c d).program
  let rev := (List.ofFn s).reverse
  let base := serviceStacks c d key rs fresh []
  let xs := st (.inl p.io)
  let b := requestProgram c d
  obtain ⟨⟨endLabel,endReg,out⟩,step,halt,flag⟩ := KeyOracleRequest.malformed inner base xs rev invalid
  change endLabel = none at halt
  change endReg = .inr none at flag
  subst endLabel; subst endReg
  let src := entry inner 85 32 base xs rev
  have routed := dispatch p b servedFlag l v st src.stk out (.inr none) 1 yields (runs_step step)
  change Runs (machine p b servedFlag) ⟨some (.inl l),.inl v,combinedStacks p b st src.stk⟩
      ⟨none,.inr (.inr none),combinedStacks p b st out⟩ 4 at routed
  refine ⟨combinedStacks p b st out,?_⟩
  have port := start_port c d s key rs fresh xs
  erw [shared_port p b st src.stk,port.1,port.2] at routed
  unfold xs at routed
  rw [Function.update_eq_self] at routed
  unfold config
  erw [solver_config p]
  exact routed

def stopCost : KeyOracleDriver.Stop → ℕ
  | .returned _ => 1
  | .malformed => 4
  | .exhausted => 0

def StateAt (c d : Routine) (s : SetupSeed) (key : MatrixInput) (rs : Records) (fresh : List Stream)
    (final : (machine p (requestProgram c d) servedFlag).Cfg) : KeyOracleDriver.Stop → Prop
  | .returned bits => ∃ v : V, ∃ st : ∀ k : Stack K, List (Alphabet k), st (.inr .result) = bits ∧
      final = ⟨none,.inl v,activeStacks st (saved c d s key rs fresh)⟩
  | .malformed => final.l = none ∧ final.var = .inr (.inr none)
  | .exhausted => ∃ (l : L) (v : V) (st : ∀ k : Stack K, List (Alphabet k)),
      final = config p c d s key rs fresh ⟨some l,v,st⟩

theorem observe {c d : Routine} {s key rs fresh last unused log t} {result : KeyOracleDriver.Report}
    (fuel : ℕ) (cfg : KeyOracleDriver.Config K L V) (used : ℕ)
    (path : Calls c d s key rs fresh (KeyOracleDriver.run p fuel cfg used) result last unused log t) :
    ∃ n final, Runs (machine p (requestProgram c d) servedFlag) (config p c d s key rs fresh cfg) final n ∧
      StateAt p c d s key last unused final result.stop ∧ n+used = result.steps + t + 5*log.length + stopCost result.stop := by
  have halt (v : V) (st : ∀ k : Stack K, List (Alphabet k)) (rs : Records) (fresh : List Stream) :
      Finishes p c d s key rs fresh ⟨none,v,st⟩ rs fresh (st (.inr .result)) 1 := by
    refine ⟨v,st,rfl,runs_step ?_⟩
    unfold config
    erw [solver_config p]
    rfl
  induction fuel generalizing cfg used rs fresh last unused log t result with
  | zero =>
    obtain ⟨l,v,st⟩ := cfg
    cases l with
    | none =>
      rw [KeyOracleDriver.run] at path
      cases path
      obtain ⟨v',st',out,run⟩ := halt v st _ _
      exact ⟨1,_,run,⟨v',st',out,rfl⟩,by simp [stopCost]; omega⟩
    | some l =>
      rw [KeyOracleDriver.run] at path
      cases path
      exact ⟨0,_,rfl,⟨l,v,st,rfl⟩,by simp [stopCost]⟩
  | succ fuel ih =>
    obtain ⟨l,v,st⟩ := cfg
    cases l with
    | none =>
      rw [KeyOracleDriver.run] at path
      cases path
      obtain ⟨v',st',out,run⟩ := halt v st _ _
      exact ⟨1,_,run,⟨v',st',out,rfl⟩,by simp [stopCost]; omega⟩
    | some l =>
      rw [KeyOracleDriver.run] at path
      dsimp only at path
      cases op : p.op l with
      | some stmt =>
        simp only [op] at path
        obtain ⟨n,final,tail,state,count⟩ := ih _ _ path
        exact ⟨1+n,final,runs_join (runs_step (ordinary_step p _ _ _ l v st stmt op)) tail,state,by omega⟩
      | none =>
        simp only [op] at path
        cases addr : KeyOracleDriver.readAddress (st (.inl p.io)) with
        | none =>
          simp only [addr] at path
          cases path
          obtain ⟨out,run⟩ := invalid_request p _ _ _ _ _ _ l v st op addr
          exact ⟨4,_,run,⟨rfl,rfl⟩,by simp [stopCost]; omega⟩
        | some x =>
          simp only [addr] at path
          cases path with
          | read step more =>
            obtain ⟨n,final,tail,state,count⟩ := ih _ _ more
            exact ⟨_,final,runs_join (query p l v st op addr step) tail,state,by simp only [List.length_cons]; omega⟩

private theorem returned {c d : Routine} {s key rs fresh last unused log t} {result : KeyOracleDriver.Report}
    (fuel : ℕ) (cfg : KeyOracleDriver.Config K L V) (used : ℕ) (bits : List Bool)
    (path : Calls c d s key rs fresh (KeyOracleDriver.run p fuel cfg used) result last unused log t)
    (done_ : result.stop = .returned bits) :
    ∃ n, Finishes p c d s key rs fresh cfg last unused bits n ∧
      n+used = result.steps + t + 5*log.length + 1 := by
  obtain ⟨n,final,run,state,count⟩ := observe p fuel cfg used path
  rw [done_] at state count
  obtain ⟨v,st,out,rfl⟩ := state
  exact ⟨n,⟨v,st,out,run⟩,count⟩

def ReturnsOnTape (c d : Routine) : Prop :=
    ∀ (budget : ℕ → ℕ) (q : ℕ)
      (tape : ModuleSISCoins.Bits (256+(budget 256+q*5376))) key fuel,
      let coins := ModuleSISCoins.decode budget q tape
      let cfg := KeyOracleDriver.start p (KeyOracleSetupTape.solverInput coins)
      let game := KeyOracleDriver.run p fuel cfg 0
      let result := KeyOracleTape.tapeRun coins.1 (entries key) game coins.2.2
      ∀ bits, result.stop = .returned bits →
        ∃ last unused log t, Finishes p c d coins.1 key [] (List.ofFn coins.2.2) cfg last unused bits t ∧
          result.steps + log.length ≤ fuel ∧
          t ≤ result.steps + (log.map (transitions coins.1)).sum + 5*log.length + 1 ∧
          ∃ serviceTime, Calls c d coins.1 key [] (List.ofFn coins.2.2) game result last unused log serviceTime

theorem decoded_costed : ∃ c d : Routine, controlSize (linked c d).machine ≤ 2317240879 ∧ ReturnsOnTape p c d := by
  obtain ⟨c,d,control,go⟩ := KeyOracleDriver.decoded p
  refine ⟨c,d,control,fun budget q tape key fuel bits done_ => ?_⟩
  obtain ⟨last,unused,log,t,path,localCost,serviceCost⟩ := go budget q tape key fuel
  obtain ⟨n,physical,count⟩ := returned p fuel _ 0 bits path done_
  exact ⟨last,unused,log,n,physical,localCost,by omega,t,path⟩

theorem decoded : ∃ c d : Routine, ReturnsOnTape p c d := by
  obtain ⟨c,d,_,go⟩ := decoded_costed p
  exact ⟨c,d,go⟩

end ProtogaLattice.Exec.IVC.LaneCost.KeyOracleExecution
