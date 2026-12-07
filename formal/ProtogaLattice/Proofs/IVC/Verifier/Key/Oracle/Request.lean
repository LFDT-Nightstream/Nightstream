import ProtogaLattice.Proofs.IVC.Verifier.Key.Oracle.Driver

/-! # Validating a solver request and calling the persistent reply machine -/

namespace ProtogaLattice.Exec.IVC.LaneCost.KeyOracleRequest

open Turing Protocols.IVC BytePipeline ByteSubroutine
open BlockMap (Runs runs_join runs_step present)
variable {K L V : Type} [DecidableEq K] (p : Program K L V)

abbrev Slot (K : Type) := K ⊕ Bool
abbrev Lab (L : Type) := L ⊕ Bool
private abbrev Op (K L V : Type) := Code (Slot K) (Lab L) (TransferState V)
private abbrev seed : Slot K := .inr false
private abbrev tmp : Slot K := .inr true
private abbrev io := Sum.inl (β := Bool) p.io

private def call : Call K L V (Slot K) (Lab L) (TransferState V) where
  stack := .inl
  localStack := Sum.elim some (fun _ => none)
  local_iff := by intro j k; cases j <;> simp
  label := .inl
  resume := .inr true
  state := .inl
  localState := Sum.elim id (fun _ => p.init)
  local_state _ := rfl

private def prepend : ℕ → Op K L V → Op K L V
  | 0,k => k
  | n+1,k => .pop seed (fun _ x => .inr x) (.push (io p) received (.push tmp received (prepend n k)))

private def reject : Op K L V := .load (fun _ => .inr none) .halt

private def check : ℕ → Op K L V → Op K L V
  | 0,k => .peek (io p) (fun _ x => .inr x) (.branch present reject k)
  | n+1,k => .pop (io p) (fun _ x => .inr x) (.branch present (.push tmp received (check n k)) reject)

private def enter : Op K L V := .load (fun _ => .inl p.init) (.goto fun _ => .inl p.main)

def program (width seedWidth : ℕ) : Program (Slot K) (Lab L) (TransferState V) where
  io := io p
  main := .inr false
  init := .inr none
  code
    | .inl l => (call p).code (p.code l)
    | .inr false => check p width (move tmp (io p) width
        (prepend p seedWidth (move tmp seed seedWidth (enter p))))
    | .inr true => .load (fun _ => .inr (some 1)) .halt

private def memory (base : K → List UInt8) (xs rev scratch : List UInt8) : Slot K → List UInt8
  | .inl k => Function.update base p.io xs k
  | .inr false => rev
  | .inr true => scratch

private theorem putIO (base xs rev scratch w) :
    Function.update (memory p base xs rev scratch) (io p) w = memory p base w rev scratch := by
  funext j; rcases j with j|j
  · by_cases h : j=p.io <;> simp [memory,Function.update,h]
  · cases j <;> rfl

private theorem putSeed (base xs rev scratch w) :
    Function.update (memory p base xs rev scratch) seed w = memory p base xs w scratch := by
  funext j; rcases j with j|j; rfl; cases j <;> rfl
private theorem putTmp (base xs rev scratch w) :
    Function.update (memory p base xs rev scratch) tmp w = memory p base xs rev w := by
  funext j; rcases j with j|j; rfl; cases j <;> rfl

private theorem atIO (base xs rev scratch) : memory p base xs rev scratch (io p) = xs := Function.update_self ..

private theorem seed_run (xs : List UInt8) (base tail addr scratch : _) (v : TransferState V) (k : Op K L V)
    (ignore : ∀ u w st, TM2.stepAux k u st = TM2.stepAux k w st) :
    TM2.stepAux (prepend p xs.length k) v (memory p base addr (xs++tail) scratch) =
      TM2.stepAux k v (memory p base (xs.reverse++addr) tail (xs.reverse++scratch)) := by
  induction xs generalizing addr scratch v with
  | nil => rfl
  | cons x xs ih =>
    simp only [List.length_cons,prepend,TM2.stepAux,putSeed,putIO,putTmp,atIO]
    change TM2.stepAux (prepend p xs.length k) (.inr (some x)) (memory p base (x::addr) (xs++tail) (x::scratch)) = _
    rw [ih,ignore (.inr (some x)) v]
    simp

private theorem valid (xs : List UInt8) (base rev scratch : _) (v : TransferState V) (k : Op K L V) :
    TM2.stepAux (check p xs.length k) v (memory p base xs rev scratch) =
      TM2.stepAux k (.inr none) (memory p base [] rev (xs.reverse++scratch)) := by
  induction xs generalizing scratch v with
  | nil => simp [check,TM2.stepAux,atIO,present]
  | cons x xs ih =>
    simp only [List.length_cons,check,TM2.stepAux,atIO,List.head?_cons,List.tail_cons,present,Sum.elim_inr,
      Option.isSome_some,Bool.cond_true,putIO,putTmp,received,Option.getD_some]
    change TM2.stepAux (check p xs.length k) (.inr (some x)) (memory p base xs rev (x::scratch)) = _
    rw [ih]; simp

private theorem invalid (n : ℕ) (xs : List UInt8) (base rev scratch : _) (v : TransferState V) (k : Op K L V)
    (bad : xs.length ≠ n) :
    (TM2.stepAux (check p n k) v (memory p base xs rev scratch)).l = none ∧
    (TM2.stepAux (check p n k) v (memory p base xs rev scratch)).var = .inr none := by
  induction n generalizing xs scratch v with
  | zero => cases xs with
    | nil => contradiction
    | cons x xs => simp [check,TM2.stepAux,atIO,present,reject]
  | succ n ih => cases xs with
    | nil => simp [check,TM2.stepAux,atIO,present,reject]
    | cons x xs =>
      simp only [check,TM2.stepAux,atIO,present,List.head?_cons,List.tail_cons,Sum.elim_inr,
        Option.isSome_some,Bool.cond_true,putIO,putTmp]
      exact ih xs (x::scratch) (.inr (some x)) (by simpa using bad)

variable [Fintype K] [Fintype L] [Fintype V]

def entry (width seedWidth : ℕ) (base : K → List UInt8) (xs rev : List UInt8) : (program p width seedWidth).tm.Cfg :=
  ⟨some (.inr false),.inr none,memory p base xs rev []⟩

private def saved (rev : List UInt8) : Slot K → List UInt8
  | .inr false => rev
  | _ => []

private theorem header (base : K → List UInt8) (xs rev : List UInt8) :
    (program p xs.length rev.length).tm.step (entry p xs.length rev.length base xs rev) =
      some ((call p).config (saved rev)
        ⟨some p.main,p.init,Function.update base p.io (rev.reverse++xs)⟩) := by
  apply congrArg some
  let finish := move tmp seed rev.length (enter p)
  let copy := prepend p rev.length finish
  change TM2.stepAux (check p xs.length (move tmp (io p) xs.length copy)) _ _ = _
  rw [valid,List.append_nil]
  have popAddr := move_bytes tmp (io p) (by intro h; cases h) xs.reverse [] (memory p base [] rev xs.reverse)
    (by simp [memory]) (.inr none) copy (by cases rev <;> intros <;> rfl)
  rw [List.length_reverse,List.reverse_reverse,putTmp,putIO,atIO,List.append_nil] at popAddr
  have duplicate := seed_run p rev base [] xs [] (.inr none) finish (by cases rev <;> intros <;> rfl)
  simp only [List.append_nil] at duplicate
  rw [popAddr,duplicate]
  have popSeed := move_bytes tmp seed (by intro h; cases h) rev.reverse [] (memory p base (rev.reverse++xs) [] rev.reverse)
      (by simp [memory]) (.inr none) (enter p) (fun _ _ _ => rfl)
  rw [List.length_reverse,List.reverse_reverse,putTmp,putSeed] at popSeed
  rw [show finish = move tmp seed rev.length (enter p) from rfl,popSeed]
  apply congrArg (TM2.Cfg.mk _ _)
  funext j; rcases j with k|k; rfl; cases k <;> simp [memory,Call.memory,call,saved]

private theorem prepend_size (n width seedWidth : ℕ) (k : Op K L V) :
    statementSize (program p width seedWidth).tm (prepend p n k) =
      3*n + statementSize (program p width seedWidth).tm k := by
  induction n with
  | zero => simp [prepend]
  | succ n ih => simp only [prepend,statementSize,ih]; omega

private theorem check_size (n width seedWidth : ℕ) (k : Op K L V) :
    statementSize (program p width seedWidth).tm (check p n k) =
      5*n + 4 + statementSize (program p width seedWidth).tm k := by
  induction n with
  | zero => simp [check,reject,statementSize]; omega
  | succ n ih => simp only [check,statementSize,ih,reject]; omega

theorem control : controlSize (program p 85 32).tm = controlSize p.tm + 1536 := by
  let m := program p 85 32
  have main : statementSize m.tm (m.code (.inr false)) = 761 := by
    change statementSize m.tm (check p 85 _) = _
    erw [check_size p,move_size m,prepend_size p,move_size m]
    rfl
  have localSize (l : L) : statementSize m.tm (m.code (.inl l)) = statementSize p.tm (p.code l) :=
    call_size p m (call p) (p.code l)
  rw [program_control,program_control]
  change Fintype.card (V ⊕ Option UInt8) + Fintype.card (L ⊕ Bool) + 257*Fintype.card (K ⊕ Bool) +
    (∑ l : Lab L, statementSize m.tm (m.code l)) = _
  rw [Fintype.sum_sum_type,Fintype.sum_bool]
  simp only [localSize,Fintype.card_sum,Fintype.card_bool,Fintype.card_option,main]
  have bytes : Fintype.card UInt8 = 256 := by
    simpa using Fintype.card_congr (Equiv.ofBijective UInt8.toFin
      ⟨fun _ _ => UInt8.toFin_inj.mp,fun x => ⟨UInt8.ofFin x,rfl⟩⟩)
  rw [bytes,show statementSize m.tm (m.code (.inr true)) = 2 by rfl]
  omega

def exitState (base : K → List UInt8) (rev : List UInt8) : (program p 85 32).tm.Cfg :=
  ⟨none,.inr (some 1),(call p).memory (saved rev) base⟩

theorem routed {xs rev : List UInt8} (hw : xs.length = 85) (hs : rev.length = 32)
    (base out : K → List UInt8) (v : V) (n : ℕ)
    (run : Runs p.tm ⟨some p.main,p.init,Function.update base p.io (rev.reverse++xs)⟩ ⟨none,v,out⟩ n) :
    Runs (program p 85 32).tm (entry p 85 32 base xs rev) (exitState p out rev) (n+2) := by
  have h := header p base xs rev
  rw [hw,hs] at h
  have sim := (call p).run (saved rev) p.code (program p 85 32).code (fun _ => rfl) n run
  change Runs (program p 85 32).tm ((call p).config (saved rev) _) ((call p).config (saved rev) _) n at sim
  have doneStep : (program p 85 32).tm.step ((call p).config (saved rev) ⟨none,v,out⟩) = some (exitState p out rev) := rfl
  rw [show n+2 = 1+(n+1) by omega]
  exact runs_join (runs_step h) (runs_join sim (runs_step doneStep))

theorem malformed (base : K → List UInt8) (xs rev : List UInt8) (bad : KeyOracleDriver.readAddress xs = none) :
    ∃ endCfg, (program p 85 32).tm.step (entry p 85 32 base xs rev) = some endCfg ∧
      endCfg.l = none ∧ endCfg.var = .inr none := by
  have width : xs.length ≠ 85 := by
    intro w
    unfold KeyOracleDriver.readAddress at bad
    rw [dite_eq_left (by simpa only [SeededKeyEntry.domain_length] using w)] at bad
    contradiction
  exact ⟨_,rfl,invalid p 85 xs base rev [] (.inr none) _ width⟩

open IdealDR011 AdaptiveFoldGame KeyOracleByteCache ModuleSISExperiment KeyOracleLinkedReply KeyOracleGame OracleComp

attribute [local instance] Routine.kDec Routine.kFin Routine.lFin Routine.vFin

def requestProgram (c d : Routine) := program (linked c d).program 85 32

def serviceStacks (c d : Routine) (key : MatrixInput) (rs : Records) (fresh : List Stream) (port : List UInt8) :=
  ByteReplyCall.memory c.program d.program (KeyOracleCacheRead.state rs fresh) (KeyOracleMatrixTape.bytes key) port [] []

def Served (c d : Routine) (s : SetupSeed) (key : MatrixInput) (req : KeyOracleCacheRead.Request)
    (w : Stream) (rs : Records) (fresh : List Stream) (n : ℕ) : Prop :=
  let m := (linked c d).program
  let rev := (List.ofFn s).reverse
  Runs (requestProgram c d).tm
    (entry m 85 32 (serviceStacks c d key req.records req.fresh []) (List.ofFn req.address) rev)
    (exitState m (serviceStacks c d key rs fresh (KeyOracleRawMachine.serialize w)) rev) n

theorem serve {c d : Routine} {s key req w rs fresh n}
    (h : Step c d s key req w rs fresh n) : Served c d s key req w rs fresh (n+2) := by
  let m := (linked c d).program
  apply routed m (KeyOracleRawMachine.length _) (by simp only [List.length_reverse,List.length_ofFn])
    _ _ (.inr none) n
  simp only [List.reverse_reverse]
  have put (bs : List UInt8) : Function.update (serviceStacks c d key req.records req.fresh []) m.io bs =
      serviceStacks c d key req.records req.fresh bs := by
    funext j; rcases j with j | (j | f) <;> try rfl
    fin_cases f <;> rfl
  erw [put (List.ofFn s ++ List.ofFn req.address)]
  exact h

inductive ServiceTrace (c d : Routine) (s : SetupSeed) (key : MatrixInput) {α : Type} :
    Records → List Stream → OracleComp Words α → α → Records → List Stream → List KeyOracleCacheRead.Request → ℕ → Prop
  | pure (rs fresh) (v : α) : ServiceTrace c d s key rs fresh (.pure v) v rs fresh [] 0
  | read {req : KeyOracleCacheRead.Request} {k : Stream → OracleComp Words α} {v w rs fresh last unused log t n}
      (step : Served c d s key req w rs fresh n)
      (rest : ServiceTrace c d s key rs fresh (k w) v last unused log t) :
      ServiceTrace c d s key req.records req.fresh (.queryBind req.address k) v last unused (req::log) (n+t)

theorem trace {α : Type} {c d : Routine} {s key rs fresh} {game : OracleComp Words α} {v last unused log t}
    (h : Calls c d s key rs fresh game v last unused log t) :
    ServiceTrace c d s key rs fresh game v last unused log (t+2*log.length) := by
  induction h with
  | pure => exact .pure _ _ _
  | read step rest ih =>
    convert ServiceTrace.read (serve step) ih using 1; simp only [List.length_cons]; omega

theorem address_iff (xs : List UInt8) (x : OracleInput) :
    KeyOracleDriver.readAddress xs = some x ↔ xs = List.ofFn x := by
  constructor
  · unfold KeyOracleDriver.readAddress
    split
    next h =>
      intro eqn
      cases Option.some.inj eqn
      apply List.ext_getElem (by simpa only [List.length_ofFn] using h)
      intro i hi hj
      rw [List.getElem_ofFn]
    next => simp
  · rintro rfl
    exact KeyOracleDriver.address_roundtrip x

theorem driver {D A S : Type} [DecidableEq D] [Fintype D] [Fintype A] [Fintype S]
    (solver : KeyOracleDriver.Program D A S) :
    ∃ c d : Routine, controlSize (requestProgram c d).tm ≤ 2317242415 ∧
      ∀ (budget : ℕ → ℕ) (q : ℕ) (bits : ModuleSISCoins.Bits (256+(budget 256+q*5376))) key fuel,
        let coins := ModuleSISCoins.decode budget q bits
        let game := KeyOracleDriver.run solver fuel (KeyOracleDriver.start solver (KeyOracleSetupTape.solverInput coins)) 0
        let result := KeyOracleTape.tapeRun coins.1 (entries key) game coins.2.2
        ∃ last unused log t, ServiceTrace c d coins.1 key [] (List.ofFn coins.2.2) game result last unused log t ∧
          result.steps + log.length ≤ fuel ∧ t ≤ (log.map (transitions coins.1)).sum + 2*log.length := by
  obtain ⟨c,d,bound,go⟩ := KeyOracleDriver.decoded solver
  refine ⟨c,d,?_,?_⟩
  · change controlSize (program (linked c d).program 85 32).tm ≤ _
    rw [control]
    exact Nat.add_le_add_right bound 1536
  · intro budget q bits key fuel
    obtain ⟨last,unused,log,t,path,localCost,cost⟩ := go budget q bits key fuel
    exact ⟨last,unused,log,_,trace path,localCost,Nat.add_le_add_right cost _⟩

end ProtogaLattice.Exec.IVC.LaneCost.KeyOracleRequest
