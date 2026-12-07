import ProtogaLattice.Proofs.IVC.Verifier.Key.Oracle.SeedSetup
import ProtogaLattice.Proofs.IVC.Verifier.Key.Oracle.Execution
import ProtogaLattice.Implementation.Machines.Bytecode.StackRouting

/-! # Running the programmed Module-SIS solver from its canonical input -/

namespace ProtogaLattice.Exec.IVC.LaneCost.KeyOracleCanonical

open Turing Protocols.IVC BytePipeline AdaptiveFoldGame BitByteCall IdealDR011
open KeyOracleLinkedReply KeyOracleRequest KeyOracleResume ModuleSISExperiment
open BlockMap (Runs runs_step runs_join)
attribute [local instance] Routine.kDec Routine.kFin Routine.lFin Routine.vFin

variable {K L V : Type} [DecidableEq K] [Fintype K] [Fintype L] [Fintype V]
  (p : KeyOracleDriver.Program K L V) (c d : Routine)

private abbrev prep (n : ℕ) := KeyOracleSeedSetup.machine (K := c.K) d.program n
private abbrev exec := KeyOracleResume.machine p (requestProgram c d) servedFlag
private abbrev S := KeyOracleJointSetup.Slots c.K d.K
private abbrev X := Stack (K ⊕ KeyOracleRequest.Slot (ByteReplyCall.Slot c.K d.K))
private abbrev Phys := S c d ⊕ X (K := K) c d
private abbrev Sym : Phys (K := K) c d → Type := Sum.elim KeyOracleJointSetup.Sym Alphabet

private abbrev cache : S c d := .inr (.inl false)
private abbrev matrix : S c d := .inl (.inl (.inr (.inl d.program.io)))
private abbrev seed : S c d := .inr (.inl true)
private abbrev result : S c d := .inl (.inr .result)

private def route : X (K := K) c d → Phys (K := K) c d
  | .inl (.inr (.inl (.inl i))) => if i = c.program.io then .inl (cache c d) else .inr (.inl (.inr (.inl (.inl i))))
  | .inl (.inr (.inl (.inr (.inl i)))) => if i = d.program.io then .inl (matrix c d) else .inr (.inl (.inr (.inl (.inr (.inl i)))))
  | .inl (.inr (.inr false)) => .inl (seed c d)
  | .inr .result => .inl (result c d)
  | i => .inr i

private def unroute : Phys (K := K) c d → Option (X (K := K) c d)
  | .inr i => some i
  | .inl (.inr (.inl false)) => some (.inl (.inr (.inl (.inl c.program.io))))
  | .inl (.inl (.inl (.inr (.inl i)))) => some (.inl (.inr (.inl (.inr (.inl i)))))
  | .inl (.inr (.inl true)) => some (.inl (.inr (.inr false)))
  | .inl (.inl (.inr .result)) => some (.inr .result)
  | _ => none

omit [Fintype K] [DecidableEq K] in
private theorem injective : Function.Injective (route (K := K) c d) := by
  have inverse (i : X (K := K) c d) : unroute c d (route c d i) = some i := by
    rcases i with (k|((j|(j|f))|t))|port
    · rfl
    · by_cases h : j = c.program.io <;> simp [route,unroute,h]
    · by_cases h : j = d.program.io <;> simp [route,unroute,h]
    · rfl
    · cases t <;> rfl
    · cases port <;> rfl
  intro i j eqn
  exact Option.some.inj ((inverse i).symm.trans ((congrArg (unroute c d) eqn).trans (inverse j)))

omit [Fintype K] [DecidableEq K] in
private theorem symbols : Alphabet = Sym (K := K) c d ∘ route c d := by
  funext i
  rcases i with (k|((j|(j|f))|t))|port
  · rfl
  · by_cases h : j = c.program.io <;> simp [route,h,Sym,Alphabet,KeyOracleJointSetup.Sym]
  · by_cases h : j = d.program.io <;> simp [route,h,Sym,Alphabet,KeyOracleJointSetup.Sym]
  · rfl
  · cases t <;> rfl
  · cases port <;> rfl

private local instance : DecidableEq (S c d) := (prep c d 0).kDecidableEq
private local instance : Fintype (S c d) := (prep c d 0).kFin
private local instance : DecidableEq (X (K := K) c d) := inferInstanceAs (DecidableEq (Stack (K ⊕ KeyOracleRequest.Slot (ByteReplyCall.Slot c.K d.K))))
private local instance : Fintype (X (K := K) c d) := inferInstanceAs (Fintype (Stack (K ⊕ KeyOracleRequest.Slot (ByteReplyCall.Slot c.K d.K))))
private local instance : Fintype (prep c d 0).Λ := (prep c d 0).ΛFin
private local instance : Fintype (prep c d 0).σ := (prep c d 0).σFin
private local instance : Fintype (exec p c d).Λ := (exec p c d).ΛFin
private local instance : Fintype (exec p c d).σ := (exec p c d).σFin

private abbrev Lab := (prep c d 0).Λ ⊕ (exec p c d).Λ ⊕ Bool
private abbrev Reg := (prep c d 0).σ ⊕ (exec p c d).σ

private def left : TypedSubroutine.Call (S c d) (Sym (K := K) c d) (prep c d 0).Λ (prep c d 0).σ (Lab p c d) (Reg p c d) where
  stack := .inl
  label := .inl
  state := .inl
  localState := Sum.elim id (fun _ => (prep c d 0).initialState)
  resume := .inr (.inr false)
  local_state _ := rfl

private def right : TypedSubroutine.Call (X (K := K) c d) (Sym (K := K) c d) (exec p c d).Λ (exec p c d).σ (Lab p c d) (Reg p c d) where
  stack := route c d
  label l := .inr (.inl l)
  state := .inr
  localState := Sum.elim (fun _ => (exec p c d).initialState) id
  resume := .inr (.inr true)
  local_state _ := rfl

def machine (n : ℕ) : FinTM2 where
  K := Phys (K := K) c d
  kDecidableEq := inferInstanceAs (DecidableEq (S c d ⊕ X (K := K) c d))
  kFin := inferInstanceAs (Fintype (S c d ⊕ X (K := K) c d))
  k₀ := .inl (prep c d n).k₀
  k₁ := .inl (result c d)
  Γ := Sym c d
  Γk₀Fin := inferInstanceAs (Fintype (Option Bool))
  Λ := Lab p c d
  main := .inl (prep c d n).main
  σ := Reg p c d
  initialState := .inl (prep c d n).initialState
  m
    | .inl l => (left p c d).code ((prep c d n).m l)
    | .inr (.inl l) => (right p c d).code (cast (congrArg (fun a => TM2.Stmt a _ _) (symbols (K := K) c d)) ((exec p c d).m l))
    | .inr (.inr false) => .load (fun _ => .inr (exec p c d).initialState) (.goto fun _ => .inr (.inl (exec p c d).main))
    | .inr (.inr true) => .halt

open TypedSubroutine (nodes_eq nodes_cast)

theorem control (n : ℕ) :
    controlSize (machine p c d n) = controlSize (prep c d n) + controlSize (exec p c d) + 5 := by
  let tm := machine p c d n
  let a := prep c d n
  let b := exec p c d
  let _ : Fintype a.Λ := a.ΛFin
  let _ : Fintype b.Λ := b.ΛFin
  let _ : Fintype a.σ := a.σFin
  let _ : Fintype b.σ := b.σFin
  let _ : Fintype a.K := a.kFin
  let _ : Fintype b.K := b.kFin
  let size (l : Lab p c d) := statementSize tm (tm.m l)
  have setup (l : a.Λ) : size (.inl l) = statementSize a (a.m l) :=
    (nodes_eq tm _).trans (((left p c d).nodes_code _).trans (nodes_eq a _).symm)
  have run (l : b.Λ) : size (.inr (.inl l)) = statementSize b (b.m l) :=
    (nodes_eq tm _).trans (((right p c d).nodes_code _).trans
      ((nodes_cast (symbols c d) (b.m l)).trans (nodes_eq b _).symm))
  have codeSize : (∑ l, size l) = (∑ l : a.Λ, statementSize a (a.m l)) +
      (∑ l : b.Λ, statementSize b (b.m l)) + 3 := by
    rw [Fintype.sum_sum_type,Fintype.sum_sum_type (fun x => size (.inr x)),
      Fintype.sum_bool (fun x => size (.inr (.inr x)))]
    have leftSum := Finset.sum_congr (s₁ := Finset.univ) rfl (fun l _ => setup l)
    have rightSum := Finset.sum_congr (s₁ := Finset.univ) rfl (fun l _ => run l)
    change (∑ l : a.Λ, size (.inl l)) + ((∑ l : b.Λ, size (.inr (.inl l))) + 3) = _
    rw [leftSum,rightSum,Nat.add_assoc]
  unfold controlSize
  change Nat.card (a.σ ⊕ b.σ) + Nat.card (a.Λ ⊕ b.Λ ⊕ Bool) + Nat.card (Phys (K := K) c d) +
    (∑ k : Phys (K := K) c d, Nat.card (Sym c d k)) + (∑ l, size l) = _
  rw [codeSize,Fintype.sum_sum_type (fun k : Phys (K := K) c d => Nat.card (Sym c d k))]
  change Nat.card (a.σ ⊕ b.σ) + Nat.card (a.Λ ⊕ b.Λ ⊕ Bool) + Nat.card (a.K ⊕ b.K) +
    ((∑ i : a.K, Nat.card (a.Γ i)) + ∑ i : b.K, Nat.card (b.Γ i)) +
    ((∑ l : a.Λ, statementSize a (a.m l)) + (∑ l : b.Λ, statementSize b (b.m l)) + 3) =
    (Nat.card a.σ + Nat.card a.Λ + Nat.card a.K + (∑ i : a.K, Nat.card (a.Γ i)) + ∑ l : a.Λ, statementSize a (a.m l)) +
    (Nat.card b.σ + Nat.card b.Λ + Nat.card b.K + (∑ i : b.K, Nat.card (b.Γ i)) + ∑ l : b.Λ, statementSize b (b.m l)) + 5
  rw [Nat.card_sum (α := a.σ) (β := b.σ),Nat.card_sum (α := a.Λ) (β := b.Λ ⊕ Bool),
    Nat.card_sum (α := b.Λ) (β := Bool),Nat.card_sum (α := a.K) (β := b.K),
    show Nat.card Bool = 2 by rw [Nat.card_eq_fintype_card]; decide]
  omega

noncomputable def controlBound (n : ℕ) := solverControl p +
  Fintype.card L * Fintype.card V * 2317242423 + 4*n + 2317246325

theorem control_bound (n : ℕ) (service : controlSize (linked c d).machine ≤ 2317240879) :
    controlSize (machine p c d n) ≤ controlBound p n := by
  have slots : 257*Fintype.card (ByteReplyCall.Slot c.K d.K) ≤ 2317240879 := by
    change controlSize (linked c d).program.tm ≤ _ at service
    rw [program_control] at service
    change _ + _ + 257*Fintype.card (ByteReplyCall.Slot c.K d.K) + _ ≤ _ at service
    omega
  have request : controlSize (requestProgram c d).tm + 8 ≤ 2317242423 := by
    change controlSize (KeyOracleRequest.program (linked c d).program 85 32).tm + 8 ≤ _
    rw [KeyOracleRequest.control]
    change controlSize (linked c d).program.tm ≤ _ at service
    omega
  have run := KeyOracleResume.control_bound p (requestProgram c d) servedFlag
  have work := Nat.mul_le_mul_left (Fintype.card L * Fintype.card V) request
  rw [control,KeyOracleSeedSetup.control]
  unfold controlBound
  change controlSize (exec p c d) ≤ _ at run
  omega

private def leftMem : (left p c d).Memory where
  extend st := fun j => match j with
    | .inl i => st i
    | .inr _ => []
  stack_eq _ _ := rfl
  update_eq := by
    intro st k w; funext j; rcases j with j|j
    · by_cases h : j=k
      · subst j; simp [Function.update,left]; rfl
      · simp [Function.update,left,h]; rfl
    · rfl

private noncomputable def rightMem := (right p c d).emptyMemory (injective c d)

private abbrev prepared (n : ℕ) (s : SetupSeed) (key : MatrixInput) (coins : List Bool) (fresh : List Stream) :=
  KeyOracleSeedSetup.ready c.program d.program n key (List.ofFn s) coins fresh

private abbrev initialExec (s : SetupSeed) (key : MatrixInput) (coins : List Bool) (fresh : List Stream) :=
  KeyOracleExecution.config p c d s key [] fresh (KeyOracleDriver.start p (seedBits (List.ofFn s) ++ coins))

private theorem initial_exec (s : SetupSeed) (key : MatrixInput) (coins : List Bool) (fresh : List Stream) :
    initialExec p c d s key coins fresh =
      ⟨some (exec p c d).main,(exec p c d).initialState,
        activeStacks (extend (K := K) (fun _ => []) [] [] (seedBits (List.ofFn s)++coins))
          (KeyOracleExecution.saved c d s key [] fresh)⟩ :=
  solver_config p _ _ _ _ _ _

private theorem layout (n : ℕ) (s : SetupSeed) (key : MatrixInput) (coins : List Bool) (fresh : List Stream) :
    (leftMem p c d).extend (prepared c d n s key coins fresh).stk =
      ((right p c d).config (rightMem p c d)
        ((right p c d).reindex (symbols c d) (initialExec p c d s key coins fresh))).stk := by
  let old := prepared c d n s key coins fresh
  let next := initialExec p c d s key coins fresh
  let r := right p c d
  let physical := (leftMem p c d).extend old.stk
  funext j
  by_cases hit : ∃ i, route c d i = j
  · obtain ⟨i,rfl⟩ := hit
    have aligned : HEq (physical (route c d i)) (next.stk i) := by
      dsimp only [next]
      rw [initial_exec]
      have atIndex {i j : Phys (K := K) c d} (e : i=j) : HEq (physical i) (physical j) := by cases e; rfl
      rcases i with (k|((j|(j|f))|t))|port
      · rfl
      · by_cases h : j = c.program.io
        · subst j
          apply (atIndex (j := .inl (cache c d)) (by simp [route])).trans
          change HEq (KeyOracleCacheRead.state [] fresh) (if c.program.io = c.program.io then _ else [])
          simp
        · apply (atIndex (j := .inr (.inl (.inr (.inl (.inl j))))) (by simp [route,h])).trans
          change HEq ([] : List UInt8) (if j=c.program.io then _ else [])
          simp [h]
      · by_cases h : j = d.program.io
        · subst j
          apply (atIndex (j := .inl (matrix c d)) (by simp [route])).trans
          rfl
        · apply (atIndex (j := .inr (.inl (.inr (.inl (.inr (.inl j)))))) (by simp [route,h])).trans
          change HEq ([] : List UInt8) (if j=d.program.io then _ else [])
          simp [h]
      · fin_cases f <;> rfl
      · cases t <;> rfl
      · cases port <;> rfl
    have h := r.config_on (symbols c d) (rightMem p c d) next i
    exact eq_of_heq (aligned.trans ((h ▸ cast_heq _ _).symm))
  · have missing := (right p c d).emptyMemory_outside (injective c d) ((right p c d).reindex (symbols c d) next).stk j hit
    apply Eq.trans _ missing.symm
    rcases j with j|j
    · rcases j with ((k|(k|f))|port)|(t|port)
      · change (if k = c.program.io then [] else []) = []; simp
      · by_cases h : k = d.program.io
        · subst k
          exact (hit ⟨.inl (.inr (.inl (.inr (.inl d.program.io)))),by simp [route]⟩).elim
        · change (if k = d.program.io then _ else []) = []; rw [ite_eq_right h]
      · fin_cases f <;> rfl
      · cases port with
        | input | scratch => rfl
        | result => exact (hit ⟨.inr .result,rfl⟩).elim
      · cases t with
        | false => exact (hit ⟨.inl (.inr (.inl (.inl c.program.io))),by simp [route]⟩).elim
        | true => exact (hit ⟨.inl (.inr (.inr false)),rfl⟩).elim
      · cases port <;> rfl
    · rfl

open ModuleSISCoins

def Emits (n : ℕ) (input : List (Option Bool)) (bits : List Bool) (t : ℕ) : Prop :=
  let m := machine p c d n
  ∃ final : m.Cfg, Runs m (initList m input) final t ∧ final.l = none ∧ final.stk m.k₁ = bits

private noncomputable def liftState (cfg : (exec p c d).Cfg) :=
  (right p c d).config (rightMem p c d) ((right p c d).reindex (symbols c d) cfg)

private theorem run_prefix (budget : ℕ → ℕ) (q : ℕ) (tape : Bits (256+(budget 256+q*5376))) (key : MatrixInput)
    (final : (exec p c d).Cfg) (t : ℕ)
    (run : let coins := decode budget q tape
      Runs (exec p c d) (initialExec p c d coins.1 key (List.ofFn coins.2.1) (List.ofFn coins.2.2)) final t) :
    let n := 256+budget 256
    let m := machine p c d n
    Runs m (initList m (machineInput (seedBits (KeyOracleMatrixTape.bytes key)) (List.ofFn tape)))
      (liftState p c d final) (41070624780+6050*q+t) := by
  let coins := decode budget q tape
  let n := 256+budget 256
  let input := machineInput (seedBits (KeyOracleMatrixTape.bytes key)) (List.ofFn tape)
  let m := machine p c d n
  let l := left p c d
  let r := right p c d
  let old := prepared c d n coins.1 key (List.ofFn coins.2.1) (List.ofFn coins.2.2)
  let next := initialExec p c d coins.1 key (List.ofFn coins.2.1) (List.ofFn coins.2.2)
  let mid := r.config (rightMem p c d) (r.reindex (symbols c d) next)
  have init := (KeyOracleSeedSetup.decoded c.program d.program budget q tape key).2
  have setup := l.run (leftMem p c d) (prep c d n).m m.m (fun _ => rfl) _ init
  change Runs m (l.config (leftMem p c d) (initList (prep c d n) input)) (l.config (leftMem p c d) old)
    (41070624779+6050*q) at setup
  have start : l.config (leftMem p c d) (initList (prep c d n) input) = initList m input := by
    apply congrArg (TM2.Cfg.mk _ _)
    funext j; rcases j with j|j
    · by_cases e : j=(prep c d n).k₀
      · subst j; rfl
      · simp only [initList,m,machine,l,left,leftMem]
        erw [dite_eq_right e,dite_eq_right (fun he => e (Sum.inl.inj he))]
        rfl
    · rfl
  rw [start] at setup
  have bridge : m.step (l.config (leftMem p c d) old) = some mid := by
    apply congrArg some
    have stk := layout p c d n coins.1 key (List.ofFn coins.2.1) (List.ofFn coins.2.2)
    change (⟨some (r.label (exec p c d).main),r.state (exec p c d).initialState,(leftMem p c d).extend old.stk⟩ : m.Cfg) = mid
    rw [stk]
    dsimp only [mid,next]
    rw [initial_exec p]
    erw [TypedSubroutine.Call.reindex_cfg]
    rfl
  have go := r.run_reindexed (symbols c d) (rightMem p c d) (exec p c d).m m.m (fun _ => rfl) t run
  change Runs m mid (liftState p c d final) t at go
  have steps := runs_join setup (runs_join (runs_step bridge) go)
  simpa only [show 41070624779+6050*q+(1+t) = 41070624780+6050*q+t by omega] using steps

private theorem leave (n : ℕ) (w : (exec p c d).σ) (stk) :
    let final := liftState p c d ⟨none,w,stk⟩
    (machine p c d n).step final = some ⟨none,.inr w,final.stk⟩ := by
  unfold liftState
  erw [TypedSubroutine.Call.reindex_cfg]
  rfl

theorem execute (budget : ℕ → ℕ) (q : ℕ) (tape : Bits (256+(budget 256+q*5376))) (key : MatrixInput)
    (last : KeyOracleByteCache.Records) (unused : List Stream) (bits : List Bool) (t : ℕ)
    (returned : let coins := decode budget q tape
      KeyOracleExecution.Finishes p c d coins.1 key [] (List.ofFn coins.2.2)
        (KeyOracleDriver.start p (KeyOracleSetupTape.solverInput coins)) last unused bits t) :
    Emits p c d (256+budget 256) (machineInput (seedBits (KeyOracleMatrixTape.bytes key)) (List.ofFn tape))
      bits (41070624781+6050*q+t) := by
  let coins := decode budget q tape
  let n := 256+budget 256
  let m := machine p c d n
  obtain ⟨v,st,out,run⟩ := returned
  let halt : (exec p c d).Cfg := ⟨none,.inl v,activeStacks st (KeyOracleExecution.saved c d coins.1 key last unused)⟩
  let finish := liftState p c d halt
  have first := run_prefix p c d budget q tape key halt t run
  have read := (right p c d).config_on (symbols c d) (rightMem p c d) halt (.inr .result)
  change finish.stk m.k₁ = st (.inr .result) at read
  refine ⟨(⟨none,.inr (.inl v),finish.stk⟩ : m.Cfg),?_,rfl,read.trans out⟩
  have run' := runs_join first (runs_step (leave p c d n (.inl v) halt.stk))
  convert run' using 1; omega

def finalCharge : KeyOracleDriver.Stop → ℕ
  | .returned _ => 2
  | .malformed => 5
  | .exhausted => 0

def Observed (n : ℕ) (cfg : (machine p c d n).Cfg) : KeyOracleDriver.Stop → Prop
  | .returned bits => cfg.l = none ∧ cfg.stk (machine p c d n).k₁ = bits ∧ ∃ v : V, cfg.var = .inr (.inl v)
  | .malformed => cfg.l = none ∧ cfg.var = .inr (.inr (.inr none))
  | .exhausted => ∃ (l : L) (v : V), cfg.l = some (.inr (.inl (.inl l))) ∧ cfg.var = .inr (.inl v)

private theorem observations (budget : ℕ → ℕ) (q : ℕ) (tape : Bits (256+(budget 256+q*5376))) (key : MatrixInput)
    (fuel : ℕ) {last unused log serviceTime result}
    (trace : let coins := decode budget q tape
      let game := KeyOracleDriver.run p fuel (KeyOracleDriver.start p (KeyOracleSetupTape.solverInput coins)) 0
      Calls c d coins.1 key [] (List.ofFn coins.2.2) game result last unused log serviceTime) :
    let m := machine p c d (256+budget 256)
    let input := machineInput (seedBits (KeyOracleMatrixTape.bytes key)) (List.ofFn tape)
    ∃ final, Runs m (initList m input) final
      (41070624780+6050*q+result.steps+serviceTime+5*log.length+finalCharge result.stop) ∧
      Observed p c d (256+budget 256) final result.stop := by
  let coins := decode budget q tape
  let n := 256+budget 256
  let m := machine p c d n
  obtain ⟨t,final,run,state,count⟩ := KeyOracleExecution.observe p fuel _ 0 trace
  have first := run_prefix p c d budget q tape key final t run
  cases outcome : result.stop with
  | returned bits =>
    rw [outcome] at state count
    obtain ⟨v,st,output,rfl⟩ := state
    have lastStep := leave p c d n (.inl v) (activeStacks st (KeyOracleExecution.saved c d coins.1 key last unused))
    have path := runs_join first (runs_step lastStep)
    have read := (right p c d).config_on (symbols c d) (rightMem p c d)
      (⟨none,.inl v,activeStacks st (KeyOracleExecution.saved c d coins.1 key last unused)⟩ : (exec p c d).Cfg) (.inr .result)
    let raw : (exec p c d).Cfg := ⟨none,.inl v,activeStacks st (KeyOracleExecution.saved c d coins.1 key last unused)⟩
    change (liftState p c d raw).stk m.k₁ = st (.inr .result) at read
    refine ⟨(⟨none,.inr (.inl v),(liftState p c d raw).stk⟩ : m.Cfg),?_,rfl,read.trans output,v,rfl⟩
    simp only [KeyOracleExecution.stopCost,Nat.add_zero] at count
    simpa only [finalCharge,show 41070624780+6050*q+t+1 =
      41070624780+6050*q+result.steps+serviceTime+5*log.length+2 by omega] using path
  | malformed =>
    rw [outcome] at state count
    obtain ⟨l,v,st⟩ := final
    obtain ⟨hl,hv⟩ := state
    change l = none at hl
    change v = .inr (.inr none) at hv
    subst l; subst v
    have path := runs_join first (runs_step (leave p c d n (.inr (.inr none)) st))
    refine ⟨(⟨none,.inr (.inr (.inr none)),(liftState p c d ⟨none,.inr (.inr none),st⟩).stk⟩ : m.Cfg),?_,rfl,rfl⟩
    simp only [KeyOracleExecution.stopCost,Nat.add_zero] at count
    simpa only [finalCharge,show 41070624780+6050*q+t+1 =
      41070624780+6050*q+result.steps+serviceTime+5*log.length+5 by omega] using path
  | exhausted =>
    rw [outcome] at state count
    obtain ⟨l,v,st,rfl⟩ := state
    refine ⟨liftState p c d (KeyOracleExecution.config p c d coins.1 key last unused ⟨some l,v,st⟩),?_,l,v,?_⟩
    · simp only [KeyOracleExecution.stopCost,Nat.add_zero] at count
      simpa only [finalCharge,Nat.add_zero,show 41070624780+6050*q+t =
        41070624780+6050*q+result.steps+serviceTime+5*log.length by omega] using first
    · unfold liftState KeyOracleExecution.config
      erw [solver_config p,TypedSubroutine.Call.reindex_cfg]
      exact ⟨rfl,rfl⟩

def reportBound (q fuel : ℕ) := 41070624785 + 6050*q + fuel*(requestBound q + 5)

theorem bounded_outcomes :
    ∃ c d : Routine, (∀ n, controlSize (machine p c d n) ≤ controlBound p n) ∧
      ∀ (budget : ℕ → ℕ) (q : ℕ) (tape : Bits (256+(budget 256+q*5376))) key fuel,
        let n := 256+budget 256
        let coins := decode budget q tape
        let m := machine p c d n
        let input := machineInput (seedBits (KeyOracleMatrixTape.bytes key)) (List.ofFn tape)
        let game := KeyOracleDriver.run p fuel (KeyOracleDriver.start p (KeyOracleSetupTape.solverInput coins)) 0
        let report := KeyOracleTape.tapeRun coins.1 (entries key) game coins.2.2
        ∃ t ≤ reportBound q fuel, ∃ final, Runs m (initList m input) final t ∧ Observed p c d n final report.stop := by
  obtain ⟨c,d,size,go⟩ := adaptive_with_capacity
  refine ⟨c,d,fun n => control_bound p c d n size,?_⟩
  intro budget q tape key fuel n coins m input game report
  obtain ⟨v,last,unused,log,service,trace,model,_,cap⟩ := go coins.1 key [] (List.ofFn coins.2.2) game
  obtain rfl : report = v := congrArg Prod.fst model
  have localCost := KeyOracleDriver.charged p fuel _ 0 trace
  simp only [Nat.zero_add] at localCost
  have calls : log.length ≤ fuel := by omega
  simp only [List.length_nil,List.length_ofFn,Nat.zero_add] at cap
  have serviceCost := cap.trans (Nat.mul_le_mul_right (requestBound q) calls)
  have tail : finalCharge report.stop ≤ 5 := by cases report.stop <;> simp [finalCharge]
  obtain ⟨final,path,observed⟩ := observations p c d budget q tape key fuel trace
  refine ⟨_,?_,final,path,observed⟩
  unfold reportBound
  rw [Nat.mul_add]
  omega

theorem decoded_outcomes :
    ∃ c d : Routine, (∀ n, controlSize (machine p c d n) ≤ controlBound p n) ∧
      ∀ (budget : ℕ → ℕ) (q : ℕ) (tape : Bits (256+(budget 256+q*5376))) key fuel,
        let n := 256+budget 256
        let coins := decode budget q tape
        let m := machine p c d n
        let input := machineInput (seedBits (KeyOracleMatrixTape.bytes key)) (List.ofFn tape)
        let game := KeyOracleDriver.run p fuel (KeyOracleDriver.start p (KeyOracleSetupTape.solverInput coins)) 0
        let report := KeyOracleTape.tapeRun coins.1 (entries key) game coins.2.2
        ∃ last unused log serviceTime final,
          Calls c d coins.1 key [] (List.ofFn coins.2.2) game report last unused log serviceTime ∧
          Runs m (initList m input) final
            (41070624780+6050*q+report.steps+serviceTime+5*log.length+finalCharge report.stop) ∧
          Observed p c d n final report.stop ∧ report.steps + log.length ≤ fuel ∧
          serviceTime ≤ (log.map (transitions coins.1)).sum := by
  obtain ⟨c,d,control_,go⟩ := KeyOracleDriver.decoded p
  refine ⟨c,d,fun n => control_bound p c d n control_,fun budget q tape key fuel => ?_⟩
  obtain ⟨last,unused,log,t,trace,localCost,cost⟩ := go budget q tape key fuel
  obtain ⟨final,path,actual⟩ := observations p c d budget q tape key fuel trace
  exact ⟨last,unused,log,t,final,trace,path,actual,localCost,cost⟩

def ReturnsFromInput : Prop :=
    ∀ (budget : ℕ → ℕ) (q : ℕ) (tape : Bits (256+(budget 256+q*5376))) key fuel,
      let coins := decode budget q tape
      let game := KeyOracleDriver.run p fuel (KeyOracleDriver.start p (KeyOracleSetupTape.solverInput coins)) 0
      let report := KeyOracleTape.tapeRun coins.1 (entries key) game coins.2.2
      ∀ bits, report.stop = .returned bits → ∃ last unused log serviceTime t,
        Calls c d coins.1 key [] (List.ofFn coins.2.2) game report last unused log serviceTime ∧
        Emits p c d (256+budget 256) (machineInput (seedBits (KeyOracleMatrixTape.bytes key)) (List.ofFn tape)) bits t ∧
        report.steps + log.length ≤ fuel ∧
        t ≤ 41070624782 + 6050*q + report.steps + (log.map (transitions coins.1)).sum + 5*log.length

theorem decoded_costed : ∃ c d : Routine, (∀ n, controlSize (machine p c d n) ≤ controlBound p n) ∧
    ReturnsFromInput p c d := by
  obtain ⟨c,d,service,go⟩ := KeyOracleExecution.decoded_costed p
  refine ⟨c,d,fun n => control_bound p c d n service,fun budget q tape key fuel bits returned => ?_⟩
  obtain ⟨last,unused,log,t,run,calls,bound,serviceTime,trace⟩ := go budget q tape key fuel bits returned
  exact ⟨last,unused,log,serviceTime,_,trace,execute p c d budget q tape key last unused bits t run,calls,by omega⟩

theorem decoded : ∃ c d : Routine, ReturnsFromInput p c d := by
  obtain ⟨c,d,_,go⟩ := decoded_costed p
  exact ⟨c,d,go⟩

end ProtogaLattice.Exec.IVC.LaneCost.KeyOracleCanonical
