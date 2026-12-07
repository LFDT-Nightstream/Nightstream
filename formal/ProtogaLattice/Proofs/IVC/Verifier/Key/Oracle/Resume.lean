import ProtogaLattice.Proofs.IVC.Verifier.Key.Oracle.Request
import ProtogaLattice.Implementation.Machines.Bytecode.TypedControl

/-! # Returning from a byte oracle to the suspended solver instruction -/

namespace ProtogaLattice.Exec.IVC.LaneCost.KeyOracleResume

open Turing Protocols.IVC BytePipeline AdaptiveFoldGame BitByteCall

variable {K L V J M W : Type} [DecidableEq K] [DecidableEq J]
  [Fintype K] [Fintype L] [Fintype V] [Fintype J] [Fintype M] [Fintype W]
  (p : KeyOracleDriver.Program K L V) (b : Program J M W)

abbrev Label (L V M : Type) := L ⊕ ((L × V × Option M) ⊕ ((L × V) ⊕ Unit))
abbrev Reg (V W : Type) := V ⊕ W
private abbrev Γ := Alphabet (K := K ⊕ J)

private def slot (j : J) : Stack (K ⊕ J) := .inl (if j = b.io then .inl p.io else .inr j)

private def call (l : L) (v : V) :
    TypedSubroutine.Call J (Γ (K := K) (J := J)) M W (Label L V M) (Reg V W) where
  stack := slot p b
  label m := .inr (.inl (l,v,some m))
  resume := .inr (.inr (.inl (l,v)))
  state := .inr
  localState := Sum.elim (fun _ => b.init) id
  local_state _ := rfl

private def solverSlot : Stack K → Stack (K ⊕ J) := Sum.map Sum.inl id

private def solverCall :
    TypedSubroutine.Call (Stack K) (Γ (K := K) (J := J)) L V (Label L V M) (Reg V W) where
  stack := solverSlot
  label := .inl
  resume := .inr (.inr (.inr ()))
  state := .inl
  localState := Sum.elim id (fun _ => p.initial)
  local_state _ := rfl

omit [DecidableEq K] [DecidableEq J] [Fintype K] [Fintype J] in
private theorem alphabet_eq :
    Alphabet (K := K) = Γ (K := K) (J := J) ∘ solverSlot := by
  funext k
  rcases k with k|k
  · rfl
  · cases k <;> rfl

def machine (ok : W → Bool) : FinTM2 where
  K := Stack (K ⊕ J)
  k₀ := .inr .input
  k₁ := .inr .result
  Γ := Γ
  Λ := Label L V M
  main := .inl p.main
  σ := Reg V W
  initialState := .inl p.initial
  m
    | .inl l => match p.op l with
      | some stmt => (solverCall (M := M) (W := W) p).code (cast (congrArg (fun a => TM2.Stmt a L V) (alphabet_eq (K := K) (J := J))) stmt)
      | none => .goto fun r => .inr (.inl (l,r.elim id (fun _ => p.initial),none))
    | .inr (.inl (l,v,none)) => .load (fun _ => .inr b.init) (.goto fun _ => .inr (.inl (l,v,some b.main)))
    | .inr (.inl (l,v,some m)) => (call p b l v).code (b.code m)
    | .inr (.inr (.inl (l,v))) =>
      .branch (Sum.elim (fun _ => false) ok) (.load (fun _ => .inl v) (.goto fun _ => .inl (p.resume l))) .halt
    | .inr (.inr (.inr ())) => .halt

open TypedSubroutine (nodes nodes_eq nodes_cast)

def instructionSize (l : L) : ℕ := (p.op l).elim 1 nodes

noncomputable def solverControl : ℕ :=
  Fintype.card V + Fintype.card L + 257*Fintype.card K + 10 + ∑ l, instructionSize p l

private theorem stack_size (I : Type) [Fintype I] :
    Nat.card (Stack I) + (∑ k : Stack I, Nat.card (Alphabet k)) = 257*Fintype.card I+10 := by
  have ports : (∑ k : Port, Nat.card (Alphabet (K := I) (.inr k))) = 7 := by
    rw [show (Finset.univ : Finset Port) = {.input,.scratch,.result} from rfl]
    simp only [Finset.sum_insert (by decide : Port.input ∉ {Port.scratch,.result}),
      Finset.sum_insert (by decide : Port.scratch ∉ {Port.result}),Finset.sum_singleton]
    change Nat.card (Option Bool) + (Nat.card Bool + Nat.card Bool) = 7
    simp [Nat.card_eq_fintype_card]
  have byte : Nat.card UInt8 = 256 := by
    rw [Nat.card_eq_fintype_card]
    simpa using Fintype.card_congr (Equiv.ofBijective UInt8.toFin
      ⟨fun _ _ => UInt8.toFin_inj.mp,fun x => ⟨UInt8.ofFin x,rfl⟩⟩)
  rw [Fintype.sum_sum_type,ports,Nat.card_sum]
  change Nat.card I + Nat.card Port + ((∑ _ : I, Nat.card UInt8) + 7) = _
  rw [byte,show Nat.card Port = 3 by rw [Nat.card_eq_fintype_card]; decide,Nat.card_eq_fintype_card]
  simp; omega

theorem control (ok : W → Bool) :
    controlSize (machine p b ok) = solverControl p + Fintype.card W + 257*Fintype.card J +
      Fintype.card L * Fintype.card V * (Fintype.card M + (∑ m, statementSize b.tm (b.code m)) + 8) + 2 := by
  let tm := machine p b ok
  let size (l : Label L V M) := statementSize tm (tm.m l)
  have ordinary (l : L) : size (.inl l) = instructionSize p l := by
    change statementSize tm (match p.op l with | some stmt => _ | none => _) = _
    unfold instructionSize
    cases e : p.op l with
    | none => rfl
    | some stmt =>
      erw [nodes_eq tm,TypedSubroutine.Call.nodes_code (solverCall p),nodes_cast (alphabet_eq (K := K) (J := J))]; rfl
  have service (l : L) (v : V) (m : M) : size (.inr (.inl (l,v,some m))) = statementSize b.tm (b.code m) := by
    change statementSize tm ((call p b l v).code (b.code m)) = _
    exact (nodes_eq tm _).trans (((call p b l v).nodes_code _).trans (nodes_eq b.tm _).symm)
  have byCall (l : L) (v : V) : (∑ m : Option M, size (.inr (.inl (l,v,m)))) =
      2 + ∑ m, statementSize b.tm (b.code m) := by
    rw [Fintype.sum_option]; simp only [service]; rfl
  have back (lv : L × V) : size (.inr (.inr (.inl lv))) = 4 := by rcases lv with ⟨l,v⟩; rfl
  have codeSize : (∑ l, size l) = (∑ l, instructionSize p l) +
      Fintype.card L * Fintype.card V * (6 + ∑ m, statementSize b.tm (b.code m)) + 1 := by
    rw [Fintype.sum_sum_type,Fintype.sum_sum_type (fun x => size (.inr x)),
      Fintype.sum_sum_type (fun x => size (.inr (.inr x)))]
    simp only [ordinary,Fintype.sum_prod_type,byCall,back,Fintype.sum_unique,Finset.sum_const,
      Finset.card_univ,nsmul_eq_mul,Nat.cast_id]
    change _ + (_ + (_ + 1)) = _
    rw [Fintype.card_prod]; ring
  unfold controlSize
  change Nat.card (V ⊕ W) + Nat.card (Label L V M) + Nat.card (Stack (K ⊕ J)) +
    (∑ k : Stack (K ⊕ J), Nat.card (Alphabet k)) + (∑ l, size l) = _
  rw [Nat.add_assoc _ (Nat.card (Stack (K ⊕ J))) (∑ k : Stack (K ⊕ J), Nat.card (Alphabet k)),stack_size (K ⊕ J),codeSize]
  simp only [solverControl,Label,Nat.card_eq_fintype_card,Fintype.card_sum,Fintype.card_prod,Fintype.card_option,Fintype.card_unit]
  ring

theorem control_bound (ok : W → Bool) :
    controlSize (machine p b ok) ≤ solverControl p +
      Fintype.card L * Fintype.card V * (controlSize b.tm + 8) + 2 := by
  rw [control,program_control]
  have nonemptyL : Nonempty L := ⟨p.main⟩
  have nonemptyV : Nonempty V := ⟨p.initial⟩
  have positive : 0 < Fintype.card L * Fintype.card V := Nat.mul_pos Fintype.card_pos Fintype.card_pos
  have paid := Nat.le_mul_of_pos_left (Fintype.card W + 257*Fintype.card J) positive
  generalize Fintype.card L * Fintype.card V = copies at paid ⊢
  nlinarith only [paid]

private def solverStacks (saved : J → List UInt8)
    (st : ∀ k : Stack K, List ((Γ (J := J) ∘ solverSlot) k)) :
    ∀ k : Stack (K ⊕ J), List (Alphabet k)
  | .inl (.inl k) => st (.inl k)
  | .inl (.inr j) => saved j
  | .inr .input => st (.inr .input)
  | .inr .scratch => st (.inr .scratch)
  | .inr .result => st (.inr .result)

private def solverMemory (saved : J → List UInt8) :
    (solverCall (J := J) (M := M) (W := W) p).Memory where
  extend := solverStacks saved
  stack_eq := by
    intro st k
    rcases k with k|k
    · rfl
    · cases k <;> rfl
  update_eq := by
    intro st k w
    funext j
    rcases k with k|k <;> rcases j with (j|j)|j
    · by_cases e : j=k
      · subst j; simp [solverCall,solverSlot,solverStacks,Function.update]; rfl
      · simp [solverCall,solverSlot,solverStacks,Function.update,e]; rfl
    · rfl
    · cases j <;> rfl
    · cases k <;> rfl
    · cases k <;> rfl
    · cases k <;> cases j <;> rfl

private def reindex {I : Type} {A B : I → Type} (h : A = B) (cfg : TM2.Cfg A L V) :
    TM2.Cfg B L V := h ▸ cfg

omit [Fintype L] [Fintype V] in
private theorem reindex_step {I : Type} [DecidableEq I] {A B : I → Type} (h : A = B)
    (stmt : TM2.Stmt A L V) (v : V) (st : ∀ i, List (A i)) :
    TM2.stepAux (cast (congrArg (fun a => TM2.Stmt a L V) h) stmt) v
      (cast (congrArg (fun a : I → Type => ∀ i, List (a i)) h) st) =
        reindex h (TM2.stepAux stmt v st) := by cases h; rfl

def solverConfig (ok : W → Bool) (saved : J → List UInt8) (cfg : KeyOracleDriver.Config K L V) :
    (machine p b ok).Cfg :=
  (solverCall p).config (solverMemory p saved) (reindex alphabet_eq cfg)

omit [Fintype L] [Fintype V] in
private theorem reindex_cfg {I : Type} {A B : I → Type} (h : A = B)
    (l : Option L) (v : V) (st : ∀ i, List (A i)) :
    reindex h (⟨l,v,st⟩ : TM2.Cfg A L V) =
      ⟨l,v,cast (congrArg (fun a : I → Type => ∀ i, List (a i)) h) st⟩ := by cases h; rfl

theorem ordinary_step (ok : W → Bool) (saved : J → List UInt8) (l : L) (v : V)
    (st : ∀ k : Stack K, List (Alphabet k)) (stmt) (executes : p.op l = some stmt) :
    (machine p b ok).step (solverConfig p b ok saved ⟨some l,v,st⟩) =
      some (solverConfig p b ok saved (TM2.stepAux stmt v st)) := by
  unfold solverConfig
  erw [reindex_cfg (alphabet_eq (K := K) (J := J)) (some l) v st]
  change some (TM2.stepAux ((machine p b ok).m (.inl l)) (.inl v) _) = _
  rw [show (machine p b ok).m (.inl l) = (solverCall p).code
      (cast (congrArg (fun a => TM2.Stmt a L V) alphabet_eq) stmt) by
    unfold machine; simp only [executes]]
  erw [(solverCall p).step_statement (solverMemory p saved),reindex_step (alphabet_eq (K := K) (J := J)) stmt v st]
  rfl

private theorem cast_stack {I : Type} {A B : I → Type} (h : A = B)
    (st : ∀ i, List (A i)) (i : I) :
    cast (congrArg (fun a : I → Type => ∀ i, List (a i)) h) st i =
      cast (congrArg List (congrFun h i)) (st i) := by cases h; rfl

def activeStacks (st : ∀ k : Stack K, List (Alphabet k)) (saved : J → List UInt8) :=
  extend (Sum.elim (fun k => st (.inl k)) saved) (st (.inr .input)) (st (.inr .scratch)) (st (.inr .result))

theorem solver_config (ok : W → Bool) (saved : J → List UInt8) (l : Option L) (v : V)
    (st : ∀ k : Stack K, List (Alphabet k)) :
    solverConfig p b ok saved ⟨l,v,st⟩ =
      ⟨some (l.elim (.inr (.inr (.inr ()))) .inl),.inl v,activeStacks st saved⟩ := by
  unfold solverConfig
  erw [reindex_cfg (alphabet_eq (K := K) (J := J)) l v st]
  unfold TypedSubroutine.Call.config
  congr 1
  funext k
  rcases k with (k|k)|k
  · apply cast_stack (alphabet_eq (K := K) (J := J))
  · rfl
  · cases k <;> apply cast_stack (alphabet_eq (K := K) (J := J))

private def byteStacks (priv : ∀ k : Stack K, List (Alphabet k)) (mem : J → List UInt8) :
    K ⊕ J → List UInt8
  | .inl k => if k = p.io then mem b.io else priv (.inl k)
  | .inr j => if j = b.io then [] else mem j

def combinedStacks (priv : ∀ k : Stack K, List (Alphabet k)) (mem : J → List UInt8) :=
  extend (byteStacks p b priv mem) (priv (.inr .input)) (priv (.inr .scratch)) (priv (.inr .result))

omit [Fintype J] [Fintype M] [Fintype W] in
theorem shared_port (st : ∀ k : Stack K, List (Alphabet k)) (mem : J → List UInt8) :
    combinedStacks p b st mem =
      activeStacks (Function.update st (.inl p.io) (mem b.io)) (Function.update mem b.io []) := by
  funext k
  rcases k with (k|j)|k
  · by_cases h : k = p.io
    · subst k; simp [combinedStacks,activeStacks,byteStacks,extend]
    · simp [combinedStacks,activeStacks,byteStacks,extend,Function.update,h]
  · by_cases h : j = b.io <;> simp [combinedStacks,activeStacks,byteStacks,extend,Function.update,h]
  · cases k <;> rfl

omit [Fintype K] [Fintype J] in
private theorem update_byte (st : ∀ k : Stack (K ⊕ J), List (Alphabet k)) (a k : K ⊕ J) (w : List UInt8) :
    Function.update st (.inl a) w (.inl k) = if k = a then w else st (.inl k) := by
  by_cases h : k = a
  · subst k; simp
  · rw [Function.update_of_ne (by simpa using h),ite_eq_right h]

omit [Fintype J] [Fintype M] [Fintype W] in
private theorem read_slot (priv : ∀ k : Stack K, List (Alphabet k)) (mem : J → List UInt8) (j : J) :
    byteStacks p b priv mem (if j=b.io then .inl p.io else .inr j) = mem j := by
  by_cases h : j = b.io <;> simp [h,byteStacks]

omit [Fintype J] [Fintype M] [Fintype W] in
private theorem write_slot (priv : ∀ k : Stack K, List (Alphabet k)) (mem : J → List UInt8)
    (j : J) (w : List UInt8) :
    Function.update (combinedStacks p b priv mem) (slot p b j) w =
      combinedStacks p b priv (Function.update mem j w) := by
  funext k
  rcases k with (k|k)|k
  · apply Eq.trans (update_byte (combinedStacks p b priv mem) (if j=b.io then .inl p.io else .inr j) (.inl k) w)
    by_cases h : j=b.io
    · subst j; by_cases e : k=p.io <;> simp [e,combinedStacks,extend,byteStacks,Function.update]
    · by_cases e : k=p.io <;> simp [h,e,combinedStacks,extend,byteStacks,Function.update,Ne.symm h]
  · apply Eq.trans (update_byte (combinedStacks p b priv mem) (if j=b.io then .inl p.io else .inr j) (.inr k) w)
    by_cases h : j=b.io <;> by_cases e : k=b.io <;> by_cases f : k=j <;>
      simp_all [combinedStacks,extend,byteStacks,Function.update]
  · cases k <;> rfl

private def memory (l : L) (v : V) (priv : ∀ k : Stack K, List (Alphabet k)) :
    (call p b l v).Memory where
  extend := combinedStacks p b priv
  stack_eq := read_slot p b priv
  update_eq := write_slot p b priv

open BlockMap (Runs runs_join runs_step)

theorem dispatch (ok : W → Bool) (l : L) (v : V) (priv : ∀ k : Stack K, List (Alphabet k))
    (input output : J → List UInt8) (w : W) (n : ℕ) (yields : p.op l = none)
    (service : Runs b.tm ⟨some b.main,b.init,input⟩ ⟨none,w,output⟩ n) :
    Runs (machine p b ok) ⟨some (.inl l),.inl v,combinedStacks p b priv input⟩
      (if ok w then ⟨some (.inl (p.resume l)),.inl v,combinedStacks p b priv output⟩
       else ⟨none,.inr w,combinedStacks p b priv output⟩) (n+3) := by
  let c := call p b l v
  let mem := memory p b l v priv
  let m := machine p b ok
  have start : m.step ⟨some (.inl l),.inl v,combinedStacks p b priv input⟩ =
      some ⟨some (.inr (.inl (l,v,none))),.inl v,combinedStacks p b priv input⟩ := by
    simp [m,machine,FinTM2.step,TM2.step,yields,TM2.stepAux]; rfl
  have enter : m.step ⟨some (.inr (.inl (l,v,none))),.inl v,combinedStacks p b priv input⟩ =
      some (c.config mem ⟨some b.main,b.init,input⟩) := rfl
  have path := c.run mem b.code m.m (fun _ => rfl) n service
  have finish : m.step (c.config mem ⟨none,w,output⟩) =
      some (if ok w then ⟨some (.inl (p.resume l)),.inl v,combinedStacks p b priv output⟩
        else ⟨none,.inr w,combinedStacks p b priv output⟩) := by
    change some (cond (ok w) _ _) = _
    cases ok w <;> rfl
  rw [show n+3 = 1+(1+(n+1)) by omega]
  exact runs_join (runs_step start) (runs_join (runs_step enter) (runs_join path (runs_step finish)))

theorem resume (ok : W → Bool) (l : L) (v : V) (priv : ∀ k : Stack K, List (Alphabet k))
    (input output : J → List UInt8) (w : W) (n : ℕ) (yields : p.op l = none) (accepted : ok w = true)
    (service : Runs b.tm ⟨some b.main,b.init,input⟩ ⟨none,w,output⟩ n) :
    Runs (machine p b ok) ⟨some (.inl l),.inl v,combinedStacks p b priv input⟩
      ⟨some (.inl (p.resume l)),.inl v,combinedStacks p b priv output⟩ (n+3) := by
  simpa [accepted] using dispatch p b ok l v priv input output w n yields service

open IdealDR011 KeyOracleLinkedReply KeyOracleRequest KeyOracleByteCache ModuleSISExperiment

attribute [local instance] Routine.kDec Routine.kFin Routine.lFin Routine.vFin

def servedFlag {U : Type} : TransferState U → Bool
  | .inr (some 1) => true
  | _ => false

def Resumed (c d : Routine) (s : SetupSeed) (key : MatrixInput) (req : KeyOracleCacheRead.Request)
    (w : Stream) (rs : Records) (fresh : List Stream) (l : L) (v : V)
    (priv : ∀ k : Stack K, List (Alphabet k)) (t : ℕ) : Prop :=
  let b := requestProgram c d
  let inner := (linked c d).program
  let rev := (List.ofFn s).reverse
  let src := entry inner 85 32 (serviceStacks c d key req.records req.fresh []) (List.ofFn req.address) rev
  let dst := exitState inner (serviceStacks c d key rs fresh (KeyOracleRawMachine.serialize w)) rev
  Runs (machine p b servedFlag)
    ⟨some (.inl l),.inl v,combinedStacks p b priv src.stk⟩
    ⟨some (.inl (p.resume l)),.inl v,combinedStacks p b priv dst.stk⟩ t

theorem seeded_resume {c d : Routine} {s key req w rs fresh n} (l : L) (v : V)
    (priv : ∀ k : Stack K, List (Alphabet k)) (yields : p.op l = none)
    (step : Step c d s key req w rs fresh n) :
    Resumed p c d s key req w rs fresh l v priv (n+5) :=
  resume p (requestProgram c d) servedFlag l v priv _ _ _ (n+2) yields rfl (serve step)

theorem programmed :
    ∃ c d : Routine, ∀ s key (req : KeyOracleCacheRead.Request) l v priv, p.op l = none →
      ∃ t ≤ transitions s req + 5, KeyOracleResume.Resumed p c d s key req (reply s key req)
        (KeyOracleCacheRead.result req).2.1 (KeyOracleCacheRead.result req).2.2 l v priv t := by
  obtain ⟨c,d,_,run⟩ := one_request
  refine ⟨c,d,fun s key req l v priv yields => ?_⟩
  obtain ⟨n,bound,step⟩ := run s key req
  exact ⟨n+5,Nat.add_le_add_right bound 5,KeyOracleResume.seeded_resume p l v priv yields step⟩

end ProtogaLattice.Exec.IVC.LaneCost.KeyOracleResume
