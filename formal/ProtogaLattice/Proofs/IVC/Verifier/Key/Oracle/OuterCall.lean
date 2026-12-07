import ProtogaLattice.Proofs.IVC.Verifier.Key.Oracle.TapeReturn
import ProtogaLattice.Proofs.IVC.Verifier.Key.Oracle.OuterStep
import ProtogaLattice.Implementation.Machines.Bytecode.StackRouting

/-! # Oracle dispatch and resumption on the outer machine’s own tapes -/

namespace ProtogaLattice.Exec.IVC.LaneCost.KeyOracleOuterCall

open Turing Protocols.IVC TypedSubroutine Params.ModuleSISWire
open BytePipeline.BlockMap (Runs runs_step runs_join)

variable (M : FinTM2) (bits : ℕ) (encode : Option Bool → M.Γ M.k₀) (read : M.Γ M.k₁ → Bool)
private abbrev I := KeyOracleInvocation.machine M bits encode
private abbrev S := KeyOracleTapeReturn.machine (I M bits encode) some read
variable {n : ℕ} {Q : Type} [Fintype Q] (rule : TapeRule n Q) (io query : Fin n) (start resume : Q)
private abbrev O := KeyOracleOuterStep.machine rule io start
private abbrev K (n : ℕ) := ((Fin n × Bool) ⊕ KeyOracleQueryDispatch.Stack) ⊕ M.K
private abbrev Γ : K M n → Type | .inl _ => Option Bool | .inr k => M.Γ k
private abbrev L := (O rule io start).Λ ⊕ ((S M bits encode read).Λ ⊕ Unit)
private abbrev V := (O rule io start).σ ⊕ (S M bits encode read).σ
private def route : (S M bits encode read).K → K M n
  | .inl (.inl .right) => .inl (.inl (query,true))
  | .inl (.inl k) => .inl (.inr k)
  | .inl (.inr k) => .inr k
  | .inr () => .inl (.inl (query,false))

private def outer : Call (O rule io start).K (Γ M (n := n)) (O rule io start).Λ (O rule io start).σ
    (L M bits encode read rule io start) (V M bits encode read rule io start) where
  stack := Sum.inl ∘ Sum.inl
  label := .inl
  resume := .inr (.inr ())
  state := .inl
  localState := Sum.elim id fun _ => (O rule io start).initialState
  local_state _ := rfl

private def service : Call (S M bits encode read).K (Γ M (n := n)) (S M bits encode read).Λ (S M bits encode read).σ
    (L M bits encode read rule io start) (V M bits encode read rule io start) where
  stack := route M bits encode read query
  label := .inr ∘ .inl
  resume := .inr (.inr ())
  state := .inr
  localState := Sum.elim (fun _ => (S M bits encode read).initialState) id
  local_state _ := rfl

private theorem symbols : (S M bits encode read).Γ = Γ M ∘ route M bits encode read query := by
  funext k; rcases k with ((k|k)|⟨⟩)
  · cases k <;> rfl
  · rfl
  · rfl

private abbrev Code := TM2.Stmt (Γ M (n := n)) (L M bits encode read rule io start) (V M bits encode read rule io start)

private def code : L M bits encode read rule io start → Code M bits encode read rule io start
  | .inl (.inl l) => (outer M bits encode read rule io start).code ((O rule io start).m (.inl l))
  | .inl (.inr true) => .halt
  | .inl (.inr false) => .load (fun _ => .inr (S M bits encode read).initialState)
      (.goto fun _ => .inr (.inl (S M bits encode read).main))
  | .inr (.inl l) => (service M bits encode read rule io query start).code
      (cast (congrArg (fun a => TM2.Stmt a _ _) (symbols M bits encode read query)) ((S M bits encode read).m l))
  | .inr (.inr ()) => .load (fun _ => .inl (O rule io start).initialState) (.goto fun _ => .inl (.inl (resume,false,0)))

abbrev machine : FinTM2 := by
  letI := M.kFin
  letI := (S M bits encode read).ΛFin
  letI := (S M bits encode read).σFin
  exact {
    K := K M n
    Γ := Γ M
    k₀ := .inl (.inl (io,true))
    k₁ := .inl (.inl (io,true))
    Γk₀Fin := inferInstance
    Λ := L M bits encode read rule io start
    main := .inl (O rule io start).main
    σ := V M bits encode read rule io start
    initialState := .inl (O rule io start).initialState
    m := code M bits encode read rule io query start resume }

theorem control : controlSize (machine M bits encode read rule io query start resume) =
    controlSize (O rule io start) + controlSize (S M bits encode read) := by
  let _ := M.kFin
  let sm := S M bits encode read
  let om := O rule io start
  let _ := sm.ΛFin
  let _ := sm.σFin
  let tm := machine M bits encode read rule io query start resume
  let size (l : L M bits encode read rule io start) := statementSize tm (tm.m l)
  have normal (l : Q × Bool × Fin (n+1)) : size (.inl (.inl l)) = statementSize om (om.m (.inl l)) :=
    (nodes_eq _ _).trans (((outer M bits encode read rule io start).nodes_code _).trans (nodes_eq _ _).symm)
  have solver (l : sm.Λ) : size (.inr (.inl l)) = statementSize sm (sm.m l) :=
    (nodes_eq _ _).trans (((service M bits encode read rule io query start).nodes_code _).trans
      ((nodes_cast (symbols M bits encode read query) (sm.m l)).trans (nodes_eq _ _).symm))
  have codeSize : (∑ l, size l) = (∑ l : om.Λ, statementSize om (om.m l)) +
      (∑ l : sm.Λ, statementSize sm (sm.m l))+3 := by
    rw [Fintype.sum_sum_type size,Fintype.sum_sum_type (fun l => size (.inl l)),
      Fintype.sum_sum_type (fun l => size (.inr l)),Fintype.sum_sum_type (fun l => statementSize om (om.m l))]
    simp only [normal,solver,Fintype.sum_unique,Fintype.sum_bool]
    let a := ∑ l : Q × Bool × Fin (n+1), statementSize om (om.m (.inl l))
    let z := ∑ l : sm.Λ, statementSize sm (sm.m l)
    change a+(1+2)+(z+2) = a+(1+1)+z+3
    omega
  have stackCost : Nat.card (K M n) + (∑ k : K M n, Nat.card (Γ M k)) + 4 =
      Nat.card om.K + (∑ k : om.K, Nat.card (om.Γ k)) + (Nat.card sm.K + ∑ k : sm.K, Nat.card (sm.Γ k)) := by
    have sym : Nat.card (Option Bool) = 3 := by rw [Nat.card_eq_fintype_card]; decide
    change Nat.card (((Fin n × Bool) ⊕ KeyOracleQueryDispatch.Stack) ⊕ M.K) +
      (∑ k : K M n, Nat.card (Γ M k)) + 4 = Nat.card (Fin n × Bool) +
      (∑ _ : Fin n × Bool, Nat.card (Option Bool)) +
      (Nat.card ((KeyOracleQueryDispatch.Stack ⊕ M.K) ⊕ Unit) +
        ∑ k : sm.K, Nat.card (sm.Γ k))
    rw [Fintype.sum_sum_type (fun k : K M n => Nat.card (Γ M k)),
      Fintype.sum_sum_type (fun k : sm.K => Nat.card (sm.Γ k)),
      Fintype.sum_sum_type (fun k => Nat.card (sm.Γ (.inl k))),
      Fintype.sum_sum_type (fun k => Nat.card (Γ M (n := n) (.inl k)))]
    simp only [Nat.card_sum,Fintype.sum_unique]
    change _ + (((∑ _ : Fin n × Bool, Nat.card (Option Bool)) + (∑ _ : KeyOracleQueryDispatch.Stack, Nat.card (Option Bool))) +
        ∑ k : M.K, Nat.card (M.Γ k)) + 4 = _ + _ + (_ +
          (((∑ _ : KeyOracleQueryDispatch.Stack, Nat.card (Option Bool)) + ∑ k : M.K, Nat.card (M.Γ k)) + Nat.card (Option Bool)))
    rw [sym,show Nat.card Unit = 1 by rw [Nat.card_eq_fintype_card]; decide]
    omega
  unfold controlSize
  change Nat.card (om.σ ⊕ sm.σ) + Nat.card (om.Λ ⊕ sm.Λ ⊕ Unit) + Nat.card (K M n) +
      (∑ k : K M n, Nat.card (Γ M k)) + (∑ l, size l) = _
  rw [codeSize,Nat.card_sum (α := om.σ) (β := sm.σ),Nat.card_sum (α := om.Λ) (β := sm.Λ ⊕ Unit),
    Nat.card_sum (α := sm.Λ) (β := Unit), show Nat.card Unit = 1 by rw [Nat.card_eq_fintype_card]; decide]
  change _ = (Nat.card om.σ + Nat.card om.Λ + Nat.card om.K + (∑ k : om.K, Nat.card (om.Γ k)) +
    ∑ l : om.Λ, statementSize om (om.m l)) + (Nat.card sm.σ + Nat.card sm.Λ + Nat.card sm.K +
    (∑ k : sm.K, Nat.card (sm.Γ k)) + ∑ l : sm.Λ, statementSize sm (sm.m l))
  omega

private def frame (p : Fin n → TapePair) : (service M bits encode read rule io query start).Memory where
  extend st
    | .inl (.inl (j,false)) => if j=query then st (.inr ()) else (p j).1
    | .inl (.inl (j,true)) => if j=query then st (.inl (.inl .right)) else (p j).2
    | .inl (.inr .right) => []
    | .inl (.inr .pool) => st (.inl (.inl .pool))
    | .inl (.inr .solver) => st (.inl (.inl .solver))
    | .inl (.inr .scratch) => st (.inl (.inl .scratch))
    | .inr k => st (.inl (.inr k))
  stack_eq st k := by
    rcases k with ((k|k)|⟨⟩)
    · cases k <;> simp [service,route] <;> rfl
    · rfl
    · simp [service,route]; rfl
  update_eq st k w := by
    funext j
    rcases k with ((k|k)|⟨⟩) <;> rcases j with (⟨j,s⟩|d)|j
    all_goals first
      | cases s <;> by_cases h : j=query <;> first
          | subst j; first | cases k <;> simp [service,route,Function.update] | simp [service,route,Function.update]
          | first | cases k <;> simp [service,route,Function.update,h] | simp [service,route,Function.update,h]
      | cases d <;> first | cases k <;> rfl | rfl
      | rfl
      | first | cases k <;> rfl | by_cases h : j=k <;> simp [service,route,Function.update,h]
    all_goals first | rfl | subst j; rfl

private def memory (p : Fin n → TapePair) (st : ∀ k, List ((S M bits encode read).Γ k)) : ∀ k : K M n, List (Γ M k)
  | .inl (.inl (j,false)) => (p j).1
  | .inl (.inl (j,true)) => (p j).2
  | .inl (.inr .right) => []
  | .inl (.inr .pool) => st (.inl (.inl .pool))
  | .inl (.inr .solver) => st (.inl (.inl .solver))
  | .inl (.inr .scratch) => st (.inl (.inl .scratch))
  | .inr k => st (.inl (.inr k))

private abbrev host := machine M bits encode read rule io query start resume

def configuration (s : Q ⊕ Bool) (p : Fin n → TapePair) (heads : Fin n → Option Bool)
    (st : ∀ k, List ((S M bits encode read).Γ k)) : (host M bits encode read rule io query start resume).Cfg :=
  let cfg := KeyOracleOuterStep.configuration rule io start s p heads
  ⟨cfg.l.map Sum.inl,.inl cfg.var,memory M bits encode read p st⟩

private def embedded (p : Fin n → TapePair) (cfg : (S M bits encode read).Cfg) :=
  let c := service M bits encode read rule io query start
  c.config (frame M bits encode read rule io query start p) (c.reindex (symbols M bits encode read query) cfg)

private theorem stackLayout (p : Fin n → TapePair) (cfg : (S M bits encode read).Cfg) :
    let q := (cfg.stk (.inr ()), cfg.stk (.inl (.inl .right)))
    (embedded M bits encode read rule io query start p cfg).stk =
      memory M bits encode read (Function.update p query q) cfg.stk := by
  let c := service M bits encode read rule io query start
  let loc := frame M bits encode read rule io query start p
  have atSlot := c.config_on (symbols M bits encode read query) loc cfg
  funext j
  rcases j with (⟨j,side⟩|d)|k
  · by_cases eq : j=query
    · subst j
      cases side
      · simp only [memory,Function.update_self]; exact atSlot (.inr ())
      · simp only [memory,Function.update_self]; exact atSlot (.inl (.inl .right))
    · cases side <;> simp [embedded,Call.config,frame,memory,Function.update,eq]
  · cases d with
    | right => rfl
    | pool => exact atSlot (.inl (.inl .pool))
    | scratch => exact atSlot (.inl (.inl .scratch))
    | solver => exact atSlot (.inl (.inl .solver))
  · exact atSlot (.inl (.inr k))

private theorem embedded_eq (p : Fin n → TapePair) (cfg : (S M bits encode read).Cfg) :
    embedded M bits encode read rule io query start p cfg =
      ⟨some (cfg.l.elim (.inr (.inr ())) (.inr ∘ .inl)),.inr cfg.var,
        memory M bits encode read (Function.update p query (cfg.stk (.inr ()),cfg.stk (.inl (.inl .right)))) cfg.stk⟩ := by
  have layout := stackLayout M bits encode read rule io query start p cfg
  cases cfg with
  | mk l v st =>
    unfold embedded at layout ⊢
    dsimp only at layout ⊢
    erw [Call.reindex_cfg] at layout ⊢
    unfold Call.config
    congr 1

theorem oracleStep (p : Fin n → TapePair) (heads : Fin n → Option Bool) (initial finished : (S M bits encode read).Cfg)
    (begins : initial.l = some (S M bits encode read).main) (register : initial.var = (S M bits encode read).initialState)
    (queryTape : (initial.stk (.inr ()),initial.stk (.inl (.inl .right))) = p query)
    (halted : finished.l = none) (steps : ℕ) (ran : Runs (S M bits encode read) initial finished steps) :
    let after := Function.update p query (finished.stk (.inr ()),finished.stk (.inl (.inl .right)))
    Runs (host M bits encode read rule io query start resume)
      (configuration M bits encode read rule io query start resume (.inr false) p heads initial.stk)
      (configuration M bits encode read rule io query start resume (.inl resume) after (fun _ => none) finished.stk)
      (steps+2) := by
  let c := service M bits encode read rule io query start
  let loc := frame M bits encode read rule io query start p
  let tm := host M bits encode read rule io query start resume
  have body := c.run_reindexed (symbols M bits encode read query) loc (S M bits encode read).m
    tm.m (fun _ => rfl) steps ran
  change Runs tm (embedded M bits encode read rule io query start p initial)
    (embedded M bits encode read rule io query start p finished) steps at body
  have enter : Runs tm (configuration M bits encode read rule io query start resume (.inr false) p heads initial.stk)
      (embedded M bits encode read rule io query start p initial) 1 := by
    apply runs_step
    rw [embedded_eq,begins,register,queryTape,Function.update_eq_self]
    rfl
  have stop : Runs tm (embedded M bits encode read rule io query start p finished)
      (configuration M bits encode read rule io query start resume (.inl resume)
        (Function.update p query (finished.stk (.inr ()),finished.stk (.inl (.inl .right)))) (fun _ => none) finished.stk) 1 := by
    apply runs_step
    rw [embedded_eq,halted]
    rfl
  rw [show steps+2 = 1+steps+1 by omega]
  exact runs_join (runs_join enter body) stop

private def outerFrame (st : ∀ k, List ((S M bits encode read).Γ k)) :
    (outer M bits encode read rule io start).Memory where
  extend x
    | .inl (.inl j) => x j
    | .inl (.inr .right) => []
    | .inl (.inr .pool) => st (.inl (.inl .pool))
    | .inl (.inr .solver) => st (.inl (.inl .solver))
    | .inl (.inr .scratch) => st (.inl (.inl .scratch))
    | .inr k => st (.inl (.inr k))
  stack_eq _ _ := rfl
  update_eq x i w := by
    funext j
    rcases j with (j|d)|k
    · by_cases h : j=i
      · subst j; simp [outer,Function.update]; rfl
      · simp [outer,Function.update,h]; rfl
    · cases d <;> rfl
    · rfl

private theorem outer_config (s : Q ⊕ Bool) (p : Fin n → TapePair) (heads : Fin n → Option Bool) (st) :
    (outer M bits encode read rule io start).config (outerFrame M bits encode read rule io start st)
      (KeyOracleOuterStep.configuration rule io start s p heads) =
    configuration M bits encode read rule io query start resume s p heads st := by
  unfold Call.config configuration
  congr 1
  funext j; rcases j with (⟨j,b⟩|k)|k
  · cases b <;> rfl
  · cases k <;> rfl
  · rfl

private theorem liftOrdinary (st) (steps : ℕ) {a b : (O rule io start).Cfg} (live : b.l ≠ none)
    (ran : Runs (O rule io start) a b steps) :
    let c := outer M bits encode read rule io start
    let f := outerFrame M bits encode read rule io start st
    Runs (host M bits encode read rule io query start resume) (c.config f a) (c.config f b) steps := by
  let m := O rule io start
  let tm := host M bits encode read rule io query start resume
  let c := outer M bits encode read rule io start
  let f := outerFrame M bits encode read rule io start st
  have empty (t : ℕ) : (flip bind (TM2.step m.m))^[t] none = none := Function.iterate_fixed (f := flip bind (TM2.step m.m)) rfl t
  induction steps generalizing a with
  | zero => cases Option.some.inj ran; rfl
  | succ t ih =>
    change (flip bind (TM2.step m.m))^[t+1] (some a) = some b at ran
    change (flip bind (TM2.step tm.m))^[t+1] (some (c.config f a)) = some _
    rw [Function.iterate_succ_apply] at ran ⊢
    obtain ⟨_ | (l | verdict),v,x⟩ := a
    · change (flip bind (TM2.step m.m))^[t] none = some b at ran
      rw [empty] at ran
      contradiction
    · change (flip bind (TM2.step m.m))^[t] (some (TM2.stepAux (m.m (.inl l)) v x)) = some b at ran
      change (flip bind (TM2.step tm.m))^[t] (some (TM2.stepAux (c.code (m.m (.inl l))) (c.state v) (f.extend x))) = _
      erw [c.step_statement f (m.m (.inl l)) v x]
      exact ih ran
    · change (flip bind (TM2.step m.m))^[t] (some ⟨none,v,x⟩) = some b at ran
      cases t with
      | zero => exact False.elim (live (congrArg (fun z : m.Cfg => z.l) (Option.some.inj ran)).symm)
      | succ t =>
        rw [Function.iterate_succ_apply] at ran
        change (flip bind (TM2.step m.m))^[t] none = some b at ran
        rw [empty] at ran
        contradiction

theorem ordinary (q : Q) (p : Fin n → TapePair) (heads : Fin n → Option Bool)
    (st : ∀ k, List ((S M bits encode read).Γ k)) :
    let after := outerStep rule q p
    Runs (host M bits encode read rule io query start resume)
      (configuration M bits encode read rule io query start resume (.inl q) p heads st)
      (configuration M bits encode read rule io query start resume after.1 after.2 (fun i => tapeHead (p i)) st) (2*n+2) := by
  have step := KeyOracleOuterStep.ordinary rule io start q p heads
  have lift := liftOrdinary M bits encode read rule io query start resume st _ (by intro h; cases h) step
  simpa only [outer_config M bits encode read rule io query start resume] using lift

section Matrix

open AdaptiveFoldGame KeyOracleTapeReturn

variable (P : TM2ComputableAux (Option Bool) Bool)
private abbrev matrixSolver := KeyOracleUniformCall.matrixMachine P

abbrev matrixMachine := machine (matrixSolver P) bits id id rule io query start resume

def atState (w : ℕ) (s : Q ⊕ Bool) (p : Fin n → TapePair) (heads : Fin n → Option Bool) (pool : List Bool) :
    (matrixMachine bits rule io query start resume P).Cfg :=
  configuration (matrixSolver P) bits id id rule io query start resume s p heads (startCall P bits w ([],[]) pool).stk

theorem matrixOrdinary (w : ℕ) (q : Q) (p : Fin n → TapePair) (heads : Fin n → Option Bool) (pool : List Bool) :
    let after := outerStep rule q p
    Runs (matrixMachine bits rule io query start resume P) (atState bits rule io query start resume P w (.inl q) p heads pool)
      (atState bits rule io query start resume P w after.1 after.2 (fun i => tapeHead (p i)) pool) (2*n+2) :=
  ordinary (matrixSolver P) bits id id rule io query start resume q p heads _

theorem matrixOracle (w : ℕ) (p : Fin n → TapePair) (heads : Fin n → Option Bool) (pool answer : List Bool) (steps : ℕ)
    (ran : Runs (KeyOracleTapeReturn.service P bits) (startCall P bits w (p query) pool) (endCall P bits w answer (pool.drop bits)) steps) :
    Runs (matrixMachine bits rule io query start resume P) (atState bits rule io query start resume P w (.inr false) p heads pool)
      (atState bits rule io query start resume P w (.inl resume) (Function.update p query ([],answer.map some))
        (fun _ => none) (pool.drop bits)) (steps+2) := by
  have go := oracleStep (matrixSolver P) bits id id rule io query start resume p heads _ _ rfl rfl
    (Prod.eta (p query)) rfl steps ran
  have same (s : Q ⊕ Bool) (t : Fin n → TapePair) (h : Fin n → Option Bool) (coins : List Bool) (old : TapePair) :
      configuration (matrixSolver P) bits id id rule io query start resume s t h (startCall P bits w old coins).stk =
      atState bits rule io query start resume P w s t h coins := by
    unfold atState configuration
    congr 1
  rw [same] at go
  convert go using 1
  exact (same (.inl resume) (Function.update p query ([],answer.map some)) (fun _ => none) (pool.drop bits) ([],answer.map some)).symm

end Matrix

end ProtogaLattice.Exec.IVC.LaneCost.KeyOracleOuterCall
