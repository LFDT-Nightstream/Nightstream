import ProtogaLattice.Implementation.Machines.Bytecode.OutputCleanup

/-! # Enforcing a parameterized physical-transition limit on a finite machine -/

namespace ProtogaLattice.Protocols.IVC.TransitionClock

open Turing BytePipeline.BlockMap

variable (m : FinTM2)
attribute [local instance] FinTM2.kDecidableEq FinTM2.kFin FinTM2.ΛFin FinTM2.σFin

private abbrev Reg := m.σ ⊕ Unit
private abbrev Label (limit : ℕ) := Option (m.Λ × Fin (limit+1))

private def call {limit : ℕ} (i : Fin (limit+1)) : TypedSubroutine.Call m.K m.Γ m.Λ m.σ (Label m limit) (Reg m) where
  stack := id
  label l := some (l,i)
  resume := none
  state := .inl
  localState := Sum.elim id (fun _ => m.initialState)
  local_state _ := rfl

private def memory {limit : ℕ} (i : Fin (limit+1)) : (call m i).Memory where
  extend := id
  stack_eq _ _ := rfl
  update_eq _ _ _ := rfl

def machine (limit : ℕ) : FinTM2 where
  K := m.K
  k₀ := m.k₀
  k₁ := m.k₁
  Γ := m.Γ
  Γk₀Fin := m.Γk₀Fin
  Λ := Label m limit
  main := some (m.main,0)
  σ := Reg m
  initialState := .inl m.initialState
  m
    | none => .halt
    | some (l,i) => if h : i.val < limit then
        (call m (limit := limit) ⟨i.val+1,by omega⟩).code (m.m l)
      else .load (fun _ => .inr ()) .halt

def runFor : ℕ → m.Cfg → ℕ × m.Cfg
  | fuel,cfg => match cfg.l with
    | none => (0,cfg)
    | some l => match fuel with
      | 0 => (0,cfg)
      | fuel+1 =>
        let tail := runFor fuel (TM2.stepAux (m.m l) cfg.var cfg.stk)
        (tail.1+1,tail.2)

def finalState (limit : ℕ) (cfg : m.Cfg) : (machine m limit).Cfg :=
  ⟨none,if cfg.l.isNone then .inl cfg.var else .inr (),cfg.stk⟩

private theorem simulate (limit remaining : ℕ) (i : Fin (limit+1)) (fits : i.val+remaining=limit) (cfg : m.Cfg) :
    let r := runFor m remaining cfg
    Runs (machine m limit) ((call m i).config (memory m i) cfg) (finalState m limit r.2) (r.1+1) ∧
      r.1 ≤ remaining ∧ (r.2.l ≠ none → r.1 = remaining) := by
  induction remaining generalizing i cfg with
  | zero =>
    rcases cfg with ⟨_|l,v,st⟩
    · exact ⟨rfl,le_rfl,fun _ => rfl⟩
    · have full : ¬ i.val < limit := by omega
      refine ⟨runs_step ?_,le_rfl,fun _ => rfl⟩
      change some (TM2.stepAux (if h : i.val < limit then _ else _) _ _) = _
      erw [dite_eq_right full]
      rfl
  | succ remaining ih =>
    rcases cfg with ⟨_|l,v,st⟩
    · exact ⟨rfl,Nat.zero_le _,fun bad => (bad rfl).elim⟩
    · have more : i.val < limit := by omega
      let next : Fin (limit+1) := ⟨i.val+1,by omega⟩
      let cfg' := TM2.stepAux (m.m l) v st
      obtain ⟨tail,cost,exhausted⟩ := ih next (by dsimp [next]; omega) cfg'
      have step : (machine m limit).step ((call m i).config (memory m i) ⟨some l,v,st⟩) =
          some ((call m next).config (memory m next) cfg') := by
        apply congrArg some
        change TM2.stepAux (if h : i.val < limit then _ else _) _ _ = _
        erw [dite_eq_left more]
        exact (call m next).step_statement (memory m next) (m.m l) v st
      change Runs _ _ _ (((runFor m remaining cfg').1+1)+1) ∧
        (runFor m remaining cfg').1+1 ≤ remaining+1 ∧ _
      exact ⟨(show 1+((runFor m remaining cfg').1+1) = ((runFor m remaining cfg').1+1)+1 by omega) ▸
        runs_join (runs_step step) tail,Nat.succ_le_succ cost,fun h => congrArg (·+1) (exhausted h)⟩

theorem clocked (limit : ℕ) (input : List (m.Γ m.k₀)) :
    let r := runFor m limit (initList m input)
    Runs (machine m limit) (initList (machine m limit) input) (finalState m limit r.2) (r.1+1) ∧
      r.1 ≤ limit ∧ (r.2.l ≠ none → r.1 = limit) :=
  simulate m limit limit 0 (Nat.zero_add _) _

theorem agrees {x y : m.Cfg} {t limit : ℕ} (path : Runs m x y t) (halt : y.l = none) (fits : t ≤ limit) :
    runFor m limit x = (t,y) := by
  induction t generalizing x limit with
  | zero =>
    cases Option.some.inj path
    simp only [runFor,halt]
  | succ t ih =>
    rcases limit with _|limit
    · omega
    rw [Runs,Function.iterate_succ_apply] at path
    rcases x with ⟨_|l,v,st⟩
    · have fixed := Function.iterate_fixed (f := flip bind m.step) (x := none) rfl t
      change (flip bind m.step)^[t] none = some y at path
      rw [fixed] at path; contradiction
    · change (flip bind m.step)^[t] (some (TM2.stepAux (m.m l) v st)) = some y at path
      change ((runFor m limit _).1+1,(runFor m limit _).2) = _
      rw [ih path (by omega)]

theorem runFor_path (limit : ℕ) (x : m.Cfg) :
    Runs m x (runFor m limit x).2 (runFor m limit x).1 := by
  induction limit generalizing x with
  | zero => cases x with | mk l v st => cases l <;> rfl
  | succ limit ih =>
    rcases x with ⟨_|l,v,st⟩
    · rfl
    · let y := TM2.stepAux (m.m l) v st
      have step : Runs m ⟨some l,v,st⟩ y 1 := runs_step rfl
      change Runs m _ (runFor m limit y).2 ((runFor m limit y).1+1)
      rw [Nat.add_comm]
      exact runs_join step (ih y)

def Accepted (limit : ℕ) (test : m.σ → List (m.Γ m.k₁) → Prop) (cfg : (machine m limit).Cfg) : Prop :=
  cfg.l = none ∧ ∃ v, cfg.var = .inl v ∧ test v (cfg.stk m.k₁)

theorem accepted_iff (limit : ℕ) (input : List (m.Γ m.k₀)) (test : m.σ → List (m.Γ m.k₁) → Prop) :
    let x := initList m input
    Accepted m limit test (finalState m limit (runFor m limit x).2) ↔
      ∃ t ≤ limit, ∃ y, Runs m x y t ∧ y.l = none ∧ test y.var (y.stk m.k₁) := by
  let x := initList m input
  let r := runFor m limit x
  constructor
  · rintro ⟨_,v,hv,good⟩
    have h : r.2.l = none := by
      by_contra bad
      simp [finalState,Option.isNone_iff_eq_none,bad,r,x] at hv
    refine ⟨r.1,(clocked m limit input).2.1,r.2,runFor_path m limit x,h,?_⟩
    change (if r.2.l.isNone then Sum.inl r.2.var else Sum.inr ()) = Sum.inl v at hv
    have eqv : r.2.var = v := by simpa [h] using hv
    rw [eqv]
    exact good
  · rintro ⟨t,ht,y,path,halt,good⟩
    rw [agrees m path halt ht]
    exact ⟨rfl,y.var,by simp [finalState,halt]; rfl,good⟩

theorem control (limit : ℕ) :
    let syntaxCost := ∑ l, statementSize m (m.m l)
    controlSize (machine m limit) + syntaxCost = controlSize m + 3 +
      (limit+2)*Fintype.card m.Λ + limit*syntaxCost := by
  let tm := machine m limit
  let size (l : Label m limit) := statementSize tm (tm.m l)
  have active (l : m.Λ) (i : Fin (limit+1)) (h : i.val < limit) :
      size (some (l,i)) = statementSize m (m.m l) := by
    change statementSize tm (if h : i.val < limit then _ else _) = _
    erw [dite_eq_left h]
    exact (TypedSubroutine.nodes_eq tm _).trans (((call m _).nodes_code _).trans (TypedSubroutine.nodes_eq m _).symm)
  have endSize (l : m.Λ) : size (some (l,Fin.last limit)) = 2 := by
    change statementSize tm (if h : limit < limit then _ else _) = _
    erw [dite_eq_right (Nat.lt_irrefl limit)]
    rfl
  have per (l : m.Λ) : (∑ i, size (some (l,i))) = limit*statementSize m (m.m l)+2 := by
    rw [Fin.sum_univ_castSucc,endSize]
    simp [fun i : Fin limit => active l i.castSucc i.isLt]
  have total : (∑ l, size l) = 1 + (limit*(∑ l, statementSize m (m.m l)) + Fintype.card m.Λ*2) := by
    rw [Fintype.sum_option,Fintype.sum_prod_type]
    simp only [per,Finset.sum_add_distrib,← Finset.mul_sum,Finset.sum_const,Finset.card_univ,nsmul_eq_mul,Nat.cast_id]
    rfl
  unfold controlSize
  change Nat.card (m.σ ⊕ Unit) + Nat.card (Option (m.Λ × Fin (limit+1))) + Nat.card m.K +
    (∑ k, Nat.card (m.Γ k)) + (∑ l, size l) + _ = _
  rw [total]
  simp only [Nat.card_eq_fintype_card,Fintype.card_sum,Fintype.card_prod,Fintype.card_option,Fintype.card_fin,Fintype.card_unit]
  ring

theorem control_bound (limit : ℕ) :
    controlSize (machine m limit) ≤ (limit+3)*(controlSize m+1) := by
  let s := ∑ l, statementSize m (m.m l)
  have count : Fintype.card m.Λ + s ≤ controlSize m := by
    unfold controlSize
    rw [Nat.card_eq_fintype_card (α := m.Λ)]
    dsimp only [s]; omega
  have scale := Nat.mul_le_mul_left limit count
  have eqn := control m limit
  change controlSize (machine m limit) + s = _ + _ + limit*s at eqn
  rw [Nat.mul_add] at scale
  rw [Nat.add_mul] at eqn
  rw [Nat.add_mul,Nat.mul_add]
  omega

end ProtogaLattice.Protocols.IVC.TransitionClock
