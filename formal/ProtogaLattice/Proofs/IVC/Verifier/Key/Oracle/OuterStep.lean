import ProtogaLattice.Spec.Security.ModuleSIS.Tapes
import ProtogaLattice.Implementation.Machines.Bytecode.ByteBlockMap
import ProtogaLattice.Implementation.Machines.Cost.RandomizedTime

/-! # A physical simulation of one ordinary Paper 2 multitape transition -/

namespace ProtogaLattice.Exec.IVC.LaneCost.KeyOracleOuterStep

open Turing Protocols.IVC Params.ModuleSISWire
open BytePipeline.BlockMap (Runs runs_step runs_join)

variable {n : ℕ} {Q : Type} [Fintype Q]
private abbrev Label (n : ℕ) (Q : Type) := (Q × Bool × Fin (n+1)) ⊕ Bool
private abbrev Heads (n : ℕ) := Fin n → Option Bool
private abbrev Reg (n : ℕ) := Heads n × Option Bool
private abbrev Code (n : ℕ) (Q : Type) := TM2.Stmt (fun _ : Fin n × Bool => Option Bool) (Label n Q) (Reg n)

private def enter (s : Q ⊕ Bool) : Label n Q := s.elim (fun q => .inl (q,false,0)) .inr
private def go (q : Q) (phase : Bool) (j : Fin (n+1)) : Code n Q := .goto fun _ => .inl (q,phase,j)

private def write (i : Fin n) (action : Heads n → Option Bool × SignType) (next : Code n Q) : Code n Q :=
  let next := .load (fun v => (v.1,none)) next
  .pop (i,true) (fun v _ => v) (.branch (fun v => (action v.1).2 == .pos)
    (.push (i,false) (fun v => (action v.1).1) next)
    (.push (i,true) (fun v => (action v.1).1) (.branch (fun v => (action v.1).2 == .neg)
      (.pop (i,false) (fun v x => (v.1,x.join)) (.push (i,true) Prod.snd next)) next)))

private def code (rule : TapeRule n Q) : Label n Q → Code n Q
  | .inr _ => .halt
  | .inl (q,phase,j) =>
    if h : j.val < n then
      let i := (⟨j.val,h⟩ : Fin n)
      let next := go q phase i.succ
      if phase then write i (fun heads => (rule q heads).2 i) next
      else .peek (i,true) (fun v x => (Function.update v.1 i x.join,v.2)) next
    else if phase then .goto fun v => enter (rule q v.1).1
    else .load (fun v => (v.1,none)) (go q true 0)

abbrev machine (rule : TapeRule n Q) (io : Fin n) (start : Q) : FinTM2 where
  K := Fin n × Bool
  k₀ := (io,true)
  k₁ := (io,true)
  Γ := fun _ => Option Bool
  Γk₀Fin := inferInstance
  Λ := Label n Q
  main := enter (.inl start)
  σ := Reg n
  initialState := (fun _ => none,none)
  m := code rule

def controlBound (tapes states : ℕ) :=
  3^(tapes+1) + 8*tapes + 14*(states*(2*(tapes+1))+2)

theorem control (rule : TapeRule n Q) (io : Fin n) (start : Q) :
    controlSize (machine rule io start) ≤ controlBound n (Fintype.card Q) := by
  let m := machine rule io start
  have each (l : Label n Q) : statementSize m (code rule l) ≤ 13 := by
    obtain ⟨q,phase,j⟩ | verdict := l
    · cases phase <;> by_cases h : j.val < n <;> simp [code,h,write,go,statementSize]
    · change 1 ≤ 13; decide
  have total := Finset.sum_le_sum (s := Finset.univ) fun l _ => each l
  simp [Label] at total
  unfold controlSize
  change Nat.card (Reg n) + Nat.card (Label n Q) + Nat.card (Fin n × Bool) +
    (∑ _ : Fin n × Bool, Nat.card (Option Bool)) + (∑ l : Label n Q, statementSize m (code rule l)) ≤ _
  simp [Reg,Heads,Label,Nat.card_eq_fintype_card,controlBound,pow_succ]
  omega

private def memory (p : Fin n → TapePair) (k : Fin n × Bool) :=
  if k.2 then (p k.1).2 else (p k.1).1

private def state (rule : TapeRule n Q) (io : Fin n) (start : Q) (l : Label n Q)
    (v : Reg n) (p : Fin n → TapePair) : (machine rule io start).Cfg := ⟨some l,v,memory p⟩

private def updatedBefore {α : Type} (j : ℕ) (old new : Fin n → α) (i : Fin n) := if i.val < j then new i else old i

private theorem before_zero {α : Type} (old new : Fin n → α) : updatedBefore 0 old new = old := by
  funext i; simp [updatedBefore]

private theorem updatedBefore_update {α : Type} (i : Fin n) (old new : Fin n → α) :
    Function.update (updatedBefore i.val old new) i (new i) = updatedBefore (i.val+1) old new := by
  funext k
  by_cases h : k=i
  · subst k; simp [updatedBefore]
  · have ne : k.val ≠ i.val := fun eq => h (Fin.ext eq)
    simp [Function.update_of_ne h, updatedBefore, show (k.val < i.val+1) ↔ k.val < i.val by omega]

private theorem readAll (rule : TapeRule n Q) (io : Fin n) (start q : Q) (p : Fin n → TapePair)
    (v : Reg n) (j : Fin (n+1)) :
    let actual := fun i => tapeHead (p i)
    Runs (machine rule io start)
      (state rule io start (.inl (q,false,j)) (updatedBefore j.val v.1 actual,v.2) p)
      (state rule io start (.inl (q,true,0)) (actual,none) p) (n-j.val+1) := by
  by_cases h : j.val < n
  · let i : Fin n := ⟨j.val,h⟩
    have step : Runs (machine rule io start)
        (state rule io start (.inl (q,false,j)) (updatedBefore j.val v.1 (fun k => tapeHead (p k)),v.2) p)
        (state rule io start (.inl (q,false,i.succ)) (updatedBefore (j.val+1) v.1 (fun k => tapeHead (p k)),v.2) p) 1 := by
      apply runs_step
      change some (TM2.stepAux (code rule (.inl (q,false,j))) _ _) = _
      have cell : (p i).2.head?.join = tapeHead (p i) := by cases eq : (p i).2 <;> simp [tapeHead,eq]
      simp [code,h,go,TM2.stepAux,state,memory]
      change some ⟨_, (Function.update _ i (p i).2.head?.join,v.2),_⟩ = (some _ : Option (machine rule io start).Cfg)
      rw [cell, updatedBefore_update i v.1 (fun k => tapeHead (p k))]
      rfl
    have more := readAll rule io start q p v i.succ
    have cost : n-j.val+1 = 1+(n-i.succ.val+1) := by simp [i]; omega
    rw [cost]
    exact runs_join step more
  · have all : updatedBefore j.val v.1 (fun k => tapeHead (p k)) = fun k => tapeHead (p k) := by
      funext k; simp [updatedBefore,show k.val < j.val by omega]
    simp only [all,show n-j.val+1 = 1 by omega]
    apply runs_step
    change some (TM2.stepAux (code rule (.inl (q,false,j))) _ _) = _
    simp [code,h,go,TM2.stepAux,state]
    rfl
termination_by n-j.val

omit [Fintype Q] in
private theorem writeOne (i : Fin n) (a : Heads n → Option Bool × SignType) (heads : Heads n)
    (q : Q) (p : Fin n → TapePair) :
    TM2.stepAux (write i a (go q true i.succ)) (heads,none) (memory p) =
      ⟨some (.inl (q,true,i.succ)),(heads,none),memory (Function.update p i (moveTape (p i) (a heads)))⟩ := by
  have left : (p i).1.head?.join = (p i).1.headD none := by cases (p i).1 <;> rfl
  cases dir : (a heads).2 <;>
    simp [write,go,TM2.stepAux,dir,moveTape,memory] <;>
    funext k <;> rcases k with ⟨j,side⟩ <;>
    by_cases eq : j=i
  all_goals first
    | subst j; cases side <;> simp [Function.update,memory,left]
    | cases side <;> simp [Function.update,eq,memory]

private theorem writeAll (rule : TapeRule n Q) (io : Fin n) (start q : Q) (p : Fin n → TapePair)
    (heads : Heads n) (j : Fin (n+1)) :
    let out := fun i => moveTape (p i) ((rule q heads).2 i)
    Runs (machine rule io start)
      (state rule io start (.inl (q,true,j)) (heads,none) (updatedBefore j.val p out))
      (state rule io start (enter (rule q heads).1) (heads,none) out) (n-j.val+1) := by
  let out := fun i => moveTape (p i) ((rule q heads).2 i)
  by_cases h : j.val < n
  · let i : Fin n := ⟨j.val,h⟩
    have step : Runs (machine rule io start)
        (state rule io start (.inl (q,true,j)) (heads,none) (updatedBefore j.val p out))
        (state rule io start (.inl (q,true,i.succ)) (heads,none) (updatedBefore (j.val+1) p out)) 1 := by
      apply runs_step
      change some (TM2.stepAux (code rule (.inl (q,true,j))) _ _) = _
      simp only [code,dite_eq_left h,ite_true]
      have one := writeOne i (fun v => (rule q v).2 i) heads q (updatedBefore i.val p out)
      have original : updatedBefore i.val p out i = p i := by simp [updatedBefore]
      rw [original] at one
      change _ = (⟨_,_, memory (Function.update (updatedBefore i.val p out) i (out i))⟩ : (machine rule io start).Cfg) at one
      rw [updatedBefore_update] at one
      exact congrArg some one
    have more := writeAll rule io start q p heads i.succ
    rw [show n-j.val+1 = 1+(n-i.succ.val+1) by simp [i]; omega]
    exact runs_join step more
  · have complete : updatedBefore j.val p out = out := by
      funext k; simp [updatedBefore,show k.val < j.val by omega]
    change Runs _ (state _ _ _ _ _ (updatedBefore j.val p out)) _ _
    rw [complete, show n-j.val+1 = 1 by omega]
    apply runs_step
    change some (TM2.stepAux (code rule (.inl (q,true,j))) _ _) = _
    simp [code,h,TM2.stepAux,state,out]
    rfl
termination_by n-j.val

def configuration (rule : TapeRule n Q) (io : Fin n) (start : Q) (s : Q ⊕ Bool)
    (p : Fin n → TapePair) (heads : Fin n → Option Bool) : (machine rule io start).Cfg :=
  state rule io start (enter s) (heads,none) p

theorem ordinary (rule : TapeRule n Q) (io : Fin n) (start q : Q) (p : Fin n → TapePair) (heads : Fin n → Option Bool) :
    let after := outerStep rule q p
    Runs (machine rule io start) (configuration rule io start (.inl q) p heads)
      (configuration rule io start after.1 after.2 (fun i => tapeHead (p i))) (2*n+2) := by
  have run := runs_join (readAll rule io start q p (heads,none) 0)
    (by simpa [before_zero] using writeAll rule io start q p (fun i => tapeHead (p i)) 0)
  simpa [configuration,enter,outerStep,before_zero,two_mul,Nat.add_assoc,Nat.add_left_comm,Nat.add_comm] using run

theorem ordinary_prefix (rule : TapeRule n Q) (io : Fin n) (start : Q) (steps : ℕ)
    (s : Q ⊕ Bool) (p : Fin n → TapePair) (heads : Fin n → Option Bool)
    (out : (Q ⊕ Bool) × (Fin n → TapePair)) (run : ordinaryPrefix rule steps (s,p) = some out) :
    ∃ lastHeads, Runs (machine rule io start) (configuration rule io start s p heads)
      (configuration rule io start out.1 out.2 lastHeads) (steps*(2*n+2)) := by
  induction steps generalizing s p heads with
  | zero =>
    cases Option.some.inj run
    rw [Nat.zero_mul]
    exact ⟨heads,rfl⟩
  | succ k ih =>
    cases s with
    | inr verdict => contradiction
    | inl q =>
      obtain ⟨last,tail⟩ := ih _ _ (fun i => tapeHead (p i)) run
      refine ⟨last, ?_⟩
      rw [Nat.succ_mul,Nat.add_comm]
      exact runs_join (ordinary rule io start q p heads) tail

theorem resources (rule : TapeRule n Q) (io : Fin n) (start : Q) :
    controlSize (machine rule io start) ≤ controlBound n (Fintype.card Q) ∧
    ∀ (steps : ℕ) (s : Q ⊕ Bool) (p : Fin n → TapePair) (heads : Fin n → Option Bool) out,
      ordinaryPrefix rule steps (s,p) = some out →
      ∃ lastHeads, Runs (machine rule io start) (configuration rule io start s p heads)
        (configuration rule io start out.1 out.2 lastHeads) (steps*(2*n+2)) :=
  ⟨control rule io start, ordinary_prefix rule io start⟩

end ProtogaLattice.Exec.IVC.LaneCost.KeyOracleOuterStep
