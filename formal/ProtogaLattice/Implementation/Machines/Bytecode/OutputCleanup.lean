import ProtogaLattice.Implementation.Machines.Bytecode.ByteBlockMap
import ProtogaLattice.Implementation.Machines.Bytecode.TypedControl

/-! # Clearing auxiliary stacks after a returning finite-machine computation -/

namespace ProtogaLattice.Protocols.IVC.OutputCleanup

open Turing BytePipeline.BlockMap
variable (m : FinTM2)
attribute [local instance] FinTM2.kDecidableEq FinTM2.kFin FinTM2.ΛFin FinTM2.σFin

private abbrev Reg := m.σ ⊕ Bool
private abbrev Code := TM2.Stmt m.Γ (Option m.Λ) (Reg m)
private abbrev Stacks := ∀ k, List (m.Γ k)

private def call : TypedSubroutine.Call m.K m.Γ m.Λ m.σ (Option m.Λ) (Reg m) where
  stack := id
  label := some
  resume := none
  state := .inl
  localState := Sum.elim id (fun _ => m.initialState)
  local_state _ := rfl

private def memory : (call m).Memory where
  extend := id
  stack_eq _ _ := rfl
  update_eq _ _ _ := rfl

private def sweep : List m.K → Code m
  | [] => .load (fun _ => .inl m.initialState) .halt
  | k::ks => .pop k (fun _ x => .inr x.isSome)
      (.branch (Sum.elim (fun _ => false) id) (.goto fun _ => none) (sweep ks))

def machine (order : List m.K) : FinTM2 where
  K := m.K
  k₀ := m.k₀
  k₁ := m.k₁
  Γ := m.Γ
  Γk₀Fin := m.Γk₀Fin
  Λ := Option m.Λ
  main := some m.main
  σ := Reg m
  initialState := .inl m.initialState
  m
    | some l => (call m).code (m.m l)
    | none => sweep m order

noncomputable def auxiliaries := (Finset.univ.erase m.k₁).toList

def residual (st : Stacks m) := ∑ k ∈ Finset.univ.erase m.k₁, (st k).length

private theorem remove_one (st : Stacks m) (k : m.K) (aux : k ≠ m.k₁) (x : m.Γ k) (xs)
    (at_k : st k = x::xs) : residual m (Function.update st k xs)+1 = residual m st := by
  let auxs := Finset.univ.erase m.k₁
  have hk : k ∈ auxs := Finset.mem_erase.mpr ⟨aux,Finset.mem_univ _⟩
  have rest : (∑ j ∈ auxs.erase k, (Function.update st k xs j).length) =
      ∑ j ∈ auxs.erase k, (st j).length := by
    apply Finset.sum_congr rfl
    intro j hj
    rw [Function.update_of_ne (Finset.mem_erase.mp hj).1]
  unfold residual
  rw [← Finset.sum_erase_add _ _ hk,← Finset.sum_erase_add auxs (fun j => (st j).length) hk]
  rw [rest,Function.update_self,at_k,List.length_cons]; omega

private theorem scan (ks : List m.K) (st : Stacks m) (v : Reg m) :
    let next := TM2.stepAux (sweep m ks) v st
    ((∀ k ∈ ks, st k = []) ∧ next = ⟨none,.inl m.initialState,st⟩) ∨
    ∃ k ∈ ks, ∃ x xs, st k = x::xs ∧ next = ⟨some none,.inr true,Function.update st k xs⟩ := by
  induction ks generalizing v with
  | nil => exact .inl ⟨by simp,rfl⟩
  | cons k ks ih =>
    cases hx : st k with
    | cons x xs =>
      exact .inr ⟨k,List.mem_cons_self,x,xs,hx,by simp [sweep,TM2.stepAux,hx]⟩
    | nil =>
      have reset : Function.update st k [] = st := by rw [← hx,Function.update_eq_self]
      dsimp only
      simp only [sweep,TM2.stepAux,hx,List.head?_nil,Option.isSome_none,List.tail_nil,reset,Sum.elim_inr,id_eq,Bool.cond_false]
      rcases ih (.inr false) with ⟨empty,h⟩ | ⟨j,hj,x,xs,hx,h⟩
      · exact .inl ⟨fun i hi => (List.mem_cons.mp hi).elim (fun e => e ▸ hx) (empty i),h⟩
      · exact .inr ⟨j,List.mem_cons_of_mem _ hj,x,xs,hx,h⟩

private theorem finish (st : Stacks m) (v : Reg m) :
    let tm := machine m (auxiliaries m)
    Runs tm ⟨some none,v,st⟩ (haltList tm (st m.k₁)) (residual m st+1) := by
  induction n : residual m st using Nat.strong_induction_on generalizing st v with
  | ind total ih =>
    let tm := machine m (auxiliaries m)
    rcases scan m (auxiliaries m) st v with ⟨empty,done_⟩ | ⟨k,hk,x,xs,at_k,step⟩
    · have zero : residual m st = 0 := by
        apply Finset.sum_eq_zero
        intro k hk
        rw [empty k (Finset.mem_toList.mpr hk),List.length_nil]
      rw [← n,zero]
      apply runs_step
      change some (TM2.stepAux _ _ _) = _
      erw [done_]
      apply congrArg some
      apply congrArg (TM2.Cfg.mk _ _)
      funext k
      by_cases e : k=m.k₁
      · subst k; simp [machine]; rfl
      · have h := empty k (Finset.mem_toList.mpr (Finset.mem_erase.mpr ⟨e,Finset.mem_univ _⟩))
        simpa [haltList,machine,e] using h
    · have ne := (Finset.mem_erase.mp (Finset.mem_toList.mp hk)).1
      have cost := remove_one m st k ne x xs at_k
      have tail := ih (residual m (Function.update st k xs)) (by omega) (Function.update st k xs) (.inr true) rfl
      rw [Function.update_of_ne (Ne.symm ne)] at tail
      have pop : tm.step ⟨some none,v,st⟩ = some ⟨some none,.inr true,Function.update st k xs⟩ := congrArg some step
      exact (show 1+(residual m (Function.update st k xs)+1) = total+1 by omega) ▸ runs_join (runs_step pop) tail

private def volume (st : Stacks m) := ∑ k, (st k).length

private theorem volume_update (st : Stacks m) (k : m.K) (w : List (m.Γ k)) :
    volume m (Function.update st k w) + (st k).length = volume m st + w.length := by
  have hk : k ∈ (Finset.univ : Finset m.K) := Finset.mem_univ _
  have other : (∑ j ∈ Finset.univ.erase k, (Function.update st k w j).length) =
      ∑ j ∈ Finset.univ.erase k, (st j).length := by
    apply Finset.sum_congr rfl
    intro j hj
    rw [Function.update_of_ne (Finset.mem_erase.mp hj).1]
  unfold volume
  rw [← Finset.sum_erase_add _ _ hk,← Finset.sum_erase_add _ (fun j => (st j).length) hk,
    other,Function.update_self]
  omega

def pushes : m.Stmt → ℕ
  | .push _ _ k => pushes k + 1
  | .peek _ _ k | .pop _ _ k | .load _ k => pushes k
  | .branch _ k l => max (pushes k) (pushes l)
  | .goto _ | .halt => 0

def maxPushes := Finset.univ.sup (fun l => pushes m (m.m l))

private theorem growth (s : m.Stmt) (v : m.σ) (st : Stacks m) :
    volume m (TM2.stepAux s v st).stk ≤ volume m st + pushes m s := by
  induction s generalizing v st with
  | push k f s ih =>
    have h := ih v (Function.update st k (f v::st k))
    have u := volume_update m st k (f v::st k)
    simp only [List.length_cons] at u
    change _ ≤ _ + (pushes m s+1); exact h.trans (by omega)
  | pop k f s ih =>
    have h := ih (f v (st k).head?) (Function.update st k (st k).tail)
    have u := volume_update m st k (st k).tail
    rw [List.length_tail] at u
    exact h.trans (by change _ ≤ _ + pushes m s; omega)
  | peek k f s ih => exact ih _ _
  | load f s ih => exact ih _ _
  | branch f s t hs ht =>
    change volume m (cond (f v) (TM2.stepAux s v st) (TM2.stepAux t v st)).stk ≤ _ + max _ _
    cases f v
    · exact (ht v st).trans (Nat.add_le_add_left (le_max_right _ _) _)
    · exact (hs v st).trans (Nat.add_le_add_left (le_max_left _ _) _)
  | goto | halt => exact Nat.le_refl _

private theorem run_growth {x y : m.Cfg} (t : ℕ) (run : Runs m x y t) :
    volume m y.stk ≤ volume m x.stk + t*maxPushes m := by
  induction t generalizing x with
  | zero => cases Option.some.inj run; simp
  | succ t ih =>
    rw [Runs,Function.iterate_succ_apply] at run
    rcases x with ⟨_|l,v,st⟩
    · have fixed := Function.iterate_fixed (f := flip bind m.step) (x := none) rfl t
      change (flip bind m.step)^[t] none = some y at run
      rw [fixed] at run; contradiction
    · change (flip bind m.step)^[t] (some (TM2.stepAux (m.m l) v st)) = _ at run
      have h := ih run
      have localBound := growth m (m.m l) v st
      have limit : pushes m (m.m l) ≤ maxPushes m := Finset.le_sup (f := fun i => pushes m (m.m i)) (Finset.mem_univ l)
      change _ ≤ volume m st + (t+1)*maxPushes m
      rw [Nat.succ_mul]; omega

private theorem initial_volume (input : List (m.Γ m.k₀)) :
    volume m (initList m input).stk = input.length := by
  unfold volume
  rw [Finset.sum_eq_single m.k₀]
  · simp [initList]
  · intro k _ h; simp [initList,h]
  · simp

theorem output_length {input : List (m.Γ m.k₀)} {output : List (m.Γ m.k₁)} {t : ℕ}
    (run : TM2OutputsInTime m input (some output) t) : output.length ≤ input.length + t*maxPushes m := by
  have size := run_growth m run.steps run.evals_in_steps
  rw [initial_volume] at size
  have le := Finset.single_le_sum (fun (k : m.K) _ => Nat.zero_le (((haltList m output).stk k).length)) (Finset.mem_univ m.k₁)
  change ((haltList m output).stk m.k₁).length ≤ volume m (haltList m output).stk at le
  simpa [haltList] using le.trans (size.trans (Nat.add_le_add_left (Nat.mul_le_mul_right _ run.steps_le_m) _))

theorem clean_return {input : List (m.Γ m.k₀)} {final : m.Cfg} {t : ℕ}
    (run : Runs m (initList m input) final t) (stopped : final.l = none) :
    let tm := machine m (auxiliaries m)
    let bits := final.stk m.k₁
    Runs tm (initList tm input) (haltList tm bits) (t + residual m final.stk + 1) ∧
      Nonempty (TM2OutputsInTime tm input (some bits) (input.length + t*(maxPushes m+1) + 1)) := by
  let tm := machine m (auxiliaries m)
  have body := (call m).run (memory m) m.m tm.m (fun _ => rfl) t run
  change Runs tm (initList tm input) ((call m).config (memory m) final) t at body
  rcases final with ⟨l,v,st⟩
  change l = none at stopped
  subst l
  have exactRun := runs_join body (finish m st (.inl v))
  rw [← Nat.add_assoc] at exactRun
  refine ⟨exactRun,⟨{steps := _,evals_in_steps := exactRun,steps_le_m := ?_}⟩⟩
  have size := run_growth m t run
  have le : residual m st ≤ volume m st :=
    Finset.sum_le_sum_of_subset_of_nonneg (Finset.erase_subset ..) (by intros; exact Nat.zero_le _)
  rw [initial_volume] at size
  change volume m st ≤ _ at size
  rw [Nat.mul_add,Nat.mul_one]; omega

theorem control (order : List m.K) :
    controlSize (machine m order) = controlSize m + 3*order.length + 5 := by
  let tm := machine m order
  have sweepSize (ks : List m.K) : statementSize tm (sweep m ks) = 3*ks.length + 2 := by
    induction ks with
    | nil => rfl
    | cons k ks ih => change 1+(1+1+statementSize tm (sweep m ks)) = _; rw [ih,List.length_cons]; omega
  have code (l : m.Λ) : statementSize tm (tm.m (some l)) = statementSize m (m.m l) :=
    (TypedSubroutine.nodes_eq tm _).trans (((call m).nodes_code _).trans (TypedSubroutine.nodes_eq m _).symm)
  unfold controlSize
  change Nat.card (m.σ ⊕ Bool) + Nat.card (Option m.Λ) + Nat.card m.K + _ +
    (∑ l : Option m.Λ, statementSize tm (tm.m l)) = _
  rw [Fintype.sum_option]
  simp only [code,Nat.card_sum,show Nat.card Bool = 2 by rw [Nat.card_eq_fintype_card]; decide]
  have labs : Nat.card (Option m.Λ) = Nat.card m.Λ + 1 := by simp [Nat.card_eq_fintype_card]
  rw [labs]
  change _ + (_ + (1 : ℕ)) + _ + _ + (statementSize tm (sweep m order) + _) = _
  rw [sweepSize]
  change _ + _ + _ + (∑ k, Nat.card (m.Γ k)) + _ = _
  omega

theorem control_bound :
    controlSize (machine m (auxiliaries m)) ≤ 4*controlSize m+5 := by
  have h : (auxiliaries m).length ≤ Nat.card m.K := by
    simp only [auxiliaries,Finset.length_toList,Nat.card_eq_fintype_card]
    exact (Finset.card_le_card (Finset.erase_subset ..)).trans_eq Finset.card_univ
  have stackCount : Nat.card m.K ≤ controlSize m := by unfold controlSize; omega
  rw [control]; omega

theorem maxPushes_le : maxPushes m ≤ controlSize m := by
  apply Finset.sup_le
  intro l _
  have nodesBound (s : m.Stmt) : pushes m s ≤ statementSize m s := by
    induction s <;> simp_all only [pushes,statementSize] <;> omega
  have code := Finset.single_le_sum (f := fun j => statementSize m (m.m j))
    (fun _ _ => Nat.zero_le _) (Finset.mem_univ l)
  unfold controlSize
  exact (nodesBound _).trans (code.trans (Nat.le_add_left _ _))

end ProtogaLattice.Protocols.IVC.OutputCleanup
