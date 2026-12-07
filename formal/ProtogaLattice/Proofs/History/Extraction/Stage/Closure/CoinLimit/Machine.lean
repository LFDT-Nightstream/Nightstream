import ProtogaLattice.Proofs.History.Extraction.Stage.Closure.CoinLimit.Code

/-! # Simulation of the encoded stage machines

DR-018 A4, HyperNova Lemma 18. The compiled program preserves machine steps and external alphabet maps. The simulator leaves a halted configuration in place through the remaining time budget.
-/

namespace ProtogaLattice.Exec.IVC.AdaptiveFoldGame.StageCoinClosureLimit.Code

open Protocols.IVC Turing

abbrev Configuration (C : ℕ) := TM2.Cfg (fun _ : U C => U C) (U C) (U C)

def Stacks {tm : FinTM2} {C : ℕ} (n : Names tm C) (a : ∀ k, List (tm.Γ k))
    (b : U C → List (U C)) : Prop := ∀ k, b (n.stack k) = (a k).map (n.symbol k)

def Tracks {tm : FinTM2} {C : ℕ} (n : Names tm C) (a : tm.Cfg) (b : Configuration C) : Prop :=
  b.l = a.l.map n.label ∧ b.var = n.state a.var ∧ Stacks n a.stk b.stk

theorem update_stacks {tm : FinTM2} {C : ℕ} {n : Names tm C} {a b} (h : Stacks n a b)
    (k : tm.K) (xs : List (tm.Γ k)) : Stacks n (Function.update a k xs)
      (Function.update b (n.stack k) (xs.map (n.symbol k))) := by
  intro j
  by_cases e : j = k
  · subst j; simp
  · simp [Function.update_of_ne e, Function.update_of_ne (n.stack.injective.ne e),h j]

theorem stepAux {tm : FinTM2} {C : ℕ} (n : Names tm C) (s : tm.Stmt) (v : tm.σ)
    {a b} (h : Stacks n a b) : Tracks n (TM2.stepAux s v a)
      (TM2.stepAux (rename n s) (n.state v) b) := by
  induction s generalizing v a b with
  | push k f t ih =>
    simp only [rename,TM2.stepAux,lift₁_apply,h k]
    exact ih _ (update_stacks h k (f v :: a k))
  | peek k f t ih =>
    simp only [rename,TM2.stepAux,h k,List.head?_map,lift₂_apply]
    exact ih _ h
  | pop k f t ih =>
    have tail : ((a k).map (n.symbol k)).tail = (a k).tail.map (n.symbol k) := by cases a k <;> rfl
    simp only [rename,TM2.stepAux,h k,List.head?_map,lift₂_apply,tail]
    exact ih _ (update_stacks h k (a k).tail)
  | load f t ih => simpa [rename,TM2.stepAux] using ih (f v) h
  | branch f t u ht hu =>
    simp only [rename,TM2.stepAux,liftTest_apply]
    cases f v <;> simp [ht v h,hu v h]
  | goto f => simp [rename,TM2.stepAux,Tracks,h]
  | halt => simp [rename,TM2.stepAux,Tracks,h]

def Program.start {C : ℕ} (P : Program C) (x : List (Option Bool)) : Configuration C :=
  ⟨some P.main,P.initial,fun j => if j = P.inputStack then x.map P.input else []⟩

def Program.next {C : ℕ} (P : Program C) (a : Configuration C) : Configuration C :=
  match a.l with
  | some l => TM2.stepAux (P.stmt l) a.var a.stk
  | none => a

theorem start_tracks {C : ℕ} (M : TM2ComputableAux (Option Bool) Bool) (n : Names M.tm C)
    (x : List (Option Bool)) : Tracks n
      (initList M.tm (x.map M.inputAlphabet.symm)) ((compile M n).start x) := by
  refine ⟨rfl,rfl,fun j => ?_⟩
  by_cases e : j = M.tm.k₀
  · subst j
    simp [Program.start,compile,initList,List.map_map,Function.comp_def]
  · simp [Program.start,compile,initList,e,n.stack.injective.ne e]

def OptionTracks {tm : FinTM2} {C : ℕ} (n : Names tm C) (a : Option tm.Cfg) (b : Configuration C) : Prop :=
  ∀ x, a = some x → Tracks n x b

theorem next_tracks {C : ℕ} (M : TM2ComputableAux (Option Bool) Bool) (n : Names M.tm C)
    (bound : controlSize M.tm ≤ C) {a b} (h : OptionTracks n a b) :
    OptionTracks n ((flip bind M.tm.step) a) ((compile M n).next b) := by
  intro z e
  cases a with
  | none => cases e
  | some a =>
    obtain ⟨hl,hv,hs⟩ := h a rfl
    obtain ⟨l,v,st⟩ := a
    cases l with
    | none => cases e
    | some l =>
      change some (TM2.stepAux (M.tm.m l) v st) = some z at e
      apply Option.some.inj at e
      subst z
      change b.l = some (n.label l) at hl
      simp only [Program.next,hl,compiled_stmt M n bound,hv]
      exact stepAux n _ v hs

theorem iter_tracks {C : ℕ} (M : TM2ComputableAux (Option Bool) Bool) (n : Names M.tm C)
    (bound : controlSize M.tm ≤ C) {a b} (h : OptionTracks n a b) (d : ℕ) :
    OptionTracks n ((flip bind M.tm.step)^[d] a)
      ((compile M n).next^[d] b) := by
  induction d with
  | zero => exact h
  | succ d ih => simpa only [Function.iterate_succ_apply'] using next_tracks M n bound ih

def Program.outputStackAt {C : ℕ} (P : Program C) (x : List Bool) (time : ℕ) : List (U C) :=
  (P.next^[time] (P.start (machineInput x []))).stk P.outputStack

theorem output_stack {C : ℕ} {p : MachineProfile} {run : Run (fun _ => 0)}
    (cert : ExpectedTime p.time (fun _ => 0) run) (bound : controlSize cert.machine.tm ≤ C)
    (n : Names cert.machine.tm C) (x : List Bool) :
    (compile cert.machine n).outputStackAt x (p.time.eval x.length) =
      (run x Fin.elim0).map (compile cert.machine n).output := by
  let M := cert.machine
  let P := compile M n
  let y := run x Fin.elim0
  let t := p.time.eval x.length
  obtain ⟨w⟩ := cert.computes x Fin.elim0
  have ht : w.steps ≤ t := by
    apply w.steps_le_m.trans
    have h := cert.expected x
    simp only [Fintype.sum_unique, pow_zero, mul_one] at h
    exact (congrArg (cert.steps x) (Subsingleton.elim Fin.elim0 _)).le.trans h
  have tracks := iter_tracks M n bound (a := some (initList M.tm ((machineInput x []).map M.inputAlphabet.symm)))
    (b := P.start (machineInput x [])) (fun a e => by cases e; exact start_tracks M n _) w.steps
  have evaluated : (flip bind M.tm.step)^[w.steps]
      (some (initList M.tm ((machineInput x []).map M.inputAlphabet.symm))) =
      some (haltList M.tm (y.map M.outputAlphabet.symm)) := by
    simpa [M,y] using w.evals_in_steps
  obtain ⟨halt,_,output⟩ := tracks _ evaluated
  let last := P.next^[w.steps] (P.start (machineInput x []))
  have stopped : P.next last = last := by
    change last.l = none at halt
    simp [Program.next,halt]
  change (P.next^[t] (P.start (machineInput x []))).stk P.outputStack = y.map P.output
  rw [← Nat.sub_add_cancel ht,Function.iterate_add_apply]
  change (P.next^[t-w.steps] last).stk P.outputStack = _
  rw [Function.iterate_fixed stopped]
  simpa [last,P,M,compile,y,haltList,List.map_map,Function.comp_def] using output cert.machine.tm.k₁

end ProtogaLattice.Exec.IVC.AdaptiveFoldGame.StageCoinClosureLimit.Code
