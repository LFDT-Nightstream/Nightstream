import ProtogaLattice.Implementation.Machines.Tapes.PhysicalTapeSequence

/-! # Repeating a bit-tape subroutine until its output tag signals completion -/

namespace ProtogaLattice.Protocols.IVC.PhysicalTapeLoop
open Turing TypedSubroutine FanoutScan
variable (M : TM2ComputableAux (Option Bool) Bool)

inductive Phase | dispatch | reverse | reload deriving DecidableEq
instance : Fintype Phase := ⟨{.dispatch,.reverse,.reload},by intro p; cases p <;> decide⟩
abbrev K := M.tm.K ⊕ Unit
abbrev L := M.tm.Λ ⊕ Phase
abbrev V := M.tm.σ ⊕ Option Bool
abbrev Γ : K M → Type | .inl k => M.tm.Γ k | .inr _ => Bool
abbrev scratch : K M := .inr ()
abbrev source : K M := .inl M.tm.k₀
abbrev sink : K M := .inl M.tm.k₁
abbrev Code := TM2.Stmt (Γ M) (L M) (V M)
def value : V M → Option Bool := Sum.elim (fun _ => none) id

def call : Call M.tm.K (Γ M) M.tm.Λ M.tm.σ (L M) (V M) where
  stack := Sum.inl
  label := Sum.inl
  resume := .inr .dispatch
  state := Sum.inl
  localState := Sum.elim id (fun _ => M.tm.initialState)
  local_state := fun _ => rfl

def reverse : Code M :=
  transfer (sink M) (fun x => .inr (x.map M.outputAlphabet)) (fun v => (value M v).map M.outputAlphabet.symm)
    (collectEmit (sink M) (scratch M) (fun v => M.outputAlphabet.symm ((value M v).getD false))
      M.outputAlphabet none (.inr .reverse))
    (.push (source M) (fun _ => M.inputAlphabet.symm none) (.goto fun _ => .inr .reload))

def reload : Code M :=
  transfer (scratch M) Sum.inr (value M)
    (collectEmit (scratch M) (source M) (fun v => (value M v).getD false)
      (fun b => M.inputAlphabet.symm (some b)) none (.inr .reload))
    (.load (fun _ => .inl M.tm.initialState) (.goto fun _ => .inl M.tm.main))

def code : L M → Code M
  | .inl l => (call M).code (M.tm.m l)
  | .inr .dispatch =>
    .pop (sink M) (fun _ b => .inr (b.map M.outputAlphabet))
      (.branch (fun v => (value M v).getD false) (.goto fun _ => .inr .reverse)
        (.load (fun _ => .inl M.tm.initialState) .halt))
  | .inr .reverse => reverse M
  | .inr .reload => reload M

abbrev machine : TM2ComputableAux (Option Bool) Bool where
  tm := { K := K M, kFin := by letI := M.tm.kFin; infer_instance
          k₀ := source M,k₁ := sink M,Γ := Γ M,Γk₀Fin := M.tm.Γk₀Fin,
          Λ := L M, ΛFin := by letI := M.tm.ΛFin; infer_instance
          main := .inl M.tm.main,σ := V M, σFin := by letI := M.tm.σFin; infer_instance
          initialState := .inl M.tm.initialState,m := code M}
  inputAlphabet := M.inputAlphabet
  outputAlphabet := M.outputAlphabet

def saved (localMem : ∀ k, List (M.tm.Γ k)) (bits : List Bool) : ∀ k, List (Γ M k)
  | .inl k => localMem k
  | .inr _ => bits

def memory : (call M).Memory where
  extend := fun stk => saved M stk []
  stack_eq := fun _ _ => rfl
  update_eq := by
    intro stk k w
    funext j
    rcases j with i | u
    · by_cases h : i = k
      · subst i; simp [call,saved,Function.update]; rfl
      · simp [call,saved,Function.update,h]; rfl
    · simp [call,saved,Function.update]

theorem simulate {xs : List (Option Bool)} {out : List Bool} {n : ℕ}
    (run : TM2OutputsInTime M.tm (xs.map M.inputAlphabet.symm) (some (out.map M.outputAlphabet.symm)) n) :
    (flip bind (machine M).tm.step)^[run.steps]
      (some ((call M).config (memory M) (initList M.tm (xs.map M.inputAlphabet.symm)))) =
      some ((call M).config (memory M) (haltList M.tm (out.map M.outputAlphabet.symm))) :=
  (call M).run (memory M) M.tm.m (code M) (fun _ => rfl) run.steps run.evals_in_steps

open PhysicalTapeFanout (inMem outMem)

def returned (bits : List Bool) :=
  (call M).config (memory M) (haltList M.tm (bits.map M.outputAlphabet.symm))

theorem pop_sink (bit : Bool) (bits : List Bool) :
    Function.update (saved M (outMem M.tm ((bit :: bits).map M.outputAlphabet.symm)) []) (sink M)
      (bits.map M.outputAlphabet.symm) = saved M (outMem M.tm (bits.map M.outputAlphabet.symm)) [] := by
  funext k
  rcases k with j | u
  · by_cases h : j = M.tm.k₁
    · subst j; simp [sink,saved,outMem,haltList,Function.update]
    · simp [sink,saved,outMem,haltList,Function.update,h]
  · simp [sink,saved,Function.update]

theorem start (xs : List (Option Bool)) :
    initList (machine M).tm (xs.map M.inputAlphabet.symm) = (call M).config (memory M)
      (initList M.tm (xs.map M.inputAlphabet.symm)) := by
  apply congrArg (TM2.Cfg.mk _ _)
  funext k
  rcases k with j | u
  · by_cases h : j = M.tm.k₀
    · subst j; simp [initList,machine,source,call,memory,saved]
    · simp [initList,machine,source,call,memory,saved,h]
  · rfl

theorem halt (xs : List Bool) : haltList (machine M).tm (xs.map M.outputAlphabet.symm) =
    ⟨none,.inl M.tm.initialState,saved M (outMem M.tm (xs.map M.outputAlphabet.symm)) []⟩ := by
  apply congrArg (TM2.Cfg.mk _ _)
  funext k
  rcases k with j | u
  · by_cases h : j = M.tm.k₁
    · subst j; simp [haltList,machine,sink,outMem,saved]
    · simp [haltList,machine,sink,outMem,saved,h]
  · rfl

theorem dispatch (b : Bool) (xs : List Bool) :
    (machine M).tm.step (returned M (b::xs)) = some (if b then
      point (.inr .reverse) (.inr (some true)) (saved M (outMem M.tm (xs.map M.outputAlphabet.symm)) [])
      else haltList (machine M).tm (xs.map M.outputAlphabet.symm)) := by
  change some (TM2.stepAux (code M (.inr .dispatch)) (.inl M.tm.initialState)
    (saved M (outMem M.tm ((b :: xs).map M.outputAlphabet.symm)) [])) = _
  have top : saved M (outMem M.tm ((b::xs).map M.outputAlphabet.symm)) [] (sink M) =
      (b::xs).map M.outputAlphabet.symm := by simp [saved,sink,outMem,haltList]
  simp only [code,TM2.stepAux]
  rw [top]
  simp only [List.map_cons,List.head?_cons,List.tail_cons,Option.map_some,Equiv.apply_symm_apply,
    value,Sum.elim_inr,id_eq,Option.getD_some]
  rw [← List.map_cons,pop_sink]
  cases b
  · exact congrArg some (halt M xs).symm
  · rfl

theorem reverse_memory (xs : List (M.tm.Γ M.tm.k₁)) (ys : List Bool) :
    collectMemory (sink M) (scratch M) (fun _ => []) xs ys = saved M (outMem M.tm xs) ys := by
  funext k
  rcases k with j | u
  · by_cases h : j = M.tm.k₁
    · subst j; simp [collectMemory,sink,saved,outMem,haltList,Function.update]
    · simp [collectMemory,sink,scratch,saved,outMem,haltList,Function.update,h]
  · cases u; rfl

theorem reload_memory (xs : List Bool) (ys : List (M.tm.Γ M.tm.k₀)) :
    collectMemory (scratch M) (source M) (fun _ => []) xs ys = saved M (inMem M.tm ys) xs := by
  funext k
  rcases k with j | u
  · by_cases h : j = M.tm.k₀
    · subst j; simp [collectMemory,source,scratch,saved,inMem,initList,Function.update]
    · simp [collectMemory,source,scratch,saved,inMem,initList,Function.update,h]
  · cases u; rfl

theorem separator (bits : List Bool) :
    Function.update (saved M (outMem M.tm []) bits) (source M) [M.inputAlphabet.symm none] =
      saved M (inMem M.tm [M.inputAlphabet.symm none]) bits := by
  funext k
  rcases k with j | u
  · by_cases hi : j = M.tm.k₀
    · subst j; simp [source,saved,inMem,initList,Function.update]
    · by_cases ho : j = M.tm.k₁
      · subst j; simp [source,saved,inMem,outMem,haltList,initList,Function.update,hi]
      · simp [source,saved,inMem,outMem,haltList,initList,Function.update,hi,ho]
  · rfl

def middle (xs : List Bool) := point (Sum.inr Phase.reload : L M) (.inr none : V M)
  (saved M (inMem M.tm [M.inputAlphabet.symm none]) xs.reverse)

theorem reverse_run (xs : List Bool) :
    (flip bind (machine M).tm.step)^[xs.length+1]
      (some (point (.inr .reverse) (.inr (some true))
        (saved M (outMem M.tm (xs.map M.outputAlphabet.symm)) []))) = some (middle M xs) := by
  have h := collect (sink M) (scratch M) (code M) (.inr .reverse)
    (.push (source M) (fun _ => M.inputAlphabet.symm none) (.goto fun _ => .inr .reload))
    (fun x => .inr (x.map M.outputAlphabet)) (fun v => (value M v).map M.outputAlphabet.symm)
    (fun x => by cases x <;> simp [value])
    (fun v => M.outputAlphabet.symm ((value M v).getD false)) (fun _ => by simp [value])
    M.outputAlphabet none (by intro eq; cases eq) rfl (fun _ => []) (xs.map M.outputAlphabet.symm) [] (.inr (some true))
  have clean : saved M (outMem M.tm []) xs.reverse (source M) = [] := by
    have sep : M.tm.k₀ ≠ M.tm.k₁ := by
      intro eqn
      have hcard := Nat.card_congr (M.inputAlphabet.symm.trans ((Equiv.cast (congrArg M.tm.Γ eqn)).trans M.outputAlphabet))
      simp [Nat.card_eq_fintype_card] at hcard
    simp [saved,source,outMem,haltList,sep]
  simp only [reverse_memory,List.length_map,Option.toList_none,List.nil_append,List.append_nil,
    ← List.map_reverse,List.flatMap_map,Equiv.apply_symm_apply,List.flatMap_singleton',TM2.stepAux,clean] at h
  erw [separator M xs.reverse] at h
  exact h

theorem reload_run (xs : List Bool) :
    (flip bind (machine M).tm.step)^[xs.length+1] (some (middle M xs)) =
      some (initList (machine M).tm ((machineInput xs []).map M.inputAlphabet.symm)) := by
  have h := collect (scratch M) (source M) (code M) (.inr .reload)
    (.load (fun _ => .inl M.tm.initialState) (.goto fun _ => .inl M.tm.main))
    Sum.inr (value M) (fun _ => rfl) (fun v => (value M v).getD false) (fun _ => rfl)
    (fun b => M.inputAlphabet.symm (some b)) none (by intro eq; cases eq) rfl (fun _ => [])
    xs.reverse [M.inputAlphabet.symm none] (.inr none)
  have pack : xs.flatMap (fun b => [M.inputAlphabet.symm (some b)]) ++ [M.inputAlphabet.symm none] =
      (machineInput xs []).map M.inputAlphabet.symm := by
    rw [← List.map_eq_flatMap]
    simp [machineInput,List.map_map,Function.comp_def]
  simp only [List.length_reverse,List.reverse_reverse,Option.toList_none,List.nil_append,reload_memory,TM2.stepAux] at h
  erw [pack] at h
  rw [start]
  exact h

theorem restart (xs : List Bool) :
    (flip bind (machine M).tm.step)^[2*xs.length+3] (some (returned M (true :: xs))) =
      some (initList (machine M).tm ((machineInput xs []).map M.inputAlphabet.symm)) := by
  rw [show 2*xs.length+3 = ((xs.length+1)+(xs.length+1))+1 by omega,Function.iterate_succ_apply]
  change (flip bind (machine M).tm.step)^[_] ((machine M).tm.step (returned M _)) = _
  rw [Function.iterate_add_apply,dispatch]; erw [reverse_run,reload_run]

inductive Trace : List Bool → List Bool → ℕ → Prop where
  | stop {input output : List Bool} {t : ℕ} (run : TM2OutputsInTime M.tm
      ((machineInput input []).map M.inputAlphabet.symm) (some ((false :: output).map M.outputAlphabet.symm)) t) :
      Trace input output (t+1)
  | again {input next output : List Bool} {t rest : ℕ} (run : TM2OutputsInTime M.tm
      ((machineInput input []).map M.inputAlphabet.symm) (some ((true :: next).map M.outputAlphabet.symm)) t)
      (tail : Trace next output rest) : Trace input output (t+(2*next.length+3)+rest)

theorem outputs {input out : List Bool} {budget : ℕ} (trace : Trace M input out budget) :
    Nonempty (TM2OutputsInTime (machine M).tm ((machineInput input []).map M.inputAlphabet.symm)
      (some (out.map M.outputAlphabet.symm)) budget) := by
  induction trace with
  | stop run =>
    refine ⟨{steps := 1 + run.steps, steps_le_m := by have := run.steps_le_m; omega, evals_in_steps := ?_}⟩
    rw [Function.iterate_add_apply,start,simulate M run]
    exact dispatch M false _
  | @again input next out t rest run tail ih =>
    obtain ⟨finish⟩ := ih
    refine ⟨{ steps := finish.steps + (2*next.length+3) + run.steps
              steps_le_m := by have := run.steps_le_m; have := finish.steps_le_m; omega
              evals_in_steps := ?_ }⟩
    rw [Function.iterate_add_apply,start M (machineInput input []),simulate M run]
    erw [Function.iterate_add_apply,restart,finish.evals_in_steps]

end ProtogaLattice.Protocols.IVC.PhysicalTapeLoop
