import ProtogaLattice.Implementation.Machines.Tapes.PhysicalTapeLoop

/-! # Passing a public bit string and a private tape to a producer machine -/

namespace ProtogaLattice.Protocols.IVC.PrivateInput
open Turing PhysicalTapeLoop
open PhysicalTapeFanout (inMem)
variable (M : TM2ComputableAux (Option Bool) Bool)

private def stash : ℕ → Code M → Code M
  | 0,k => k
  | n+1,k => .pop (source M) (fun _ b => .inr (b.bind M.inputAlphabet))
    (.push (scratch M) (fun v => (value M v).getD false) (stash n k))

private def restore : ℕ → Code M → Code M
  | 0,k => k
  | n+1,k => .pop (scratch M) (fun _ b => .inr b)
    (.push (source M) (fun v => M.inputAlphabet.symm (some ((value M v).getD false))) (restore n k))

private def entry (n b : ℕ) : Code M :=
  stash M (n+b) (.pop (source M) (fun _ _ => .inr none)
    (restore M b (.push (source M) (fun _ => M.inputAlphabet.symm none)
      (restore M n (.load (fun _ => .inl M.tm.initialState) (.goto fun _ => .inl M.tm.main))))))

private def code (n b : ℕ) : L M → Code M
  | .inl l => (call M).code (M.tm.m l)
  | .inr .reverse => entry M n b
  | .inr _ => .load (fun _ => .inl M.tm.initialState) .halt

abbrev machine (n b : ℕ) : TM2ComputableAux (Option Bool) Bool where
  tm := {(PhysicalTapeLoop.machine M).tm with main := .inr .reverse, m := code M n b}
  inputAlphabet := M.inputAlphabet
  outputAlphabet := M.outputAlphabet

private def mem (xs : List (Option Bool)) (temp : List Bool) :=
  saved M (inMem M.tm (xs.map M.inputAlphabet.symm)) temp

private theorem setSource (xs ys : List (Option Bool)) (temp : List Bool) :
    Function.update (mem M xs temp) (source M) (ys.map M.inputAlphabet.symm) = mem M ys temp := by
  funext k
  rcases k with j | u
  · by_cases h : j = M.tm.k₀
    · subst j; simp [mem,saved,source,inMem,initList,Function.update]
    · simp [mem,saved,source,inMem,initList,Function.update,h]
  · rfl

private theorem setTemp (xs : List (Option Bool)) (temp other : List Bool) :
    Function.update (mem M xs temp) (scratch M) other = mem M xs other := by
  funext k
  rcases k with j | ⟨⟩
  · rfl
  · simp [mem,saved,scratch]

private theorem inputStack (xs : List (Option Bool)) (temp : List Bool) :
    mem M xs temp (source M) = xs.map M.inputAlphabet.symm := by simp [mem,source,saved,inMem,initList]

private theorem stash_step (xs : List Bool) (tail : List (Option Bool)) (temp : List Bool) (v : V M) (k : Code M)
    (reset : ∀ a b m, TM2.stepAux k a m = TM2.stepAux k b m) :
    TM2.stepAux (stash M xs.length k) v (mem M (xs.map some ++ tail) temp) =
      TM2.stepAux k v (mem M tail (xs.reverse ++ temp)) := by
  induction xs generalizing temp v with
  | nil => rfl
  | cons b bs ih =>
    simp only [List.length_cons,stash,List.map_cons,List.cons_append,TM2.stepAux,inputStack,List.head?_cons,
      List.tail_cons,Option.bind_some,Equiv.apply_symm_apply,value,Sum.elim_inr,id_eq,Option.getD_some]
    rw [setSource M _ (bs.map some ++ tail) temp]
    have push := setTemp M (bs.map some ++ tail) temp (b::temp)
    rw [show mem M (bs.map some ++ tail) temp (scratch M) = temp from rfl,push,ih,reset _ v]
    simp

private theorem restore_step (xs : List Bool) (tail : List (Option Bool)) (temp : List Bool) (v : V M) (k : Code M)
    (reset : ∀ a b m, TM2.stepAux k a m = TM2.stepAux k b m) :
    TM2.stepAux (restore M xs.length k) v (mem M tail (xs ++ temp)) =
      TM2.stepAux k v (mem M (xs.reverse.map some ++ tail) temp) := by
  induction xs generalizing tail v with
  | nil => rfl
  | cons b bs ih =>
    simp only [List.length_cons,restore,List.cons_append,TM2.stepAux]
    rw [show mem M tail (b :: (bs ++ temp)) (scratch M) = b :: (bs ++ temp) from rfl]
    simp only [List.head?_cons,List.tail_cons,value,Sum.elim_inr,id_eq,Option.getD_some]
    rw [setTemp M tail _ (bs ++ temp),inputStack]
    rw [show M.inputAlphabet.symm (some b) :: tail.map M.inputAlphabet.symm = (some b :: tail).map M.inputAlphabet.symm from rfl,
      setSource M tail (some b :: tail) _,ih,reset _ v]
    simp

private theorem handoff (xs coins : List Bool) :
    (machine M xs.length coins.length).tm.step (initList (machine M xs.length coins.length).tm
      ((machineInput (xs++coins) []).map M.inputAlphabet.symm)) =
      some ((call M).config (memory M) (initList M.tm ((machineInput xs coins).map M.inputAlphabet.symm))) := by
  have initial : (initList (machine M xs.length coins.length).tm
      ((machineInput (xs++coins) []).map M.inputAlphabet.symm)).stk = mem M (machineInput (xs++coins) []) [] := by
    funext k
    rcases k with j | u
    · by_cases h : j = M.tm.k₀
      · subst j; simp [machine,source,mem,saved,inMem,initList]
      · simp [machine,source,mem,saved,inMem,initList,h]
    · rfl
  change some (TM2.stepAux (entry M xs.length coins.length) _ (initList (machine M xs.length coins.length).tm
    ((machineInput (xs++coins) []).map M.inputAlphabet.symm)).stk) = _
  rw [initial]
  apply congrArg some
  simp only [entry,machineInput,List.map_nil,List.append_nil,← List.length_append]
  rw [stash_step M (xs++coins) [none] [] _ _ (fun _ _ _ => rfl)]
  simp only [List.reverse_append,List.append_nil,TM2.stepAux,inputStack,List.map_cons,List.map_nil,List.tail_cons]
  rw [show ([] : List (M.tm.Γ M.tm.k₀)) = ([] : List (Option Bool)).map M.inputAlphabet.symm from rfl,
    setSource M _ [] _]
  rw [←(show coins.reverse.length = coins.length from List.length_reverse),restore_step M coins.reverse [] xs.reverse _ _]
  · simp only [List.reverse_reverse,List.append_nil,TM2.stepAux,inputStack]
    rw [show M.inputAlphabet.symm none :: (coins.map some).map M.inputAlphabet.symm =
      (none :: coins.map some).map M.inputAlphabet.symm from rfl,setSource M _ _ _]
    have back := restore_step M xs.reverse (none :: coins.map some) [] (.inr none)
      (.load (fun _ => .inl M.tm.initialState) (.goto fun _ => .inl M.tm.main)) (fun _ _ _ => rfl)
    simp only [List.length_reverse,List.append_nil,List.reverse_reverse] at back
    rw [back,List.append_assoc]
    rfl
  · intro a b m
    cases xs.length <;> rfl

theorem outputs (xs coins out : List Bool) {t : ℕ} (run : TM2OutputsInTime M.tm
    ((machineInput xs coins).map M.inputAlphabet.symm) (some (out.map M.outputAlphabet.symm)) t) :
    Nonempty (TM2OutputsInTime (machine M xs.length coins.length).tm
      ((machineInput (xs++coins) []).map M.inputAlphabet.symm) (some (out.map M.outputAlphabet.symm)) (t+2)) := by
  let C := machine M xs.length coins.length
  have sim := (call M).run (memory M) M.tm.m (code M xs.length coins.length) (fun _ => rfl) run.steps run.evals_in_steps
  refine ⟨{steps := 1+(run.steps+1),steps_le_m := by have := run.steps_le_m; omega,evals_in_steps := ?_}⟩
  let F := flip bind C.tm.step
  have beginRun := handoff M xs coins
  have first : F (some (initList C.tm ((machineInput (xs++coins) []).map M.inputAlphabet.symm))) = _ := beginRun
  change F^[run.steps] (some _) = some _ at sim
  change F^[1+(run.steps+1)] (some _) = some _
  rw [Function.iterate_add_apply,Function.iterate_succ_apply F run.steps,first]
  apply (congrArg F sim).trans
  change some ⟨none,.inl M.tm.initialState,_⟩ = some (haltList C.tm (out.map M.outputAlphabet.symm))
  exact congrArg some (PhysicalTapeLoop.halt M out).symm

end ProtogaLattice.Protocols.IVC.PrivateInput
