import ProtogaLattice.Implementation.Machines.Bytecode.ByteBlockMap

/-!
# Mapping variable-size input records with a prefix-preserving child machine
-/

namespace ProtogaLattice.Protocols.IVC.BytePipeline.PrefixMap

open Turing ByteSubroutine
open BlockMap (Slots St main drain present call acc mem doneBlock Runs runs_join runs_step put_local put_acc)

variable {K L V : Type} [DecidableEq K]

def program (a : Program K L V) (z : ℕ) : Program (Slots K) (BlockMap.Labels L) (St V) where
  io := .inl a.io
  main := main
  init := .inr none
  code
    | .inl l => (call a).code (a.code l)
    | .inr 0 => .peek (.inl a.io) (fun _ b => .inr b) (.branch present
        (.load (fun _ => .inl a.init) (.goto fun _ => .inl a.main)) (.goto fun _ => drain))
    | .inr 2 => move (.inl a.io) acc z (.load (fun _ => .inr none) (.goto fun _ => main))
    | .inr 3 => .pop acc (fun _ b => .inr b) (.branch present
        (.push (.inl a.io) received (.goto fun _ => drain)) (.load (fun _ => .inr none) .halt))
    | .inr _ => .halt

variable [Fintype K] [Fintype L] [Fintype V]

def cfg (a : Program K L V) (z : ℕ) (l : BlockMap.Labels L) (v : St V) (xs out : List UInt8) :
    (program a z).tm.Cfg := ⟨some l,v,mem a xs [] [] out⟩

theorem one (a : Program K L V) {t : ℕ} (x y tail saved : List UInt8) (pos : x ≠ [])
    (h : Nonempty (TM2OutputsInTime a.tm (x++tail) (some (y++tail)) t)) :
    ∃ n ≤ t+2, Runs (program a y.length).tm (cfg a y.length main (.inr none) (x++tail) saved)
      (cfg a y.length main (.inr none) tail (y.reverse++saved)) n := by
  let P := program a y.length
  obtain ⟨r⟩ := h
  have body := (call a).run (mem a [] [] [] saved) a.code P.code (fun _ => rfl) r.steps r.evals_in_steps
  erw [BlockMap.local_start a 0 y.length,BlockMap.local_end a 0 y.length] at body
  change Runs P.tm (cfg a y.length (.inl a.main) (.inl a.init) (x++tail) saved)
    (cfg a y.length doneBlock (.inl a.init) (y++tail) saved) r.steps at body
  have enter : P.tm.step (cfg a y.length main (.inr none) (x++tail) saved) =
      some (cfg a y.length (.inl a.main) (.inl a.init) (x++tail) saved) := by
    cases x with
    | nil => contradiction
    | cons x xs => simp [P,program,cfg,BytePipeline.Program.tm,FinTM2.step,TM2.step,TM2.stepAux,main,mem,present]; rfl
  have finish : P.tm.step (cfg a y.length doneBlock (.inl a.init) (y++tail) saved) =
      some (cfg a y.length main (.inr none) tail (y.reverse++saved)) := by
    apply congrArg some
    change TM2.stepAux (move (.inl a.io) acc y.length (.load (fun _ => .inr none) (.goto fun _ => main))) (.inl a.init)
      (mem a (y++tail) [] [] saved) = _
    rw [move_bytes (.inl a.io) acc (by simp [acc]) y tail _ (by simp [mem]) _ _ (fun _ _ _ => rfl),put_local,put_acc]; rfl
  exact ⟨_,by have := r.steps_le_m; omega,runs_join (runs_join (runs_step enter) body) (runs_step finish)⟩

theorem many {α : Type} (a : Program K L V) (z t : ℕ) (src dst : α → List UInt8)
    (pos : ∀ x, src x ≠ []) (width : ∀ x, (dst x).length=z)
    (each : ∀ x (tail : List UInt8), Nonempty (TM2OutputsInTime a.tm (src x++tail) (some (dst x++tail)) t))
    (xs : List α) (saved : List UInt8) :
    ∃ n ≤ xs.length*(t+2), Runs (program a z).tm (cfg a z main (.inr none) (xs.flatMap src) saved)
      (cfg a z main (.inr none) [] ((xs.flatMap dst).reverse++saved)) n := by
  induction xs generalizing saved with
  | nil => exact ⟨0,by simp,rfl⟩
  | cons x xs ih =>
    obtain ⟨n,hn,h⟩ := one a (src x) (dst x) (xs.flatMap src) saved (pos x) (each x _)
    rw [width x] at h
    obtain ⟨m,hm,k⟩ := ih ((dst x).reverse++saved)
    refine ⟨n+m,by simp only [List.length_cons,Nat.succ_mul]; omega,?_⟩
    simpa only [List.flatMap_cons,List.reverse_append,List.append_assoc] using runs_join h k

theorem release (a : Program K L V) (z : ℕ) (rem xs : List UInt8) (v : St V) :
    Runs (program a z).tm (cfg a z drain v xs rem) (haltList (program a z).tm (rem.reverse++xs)) (rem.length+1) := by
  induction rem generalizing v xs with
  | nil =>
    apply runs_step
    change some (⟨none,.inr none,Function.update (mem a xs [] [] []) acc []⟩ : (program a z).tm.Cfg) = _
    erw [put_acc,List.reverse_nil,List.nil_append]
    apply congrArg some; apply congrArg (TM2.Cfg.mk _ _); funext j
    rcases j with k | (b|u)
    · by_cases h : k=a.io <;> simp [mem,Program.tm,program,h]; rfl
    · cases b <;> rfl
    · rfl
  | cons b bs ih =>
    have first : (program a z).tm.step (cfg a z drain v xs (b::bs)) = some (cfg a z drain (.inr (some b)) (b::xs) bs) := by
      change some (⟨some drain,.inr (some b),Function.update (Function.update (mem a xs [] [] (b::bs)) acc bs) (.inl a.io) (b::(mem a xs [] [] bs (.inl a.io)))⟩ : (program a z).tm.Cfg) = _
      erw [put_acc,put_local]; simp [mem,cfg]; rfl
    simpa only [List.reverse_cons,List.append_assoc,List.singleton_append,List.length_cons,Nat.one_add] using
      runs_join (runs_step first) (ih (b::xs) (.inr (some b)))

theorem time {α : Type} (a : Program K L V) (z t : ℕ) (src dst : α → List UInt8)
    (pos : ∀ x, src x ≠ []) (width : ∀ x, (dst x).length=z)
    (each : ∀ x (tail : List UInt8), Nonempty (TM2OutputsInTime a.tm (src x++tail) (some (dst x++tail)) t)) (xs : List α) :
    Nonempty (TM2OutputsInTime (program a z).tm (xs.flatMap src) (some (xs.flatMap dst)) (xs.length*(t+2)+(xs.flatMap dst).length+2)) := by
  obtain ⟨n,hn,h⟩ := many a z t src dst pos width each xs []
  rw [List.append_nil] at h
  let rev := (xs.flatMap dst).reverse
  have first : (program a z).tm.step (cfg a z main (.inr none) [] rev) = some (cfg a z drain (.inr none) [] rev) := by
    simp [program,cfg,Program.tm,FinTM2.step,TM2.step,TM2.stepAux,main,mem,present]; rfl
  have last := release a z rev [] (.inr none)
  simp only [rev,List.reverse_reverse,List.append_nil] at last
  have init : initList (program a z).tm (xs.flatMap src) = cfg a z main (.inr none) (xs.flatMap src) [] := by
    apply congrArg (TM2.Cfg.mk _ _); funext j; rcases j with k|(b|u)
    · by_cases h : k=a.io <;> simp [mem,Program.tm,program,h]; rfl
    · cases b <;> rfl
    · rfl
  refine ⟨{steps:=n+1+(rev.length+1),steps_le_m:=by simp only [rev,List.length_reverse]; omega,evals_in_steps:=?_}⟩
  rw [init]; exact runs_join (runs_join h (runs_step first)) last

end ProtogaLattice.Protocols.IVC.BytePipeline.PrefixMap
