import ProtogaLattice.Proofs.IVC.Verifier.Key.Input.Layout
import ProtogaLattice.Implementation.IVC.Scheme.Update.Witness.Spans.Machine

/-! # Reading serialized DR-033 tags and taking the associated coefficient bytes
-/

namespace ProtogaLattice.Exec.IVC.AdaptiveFoldGame.AdaptiveSpanTape
open Turing Protocols.IVC BytePipeline ByteSubroutine CompilerModel
open BlockMap (Runs runs_join runs_step)
abbrev Stack := Fin 4
abbrev Label := Fin 5
abbrev Reg := Option UInt8
abbrev Op := Code Stack Label Reg

def jump (l : Label) : Op := .load (fun _ => none) (.goto fun _ => l)
def pop (i : Stack) : Op → Op := .pop i (fun _ b => b)
def save (i : Stack) : Op → Op := .push i (fun b => b.getD 0)
def copy : ℕ → Op
  | 0 => jump 2
  | n+1 => pop 0 (save 3 (copy n))

def program : Program Stack Label Reg where
  io := 0
  main := 0
  init := none
  code
  | 0 => pop 0 (.branch (· == some 255) (jump 1) (save 1 (pop 0 (jump 0))))
  | 1 => pop 1 (.branch Option.isSome (save 2 (jump 1)) (jump 2))
  | 2 => pop 2 (.branch Option.isSome (.branch (· == some 49)
      (.push 3 (fun _ => 1) (copy 328)) (.push 3 (fun _ => 0) (copy 8))) (jump 3))
  | 3 => pop 0 (.branch Option.isSome (jump 3) (jump 4))
  | 4 => pop 3 (.branch Option.isSome (save 0 (jump 4)) (.load (fun _ => none) .halt))

def mem (src rev tags out : List UInt8) : Stack → List UInt8 := ![src,rev,tags,out]
def cfg (l : Label) (src rev tags out : List UInt8) : program.tm.Cfg := ⟨some l,none,mem src rev tags out⟩

def tag (s : Span) : UInt8 := UInt8.ofNat s.word
def digit (s : Span) : UInt8 := if s = .field then 49 else 48

macro "tape_step" : tactic => `(tactic|
  (apply congrArg some; apply congrArg (TM2.Cfg.mk _ _); funext k; change Fin 4 at k; fin_cases k <;> rfl))

theorem step_then {a b c : program.tm.Cfg} {n : ℕ} (h : program.tm.step a = some b) (r : Runs program.tm b c n) :
    Runs program.tm a c (n+1) := by simpa only [Nat.one_add] using runs_join (runs_step h) r

def words (ss : List Span) := bits (ss.map Span.word)
theorem word_cons (s : Span) (ss : List Span) : words (s::ss) = digit s :: 44 :: words ss := by cases s <;> rfl

theorem read (ss : List Span) (tail prev : List UInt8) :
    Runs program.tm (cfg 0 (words ss ++ 255::tail) prev [] []) (cfg 1 tail ((ss.map digit).reverse++prev) [] []) (ss.length+1) := by
  induction ss generalizing prev with
  | nil => apply runs_step; tape_step
  | cons s ss ih =>
    rw [word_cons]
    apply step_then (b := cfg 0 (words ss ++ 255::tail) (digit s::prev) [] [])
    · cases s <;> tape_step
    · simpa only [List.map_cons,List.reverse_cons,List.append_assoc,List.singleton_append,List.length_cons] using ih (digit s::prev)

theorem restore (xs tags src : List UInt8) :
    Runs program.tm (cfg 1 src xs tags []) (cfg 2 src [] (xs.reverse++tags) []) (xs.length+1) := by
  induction xs generalizing tags with
  | nil => apply runs_step; tape_step
  | cons x xs ih =>
    apply step_then (b := cfg 1 src xs (x::tags) [])
    · tape_step
    · simpa only [List.reverse_cons,List.append_assoc,List.singleton_append,List.length_cons] using ih (x::tags)

theorem copy_bytes (xs src tags out : List UInt8) (v : Reg) :
    TM2.stepAux (copy xs.length) v (mem (xs++src) [] tags out) =
      TM2.stepAux (jump 2) none (mem src [] tags (xs.reverse++out)) := by
  induction xs generalizing out v with
  | nil => rfl
  | cons b xs ih =>
    change TM2.stepAux (copy xs.length) (some b) _ = _
    have e : Function.update (Function.update (mem (b::(xs++src)) [] tags out) 0 (xs++src)) 3 (b::out) =
        mem (xs++src) [] tags (b::out) := by funext k; change Fin 4 at k; fin_cases k <;> rfl
    change TM2.stepAux (copy xs.length) (some b) (Function.update (Function.update (mem (b::(xs++src)) [] tags out) 0 (xs++src)) 3 (b::out)) = _
    rw [e,ih]; simp

def tagged (r : Span × List UInt8) := tag r.1 :: r.2
def fits (r : Span × List UInt8) := r.2.length = 8*r.1.width 41

attribute [local irreducible] copy in
theorem one (s : Span) (xs rest tags out : List UInt8) (size : xs.length = 8*s.width 41) :
    program.tm.step (cfg 2 (xs++rest) [] (digit s::tags) out) =
      some (cfg 2 rest [] tags ((tagged (s,xs)).reverse++out)) := by
  have memEq : Function.update (Function.update (mem (xs++rest) [] (digit s::tags) out) 2 tags) 3 (tag s::out) =
      mem (xs++rest) [] tags (tag s::out) := by funext k; fin_cases k <;> rfl
  apply congrArg some
  have next : TM2.stepAux (copy (8*s.width 41)) (some (digit s))
      (Function.update (Function.update (mem (xs++rest) [] (digit s::tags) out) 2 tags) 3 (tag s::out)) =
      ⟨some 2,none,mem rest [] tags ((tagged (s,xs)).reverse++out)⟩ := by
    rw [memEq,←size,copy_bytes]
    simp only [tagged,List.reverse_cons,List.append_assoc,List.singleton_append]
    rfl
  cases s <;> exact next

theorem split (rs : List (Span × List UInt8)) (valid : ∀ r ∈ rs, fits r) (tail out : List UInt8) :
    Runs program.tm (cfg 2 (rs.flatMap Prod.snd ++ tail) [] (rs.map (digit ∘ Prod.fst)) out)
      (cfg 3 tail [] [] ((rs.flatMap tagged).reverse++out)) (rs.length+1) := by
  induction rs generalizing out with
  | nil => apply runs_step; tape_step
  | cons r rs ih =>
    rw [List.flatMap_cons,List.append_assoc,List.map_cons]
    apply step_then (one r.1 r.2 _ _ _ (valid r (.head _)))
    simpa only [List.flatMap_cons,List.reverse_append,List.append_assoc,List.length_cons] using
      ih (fun v h => valid v (.tail _ h)) ((tagged r).reverse++out)

theorem discard (xs out : List UInt8) :
    Runs program.tm (cfg 3 xs [] [] out) (cfg 4 [] [] [] out) (xs.length+1) := by
  induction xs with
  | nil => apply runs_step; tape_step
  | cons b xs ih =>
    apply step_then (b := cfg 3 xs [] [] out) _ ih
    tape_step

theorem emit (xs out : List UInt8) :
    Runs program.tm (cfg 4 out [] [] xs) (haltList program.tm (xs.reverse++out)) (xs.length+1) := by
  induction xs generalizing out with
  | nil => apply runs_step; tape_step
  | cons b xs ih =>
    apply step_then (b := cfg 4 (b::out) [] [] xs)
    · tape_step
    · simpa only [List.reverse_cons,List.append_assoc,List.singleton_append,List.length_cons] using ih (b::out)

theorem time (rs : List (Span × List UInt8)) (valid : ∀ r ∈ rs, fits r) (tail : List UInt8) :
    Nonempty (TM2OutputsInTime program.tm (words (rs.map Prod.fst) ++ 255 :: (rs.flatMap Prod.snd ++ tail))
      (some (rs.flatMap tagged)) (3*rs.length+tail.length+(rs.flatMap tagged).length+5)) := by
  let raw := rs.flatMap Prod.snd ++ tail
  have first := read (rs.map Prod.fst) raw []
  have second := restore ((rs.map (digit ∘ Prod.fst)).reverse) [] raw
  simp only [List.map_map,List.append_nil] at first
  simp only [List.reverse_reverse,List.append_nil] at second
  have third := split rs valid tail []
  rw [List.append_nil] at third
  have last := emit (rs.flatMap tagged).reverse []
  rw [List.reverse_reverse,List.append_nil] at last
  have run := runs_join (runs_join (runs_join (runs_join first second) third) (discard tail _)) last
  have start (input : List UInt8) : cfg 0 input [] [] [] = initList program.tm input := by
    apply congrArg (TM2.Cfg.mk _ _); funext k; change Fin 4 at k; fin_cases k <;> rfl
  rw [start] at run
  exact ⟨{steps := _,evals_in_steps := run,steps_le_m := by simp only [List.length_reverse,List.length_map]; omega}⟩

end ProtogaLattice.Exec.IVC.AdaptiveFoldGame.AdaptiveSpanTape
