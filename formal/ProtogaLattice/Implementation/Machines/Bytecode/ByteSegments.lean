import ProtogaLattice.Implementation.Machines.Bytecode.BytePipeline
import Mathlib.Tactic.DeriveFintype

/-!
# Streaming delimited byte segments into fixed slots and emitting them in a new order
-/

namespace ProtogaLattice.Protocols.IVC.ByteSegments

open Turing BytePipeline ByteSubroutine

inductive Slot | a | b | c deriving DecidableEq
instance : Fintype Slot := ⟨{.a,.b,.c},by intro i; cases i <;> decide⟩
abbrev K := Option Slot
abbrev Mask := Slot → Bool
abbrev Buffers := Slot → List UInt8

inductive Mode | word | untilByte (d : UInt8) | rest
  deriving DecidableEq

def Mode.delimiter : Mode → Option UInt8 | .word => some 44 | .untilByte b => some b | .rest => none

inductive Action (L : Type)
  | read (mode : Mode) (save : Mask) (next : L)
  | write (fromSlot : Slot) (front : List UInt8) (next : Option L)

variable {L : Type}

def toLabel (next : Option L) : Code K L (Option UInt8) :=
  .load (fun _ => none) (next.elim .halt (fun l => .goto fun _ => l))

def saveByte (mask : Mask) (k : Code K L (Option UInt8)) : Code K L (Option UInt8) :=
  let push (s : Slot) (rest : Code K L (Option UInt8)) :=
    if mask s then .push (some s) (fun v => v.getD 0) rest else rest
  push .a (push .b (push .c k))

def prepend (xs : List UInt8) (k : Code K L (Option UInt8)) : Code K L (Option UInt8) :=
  xs.foldl (fun q x => .push none (fun _ => x) q) k

def program (start : L) (code : L → Action L) : Program K L (Option UInt8) where
  io := none
  init := none
  main := start
  code l := match code l with
    | .read mode mask next => .pop none (fun _ c => c) <| .branch (· == mode.delimiter)
      (if mode = .word then saveByte mask (toLabel (some next)) else toLabel (some next)) (saveByte mask (toLabel (some l)))
    | .write s front next => .pop (some s) (fun _ c => c) <| .branch Option.isSome
      (.push none (fun c => c.getD 0) (toLabel (some l))) (prepend front (toLabel next))

def mem (xs : List UInt8) (b : Buffers) : K → List UInt8 | none => xs | some k => b k

def saved (mask : Mask) (xs : List UInt8) (b : Buffers) : Buffers :=
  fun k => if mask k then xs.reverse ++ b k else b k

def clear (k : Slot) (b : Buffers) : Buffers := Function.update b k []

theorem copy_byte {l : Type} (mask : Mask) (x : UInt8) (k : Code K l (Option UInt8)) (xs : List UInt8) (b : Buffers) :
    TM2.stepAux (saveByte mask k) (some x) (mem xs b) = TM2.stepAux k (some x) (mem xs (saved mask [x] b)) := by
  cases ha : mask .a <;> cases hb : mask .b <;> cases hc : mask .c <;>
    simp only [saveByte,ha,hb,hc,Bool.false_eq_true,ite_false,ite_true,TM2.stepAux,Option.getD_some]
  all_goals congr 1; funext j; cases j with
    | none => rfl
    | some i => cases i <;> simp [mem,saved,ha,hb,hc,Function.update]

theorem prepend_correct {l : Type} (front xs : List UInt8) (k : Code K l (Option UInt8)) (v : Option UInt8) (b : Buffers) :
    TM2.stepAux (prepend front k) v (mem xs b) = TM2.stepAux k v (mem (front++xs) b) := by
  induction front generalizing xs k with
  | nil => rfl
  | cons x front ih =>
    rw [prepend,List.foldl_cons,← prepend,ih,TM2.stepAux]
    congr 1; funext j; cases j <;> rfl

theorem saved_empty (mask : Mask) (b : Buffers) : saved mask [] b = b := by
  funext k; cases h : mask k <;> simp [saved,h]

theorem save_cons (mask : Mask) (x : UInt8) (xs : List UInt8) (b : Buffers) :
    saved mask xs (saved mask [x] b) = saved mask (x::xs) b := by
  funext k; cases eq : mask k <;> simp [saved,eq,List.reverse_cons,List.append_assoc]

variable [Fintype L] (start : L) (code : L → Action L)

def cfg (l : Option L) (xs : List UInt8) (b : Buffers) : (program start code).tm.Cfg := ⟨l,none,mem xs b⟩

abbrev Steps (n : ℕ) (a b : (program start code).tm.Cfg) :=
  (flip bind (program start code).tm.step)^[n] (some a) = some b

theorem trans {n m : ℕ} {a b c : (program start code).tm.Cfg}
    (h : Steps start code n a b) (g : Steps start code m b c) : Steps start code (n+m) a c := by
  unfold Steps at *
  rw [Nat.add_comm,Function.iterate_add_apply,h,g]

theorem cons {n : ℕ} {a b c : (program start code).tm.Cfg} (h : (program start code).tm.step a = some b)
    (g : Steps start code n b c) : Steps start code (n+1) a c := by
  unfold Steps at *
  rw [Function.iterate_succ_apply]
  change (flip bind (program start code).tm.step)^[n] ((program start code).tm.step a) = _
  rwa [h]

def boundary (m : Mode) (tail : List UInt8) := m.delimiter.toList ++ tail
def kept (m : Mode) (xs : List UInt8) := if m = .word then xs ++ [44] else xs

theorem read (l next : L) (m : Mode) (mask : Mask) (s tail : List UInt8) (b : Buffers)
    (op : code l = .read m mask next) (safe : ∀ x ∈ s, some x ≠ m.delimiter) (last : m=.rest → tail=[]) :
    Steps start code (s.length+1) (cfg start code (some l) (s++boundary m tail) b)
      (cfg start code (some next) tail (saved mask (kept m s) b)) := by
  have pop (x : UInt8) (xs : List UInt8) (buf : Buffers) :
      Function.update (mem (x::xs) buf) none xs = mem xs buf := by funext j; cases j <;> rfl
  have blank (buf : Buffers) : Function.update (mem [] buf) none [] = mem [] buf := by funext j; cases j <;> rfl
  induction s generalizing b with
  | nil =>
    apply cons start code (g := (rfl : Steps start code 0 _ _))
    cases m with
    | word =>
      simp [Program.tm,FinTM2.step,TM2.step,TM2.stepAux,program,cfg,op,boundary,Mode.delimiter,mem,kept,toLabel]
      erw [pop,copy_byte]; rfl
    | untilByte d =>
      simp [Program.tm,FinTM2.step,TM2.step,TM2.stepAux,program,cfg,op,boundary,Mode.delimiter,mem,kept,saved_empty,toLabel]
      erw [pop]; rfl
    | rest =>
      have := last rfl; subst tail
      simp [Program.tm,FinTM2.step,TM2.step,TM2.stepAux,program,cfg,op,boundary,Mode.delimiter,mem,kept,saved_empty,toLabel]
      erw [blank]; rfl
  | cons x xs ih =>
    have ne := safe x (by simp)
    have good : ∀ b ∈ xs, some b ≠ m.delimiter := fun b hb => safe b (by simp [hb])
    have keep : kept m (x::xs) = x::kept m xs := by cases m <;> simp [kept]
    rw [keep,← save_cons]
    apply cons start code (g := ih (saved mask [x] b) good)
    simp [Program.tm,FinTM2.step,TM2.step,TM2.stepAux,program,cfg,op,mem,ne,toLabel]
    erw [pop,copy_byte]; rfl

theorem write (l : L) (next : Option L) (s : Slot) (front xs : List UInt8) (b : Buffers)
    (op : code l = .write s front next) :
    Steps start code ((b s).length+1) (cfg start code (some l) xs b)
      (cfg start code next (front ++ ((b s).reverse ++ xs)) (clear s b)) := by
  generalize eq : b s = data
  induction data generalizing xs b with
  | nil =>
    apply cons start code (g := (rfl : Steps start code 0 _ _))
    have update : Function.update (mem xs b) (some s) [] = mem xs (clear s b) := by
      funext j; cases j with
      | none => rfl
      | some j => by_cases h : j=s <;> simp [clear,mem,Function.update,h]
    cases next <;> simp [Program.tm,FinTM2.step,TM2.step,TM2.stepAux,program,cfg,op,mem,eq,toLabel]
    all_goals erw [update,prepend_correct]; rfl
  | cons x ds ih =>
    let b' := Function.update b s ds
    have eq' : b' s = ds := Function.update_self ..
    have clean : clear s b' = clear s b := by simp [clear,b']
    have rest := ih (x::xs) b' eq'
    rw [clean] at rest
    simp only [List.reverse_cons,List.append_assoc,List.singleton_append]
    apply cons start code (g := rest)
    simp [Program.tm,FinTM2.step,TM2.step,TM2.stepAux,program,cfg,op,mem,eq,toLabel]
    congr 2; funext j; cases j with
    | none => rfl
    | some j => by_cases h : j=s <;> simp [b',mem,Function.update,h]

theorem init (xs : List UInt8) : initList (program start code).tm xs = cfg start code (some start) xs (fun _ => []) := by
  unfold initList cfg; congr 1; funext j; cases j <;> rfl

theorem halt (xs : List UInt8) : haltList (program start code).tm xs = cfg start code none xs (fun _ => []) := by
  unfold haltList cfg; congr 1; funext j; cases j <;> rfl

end ProtogaLattice.Protocols.IVC.ByteSegments
