import ProtogaLattice.Implementation.Machines.Cost.BytePipelineCost

/-!
# Fixed-length transfers between two stacks in a finite byte program
-/

namespace ProtogaLattice.Protocols.IVC.BytePipeline

open Turing ByteSubroutine

variable {K L V : Type} [DecidableEq K]

abbrev TransferState (V : Type) := V ⊕ Option UInt8

def received : TransferState V → UInt8 := Sum.elim (fun _ => 0) (fun x => x.getD 0)

def move (src dst : K) : ℕ → Code K L (TransferState V) → Code K L (TransferState V)
  | 0, k => k
  | n+1, k => .pop src (fun _ c => .inr c) (.push dst received (move src dst n k))

theorem move_bytes (src dst : K) (ne : src ≠ dst) (xs tail : List UInt8)
    (st : K → List UInt8) (input : st src = xs ++ tail) (v : TransferState V)
    (k : Code K L (TransferState V))
    (ignore : ∀ u w mem, TM2.stepAux k u mem = TM2.stepAux k w mem) :
    TM2.stepAux (move src dst xs.length k) v st =
      TM2.stepAux k v (Function.update (Function.update st src tail) dst (xs.reverse ++ st dst)) := by
  induction xs generalizing st v with
  | nil =>
    simp only [List.nil_append] at input
    simp [move,← input,Function.update_eq_self]
  | cons x xs ih =>
    let st' := Function.update (Function.update st src (xs ++ tail)) dst (x :: st dst)
    have p : st' src = xs ++ tail := by simp [st',ne]
    have q : st' dst = x :: st dst := by simp [st']
    have final : Function.update (Function.update st' src tail) dst (xs.reverse ++ st' dst) =
        Function.update (Function.update st src tail) dst ((x :: xs).reverse ++ st dst) := by
      rw [q]
      funext j
      by_cases hd : j = dst
      · subst j; simp
      · by_cases hs : j = src
        · subst j; simp [ne]
        · simp [hd,hs,st']
    simp only [List.length_cons,move,TM2.stepAux,input,List.cons_append,List.head?_cons,
      List.tail_cons,Function.update_of_ne ne.symm,received,Sum.elim_inr,Option.getD_some]
    change TM2.stepAux (move src dst xs.length k) (.inr (some x)) st' = _
    rw [ih st' p,final,ignore (.inr (some x)) v]

theorem move_size (P : Program K L (TransferState V)) [Fintype K] [Fintype L] [Fintype (TransferState V)]
    (src dst : K) (n : ℕ) (k : Code K L (TransferState V)) :
    statementSize P.tm (move src dst n k) = 2*n + statementSize P.tm k := by
  induction n with
  | zero => simp [move]
  | succ n ih =>
    change 1 + (1 + statementSize P.tm (move src dst n k)) = _
    rw [ih]; omega

end ProtogaLattice.Protocols.IVC.BytePipeline
