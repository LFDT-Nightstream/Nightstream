import Mathlib.Computability.TuringMachine.Computable

/-!
# Copying and framing finite stack inputs
-/

namespace ProtogaLattice.Protocols.IVC.FanoutScan
open Turing

variable {K L V A : Type} {Γ : K → Type} [DecidableEq K]

abbrev Code (Γ : K → Type) (L V : Type) := TM2.Stmt Γ L V
abbrev Cfg (Γ : K → Type) (L V : Type) := TM2.Cfg Γ L V

def transfer (src : K) (flag : Option (Γ src) → V) (unflag : V → Option (Γ src))
    (emit : Code Γ L V) (done : Code Γ L V) : Code Γ L V :=
  .pop src (fun _ x => flag x) (.branch (Option.isSome ∘ unflag) emit done)

def point (label : L) (v : V) (mem : ∀ k, List (Γ k)) : Cfg Γ L V :=
  ⟨some label,v,mem⟩

theorem scan (m : L → Code Γ L V) (loop : L) (src : K)
    (flag : Option (Γ src) → V) (unflag : V → Option (Γ src))
    (valid : ∀ x, unflag (flag x) = x)
    (emit done : Code Γ L V) (linked : m loop = transfer src flag unflag emit done)
    {B : Type} (mem : List (Γ src) → B → ∀ k, List (Γ k))
    (top : ∀ xs b, mem xs b src = xs)
    (clear : ∀ xs ys b, Function.update (mem xs b) src ys = mem ys b)
    (next : Γ src → B → B)
    (advance : ∀ x xs b, TM2.stepAux emit (flag (some x)) (mem xs b) =
      point loop (flag (some x)) (mem xs (next x b)))
    (xs : List (Γ src)) (b : B) (v : V) :
    (flip bind (TM2.step m))^[xs.length+1] (some (point loop v (mem xs b))) =
      some (TM2.stepAux done (flag none) (mem [] (xs.foldl (fun a x => next x a) b))) := by
  induction xs generalizing b v with
  | nil =>
    change some (TM2.stepAux (m loop) v (mem [] b)) = _
    rw [linked]
    simp only [transfer,TM2.stepAux,top,List.head?_nil,List.tail_nil,clear,Function.comp_apply,
      valid,Option.isSome_none,Bool.cond_false]
    rfl
  | cons x xs ih =>
    rw [List.length_cons, Function.iterate_succ_apply]
    change (flip bind (TM2.step m))^[xs.length+1]
      (some (TM2.stepAux (m loop) v (mem (x :: xs) b))) = _
    rw [linked]
    simp only [transfer,TM2.stepAux,top,List.head?_cons,List.tail_cons,clear,Function.comp_apply,
      valid,Option.isSome_some,Bool.cond_true,advance,List.foldl_cons]
    exact ih (next x b) (flag (some x))

section Duplicate

variable (src left right : K)

def duplicateEmit (read : V → Γ src) (putLeft : Γ src → Γ left)
    (putRight : Γ src → Γ right) (loop : L) : Code Γ L V :=
  .push left (putLeft ∘ read) (.push right (putRight ∘ read) (.goto fun _ => loop))

def routingMemory (saved : ∀ k, List (Γ k)) (xs : List (Γ src))
    (b : List (Γ left) × List (Γ right)) : ∀ k, List (Γ k) :=
  Function.update (Function.update (Function.update saved left b.1) right b.2) src xs

theorem duplicate (m : L → Code Γ L V) (loop : L) (done : Code Γ L V)
    (flag : Option (Γ src) → V) (unflag : V → Option (Γ src))
    (valid : ∀ x, unflag (flag x) = x)
    (read : V → Γ src) (read_ok : ∀ x, read (flag (some x)) = x)
    (putLeft : Γ src → Γ left) (putRight : Γ src → Γ right)
    (sl : src ≠ left) (sr : src ≠ right) (lr : left ≠ right)
    (linked : m loop = transfer src flag unflag (duplicateEmit src left right read putLeft putRight loop) done)
    (saved : ∀ k, List (Γ k)) (xs : List (Γ src))
    (b : List (Γ left) × List (Γ right)) (v : V) :
    (flip bind (TM2.step m))^[xs.length+1]
      (some (point loop v (routingMemory src left right saved xs b))) =
      some (TM2.stepAux done (flag none)
        (routingMemory src left right saved []
          ((xs.map putLeft).reverse ++ b.1, (xs.map putRight).reverse ++ b.2))) := by
  let next (x : Γ src) (a : List (Γ left) × List (Γ right)) :=
    (putLeft x :: a.1, putRight x :: a.2)
  have fold (ys : List (Γ src)) (a : List (Γ left) × List (Γ right)) :
      ys.foldl (fun a x => next x a) a =
      ((ys.map putLeft).reverse ++ a.1, (ys.map putRight).reverse ++ a.2) := by
    induction ys generalizing a with
    | nil => cases a; rfl
    | cons x ys ih => simp [ih, next]
  rw [← fold]
  apply scan m loop src flag unflag valid _ _ linked _ _ _ next
  · intro x ys a
    simp only [duplicateEmit,TM2.stepAux,Function.comp_apply,read_ok]
    congr 1
    funext k
    by_cases hs : k = src
    · subst k
      simp [routingMemory,sl,sr]
    · by_cases hl : k = left
      · subst k
        simp [routingMemory,sl.symm,lr,next]
      · by_cases hr : k = right
        · subst k
          simp [routingMemory,sr.symm,lr.symm,next]
        · simp [routingMemory,hs,hl,hr]

  · intro ys a
    simp [routingMemory]
  · intro ys zs a
    simp [routingMemory]

end Duplicate

section Collect

variable (src dst : K)

def collectEmit (read : V → Γ src) (put : Γ src → Γ dst)
    (marker : Option (Γ dst)) (loop : L) : Code Γ L V :=
  let tail := .goto fun _ => loop
  .push dst (put ∘ read) (marker.elim tail (fun b => .push dst (fun _ => b) tail))

def collectMemory (saved : ∀ k, List (Γ k)) (xs : List (Γ src))
    (ys : List (Γ dst)) : ∀ k, List (Γ k) :=
  Function.update (Function.update saved dst ys) src xs

theorem collect (m : L → Code Γ L V) (loop : L) (done : Code Γ L V)
    (flag : Option (Γ src) → V) (unflag : V → Option (Γ src))
    (valid : ∀ x, unflag (flag x) = x)
    (read : V → Γ src) (read_ok : ∀ x, read (flag (some x)) = x)
    (put : Γ src → Γ dst) (marker : Option (Γ dst)) (sd : src ≠ dst)
    (linked : m loop = transfer src flag unflag (collectEmit src dst read put marker loop) done)
    (saved : ∀ k, List (Γ k)) (xs : List (Γ src)) (ys : List (Γ dst)) (v : V) :
    (flip bind (TM2.step m))^[xs.length+1]
      (some (point loop v (collectMemory src dst saved xs ys))) =
      some (TM2.stepAux done (flag none)
        (collectMemory src dst saved []
          (xs.reverse.flatMap (fun a => marker.toList ++ [put a]) ++ ys))) := by
  let next (x : Γ src) (a : List (Γ dst)) := marker.toList ++ put x :: a
  have fold (zs : List (Γ src)) (a : List (Γ dst)) :
      zs.foldl (fun a x => next x a) a =
      zs.reverse.flatMap (fun x => marker.toList ++ [put x]) ++ a := by
    induction zs generalizing a with
    | nil => rfl
    | cons x zs ih => simp [ih,next,List.flatMap_append,List.append_assoc]
  rw [← fold]
  apply scan m loop src flag unflag valid _ _ linked _ _ _ next
  · intro x zs a
    cases marker with
    | none =>
      simp only [collectEmit,Option.elim_none,TM2.stepAux,Function.comp_apply,read_ok]
      congr 1
      funext k
      by_cases hs : k = src
      · subst k; simp [collectMemory,sd]
      · by_cases hd : k = dst
        · subst k; simp [collectMemory,sd.symm,next]
        · simp [collectMemory,hs,hd]
    | some b =>
      simp only [collectEmit,Option.elim_some,TM2.stepAux,Function.comp_apply,read_ok]
      congr 1
      funext k
      by_cases hs : k = src
      · subst k; simp [collectMemory,sd]
      · by_cases hd : k = dst
        · subst k; simp [collectMemory,sd.symm,next]
        · simp [collectMemory,hs,hd]
  · intro zs a
    simp [collectMemory]
  · intro zs ws a
    simp [collectMemory]

end Collect

end ProtogaLattice.Protocols.IVC.FanoutScan
