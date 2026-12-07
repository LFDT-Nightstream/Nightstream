import ProtogaLattice.Proofs.Transcript.Duplex.PermutationWalk

/-!
# Relabeling the rate at capacity-tagged permutation states
-/

namespace ProtogaLattice.RoK.RateSwap

open Equiv PermutationWalk

variable {R C : Type*} {n : ℕ} [DecidableEq R] [DecidableEq C]

def locate (cs : Fin n → C) (c : C) := (List.finRange n).find? fun i => decide (cs i = c)

theorem present (cs : Fin n → C) (unique : Function.Injective cs) (i : Fin n) : locate cs (cs i)=some i := by
  have found : (locate cs (cs i)).isSome := List.find?_isSome.mpr ⟨i,List.mem_finRange i,by simp⟩
  obtain ⟨j,ok⟩ := Option.isSome_iff_exists.mp found
  have eqn : cs j=cs i := of_decide_eq_true (List.find?_some (p := fun (k : Fin n) => decide (cs k=cs i)) (l := List.finRange n) ok)
  rwa [unique eqn] at ok

theorem absent (cs : Fin n → C) (c : C) (free : ∀ i, cs i ≠ c) : locate cs c = none := by
  simp [locate,List.find?_eq_none,free]

def move (cs : Fin n → C) (a b : Fin n → R) (s : R × C) : R × C :=
  match locate cs s.2 with
  | none => s
  | some i => (Equiv.swap (a i) (b i) s.1,s.2)

theorem involutive (cs : Fin n → C) (a b : Fin n → R) : Function.Involutive (move cs a b) := by
  rintro ⟨r,c⟩
  cases ok : locate cs c <;> simp [move,ok]

def relabel (cs : Fin n → C) (a b : Fin n → R) : Perm (R × C) :=
  (involutive cs a b).toPerm _

theorem selected (cs : Fin n → C) (unique : Function.Injective cs) (a b : Fin n → R) (i : Fin n) :
    relabel cs a b (a i,cs i) = (b i,cs i) := by simp [relabel,move,present _ unique]

theorem fixed (cs : Fin n → C) (a b : Fin n → R) (s : R × C) (clear : ∀ i, cs i ≠ s.2) :
    relabel cs a b s = s := by simp [relabel,move,absent _ _ clear]

theorem reversed (cs : Fin n → C) (a b : Fin n → R) :
    relabel cs b a = (relabel cs a b).symm := by
  apply Equiv.ext
  rintro ⟨r,c⟩
  cases ok : locate cs c <;> simp [relabel,move,ok,Equiv.swap_comm]

theorem walk_congr {S : Type*} (e p : Perm S) (x : S) (n : ℕ) :
    walk (e.permCongr p) (e x) n = (walk p x n).map e := by
  induction n generalizing x with
  | zero => rfl
  | succ n ih => simp only [walk,List.map_cons,Equiv.permCongr_apply,Equiv.symm_apply_apply,ih]

theorem agrees_congr {S : Type*} (e p : Perm S) (h : List (S × S)) (old : Agrees p h)
    (fixed : ∀ pair ∈ h, e pair.1=pair.1 ∧ e pair.2=pair.2) : Agrees (e.permCongr p) h := by
  intro pair mem
  obtain ⟨src,dst⟩ := fixed pair mem
  have inv : e.symm pair.1=pair.1 := e.symm_apply_eq.mpr src.symm
  simp only [Equiv.permCongr_apply,inv,old pair mem,dst]

open PermQuery

variable {S α : Type*}

def address (e : Perm S) : PermQuery S → PermQuery S
  | .inl x => .inl (e.symm x)
  | .inr y => .inr (e.symm y)

def relay (e : Perm S) : OracleComp (PermQuery S) S α → OracleComp (PermQuery S) S α
  | .pure a => .pure a
  | .query t k => .query (address e t) fun u => relay e (k (e u))

theorem relay_answer (e p : Perm S) (t : PermQuery S) :
    e (answer p (address e t)) = answer (e.permCongr p) t := by
  cases t <;> rfl

theorem relay_run (e p : Perm S) (a : OracleComp (PermQuery S) S α) :
    (relay e a).run (answer p) = a.run (answer (e.permCongr p)) := by
  induction a with
  | pure => rfl
  | query t k ih => simp only [relay,OracleComp.run,ih,relay_answer]

theorem relay_cost (e p : Perm S) (a : OracleComp (PermQuery S) S α) :
    (relay e a).runCount (answer p) = a.runCount (answer (e.permCongr p)) := by
  induction a with
  | pure => rfl
  | query t k ih => simp only [relay,OracleComp.runCount,ih,relay_answer]

theorem relay_bound (e : Perm S) (a : OracleComp (PermQuery S) S α) (Q : ℕ) (bound : a.QueryBound Q) :
    (relay e a).QueryBound Q := by
  induction bound with
  | pure _ budget => exact .pure _ budget
  | query _ ih => exact .query (fun u => ih (e u))

end ProtogaLattice.RoK.RateSwap
