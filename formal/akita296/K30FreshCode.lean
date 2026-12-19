import Mathlib.LinearAlgebra.Lagrange
import Mathlib.Tactic.Ring
import tests.Meta.AxiomAudit

set_option autoImplicit false

namespace ProtogaLattice.Akita.K30.Fresh.Code

open Polynomial Lagrange

variable {F : Type} [Field F] {k : ℕ} (nodes : Fin k ↪ F)

structure Row (F : Type) [Field F] (k : ℕ) where
  main : F[X]
  quotient : F[X]
  main_lt : main.natDegree < k
  quotient_lt : quotient.natDegree < 2 * k

noncomputable def Z : F[X] := nodal Finset.univ nodes

def test (x val aux : F) : Prop :=
  val ^ 3 - val = (Z nodes).eval x * aux

def ternary (v : F) : Prop := v = 0 ∨ v = 1 ∨ v = -1

private theorem ternary_iff (v : F) : ternary v ↔ v ^ 3 - v = 0 := by
  rw [show v ^ 3 - v = v * ((v - 1) * (v + 1)) by ring]
  simp only [ternary, mul_eq_zero, sub_eq_zero, add_eq_zero_iff_eq_neg]

private theorem cubic_lt (p : F[X]) (hp : p.natDegree < k) :
    (p ^ 3 - p).natDegree < 3 * k := by
  apply (natDegree_sub_le _ _).trans_lt
  rw [natDegree_pow]
  omega

noncomputable def encode (hk : 0 < k) (m : Fin k → F) : Row F k := by
  let p := interpolate Finset.univ nodes m
  have hp : p.natDegree < k := by
    by_cases hz : p = 0
    · simpa [hz] using hk
    apply (natDegree_lt_iff_degree_lt hz).mpr
    simpa [p] using degree_interpolate_lt (s := Finset.univ) m nodes.injective.injOn
  refine ⟨p, (p ^ 3 - p) /ₘ Z nodes, hp, ?_⟩
  rw [Z, natDegree_divByMonic _ nodal_monic, natDegree_nodal, Finset.card_univ, Fintype.card_fin]
  have := cubic_lt p hp
  omega

theorem encode_eval (hk : 0 < k) (m : Fin k → F) (j : Fin k) :
    (encode nodes hk m).main.eval (nodes j) = m j :=
  eval_interpolate_at_node m nodes.injective.injOn (Finset.mem_univ j)

theorem encode_test (hk : 0 < k) (m : Fin k → F) (hm : ∀ j, ternary (m j)) (x : F) :
    test nodes x ((encode nodes hk m).main.eval x) ((encode nodes hk m).quotient.eval x) := by
  let p := (encode nodes hk m).main
  let f := p ^ 3 - p
  have div := modByMonic_add_div f (Z nodes)
  have rem : f %ₘ Z nodes = 0 := by
    apply eq_zero_of_degree_lt_of_eval_index_eq_zero Finset.univ nodes.injective.injOn
    · rw [Z, ← degree_nodal (v := (nodes : Fin k → F))]
      exact degree_modByMonic_lt _ nodal_monic
    intro j hj
    have h := congrArg (eval (nodes j)) div
    simpa only [eval_add, eval_mul, Z, eval_nodal_at_node hj, zero_mul, add_zero, f, p,
      eval_sub, eval_pow, encode_eval, (ternary_iff _).mp (hm j)] using h
  rw [rem, zero_add] at div
  unfold test
  rw [← eval_pow, ← eval_sub, ← eval_mul]
  exact congrArg (eval x) div.symm

private theorem degree_lt_of_natDegree_lt {p : F[X]} {n : ℕ} (h : p.natDegree < n) :
    p.degree < n :=
  degree_le_natDegree.trans_lt (WithBot.coe_lt_coe.mpr h)

theorem recover_ternary (r : Row F k) (s : Finset F) (hs : 3 * k ≤ s.card)
    (ht : ∀ x ∈ s, test nodes x (r.main.eval x) (r.quotient.eval x)) (j : Fin k) :
    ternary (r.main.eval (nodes j)) := by
  have identity : r.main ^ 3 - r.main = Z nodes * r.quotient := by
    apply eq_of_degrees_lt_of_eval_finset_eq s
    · exact degree_lt_of_natDegree_lt ((cubic_lt _ r.main_lt).trans_le hs)
    · refine degree_lt_of_natDegree_lt (natDegree_mul_le.trans_lt (lt_of_lt_of_le ?_ hs))
      rw [Z, natDegree_nodal, Finset.card_univ, Fintype.card_fin]
      have := r.quotient_lt
      omega
    intro x hx
    rw [eval_sub, eval_pow, eval_mul]
    exact ht x hx
  apply (ternary_iff _).mpr
  simpa only [eval_sub, eval_pow, eval_mul, Z, eval_nodal_at_node (Finset.mem_univ j),
    zero_mul] using congrArg (eval (nodes j)) identity

noncomputable def decode (s : Finset F) (y : F → F) : Fin k → F := by
  classical
  exact fun j => (interpolate s id y).eval (nodes j)

theorem decode_eq (r : Row F k) (s : Finset F) (y : F → F) (hs : k ≤ s.card)
    (hy : ∀ x ∈ s, y x = r.main.eval x) (j : Fin k) :
    decode nodes s y j = r.main.eval (nodes j) := by
  classical
  have h := eq_interpolate_of_eval_eq (s := s) (f := r.main) y (Set.injOn_id _)
    (degree_lt_of_natDegree_lt (r.main_lt.trans_le hs))
    (fun x hx => (hy x hx).symm)
  exact congrArg (eval (nodes j)) h.symm

#audit_axioms ProtogaLattice.Akita.K30.Fresh.Code.Row
#audit_axioms ProtogaLattice.Akita.K30.Fresh.Code.Z
#audit_axioms ProtogaLattice.Akita.K30.Fresh.Code.test
#audit_axioms ProtogaLattice.Akita.K30.Fresh.Code.ternary
#audit_axioms ProtogaLattice.Akita.K30.Fresh.Code.encode
#audit_axioms ProtogaLattice.Akita.K30.Fresh.Code.encode_eval
#audit_axioms ProtogaLattice.Akita.K30.Fresh.Code.encode_test
#audit_axioms ProtogaLattice.Akita.K30.Fresh.Code.recover_ternary
#audit_axioms ProtogaLattice.Akita.K30.Fresh.Code.decode
#audit_axioms ProtogaLattice.Akita.K30.Fresh.Code.decode_eq

end ProtogaLattice.Akita.K30.Fresh.Code
