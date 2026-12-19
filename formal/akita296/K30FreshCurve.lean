import K30FreshMask
import Mathlib.LinearAlgebra.Lagrange

set_option autoImplicit false

namespace ProtogaLattice.Akita.K30.Fresh.Arithmetic.Curve

noncomputable section

open Classical

abbrev State (K : Type) (m : ℕ) := Option (Wire K m × K)
abbrev Hint (K : Type) (m : ℕ) := Fin (32 * m + 1) → K

variable {K : Type} [Field K] {m : ℕ} {Root Proof : Type}

def batch (queries : List (Point Root Proof)) (len : queries.length = 16) :
    Fin 16 → Point Root Proof :=
  fun i => queries.get (Fin.cast len.symm i)

theorem batch_all (queries : List (Point Root Proof)) (len : queries.length = 16)
    (P : Point Root Proof → Prop) :
    (∀ p ∈ queries, P p) ↔ ∀ i, P (batch queries len i) := by
  constructor
  · exact fun h i => h _ (List.get_mem ..)
  · intro h p hp
    obtain ⟨i, rfl⟩ := List.mem_iff_get.mp hp
    exact h (Fin.cast len i)

def fit {n : ℕ} (xs : Fin (n + 1) ↪ K) (ys : Fin (n + 1) → K) : Polynomial K :=
  Lagrange.interpolate Finset.univ xs ys

private theorem fit_eval {n : ℕ} (xs : Fin (n + 1) ↪ K) (ys : Fin (n + 1) → K) (i) :
    (fit xs ys).eval (xs i) = ys i :=
  Lagrange.eval_interpolate_at_node ys xs.injective.injOn (Finset.mem_univ i)

private theorem fit_degree {n : ℕ} (xs : Fin (n + 1) ↪ K) (ys : Fin (n + 1) → K) :
    (fit xs ys).natDegree ≤ n := by
  by_cases hz : fit xs ys = 0
  · simp [hz]
  apply Nat.le_of_lt_succ
  apply (Polynomial.natDegree_lt_iff_degree_lt hz).mpr
  simpa only [fit, Nat.succ_eq_add_one, Finset.card_univ, Fintype.card_fin] using
    Lagrange.degree_interpolate_lt (s := Finset.univ) ys xs.injective.injOn

variable (address : Point Root Proof → Wire K m) (nodes : Fin 17 ↪ K)
  (samples : Fin (32 * m + 1) ↪ K)
  (challenge : State K m → (Fin 16 → Point Root Proof) → Hint K m → K)
  (view : Oracle Root Proof → Wire K m → K)
  (valid : ∀ h p, view h (address p) = 1 ↔ h p = 0)
  (low : ∀ h, AlongCurves m (view h))

variable (a : State K m) (qs : Fin 16 → Point Root Proof) (hint : Hint K m)

def claims : Fin 17 → Wire K m × K :=
  Fin.cases (a.getD (address (qs 0), 1)) (fun i => (address (qs i), 1))

def path (x : K) : Wire K m :=
  fun j => (fit nodes (fun i => (claims address a qs i).1 j)).eval x

theorem path_node (i : Fin 17) :
    path address nodes a qs (nodes i) = (claims address a qs i).1 := by
  funext j
  exact fit_eval nodes (fun k => (claims address a qs k).1 j) i

def accepts (V : Wire K m → K) : State K m → Prop
  | none => True
  | some (z, y) => V z = y

include valid in
theorem claims_iff (h : Oracle Root Proof) :
    (∀ i, view h (claims address a qs i).1 = (claims address a qs i).2) ↔
      accepts (view h) a ∧ ∀ i, h (qs i) = 0 := by
  constructor
  · intro ok
    refine ⟨?_, fun i => (valid h _).mp (ok i.succ)⟩
    cases a with
    | none => trivial
    | some val => exact ok 0
  · rintro ⟨prior, paid⟩ i
    refine Fin.cases ?_ (fun j => (valid h _).mpr (paid j)) i
    cases a with
    | none => exact (valid h _).mpr (paid 0)
    | some val => exact prior

def honest (V : Wire K m → K) (prior : State K m) (points : Fin 16 → Point Root Proof) :
    Hint K m :=
  fun i => V (path address nodes prior points (samples i))

theorem honest_eval (V : Wire K m → K) (degree : AlongCurves m V) (x : K) :
    (fit samples (honest address nodes samples V a qs)).eval x = V (path address nodes a qs x) := by
  obtain ⟨g, dg, eg⟩ := degree
    (fun j => fit nodes (fun i => (claims address a qs i).1 j)) (fun _ => fit_degree ..)
  have eq : g = fit samples (honest address nodes samples V a qs) := by
    apply Lagrange.eq_interpolate_of_eval_eq _ samples.injective.injOn
    · rw [Finset.card_univ, Fintype.card_fin]
      exact lt_of_le_of_lt (Polynomial.natDegree_le_iff_degree_le.mp dg)
        (WithBot.coe_lt_coe.mpr (Nat.lt_succ_self _))
    · exact fun i _ => eg (samples i)
  rw [← eq]
  exact eg x

def checks : Prop :=
  ∀ i, (fit samples hint).eval (nodes i) = (claims address a qs i).2

def output : State K m :=
  let x := challenge a qs hint
  some (path address nodes a qs x, (fit samples hint).eval x)

def update (prior : State K m) (queries : List (Point Root Proof)) (data : Hint K m) :
    Option (State K m) :=
  if len : queries.length = 16 then
    if checks address nodes samples prior (batch queries len) data then
      some (output address nodes samples challenge prior (batch queries len) data)
    else none
  else none

def advance (h : Oracle Root Proof) (prior : State K m) (queries : List (Point Root Proof)) :
    Hint K m × State K m :=
  if len : queries.length = 16 then
    let points := batch queries len
    let data := honest address nodes samples (view h) prior points
    (data, output address nodes samples challenge prior points data)
  else (fun _ => 0, none)

include valid low in
theorem complete (h : Oracle Root Proof) (prior : State K m) (queries : List (Point Root Proof))
    (len : queries.length = 16) (ok : accepts (view h) prior) (paid : ∀ p ∈ queries, h p = 0) :
    let result := advance address nodes samples challenge view h prior queries
    update address nodes samples challenge prior queries result.1 = some result.2 ∧
      accepts (view h) result.2 := by
  have eq := (claims_iff address view valid prior (batch queries len) h).mpr
    ⟨ok, (batch_all queries len (fun p => h p = 0)).mp paid⟩
  have pass : checks address nodes samples prior (batch queries len)
      (honest address nodes samples (view h) prior (batch queries len)) := by
    intro i
    rw [honest_eval address nodes samples _ _ _ (low h), path_node]
    exact eq i
  simp only [advance, update, dite_eq_left len, ite_eq_left pass]
  exact ⟨trivial, (honest_eval address nodes samples _ _ _ (low h) _).symm⟩

def accumulator (binding : ∀ h p, view h (address p) = 1 ↔ h p = 0)
    (degree : ∀ h, AlongCurves m (view h)) : Accumulator Root Proof where
  State := State K m
  Hint := Hint K m
  empty := none
  update _ := update address nodes samples challenge
  accepts h := accepts (view h)
  init _ := trivial
  advance := advance address nodes samples challenge view
  complete := complete address nodes samples challenge view binding degree

theorem deferred :
    DeferredUpdate (accumulator address nodes samples challenge view valid low) :=
  fun _ _ => rfl

def difference (V : Wire K m → K) (prior : State K m) (points : Fin 16 → Point Root Proof)
    (data : Hint K m) : Polynomial K :=
  fit samples data - fit samples (honest address nodes samples V prior points)

theorem difference_degree (V : Wire K m → K) :
    (difference address nodes samples V a qs hint).natDegree ≤ 32 * m :=
  (Polynomial.natDegree_sub_le _ _).trans (max_le (fit_degree ..) (fit_degree ..))

def RootHit (V : Wire K m → K) (prior : State K m) (queries : List (Point Root Proof))
    (data : Hint K m) : Prop :=
  ∃ len : queries.length = 16,
    let points := batch queries len
    let d := difference address nodes samples V prior points data
    d ≠ 0 ∧ d.eval (challenge prior points data) = 0

theorem difference_eval (V : Wire K m → K) (degree : AlongCurves m V) (x : K) :
    (difference address nodes samples V a qs hint).eval x =
      (fit samples hint).eval x - V (path address nodes a qs x) := by
  rw [difference, Polynomial.eval_sub, honest_eval address nodes samples a qs V degree]

theorem invalid_rootHit (h : Oracle Root Proof)
    (u : Update (accumulator address nodes samples challenge view valid low))
    (bad : invalid (accumulator address nodes samples challenge view valid low) h u) :
    RootHit address nodes samples challenge (view h) u.prior u.queries u.hint := by
  rcases u with ⟨prior, queries, data, next⟩
  change State K m at prior next
  change Hint K m at data
  rcases bad with ⟨step, accepted, fail⟩
  change update address nodes samples challenge prior queries data = some next at step
  unfold update at step
  split at step
  · rename_i len
    split at step
    · rename_i pass
      obtain rfl := Option.some.inj step
      refine ⟨len, ?_, ?_⟩
      · intro zero
        apply fail
        have eq : ∀ i, view h (claims address prior (batch queries len) i).1 =
            (claims address prior (batch queries len) i).2 := by
          intro i
          have e := difference_eval address nodes samples prior (batch queries len) data
            (view h) (low h) (nodes i)
          rw [zero, Polynomial.eval_zero, path_node, pass i] at e
          exact (sub_eq_zero.mp e.symm).symm
        obtain ⟨old, paid⟩ := (claims_iff address view valid prior (batch queries len) h).mp eq
        exact ⟨old, (batch_all queries len (fun p => h p = 0)).mpr paid⟩
      · rw [difference_eval address nodes samples _ _ _ _ (low h)]
        exact sub_eq_zero.mpr (Eq.symm accepted)
    · contradiction
  · contradiction

theorem roots_bound (V : Wire K m → K) :
    (difference address nodes samples V a qs hint).roots.toFinset.card ≤ 32 * m :=
  (Multiset.toFinset_card_le _).trans
    ((Polynomial.card_roots' _).trans (difference_degree address nodes samples a qs hint V))

theorem rootHit_bound (V : Wire K m → K) (queries : List (Point Root Proof)) (xs : Finset K)
    (hits : ∀ x ∈ xs, RootHit address nodes samples (fun _ _ _ => x) V a queries hint) :
    xs.card ≤ 32 * m := by
  by_cases len : queries.length = 16
  · apply le_trans _ (roots_bound address nodes samples a (batch queries len) hint V)
    apply Finset.card_le_card
    intro x hx
    obtain ⟨_, nz, root⟩ := hits x hx
    exact Multiset.mem_toFinset.mpr ((Polynomial.mem_roots nz).mpr root)
  · have empty : xs = ∅ :=
      Finset.eq_empty_iff_forall_notMem.mpr fun x hx => len (hits x hx).choose
    simp [empty]

end
end ProtogaLattice.Akita.K30.Fresh.Arithmetic.Curve

#audit_axioms ProtogaLattice.Akita.K30.Fresh.Arithmetic.Curve.State
#audit_axioms ProtogaLattice.Akita.K30.Fresh.Arithmetic.Curve.Hint
#audit_axioms ProtogaLattice.Akita.K30.Fresh.Arithmetic.Curve.batch
#audit_axioms ProtogaLattice.Akita.K30.Fresh.Arithmetic.Curve.batch_all
#audit_axioms ProtogaLattice.Akita.K30.Fresh.Arithmetic.Curve.fit
#audit_axioms ProtogaLattice.Akita.K30.Fresh.Arithmetic.Curve.claims
#audit_axioms ProtogaLattice.Akita.K30.Fresh.Arithmetic.Curve.path
#audit_axioms ProtogaLattice.Akita.K30.Fresh.Arithmetic.Curve.path_node
#audit_axioms ProtogaLattice.Akita.K30.Fresh.Arithmetic.Curve.accepts
#audit_axioms ProtogaLattice.Akita.K30.Fresh.Arithmetic.Curve.claims_iff
#audit_axioms ProtogaLattice.Akita.K30.Fresh.Arithmetic.Curve.honest
#audit_axioms ProtogaLattice.Akita.K30.Fresh.Arithmetic.Curve.honest_eval
#audit_axioms ProtogaLattice.Akita.K30.Fresh.Arithmetic.Curve.checks
#audit_axioms ProtogaLattice.Akita.K30.Fresh.Arithmetic.Curve.output
#audit_axioms ProtogaLattice.Akita.K30.Fresh.Arithmetic.Curve.update
#audit_axioms ProtogaLattice.Akita.K30.Fresh.Arithmetic.Curve.advance
#audit_axioms ProtogaLattice.Akita.K30.Fresh.Arithmetic.Curve.complete
#audit_axioms ProtogaLattice.Akita.K30.Fresh.Arithmetic.Curve.accumulator
#audit_axioms ProtogaLattice.Akita.K30.Fresh.Arithmetic.Curve.deferred
#audit_axioms ProtogaLattice.Akita.K30.Fresh.Arithmetic.Curve.difference
#audit_axioms ProtogaLattice.Akita.K30.Fresh.Arithmetic.Curve.difference_degree
#audit_axioms ProtogaLattice.Akita.K30.Fresh.Arithmetic.Curve.RootHit
#audit_axioms ProtogaLattice.Akita.K30.Fresh.Arithmetic.Curve.difference_eval
#audit_axioms ProtogaLattice.Akita.K30.Fresh.Arithmetic.Curve.invalid_rootHit
#audit_axioms ProtogaLattice.Akita.K30.Fresh.Arithmetic.Curve.roots_bound
#audit_axioms ProtogaLattice.Akita.K30.Fresh.Arithmetic.Curve.rootHit_bound
