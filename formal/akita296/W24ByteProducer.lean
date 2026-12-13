import W24ByteGame
import W24ByteLaw

set_option autoImplicit false

namespace ProtogaLattice.Akita.Fresh24.Starstream.Work.Bytes

open NightstreamFPrime.Spec.Compression.Akita
open NightstreamFPrime.Spec.Checkpoint (expect_pair)
open Digest (Run)
open Digest.ByteOracle (Encoding empty encode mean supply frozen combined project)
open W24 (SetupVector)
open scoped BigOperators
attribute [local instance low] Classical.propDecidable

noncomputable section

variable {M K R D A B Seed : Type} [Nonempty D] [Fintype Seed] [Fintype D] [Fintype R] (e : Encoding M)
  {limit : ℕ} (a : Producer Seed K R ByteArray D A limit) (verify : A → Run K R M D B)

def compile : Producer (Coins e a) K R M D A limit where
  run s c := supply e (frozen c.2) (a.run s c.1)
  ledger s c := a.ledger s c.1
  worst s c := a.worst s c.1
  bound s c := Digest.ByteOracle.supply_total e _ _ (a.bound s c.1)

theorem ledger (s : SetupVector) (c : Coins e a) :
    (compile e a).ledger s c = a.ledger s c.1 := rfl

def rawHash (c : Coins e a) (h : M → D) : ByteArray → D := combined e (frozen c.2) h

theorem original (s : SetupVector) (c : Coins e a) (h : M → D) (fs : K → R) :
    let hash := rawHash e a c h
    ((compile e a).run s c).eval fs h = (a.run s c.1).eval fs hash ∧
    ((compile e a).run s c).trace fs h = ((a.run s c.1).trace fs hash).filterMap (project e) ∧
    (((compile e a).run s c).follow verify).eval fs h =
      (play e a verify s c.1).eval fs hash ∧
    (((compile e a).run s c).follow verify).trace fs h =
      ((play e a verify s c.1).trace fs hash).filterMap (project e) := by
  intro hash
  have eq : hash ∘ e.pack = h := by
    funext m
    simp only [Function.comp_apply, hash, rawHash, combined, e.left]
  have result : ((compile e a).run s c).eval fs h = (a.run s c.1).eval fs hash :=
    Digest.ByteOracle.supply_eval e _ _ fs h
  have trace : ((compile e a).run s c).trace fs h =
      ((a.run s c.1).trace fs hash).filterMap (project e) :=
    Digest.ByteOracle.supply_trace e _ _ fs h
  refine ⟨result, trace, ?_, ?_⟩
  · rw [Run.eval_follow, returned, result, eq]
  · rw [Run.trace_follow, queries, result, trace, eq, List.filterMap_append]
    congr 1
    generalize ((verify _).trace fs h) = xs
    induction xs with
    | nil => rfl
    | cons q qs ih => cases q <;> simp [project, e.left, ← ih]

def frozenRead : K ⊕ ByteArray → Option ByteArray
  | .inl _ => none
  | .inr x => if e.read x = none then some x else none

theorem charged (s : SetupVector) (c : Coins e a) (h : M → D) (fs : K → R) :
    let trace := (a.run s c.1).trace fs (rawHash e a c h)
    let l := (compile e a).ledger s c
    let queries := ((compile e a).run s c).trace fs h
    queries.length + (trace.filterMap (frozenRead e)).length = trace.length ∧
    trace.length ≤ l.onlineQueries := by
  intro trace l queries
  refine ⟨?_, (a.bound s c.1).length_le fs _⟩
  have eq : queries = trace.filterMap (project e) :=
    Digest.ByteOracle.supply_trace e _ _ fs h
  rw [eq]
  clear eq
  generalize trace = xs
  induction xs with
  | nil => rfl
  | cons q qs ih =>
    cases q with
    | inl k => simp only [List.filterMap_cons, frozenRead, project, List.length_cons]; omega
    | inr x =>
      cases hx : e.read x <;>
        simp only [List.filterMap_cons, frozenRead, project, hx, Option.map, reduceCtorEq,
          ↓reduceIte, List.length_cons] <;> omega

variable [Fintype M] [DecidableEq M]

theorem score_eq (s : SetupVector) (seed : Seed) (fs : K → R) (score : B → ℝ) :
    mean fs score (play e a verify s seed) empty =
      𝔼 t : ↥(support e a) → D, 𝔼 h : M → D,
        score ((((compile e a).run s (seed, t)).follow verify).eval fs h) := by
  have bound : Digest.ByteOracle.reachable e (play e a verify s seed) ⊆ support e a := by
    rw [play, Digest.ByteOracle.reachable_follow]
    exact covers e a s seed
  rw [Digest.ByteOracle.simulation e _ _ _ _ bound]
  refine Finset.expect_congr rfl fun t _ => Finset.expect_congr rfl fun h _ => ?_
  rw [(original e a verify s (seed, t) h fs).2.2.1]
  rfl

variable [Fintype (K → R)]

theorem probability_eq (bad : B → Prop) (s : SetupVector) :
    probability e a verify bad s =
      𝔼 c : Coins e a, 𝔼 h : M → D, 𝔼 fs : K → R,
        if bad ((((compile e a).run s c).follow verify).eval fs h) then (1 : ℝ) else 0 := by
  unfold probability Coins
  rw [expect_pair]
  refine Finset.expect_congr rfl fun seed _ => ?_
  simp_rw [score_eq]
  rw [Finset.expect_comm]
  refine Finset.expect_congr rfl fun t _ => ?_
  rw [Finset.expect_comm]

end
end ProtogaLattice.Akita.Fresh24.Starstream.Work.Bytes

#audit_axioms ProtogaLattice.Akita.Fresh24.Starstream.Work.Bytes.original
#audit_axioms ProtogaLattice.Akita.Fresh24.Starstream.Work.Bytes.charged
#audit_axioms ProtogaLattice.Akita.Fresh24.Starstream.Work.Bytes.ledger
#audit_axioms ProtogaLattice.Akita.Fresh24.Starstream.Work.Bytes.score_eq
#audit_axioms ProtogaLattice.Akita.Fresh24.Starstream.Work.Bytes.probability_eq
