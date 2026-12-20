import K30FreshExtract
import K30FreshFirst

set_option autoImplicit false
set_option maxRecDepth 8192
set_option maxHeartbeats 1000000
set_option synthInstance.maxSize 512

namespace ProtogaLattice.Akita.K30.Fresh

open Exec Exec.IVC Exec.IVC.AdaptiveFoldGame Math Relations Protocols Protocols.IVC
open scoped Matrix
attribute [local instance] Circuit.fact_nonSquare_v1

noncomputable section

namespace Arithmetic

open Classical
open scoped BigOperators

attribute [local instance] cubeOrder
attribute [local instance] pointSpace
attribute [local irreducible] Application.lane

namespace Lane

open ChangeLane

variable {Root Proof Link K : Type} {m : ℕ} [Field K] {r : Change.Programs}
    (D : Setup Root Proof Link K m) (b : Model r Root Proof Link (D.acc 0)) (c : Fin 4)

variable (s : Seed) (k : Fin 2)

def verifier : Scheme (types b.register s c) :=
  scheme (D.acc 0) (scopedTest (PCS.test (b.pcs s c)) (s, c)) (app r s c)
    (List.ofFn s) (b.digest s c) 0

def relationsAt (h : H Root Proof Link) (M : Randomness K m) : Relations (types b.register s c) :=
  relation (D.acc M) (scopedTest (PCS.test (b.pcs s c)) (s, c)) (app r s c)
    (List.ofFn s) (b.digest s c) (b.decode s c) h

variable (t : Producer D b c s) (h : H Root Proof Link) (M : Randomness K m)

def reached (f : Fold D b c s) : Prop :=
  let S := verifier D b c s
  let R := relationsAt D b c s h M
  ∃ z, t.run h (D.oracle M h) = some z ∧ z.1.steps = 3 ∧ Route.valid S R z.1 ∧
    Route.checked S R z.2 k.val 2 (Route.start S R z.1) = some f

theorem reached_iff (f : Fold D b c s) :
    reached D b c s k t h M f ↔ (trial D b c s t h M).reached 2 k.val h f := by
  constructor
  · rintro ⟨z, out, length, valid, check⟩
    refine ⟨z, (original_output D b c s t h M).trans ?_, length.le, valid, check⟩
    exact Option.filter_eq_some_iff.mpr ⟨out, beq_iff_eq.mpr length⟩
  · rintro ⟨z, out, _, valid, check⟩
    have eq := Option.filter_eq_some_iff.mp ((original_output D b c s t h M).symm.trans out)
    exact ⟨z, eq.1, eq_of_beq eq.2, valid, check⟩

theorem first_or_collision (z : Path (types b.register s c))
    (out : t.run h (D.oracle M h) = some z) (length : z.1.steps = 3)
    (valid : Route.valid (verifier D b c s) (relationsAt D b c s h M) z.1) :
    let S := verifier D b c s
    let R := relationsAt D b c s h M
    reached D b c s 1 t h M (Route.firstFold R z.1) ∨
    Extraction.Valid S R (Route.claim R z.1)
      (.collision (Route.expected S z.1) (Route.decoded R z.1)) := by
  rcases Route.first_or_collision _ _ _ ((trial D b c s t h M).circuit h)
      valid 1 length z.2 with hit | clash
  · exact .inl ⟨z, out, length, valid, hit⟩
  · exact .inr clash

abbrev Opener := ∀ s, List (Query Root Proof Link K m) → Fold D b c s → Unmix.Vector

def validOpening (f : Fold D b c s) (v : Unmix.Vector) : Prop :=
  (negaNorm Params.v1Modulus 64).vecNorm v ≤ 1 ∧
    key (app r s c) (List.ofFn s) *ᵥ v = (fun i => RqC.toRq (f.fresh.1 i))

variable {Ω : Type} (p : Source D b c Ω)

def miss (opener : Opener D b c) : Event Root Proof Link K m Ω := fun w a N =>
  let u := p w.1 w.2
  ∃ f, reached D b c w.1 k u a N f ∧
    ¬ validOpening D b c w.1 f (opener w.1 (u.queries a (D.oracle N a)) f)

def opener [DecidableEq K] : Opener D b c := fun s => recover D b c s

theorem observed [DecidableEq K] :
    miss D b c k p (opener D b c) = failed D b c k p := by
  funext w a N
  apply propext
  change (∃ f, reached D b c w.1 k (p w.1 w.2) a N f ∧ _) ↔ _
  unfold failed Run.failure
  rw [original_log D b c w.1 _ a N]
  exact exists_congr fun f => and_congr (reached_iff D b c w.1 k _ a N f) Iff.rfl

theorem same_opening [DecidableEq K] (f : Fold D b c s)
    (t' : Producer D b c s) (h' : H Root Proof Link) (M' : Randomness K m)
    (same : t.queries h (D.oracle M h) = t'.queries h' (D.oracle M' h')) :
    (trial D b c s t h M).recover ((trial D b c s t h M).producer.queries h) f =
    (trial D b c s t' h' M').recover ((trial D b c s t' h' M').producer.queries h') f := by
  rw [original_log, original_log, same]
  rfl

theorem uniform {Root Proof Link K : Type} {m : ℕ} [Field K] [DecidableEq K]
    [Finite Root] [Finite Proof] [Finite Link] [Fintype K] {r : Change.Programs}
    (D : Setup Root Proof Link K m) (b : ChangeLane.Model r Root Proof Link (D.acc 0)) :
    ∃ extract : ∀ c, Opener D b c,
      ∀ {Tape : Type} [Fintype Tape] [Nonempty Tape] (c : Fin 4) (k : Fin 2)
        (p : Source D b c Tape) {q : ℕ},
        (∀ s ω, (p s ω).Bounded q) → q + 16 ≤ 2 ^ 40 →
        probability (curveConflict D b c k p) ≤ 1 / 2 ^ 23 →
        probability (agreement D b c k p) ≤ 1 / 2 ^ 23 →
        probability (doubleAnswer D b c k p) ≤ 1 / 2 ^ 23 →
        probability (rebind D b c k p) ≤ 1 / 2 ^ 23 →
        probability (linear D b c k p) ≤ 1 / 2 ^ 23 →
        probability (miss D b c k p (extract c)) ≤ 41 / 2 ^ 26 ∧
        probability (miss D b c k p (extract c)) < 1 / 2 ^ 20 := by
  refine ⟨fun c => Lane.opener D b c, ?_⟩
  intro Tape _ _ c k p q count budget curve challenge point interpolation image
  rw [observed D b c k p]
  exact bound D b c k p count budget curve challenge point interpolation image

end Lane

end Arithmetic

end
end ProtogaLattice.Akita.K30.Fresh

#audit_axioms ProtogaLattice.Akita.K30.Fresh.Arithmetic.Lane.verifier
#audit_axioms ProtogaLattice.Akita.K30.Fresh.Arithmetic.Lane.relationsAt
#audit_axioms ProtogaLattice.Akita.K30.Fresh.Arithmetic.Lane.reached
#audit_axioms ProtogaLattice.Akita.K30.Fresh.Arithmetic.Lane.reached_iff
#audit_axioms ProtogaLattice.Akita.K30.Fresh.Arithmetic.Lane.first_or_collision
#audit_axioms ProtogaLattice.Akita.K30.Fresh.Arithmetic.Lane.Opener
#audit_axioms ProtogaLattice.Akita.K30.Fresh.Arithmetic.Lane.validOpening
#audit_axioms ProtogaLattice.Akita.K30.Fresh.Arithmetic.Lane.miss
#audit_axioms ProtogaLattice.Akita.K30.Fresh.Arithmetic.Lane.opener
#audit_axioms ProtogaLattice.Akita.K30.Fresh.Arithmetic.Lane.observed
#audit_axioms ProtogaLattice.Akita.K30.Fresh.Arithmetic.Lane.same_opening
#audit_axioms ProtogaLattice.Akita.K30.Fresh.Arithmetic.Lane.uniform
