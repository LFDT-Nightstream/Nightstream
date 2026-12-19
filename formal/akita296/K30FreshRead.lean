import K30FreshRoundTrip
import K30FreshLocalBound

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

attribute [local instance] cubeOrder pointSpace
attribute [local irreducible] Application.lane

namespace Lane

open ChangeLane

variable {Root Proof Link K : Type} {m : ℕ} {Ω : Type}

theorem probability_mono [Field K] [Finite Root] [Finite Proof] [Finite Link]
    [Fintype K] [Fintype Ω] {e f : Event Root Proof Link K m Ω}
    (sub : ∀ w h M, e w h M → f w h M) :
    probability e ≤ probability f := by
  refine Finset.expect_le_expect fun w _ => Finset.expect_le_expect fun h _ =>
    Finset.expect_le_expect fun M _ => ?_
  by_cases yes : e w h M
  · rw [ite_eq_left yes, ite_eq_left (sub w h M yes)]
  · rw [ite_eq_right yes]
    split <;> norm_num

variable [Field K] [DecidableEq K] {r : Change.Programs}
    (D : Setup Root Proof Link K m) (b : Model r Root Proof Link (D.acc 0)) (c : Fin 4)

def read : Opener D b c := fun s xs f =>
  let u := Local.present D b c s f
  Local.recover D (b.pcs s c) (s, c) (key (app r s c) (List.ofFn s)) xs u.image u.receipt

theorem preserves (s : Seed) (xs : List (Query Root Proof Link K m)) (f : Fold D b c s)
    (solved : validOpening D b c s f (opener D b c s xs f)) :
    validOpening D b c s f (read D b c s xs f) := by
  let u := Local.present D b c s f
  exact Local.preserves D (b.pcs s c) (s, c) (key (app r s c) (List.ofFn s))
    xs u.image u.receipt solved

theorem read_le [Finite Root] [Finite Proof] [Finite Link] [Fintype K] [Fintype Ω]
    (k : Fin 2) (p : Source D b c Ω) :
    probability (miss D b c k p (read D b c)) ≤ probability (failed D b c k p) := by
  rw [← observed D b c k p]
  apply probability_mono
  rintro w h M ⟨f, hit, invalid⟩
  exact ⟨f, hit, fun solved => invalid (preserves D b c w.1 _ f solved)⟩

end Lane

namespace Local

open Lane

variable {Root Proof Link K : Type} {m : ℕ} [Field K] [DecidableEq K]
    (D : Setup Root Proof Link K m) (C : Seed → Pcs Root Proof Link)
    (A : Seed → Key) (c : Fin 4)

abbrev read (s : Seed) : Extractor Root Proof Link K m := recover D (C s) (s, c) (A s)

theorem read_le {Ω : Type} [Fintype Ω] [Finite Root] [Finite Proof] [Finite Link] [Fintype K]
    (p : Seed → Ω → Algorithm D) :
    probability (fails D C A c p (read D C A c)) ≤
    probability (fails D C A c p (find D C A c)) := by
  apply Lane.probability_mono
  rintro w h M ⟨f, out, ok, invalid⟩
  exact ⟨f, out, ok, fun solved => invalid (preserves D (C w.1) (w.1, c) (A w.1)
    _ f.image f.receipt solved)⟩

end Local

namespace Lane

theorem read_uniform {Root Proof Link K : Type} {m : ℕ} [Field K] [DecidableEq K]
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
  refine ⟨Lane.read D b, ?_⟩
  intro Tape _ _ c k p q count budget curve challenge point interpolation image
  have h := Lane.bound D b c k p count budget curve challenge point interpolation image
  have le := Lane.read_le D b c k p
  exact ⟨le.trans h.1, le.trans_lt h.2⟩

end Lane

open Lane

namespace Local

theorem read_bound {Root Proof Link K Tape : Type} {m : ℕ} [Field K] [DecidableEq K]
    [Finite Root] [Finite Proof] [Finite Link] [Fintype K] [Fintype Tape] [Nonempty Tape]
    (D : Setup Root Proof Link K m) (C : Seed → Local.Pcs Root Proof Link)
    (A : Seed → Key) (c : Fin 4) (p : Seed → Tape → Local.Algorithm D)
    {q : ℕ} (count : ∀ s ω, (p s ω).Bounded q) (budget : q + 16 ≤ 2 ^ 40)
    (curve : probability (Local.curveConflict D p) ≤ 1 / 2 ^ 23)
    (challenge : probability (Local.curveAgreement D p) ≤ 1 / 2 ^ 23)
    (point : Local.risk D C A c p (Local.doubleAnswer D) ≤ 1 / 2 ^ 23)
    (interpolation : Local.risk D C A c p (Local.rebind D) ≤ 1 / 2 ^ 23)
    (image : Local.risk D C A c p (Local.linear D) ≤ 1 / 2 ^ 23) :
    probability (Local.fails D C A c p (Local.read D C A c)) ≤ 41 / 2 ^ 26 ∧
    probability (Local.fails D C A c p (Local.read D C A c)) < 1 / 2 ^ 20 := by
  have h := Local.bound D C A c p count budget curve challenge point interpolation image
  have le := Local.read_le D C A c p
  exact ⟨le.trans h.1, le.trans_lt h.2⟩

end Local

end Arithmetic

end
end ProtogaLattice.Akita.K30.Fresh

#audit_axioms ProtogaLattice.Akita.K30.Fresh.Arithmetic.Lane.probability_mono
#audit_axioms ProtogaLattice.Akita.K30.Fresh.Arithmetic.Lane.read
#audit_axioms ProtogaLattice.Akita.K30.Fresh.Arithmetic.Lane.preserves
#audit_axioms ProtogaLattice.Akita.K30.Fresh.Arithmetic.Lane.read_le
#audit_axioms ProtogaLattice.Akita.K30.Fresh.Arithmetic.Local.read
#audit_axioms ProtogaLattice.Akita.K30.Fresh.Arithmetic.Local.read_le
#audit_axioms ProtogaLattice.Akita.K30.Fresh.Arithmetic.Lane.read_uniform
#audit_axioms ProtogaLattice.Akita.K30.Fresh.Arithmetic.Local.read_bound
