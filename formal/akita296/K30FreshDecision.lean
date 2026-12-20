import K30FreshAttach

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

variable {Root Proof Link K : Type} {m : ℕ} [Field K] {r : Change.Programs}
    (D : Setup Root Proof Link K m) (b : Model r Root Proof Link (D.acc 0)) (c : Fin 4)
    (s : Seed)

structure Inspection where
  claim : Fold D b c s
  transcript : Local.Transcript Root Proof Link K m
  terminal : Bool

variable [DecidableEq K]

def finish (xs : Local.Transcript Root Proof Link K m) (out : Option (Fold D b c s)) :
    Domain.Prover (PCS.Tag Root Link) (Proof × Proof) K m (Option (Inspection D b c s)) :=
  match out with
  | none => .done none
  | some f =>
    match (Local.present D b c s f).next with
    | none => .done (some ⟨f, xs, true⟩)
    | some (z, y) => .extra z fun u => .done (some ⟨f, xs, decide (u = y)⟩)

theorem finish_bound (xs : Local.Transcript Root Proof Link K m) (out : Option (Fold D b c s)) :
    (finish D b c s xs out).Bounded 1 := by
  cases out with
  | none => exact .done _ _
  | some f =>
    rw [finish]
    split
    · exact .done _ _
    · exact .extra _ _ 0 fun _ => .done _ _

variable (t : FoldProgram D b c s)

def inspectFold := Tree.observe (finish D b c s) t []

theorem inspectFold_bound {q : ℕ} (bound : t.Bounded q) :
    (inspectFold D b c s t).Bounded (q + 1) :=
  t.observe_bound _ bound (finish_bound D b c s) []

def inspectionMiss (out : Option (Inspection D b c s)) : Prop :=
  ∃ o, out = some o ∧
    baseAccepted r c s (project D b c s o.claim) ∧
    Local.check D (b.pcs s c) (s, c) (key (app r s c) (List.ofFn s))
      (Local.present D b c s o.claim) ∧
    o.terminal = true ∧
    ¬ validOpening D b c s o.claim (read D b c s o.transcript o.claim)

variable (h : H Root Proof Link) (M : Randomness K m)

theorem finish_iff (xs : Local.Transcript Root Proof Link K m) (f : Fold D b c s) :
    inspectionMiss D b c s ((finish D b c s xs (some f)).run h (D.oracle M h)) ↔
      f.Accepted (verifier D b c s) (relationsAt D b c s h M) ∧
      ¬ validOpening D b c s f (read D b c s xs f) := by
  have agree :
      f.Accepted (verifier D b c s) (relationsAt D b c s h M) ↔
      baseAccepted r c s (project D b c s f) ∧
      Local.check D (b.pcs s c) (s, c) (key (app r s c) (List.ofFn s))
        (Local.present D b c s f) ∧
      Curve.accepts (D.oracle M h) (Local.present D b c s f).next := by
    refine (accepted_iff (D.acc M) (scopedTest (PCS.test (b.pcs s c)) (s, c))
      (app r s c) (List.ofFn s) (b.digest s c) (b.decode s c) f h).trans ?_
    exact ⟨fun a => ⟨a.1, ⟨a.2.1, a.2.2.1⟩, a.2.2.2⟩,
      fun a => ⟨a.1, a.2.1.1, a.2.1.2, a.2.2⟩⟩
  rw [agree, finish]
  cases (Local.present D b c s f).next with
  | none => simp [inspectionMiss, Tree.run, Curve.accepts, and_assoc]
  | some zy =>
    obtain ⟨z, y⟩ := zy
    simp [inspectionMiss, Tree.run, Curve.accepts, and_assoc]

variable {Ω : Type} (p : ∀ s, Ω → FoldProgram D b c s)

theorem inspection_iff (w : Seed × Ω) :
    inspectionMiss D b c w.1 ((inspectFold D b c w.1 (p w.1 w.2)).run h (D.oracle M h)) ↔
    foldMiss D b c p w h M := by
  simp only [inspectFold, Tree.observe_run, List.reverse_nil, List.nil_append, foldMiss]
  cases (p w.1 w.2).run h (D.oracle M h) with
  | none => simp [finish, Tree.run, inspectionMiss]
  | some f => simp only [finish_iff, Option.some.injEq, exists_eq_left']

def finiteFold (q : ℕ) (coins : Fin (q + 1) → K) :=
  Sampling.sampler D.decode (inspectFold D b c s t) coins

theorem finiteFold_bound {q : ℕ} (bound : t.Bounded q) (coins : Fin (q + 1) → K) :
    (finiteFold D b c s t q coins).QueryBound (q + 1) :=
  Sampling.sampler_bound D.decode (inspectFold_bound D b c s t bound) coins

theorem inspection_law [Fintype K] {q : ℕ} (bound : t.Bounded q)
    (f : Option (Inspection D b c s) → ℝ) :
    𝔼 M, f ((inspectFold D b c s t).run h (D.oracle M h)) =
      𝔼 coins, f ((finiteFold D b c s t q coins).run h) :=
  Sampling.distribution D.decode h (inspectFold_bound D b c s t bound) f

variable [Finite Root] [Finite Proof] [Finite Link] [Fintype K] [Fintype Ω]

def finiteLoss (q : ℕ) : ℝ :=
  𝔼 w : Seed × Ω, 𝔼 a : H Root Proof Link, 𝔼 coins,
    if inspectionMiss D b c w.1 ((finiteFold D b c w.1 (p w.1 w.2) q coins).run a)
      then (1 : ℝ) else 0

theorem finiteLoss_eq {q : ℕ} (count : ∀ s ω, (p s ω).Bounded q) :
    finiteLoss D b c p q = probability (foldMiss D b c p) := by
  refine Finset.expect_congr rfl fun w _ => Finset.expect_congr rfl fun a _ => ?_
  refine (inspection_law D b c w.1 (p w.1 w.2) a (count w.1 w.2)
    (fun o => if inspectionMiss D b c w.1 o then (1 : ℝ) else 0)).symm.trans ?_
  refine Finset.expect_congr rfl fun N _ => ?_
  exact if_congr (inspection_iff D b c a N p w) rfl rfl

theorem finite_reduction [Nonempty Ω] {q : ℕ} (count : ∀ s ω, (p s ω).Bounded q)
    (budget : q + 16 ≤ 2 ^ 40) :
    finiteLoss D b c p q ≤ foldRate D b c p q + 1 / 2 ^ 26 := by
  rw [finiteLoss_eq D b c p count]
  exact fold_reduction D b c p count budget

end Lane

end Arithmetic

end
end ProtogaLattice.Akita.K30.Fresh

#audit_axioms ProtogaLattice.Akita.K30.Fresh.Arithmetic.Lane.Inspection
#audit_axioms ProtogaLattice.Akita.K30.Fresh.Arithmetic.Lane.finish
#audit_axioms ProtogaLattice.Akita.K30.Fresh.Arithmetic.Lane.finish_bound
#audit_axioms ProtogaLattice.Akita.K30.Fresh.Arithmetic.Lane.inspectFold
#audit_axioms ProtogaLattice.Akita.K30.Fresh.Arithmetic.Lane.inspectFold_bound
#audit_axioms ProtogaLattice.Akita.K30.Fresh.Arithmetic.Lane.inspectionMiss
#audit_axioms ProtogaLattice.Akita.K30.Fresh.Arithmetic.Lane.finish_iff
#audit_axioms ProtogaLattice.Akita.K30.Fresh.Arithmetic.Lane.inspection_iff
#audit_axioms ProtogaLattice.Akita.K30.Fresh.Arithmetic.Lane.finiteFold
#audit_axioms ProtogaLattice.Akita.K30.Fresh.Arithmetic.Lane.finiteFold_bound
#audit_axioms ProtogaLattice.Akita.K30.Fresh.Arithmetic.Lane.inspection_law
#audit_axioms ProtogaLattice.Akita.K30.Fresh.Arithmetic.Lane.finiteLoss
#audit_axioms ProtogaLattice.Akita.K30.Fresh.Arithmetic.Lane.finiteLoss_eq
#audit_axioms ProtogaLattice.Akita.K30.Fresh.Arithmetic.Lane.finite_reduction
