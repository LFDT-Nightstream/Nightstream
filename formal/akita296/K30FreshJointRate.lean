import K30FreshSingleRun
import K30FreshProjectedReports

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

variable {Root Proof Link K : Type} {m : ℕ} [Field K] [DecidableEq K]
    {r : Change.Programs} (D : Setup Root Proof Link K m) (b : Model r Root Proof Link (D.acc 0))
    (c : Fin 4) (k : Fin 2) {Ω : Type} (p : Source D b c Ω)

abbrev presentations (s : Seed) (ω : Ω) := localTurn D b c s k (p s ω)

def reportedOnce : Event Root Proof Link K m Ω :=
  Local.noticed D (fun s => b.pcs s c) (fun s => key (app r s c) (List.ofFn s)) c
    (presentations D b c k p)

theorem reportedOnce_iff (w : Seed × Ω) (h : H Root Proof Link) (M : Randomness K m) :
    reportedOnce D b c k p w h M ↔
      curveConflict D b c k p w h M ∨ agreement D b c k p w h M ∨
      doubleAnswer D b c k p w h M ∨ rebind D b c k p w h M ∨ linear D b c k p w h M := by
  obtain ⟨a, b₁, d, e, f⟩ := five_reports D b c w.1 k h M p w.2
  rw [← a, ← b₁, ← d, ← e, ← f]
  simp only [reportedOnce, Local.noticed, Local.notice, Local.detected, Local.flagged,
    presentations, and_or_left, exists_or]

variable [Finite Root] [Finite Proof] [Finite Link] [Fintype K] [Fintype Ω]

def jointRate (q : ℕ) : ℝ :=
  Local.rate D (fun s => b.pcs s c) (fun s => key (app r s c) (List.ofFn s)) c
    (presentations D b c k p) q

theorem jointRate_eq {q : ℕ} (count : ∀ s ω, (p s ω).Bounded q) :
    jointRate D b c k p q = probability (reportedOnce D b c k p) :=
  Local.rate_eq D _ _ _ (presentations D b c k p)
    (fun s ω => local_bound D b c s k _ (count s ω))

theorem jointRate_le {q : ℕ} (count : ∀ s ω, (p s ω).Bounded q) :
    jointRate D b c k p q ≤ probability (curveConflict D b c k p) +
      (probability (agreement D b c k p) + (probability (doubleAnswer D b c k p) +
      (probability (rebind D b c k p) + probability (linear D b c k p)))) := by
  let empty : Event Root Proof Link K m Ω := fun _ _ _ => False
  have zero : probability empty = 0 := by simp [probability, empty]
  rw [jointRate_eq D b c k p count, ← zero_add (probability (curveConflict D b c k p) + _),
    ← zero]
  exact union _ _ _ _ _ _ _ fun w a M hit => Or.inr ((reportedOnce_iff D b c k p w a M).mp hit)

variable [Nonempty Ω]

theorem single_run {q : ℕ} (count : ∀ s ω, (p s ω).Bounded q) (budget : q + 16 ≤ 2 ^ 40) :
    probability (miss D b c k p (read D b c)) ≤ jointRate D b c k p q + 1 / 2 ^ 26 := by
  have le := read_le D b c k p
  rw [← observed D b c k p] at le
  refine le.trans ?_
  refine le_trans ?_ (Local.ticket_run D (fun s => b.pcs s c)
    (fun s => key (app r s c) (List.ofFn s)) c (presentations D b c k p)
    (fun s ω => local_bound D b c s k _ (count s ω)) budget)
  refine Finset.expect_le_expect fun w _ => Finset.expect_le_expect fun a _ =>
    Finset.expect_le_expect fun M _ => ?_
  split
  next fail =>
    have incident := misses D b c w.1 k (p w.1 w.2) a M fail
    split
    · exact le_rfl
    · rename_i missed
      exact (missed incident).elim
  next => positivity

theorem joint_bound {q : ℕ} (count : ∀ s ω, (p s ω).Bounded q) (budget : q + 16 ≤ 2 ^ 40)
    (cap : jointRate D b c k p q ≤ 5 / 2 ^ 23) :
    probability (miss D b c k p (read D b c)) ≤ 41 / 2 ^ 26 ∧
    probability (miss D b c k p (read D b c)) < 1 / 2 ^ 20 := by
  have h := (single_run D b c k p count budget).trans (add_le_add cap le_rfl)
  exact ⟨h.trans (by norm_num), h.trans_lt (by norm_num)⟩

end Lane

end Arithmetic

end
end ProtogaLattice.Akita.K30.Fresh

#audit_axioms ProtogaLattice.Akita.K30.Fresh.Arithmetic.Lane.presentations
#audit_axioms ProtogaLattice.Akita.K30.Fresh.Arithmetic.Lane.reportedOnce
#audit_axioms ProtogaLattice.Akita.K30.Fresh.Arithmetic.Lane.reportedOnce_iff
#audit_axioms ProtogaLattice.Akita.K30.Fresh.Arithmetic.Lane.jointRate
#audit_axioms ProtogaLattice.Akita.K30.Fresh.Arithmetic.Lane.jointRate_eq
#audit_axioms ProtogaLattice.Akita.K30.Fresh.Arithmetic.Lane.jointRate_le
#audit_axioms ProtogaLattice.Akita.K30.Fresh.Arithmetic.Lane.single_run
#audit_axioms ProtogaLattice.Akita.K30.Fresh.Arithmetic.Lane.joint_bound
