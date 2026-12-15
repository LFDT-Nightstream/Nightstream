import K30FreshReporter
import K30FreshRead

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

namespace Local

open Lane

variable {Root Proof Link K : Type} {m : ℕ} [Field K] (D : Setup Root Proof Link K m)

variable [DecidableEq K] (P : Pcs Root Proof Link) (id : Scope) (A : Key)
    (t : Algorithm D) (h : H Root Proof Link)

def detected (u : Record D) : Prop :=
  conflictTest D u ∨ agreementTest D u ∨
    pcsTest D P id A (PCS.duplicates P) u ∨ pcsTest D P id A (PCS.altered P) u ∨
    pcsTest D P id A (fun g s => PCS.mismatch P g s A) u

def notice (out : Option (Record D)) : Prop :=
  ∃ u, out = some u ∧ detected D P id A u

theorem notice_iff (M : Randomness K m) :
    notice D P id A ((monitor D t).run h (D.oracle M h)) ↔
      fixed D t h M ∨ agreement D t h M ∨ doubleAnswer D P id A t h M ∨
      rebind D P id A t h M ∨ linear D P id A t h M := by
  obtain ⟨a, b, c, d, e⟩ := reports D t h M P id A
  rw [← a, ← b, ← c, ← d, ← e]
  simp only [notice, detected, flagged, and_or_left, exists_or]

def finiteMonitor (q : ℕ) (coins : Fin (q + (32 * m + 1)) → K) :=
  Sampling.sampler D.decode (monitor D t) coins

theorem finiteMonitor_bound {q : ℕ} (count : t.Bounded q)
    (coins : Fin (q + (32 * m + 1)) → K) :
    (finiteMonitor D t q coins).QueryBound (q + (32 * m + 1)) :=
  Sampling.sampler_bound D.decode (monitor_bound D t count) coins

theorem monitor_law [Fintype K] {q : ℕ} (count : t.Bounded q) (f : Option (Record D) → ℝ) :
    𝔼 M, f ((monitor D t).run h (D.oracle M h)) =
      𝔼 coins, f ((finiteMonitor D t q coins).run h) :=
  Sampling.distribution D.decode h (monitor_bound D t count) f

variable {Ω : Type} (C : Seed → Pcs Root Proof Link) (B : Seed → Key)
    (c : Fin 4) (p : Seed → Ω → Algorithm D)

def noticed : Event Root Proof Link K m Ω :=
  fun w a M => notice D (C w.1) (w.1, c) (B w.1) ((monitor D (p w.1 w.2)).run a (D.oracle M a))

theorem either (w : Seed × Ω) (M : Randomness K m)
    (failure : fails D C B c p (find D C B c) w h M) :
    noticed D C B c p w h M ∨ event D C B c p (rare D) w h M := by
  rw [noticed, notice_iff]
  have loss := classify D (C w.1) (w.1, c) (B w.1) (p w.1 w.2) h M failure
  unfold event
  tauto

variable [Finite Root] [Finite Proof] [Finite Link] [Fintype K] [Fintype Ω]

def rate (q : ℕ) : ℝ :=
  𝔼 w : Seed × Ω, 𝔼 a : H Root Proof Link, 𝔼 coins,
    if notice D (C w.1) (w.1, c) (B w.1) ((finiteMonitor D (p w.1 w.2) q coins).run a)
      then (1 : ℝ) else 0

theorem rate_eq {q : ℕ} (count : ∀ s ω, (p s ω).Bounded q) :
    rate D C B c p q = probability (noticed D C B c p) := by
  refine Finset.expect_congr rfl fun w _ => Finset.expect_congr rfl fun a _ => ?_
  exact (monitor_law D (p w.1 w.2) a (count w.1 w.2) (fun o =>
    if notice D (C w.1) (w.1, c) (B w.1) o then (1 : ℝ) else 0)).symm

theorem ticket_run [Nonempty Ω] {q : ℕ} (count : ∀ s ω, (p s ω).Bounded q)
    (budget : q + 16 ≤ 2 ^ 40) :
    probability (fails D C B c p (find D C B c)) ≤ rate D C B c p q + 1 / 2 ^ 26 := by
  rw [rate_eq D C B c p count]
  refine le_trans ?_ (add_le_add le_rfl (rare_le D C B c p count budget))
  unfold risk probability
  simp only [← Finset.expect_add_distrib]
  refine Finset.expect_le_expect fun w _ => Finset.expect_le_expect fun a _ =>
    Finset.expect_le_expect fun M _ => ?_
  split
  next fail =>
    rcases either D a C B c p w M fail with evidence | ticket
    · rw [ite_eq_left evidence]
      exact le_add_of_nonneg_right (by positivity)
    · rw [ite_eq_left ticket]
      exact le_add_of_nonneg_left (by positivity)
  next => positivity

theorem single_run [Nonempty Ω] {q : ℕ} (count : ∀ s ω, (p s ω).Bounded q)
    (budget : q + 16 ≤ 2 ^ 40) :
    probability (fails D C B c p (read D C B c)) ≤ rate D C B c p q + 1 / 2 ^ 26 :=
  (read_le D C B c p).trans (ticket_run D C B c p count budget)

end Local

end Arithmetic

end
end ProtogaLattice.Akita.K30.Fresh

#audit_axioms ProtogaLattice.Akita.K30.Fresh.Arithmetic.Local.detected
#audit_axioms ProtogaLattice.Akita.K30.Fresh.Arithmetic.Local.notice
#audit_axioms ProtogaLattice.Akita.K30.Fresh.Arithmetic.Local.notice_iff
#audit_axioms ProtogaLattice.Akita.K30.Fresh.Arithmetic.Local.finiteMonitor
#audit_axioms ProtogaLattice.Akita.K30.Fresh.Arithmetic.Local.finiteMonitor_bound
#audit_axioms ProtogaLattice.Akita.K30.Fresh.Arithmetic.Local.monitor_law
#audit_axioms ProtogaLattice.Akita.K30.Fresh.Arithmetic.Local.noticed
#audit_axioms ProtogaLattice.Akita.K30.Fresh.Arithmetic.Local.either
#audit_axioms ProtogaLattice.Akita.K30.Fresh.Arithmetic.Local.rate
#audit_axioms ProtogaLattice.Akita.K30.Fresh.Arithmetic.Local.rate_eq
#audit_axioms ProtogaLattice.Akita.K30.Fresh.Arithmetic.Local.ticket_run
#audit_axioms ProtogaLattice.Akita.K30.Fresh.Arithmetic.Local.single_run
