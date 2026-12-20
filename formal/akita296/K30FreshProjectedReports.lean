import K30FreshProjection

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

variable (s : Seed) (k : Fin 2) (t : Producer D b c s)
  (h : H Root Proof Link) (M : Randomness K m)

private theorem transport {X Y Z : Type} (x : Option X) (f : X → Y) (g : X → Z)
    (test : Y → Prop) (test' : Z → Prop) (ok : ∀ a, test (f a) ↔ test' (g a)) :
    (∃ y, x.map f = some y ∧ test y) ↔ ∃ z, x.map g = some z ∧ test' z := by
  cases x with
  | none => simp
  | some a => simpa using ok a

theorem update_reports :
    let a := localTurn D b c s k t
    let e := experiment D b c s k t h M
    (Local.fixed D a h M ↔ ∃ u, e.updateReport h = some u ∧ D.conflict M h u) ∧
    (Local.agreement D a h M ↔ ∃ u, e.updateReport h = some u ∧ D.agreement M h u) := by
  dsimp only [Local.fixed, Local.agreement, Experiment.updateReport]
  rw [local_output]
  constructor
  · apply transport
    intro f
    exact ⟨fun ok => ⟨keys_length _ _, ok⟩, fun ⟨_, ok⟩ => ok⟩
  · apply transport
    intro f
    exact ⟨fun ok => ⟨keys_length _ _, ok⟩, fun ⟨_, ok⟩ => ok⟩

theorem pcs_reports [DecidableEq K]
    (test : Header (PCS.Tag Root Link) → Finset (PCS.Input Root Proof Link) → Prop) :
    let a := localTurn D b c s k t
    let e := experiment D b c s k t h M
    Local.reported D (b.pcs s c) (s, c) (key (app r s c) (List.ofFn s)) a h M test ↔
      reported e.test (key e.app e.seed) e.producer e.select test h := by
  let x := trial D b c s t h M
  have seen : (experiment D b c s k t h M).producer.queries h =
      D.log (t.queries h (D.oracle M h)) :=
    (x.queries 2 k.val h).trans (original_log D b c s t h M)
  dsimp only [Local.reported, Local.evidence, reported, report, Experiment.select]
  rw [local_output, local_log, seen]
  rw [Option.map_map]
  apply transport
  intro f
  exact Iff.rfl

def reporter := Local.monitor D (localTurn D b c s k t)

theorem reporter_bounded {q : ℕ} (bound : t.Bounded q) :
    (reporter D b c s k t).Bounded (q + (32 * m + 1)) :=
  Local.monitor_bound _ _ (local_bound D b c s k t bound)

theorem reporter_prefix : (t.queries h (D.oracle M h)).IsPrefix
    ((reporter D b c s k t).queries h (D.oracle M h)) := by
  have log := Local.original_prefix D (localTurn D b c s k t) h M
  rwa [local_log] at log

theorem five_reports [DecidableEq K] {Ω : Type} (p : Source D b c Ω) (ω : Ω) :
    let flag := Local.flagged D (localTurn D b c s k (p s ω)) h M
    let P := b.pcs s c
    let A := key (app r s c) (List.ofFn s)
    (flag (Local.conflictTest D) ↔ curveConflict D b c k p (s, ω) h M) ∧
    (flag (Local.agreementTest D) ↔ agreement D b c k p (s, ω) h M) ∧
    (flag (Local.pcsTest D P (s, c) A (PCS.duplicates P)) ↔ doubleAnswer D b c k p (s, ω) h M) ∧
    (flag (Local.pcsTest D P (s, c) A (PCS.altered P)) ↔ rebind D b c k p (s, ω) h M) ∧
    (flag (Local.pcsTest D P (s, c) A (fun g u => PCS.mismatch P g u A)) ↔
      linear D b c k p (s, ω) h M) := by
  obtain ⟨a, b₁, d, e, f⟩ := Local.reports D (localTurn D b c s k (p s ω)) h M (b.pcs s c)
    (s, c) (key (app r s c) (List.ofFn s))
  obtain ⟨first, second⟩ := update_reports D b c s k (p s ω) h M
  exact ⟨a.trans first, b₁.trans second, d.trans (pcs_reports ..), e.trans (pcs_reports ..),
    f.trans (pcs_reports ..)⟩

end Lane

end Arithmetic

end
end ProtogaLattice.Akita.K30.Fresh

#audit_axioms ProtogaLattice.Akita.K30.Fresh.Arithmetic.Lane.update_reports
#audit_axioms ProtogaLattice.Akita.K30.Fresh.Arithmetic.Lane.pcs_reports
#audit_axioms ProtogaLattice.Akita.K30.Fresh.Arithmetic.Lane.reporter
#audit_axioms ProtogaLattice.Akita.K30.Fresh.Arithmetic.Lane.reporter_bounded
#audit_axioms ProtogaLattice.Akita.K30.Fresh.Arithmetic.Lane.reporter_prefix
#audit_axioms ProtogaLattice.Akita.K30.Fresh.Arithmetic.Lane.five_reports
