import K30FreshLocalBound
import K30FreshMonitor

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

structure Record where
  log : Transcript Root Proof Link K m
  packet : Presentation D
  readings : Curve.Hint K m

def nodes (p : Presentation D) :=
  Curve.batch (queries D p) (keys_length p.image p.receipt)

def readCurve (p : Presentation D) (i : Fin (32 * m + 1)) : Wire K m :=
  Curve.path D.address D.nodes p.prior (nodes D p) (D.samples i)

abbrev Monitor :=
  Domain.Prover (PCS.Tag Root Link) (Proof × Proof) K m (Option (Record D))

def finish (xs : Transcript Root Proof Link K m) : Packet D → Monitor D
  | none => .done none
  | some p => Tree.sample (readCurve D p) fun y => some ⟨xs, p, y⟩

def monitor (t : Algorithm D) : Monitor D := Tree.observe (finish D) t []

variable (t : Algorithm D) (h : H Root Proof Link) (M : Randomness K m)

theorem monitor_bound {q : ℕ} (bound : t.Bounded q) :
    (monitor D t).Bounded (q + (32 * m + 1)) := by
  refine Tree.observe_bound _ t bound ?_ []
  intro xs out
  cases out with
  | none => exact .done _ _
  | some p => exact Tree.sample_bound _ _

theorem original_prefix :
    (packetLog D t h M).IsPrefix ((monitor D t).queries h (D.oracle M h)) := by
  rw [monitor, Tree.observe_log]
  exact ⟨_, rfl⟩

def result : Option (Record D) :=
  (output D t h M).map fun p => ⟨packetLog D t h M, p,
    Curve.honest D.address D.nodes D.samples (D.oracle M h) p.prior (nodes D p)⟩

theorem monitor_run : (monitor D t).run h (D.oracle M h) = result D t h M := by
  rw [monitor, Tree.observe_run, List.reverse_nil, List.nil_append, result, output]
  cases t.run h (D.oracle M h) with
  | none => rfl
  | some p =>
    rw [finish, Tree.sample_run]
    rfl

def flagged (test : Record D → Prop) : Prop :=
  ∃ recd, (monitor D t).run h (D.oracle M h) = some recd ∧ test recd

theorem flagged_iff (test : Record D → Prop) :
    flagged D t h M test ↔
      ∃ p, output D t h M = some p ∧ test ⟨packetLog D t h M, p,
        Curve.honest D.address D.nodes D.samples (D.oracle M h) p.prior (nodes D p)⟩ := by
  simp only [flagged, monitor_run, result, Option.map_eq_some_iff]
  constructor
  · rintro ⟨_, ⟨p, produced, rfl⟩, ok⟩
    exact ⟨p, produced, ok⟩
  · rintro ⟨p, produced, ok⟩
    exact ⟨_, ⟨p, produced, rfl⟩, ok⟩

def conflictTest (u : Record D) : Prop :=
  D.curve.conflict u.readings (Compact.targets u.packet.prior) u.packet.certificate

def agreementTest (u : Record D) : Prop :=
  let p := u.packet
  D.curve.agreement u.readings (D.challenge p.prior (nodes D p) p.certificate.root)
    p.certificate.root p.certificate.opening

variable [DecidableEq K] (P : Pcs Root Proof Link) (id : Scope) (A : Key)

def pcsTest (test : Header (PCS.Tag Root Link) → Finset (PCS.Input Root Proof Link) → Prop)
    (u : Record D) : Prop :=
  let e := Fresh.record (scopedTest (PCS.test P) id) A (D.log u.log)
    u.packet.image u.packet.receipt
  test e.1 e.2

theorem reports :
    (flagged D t h M (conflictTest D) ↔ fixed D t h M) ∧
    (flagged D t h M (agreementTest D) ↔ agreement D t h M) ∧
    (flagged D t h M (pcsTest D P id A (PCS.duplicates P)) ↔ doubleAnswer D P id A t h M) ∧
    (flagged D t h M (pcsTest D P id A (PCS.altered P)) ↔ rebind D P id A t h M) ∧
    (flagged D t h M (pcsTest D P id A (fun g s => PCS.mismatch P g s A)) ↔
      linear D P id A t h M) :=
  ⟨flagged_iff .., flagged_iff .., flagged_iff .., flagged_iff .., flagged_iff ..⟩

end Local

end Arithmetic

end
end ProtogaLattice.Akita.K30.Fresh

#audit_axioms ProtogaLattice.Akita.K30.Fresh.Arithmetic.Local.Record
#audit_axioms ProtogaLattice.Akita.K30.Fresh.Arithmetic.Local.nodes
#audit_axioms ProtogaLattice.Akita.K30.Fresh.Arithmetic.Local.readCurve
#audit_axioms ProtogaLattice.Akita.K30.Fresh.Arithmetic.Local.Monitor
#audit_axioms ProtogaLattice.Akita.K30.Fresh.Arithmetic.Local.finish
#audit_axioms ProtogaLattice.Akita.K30.Fresh.Arithmetic.Local.monitor
#audit_axioms ProtogaLattice.Akita.K30.Fresh.Arithmetic.Local.monitor_bound
#audit_axioms ProtogaLattice.Akita.K30.Fresh.Arithmetic.Local.original_prefix
#audit_axioms ProtogaLattice.Akita.K30.Fresh.Arithmetic.Local.result
#audit_axioms ProtogaLattice.Akita.K30.Fresh.Arithmetic.Local.monitor_run
#audit_axioms ProtogaLattice.Akita.K30.Fresh.Arithmetic.Local.flagged
#audit_axioms ProtogaLattice.Akita.K30.Fresh.Arithmetic.Local.flagged_iff
#audit_axioms ProtogaLattice.Akita.K30.Fresh.Arithmetic.Local.conflictTest
#audit_axioms ProtogaLattice.Akita.K30.Fresh.Arithmetic.Local.agreementTest
#audit_axioms ProtogaLattice.Akita.K30.Fresh.Arithmetic.Local.pcsTest
#audit_axioms ProtogaLattice.Akita.K30.Fresh.Arithmetic.Local.reports
