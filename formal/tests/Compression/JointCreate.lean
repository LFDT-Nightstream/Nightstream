import ProtogaLattice.Claims.Compression.Nightstream.JointCreate
import W22Address
import tests.Exec.ExecJointLive
import tests.Meta.AxiomAudit

/-! # DR-043 adaptive branch, statement binding and terminal proof checks -/

namespace ProtogaLattice.Tests.JointCreate

open Akita Akita.Automatic
open Akita.Fresh24.Transaction
open NightstreamFPrime.Spec.Compression.Akita.Extract (Reader)
open Exec

set_option maxRecDepth 8192
set_option synthInstance.maxSize 512
set_option maxHeartbeats 700000
attribute [local instance] Circuit.fact_nonSquare_v1

def AutomaticTen : Prop :=
  ∀ {bytes : ℕ} {Tape : Type} [Fintype Tape] [Nonempty Tape]
    (R : Registry) (parse : Reader (Body bytes))
    (p : Family R bytes Tape) (pad : Padding R bytes) (P : Programs R bytes Tape),
    (∀ r s z, (p r s z).QueryBound 2097152) →
    directAdvantage R parse p pad + foldedAdvantage R parse p pad ≤ 1 / 2^12 →
    Projectable R parse p pad P (1 / 2^20) →
    (∀ x, chance R (binding R parse p pad P x) ≤ 1 / 2^13) →
    (∀ x, chance R (collision R parse p pad P x) ≤ 1 / 2^13) →
    (∀ x, chance R (target R parse p pad P x) ≤ 1 / 2^13) →
    ∃ x : Schedule R P,
      chance R (forgery R parse p) ≤ chance R (failure R parse p pad P x) ∧
      chance R (failure R parse p pad P x) ≤ 893 / 2^20 ∧
      (893 : ℝ) / 2^20 < 1 / 2^10 ∧ Work R parse p pad P x

theorem automaticTen : AutomaticTen := @Claims.Nightstream.joint_automatic_ten

def DirectTen : Prop :=
  ∀ {bytes : ℕ} {Tape : Type} [Fintype Tape] [Nonempty Tape]
    (r : W22.Early.Registered) (h : W22.Early.Shape (W22.Early.describe r))
    (tx : Create) (parse : Reader (Body bytes)) (p : W22.Public.Family r bytes Tape),
    (∀ s z, (p s z).QueryBound 2097152) →
    (W22.Public.format r h parse).advantage (W22.Public.compiled r p) ≤ 1 / 2^12 →
    W22.chance (W22.Public.collision r h parse p) ≤ 1 / 2^13 →
    W22.chance (W22.Public.forgery r h tx parse p) ≤ W22.chance (W22.Public.failure r h tx parse p) ∧
    W22.chance (W22.Public.failure r h tx parse p) ≤ 1 / 2^35 + 1 / 2^12 + 1 / 2^13 ∧
    (1 : ℝ) / 2^35 + 1 / 2^12 + 1 / 2^13 < 1 / 2^10 ∧
    ∀ s z, (W22.Public.format r h parse).Resources s (W22.Public.compiled r p s z)

theorem directTen : DirectTen := @Claims.Nightstream.joint_direct_ten

open Akita.K30.Joint in
def FoldedTen : Prop :=
  ∀ {bytes : ℕ} {Tape : Type} [Fintype Tape] [Nonempty Tape]
    (d : Deployment) (parse : Reader (Automatic.Body bytes)),
    (∃ c, 0 < d.prior c) →
    ∀ (p : ∀ r, Public.Family (Seeded.register d r) bytes Tape)
      (P : Seeded.Programs d (Automatic.Body bytes) Tape),
    (∀ r s z, (p r s z).QueryBound 2097152) →
    Seeded.advantage d parse p ≤ 1 / 2^12 →
    Seeded.Projectable d parse p P (1 / 2^20) →
    (∀ x, Seeded.binding d parse p (Seeded.plans d P x) ≤ 1 / 2^13) →
    (∀ x, Seeded.digest d parse p (Seeded.plans d P x) ≤ 1 / 2^13) →
    (∀ x, Seeded.root d parse p (Seeded.plans d P x) ≤ 1 / 2^13) →
    d.row = .v29w28 ∧ ∃ x : Seeded.Schedule d P,
      Seeded.forgery d parse p ≤ Seeded.failure d parse p (Seeded.plans d P x) ∧
      Seeded.failure d parse p (Seeded.plans d P x) ≤ allowance d ∧
      allowance d ≤ 830 / 2^20 ∧ (830 : ℝ) / 2^20 < 1 / 2^10 ∧
      ∀ r, K30.Joint.Work (Seeded.register d r) parse (p r) (Seeded.plans d P x r)

theorem foldedTen : FoldedTen := @Claims.Nightstream.joint_folded_ten

theorem kinds (v : Folded) : ExecJointLive.kind (steps none) = 17 ∧
    ExecJointLive.kind (steps (some v)) = 15 := by
  simp [ExecJointLive.kind, all_one]

theorem top : ∃ v : Folded, ∀ c, steps (some v) c = 64 :=
  ⟨⟨fun _ => 63, 0, by decide⟩, fun _ => rfl⟩

theorem mixed : ∃ v : Folded, steps (some v) 0 = 1 ∧ steps (some v) 1 = 2 ∧
    steps (some v) 2 = 64 :=
  ⟨⟨![0, 1, 63], 1, by decide⟩, by decide⟩

variable (R : Registry) {bytes : ℕ} (parse : Reader (Body bytes))
  (r : Seed) (s : Supply) (o : Tables R r bytes) (v : Folded)

theorem separated {i j : Tag} (a : Key R r bytes i) (b : Key R r bytes j)
    (c : Fin 3) (changed : steps i c ≠ steps j c) :
    (⟨i, a⟩ : Σ k, Key R r bytes k) ≠ ⟨j, b⟩ :=
  fun eq => changed (congrArg (fun x => steps x.1 c) eq)

theorem rejects_changed_count (q : K30.Joint.Public.Proof (deploy R r v) bytes)
    (c : Fin 3) (different : (q.state.steps c).toNat ≠ steps (some v) c) :
    ¬verify R parse r s ⟨some v, q⟩ o :=
  K30.Joint.Public.reject_steps (deploy R r v) parse s q (o (some v)) c different

theorem binds_counts (q : K30.Joint.Public.Proof (deploy R r v) bytes)
    (ok : verify R parse r s ⟨some v, q⟩ o)
    (i : Tag) (h : ∀ c, (q.state.steps c).toNat = steps i c) : i = some v :=
  unique_tag fun c => (h c).symm.trans ((show q.state.Pre from ok.1).1 c).1

theorem same_programs (c : Fin 3) :
    (⟨(R.direct r).e, W22.Application.run (R.direct r)
      (W22.Public.lane (R.direct r) (R.shape r) c)⟩ : Σ e, Exec.IVC.Lane.JointHistory.RunSpec e)
      = ⟨(deploy R r v).cols, (deploy R r v).run c⟩ :=
  R.programs r c

theorem rejects_changed_direct (q : W22.Public.Proof (R.direct r) bytes)
    {roots : Roots} {io : Root}
    (frame : Boundary (W22.Public.endpoints (R.direct r) (R.shape r) q.output) roots io)
    (changed : io ≠ commitment R.tx roots) : ¬verify R parse r s ⟨none, q⟩ o :=
  W22.Public.reject_transaction (R.direct r) (R.shape r) R.tx parse s (o none) q frame changed

theorem rejects_changed_folded (q : K30.Joint.Public.Proof (deploy R r v) bytes)
    {roots : Roots} {io : Root}
    (frame : Boundary q.state.endpoints roots io)
    (changed : io ≠ commitment R.tx roots) : ¬verify R parse r s ⟨some v, q⟩ o :=
  K30.Joint.Public.reject_transaction (deploy R r v) parse s q (o (some v)) frame changed

theorem terminal_only (q : K30.Joint.Public.Proof (deploy R r v) bytes)
    (a : W22.Public.Proof (R.direct r) bytes) :
    (List.ofFn q.data).length = 2049 ∧ (List.ofFn a.data).length = 508 :=
  ⟨List.length_ofFn, List.length_ofFn⟩

end ProtogaLattice.Tests.JointCreate

#audit_axioms ProtogaLattice.Tests.JointCreate.automaticTen
#audit_axioms ProtogaLattice.Tests.JointCreate.directTen
#audit_axioms ProtogaLattice.Tests.JointCreate.foldedTen
#audit_axioms ProtogaLattice.Tests.JointCreate.kinds
#audit_axioms ProtogaLattice.Tests.JointCreate.top
#audit_axioms ProtogaLattice.Tests.JointCreate.mixed
#audit_axioms ProtogaLattice.Tests.JointCreate.separated
#audit_axioms ProtogaLattice.Tests.JointCreate.rejects_changed_count
#audit_axioms ProtogaLattice.Tests.JointCreate.binds_counts
#audit_axioms ProtogaLattice.Tests.JointCreate.same_programs
#audit_axioms ProtogaLattice.Tests.JointCreate.rejects_changed_direct
#audit_axioms ProtogaLattice.Tests.JointCreate.rejects_changed_folded
#audit_axioms ProtogaLattice.Tests.JointCreate.terminal_only
#audit_axioms ProtogaLattice.Claims.Nightstream.joint_direct_ten
#audit_axioms ProtogaLattice.Claims.Nightstream.joint_reduction
#audit_axioms ProtogaLattice.Claims.Nightstream.joint_folded_ten
#audit_axioms ProtogaLattice.Claims.Nightstream.joint_automatic_reduction
#audit_axioms ProtogaLattice.Claims.Nightstream.joint_automatic_ten
#audit_axioms ProtogaLattice.Akita.Automatic.result
#audit_axioms ProtogaLattice.Akita.Automatic.original_view
#audit_axioms ProtogaLattice.Akita.Automatic.reports_disjoint
#audit_axioms ProtogaLattice.Akita.Automatic.same_trial
#audit_axioms ProtogaLattice.Akita.Automatic.card_tag
#audit_axioms ProtogaLattice.Akita.Automatic.row
#audit_axioms ProtogaLattice.Akita.Automatic.selected_executions
#audit_axioms ProtogaLattice.Akita.Automatic.selected_requests
#audit_axioms ProtogaLattice.Akita.Automatic.visits_le
#audit_axioms ProtogaLattice.Akita.K30.Joint.Public.address_binding
#audit_axioms ProtogaLattice.Akita.W22.Public.address_binding
#audit_axioms ProtogaLattice.Akita.K30.Joint.Public.packProof_injective
#audit_axioms ProtogaLattice.Akita.K30.Joint.Public.card_le
