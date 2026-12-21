import ProtogaLattice.Proofs.Compression.Argument.LaneReuse
import tests.Meta.AxiomAudit

/-! # Lane provers at the initial accumulator on the kind-15 transcript -/

namespace ProtogaLattice.Tests.ExecLaneReuse

open Exec Exec.IVC Exec.IVC.Lane Exec.IVC.Lane.CompressedArgument CompressedTranscript
open Compress Compress.Lane Protocols Relations
attribute [local instance] Circuit.fact_nonSquare_v1
local notation "q" => Params.v1Modulus

/-- All round coefficients and the duplex path agree. The original fresh check applies
to the replacement under the usual conditions on the witness. -/
def LaneReuseCheck : Prop :=
  ∀ {e k : ℕ} (h8 : 4+4 < 2^e) (seed : List UInt8) (B : Fin k → Circuit.Block q 4)
    (spans : Fin k → List Span) (runs : Runs (v1Runs h8 seed B spans))
    (wf : Fin k → Fin (2^19) → RqC q 64) (S : LaneReuse.Strategies h8 seed B spans)
    (st : DirectFile.Sponge) (c : Fin k) (d : FreshDraws),
    let X := v1Runs h8 seed B spans
    let alt := LaneReuse.change h8 seed B spans runs wf S
    let send := fun i α γ => (alt i α γ).run
    let messages := Online.freshWire (send c) d
    Online.fresh send st = Online.fresh (LaneReuse.reference h8 seed B spans runs wf) st ∧
    messages = laneFresh h8 seed B spans runs c (wf c) d ∧
    (FreshOK (X c) (runs c).fresh (wf c) →
      ∃ value, checkRounds messages d.rho 0 = some value ∧
        FreshCheck (X c).b (X c).dk.cs.toSpec (X c).dk.cs.pubSet ((X c).dk.cs.pubVals (runs c).fresh.2)
          (fun i => RqC.toRq ((runs c).fresh.1 i)) d.alpha d.gamma d.rho value
          (honestValues (layOf X c) (privOf X c) (fun i => RqC.toRq ((runs c).fresh.1 i)) d.rho 1
            (fun j => RqC.toRq (wf c j))))

theorem laneReuseCheck : LaneReuseCheck := by
  intro e k h8 seed B spans runs wf S st c d X alt send messages
  have eq : messages = laneFresh h8 seed B spans runs c (wf c) d :=
    LaneReuse.wire_eq h8 seed B spans runs wf S c d
  refine ⟨Online.fresh_eq alt st, eq, fun ok => ?_⟩
  rw [eq]
  exact laneFresh_checked h8 seed B spans runs c (wf c) d ok


end ProtogaLattice.Tests.ExecLaneReuse

#audit_axioms ProtogaLattice.Tests.ExecLaneReuse.laneReuseCheck
#audit_axioms ProtogaLattice.Exec.TableRounds.toMv_columns
#audit_axioms ProtogaLattice.Protocols.laneAccPoly_zero
#audit_axioms ProtogaLattice.Exec.Compress.Lane.FreshRounds.witnessCell_binEquiv
#audit_axioms ProtogaLattice.Exec.Compress.Lane.FreshRounds.toSpec_fresh
#audit_axioms ProtogaLattice.Exec.Compress.Lane.FreshRounds.laneScC_fresh
#audit_axioms ProtogaLattice.Exec.IVC.Lane.CompressedArgument.LaneReuse.reference_wire
#audit_axioms ProtogaLattice.Exec.IVC.Lane.CompressedArgument.LaneReuse.change
#audit_axioms ProtogaLattice.Exec.IVC.Lane.CompressedArgument.LaneReuse.wire_eq
