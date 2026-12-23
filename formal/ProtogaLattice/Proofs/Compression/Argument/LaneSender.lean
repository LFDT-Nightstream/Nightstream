import ProtogaLattice.Proofs.Compression.Argument.FreshRounds
import ProtogaLattice.Proofs.Compression.Transcript.Online

/-! # The kind-15 fresh table prover as an online sender -/

namespace ProtogaLattice.Exec.IVC.Lane.CompressedArgument.LaneReuse

open Circuit Compress Compress.Lane CompressedTranscript
attribute [local instance] fact_nonSquare_v1
local notation "q" => Params.v1Modulus

variable {e k : ℕ} (h8 : 4+4 < 2^e) (seed : List UInt8) (B : Fin k → Block q 4)
  (spans : Fin k → List Span)
local notation "X" => v1Runs h8 seed B spans
variable (runs : Runs (v1Runs h8 seed B spans)) (wf : Fin k → Fin (2^19) → RqC q 64)

noncomputable def reference (c : Fin k) : Online.Fresh :=
  fun α γ => TExpr.prover
    (TableRounds.columns 25 (CompressSetup.freshTablesOf runs c (fun j => RqC.toRq (wf c j)) α))
    (FreshRounds.expression (X c).dk.cs.toSpec.terms (X c).b γ)

theorem reference_wire (c : Fin k) (d : FreshDraws) :
    Online.freshWire (reference h8 seed B spans runs wf c) d =
      laneFresh h8 seed B spans runs c (wf c) d := by
  unfold Online.freshWire reference laneFresh
  rw [Online.wire_table]

end ProtogaLattice.Exec.IVC.Lane.CompressedArgument.LaneReuse
