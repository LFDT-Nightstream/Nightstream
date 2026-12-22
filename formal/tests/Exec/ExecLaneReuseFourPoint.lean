import ProtogaLattice.Proofs.Compression.Argument.LaneReuseFourPoint
import tests.Meta.AxiomAudit

/-! # The four-point lane prover at the initial accumulator on the kind-15 transcript -/

namespace ProtogaLattice.Tests.ExecLaneReuseFourPoint

open Exec Exec.IVC Exec.IVC.Lane Exec.IVC.Lane.CompressedArgument CompressedTranscript
open Compress Compress.Lane Protocols Relations
attribute [local instance] Circuit.fact_nonSquare_v1
local notation "q" => Params.v1Modulus

/-- At the initial accumulator the four-point strategy emits the registered fresh wire. -/
def FourPointWire : Prop :=
  ∀ {e k : ℕ} (h8 : 4+4 < 2^e) (seed : List UInt8) (B : Fin k → Circuit.Block q 4)
    (spans : Fin k → List Span) (runs : Runs (v1Runs h8 seed B spans))
    (wf : Fin k → Fin (2^19) → RqC q 64) (c : Fin k) (d : FreshDraws),
    let init : LaneRunState q 2 64 17 6 19 4 3 1 (2^19) := laneInitState
    let S := LaneReuse.fourPoint h8 seed B spans c
    let sender := S (runs c).fresh.2 init.acc init.w (wf c) d.alpha 0 d.gamma
    Online.wire 9 sender.run d.rho = laneFresh h8 seed B spans runs c (wf c) d

theorem fourPointWire : FourPointWire := fun h8 seed B spans runs wf c d =>
  LaneReuse.wire_eq h8 seed B spans runs wf (LaneReuse.fourPoint h8 seed B spans) c d

private def gates : FqCCS q 4 4 4 :=
  { mats := ![[⟨0, 1, 1⟩], [⟨0, 1, 1⟩], [⟨0, 1, 1⟩, ⟨2, 1, 1⟩], [⟨2, 1, 1⟩]]
    terms := LaneRounds.gateTerms q }

/-- Only coefficient 1 of ring element 0 is set. Swapping the low and high bits changes
the range table. Both the cubic gate and the seventh power contribute to the rounds. -/
private def sameWire : Bool :=
  let lay := bitLayoutC 1 1
  let bits : Fin 6 ↪ (Fin 3 → Bool) := binBits (by decide)
  let witness := lay.encodeLaneC (fun i => if i.val = 1 then (1 : Fin q) else 0)
  let α : Fin 2 → E := ![⟨2, 3⟩, ⟨4, 5⟩]
  let γ : E := ⟨7, 11⟩
  let ρ : Fin 2 → E := ![⟨13, 17⟩, ⟨19, 23⟩]
  let S := LaneRounds.ofLine (κ := 1) (t := 1) gates 2 lay (binEquiv 1) bits
    (LaneRounds.fourPoint (ℓ₀ := 1) (ℓ₁ := 1) (ℓz := 2) (r := 2) (by decide) 2 gates rfl)
  let sender := S 0 laneInitAcc 0 witness α 0 γ
  let col : Fin 6 → ℕ → E :=
    ![Compression.Lib.eqAt (List.ofFn α), fun i => if i = 1 then 1 else 0,
      fun i => if i = 0 then 1 else 0, fun i => if i = 0 then 1 else 0,
      fun i => if i = 0 || i = 2 then 1 else 0, fun i => if i = 2 then 1 else 0]
  let terms : List (Base × List (Fin 4)) := [(1, [0, 1]), (-1, [2]), (1, [3, 3, 3, 3, 3, 3, 3])]
  let table := TableRounds.messages 2 8 col (FreshRounds.expression terms 2 γ) ρ
  let wire := Online.wire 9 sender.run ρ
  (List.ofFn wire).map List.ofFn == (List.ofFn table).map List.ofFn &&
    (checkRounds wire ρ 0).isSome && wire 1 8 != 0

#guard sameWire

end ProtogaLattice.Tests.ExecLaneReuseFourPoint

#audit_axioms ProtogaLattice.Tests.ExecLaneReuseFourPoint.fourPointWire
#audit_axioms ProtogaLattice.Exec.IVC.Lane.CompressedArgument.LaneReuse.fourPoint
