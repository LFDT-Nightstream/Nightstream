import W22NativePackingRuns
import NightstreamFPrime.Spec.Compression.Akita.Replay.FinalGame
import NightstreamFPrime.Spec.Compression.Akita.Replay.LinkKey20

/-! W22 trace-game instances of SuperNeo #296 `Replay.ShapeKey20` at `68b0b0d`
(Apache-2.0). -/

set_option autoImplicit false
set_option maxRecDepth 8192
set_option maxHeartbeats 800000
namespace ProtogaLattice.Akita.W22.Native

open NightstreamFPrime.Spec.Compression.Akita
open NightstreamFPrime.Spec.Compression.Akita.Replay
open Replayer

noncomputable def traceChallenge (s : Replayer) (level : ℕ) (S : Shape)
    (i : Fin S.blocks) : Rq S.innerDegree := Poly.toRq S.innerDegree
  (((drawnIn s level 0).map (Poly.ofSparse S.innerDegree)).getD i (Poly.zero S.innerDegree))

private theorem quarter (stage : TraceStage) :
    4 * (stage.spec.shape.innerDegree / 4) = stage.spec.shape.innerDegree := by cases stage <;> decide

private theorem fits (stage : TraceStage) :
    stage.spec.opening.cells stage.spec.fold ≤ 2 ^ (fold22 stage.level).vars := by cases stage <;> decide

private theorem rowsFit (stage : TraceStage) :
    stage.spec.opening.traceRowCount + 1 ≤ 2 ^ (fold22 stage.level).batch := by cases stage <;> decide

def tracePassed (E : Type) [Field E] [Fintype E] [DecidableEq E] [Algebra Zq E] [Degree2 E]
    (stage : TraceStage) (pub : Public) (s : Replayer) (setup : Array Fq) (w : Table) : Prop :=
  let L := stage.spec
  let ℓ := stage.level
  let F := fold22 ℓ
  let st := traceStatementFor (E := E) L.opening (quarter stage) setup (traceValuesIn s ℓ F)
    (dataIn pub s ℓ) .witness (rowsIn s ℓ F) (claimsIn s ℓ F)
  let red := traceReduction st (traceChallenge s ℓ L.shape) F.vars (fits stage) F.batch (rowsFit stage)
  let path := foldPathIn E pub s ℓ F setup F.vars F.batch
  let result := some ((recordedIn s ⟨ℓ, "fused.point", none⟩).toList.map Ext.into,
    (firstIn s ⟨ℓ, "witness_evaluation", none⟩).into)
  (foldCheckSq red L.shape.certifiedBase (L.opening.binarySupport L.fold) (L.opening.compressed L.fold)
    F.limit (L.shape.normKernel L.fold) w).Runs path result

theorem Accepted.tracePassed (E : Type) [Field E] [Fintype E] [DecidableEq E] [Algebra Zq E] [Degree2 E]
    {pub : Public} {proof : ByteArray} {messages : Array Message} {full : Array Fq}
    (h : Accepted pub proof messages full) (stage : TraceStage) (w : Table) :
    Native.tracePassed E stage pub (foldState pub proof messages stage.level) (foldSetup pub stage.level) w := by
  obtain ⟨at_, ⟨r, a, e, shape⟩, game, _⟩ := h.fused stage.level
  have expanded := h.expanded stage.level
  cases stage <;>
    exact verifyProof_traceSq_game pub proof h.scripted h.ends h.terminalSetup h.ran h.decoded at_ shape game
      rfl (T := ⟨_, _, _⟩) rfl expanded rfl rfl (by decide) (by decide)
      (cast_ne_zero (by decide) (by decide)) _ (fun _ => rfl) _ _ w (by decide) (by decide)
      (by decide) rfl (by decide) (by decide)

end ProtogaLattice.Akita.W22.Native

#audit_axioms ProtogaLattice.Akita.W22.Native.Accepted.tracePassed
