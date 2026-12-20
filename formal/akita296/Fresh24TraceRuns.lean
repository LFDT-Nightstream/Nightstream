import Fresh24Accepted
import NightstreamFPrime.Spec.Compression.Akita.Replay.FinalGame
import NightstreamFPrime.Spec.Compression.Akita.Replay.LinkKey20

/-! W24 trace-game instances of SuperNeo #296 `Replay.ShapeKey20` at `68b0b0d`
(Apache-2.0). -/

set_option autoImplicit false
set_option maxRecDepth 8192
set_option maxHeartbeats 800000
namespace ProtogaLattice.Akita.Fresh24

open NightstreamFPrime.Spec.Compression.Akita
open NightstreamFPrime.Spec.Compression.Akita.Replay
open Replayer

inductive TraceStage | third | fourth | fifth

def TraceStage.level : TraceStage → Fin 6 | .third => 3 | .fourth => 4 | .fifth => 5

def TraceStage.spec : TraceStage → Key20.Level | .third => trace₃ | .fourth => trace₄ | .fifth => trace₅

noncomputable def traceChallenge (s : Replayer) (level : ℕ) (S : Shape)
    (i : Fin S.blocks) : Rq S.innerDegree := Poly.toRq S.innerDegree
  (((drawnIn s level 0).map (Poly.ofSparse S.innerDegree)).getD i (Poly.zero S.innerDegree))

private theorem quarter (stage : TraceStage) :
    4 * (stage.spec.shape.innerDegree / 4) = stage.spec.shape.innerDegree := by cases stage <;> decide

private theorem fits (stage : TraceStage) :
    stage.spec.opening.cells stage.spec.fold ≤ 2 ^ (fold24 stage.level).vars := by cases stage <;> decide

private theorem rowsFit (stage : TraceStage) :
    stage.spec.opening.traceRowCount + 1 ≤ 2 ^ (fold24 stage.level).batch := by cases stage <;> decide

def tracePassed (E : Type) [Field E] [Fintype E] [DecidableEq E] [Algebra Zq E] [Degree2 E]
    (stage : TraceStage) (pub : Public) (s : Replayer) (setup : Array Fq) (w : Table) : Prop :=
  let L := stage.spec
  let ℓ := stage.level
  let F := fold24 ℓ
  let st := traceStatementFor (E := E) L.opening (quarter stage) setup (traceValuesIn s ℓ F)
    (dataIn pub s ℓ) .witness (rowsIn s ℓ F) (claimsIn s ℓ F)
  let red := traceReduction st (traceChallenge s ℓ L.shape) F.vars (fits stage) F.batch (rowsFit stage)
  let path := foldPathIn E pub s ℓ F setup F.vars F.batch
  let result := some ((recordedIn s ⟨ℓ, "fused.point", none⟩).toList.map Ext.into,
    (firstIn s ⟨ℓ, "witness_evaluation", none⟩).into)
  if F.euclidean then
    (foldCheckSq red L.shape.certifiedBase (L.opening.binarySupport L.fold) (L.opening.compressed L.fold)
      F.limit (L.shape.normKernel L.fold) w).Runs path result
  else
    (foldCheck red L.shape.certifiedBase (L.opening.binarySupport L.fold) (L.opening.compressed L.fold)
      w).Runs path result

theorem traceAccepted (E : Type) [Field E] [Fintype E] [DecidableEq E] [Algebra Zq E] [Degree2 E]
    {zMax rice : ℕ} (pub : Public) (proof : ByteArray) (layout : pub.layout = layout24 zMax rice)
    (accepted : verifyProof pub proof = .verdict .accept) {full : Array Fq}
    (terminalSetup : pub.sealed.setupFor pub.layout.terminal.setupCount = some full) :
    ∃ messages, decode pub.ops proof = .ok (messages, 0) ∧ ∀ stage : TraceStage,
      ∃ setup, pub.sealed.setupFor (fold24 stage.level).setupCount = some setup ∧ ∀ w,
        tracePassed E stage pub.sealed (stateBefore pub.sealed proof messages pub.ops
          (fusedIndex pub.layout stage.level)) setup w := by
  obtain ⟨_, ran⟩ := (verifyProof_accept_iff pub proof).mp accepted
  have scripted := verifyProof_scripted ran
  obtain ⟨ends, _, _, _, stages⟩ := script24 (layout ▸ scripted)
  rw [← layout] at stages
  obtain ⟨messages, decoded, _⟩ := verifyProof_replay pub.sealed proof scripted ends terminalSetup ran
  refine ⟨messages, decoded, fun stage => ?_⟩
  obtain ⟨at_, ⟨r, a, e, shape⟩, game, _⟩ := (stages stage.level).1
  obtain ⟨setup, expanded⟩ := verifyProof_setupFor pub.sealed proof scripted ends terminalSetup ran decoded at_
  refine ⟨setup, expanded, fun w => ?_⟩
  cases stage
  case fourth =>
    exact verifyProof_trace_game pub.sealed proof scripted ends terminalSetup ran decoded at_ shape game
      rfl (T := ⟨trace₄.shape, trace₄.opening, trace₄.fold⟩) rfl expanded rfl (by decide) rfl (by decide)
      (cast_ne_zero (by decide) (by decide)) _ (fun _ => rfl) _ _ w rfl (by decide) (by decide) (by decide)
  all_goals
    exact verifyProof_traceSq_game pub.sealed proof scripted ends terminalSetup ran decoded at_ shape game
      rfl (T := ⟨_, _, _⟩) rfl expanded rfl rfl (by decide) (by decide)
      (cast_ne_zero (by decide) (by decide)) _ (fun _ => rfl) _ _ w (by decide) (by decide)
      (by decide) rfl (by decide) (by decide)

#audit_axioms ProtogaLattice.Akita.Fresh24.traceAccepted

end ProtogaLattice.Akita.Fresh24
