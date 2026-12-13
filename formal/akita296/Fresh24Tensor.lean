import Fresh24TraceRuns
import NightstreamFPrime.Spec.Compression.Akita.Replay.JoinShape

/-! W24 tensor frames and the statements they carry to the next fold. Uses SuperNeo
#296 `Replay.JoinShape.TensorFrame` and `Replay.LinkTrace.verifyProof_traceLink` (`68b0b0d`). -/

set_option autoImplicit false
set_option maxRecDepth 8192
set_option maxHeartbeats 1500000
namespace ProtogaLattice.Akita.Fresh24

open NightstreamFPrime.Spec.Compression.Lib
open NightstreamFPrime.Spec.Compression.Akita
open NightstreamFPrime.Spec.Compression.Akita.Replay
open Replayer

def TraceStage.previous : TraceStage → Fin 6 | .third => 2 | .fourth => 3 | .fifth => 4

private abbrev sk := skeleton (layout24 0 0)

def TraceStage.rounds (stage : TraceStage) : ℕ := (fold24 stage.previous).vars - 1

def TraceStage.tensorIndex (stage : TraceStage) : ℕ := sk.findIdx (isTensorEnd stage.level stage.rounds)

private def frameShape (stage : TraceStage) : Bool :=
  let level := stage.previous.val
  let n := stage.rounds
  let c := fusedIndex (layout24 0 0) level
  let t := stage.tensorIndex
  let next := fusedIndex (layout24 0 0) stage.level
  (sk[t]?).any (isTensorEnd (level + 1) n) &&
    roundsAt (sk.zipIdx.take t) ⟨level + 1, "tensor.sumcheck", none⟩ n 2 &&
    frees ((sk.zipIdx.take t).drop c) [⟨level, "fused.point", none⟩, ⟨level, "witness_evaluation", none⟩] [] &&
    frees ((sk.zipIdx.take next).drop t) (tensorKeys level) [⟨level + 1, "tensor.sumcheck", none⟩] &&
    decide (c ≤ t) && decide (t ≤ next)

private theorem frames (stage : TraceStage) : frameShape stage = true := by cases stage <;> decide +kernel

theorem tensorFrame {ops : Array Op} {plan : Array Run} {zMax rice : ℕ}
    (scripted : script (layout24 zMax rice) plan = .ok ops) (stage : TraceStage) :
    TensorFrame ops stage.previous stage.rounds (fusedIndex (layout24 zMax rice) stage.previous)
      stage.tensorIndex (fusedIndex (layout24 zMax rice) stage.level) := by
  have erased : ops.toList.map Op.erase = sk := by rw [script_erase scripted]; rfl
  have shaped := frames stage
  unfold frameShape at shaped
  simp only [Bool.and_eq_true, decide_eq_true_eq] at shaped
  obtain ⟨⟨⟨⟨⟨found, rounds⟩, held⟩, kept⟩, before⟩, after⟩ := shaped
  have at_ := erased_check erased (erased_matched (fun _ h => isTensorEnd_sound h) found)
  simp only [Nat.add_sub_cancel] at at_
  exact ⟨at_, joined_roundsAt erased _ _ _ _ rounds, before, after, joined_frees erased _ _ _ _ held,
    joined_frees erased _ _ _ _ kept⟩

def traceLinked (E : Type) [Field E] [Fintype E] [DecidableEq E] [Algebra Zq E] [Degree2 E]
    (stage : TraceStage) (pub : Public) (s : Replayer) (setup : Array Fq) : Prop :=
  let L := stage.spec
  let F := fold24 stage.level
  let level := stage.previous.val
  let next := level + 1
  let r2 := (recordedIn s ⟨level, "fused.point", none⟩).toList
  let ρ := (recordedIn s ⟨next, "tensor.sumcheck.point", none⟩).toList
  let η := firstIn s ⟨next, "tensor.eta", none⟩
  let pack := (packPoint L.shape ρ).map (Ext.into (E := E))
  let position := (positionPoint L.shape ρ).map (Ext.into (E := E))
  let block := (blockPoint L.shape ρ).map (Ext.into (E := E))
  ∃ quarter : 4 * (L.shape.innerDegree / 4) = L.shape.innerDegree,
    pack ++ (position ++ block) = ρ.map Ext.into ∧ L.shape.blocks ≤ 2 ^ block.length ∧
    L.shape.blockLength = 2 ^ position.length ∧ 2 * (L.shape.innerDegree / 4) = 2 ^ pack.length ∧
    traceStatementFor (E := E) L.opening quarter setup (traceValuesIn s next F) (dataIn pub s next)
        .witness (rowsIn s next F) (claimsIn s next F) =
      (Extract.TraceClaim.ofPoint quarter
        (payloadOf L.shape.chain _ _ ((s.fields.get? ⟨level, "next_witness", none⟩).getD #[]))
        (payloadOf L.opening.chain _ _ ((s.fields.get? ⟨next, "opening_payload", none⟩).getD #[]))
        block position pack (mle (ρ.map Ext.into) (tensorWeight (r2.tail.map Ext.into) η.into))
        (firstIn s ⟨next, "tensor.final_claims", none⟩).into).statement
        (Key.ofSetup (flatOf setup) L.shape) (OpeningKey.ofSetup (flatOf setup) L.opening)

theorem traceLinks (E : Type) [Field E] [Fintype E] [DecidableEq E] [Algebra Zq E] [Degree2 E]
    {zMax rice : ℕ} (pub : Public) (proof : ByteArray) (layout : pub.layout = layout24 zMax rice)
    (accepted : verifyProof pub proof = .verdict .accept) {full : Array Fq}
    (terminalSetup : pub.sealed.setupFor pub.layout.terminal.setupCount = some full) :
    ∃ messages, decode pub.ops proof = .ok (messages, 0) ∧ ∀ stage : TraceStage,
      ∃ setup, pub.sealed.setupFor (fold24 stage.level).setupCount = some setup ∧
        traceLinked E stage pub.sealed (stateBefore pub.sealed proof messages pub.ops
          (fusedIndex pub.layout stage.level)) setup := by
  obtain ⟨_, ran⟩ := (verifyProof_accept_iff pub proof).mp accepted
  have scripted := verifyProof_scripted ran
  obtain ⟨ends, _, _, _, levels⟩ := script24 (layout ▸ scripted)
  rw [← layout] at levels
  obtain ⟨messages, decoded, _⟩ := verifyProof_replay pub.sealed proof scripted ends terminalSetup ran
  refine ⟨messages, decoded, fun stage => ?_⟩
  obtain ⟨setup, expanded⟩ := verifyProof_setupFor pub.sealed proof scripted ends terminalSetup ran decoded
    (levels stage.level).1.at_
  refine ⟨setup, expanded, ?_⟩
  obtain ⟨at_, rounds, _, after, _, kept⟩ := tensorFrame (layout ▸ scripted) stage
  rw [← layout] at after kept
  let L := stage.spec
  have q : 4 * (L.shape.innerDegree / 4) = L.shape.innerDegree := by cases stage <;> decide
  refine ⟨q, verifyProof_traceLink (E := E) pub.sealed proof scripted ends terminalSetup ran decoded at_
    rounds after kept (F := fold24 stage.level) ?_ ?_ L.opening q ?_ ?_ ?_ ?_ setup⟩
  all_goals cases stage <;> decide

#audit_axioms ProtogaLattice.Akita.Fresh24.traceLinks

end ProtogaLattice.Akita.Fresh24
