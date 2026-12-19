import W22NativePackingRuns
import W22NativeTensor
import NightstreamFPrime.Spec.Compression.Akita.Replay.JoinShape

/-! W22 transport of both packing claims, using
SuperNeo #296 `Replay.LinkPack` at `68b0b0d` (Apache-2.0). -/

set_option autoImplicit false
set_option maxRecDepth 8192
set_option maxHeartbeats 800000
namespace ProtogaLattice.Akita.W22.Native

open NightstreamFPrime.Spec.Compression.Akita
open NightstreamFPrime.Spec.Compression.Akita.Replay
open Replayer

private abbrev sk := skeleton (layout22 0 0)

private def copyShape (prev op next : ℕ) (key : Key) (keys : List Key) : Bool :=
  (sk[op]?).any (isAbsorbRecorded key keys) &&
    frees ((sk.zipIdx.take op).drop prev) keys [] &&
    frees (sk.zipIdx.take op) [key] [] && frees ((sk.zipIdx.take next).drop (op + 1)) [key] [] &&
    decide (prev ≤ op) && decide (op + 1 ≤ next)

private structure CopyFrame (ops : Array Op) (prev op next : ℕ) (key : Key) (keys : List Key) : Prop where
  at_ : ops[op]? = some (.absorb key (.recorded keys))
  held : frees ((ops.zipIdx.toList.take op).drop prev) keys [] = true
  fresh : frees (ops.zipIdx.toList.take op) [key] [] = true
  kept : frees ((ops.zipIdx.toList.take next).drop (op + 1)) [key] [] = true
  before : prev ≤ op
  after : op + 1 ≤ next

private theorem copyFrame {ops : Array Op} {prev op next : ℕ} {key : Key} {keys : List Key}
    (erased : ops.toList.map Op.erase = sk) (shape : copyShape prev op next key keys = true) :
    CopyFrame ops prev op next key keys := by
  unfold copyShape at shape
  simp only [Bool.and_eq_true, decide_eq_true_eq] at shape
  obtain ⟨⟨⟨⟨⟨found, held⟩, fresh⟩, kept⟩, before⟩, after⟩ := shape
  exact ⟨erased_absorb erased (erased_matched (fun _ h => isAbsorbRecorded_sound h) found),
    joined_frees erased _ _ _ _ held, joined_frees_take erased _ _ _ fresh,
    joined_frees erased _ _ _ _ kept, before, after⟩

private def carries (stage : PackingStage) : Bool :=
  let i := stage.previous.val
  let c := fusedIndex (layout22 0 0) i
  let next := fusedIndex (layout22 0 0) stage.level
  copyShape c (c + 1) next ⟨i + 1, "point.0", none⟩ [⟨i, "fused.point", none⟩] &&
  copyShape c (c + 2) next ⟨i + 1, "openings", none⟩ [⟨i, "witness_evaluation", none⟩]

private theorem carried (stage : PackingStage) : carries stage = true := by
  cases stage <;> decide +kernel

def packingLinked (E : Type) [Field E] [Fintype E] [DecidableEq E] [Algebra Zq E] [Degree2 E]
    (stage : PackingStage) (pub : Public) (s s' : Replayer) (setup : Array Fq) : Prop :=
  let F := fold22 stage.level
  let i := stage.previous.val
  let S := stage.spec.shape
  let O := stage.spec.opening
  let r2 := (recordedIn s ⟨i, "fused.point", none⟩).toList
  let a := Nat.log 2 O.stride
  let b := Nat.log 2 O.carrierDegree
  let m := Nat.log 2 S.blockLength
  let pack := (r2.take a).map (Ext.into (E := E))
  let tail := ((r2.drop a).take b).map (Ext.into (E := E))
  let position := ((r2.drop (a + b)).take m).map (Ext.into (E := E))
  let block := (r2.drop (a + b + m)).map (Ext.into (E := E))
  pack ++ (tail ++ (position ++ block)) = r2.map Ext.into ∧ S.blocks ≤ 2 ^ block.length ∧
    S.blockLength = 2 ^ position.length ∧ O.stride = 2 ^ pack.length ∧ O.carrierDegree = 2 ^ tail.length ∧
    packStatementFor (E := E) O setup (claimPointIn s' (i + 1) 0) (dataIn pub s' (i + 1)) .witness (rowsIn s' (i + 1) F)
      (claimsIn s' (i + 1) F) =
        (⟨payloadOf S.chain _ _ ((s'.fields.get? ⟨i, "next_witness", none⟩).getD #[]),
          payloadOf O.chain _ _ ((s'.fields.get? ⟨i + 1, "opening_payload", none⟩).getD #[]),
          Point.ofSegments O block position pack tail,
          (firstIn s ⟨i, "witness_evaluation", none⟩).into⟩ : Extract.Claim O E).statement
          (Key.ofSetup (flatOf setup) S) (OpeningKey.ofSetup (flatOf setup) O)

variable (E : Type) [Field E] [Fintype E] [DecidableEq E] [Algebra Zq E] [Degree2 E]
    {pub : Public} {proof : ByteArray} {messages : Array Message} {full : Array Fq}

theorem Accepted.packingLinked (h : Accepted pub proof messages full) (stage : PackingStage) :
    Native.packingLinked E stage pub (foldState pub proof messages stage.previous)
      (foldState pub proof messages stage.level) (foldSetup pub stage.level) := by
  have erased : pub.ops.toList.map Op.erase = sk := by rw [script_erase (h.layout ▸ h.scripted)]; rfl
  obtain ⟨points, values⟩ := Bool.and_eq_true_iff.mp (carried stage)
  have p := copyFrame erased points
  have o := copyFrame erased values
  obtain ⟨at_, _, game, _⟩ := h.fused stage.previous
  unfold foldState
  rw [h.layout] at at_ game ⊢
  exact verifyProof_packLink (E := E) pub proof h.scripted h.ends h.terminalSetup h.ran h.decoded at_ game
    p.at_ o.at_ p.before o.before p.after o.after p.held o.held p.fresh o.fresh p.kept o.kept
    (F := fold22 stage.level) (by cases stage <;> rfl) (by cases stage <;> rfl) stage.spec.opening
    (by cases stage <;> decide) (by cases stage <;> decide) (by cases stage <;> decide)
    (by cases stage <;> decide) (by cases stage <;> decide) (foldSetup pub stage.level)

open NightstreamFPrime.Spec.Compression.Lib

def traceLinked (E : Type) [Field E] [Fintype E] [DecidableEq E] [Algebra Zq E] [Degree2 E]
    (stage : TraceStage) (pub : Public) (s : Replayer) (setup : Array Fq) : Prop :=
  let L := stage.spec
  let F := fold22 stage.level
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

theorem Accepted.traceLinked (h : Accepted pub proof messages full) (stage : TraceStage) :
    Native.traceLinked E stage pub (foldState pub proof messages stage.level) (foldSetup pub stage.level) := by
  obtain ⟨at_, rounds, _, after, _, kept⟩ := tensorFrame (h.layout ▸ h.scripted) stage
  unfold foldState
  rw [h.layout]
  let L := stage.spec
  have q : 4 * (L.shape.innerDegree / 4) = L.shape.innerDegree := by cases stage <;> decide
  refine ⟨q, verifyProof_traceLink (E := E) pub proof h.scripted h.ends h.terminalSetup h.ran h.decoded at_
    rounds after kept (F := fold22 stage.level) ?_ ?_ L.opening q ?_ ?_ ?_ ?_ (foldSetup pub stage.level)⟩
  all_goals cases stage <;> decide

end ProtogaLattice.Akita.W22.Native

#audit_axioms ProtogaLattice.Akita.W22.Native.Accepted.packingLinked
#audit_axioms ProtogaLattice.Akita.W22.Native.Accepted.traceLinked
