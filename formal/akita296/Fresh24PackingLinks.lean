import Fresh24PackingRuns
import NightstreamFPrime.Spec.Compression.Akita.Replay.JoinShape

/-! W24 transport of both offloaded root evaluations and the first packing claim, using
SuperNeo #296 `Replay.LinkPack` at `68b0b0d` (Apache-2.0). -/

set_option autoImplicit false
set_option maxRecDepth 8192
set_option maxHeartbeats 800000
namespace ProtogaLattice.Akita.Fresh24

open NightstreamFPrime.Spec.Compression.Akita
open NightstreamFPrime.Spec.Compression.Akita.Replay
open Replayer

private abbrev sk := skeleton (layout24 0 0)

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

private theorem readKeys_congr (left right : Key → Array Ext) (keys : List Key) (acc : Array Ext)
    (agree : ∀ k ∈ keys, left k = right k) :
    keys.foldl (fun a k => a ++ left k) acc = keys.foldl (fun a k => a ++ right k) acc := by
  induction keys generalizing acc with
  | nil => rfl
  | cons k keys ih =>
    simp only [List.foldl_cons, agree k List.mem_cons_self]
    exact ih _ (fun j member => agree j (List.mem_cons_of_mem _ member))

private theorem copies {pub : Public} {proof : ByteArray} {ops : Array Op} {messages : Array Message}
    {prev op next : ℕ} {key : Key} {keys : List Key}
    (ran : (runFrom pub proof messages (ops.zipIdx.toList.take (op + 1)) (channelStart pub)).1 = .ok ())
    (frame : CopyFrame ops prev op next key keys) :
    recordedIn (stateBefore pub proof messages ops next) key =
      keys.foldl (fun out k => out ++ recordedIn (stateBefore pub proof messages ops prev) k) #[] := by
  rw [recorded_before pub proof frame.at_ ran _
    (fun s => (step_absorb_recorded pub proof messages op key keys s).2) frame.fresh frame.after frame.kept]
  have held := (stateBefore_frees pub proof messages frame.before frame.held).1
  exact readKeys_congr _ _ keys #[] (fun k member => (held k member).1)

private theorem prefixPoint : copyShape 235 236 468 ⟨1, "point.0", none⟩ [⟨0, "stage3.point", none⟩] = true := by decide +kernel
private theorem witnessPoint : copyShape 235 237 468 ⟨1, "point.1", none⟩ [⟨0, "fused.point", none⟩] = true := by decide +kernel
private theorem bothValues : copyShape 235 238 468 ⟨1, "openings", none⟩
    [⟨0, "stage3.prefix_evaluation", none⟩, ⟨0, "witness_evaluation", none⟩] = true := by decide +kernel
private theorem nextPoint : copyShape 468 469 679 ⟨2, "point.0", none⟩ [⟨1, "fused.point", none⟩] = true := by decide +kernel
private theorem nextValue : copyShape 468 470 679 ⟨2, "openings", none⟩ [⟨1, "witness_evaluation", none⟩] = true := by decide +kernel
private theorem fused₀ : fusedIndex (layout24 0 0) 0 = 235 := by decide +kernel
private theorem fused₁ : fusedIndex (layout24 0 0) 1 = 468 := by decide +kernel
private theorem fused₂ : fusedIndex (layout24 0 0) 2 = 679 := by decide +kernel

def offloadLinked (root first : Replayer) : Prop :=
  recordedIn first ⟨1, "point.0", none⟩ = recordedIn root ⟨0, "stage3.point", none⟩ ∧
  recordedIn first ⟨1, "point.1", none⟩ = recordedIn root ⟨0, "fused.point", none⟩ ∧
  recordedIn first ⟨1, "openings", none⟩ = recordedIn root ⟨0, "stage3.prefix_evaluation", none⟩ ++
    recordedIn root ⟨0, "witness_evaluation", none⟩

def packingLinked (E : Type) [Field E] [Fintype E] [DecidableEq E] [Algebra Zq E] [Degree2 E]
    (pub : Public) (s s' : Replayer) (setup : Array Fq) : Prop :=
  let F := fold24 2
  let S := packing.shape
  let O := packing.opening
  let r2 := (recordedIn s ⟨1, "fused.point", none⟩).toList
  let a := Nat.log 2 O.stride
  let b := Nat.log 2 O.carrierDegree
  let m := Nat.log 2 S.blockLength
  let pack := (r2.take a).map (Ext.into (E := E))
  let tail := ((r2.drop a).take b).map (Ext.into (E := E))
  let position := ((r2.drop (a + b)).take m).map (Ext.into (E := E))
  let block := (r2.drop (a + b + m)).map (Ext.into (E := E))
  pack ++ (tail ++ (position ++ block)) = r2.map Ext.into ∧ S.blocks ≤ 2 ^ block.length ∧
    S.blockLength = 2 ^ position.length ∧ O.stride = 2 ^ pack.length ∧ O.carrierDegree = 2 ^ tail.length ∧
    packStatementFor (E := E) O setup (claimPointIn s' 2 0) (dataIn pub s' 2) .witness (rowsIn s' 2 F)
      (claimsIn s' 2 F) =
        (⟨payloadOf S.chain _ _ ((s'.fields.get? ⟨1, "next_witness", none⟩).getD #[]),
          payloadOf O.chain _ _ ((s'.fields.get? ⟨2, "opening_payload", none⟩).getD #[]),
          Point.ofSegments O block position pack tail,
          (firstIn s ⟨1, "witness_evaluation", none⟩).into⟩ : Extract.Claim O E).statement
          (Key.ofSetup (flatOf setup) S) (OpeningKey.ofSetup (flatOf setup) O)

theorem packingLinks (E : Type) [Field E] [Fintype E] [DecidableEq E] [Algebra Zq E] [Degree2 E]
    {zMax rice : ℕ} (pub : Public) (proof : ByteArray) (layout : pub.layout = layout24 zMax rice)
    (accepted : verifyProof pub proof = .verdict .accept) {full : Array Fq}
    (terminalSetup : pub.sealed.setupFor pub.layout.terminal.setupCount = some full) :
    ∃ messages setup, decode pub.ops proof = .ok (messages, 0) ∧
      pub.sealed.setupFor (fold24 2).setupCount = some setup ∧
      let s := fun level => stateBefore pub.sealed proof messages pub.ops (fusedIndex pub.layout level)
      offloadLinked (s 0) (s 1) ∧ packingLinked E pub.sealed (s 1) (s 2) setup := by
  obtain ⟨_, ran⟩ := (verifyProof_accept_iff pub proof).mp accepted
  have scripted := verifyProof_scripted ran
  obtain ⟨ends, _, _, _, levels⟩ := script24 (layout ▸ scripted)
  rw [← layout] at levels
  obtain ⟨messages, decoded, replayed⟩ := verifyProof_replay pub.sealed proof scripted ends terminalSetup ran
  obtain ⟨setup, expanded⟩ := verifyProof_setupFor pub.sealed proof scripted ends terminalSetup ran decoded
    (levels 2).1.at_
  have erased : pub.ops.toList.map Op.erase = sk := by rw [script_erase (layout ▸ scripted)]; rfl
  have i₀ : fusedIndex pub.layout 0 = 235 := layout ▸ fused₀
  have i₁ : fusedIndex pub.layout 1 = 468 := layout ▸ fused₁
  have i₂ : fusedIndex pub.layout 2 = 679 := layout ▸ fused₂
  have sameOps : pub.sealed.ops = pub.ops := rfl
  rw [sameOps] at replayed
  refine ⟨messages, setup, decoded, expanded, ?_, ?_⟩
  · unfold offloadLinked
    dsimp only
    rw [i₀, i₁]
    have before := before_of_replay pub.sealed proof messages replayed
    exact ⟨by simpa using copies (before _) (copyFrame erased prefixPoint),
      by simpa using copies (before _) (copyFrame erased witnessPoint),
      by simpa using copies (before _) (copyFrame erased bothValues)⟩
  · have source : FusedAt pub.ops 1 (fold24 1) (fusedIndex pub.layout 1) := (levels 1).1
    rw [i₁] at source
    obtain ⟨at_, _, game, _⟩ := source
    dsimp only
    rw [i₁, i₂]
    let p := copyFrame erased nextPoint
    let o := copyFrame erased nextValue
    exact verifyProof_packLink (E := E) pub.sealed proof scripted ends terminalSetup ran decoded at_ game
      p.at_ o.at_ p.before o.before p.after o.after p.held o.held p.fresh o.fresh p.kept o.kept
      (F := fold24 2) rfl rfl packing.opening (by decide) (by decide) (by decide) (by decide) (by decide) setup

#audit_axioms ProtogaLattice.Akita.Fresh24.packingLinks

end ProtogaLattice.Akita.Fresh24
