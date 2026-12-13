import W24ReplayFoldFields

set_option autoImplicit false
set_option maxRecDepth 8192
set_option maxHeartbeats 450000

namespace ProtogaLattice.Akita.Fresh24.W24Link

open NightstreamFPrime.Spec.Compression.Akita
open NightstreamFPrime.Spec.Compression.Akita.Extract
open NightstreamFPrime.Spec.Compression.Akita.Replay
open NightstreamFPrime.Spec.Checkpoint
open Replayer

noncomputable section

variable {E : Type} [Field E] [Algebra Zq E] [Degree2 E]
  {s : Supply} {pub : Public} {proof : ByteArray} {messages : Array Message}
  {full : Array Fq} {z : Array ℤ}

local notation "state" => foldState pub proof messages

private abbrev skeleton24 := skeleton (layout24 0 0)

private theorem prefixRecorded :
    roundsAt (skeleton24.zipIdx.take 235) ⟨0, "stage3", none⟩ 20 2 = true := by decide +kernel
private theorem prefixSize :
    extsCount ⟨0, "stage3.prefix_evaluation", none⟩ (skeleton24.zipIdx.take 235) = some 1 := by decide +kernel
private theorem witnessSize :
    extsCount ⟨0, "witness_evaluation", none⟩ (skeleton24.zipIdx.take 235) = some 1 := by decide +kernel
private theorem weightSize :
    drawnCount ⟨1, "row_coefficients", none⟩ (skeleton24.zipIdx.take 468) = some 2 := by decide +kernel

variable [Fintype E] [DecidableEq E]

theorem offloadFacts {zMax rice : ℕ} (layout : pub.layout = layout24 zMax rice)
    (scripted : script pub.layout pub.plan = .ok pub.ops)
    (cp : Checkpoints E pub proof messages full z) :
    (roundsIn (state 0) ⟨0, "stage3", none⟩).map Prod.snd =
      (recordedIn (state 0) ⟨0, "stage3.point", none⟩).toList ∧
    (recordedIn (state 0) ⟨0, "stage3.prefix_evaluation", none⟩).size = 1 ∧
    (recordedIn (state 0) ⟨0, "witness_evaluation", none⟩).size = 1 ∧
    (recordedIn (state 1) ⟨1, "row_coefficients", none⟩).size = 2 := by
  have erased : pub.ops.toList.map Op.erase = skeleton24 := by rw [script_erase (layout ▸ scripted)]; rfl
  have i₀ : fusedIndex pub.layout 0 = 235 := by
    rw [layout]; exact (by decide +kernel : fusedIndex (layout24 0 0) 0 = 235)
  have i₁ : fusedIndex pub.layout 1 = 468 := by
    rw [layout]; exact (by decide +kernel : fusedIndex (layout24 0 0) 1 = 468)
  have ran := before_of_replay pub proof messages cp.replayed 235
  have aligned := aligned_take messages _ 235 _ (decode_aligned cp.decoded)
  obtain ⟨e, shaped⟩ := roundsAt_sound (joined_roundsAt erased _ _ _ _ prefixRecorded)
  have point := rounds_facts pub proof messages _ (channelStart_fresh pub) (channelStart_empty pub)
    _ _ 20 2 e shaped aligned ran
  have singleton := fun k (h : extsCount k (skeleton24.zipIdx.take 235) = some 1) =>
    size_extsCount pub proof messages k _ _ (n := 1)
      (by rw [← extsCount_erase, take_erase erased]; exact h) aligned ran
  have weights := size_drawnCount pub proof messages _ _ _ (joined_drawnCount erased _ _ weightSize)
    (before_of_replay pub proof messages cp.replayed 468)
  unfold foldState
  erw [i₀, i₁]
  have prefixOne := singleton _ prefixSize
  have witnessOne := singleton _ witnessSize
  rw [channelStart_fresh] at prefixOne witnessOne weights
  exact ⟨point.2.2, prefixOne, witnessOne, weights⟩

#audit_axioms ProtogaLattice.Akita.Fresh24.W24Link.offloadFacts

private theorem singletonRecorded {r : Replayer} {k : Replay.Key}
    (h : (recordedIn r k).size = 1) : recordedIn r k = #[firstIn r k] := by
  unfold firstIn
  generalize recordedIn r k = a at *
  rcases a with ⟨_ | ⟨a, _ | ⟨b, bs⟩⟩⟩ <;> simp at h ⊢

omit [Fintype E] [DecidableEq E] in
private theorem dotPair {weights : Array Ext} (len : weights.size = 2) (x y : Ext) :
    ((dot weights #[x,y]).into : E) =
    (weights.getD 0 Ext.zero).into * x.into + (weights.getD 1 Ext.zero).into * y.into := by
  rcases weights with ⟨_ | ⟨a, _ | ⟨b, _ | ⟨c, cs⟩⟩⟩⟩ <;> simp at len
  unfold dot
  rw [← Array.foldl_toList, Array.toList_zip]
  simp [Ext.into_add, Ext.into_mul, Ext.into_zero]

theorem prefixResult_eq {zMax rice : ℕ} (layout : pub.layout = layout24 zMax rice)
    (scripted : script pub.layout pub.plan = .ok pub.ops)
    (cp : Checkpoints E pub proof messages full z) :
    prefixResult E (state 0) =
    ((recordedIn (state 0) ⟨0, "stage3.point", none⟩).toList.map Ext.into,
      (firstIn (state 0) ⟨0, "stage3.prefix_evaluation", none⟩).into) := by
  have point := (offloadFacts layout scripted cp).1
  obtain ⟨o, found, _⟩ := cp.root (fun _ => 0) (fun _ => 0)
  unfold prefixResult
  rw [found]
  unfold stage3In stage3Run at found
  split at found
  · obtain rfl := Option.some.inj found
    simp only [Option.getD_some, plainRun_point, point]
  · cases found

structure OffloadPayload (pub : Public) (proof : ByteArray) (messages : Array Message)
    (data : Data E) : Prop where
  committed : payloadOf (offload.shape 1).chain _ _ (((foldState pub proof messages 1).fields.get?
    ⟨0, "next_witness", none⟩).getD #[]) = data.commit₁
  opened : payloadOf offload.chain _ _ (((foldState pub proof messages 1).fields.get?
    ⟨1, "opening_payload", none⟩).getD #[]) = data.opening₁
  weight : ∀ g, ((recordedIn (foldState pub proof messages 1)
    ⟨1, "row_coefficients", none⟩).getD g.val Ext.zero).into = data.weight g

structure OffloadFields (s : Supply) (pub : Public) (proof : ByteArray) (messages : Array Message)
    (data : Data E) : Prop extends
    OffloadPayload pub proof messages data where
  key : (fun i => Key.ofSetup (flatOf (foldSetup pub 1)) (offload.shape i)) = keys₁ s
  openKey : Batch.OpenKey.ofSetup (flatOf (foldSetup pub 1)) offload = Batch.OpenKey.ofSetup s offload
  pinned : payloadOf (offload.shape 0).chain _ _ pub.setupRows = (reg s).1

#audit_axioms ProtogaLattice.Akita.Fresh24.W24Link.prefixResult_eq

theorem firstStatement_of_fields {zMax rice : ℕ} (layout : pub.layout = layout24 zMax rice)
    (scripted : script pub.layout pub.plan = .ok pub.ops)
    (cp : Checkpoints E pub proof messages full z)
    {Wire : Type} {d : Wire → Data E} {p : Path E Wire}
    (fields : OffloadFields s pub proof messages (d (p.wire 150)))
    (keepPrefix : (d (p.wire 150)).prefixRow = (d (p.wire 149)).prefixRow)
    (keepWitness : (d (p.wire 150)).witnessRow = (d (p.wire 149)).witnessRow)
    (out : ((d (p.wire 149)).witnessRow.result, (d (p.wire 149)).prefixRow.result) =
      (foldResult E (state 0) 0, prefixResult E (state 0))) :
    firstStatementIn pub proof messages E =
      (claim₁ s d (p.wire 150)).statement (keys₁ s) (Batch.OpenKey.ofSetup s offload) := by
  rw [← keepPrefix, ← keepWitness, prefixResult_eq layout scripted cp] at out
  obtain ⟨w, r⟩ := Prod.mk.inj out
  obtain ⟨prefixPoint, witnessPoint, openings⟩ := cp.offload
  obtain ⟨_, one, single, weights⟩ := offloadFacts layout scripted cp
  rw [singletonRecorded one, singletonRecorded single] at openings
  unfold firstStatementIn batchStatementFor claim₁ Batch.Claim.statement
  rw [Batch.Statement.mk.injEq]
  refine ⟨?_, ?_, ?_, ?_, ?_, ?_, ?_⟩
  · exact fields.key
  · exact fields.openKey
  · funext i
    fin_cases i
    · exact fields.pinned
    · exact fields.committed
  · exact fields.opened
  · funext i
    fin_cases i
    · change pointOf (offload.opening 0) (recordedIn (state 1) ⟨1, "point.0", none⟩).toList =
        (d (p.wire 150)).prefixRow.segment (offload.opening 0)
      rw [prefixPoint]
      exact rowPointOf _ _ (by decide) (by decide) (by decide) (congrArg Prod.fst r.symm)
    · change pointOf (offload.opening 1) (recordedIn (state 1) ⟨1, "point.1", none⟩).toList =
        (d (p.wire 150)).witnessRow.segment (offload.opening 1)
      rw [witnessPoint]
      exact rowPointOf _ _ (by decide) (by decide) (by decide) (congrArg Prod.fst w.symm)
  · exact funext fields.weight
  · change ((dot (recordedIn (state 1) ⟨1, "row_coefficients", none⟩)
      (recordedIn (state 1) ⟨1, "openings", none⟩)).into : E) = _
    rw [openings, Fin.sum_univ_two, ← fields.weight 0, ← fields.weight 1]
    exact (dotPair weights (firstIn (state 0) ⟨0, "stage3.prefix_evaluation", none⟩)
      (firstIn (state 0) ⟨0, "witness_evaluation", none⟩)).trans (by
      rw [← (Prod.mk.inj r).2, ← (Prod.mk.inj w).2]
      rfl)

#audit_axioms ProtogaLattice.Akita.Fresh24.W24Link.firstStatement_of_fields

end
end ProtogaLattice.Akita.Fresh24.W24Link
