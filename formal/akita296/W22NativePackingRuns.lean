import W22NativePacking
import NightstreamFPrime.Spec.Compression.Akita.Replay.FinalGame
import NightstreamFPrime.Spec.Compression.Akita.Replay.JoinNote

set_option autoImplicit false
set_option maxRecDepth 8192
set_option maxHeartbeats 900000

namespace ProtogaLattice.Akita.W22.Native

open NightstreamFPrime.Spec.Compression.Akita
open NightstreamFPrime.Spec.Compression.Akita.Extract
open NightstreamFPrime.Spec.Compression.Akita.Replay
open Replayer

structure Accepted (pub : Public) (proof : ByteArray) (messages : Array Message) (full : Array Fq) : Prop where
  layout : pub.layout = Registered.layout
  ran : runProof pub proof = .verdict .accept
  terminalSetup : pub.setupFor pub.layout.terminal.setupCount = some full
  decoded : decode pub.ops proof = .ok (messages, 0)

variable {pub : Public} {proof : ByteArray} {messages : Array Message} {full : Array Fq}

theorem Accepted.scripted (h : Accepted pub proof messages full) :
    script pub.layout pub.plan = .ok pub.ops := verifyProof_scripted h.ran

theorem Accepted.ends (h : Accepted pub proof messages full) : endsFit pub.ops.zipIdx.toList = true :=
  (script22 (h.layout ▸ h.scripted)).1

theorem Accepted.fused (h : Accepted pub proof messages full) (level : Fin 6) :
    FusedAt pub.ops level (fold22 level) (fusedIndex pub.layout level) := by
  rw [h.layout]
  exact ((script22 (h.layout ▸ h.scripted)).2.2.2 level).1

theorem Accepted.expanded (h : Accepted pub proof messages full) (level : Fin 6) :
    pub.setupFor (fold22 level).setupCount = some (foldSetup pub level) := by
  obtain ⟨setup, found⟩ := verifyProof_setupFor pub proof h.scripted h.ends h.terminalSetup h.ran
    h.decoded (h.fused level).at_
  simp [foldSetup, found]

private theorem rootNumbers (k : Fin 1) :
    (batchGroup root (fun _ => []) (fun _ => []) (fun _ => []) (fun _ => Ext.one) k).Fits 23 := by
  fin_cases k
  refine ⟨⟨6, rfl⟩, ⟨10, rfl⟩, ⟨7, rfl⟩, ⟨7, rfl⟩, ⟨6, rfl⟩, ⟨5, rfl⟩, ⟨6, rfl⟩, ⟨5, rfl⟩,
    ?_, ?_, ?_, ?_, ?_, ?_, ?_, ?_, ?_, ?_, ?_⟩ <;> decide

private theorem packNumbers (stage : PackingStage) :
    let L := stage.spec
    PackGroup.Fits ⟨L.shape, L.opening, L.fold, [], [], [], Ext.one⟩ (fold22 stage.level).vars := by
  refine ⟨⟨if stage.level = 1 then 7 else 6, ?_⟩, ⟨if stage.level = 1 then 8 else 7, ?_⟩,
    ⟨7, ?_⟩, ⟨7, ?_⟩, ⟨6, ?_⟩, ⟨5, ?_⟩, ⟨6, ?_⟩, ⟨5, ?_⟩,
    ?_, ?_, ?_, ?_, ?_, ?_, ?_, ?_, ?_, ?_, ?_⟩ <;> cases stage <;> decide

noncomputable def rootChallenge (s : Replayer) : root.Challenge :=
  fun g i => Poly.toRq _ ((drawnCarrier root s 0 ((groupOrder 1).symm g)).getD i
    (Poly.zero (root.carrierDegree g)))

noncomputable def packingChallenge (stage : PackingStage) (s : Replayer)
    (i : Fin stage.spec.shape.blocks) : Rq stage.spec.opening.carrierDegree :=
  let d := stage.spec.opening.carrierDegree
  Poly.toRq _ (((drawnIn s stage.level 0).map fun c => Poly.ofSparse d
    (c.map fun x => (x.1 / (stage.spec.shape.innerDegree / d), x.2))).getD i (Poly.zero d))

variable (E : Type) [Field E] [Fintype E] [DecidableEq E] [Algebra Zq E] [Degree2 E]

def rootPassed (pub : Public) (s : Replayer) (setup : Array Fq) (w : Table) : Prop :=
  let F := fold22 0
  let st := batchStatementFor root setup (claimPointIn s 0) (dataIn pub s 0)
    (fun k => .root (groupOrder 1 k).val) (rowsIn s 0 F) (claimsIn s 0 F)
  (foldCheck (Batch.liftedReduction (fun _ => basis20 E) st (rootChallenge s)
      F.vars rootSized.1 8 22 rootSized.2.1 F.batch rootSized.2.2.1) 8 (root.gaps 22).support
      root.compressed w).Runs (foldPathIn E pub s 0 F setup F.vars F.batch)
    (some ((recordedIn s ⟨0, "fused.point", none⟩).toList.map Ext.into,
      (firstIn s ⟨0, "witness_evaluation", none⟩).into))

theorem Accepted.rootPassed (h : Accepted pub proof messages full) (w : Table) :
    Native.rootPassed E pub (foldState pub proof messages 0) (foldSetup pub 0) w := by
  obtain ⟨at_, ⟨r, a, e, shape⟩, game, drawn⟩ := h.fused 0
  let G : Fin 1 → FoldGroup := fun g =>
    ⟨(root.shape g).blocks, (root.shape g).innerDegree, root.carrierDegree g, 31, 10, false⟩
  exact verifyProof_batch_game pub proof h.scripted h.ends h.terminalSetup h.ran h.decoded at_ shape
    game drawn rfl rfl rfl (h.expanded 0) (fun k => .root (groupOrder 1 k).val) rfl 8 rfl rfl
    (fun _ => basis20 E) (fun _ t => basis20_apply t) (rootChallenge _)
    (fun k i => by simp only [rootChallenge, Equiv.symm_apply_apply]; rfl)
    _ _ _ w rfl rfl rfl rfl rfl rfl rfl rootNumbers G rfl (fun _ => rfl) (fun _ => rfl) 0

def packingPassed (stage : PackingStage) (pub : Public) (s : Replayer) (setup : Array Fq) (w : Table) : Prop :=
  let L := stage.spec
  let ℓ := stage.level
  let F := fold22 ℓ
  let st := packStatementFor L.opening setup (claimPointIn s ℓ 0)
    (dataIn pub s ℓ) .witness (rowsIn s ℓ F) (claimsIn s ℓ F)
  have planes : L.opening.planes = 2 := by cases stage <;> rfl
  have fit := packingFits L (by cases stage <;> simp [L, PackingStage.spec])
  have vars : L.vars = F.vars := by cases stage <;> rfl
  have batch : L.batch = F.batch := by cases stage <;> rfl
  (foldCheck (liftedReduction (fold := L.fold) (planes.symm ▸ basis20 E) st (packingChallenge stage s)
      F.vars (vars ▸ fit.1) 22 (vars ▸ fit.2.1) F.batch (batch ▸ fit.2.2.1)) L.shape.certifiedBase
      (L.opening.gaps L.fold 22).support (L.opening.compressed L.fold) w).Runs
    (foldPathIn E pub s ℓ F setup F.vars F.batch)
    (some ((recordedIn s ⟨ℓ, "fused.point", none⟩).toList.map Ext.into,
      (firstIn s ⟨ℓ, "witness_evaluation", none⟩).into))

theorem Accepted.packingPassed (h : Accepted pub proof messages full) (stage : PackingStage) (w : Table) :
    Native.packingPassed E stage pub (foldState pub proof messages stage.level) (foldSetup pub stage.level) w := by
  obtain ⟨at_, ⟨r, a, e, shape⟩, game, drawn⟩ := h.fused stage.level
  let L := stage.spec
  let G : FoldGroup := ⟨L.shape.blocks, L.shape.innerDegree, L.opening.carrierDegree, 31,
    if stage.level = 1 then 0 else 10, false⟩
  cases stage <;>
    exact verifyProof_pack_game pub proof h.scripted h.ends h.terminalSetup h.ran h.decoded at_ shape
      game drawn rfl rfl rfl (h.expanded _) (S := L.shape) (O := L.opening) (fold := L.fold)
      rfl (by decide) rfl (basis20 E) basis20_apply (packingChallenge _ _) (fun _ => rfl)
      _ _ _ w rfl (by decide) (by decide) (by decide) rfl rfl rfl (packNumbers _) G rfl rfl rfl

end ProtogaLattice.Akita.W22.Native

#audit_axioms ProtogaLattice.Akita.W22.Native.Accepted.rootPassed
#audit_axioms ProtogaLattice.Akita.W22.Native.Accepted.packingPassed
